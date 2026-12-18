#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/runtime/engine.hpp"
#include "aether/server/chat_template.hpp"
#include "aether/vision/vision_encoder.hpp"

namespace aether {

struct ServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  std::string api_key;  // Required whenever host is non-loopback; optional on loopback.
  std::vector<std::filesystem::path> lora_paths;
  std::filesystem::path model_path;
  std::filesystem::path vision_model_path;
  std::filesystem::path models_dir;
  std::string model_id;
  EngineOptions engine_options;
  size_t max_header_bytes = 64u * 1024u;
  size_t max_body_bytes = 32u * 1024u * 1024u;
};

struct ParsedAssistantOutput {
  std::string content;
  std::string reasoning_content;
  struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
  };
  std::vector<ToolCall> tool_calls;
};

bool is_loopback_host(std::string_view host);
bool constant_time_equals(std::string_view a, std::string_view b);
ParsedAssistantOutput parse_assistant_output(std::string_view raw_text);

class HttpServer {
 public:
  explicit HttpServer(ServerConfig config);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  // Starts listening and spawns the accept thread. Returns immediately.
  Status start();
  // Stops accepting, cancels active generation, and joins worker threads.
  void stop();

  bool is_running() const { return running_.load(std::memory_order_acquire); }
  uint16_t bound_port() const { return bound_port_.load(std::memory_order_acquire); }
  const ServerConfig& config() const { return config_; }

 private:
  void accept_loop();
  void handle_client(intptr_t client_sock);
  Status load_model_locked(const std::filesystem::path& path, const EngineOptions& opts,
                           std::string model_id_override);

  ServerConfig config_;
  std::atomic<bool> running_{false};
  std::atomic<uint16_t> bound_port_{0};
  intptr_t listen_sock_ = -1;
  bool wsa_initialized_ = false;

  std::thread accept_thread_;
  std::mutex workers_mu_;
  std::vector<std::thread> workers_;

  mutable std::mutex engine_mu_;
  std::unique_ptr<InferenceEngine> engine_;
  std::optional<VisionEncoder> vision_;
  std::filesystem::path vision_model_path_;
  std::string loaded_model_id_;
  std::filesystem::path loaded_model_path_;
  ChatTemplateFamily chat_template_family_ = ChatTemplateFamily::ChatML;

  std::atomic<bool>* active_cancel_ = nullptr;
  std::mutex cancel_mu_;
};

}  // namespace aether
