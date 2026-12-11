#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/core/status.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/memory/memory_manager.hpp"
#include "aether/model/config.hpp"
#include "aether/model/sampler.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/model/transformer.hpp"
#include "aether/tokenizer/bpe_tokenizer.hpp"

namespace aether {

struct EngineOptions {
  int32_t context_limit = 2048;
  size_t num_threads = 0;  // 0 = hardware concurrency
};

struct GenerationResult {
  std::vector<int32_t> prompt_tokens;
  std::vector<int32_t> generated_tokens;
  std::string generated_text;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;
  double prefill_tok_per_sec = 0.0;
  double decode_tok_per_sec = 0.0;
  ResidencyStats memory_stats;
};

class InferenceEngine {
 public:
  static Result<std::unique_ptr<InferenceEngine>> load(const std::filesystem::path& model_dir,
                                                       EngineOptions options = {});

  const ModelConfig& config() const { return config_; }
  bool has_tokenizer() const { return tokenizer_.has_value(); }
  const BpeTokenizer& tokenizer() const { return *tokenizer_; }
  const MemoryManager& memory_manager() const { return memory_manager_; }
  const CpuBackend& backend() const { return *backend_; }

  Result<std::vector<float>> forward(std::span<const int32_t> prompt_tokens,
                                     std::vector<LayerStats>* layer_stats_out = nullptr,
                                     const std::atomic<bool>* cancel_flag = nullptr);

  Result<GenerationResult> generate(
      std::span<const int32_t> prompt_tokens, int32_t max_new_tokens,
      SamplingParams sampling = {},
      const std::function<void(int32_t, std::string_view)>& on_token = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

 private:
  EngineOptions options_;
  ModelConfig config_;
  std::unique_ptr<SafetensorsArchive> archive_;
  std::unique_ptr<CpuBackend> backend_;
  DenseTransformerModel model_;
  std::optional<BpeTokenizer> tokenizer_;
  MemoryManager memory_manager_;
};

}  // namespace aether
