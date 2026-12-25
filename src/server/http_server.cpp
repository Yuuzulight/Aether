#include "aether/server/http_server.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <cstring>
#include <sstream>
#include <thread>

#include "aether/format/json.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#define AETHER_CLOSESOCKET closesocket
#define AETHER_SEND_FLAGS 0
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define SOCKET int
#define INVALID_SOCKET (-1)
#define SOCKET_ERROR (-1)
#define AETHER_CLOSESOCKET ::close
#ifdef MSG_NOSIGNAL
#define AETHER_SEND_FLAGS MSG_NOSIGNAL
#else
#define AETHER_SEND_FLAGS 0
#endif
#endif

namespace aether {

namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string trim_ascii(std::string_view s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool send_all(SOCKET sock, std::string_view data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const int chunk = static_cast<int>(std::min<size_t>(data.size() - sent, 65536));
    const int n = ::send(sock, data.data() + sent, chunk, AETHER_SEND_FLAGS);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

void send_http_response(SOCKET sock, int status_code, std::string_view reason,
                        std::string_view content_type, std::string_view body) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status_code << " " << reason << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n"
      << "Cache-Control: no-store\r\n\r\n";
  (void)send_all(sock, oss.str());
  if (!body.empty()) (void)send_all(sock, body);
}

void send_json_error(SOCKET sock, int status_code, std::string_view reason,
                     std::string_view err_type, std::string_view message) {
  std::ostringstream oss;
  oss << "{\"error\":{\"message\":" << json_escape(message)
      << ",\"type\":" << json_escape(err_type) << "}}";
  send_http_response(sock, status_code, reason, "application/json; charset=utf-8", oss.str());
}

Result<std::string> extract_message_text_multimodal(const JsonValue& msg,
                                                   const std::optional<VisionEncoder>& vision,
                                                   bool embed_vision_tokens = false,
                                                   std::vector<VisionFeatures>* out_visions = nullptr) {
  const JsonValue* content = msg.get("content");
  if (!content) return std::string{};
  if (content->is_string()) return content->as_string();
  if (content->is_array()) {
    std::string combined;
    for (const auto& part : content->as_array()) {
      if (!part.is_object()) continue;
      const JsonValue* type = part.get("type");
      if (!type || !type->is_string()) continue;
      if (type->as_string() == "text") {
        if (const JsonValue* text = part.get("text"); text && text->is_string()) {
          if (!combined.empty() && combined.back() != '>') combined.push_back('\n');
          combined += text->as_string();
        }
      } else if (type->as_string() == "image_url") {
        std::string url;
        if (const JsonValue* iu = part.get("image_url")) {
          if (iu->is_string()) url = iu->as_string();
          else if (iu->is_object()) {
            if (const JsonValue* uv = iu->get("url"); uv && uv->is_string()) url = uv->as_string();
          }
        }
        if (!url.empty()) {
          if (vision) {
            auto f = vision->encode_image_url(url);
            if (!f) return f.status();
            if (embed_vision_tokens && out_visions && f.value().num_patches > 0) {
              combined += "<|vision_start|>";
              for (int32_t p = 0; p < f.value().num_patches; ++p) {
                combined += "<|image_pad|>";
              }
              combined += "<|vision_end|>";
              out_visions->push_back(std::move(f.value()));
            } else {
              if (!combined.empty()) combined.push_back('\n');
              combined += f.value().prompt_tag;
            }
          } else {
            if (!combined.empty()) combined.push_back('\n');
            combined += "[vision: image attached without projector]";
          }
        }
      }
    }
    return combined;
  }
  return std::string{};
}

std::string serialize_json_compact(const JsonValue& v) {
  if (v.is_null()) return "null";
  if (v.is_bool()) return v.as_bool() ? "true" : "false";
  if (v.is_int()) return std::to_string(v.as_int());
  if (v.is_double()) {
    std::ostringstream oss;
    oss << std::setprecision(17) << v.as_double();
    return oss.str();
  }
  if (v.is_string()) return json_escape(v.as_string());
  if (v.is_array()) {
    std::string out = "[";
    const auto& arr = v.as_array();
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) out += ",";
      out += serialize_json_compact(arr[i]);
    }
    out += "]";
    return out;
  }
  if (v.is_object()) {
    std::string out = "{";
    bool first = true;
    for (const auto& [k, val] : v.as_object()) {
      if (!first) out += ",";
      first = false;
      out += json_escape(k) + ":" + serialize_json_compact(val);
    }
    out += "}";
    return out;
  }
  return "null";
}

std::string field(const JsonValue& obj, std::string_view key) {
  const auto* v = obj.get(key);
  return v ? v->as_string() : "";
}

bool valid_name(const std::string& name) {
  return !name.empty() && name.size() <= 64 &&
         name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
             std::string::npos;
}

struct ToolPolicy {
  bool json_response = false;
  std::map<std::string, const JsonValue*> functions;
  bool required = false;
  std::string forced;
  std::string instruction;

  bool allows(const std::string& name) const {
    return functions.contains(name) && (forced.empty() || name == forced);
  }

  std::string configure(const JsonValue& request) {
    if (auto* tools = request.get("tools")) {
      if (!tools->is_array()) return "tools must be an array";
      for (const auto& tool : tools->as_array()) {
        auto* fn = tool.get("function");
        if (field(tool, "type") != "function" || !fn || !valid_name(field(*fn, "name")))
          return "Expected a function tool with a valid name";
        if (!functions.emplace(field(*fn, "name"), fn).second) return "Duplicate function name";
        if (auto* d = fn->get("description"); d && !d->is_string()) return "Invalid description";
        if (auto* p = fn->get("parameters"); p &&
            (!p->is_object() || (p->get("type") && field(*p, "type") != "object") ||
             (p->get("properties") && !p->get("properties")->is_object())))
          return "parameters must be an object schema";
      }
    }
    if (auto* choice = request.get("tool_choice")) {
      if (choice->as_string() == "none") {
        functions.clear();
        instruction = "Do not call tools.";
        return {};
      }
      if (choice->as_string() == "required") {
        required = true;
      } else if (choice->as_string() != "auto") {
        auto* fn = choice->get("function");
        if (field(*choice, "type") != "function" || !fn ||
            !functions.contains(field(*fn, "name"))) return "Invalid or unknown tool_choice";
        forced = field(*fn, "name");
        required = true;
      }
    }
    if (required && functions.empty()) return "tool_choice requires tools";
    if (functions.empty()) return {};
    instruction = "# Tools\n<tools>\n";
    for (const auto& [name, fn] : functions)
      if (allows(name))
        instruction += "{\"type\":\"function\",\"function\":" + serialize_json_compact(*fn) + "}\n";
    instruction += "</tools>\n";
    if (required) {
      instruction += forced.empty() ? "Call one listed function" : "Call " + forced;
      instruction += " using only JSON: {\"name\":\"...\",\"arguments\":{}}";
    } else {
      instruction += "For each optional call emit <tool_call>{\"name\":\"...\",\"arguments\":{}}</tool_call>";
    }
    return {};
  }
};

struct ToolHistory {
  std::map<std::string, std::string> pending;

  std::string append(const JsonValue& m, std::string role, std::string content,
                     std::vector<ChatMessage>& messages) {
    auto* calls = m.get("tool_calls");
    auto* body = m.get("content");
    if (role != "tool" && (!pending.empty() || m.get("tool_call_id")))
      return "Expected tool results after assistant calls";
    if (calls) {
      if (role != "assistant" || calls->as_array().empty() ||
          (body && !body->is_null() && !body->is_string() && !body->is_array()))
        return "Invalid assistant tool_calls";
      for (const auto& call : calls->as_array()) {
        auto* fn = call.get("function");
        auto id = field(call, "id");
        if (!fn || field(call, "type") != "function" || trim_ascii(id).empty() ||
            !valid_name(field(*fn, "name")) || !pending.emplace(id, field(*fn, "name")).second)
          return "Invalid assistant function call";
        auto args = parse_json(field(*fn, "arguments"));
        if (!args || !args.value().is_object()) return "Expected JSON object string in arguments";
        if (!content.empty()) content += "\n";
        content += "<tool_call>\n{\"id\":" + json_escape(id) + ",\"name\":" +
                   json_escape(field(*fn, "name")) + ",\"arguments\":" +
                   serialize_json_compact(args.value()) + "}\n</tool_call>";
      }
    } else if (role == "tool") {
      auto id = field(m, "tool_call_id");
      auto it = pending.find(id);
      if (it == pending.end() || (m.get("name") && field(m, "name") != it->second) ||
          !body || (!body->is_string() && !body->is_array())) return "Invalid tool result";
      for (const auto& part : body->as_array())
        if (field(part, "type") != "text" || !part.get("text") || !part.get("text")->is_string())
          return "Expected tool result text";
      content = "<tool_response>\n{\"tool_call_id\":" + json_escape(id) + ",\"name\":" +
                json_escape(it->second) + ",\"content\":" + json_escape(content) + "}\n</tool_response>";
      pending.erase(it);
      role = "user";
    }
    messages.push_back({std::move(role), std::move(content)});
    return {};
  }
};

int64_t unix_timestamp_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::string default_model_id_from_path(const std::filesystem::path& p) {
  if (p.empty()) return "aether-unloaded";
  auto fn = p.filename().string();
  if (fn.empty() && p.has_parent_path()) fn = p.parent_path().filename().string();
  return fn.empty() ? "aether-model" : fn;
}

}  // namespace

bool is_loopback_host(std::string_view host) {
  const std::string lower = to_lower_ascii(trim_ascii(host));
  return lower == "127.0.0.1" || lower == "localhost" || lower == "::1" || lower == "[::1]";
}

bool constant_time_equals(std::string_view a, std::string_view b) {
  const size_t max_len = std::max(a.size(), b.size());
  unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
  for (size_t i = 0; i < max_len; ++i) {
    const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
    const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
    diff |= static_cast<unsigned char>(ca ^ cb);
  }
  return diff == 0;
}

// Consume complete UTF-8 scalars. Retain a possible partial scalar between
// tokens and replace malformed or terminal incomplete sequences in JSON.
std::string consume_utf8(std::string_view& input, bool final) {
  std::string out;
  while (!input.empty()) {
    const auto lead = static_cast<unsigned char>(input.front());
    const size_t width = lead < 0x80 ? 1 : lead < 0xc2 ? 0 : lead < 0xe0 ? 2 :
                         lead < 0xf0 ? 3 : lead <= 0xf4 ? 4 : 0;
    size_t n = 1;
    while (n < width && n < input.size()) {
      const auto c = static_cast<unsigned char>(input[n]);
      if ((c & 0xc0) != 0x80) break;
      if (n == 1 && ((lead == 0xe0 && c < 0xa0) || (lead == 0xed && c >= 0xa0) ||
                     (lead == 0xf0 && c < 0x90) || (lead == 0xf4 && c >= 0x90))) break;
      ++n;
    }
    if (n == width) out.append(input.substr(0, n));
    else if (!final && n < width && n == input.size()) break;
    else out.append("\xef\xbf\xbd");
    input.remove_prefix(n);
  }
  return out;
}

// Stop matching happens on raw bytes first. This parser receives only bytes
// cleared for output, so a stop prefix may split a tag at any position.
class AssistantStream {
 public:
  explicit AssistantStream(const ToolPolicy* policy = nullptr) : policy_(policy) {}

  template <class Emit, class Call>
  void feed(std::string_view bytes, bool final, Emit emit, Call call) {
    buffer_.append(bytes);
    std::string_view rest(buffer_);
    // Structured responses are opaque JSON, including literal chat markers in strings.
    if (policy_ && policy_->json_response) {
      emit(consume_utf8(rest, final), false);
      buffer_.erase(0, buffer_.size() - rest.size());
      return;
    }
    constexpr std::string_view open = "<tool_call>", close = "</tool_call>";
    while (!rest.empty()) {
      if (in_call_) {
        // Scan once across token boundaries. A closing tag inside a JSON string is data.
        while (cursor_ < rest.size()) {
          char c = rest[cursor_];
          if (!quoted_ && c == '<' && !bare_) {
            auto tail = rest.substr(cursor_);
            if (tail.starts_with(close)) {
              accept(rest.substr(0, cursor_), call);
              rest.remove_prefix(cursor_ + close.size());
              cursor_ = 0;
              in_call_ = false;
              break;
            }
            if (close.starts_with(tail)) break;
          }
          if (escaped_) escaped_ = false;
          else if (quoted_ && c == '\\') escaped_ = true;
          else if (c == '"') quoted_ = !quoted_;
          ++cursor_;
        }
        if (!in_call_) continue;
        break;
      }
      const std::string_view marker = thinking_ ? "</think>" : "<think>";
      auto pos = rest.find(marker);
      const auto tool = thinking_ ? rest.npos : rest.find(open);
      const auto raw = !thinking_ && policy_ && policy_->required ? rest.find('{') : rest.npos;
      pos = std::min({pos, tool, raw});
      if (pos != rest.npos) {
        auto before = rest.substr(0, pos);
        emit(consume_utf8(before, true), thinking_);
        if (pos == tool || pos == raw) {
          in_call_ = true;
          bare_ = pos == raw;
          rest.remove_prefix(pos + (bare_ ? 0 : open.size()));
        } else {
          rest.remove_prefix(pos + marker.size());
          thinking_ = !thinking_;
        }
        continue;
      }
      size_t hold = std::min(rest.size(), open.size() - 1);
      while (hold && !marker.starts_with(rest.substr(rest.size() - hold)) &&
             (thinking_ || !open.starts_with(rest.substr(rest.size() - hold)))) --hold;
      if (final && (hold < 3 || thinking_ || !open.starts_with(rest.substr(rest.size() - hold))))
        hold = 0;
      auto ready = rest.substr(0, rest.size() - hold);
      emit(consume_utf8(ready, final || hold != 0), thinking_);
      rest.remove_prefix(rest.size() - hold - ready.size());
      break;
    }
    if (final && in_call_ && bare_) accept(rest, call);
    buffer_.erase(0, final ? buffer_.size() : buffer_.size() - rest.size());
  }

  size_t count() const { return count_; }

 private:
  template <class Call>
  void accept(std::string_view payload, Call call) {
    auto parsed = parse_json(consume_utf8(payload, true));
    if (!parsed) return;
    auto name = field(parsed.value(), "name");
    auto* args = parsed.value().get("arguments");
    if (!valid_name(name) || !args || (policy_ && !policy_->allows(name))) return;
    std::string arguments;
    if (args->is_string()) {
      auto decoded = parse_json(args->as_string());
      if (!decoded || !decoded.value().is_object()) return;
      arguments = serialize_json_compact(decoded.value());
    } else if (args->is_object()) {
      arguments = serialize_json_compact(*args);
    } else return;
    const auto index = count_++;
    call(ParsedAssistantOutput::ToolCall{"call_aether_" + std::to_string(next_id++), name, arguments},
         index);
  }

  inline static std::atomic<uint64_t> next_id{0};
  const ToolPolicy* policy_;
  bool thinking_ = false, in_call_ = false, bare_ = false, quoted_ = false, escaped_ = false;
  size_t cursor_ = 0, count_ = 0;
  std::string buffer_;
};

static ParsedAssistantOutput collect_output(std::string_view text, const ToolPolicy* policy) {
  ParsedAssistantOutput out;
  AssistantStream parser(policy);
  parser.feed(text, true, [&](std::string_view piece, bool thinking) {
    (thinking ? out.reasoning_content : out.content).append(piece);
  }, [&](auto call, size_t) { out.tool_calls.push_back(std::move(call)); });
  out.reasoning_content = trim_ascii(out.reasoning_content);
  out.content = trim_ascii(out.content);
  return out;
}

ParsedAssistantOutput parse_assistant_output(std::string_view raw_text) {
  return collect_output(raw_text, nullptr);
}

static std::string call_json(const ParsedAssistantOutput::ToolCall& call) {
  return "\"id\":" + json_escape(call.id) + ",\"type\":\"function\",\"function\":{\"name\":" +
         json_escape(call.name) + ",\"arguments\":" + json_escape(call.arguments_json) + "}";
}

HttpServer::HttpServer(ServerConfig config) : config_(std::move(config)) {}

HttpServer::~HttpServer() { stop(); }

Status HttpServer::load_model_locked(const std::filesystem::path& path, const EngineOptions& opts,
                                     std::string model_id_override) {
  auto eng_res = InferenceEngine::load(path, opts);
  if (!eng_res) return eng_res.status();
  if (!config_.lora_paths.empty()) {
    auto st = eng_res.value()->register_loras(config_.lora_paths);
    if (!st) return st;
  }
  engine_ = std::move(eng_res.value());
  loaded_model_path_ = path;
  loaded_model_id_ =
      model_id_override.empty() ? default_model_id_from_path(path) : std::move(model_id_override);
  {
    const auto& cfg = engine_->config();
    const std::string_view arch_hint = !cfg.model_type.empty()
                                           ? std::string_view(cfg.model_type)
                                           : (!cfg.architectures.empty()
                                                  ? std::string_view(cfg.architectures.front())
                                                  : std::string_view{});
    chat_template_family_ = detect_chat_template(engine_->chat_template_raw(), arch_hint);
  }
  config_.engine_options = opts;
  return Status::ok();
}

Status HttpServer::start() {
  if (running_.load(std::memory_order_acquire)) {
    return Status::err(ErrorCode::InvalidArgument, "HTTP server is already running");
  }
  if (!is_loopback_host(config_.host) && config_.api_key.empty()) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Refusing non-loopback HTTP bind without an explicit --api-key");
  }

  if (!config_.model_path.empty()) {
    std::lock_guard<std::mutex> lk(engine_mu_);
    Status st = load_model_locked(config_.model_path, config_.engine_options, config_.model_id);
    if (!st) return st;
  }
  if (!config_.vision_model_path.empty()) {
    auto v_res = VisionEncoder::load(config_.vision_model_path);
    if (!v_res) return v_res.status();
    std::lock_guard<std::mutex> lk(engine_mu_);
    vision_ = std::move(v_res.value());
    vision_model_path_ = config_.vision_model_path;
  }

#ifdef _WIN32
  WSADATA wsa{};
  if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    return Status::err(ErrorCode::IoError, "WSAStartup failed");
  }
  wsa_initialized_ = true;
#else
  std::signal(SIGPIPE, SIG_IGN);
#endif

  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  const std::string port_str = std::to_string(config_.port);
  struct addrinfo* res = nullptr;
  const int gai = ::getaddrinfo(config_.host.c_str(), port_str.c_str(), &hints, &res);
  if (gai != 0 || !res) {
    if (wsa_initialized_) {
#ifdef _WIN32
      ::WSACleanup();
#endif
      wsa_initialized_ = false;
    }
    return Status::err(ErrorCode::IoError, "getaddrinfo failed for host: " + config_.host);
  }

  SOCKET sock = INVALID_SOCKET;
  for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
    sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (sock == INVALID_SOCKET) continue;
    int reuse = 1;
    (void)::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
    if (::bind(sock, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) {
      break;
    }
    AETHER_CLOSESOCKET(sock);
    sock = INVALID_SOCKET;
  }
  ::freeaddrinfo(res);

  if (sock == INVALID_SOCKET) {
    if (wsa_initialized_) {
#ifdef _WIN32
      ::WSACleanup();
#endif
      wsa_initialized_ = false;
    }
    return Status::err(ErrorCode::IoError, "Failed to bind HTTP socket on " + config_.host + ":" + port_str);
  }

  if (::listen(sock, 32) == SOCKET_ERROR) {
    AETHER_CLOSESOCKET(sock);
    if (wsa_initialized_) {
#ifdef _WIN32
      ::WSACleanup();
#endif
      wsa_initialized_ = false;
    }
    return Status::err(ErrorCode::IoError, "listen() failed on HTTP socket");
  }

  sockaddr_storage bound_addr{};
  socklen_t bound_len = sizeof(bound_addr);
  if (::getsockname(sock, reinterpret_cast<sockaddr*>(&bound_addr), &bound_len) == 0) {
    if (bound_addr.ss_family == AF_INET) {
      const auto* sin = reinterpret_cast<const sockaddr_in*>(&bound_addr);
      bound_port_.store(ntohs(sin->sin_port), std::memory_order_release);
    } else if (bound_addr.ss_family == AF_INET6) {
      const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&bound_addr);
      bound_port_.store(ntohs(sin6->sin6_port), std::memory_order_release);
    }
  } else {
    bound_port_.store(config_.port, std::memory_order_release);
  }

  listen_sock_ = static_cast<intptr_t>(sock);
  running_.store(true, std::memory_order_release);
  accept_thread_ = std::thread(&HttpServer::accept_loop, this);
  return Status::ok();
}

void HttpServer::stop() {
  const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
  {
    std::lock_guard<std::mutex> lk(cancel_mu_);
    if (active_cancel_) active_cancel_->store(true, std::memory_order_release);
  }
  if (listen_sock_ != -1) {
#ifndef _WIN32
    // On Linux, close alone can leave another thread blocked in accept().
    (void)::shutdown(static_cast<SOCKET>(listen_sock_), SHUT_RDWR);
#endif
    AETHER_CLOSESOCKET(static_cast<SOCKET>(listen_sock_));
  }
  if (was_running && accept_thread_.joinable()) {
    accept_thread_.join();
  }
  listen_sock_ = -1;
  std::vector<std::thread> to_join;
  {
    std::lock_guard<std::mutex> lk(workers_mu_);
    to_join = std::move(workers_);
  }
  for (auto& t : to_join) {
    if (t.joinable()) t.join();
  }
  if (wsa_initialized_) {
#ifdef _WIN32
    ::WSACleanup();
#endif
    wsa_initialized_ = false;
  }
}

void HttpServer::accept_loop() {
  while (running_.load(std::memory_order_acquire)) {
    const SOCKET client = ::accept(static_cast<SOCKET>(listen_sock_), nullptr, nullptr);
    if (client == INVALID_SOCKET) {
      if (!running_.load(std::memory_order_acquire)) break;
      continue;
    }
    std::lock_guard<std::mutex> lk(workers_mu_);
    workers_.emplace_back(&HttpServer::handle_client, this, static_cast<intptr_t>(client));
  }
}

void HttpServer::handle_client(intptr_t client_sock_val) {
  const SOCKET sock = static_cast<SOCKET>(client_sock_val);
#ifdef _WIN32
  DWORD timeout_ms = 60000;
  (void)::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms),
                     sizeof(timeout_ms));
  (void)::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms),
                     sizeof(timeout_ms));
#else
  struct timeval tv {
    60, 0
  };
  (void)::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

  auto close_guard = [&]() { AETHER_CLOSESOCKET(sock); };

  // 1. Read HTTP request headers up to \r\n\r\n.
  std::string raw;
  char buf[4096];
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    const int n = ::recv(sock, buf, sizeof(buf), 0);
    if (n <= 0) {
      close_guard();
      return;
    }
    raw.append(buf, static_cast<size_t>(n));
    header_end = raw.find("\r\n\r\n");
    if (raw.size() > config_.max_header_bytes && header_end == std::string::npos) {
      send_json_error(sock, 431, "Request Header Fields Too Large", "invalid_request_error",
                      "HTTP headers exceed maximum size");
      close_guard();
      return;
    }
  }

  const std::string header_block = raw.substr(0, header_end);
  std::string body = raw.substr(header_end + 4);

  std::istringstream hss(header_block);
  std::string request_line;
  if (!std::getline(hss, request_line)) {
    send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Malformed HTTP request line");
    close_guard();
    return;
  }
  if (!request_line.empty() && request_line.back() == '\r') request_line.pop_back();
  std::istringstream rls(request_line);
  std::string method, target;
  rls >> method >> target;
  if (method.empty() || target.empty()) {
    send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Missing HTTP method or path");
    close_guard();
    return;
  }
  const size_t qm = target.find('?');
  const std::string path = (qm == std::string::npos) ? target : target.substr(0, qm);

  std::map<std::string, std::string> headers;
  std::string line;
  while (std::getline(hss, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    headers[to_lower_ascii(line.substr(0, colon))] = trim_ascii(line.substr(colon + 1));
  }

  size_t content_length = 0;
  if (const auto it = headers.find("content-length"); it != headers.end()) {
    try {
      const unsigned long long cl = std::stoull(it->second);
      if (cl > config_.max_body_bytes) {
        send_json_error(sock, 413, "Payload Too Large", "invalid_request_error",
                        "Request body exceeds 32 MiB limit");
        close_guard();
        return;
      }
      content_length = static_cast<size_t>(cl);
    } catch (...) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid Content-Length");
      close_guard();
      return;
    }
  }

  while (body.size() < content_length) {
    const size_t need = content_length - body.size();
    const int n = ::recv(sock, buf, static_cast<int>(std::min<size_t>(need, sizeof(buf))), 0);
    if (n <= 0) {
      close_guard();
      return;
    }
    body.append(buf, static_cast<size_t>(n));
  }
  if (body.size() > content_length) body.resize(content_length);

  // 2. Authenticate if api_key is configured (except public /health check).
  if (!config_.api_key.empty() && path != "/health") {
    bool authorized = false;
    if (const auto it = headers.find("authorization"); it != headers.end()) {
      const std::string& auth = it->second;
      if (auth.size() > 7 && to_lower_ascii(std::string_view(auth).substr(0, 7)) == "bearer ") {
        authorized = constant_time_equals(std::string_view(auth).substr(7), config_.api_key);
      }
    }
    if (!authorized) {
      send_json_error(sock, 401, "Unauthorized", "authentication_error",
                      "Valid Bearer token required");
      close_guard();
      return;
    }
  }

  // 3. Route endpoints.
  if (method == "GET" && path == "/health") {
    std::lock_guard<std::mutex> lk(engine_mu_);
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"model_loaded\":" << (engine_ ? "true" : "false")
        << ",\"model\":" << json_escape(loaded_model_id_)
        << ",\"device\":" << json_escape(engine_ ? engine_->active_device_name() : "none") << "}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if ((method == "GET" || method == "POST") && path == "/lora-adapters") {
    // Serialize a complete replacement with model changes and generation.
    std::lock_guard<std::mutex> lk(engine_mu_);
    const auto adapters = engine_ ? engine_->loras() : std::span<const OutputLora>{};
    if (method == "GET") {
      std::ostringstream list;
      list << '[' << std::setprecision(std::numeric_limits<float>::max_digits10);
      for (size_t i = 0; i < adapters.size(); ++i) {
        if (i) list << ',';
        list << "{\"id\":" << i << ",\"scale\":" << adapters[i].scale << '}';
      }
      list << ']';
      send_http_response(sock, 200, "OK", "application/json; charset=utf-8", list.str());
    } else {
      auto request = parse_json(body, 4);
      bool invalid = !request || !request.value().is_array();
      bool missing = !engine_;
      std::vector<float> scales(adapters.size());
      std::map<int64_t, float> requested;
      if (!invalid) {
        for (const auto& entry : request.value().as_array()) {
          const auto* id = entry.get("id");
          const auto* scale = entry.get("scale");
          if (entry.as_object().size() != 2 || !id || !id->is_int() || id->as_int() < 0 ||
              !scale || !scale->is_number() ||
              std::abs(scale->as_double()) > std::numeric_limits<float>::max()) {
            invalid = true;
            break;
          }
          if (!requested.emplace(id->as_int(), static_cast<float>(scale->as_double())).second) {
            invalid = true;
            break;
          }
        }
      }
      if (!invalid) {
        for (const auto& [id, scale] : requested) {
          if (static_cast<uint64_t>(id) >= scales.size()) {
            missing = true;
            break;
          }
          scales[static_cast<size_t>(id)] = scale;
        }
      }
      if (invalid) {
        send_json_error(sock, 400, "Bad Request", "invalid_request_error",
                        "Expected unique nonnegative integer IDs and finite numeric scales");
      } else if (missing) {
        send_json_error(sock, 404, "Not Found", "invalid_request_error", "Model or adapter unavailable");
      } else if (!engine_->set_lora_scales(scales)) {
        send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid adapter scales");
      } else {
        send_http_response(sock, 200, "OK", "application/json; charset=utf-8", "{\"success\":true}");
      }
    }
    close_guard();
    return;
  }

  if (method == "GET" && path == "/props") {
    std::lock_guard<std::mutex> lk(engine_mu_);
    std::ostringstream oss;
    oss << "{\"default_generation_settings\":{\"n_ctx\":" << config_.engine_options.context_limit
        << "},\"total_slots\":1,\"chat_template\":"
        << json_escape(chat_template_name(chat_template_family_)) << ",\"model_alias\":"
        << json_escape(loaded_model_id_)
        << ",\"model_path\":" << json_escape(loaded_model_path_.string())
        << ",\"vision_loaded\":" << (vision_ ? "true" : "false") << "}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "GET" && path == "/v1/models") {
    std::lock_guard<std::mutex> lk(engine_mu_);
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[";
    bool first = true;
    const int64_t now = unix_timestamp_now();
    if (engine_) {
      oss << "{\"id\":" << json_escape(loaded_model_id_)
          << ",\"object\":\"model\",\"created\":" << now
          << ",\"owned_by\":\"aether\",\"loaded\":true}";
      first = false;
    }
    std::error_code ec;
    if (!config_.models_dir.empty() && std::filesystem::is_directory(config_.models_dir, ec)) {
      for (const auto& entry : std::filesystem::directory_iterator(config_.models_dir, ec)) {
        const auto p = entry.path();
        const std::string id = p.filename().string();
        if (engine_ && id == loaded_model_id_) continue;
        const bool is_hf_dir = entry.is_directory(ec) && std::filesystem::exists(p / "config.json", ec);
        const bool is_gguf = entry.is_regular_file(ec) && p.extension() == ".gguf";
        if (!is_hf_dir && !is_gguf) continue;
        if (!first) oss << ",";
        first = false;
        oss << "{\"id\":" << json_escape(id)
            << ",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"aether\",\"loaded\":false}";
      }
    }
    oss << "]}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "GET" && (path == "/aether/telemetry" || path == "/aether/memory")) {
    std::lock_guard<std::mutex> lk(engine_mu_);
    std::ostringstream oss;
    const auto& budget = engine_
                             ? engine_->memory_manager().budget()
                             : TierBudget{config_.engine_options.vram_budget_bytes,
                                          config_.engine_options.ram_budget_bytes,
                                          config_.engine_options.nvme_budget_bytes};
    const auto stats = engine_ ? engine_->memory_manager().stats() : ResidencyStats{};
    const auto sched = engine_ ? engine_->scheduler_telemetry() : SchedulerTelemetry{};
    const auto eng = engine_ ? engine_->engram_stats() : EngramStats{};
    const auto moes = engine_ ? engine_->moe_streamer_stats() : MoeStreamerStats{};
    const auto kvq = engine_ ? engine_->options().kv_quant : config_.engine_options.kv_quant;
    const std::string& spol =
        engine_ ? engine_->options().scheduler_policy : config_.engine_options.scheduler_policy;
    const bool spec_en = engine_ ? engine_->options().enable_speculative
                                 : config_.engine_options.enable_speculative;
    const bool pcache_en = engine_ ? engine_->options().enable_prefix_cache
                                   : config_.engine_options.enable_prefix_cache;
    const std::string ep = engine_ ? engine_->engram_path().string()
                                   : config_.engine_options.engram_path.string();
    oss << "{\"model_loaded\":" << (engine_ ? "true" : "false")
        << ",\"model_id\":" << json_escape(loaded_model_id_)
        << ",\"device\":" << json_escape(engine_ ? engine_->active_device_name() : "none")
        << ",\"context_limit\":" << config_.engine_options.context_limit
        << ",\"hybrid_mode\":" << (engine_ && engine_->hybrid_mode() ? "true" : "false")
        << ",\"vision_loaded\":" << (vision_ ? "true" : "false")
        << ",\"vision_model_path\":" << json_escape(vision_model_path_.string())
        << ",\"engram_loaded\":" << (eng.loaded ? "true" : "false")
        << ",\"engram_path\":" << json_escape(ep)
        << ",\"kv_quant\":" << json_escape(quant_format_name(kvq))
        << ",\"scheduler_policy\":" << json_escape(spol)
        << ",\"speculative_enabled\":" << (spec_en ? "true" : "false")
        << ",\"prefix_cache_enabled\":" << (pcache_en ? "true" : "false")
        << ",\"scheduler\":{\"vram_hits\":" << sched.vram_hits
        << ",\"ram_hits\":" << sched.ram_hits
        << ",\"nvme_misses\":" << sched.nvme_misses
        << ",\"bytes_h2d\":" << sched.bytes_transferred_h2d
        << ",\"bytes_read_nvme\":" << sched.bytes_read_nvme << "}"
        << ",\"engram\":{\"lookups\":" << eng.lookups
        << ",\"prefetches_issued\":" << eng.prefetches_issued
        << ",\"prefetch_completed\":" << eng.prefetch_completed
        << ",\"ram_hits\":" << eng.ram_hits
        << ",\"vram_hits\":" << eng.vram_hits
        << ",\"nvme_reads\":" << eng.nvme_reads
        << ",\"table_ram_bytes\":" << eng.table_ram_bytes
        << ",\"table_vram_bytes\":" << eng.table_vram_bytes
        << ",\"table_nvme_bytes\":" << eng.table_nvme_bytes
        << ",\"last_gate_alpha\":" << eng.last_gate_alpha << "}"
        << ",\"moe_streamer\":{\"active\":" << (moes.active ? "true" : "false")
        << ",\"vram_experts\":" << moes.vram_experts
        << ",\"ram_experts\":" << moes.ram_experts
        << ",\"nvme_experts\":" << moes.nvme_experts
        << ",\"vram_used_bytes\":" << moes.vram_used_bytes
        << ",\"ram_used_bytes\":" << moes.ram_used_bytes
        << ",\"duplicate_weight_bytes\":" << moes.duplicate_weight_bytes
        << ",\"vram_hits\":" << moes.vram_hits
        << ",\"ram_hits\":" << moes.ram_hits
        << ",\"nvme_misses\":" << moes.nvme_misses
        << ",\"h2d_transfers\":" << moes.h2d_transfers
        << ",\"prefetch_requests\":" << moes.prefetch_requests
        << ",\"prefetch_submitted\":" << moes.prefetch_submitted
        << ",\"prefetch_completed\":" << moes.prefetch_completed
        << ",\"prefetch_hits\":" << moes.prefetch_hits
        << ",\"prefetch_misses\":" << moes.prefetch_misses
        << ",\"prefetch_unused\":" << moes.prefetch_unused
        << ",\"prefetch_skipped\":" << moes.prefetch_skipped
        << ",\"d2h_evictions\":" << moes.d2h_evictions << "}"
        << ",\"budget\":{\"vram_bytes\":" << budget.vram_bytes
        << ",\"ram_bytes\":" << budget.ram_bytes
        << ",\"nvme_bytes\":" << budget.nvme_bytes << "}"
        << ",\"residency\":{\"mapped_model_bytes\":" << stats.mapped_model_bytes
        << ",\"vram_allocated_bytes\":" << stats.vram_allocated_bytes
        << ",\"ram_state_bytes\":" << stats.ram_state_bytes
        << ",\"nvme_backed_bytes\":" << stats.nvme_backed_bytes
        << ",\"duplicate_weight_bytes\":" << stats.duplicate_weight_bytes << "}}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "POST" && path == "/aether/budget") {
    auto jres = parse_json(body);
    if (!jres || !jres.value().is_object()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
      close_guard();
      return;
    }
    const JsonValue& j = jres.value();
    std::lock_guard<std::mutex> lk(engine_mu_);
    TierBudget b = engine_
                       ? engine_->memory_manager().budget()
                       : TierBudget{config_.engine_options.vram_budget_bytes,
                                    config_.engine_options.ram_budget_bytes,
                                    config_.engine_options.nvme_budget_bytes};
    if (const auto* v = j.get("vram_budget_mb"); v && v->is_number()) {
      b.vram_bytes = static_cast<uint64_t>(std::max<int64_t>(0, v->as_int())) * 1024ull * 1024ull;
    } else if (const auto* vb = j.get("vram_bytes"); vb && vb->is_number()) {
      b.vram_bytes = static_cast<uint64_t>(std::max<int64_t>(0, vb->as_int()));
    }
    if (const auto* r = j.get("ram_budget_mb"); r && r->is_number()) {
      b.ram_bytes = static_cast<uint64_t>(std::max<int64_t>(0, r->as_int())) * 1024ull * 1024ull;
    }
    if (const auto* n = j.get("nvme_budget_mb"); n && n->is_number()) {
      b.nvme_bytes = static_cast<uint64_t>(std::max<int64_t>(0, n->as_int())) * 1024ull * 1024ull;
    }
    config_.engine_options.vram_budget_bytes = b.vram_bytes;
    config_.engine_options.ram_budget_bytes = b.ram_bytes;
    config_.engine_options.nvme_budget_bytes = b.nvme_bytes;
    if (engine_) engine_->set_tier_budget(b);
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"budget\":{\"vram_bytes\":" << b.vram_bytes
        << ",\"ram_bytes\":" << b.ram_bytes
        << ",\"nvme_bytes\":" << b.nvme_bytes << "}}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "POST" && path == "/aether/unload") {
    {
      std::lock_guard<std::mutex> clk(cancel_mu_);
      if (active_cancel_) active_cancel_->store(true, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(engine_mu_);
    engine_.reset();
    loaded_model_id_.clear();
    loaded_model_path_.clear();
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", "{\"status\":\"unloaded\"}");
    close_guard();
    return;
  }

  if (method == "POST" && path == "/aether/vision") {
    auto jres = parse_json(body);
    if (!jres || !jres.value().is_object()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
      close_guard();
      return;
    }
    const JsonValue& j = jres.value();
    const auto* av = j.get("action");
    const std::string action = (av && av->is_string()) ? to_lower_ascii(av->as_string()) : "attach";
    std::lock_guard<std::mutex> lk(engine_mu_);
    if (action == "detach") {
      vision_.reset();
      vision_model_path_.clear();
      send_http_response(sock, 200, "OK", "application/json; charset=utf-8",
                         "{\"status\":\"detached\",\"vision_loaded\":false}");
      close_guard();
      return;
    }
    const auto* pv = j.get("path");
    std::filesystem::path vpath = (pv && pv->is_string()) ? std::filesystem::path(pv->as_string()) : std::filesystem::path{};
    if (vpath.empty()) {
      vision_ = VisionEncoder::create_default();
      vision_model_path_ = "<builtin-patch-encoder>";
    } else {
      auto v_res = VisionEncoder::load(vpath);
      if (!v_res) {
        send_json_error(sock, 400, "Bad Request", "vision_load_error", v_res.status().message);
        close_guard();
        return;
      }
      vision_ = std::move(v_res.value());
      vision_model_path_ = vpath;
    }
    std::ostringstream oss;
    oss << "{\"status\":\"attached\",\"vision_loaded\":true,\"has_projector_weights\":"
        << (vision_->has_projector_weights() ? "true" : "false")
        << ",\"vision_model_path\":" << json_escape(vision_model_path_.string()) << "}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "POST" && path == "/aether/engram") {
    auto jres = parse_json(body);
    if (!jres || !jres.value().is_object()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
      close_guard();
      return;
    }
    const JsonValue& j = jres.value();
    const auto* av = j.get("action");
    const std::string action = (av && av->is_string()) ? to_lower_ascii(av->as_string()) : "attach";
    std::lock_guard<std::mutex> lk(engine_mu_);
    if (action == "detach") {
      config_.engine_options.engram_path.clear();
      if (engine_) engine_->detach_engram();
      send_http_response(sock, 200, "OK", "application/json; charset=utf-8",
                         "{\"status\":\"detached\",\"engram_loaded\":false}");
      close_guard();
      return;
    }
    const auto* pv = j.get("path");
    std::filesystem::path epath =
        (pv && pv->is_string()) ? std::filesystem::path(pv->as_string()) : std::filesystem::path{};
    if (epath.empty()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Missing 'path' for engram attach");
      close_guard();
      return;
    }
    uint64_t ram_b = config_.engine_options.engram_ram_budget_bytes;
    uint64_t vram_b = config_.engine_options.engram_vram_budget_bytes;
    if (const auto* r = j.get("ram_budget_mb"); r && r->is_number()) {
      ram_b = static_cast<uint64_t>(std::max<int64_t>(0, r->as_int())) * 1024ull * 1024ull;
    }
    if (const auto* v = j.get("vram_budget_mb"); v && v->is_number()) {
      vram_b = static_cast<uint64_t>(std::max<int64_t>(0, v->as_int())) * 1024ull * 1024ull;
    }
    config_.engine_options.engram_path = epath;
    config_.engine_options.engram_ram_budget_bytes = ram_b;
    config_.engine_options.engram_vram_budget_bytes = vram_b;
    if (!engine_) {
      send_json_error(sock, 409, "Conflict", "no_model_loaded",
                      "Load a model before attaching a standalone Engram");
      close_guard();
      return;
    }
    Status est = engine_->attach_engram(epath, ram_b, vram_b);
    if (!est) {
      send_json_error(sock, 400, "Bad Request", "engram_load_error", est.message);
      close_guard();
      return;
    }
    const auto es = engine_->engram_stats();
    std::ostringstream oss;
    oss << "{\"status\":\"attached\",\"engram_loaded\":true,\"engram_path\":"
        << json_escape(epath.string()) << ",\"table_ram_bytes\":" << es.table_ram_bytes
        << ",\"table_vram_bytes\":" << es.table_vram_bytes
        << ",\"table_nvme_bytes\":" << es.table_nvme_bytes << "}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "POST" && path == "/aether/load") {
    auto jres = parse_json(body);
    if (!jres || !jres.value().is_object()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
      close_guard();
      return;
    }
    const JsonValue& j = jres.value();
    const JsonValue* mv = j.get("model");
    if (!mv || !mv->is_string() || mv->as_string().empty()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Missing 'model' field");
      close_guard();
      return;
    }
    std::filesystem::path target_model(mv->as_string());
    if (target_model.is_relative() && !config_.models_dir.empty()) {
      target_model = config_.models_dir / target_model;
    }

    EngineOptions opts = config_.engine_options;
    if (const auto* dv = j.get("device"); dv && dv->is_string()) {
      const std::string d = to_lower_ascii(dv->as_string());
      if (d == "cpu") opts.device = DeviceSelection::Cpu;
      else if (d == "cuda") opts.device = DeviceSelection::Cuda;
      else if (d == "metal") opts.device = DeviceSelection::Metal;
      else if (d == "hip") opts.device = DeviceSelection::Hip;
      else if (d == "vulkan") opts.device = DeviceSelection::Vulkan;
      else opts.device = DeviceSelection::Auto;
    }
    if (const auto* cv = j.get("ctx"); cv && cv->is_number()) {
      opts.context_limit = static_cast<int32_t>(std::max<int64_t>(16, cv->as_int()));
    }
    if (const auto* tv = j.get("threads"); tv && tv->is_number()) {
      opts.num_threads = static_cast<size_t>(std::max<int64_t>(0, tv->as_int()));
    }
    if (const auto* bv = j.get("vram_budget_mb"); bv && bv->is_number()) {
      opts.vram_budget_bytes = static_cast<uint64_t>(std::max<int64_t>(0, bv->as_int())) * 1024ull * 1024ull;
    }

    {
      std::lock_guard<std::mutex> clk(cancel_mu_);
      if (active_cancel_) active_cancel_->store(true, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(engine_mu_);
    Status st = load_model_locked(target_model, opts, mv->as_string());
    if (!st) {
      send_json_error(sock, 400, "Bad Request", "model_load_error", st.message);
      close_guard();
      return;
    }
    std::ostringstream oss;
    oss << "{\"status\":\"loaded\",\"model\":" << json_escape(loaded_model_id_)
        << ",\"device\":" << json_escape(engine_->active_device_name()) << "}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "POST" && path == "/tokenize") {
    auto jres = parse_json(body);
    if (!jres || !jres.value().is_object()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
      close_guard();
      return;
    }
    const JsonValue& j = jres.value();
    std::string text;
    if (const auto* c = j.get("content"); c && c->is_string()) text = c->as_string();
    else if (const auto* t = j.get("text"); t && t->is_string()) text = t->as_string();

    std::lock_guard<std::mutex> lk(engine_mu_);
    if (!engine_ || !engine_->has_tokenizer()) {
      send_json_error(sock, 503, "Service Unavailable", "server_error",
                      "No model/tokenizer loaded");
      close_guard();
      return;
    }
    auto enc = engine_->tokenizer().encode(text);
    if (!enc) {
      send_json_error(sock, 400, "Bad Request", "tokenization_error", enc.status().message);
      close_guard();
      return;
    }
    std::ostringstream oss;
    oss << "{\"tokens\":[";
    for (size_t i = 0; i < enc.value().size(); ++i) {
      if (i > 0) oss << ",";
      oss << enc.value()[i];
    }
    oss << "]}";
    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
    close_guard();
    return;
  }

  if (method == "POST" && path == "/v1/chat/completions") {
    auto jres = parse_json(body);
    if (!jres || !jres.value().is_object()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
      close_guard();
      return;
    }
    const JsonValue& j = jres.value();
    const JsonValue* msgs_v = j.get("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error",
                      "Field 'messages' must be a non-empty array");
      close_guard();
      return;
    }

    const bool stream = j.get("stream") && j.get("stream")->as_bool(false);
    int32_t max_tokens = 256;
    if (j.get("max_tokens") && j.get("max_completion_tokens")) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Specify only one token limit");
      close_guard();
      return;
    }
    const auto* limit = j.get("max_tokens");
    if (!limit) limit = j.get("max_completion_tokens");
    if (limit) {
      if (!limit->is_int() || limit->as_int() < 1 || limit->as_int() > INT32_MAX) {
        send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Invalid token limit");
        close_guard();
        return;
      }
      max_tokens = static_cast<int32_t>(limit->as_int());
    }

    SamplingParams sp;
    if (const auto* tv = j.get("temperature"); tv && tv->is_number()) {
      sp.temperature = static_cast<float>(tv->as_double(0.7));
    } else {
      sp.temperature = 0.7f;
    }
    if (const auto* tk = j.get("top_k"); tk && tk->is_number()) {
      sp.top_k = static_cast<int32_t>(tk->as_int(40));
    }
    if (const auto* tp = j.get("top_p"); tp && tp->is_number()) {
      sp.top_p = static_cast<float>(tp->as_double(0.9));
    }
    if (const auto* mp = j.get("min_p"); mp && mp->is_number()) {
      sp.min_p = static_cast<float>(mp->as_double(0.0));
    }
    if (const auto* rp = j.get("repeat_penalty"); rp && rp->is_number()) {
      sp.repeat_penalty = static_cast<float>(rp->as_double(1.0));
    }
    if (const auto* sv = j.get("seed"); sv && sv->is_number()) {
      sp.seed = static_cast<uint64_t>(std::max<int64_t>(0, sv->as_int(42)));
    }

    std::vector<std::string> stop_seqs;
    if (const auto* stv = j.get("stop")) {
      if (stv->is_string() && !stv->as_string().empty()) {
        stop_seqs.push_back(stv->as_string());
      } else if (stv->is_array()) {
        for (const auto& s : stv->as_array()) {
          if (s.is_string() && !s.as_string().empty()) stop_seqs.push_back(s.as_string());
        }
      }
    }
    for (const auto& default_stop : chat_template_stop_sequences(chat_template_family_)) {
      if (std::find(stop_seqs.begin(), stop_seqs.end(), default_stop) == stop_seqs.end()) {
        stop_seqs.push_back(default_stop);
      }
    }

    ToolPolicy policy;
    auto reject = [&](const std::string& error) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", error);
      close_guard();
    };
    if (auto error = policy.configure(j); !error.empty()) return reject(error);
    std::string extra_system = policy.instruction;
    bool json_mode = false;
    bool json_schema_mode = false;
    const JsonValue* schema_v = nullptr;
    if (const auto* rf = j.get("response_format"); rf && rf->is_object()) {
      const auto* rft = rf->get("type");
      if (rft && rft->is_string() &&
          (rft->as_string() == "json_object" || rft->as_string() == "json_schema")) {
        json_mode = true;
        if (rft->as_string() == "json_schema") {
          json_schema_mode = true;
          if (const auto* js_obj = rf->get("json_schema"); js_obj && js_obj->is_object()) {
            schema_v = js_obj->get("schema");
          }
          if (!schema_v) schema_v = rf->get("schema");
        }
        extra_system += "Respond strictly with a single valid JSON object and no surrounding markdown.";
      }
    }

    policy.json_response = json_mode;
    if (policy.required && json_mode) return reject("Conflicting response_format and tool_choice");
    std::lock_guard<std::mutex> lk(engine_mu_);
    if (!engine_ || !engine_->has_tokenizer()) {
      send_json_error(sock, 503, "Service Unavailable", "server_error",
                      "No model/tokenizer loaded");
      close_guard();
      return;
    }

    std::unique_ptr<JsonConstraint> active_constraint;
    std::optional<JsonValue> synthesized_tool_schema;
    if (json_schema_mode && schema_v && schema_v->is_object()) {
      auto cres = JsonConstraint::from_json_schema(engine_->tokenizer(), *schema_v);
      if (!cres) {
        send_json_error(sock, 400, "Bad Request", "invalid_request_error", cres.status().message);
        close_guard();
        return;
      }
      active_constraint = std::move(cres.value());
    } else if (json_mode) {
      auto cres = JsonConstraint::from_json_object(engine_->tokenizer());
      if (!cres) {
        send_json_error(sock, 400, "Bad Request", "invalid_request_error", cres.status().message);
        close_guard();
        return;
      }
      active_constraint = std::move(cres.value());
    } else if (policy.required) {
      std::vector<std::string> allowed_names;
      // The decoder supports one arguments schema per envelope. Never broaden
      // distinct contracts to an unconstrained object when the name is undecided.
      std::string matched_params_json;
      for (const auto& [name, fn] : policy.functions) {
        if (!policy.allows(name)) continue;
        JsonObject schema;
        if (auto* params = fn->get("parameters")) schema = params->as_object();
        schema.try_emplace("type", JsonValue{std::string("object")});
        auto normalized = serialize_json_compact(JsonValue{std::move(schema)});
        if (!allowed_names.empty() && normalized != matched_params_json)
          return reject("Distinct required tool schemas need a named tool_choice");
        matched_params_json = std::move(normalized);
        allowed_names.push_back(name);
      }
      if (!allowed_names.empty()) {
        std::ostringstream ss;
        ss << "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"enum\":[";
        for (size_t i = 0; i < allowed_names.size(); ++i) {
          if (i > 0) ss << ",";
          ss << json_escape(allowed_names[i]);
        }
        ss << "]},\"arguments\":" << matched_params_json
           << "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}";
        auto parsed_schema = parse_json(ss.str());
        if (!parsed_schema) return reject("Invalid tool schema");
        {
          synthesized_tool_schema = std::move(parsed_schema.value());
          auto cres =
              JsonConstraint::from_json_schema(engine_->tokenizer(), *synthesized_tool_schema);
          if (!cres) return reject(cres.status().message);
          active_constraint = std::move(cres.value());
        }
      }
    }

    // Build model-aware chat prompt (evaluating any attached multimodal image_url payloads cleanly).
    const int32_t image_pad_id = engine_->tokenizer().find_token_id("<|image_pad|>");
    const int32_t vision_start_id = engine_->tokenizer().find_token_id("<|vision_start|>");
    const int32_t vision_end_id = engine_->tokenizer().find_token_id("<|vision_end|>");
    const bool use_vit_embeds =
        vision_ && vision_->is_full_vit() &&
        vision_->projection_dim() == engine_->config().hidden_size &&
        image_pad_id >= 0 && vision_start_id >= 0 && vision_end_id >= 0;

    std::vector<VisionFeatures> attached_visions;
    std::vector<ChatMessage> chat_msgs;
    if (!extra_system.empty()) {
      chat_msgs.push_back(ChatMessage{"system", extra_system});
    }
    ToolHistory history;
    for (const auto& m : msgs_v->as_array()) {
      if (!m.is_object()) return reject("Invalid message");
      const auto role = field(m, "role");
      if (role != "system" && role != "user" && role != "assistant" && role != "tool")
        return reject("Expected message role system, user, assistant or tool");
      auto cres = extract_message_text_multimodal(m, vision_, use_vit_embeds, &attached_visions);
      if (!cres) {
        send_json_error(sock, 400, "Bad Request", "invalid_request_error", cres.status().message);
        close_guard();
        return;
      }
      if (auto error = history.append(m, role, std::move(cres.value()), chat_msgs); !error.empty())
        return reject(error);
    }
    if (!history.pending.empty()) return reject("Missing tool results");
    PromptCacheOptions cache;
    if (const auto* flag = j.get("cache_prompt")) {
      if (!flag->is_bool()) return reject("cache_prompt must be boolean");
      cache.enabled = flag->as_bool();
    }
    cache.advance_checkpoint = true;
    cache.scope.model = j.get("model") ? field(j, "model") : loaded_model_id_;
    for (const auto& msg : chat_msgs) {
      if (msg.role == "system") cache.scope.systems.push_back(msg.content);
    }
    const std::string prompt_str = format_chat_prompt(chat_template_family_, chat_msgs, true);

    auto enc_res = engine_->tokenizer().encode(prompt_str);
    if (!enc_res) {
      send_json_error(sock, 400, "Bad Request", "tokenization_error", enc_res.status().message);
      close_guard();
      return;
    }
    std::vector<int32_t> prompt_tokens = std::move(enc_res.value());
    if (prompt_tokens.empty()) prompt_tokens.push_back(0);
    // Use the active engine after any /aether/load. Subtract only after checking
    // the tokenized prompt, including template, tools and image placeholders.
    const int32_t context = engine_->options().context_limit;
    if (context <= 0 || prompt_tokens.size() >= static_cast<size_t>(context)) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Prompt fills the context window");
      close_guard();
      return;
    }
    const int32_t available = context - static_cast<int32_t>(prompt_tokens.size());
    if (limit && max_tokens > available) {
      send_json_error(sock, 400, "Bad Request", "invalid_request_error", "Requested tokens exceed remaining context");
      close_guard();
      return;
    }
    max_tokens = std::min(max_tokens, available);

    std::optional<MultimodalInput> mm_input;
    if (!attached_visions.empty()) {
      MultimodalInput mmi;
      mmi.tokens = prompt_tokens;
      size_t cursor = 0;
      for (auto& vf : attached_visions) {
        while (cursor < prompt_tokens.size() && prompt_tokens[cursor] != image_pad_id) {
          ++cursor;
        }
        if (cursor + static_cast<size_t>(vf.num_patches) > prompt_tokens.size()) {
          send_json_error(sock, 500, "Internal Server Error", "vision_error",
                          "Failed to align image_pad tokens with encoded ViT features");
          close_guard();
          return;
        }
        mmi.images.push_back(MultimodalImageSpan{
            cursor, vf.num_patches, vf.merged_h, vf.merged_w, std::move(vf.patch_embeddings)});
        cursor += static_cast<size_t>(vf.num_patches);
      }
      mm_input = std::move(mmi);
    }

    std::atomic<bool> cancel_flag{false};
    {
      std::lock_guard<std::mutex> clk(cancel_mu_);
      active_cancel_ = &cancel_flag;
    }
    auto clear_cancel = [&]() {
      std::lock_guard<std::mutex> clk(cancel_mu_);
      if (active_cancel_ == &cancel_flag) active_cancel_ = nullptr;
    };

    const int64_t created_ts = unix_timestamp_now();
    const std::string req_id = "chatcmpl-aether-" + std::to_string(created_ts);
    const std::string model_name = loaded_model_id_.empty() ? "aether-model" : loaded_model_id_;

    if (stream) {
      const std::string sse_head =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream; charset=utf-8\r\n"
          "Cache-Control: no-cache\r\n"
          "Connection: close\r\n\r\n";
      if (!send_all(sock, sse_head)) {
        clear_cancel();
        close_guard();
        return;
      }

      // Role delta.
      {
        std::ostringstream chunk;
        chunk << "data: {\"id\":" << json_escape(req_id)
              << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
              << ",\"model\":" << json_escape(model_name)
              << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        if (!send_all(sock, chunk.str())) {
          clear_cancel();
          close_guard();
          return;
        }
      }

      bool disconnected = false;
      bool stop_hit = false;
      AssistantStream parser(&policy);
      std::string pending;
      int32_t emitted_tokens = 0;

      auto send_delta = [&](const std::string& fields) {
        if (disconnected) return;
        std::ostringstream chunk;
        chunk << "data: {\"id\":" << json_escape(req_id)
              << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
              << ",\"model\":" << json_escape(model_name)
              << ",\"choices\":[{\"index\":0,\"delta\":{" << fields
              << "},\"finish_reason\":null}]}\n\n";
        if (!send_all(sock, chunk.str())) {
          disconnected = true;
          cancel_flag.store(true, std::memory_order_release);
        }
      };

      auto emit = [&](std::string_view piece, bool thinking) {
        if (!piece.empty())
          send_delta(std::string(thinking ? "\"reasoning_content\":" : "\"content\":") + json_escape(piece));
      };
      auto emit_call = [&](const auto& call, size_t index) {
        send_delta("\"tool_calls\":[{\"index\":" + std::to_string(index) + "," + call_json(call) + "}]");
      };

      auto on_tok = [&](int32_t tok, std::string_view piece) {
        if (disconnected || stop_hit || engine_->config().is_eos(tok)) return;
        ++emitted_tokens;
        pending.append(piece);
        size_t cut = std::string::npos;
        size_t hold = 0;
        for (const auto& stop : stop_seqs) {
          if (stop.empty()) continue;
          cut = std::min(cut, pending.find(stop));
          // A suffix may become a complete stop on a later token.
          for (size_t n = std::min(pending.size(), stop.size() - 1); n > hold; --n) {
            if (pending.compare(pending.size() - n, n, stop, 0, n) == 0) {
              hold = n;
              break;
            }
          }
        }
        if (cut != std::string::npos) {
          stop_hit = true;
          if (mm_input) cancel_flag.store(true, std::memory_order_release);
          parser.feed(std::string_view(pending).substr(0, cut), true, emit, emit_call);
          pending.clear();
          return;
        }
        const size_t ready = pending.size() - hold;
        parser.feed(std::string_view(pending).substr(0, ready), false, emit, emit_call);
        pending.erase(0, ready);
      };

      auto gen_res =
          mm_input
              ? engine_->generate_multimodal(*mm_input, max_tokens, sp, on_tok, &cancel_flag,
                                             active_constraint.get())
              : engine_->generate(prompt_tokens, max_tokens, sp, on_tok, &cancel_flag,
                                  active_constraint.get(), std::move(cache), &stop_hit);
      if (gen_res && !disconnected && !stop_hit) parser.feed(pending, true, emit, emit_call);
      clear_cancel();

      if (disconnected) {
        close_guard();
        return;
      }
      if (!gen_res && !(stop_hit && gen_res.status().code == ErrorCode::Cancelled)) {
        std::ostringstream err_evt;
        err_evt << "data: {\"error\":{\"message\":" << json_escape(gen_res.status().message)
                << "}}\n\ndata: [DONE]\n\n";
        (void)send_all(sock, err_evt.str());
        close_guard();
        return;
      }

      const char* finish_reason = "stop";
      if ((!active_constraint || !active_constraint->is_closed()) && gen_res &&
          !gen_res.value().generated_tokens.empty() &&
          static_cast<int32_t>(gen_res.value().generated_tokens.size()) >= max_tokens &&
          !engine_->config().is_eos(gen_res.value().generated_tokens.back()) && !stop_hit) {
        finish_reason = "length";
      }

      if (parser.count()) finish_reason = "tool_calls";
      const size_t completion_tok_n =
          gen_res ? gen_res.value().generated_tokens.size() : static_cast<size_t>(emitted_tokens);
      const double prefill_ms = gen_res ? gen_res.value().prefill_ms : 0.0;
      const double decode_ms = gen_res ? gen_res.value().decode_ms : 0.0;
      const double prefill_tps = gen_res ? gen_res.value().prefill_tok_per_sec : 0.0;
      const double decode_tps = gen_res ? gen_res.value().decode_tok_per_sec : 0.0;
      const double ttft_ms = gen_res ? gen_res.value().ttft_ms : 0.0;
      const int32_t cache_n = gen_res ? gen_res.value().prefix_cache_hit_tokens : 0;

      std::ostringstream tail;
      tail << "data: {\"id\":" << json_escape(req_id)
           << ",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
           << ",\"model\":" << json_escape(model_name)
           << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
           << json_escape(finish_reason) << "}]"
           << ",\"usage\":{\"prompt_tokens\":" << prompt_tokens.size()
           << ",\"completion_tokens\":" << completion_tok_n
           << ",\"total_tokens\":" << (prompt_tokens.size() + completion_tok_n) << "}"
           << ",\"timings\":{\"prompt_n\":" << prompt_tokens.size()
           << ",\"cache_n\":" << cache_n
           << ",\"prompt_ms\":" << prefill_ms
           << ",\"prompt_per_second\":" << prefill_tps
           << ",\"predicted_n\":" << completion_tok_n
           << ",\"predicted_ms\":" << decode_ms
           << ",\"predicted_per_second\":" << decode_tps
           << ",\"ttft_ms\":" << ttft_ms << "}}\n\n"
           << "data: [DONE]\n\n";
      (void)send_all(sock, tail.str());
      close_guard();
      return;
    }

    // Non-streaming chat completion.
    bool stop_hit = false;
    size_t observed_tokens = 0;
    std::string raw_accum;
    auto on_tok = [&](int32_t tok, std::string_view piece) {
      if (stop_hit || engine_->config().is_eos(tok)) return;
      ++observed_tokens;
      raw_accum.append(piece);
      for (const auto& s : stop_seqs) {
        if (raw_accum.find(s) != std::string::npos) {
          stop_hit = true;
          if (mm_input) cancel_flag.store(true, std::memory_order_release);
          return;
        }
      }
    };

    auto gen_res =
        mm_input
            ? engine_->generate_multimodal(*mm_input, max_tokens, sp, on_tok, &cancel_flag,
                                           active_constraint.get())
            : engine_->generate(prompt_tokens, max_tokens, sp, on_tok, &cancel_flag,
                                active_constraint.get(), std::move(cache), &stop_hit);
    clear_cancel();

    if (!gen_res && !(stop_hit && gen_res.status().code == ErrorCode::Cancelled)) {
      send_json_error(sock, 500, "Internal Server Error", "inference_error",
                      gen_res.status().message);
      close_guard();
      return;
    }

    std::string raw_output = gen_res ? gen_res.value().generated_text : raw_accum;
    for (const auto& s : stop_seqs) {
      const size_t cut = raw_output.find(s);
      if (cut != std::string::npos) raw_output.resize(cut);
    }

    auto parsed = collect_output(raw_output, &policy);
    const bool has_tools = !parsed.tool_calls.empty();
    const char* finish_reason = has_tools ? "tool_calls" : "stop";
    const bool constraint_closed = (active_constraint != nullptr && active_constraint->is_closed());
    if (!has_tools && !constraint_closed && gen_res && !gen_res.value().generated_tokens.empty() &&
        static_cast<int32_t>(gen_res.value().generated_tokens.size()) >= max_tokens &&
        !engine_->config().is_eos(gen_res.value().generated_tokens.back()) && !stop_hit) {
      finish_reason = "length";
    }

    bool json_valid = true;
    if (json_mode) {
      auto chk = parse_json(parsed.content);
      json_valid = chk.is_ok();
    }

    const size_t comp_tokens = gen_res ? gen_res.value().generated_tokens.size() : observed_tokens;
    const double prefill_ms = gen_res ? gen_res.value().prefill_ms : 0.0;
    const double decode_ms = gen_res ? gen_res.value().decode_ms : 0.0;
    const double prefill_tps = gen_res ? gen_res.value().prefill_tok_per_sec : 0.0;
    const double decode_tps = gen_res ? gen_res.value().decode_tok_per_sec : 0.0;
    const double ttft_ms = gen_res ? gen_res.value().ttft_ms : 0.0;
    const int32_t cache_n = gen_res ? gen_res.value().prefix_cache_hit_tokens : 0;

    std::ostringstream resp;
    resp << "{\"id\":" << json_escape(req_id)
         << ",\"object\":\"chat.completion\",\"created\":" << created_ts
         << ",\"model\":" << json_escape(model_name)
         << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
         << (parsed.content.empty() && has_tools ? "null" : json_escape(parsed.content));
    if (!parsed.reasoning_content.empty()) {
      resp << ",\"reasoning_content\":" << json_escape(parsed.reasoning_content);
    }
    if (has_tools) {
      resp << ",\"tool_calls\":[";
      for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
        if (i > 0) resp << ",";
        resp << "{" << call_json(parsed.tool_calls[i]) << "}";
      }
      resp << "]";
    }
    resp << "},\"finish_reason\":" << json_escape(finish_reason) << "}]"
         << ",\"usage\":{\"prompt_tokens\":" << prompt_tokens.size()
         << ",\"completion_tokens\":" << comp_tokens
         << ",\"total_tokens\":" << (prompt_tokens.size() + comp_tokens) << "}"
         << ",\"timings\":{\"prompt_n\":" << prompt_tokens.size()
         << ",\"cache_n\":" << cache_n
         << ",\"prompt_ms\":" << prefill_ms
         << ",\"prompt_per_second\":" << prefill_tps
         << ",\"predicted_n\":" << comp_tokens
         << ",\"predicted_ms\":" << decode_ms
         << ",\"predicted_per_second\":" << decode_tps
         << ",\"ttft_ms\":" << ttft_ms << "}";
    if (json_mode) {
      resp << ",\"json_valid\":" << (json_valid ? "true" : "false");
    }
    resp << "}";

    send_http_response(sock, 200, "OK", "application/json; charset=utf-8", resp.str());
    close_guard();
    return;
  }

  send_json_error(sock, 404, "Not Found", "invalid_request_error",
                  "Unknown endpoint: " + method + " " + path);
  close_guard();
}

}  // namespace aether
