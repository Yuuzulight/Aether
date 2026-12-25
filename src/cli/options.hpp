#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cli {
inline bool among(std::string_view value, std::initializer_list<std::string_view> choices) {
  for (auto choice : choices) if (choice == value) return true;
  return false;
}

inline void unknown(const std::string& arg) {
  throw std::invalid_argument("Unknown argument " + arg + ". Run aether-cli --help.");
}

inline std::string value(std::string flag, int& i, int argc, char** argv) {
  const bool literal = among(flag, {"--prompt", "--model-id", "--api-key", "--tensor"});
  if (i + 1 >= argc || (!literal && std::string_view(argv[i + 1]).starts_with("--")))
    throw std::invalid_argument("Missing value for " + flag);
  std::string v = argv[++i];
  if (v.empty() && flag != "--prompt") throw std::invalid_argument("Empty value for " + flag);
  const auto invalid = [&] { throw std::invalid_argument("Invalid value for " + flag + ". See --help."); };
  if (flag == "--device" && !among(v, {"auto","cpu","cuda","metal","hip","vulkan"})) invalid();
  if (flag == "--scheduler" && !among(v, {"predictive","lru","lfu","cost_aware","static"})) invalid();
  if (flag == "--model" || flag == "--vision-model" || flag == "--models-dir") {
    std::error_code ec;
    const auto status = std::filesystem::status(v, ec);
    if (ec || !(std::filesystem::is_directory(status) ||
                (flag != "--models-dir" && std::filesystem::is_regular_file(status))))
      throw std::invalid_argument(flag + ": check path and permissions: " + v);
  }
  const auto end = v.data() + v.size();
  if (flag.ends_with("-mb") || among(flag, {"--port","--ctx","--threads","--seed","--row",
                                           "--top-k","--max-tokens","--speculative-draft"})) {
    uint64_t n{};
    auto result = std::from_chars(v.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end) invalid();
    if (flag == "--port" && n > 65535)
      throw std::invalid_argument("--port must be 0..65535 (0 selects a free port)");
    if (flag.ends_with("-mb") && n > (UINT64_MAX >> 20)) invalid();
    if (flag == "--row" && n > INT64_MAX) invalid();
    if (among(flag, {"--ctx","--threads","--top-k","--max-tokens","--speculative-draft"}) &&
        n > INT32_MAX) invalid();
    if (!n && among(flag, {"--ctx","--speculative-draft"})) invalid();
  }
  if (among(flag, {"--temp","--top-p","--min-p","--repeat-penalty","--outliers"})) {
    float n{};
    auto result = std::from_chars(v.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(n) || n < 0 ||
        (flag == "--repeat-penalty" && !n) || (among(flag, {"--top-p","--min-p"}) && n > 1))
      invalid();
  }
  return v;
}
}  // namespace cli
