#pragma once

#include <cstdlib>
#include <string_view>

namespace aether::testing {

inline bool aether_skip_gpu_tests() {
#ifdef _WIN32
  char* buf = nullptr;
  size_t len = 0;
  bool skip = false;
  if (_dupenv_s(&buf, &len, "AETHER_SKIP_GPU_TESTS") == 0 && buf != nullptr) {
    skip = (std::string_view(buf) == "1");
    std::free(buf);
  }
  return skip;
#else
  const char* v = std::getenv("AETHER_SKIP_GPU_TESTS");
  return v != nullptr && std::string_view(v) == "1";
#endif
}

}  // namespace aether::testing
