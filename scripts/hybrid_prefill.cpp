#include "aether/runtime/engine.hpp"
#include <chrono>
#include <iostream>

using namespace aether;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  EngineOptions opts;
  opts.context_limit = 128;
  opts.device = DeviceSelection::Cuda;
  opts.num_threads = 2;
  auto engine = InferenceEngine::load(argv[1], opts);
  if (!engine) {
    std::cerr << engine.status().message;
    return 1;
  }
  if (!engine.value()->using_cuda()) return 1;
  for (int run = 0; run < 4; ++run) {
    std::vector<int32_t> prompt;
    for (int i = 0; i < 65; ++i) prompt.push_back(1000 + i + run);
    for (int suffix : {0, 7, 11}) {
      auto ids = prompt;
      for (int i = 0; i < suffix; ++i) ids.push_back(2000 + suffix + i);
      double first = -1;
      auto start = Clock::now();
      auto result = engine.value()->generate(ids, 3, {}, [&](int32_t, std::string_view) {
        if (first < 0) first = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
      });
      if (!result) {
        std::cerr << result.status().message;
        return 1;
      }
      auto& r = result.value();
      std::cout << run << " len " << ids.size() << " hits " << r.prefix_cache_hit_tokens
                << " prefill_tps " << r.prefill_tok_per_sec << " first_ms " << first
                << " engine_ms " << r.ttft_ms << " ids";
      for (int id : r.generated_tokens) std::cout << ' ' << id;
      std::cout << std::endl;
    }
  }
}
