#include "aether/backend/cuda_backend.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
using namespace aether;
using Clock = std::chrono::steady_clock;
#define CHECK(x) if (!(x)) {std::cerr << #x << " failed\n"; return 1;}
int main(int argc, char** argv) {
  CHECK(argc == 3);
  auto gpu = CudaBackend::create();
  CHECK(gpu);
  auto file = GgufFile::open(argv[1]);
  CHECK(file);
  auto cfg = ModelConfig::load_from_gguf(*file.value());
  CHECK(cfg);
  auto model = CudaModelRunner::create_from_gguf(*gpu.value(), cfg.value(), *file.value(), 128);
  CHECK(model);
  auto& runner = *model.value();
  std::vector<float> logits(cfg.value().vocab_size);
  std::ofstream output(argv[2], std::ios::binary);
  for (int run = 0; run < 4; ++run) {
    runner.reset_kv();
    int token = 9707;
    auto start = Clock::now();
    std::vector<int> ids;
    for (int pos = 0; pos < 33; ++pos) {
      auto status = runner.forward_token(token, pos, logits);
      CHECK(status);
      token = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
      ids.push_back(token);
      if (run == 0) output.write(reinterpret_cast<char*>(logits.data()), logits.size()*4);
      if (!pos) {
        std::cout << "first_ms " << std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        start = Clock::now();
      }
    }
    std::cout << " tok/s " << 32/std::chrono::duration<double>(Clock::now()-start).count() << " ids";
    for (int id : ids) std::cout << ' ' << id;
    std::cout << std::endl;
  }
#ifdef GRAPH_STATS
  auto s = runner.decode_stats();
  std::cout << "captures launches qkv gate_up capture_ms " << s.captures << ' ' << s.launches << ' ' << s.qkv << ' ' << s.gate_up << ' ' << s.capture_ms << std::endl;
#endif
  CHECK(output);
}
