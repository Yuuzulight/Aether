// Invoked by test_full_lora.py. Write raw logits to preserve every bit.
#include <fstream>
#include <iostream>
#include "aether/runtime/engine.hpp"

using namespace aether;

int main(int argc, char** argv) {
  if (argc < 4) return 1;
  EngineOptions options;
  options.context_limit = 128;
  const bool cuda = std::string(argv[1]) == "cuda";
  options.device = cuda ? DeviceSelection::Cuda : DeviceSelection::Cpu;
  auto loaded = InferenceEngine::load(argv[2], options);
  if (!loaded) {
    std::cerr << loaded.status().to_string();
    return 2;
  }
  auto& engine = *loaded.value();
  if (engine.using_cuda() != cuda) return 3;
  std::vector<std::filesystem::path> paths(argv + 4, argv + argc);
  auto status = engine.register_loras(paths);
  if (!status) {
    std::cerr << status.to_string();
    return 4;
  }
  std::ofstream file(argv[3], std::ios::binary);
  auto run = [&]() {
    for (auto tokens : {std::vector<int32_t>{11, 4, 35, 72}, std::vector<int32_t>{72}}) {
      auto logits = engine.forward(tokens);
      if (!logits) {
        std::cerr << logits.status().to_string();
        return false;
      }
      file.write(reinterpret_cast<const char*>(logits.value().data()), logits.value().size()*sizeof(float));
    }
    return file.good();
  };
  if (!run()) return 5;
  if (paths.empty()) return 0;
  if (cuda && (engine.decode_stats().captures != 1 || engine.decode_stats().launches != 1)) return 6;
  std::vector<float> scales(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) {
    scales[i] = 0.75f;
    if (!engine.set_lora_scales(scales) || !run()) return 7;
    scales[i] = 0;
  }
  for (int repeat = 0; repeat < 2; ++repeat) {
    scales.front() = -0.5f;
    scales.back() = 1.25f;
    if (!engine.set_lora_scales(scales) || !run()) return 8;
    if (engine.set_lora_scales({}) || !run()) return 9;
    std::fill(scales.begin(), scales.end(), 0.f);
    if (!engine.set_lora_scales(scales) || !run()) return 10;
  }
  if (cuda && (engine.decode_stats().captures != 1 || engine.decode_stats().launches != 3)) return 11;
  return 0;
}
