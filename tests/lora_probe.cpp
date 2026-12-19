// Invoked by test_full_lora.py. Write raw logits to preserve every bit.
#include <cstring>
#include <fstream>
#include <iostream>
#include "aether/runtime/engine.hpp"

using namespace aether;

// The Python fixture supplies F32 device embeddings, two full adapters at
// ranks 2 and 3, hidden=16, KV=8, FFN=32 and vocab=264.
static bool check_cuda_switches(InferenceEngine& engine, size_t count) {
  auto usage = [&] { return engine.memory_manager().stats().vram_allocated_bytes; };
  const auto base = usage();
  constexpr uint64_t dims = 32 + 24 + 24 + 32 + 48 + 48 + 48 + 280;
  constexpr uint64_t small = (2 * dims + 2 * 264) * sizeof(float);
  constexpr uint64_t large = (3 * dims + 2 * 264) * sizeof(float);
  const auto peak = base + small + large;
  std::vector<float> a(count), b(count), off(count);
  a.front() = 0.75f;
  b.back() = -0.5f;
  const std::vector<int32_t> token{72};
  auto same = [](const auto& x, const auto& y) {
    return x && y && x.value().size() == y.value().size() &&
        std::memcmp(x.value().data(), y.value().data(), x.value().size() * sizeof(float)) == 0;
  };

  engine.set_tier_budget({base + large, 0, 0});
  if (!engine.set_lora_scales(b)) return false;
  auto ref_b = engine.forward(token);
  if (!ref_b || usage() != base + large || !engine.set_lora_scales(off) || usage() != base)
    return false;
  if (!engine.set_lora_scales(a)) return false;
  auto ref_a = engine.forward(token);
  if (!ref_a || same(ref_a, ref_b) || usage() != base + small) return false;

  engine.set_tier_budget({peak - 1, 0, 0});
  auto rejected = engine.set_lora_scales(b);
  if (rejected.code != ErrorCode::OutOfMemory || usage() != base + small ||
      engine.loras().front().scale != a.front() || engine.loras().back().scale != 0 ||
      !same(engine.forward(token), ref_a)) return false;

  engine.set_tier_budget({peak, 0, 0});
  if (!engine.set_lora_scales(b) || !same(engine.forward(token), ref_b) ||
      usage() != base + large) return false;
  for (int i = 0; i < 64; ++i) {
    if (!engine.set_lora_scales(off) || usage() != base) return false;
    // Starting empty avoids an old cuMemFree implicitly fencing the new uploads.
    if (!engine.set_lora_scales(i % 2 ? a : b)) return false;
    auto first = engine.forward(token);
    if (!same(first, i % 2 ? ref_a : ref_b) || usage() != base + (i % 2 ? small : large))
      return false;
  }
  if (!engine.set_lora_scales(off) || usage() != base) return false;
  std::cout << "CUDA immediate activations=64 base=" << base << " A=" << small
            << " B=" << large << " rejected=" << peak - 1 << " accepted=" << peak
            << " restored=" << usage() << '\n';
  return true;
}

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
  // Each return to the base model must capture a fresh graph.
  if (cuda && (engine.decode_stats().captures != 3 || engine.decode_stats().launches != 3)) return 11;
  if (cuda && !check_cuda_switches(engine, paths.size())) return 12;
  return 0;
}
