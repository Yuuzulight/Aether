#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <iostream>
#include <random>
#include "hybrid_cache.hpp"

namespace {
struct AdapterTemp {
  std::filesystem::path dir = std::filesystem::temp_directory_path() /
      ("aether-lora-" + std::to_string(std::random_device{}()));
  AdapterTemp() {
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("Temp collision");
  }
  ~AdapterTemp() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
};

struct Target { std::string name; uint64_t in, out; };

void write_pair(const std::filesystem::path& file, const Target& t) {
  std::ofstream f(file, std::ios::binary);
  auto put = [&](auto v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
  auto str = [&](std::string s) { put(uint64_t(s.size())); f << s; };
  f << "GGUF";
  put(3u); put(uint64_t(2)); put(uint64_t(1));
  str("adapter.type"); put(8u); str("lora");
  for (bool b : {false, true}) {
    str(t.name + (b ? ".weight.lora_b" : ".weight.lora_a"));
    put(2u); put(b ? uint64_t(1) : t.in); put(b ? t.out : uint64_t(1));
    put(0u); put(b ? t.in * 4 : uint64_t(0));
  }
  while (size_t(f.tellp()) % 32) f.put(0);
  for (size_t i = 0; i < t.in + t.out; ++i)
    put(0.35f * std::sin(float(i + 2) * 1.21f) + 0.1f);
}

void verify_adapters(const std::filesystem::path& model, const std::filesystem::path& dir,
                     const std::vector<Target>& targets, bool recurrent, bool gpu) {
  using namespace aether;
  std::vector<std::filesystem::path> paths;
  for (auto& t : targets) {
    paths.push_back(dir / (t.name + ".gguf"));
    write_pair(paths.back(), t);
  }
  std::vector<std::vector<float>> cpu;
  for (bool cuda : {false, true}) {
    if (cuda && !gpu) break;
    EngineOptions opts;
    opts.context_limit = 32;
    opts.num_threads = 2;
    opts.device = cuda ? DeviceSelection::Cuda : DeviceSelection::Cpu;
    auto loaded = InferenceEngine::load(model, opts);
    ASSERT_TRUE(loaded) << loaded.status().message;
    auto& e = *loaded.value();
    ASSERT_EQ(e.using_cuda(), cuda);
    auto reg = e.register_loras(paths);
    ASSERT_TRUE(reg) << reg.message;
    auto cold_opts = opts;
    cold_opts.enable_prefix_cache = false;
    auto reference = InferenceEngine::load(model, cold_opts);
    ASSERT_TRUE(reference);
    ASSERT_TRUE(reference.value()->register_loras(paths));
    auto bytes = [&] { return e.memory_manager().stats().vram_allocated_bytes; };
    const std::vector<int32_t> prompt{1,2,3,4,1,2,4,3,1};
    const int hit = static_cast<int>(prompt.size());
    auto trace = [&](InferenceEngine& engine, int expected) {
      SamplingParams sp;
      sp.temperature = 0;
      TraceLogits log;
      auto r = engine.generate(prompt, 3, sp, nullptr, nullptr, &log);
      EXPECT_TRUE(r) << r.status().message;
      if (r) EXPECT_EQ(r.value().prefix_cache_hit_tokens, expected);
      EXPECT_EQ(log.values.size(), 3u * engine.config().vocab_size);
      return log.values;
    };
    const auto baseline = trace(e, 0);
    EXPECT_EQ(trace(e, hit), baseline);
    const auto fixed = bytes();
    std::cout << (cuda ? "CUDA" : "CPU") << " fixed " << fixed << " bytes\n";
    std::vector<float> scales(paths.size());
    float max_error = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
      const auto& t = targets[i];
      SCOPED_TRACE(t.name);
      scales[i] = 1;
      auto st = e.set_lora_scales(scales);
      ASSERT_TRUE(st) << st.message;
      const auto extra = 4 * (t.in + 3 * t.out);
      if (cuda) EXPECT_EQ(bytes(), fixed + extra);
      auto active = trace(e, 0);
      ASSERT_TRUE(reference.value()->set_lora_scales(scales));
      EXPECT_EQ(trace(*reference.value(), 0), active);
      ASSERT_EQ(active.size(), baseline.size());
      auto n = e.config().vocab_size;
      EXPECT_FALSE(std::equal(active.begin(), active.begin() + n, baseline.begin()));
      EXPECT_FALSE(std::equal(active.begin() + n, active.end(), baseline.begin() + n));
      if (!cuda) cpu.push_back(active);
      else {
        ASSERT_EQ(cpu[i].size(), active.size());
        for (size_t j = 0; j < active.size(); ++j) {
          ASSERT_TRUE(std::isfinite(active[j]));
          max_error = std::max(max_error, std::abs(active[j] - cpu[i][j]));
        }
      }
      EXPECT_EQ(trace(e, hit), active);
      if (i == 0) {
        scales[i] = std::numeric_limits<float>::infinity();
        EXPECT_FALSE(e.set_lora_scales(scales));
        EXPECT_EQ(trace(e, hit), active);
        const auto invalid = dir / "absent.gguf";
        write_pair(invalid, recurrent ? Target{"blk.0.attn_q", 16, 32}
                                      : Target{"blk.0.ffn_gate", 64, 128});
        EXPECT_FALSE(e.register_loras({invalid}));
        ASSERT_EQ(e.loras().size(), paths.size());
        EXPECT_EQ(trace(e, hit), active);
        scales[i] = -0.5f;
        if (cuda) {
          e.set_tier_budget({fixed + 2 * extra - 1});
          auto fail = e.set_lora_scales(scales);
          ASSERT_FALSE(fail);
          EXPECT_EQ(fail.code, ErrorCode::OutOfMemory);
          EXPECT_EQ(bytes(), fixed + extra);
          EXPECT_EQ(e.loras()[i].scale, 1);
          EXPECT_EQ(trace(e, hit), active);
          e.set_tier_budget({fixed + 2 * extra});
          std::cout << "VRAM fixed " << fixed << " pair+scratch " << extra << " peak " << fixed + 2 * extra << '\n';
        }
        ASSERT_TRUE(e.set_lora_scales(scales));
        auto changed = trace(e, 0);
        EXPECT_NE(changed, active);
        auto fresh = InferenceEngine::load(model, opts);
        ASSERT_TRUE(fresh);
        ASSERT_TRUE(fresh.value()->register_loras(paths));
        ASSERT_TRUE(fresh.value()->set_lora_scales(scales));
        EXPECT_EQ(trace(*fresh.value(), 0), changed);
        EXPECT_EQ(trace(e, hit), changed);
        if (cuda) e.set_tier_budget({});
      }
      scales[i] = 0;
    }
    std::fill(scales.begin(), scales.end(), 0.25f);
    ASSERT_TRUE(e.set_lora_scales(scales));
    ASSERT_TRUE(reference.value()->set_lora_scales(scales));
    uint64_t weights = 0, scratch = 0;
    for (const auto& t : targets) {
      weights += t.in + t.out;
      scratch = std::max(scratch, t.out);
    }
    if (cuda) EXPECT_EQ(bytes(), fixed + 4 * (weights + 2 * scratch));
    const auto combined = trace(e, 0);
    EXPECT_EQ(combined, trace(*reference.value(), 0));
    EXPECT_NE(combined, baseline);
    EXPECT_EQ(trace(e, hit), combined);
    std::fill(scales.begin(), scales.end(), 0.f);
    ASSERT_TRUE(e.set_lora_scales(scales));
    EXPECT_EQ(bytes(), fixed);
    EXPECT_EQ(trace(e, 0), baseline);
    EXPECT_EQ(trace(e, hit), baseline);
    if (cuda) {
      std::cout << targets.size() << " targets, warm hits " << hit << ", max CPU/CUDA error " << max_error << '\n';
      EXPECT_LT(max_error, 1e-4f);
    }
  }
}
}  // namespace
