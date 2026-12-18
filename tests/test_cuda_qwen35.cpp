#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>

#include "aether/backend/cuda_backend.hpp"
#include "hybrid_cache.hpp"
#include "test_utils.hpp"

static void check_cuda_parity(bool q8) {
  SCOPED_TRACE(q8 ? "Q8" : "F32");
  using namespace aether;
  const char* path = std::getenv("AETHER_TEST_QWEN35_Q4_K_M");
  ASSERT_TRUE(path && *path);
  ASSERT_FALSE(aether::testing::aether_skip_gpu_tests());
  {
    auto gpu = CudaBackend::create();
    ASSERT_TRUE(gpu);
    auto file = GgufFile::open(path);
    ASSERT_TRUE(file);
    auto type = file.value()->get_int("general.file_type");
    ASSERT_TRUE(type && type.value() == 15);
    auto cfg = ModelConfig::load_from_gguf(*file.value());
    ASSERT_TRUE(cfg);
    ASSERT_TRUE(cfg.value().is_qwen35_hybrid());
    auto model = CudaModelRunner::create_from_gguf(*gpu.value(), cfg.value(), *file.value(), 64, 0, q8);
    ASSERT_TRUE(model);
    auto& runner = *model.value();
    ASSERT_EQ(runner.kv_quant_q8(), q8);
    for (int n : {7, 8, 9, 17}) {
      std::vector<int32_t> ids(n);
      std::iota(ids.begin(), ids.end(), 1000);
      std::vector<float> ref(cfg.value().vocab_size), got(ref), next(ref);
      runner.reset_kv();
      for (int i = 0; i < n; ++i)
        ASSERT_TRUE(runner.forward_token_pos(ids[i], i, i, i, i, ref, i == n-1));
      ASSERT_TRUE(runner.forward_token(2000, n, next));
      runner.reset_kv();
      auto before = runner.prefill_batches();
      auto launches = gpu.value()->projection_stats().b8;
      ASSERT_TRUE(runner.forward_sequence(ids, got));
      EXPECT_EQ(runner.prefill_batches() - before, (n + 7) / 8);
      const auto batched = gpu.value()->projection_stats().b8 - launches;
      EXPECT_GT(batched, 0u);
      std::cout << "b8 launches " << batched << std::endl;
      auto compare = [&](const auto& expected) {
        float err = 0;
        for (size_t i = 0; i < got.size(); ++i) {
          ASSERT_TRUE(std::isfinite(got[i] - expected[i]));
          err = std::max(err, std::abs(got[i] - expected[i]));
        }
        std::cout << "length " << n << " max_abs " << err << std::endl;
        EXPECT_LT(err, 1e-3f);
      };
      compare(ref);
      ASSERT_TRUE(runner.forward_token(2000, n, got));
      compare(next);
    }
  }
  EngineOptions opts;
  if (q8) opts.kv_quant = QuantFormat::AQ8_0;
  opts.device = DeviceSelection::Cuda;
  opts.context_limit = 128;
  opts.num_threads = 2;
  auto engine = InferenceEngine::load(path, opts);
  ASSERT_TRUE(engine);
  ASSERT_TRUE(engine.value()->using_cuda());
  // Descend so the preceding pinned prompt cannot satisfy the next cold request.
  for (int n : {9, 8, 7}) {
    SCOPED_TRACE(n);
    check_hybrid_cache(*engine.value(), n, n);
  }

  // Match the benchmark's unaligned checkpoint and multi-chunk suffix.
  std::vector<int32_t> prefix(65), suffix(11);
  std::iota(prefix.begin(), prefix.end(), 1002);
  std::iota(suffix.begin(), suffix.end(), 2011);
  auto full = prefix;
  full.insert(full.end(), suffix.begin(), suffix.end());
  TraceLogits cold;
  ASSERT_TRUE(engine.value()->generate(full, 3, {}, nullptr, nullptr, &cold));
  ASSERT_EQ(cold.values.size(), 3u * engine.value()->config().vocab_size);
  ASSERT_TRUE(engine.value()->generate(prefix, 3));
  for (int i = 0; i < 2; ++i) {
    TraceLogits warm;
    auto result = engine.value()->generate(full, 3, {}, nullptr, nullptr, &warm);
    ASSERT_TRUE(result);
    EXPECT_EQ(result.value().prefix_cache_hit_tokens, 65);
    EXPECT_EQ(warm.values, cold.values);
  }
}

TEST(Qwen35HybridTest, RealCudaChunkAndRestoreParity) {
  check_cuda_parity(false);
  check_cuda_parity(true);
}
