#include <cstdlib>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "aether/backend/cuda_backend.hpp"
#include "test_utils.hpp"

namespace {
using namespace aether;

TEST(CudaBackendTest, Qwen3GroupedGraphMatchesEager) {
  const char* path = std::getenv("AETHER_TEST_QWEN3_Q4_K_M");
  auto& drv = CudaDriver::instance();
  ASSERT_TRUE(path && *path);
  ASSERT_FALSE(aether::testing::aether_skip_gpu_tests());
  ASSERT_TRUE(drv.available() && drv.graphs_available());
  auto gpu = CudaBackend::create();
  ASSERT_TRUE(gpu.is_ok()) << gpu.status().to_string();
  gpu.value()->enable_dp4a(false);
  auto file = GgufFile::open(path);
  ASSERT_TRUE(file.is_ok());
  const auto arch = file.value()->get_string("general.architecture");
  const auto type = file.value()->get_int("general.file_type");
  ASSERT_TRUE(arch && arch.value() == "qwen3");
  ASSERT_TRUE(type && type.value() == 15) << "Expected GGUF Q4_K_M";
  auto cfg = ModelConfig::load_from_gguf(*file.value());
  ASSERT_TRUE(cfg.is_ok());
  auto model = CudaModelRunner::create_from_gguf(*gpu.value(), cfg.value(), *file.value(), 64);
  ASSERT_TRUE(model.is_ok()) << model.status().to_string();
  auto& runner = *model.value();
  std::vector<float> out(cfg.value().vocab_size);
  std::vector<std::vector<float>> ref(6, out);
  runner.enable_decode_graph(false);
  for (int i = 0; i < 6; ++i)
    ASSERT_TRUE(runner.forward_token(100 + i, i, ref[i]).is_ok());
  runner.reset_kv();
  runner.enable_decode_graph(true);
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(runner.forward_token(100 + i, i, out).is_ok());
    EXPECT_EQ(std::memcmp(out.data(), ref[i].data(), out.size() * sizeof(float)), 0);
  }
  auto stats = runner.decode_stats();
  EXPECT_EQ(stats.captures, 1u);
  EXPECT_EQ(stats.launches, 6u);
  EXPECT_GT(stats.qkv, 0u);
  EXPECT_GT(stats.gate_up, 0u);
}

}  // namespace
