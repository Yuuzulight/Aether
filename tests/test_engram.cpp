#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <utility>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/core/tensor.hpp"
#include "aether/memory/engram.hpp"
#include "test_utils.hpp"

namespace {

std::filesystem::path make_temp_engram_dir(const char* tag) {
  auto dir = std::filesystem::temp_directory_path() / tag;
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

TEST(EngramTest, CompressedTokenizerNormalizationAndExplicitMap) {
  auto id_ct = aether::CompressedTokenizer::identity(8);
  EXPECT_EQ(id_ct.compress(3), 3);
  EXPECT_EQ(id_ct.compress(99), 99);

  auto mapped = aether::CompressedTokenizer::from_map({0, 1, 1, 2, 0});
  EXPECT_EQ(mapped.compressed_vocab_size(), 3);
  EXPECT_EQ(mapped.compress(1), mapped.compress(2));
  EXPECT_EQ(mapped.compress(0), mapped.compress(4));

  const std::string tok_json = R"({
    "model": {
      "vocab": {
        "<pad>": 0,
        "Hello": 1,
        " hello": 2,
        "\u0120HELLO": 3,
        "world": 4,
        "caf\u00e9": 5,
        "cafe": 6
      },
      "merges": []
    },
    "added_tokens": [
      {"id": 0, "content": "<pad>", "special": true}
    ]
  })";
  auto bpe = aether::BpeTokenizer::load_from_json_str(tok_json);
  ASSERT_TRUE(bpe.is_ok()) << bpe.status().to_string();
  auto ct = aether::CompressedTokenizer::build_from_tokenizer(bpe.value());
  // "Hello", " hello", and "ĠHELLO" canonicalize identically; "café" folds to "cafe".
  EXPECT_EQ(ct.compress(1), ct.compress(2));
  EXPECT_EQ(ct.compress(2), ct.compress(3));
  EXPECT_EQ(ct.compress(5), ct.compress(6));
  EXPECT_NE(ct.compress(0), ct.compress(1));
  EXPECT_NE(ct.compress(1), ct.compress(4));
}

TEST(EngramTest, NgramHashMappingDeterminismAndBounds) {
  aether::EngramConfig cfg;
  cfg.hidden_size = 8;
  cfg.min_ngram_size = 2;
  cfg.max_ngram_size = 3;
  cfg.num_heads_per_order = 3;
  cfg.head_dim = 4;
  cfg.conv_kernel_size = 3;
  cfg.page_rows = 4;
  cfg.layer_ids = {0, 2};
  cfg.table_sizes = {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};

  auto m_xor = aether::NgramHashMapping::create(cfg, aether::CompressedTokenizer::identity(64));
  ASSERT_TRUE(m_xor.is_ok()) << m_xor.status().to_string();

  std::vector<int32_t> hist = {10, 20, 30};
  for (int32_t s = 0; s < 2; ++s) {
    for (int32_t o = 0; o < 2; ++o) {
      for (int32_t h = 0; h < 3; ++h) {
        const size_t flat = static_cast<size_t>((s * 2 + o) * 3 + h);
        const uint64_t idx1 = m_xor.value().hash_slot(s, o, h, hist);
        const uint64_t idx2 = m_xor.value().hash_slot(s, o, h, hist);
        EXPECT_EQ(idx1, idx2);
        EXPECT_LT(idx1, cfg.table_sizes[flat]);
      }
    }
  }

  std::vector<uint64_t> pages;
  m_xor.value().collect_step_page_ids(hist, pages);
  EXPECT_FALSE(pages.empty());
  for (size_t i = 1; i < pages.size(); ++i) {
    EXPECT_GT(pages[i], pages[i - 1]);
  }
}

TEST(EngramTest, StandalonePackageCpuCudaParityAndThreeTierPaging) {
  const auto dir = make_temp_engram_dir("aether_engram_test_pkg");

  aether::EngramConfig cfg;
  cfg.hidden_size = 8;
  cfg.min_ngram_size = 2;
  cfg.max_ngram_size = 3;
  cfg.num_heads_per_order = 2;
  cfg.head_dim = 4;
  cfg.conv_kernel_size = 3;
  cfg.use_sqrt_gate = true;
  cfg.table_dtype = aether::DType::F32;
  cfg.page_rows = 8;
  cfg.layer_ids = {0};
  cfg.table_sizes = {17, 19, 23, 29};  // 88 rows -> 11 pages of 128 bytes
  cfg.compressed_vocab_map = {0, 1, 2, 3, 4, 5, 6, 7};

  const int32_t E = cfg.engram_dim();
  const int32_t H = cfg.hidden_size;
  const int32_t K = cfg.conv_kernel_size;
  const uint64_t total_rows = 17 + 19 + 23 + 29;
  std::vector<float> tables(static_cast<size_t>(total_rows * cfg.head_dim));
  for (size_t i = 0; i < tables.size(); ++i) {
    tables[i] = 0.05f * std::sin(static_cast<float>(i) * 0.37f);
  }

  auto make_f32 = [](std::vector<int64_t> shape, float base, float step) {
    uint64_t n = 1;
    for (auto d : shape) n *= static_cast<uint64_t>(d);
    std::vector<float> data(static_cast<size_t>(n));
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = base + step * std::cos(static_cast<float>(i) * 0.29f);
    }
    return aether::Tensor::from_f32(std::move(shape), std::move(data)).value();
  };

  std::vector<std::pair<std::string, aether::Tensor>> weights;
  weights.emplace_back("engram.layers.0.w_k.weight", make_f32({H, E}, 0.02f, 0.12f));
  weights.emplace_back("engram.layers.0.w_v.weight", make_f32({H, E}, -0.03f, 0.15f));
  weights.emplace_back("engram.layers.0.norm_h.weight", make_f32({H}, 1.0f, 0.08f));
  weights.emplace_back("engram.layers.0.norm_k.weight", make_f32({H}, 1.0f, 0.05f));
  weights.emplace_back("engram.layers.0.conv_norm.weight", make_f32({H}, 1.0f, 0.04f));
  weights.emplace_back("engram.layers.0.conv.weight", make_f32({H, K}, 0.01f, 0.11f));

  ASSERT_TRUE(aether::StandaloneEngramRuntime::write_standalone_package(dir, cfg, tables, weights).is_ok());

  // Cap RAM budget to 2 pages (256 B) to exercise NVMe + async prefetch + eviction cleanly!
  const uint64_t page_bytes = static_cast<uint64_t>(cfg.page_rows * cfg.head_dim * 4);
  auto rt_cpu_res = aether::StandaloneEngramRuntime::load(dir, 2 * page_bytes, 0, nullptr);
  ASSERT_TRUE(rt_cpu_res.is_ok()) << rt_cpu_res.status().to_string();
  auto& rt_cpu = *rt_cpu_res.value();
  EXPECT_TRUE(rt_cpu.has_layer(0));
  EXPECT_FALSE(rt_cpu.has_layer(1));

  aether::CpuBackend cpu(2);
  std::vector<int32_t> prompt = {1, 2, 3, 2};
  std::vector<float> x_cpu(H);
  for (int i = 0; i < H; ++i) x_cpu[i] = 0.25f * static_cast<float>(i - 3);

  std::vector<float> x_step0_cpu = x_cpu;
  std::vector<float> x_step1_cpu = x_cpu;
  ASSERT_TRUE(rt_cpu.begin_step_prefetch(std::span<const int32_t>(prompt.data(), 3)).is_ok());
  ASSERT_TRUE(rt_cpu.apply_layer_cpu(cpu, 0, std::span<const int32_t>(prompt.data(), 3), x_step0_cpu).is_ok());
  ASSERT_TRUE(rt_cpu.begin_step_prefetch(prompt).is_ok());
  ASSERT_TRUE(rt_cpu.apply_layer_cpu(cpu, 0, prompt, x_step1_cpu).is_ok());

  const auto st = rt_cpu.stats();
  EXPECT_EQ(st.table_vram_bytes, 0u);  // Standalone tables never bloat VRAM by default
  EXPECT_LE(st.table_ram_bytes, 2 * page_bytes);
  EXPECT_GT(st.lookups, 0u);
  EXPECT_GT(st.last_gate_alpha, 0.0);
  EXPECT_LT(st.last_gate_alpha, 1.0);

  // Verify CUDA execution matches CPU across two sequential steps (testing GPU ShortConv history!)
  if (!aether::testing::aether_skip_gpu_tests() && aether::CudaDriver::instance().available()) {
    auto cuda_res = aether::CudaBackend::create(0);
    ASSERT_TRUE(cuda_res.is_ok()) << cuda_res.status().to_string();
    auto& cuda = *cuda_res.value();

    auto rt_gpu_res = aether::StandaloneEngramRuntime::load(dir, 0, 0, &cuda);
    ASSERT_TRUE(rt_gpu_res.is_ok()) << rt_gpu_res.status().to_string();
    auto& rt_gpu = *rt_gpu_res.value();

    std::vector<float> x_step0_gpu(H), x_step1_gpu(H);
    auto d_x = cuda.upload_bytes(x_cpu.data(), x_cpu.size() * sizeof(float)).value();
    ASSERT_TRUE(rt_gpu.begin_step_prefetch(std::span<const int32_t>(prompt.data(), 3)).is_ok());
    ASSERT_TRUE(rt_gpu.apply_layer_cuda(cuda, 0, std::span<const int32_t>(prompt.data(), 3), d_x).is_ok());
    ASSERT_TRUE(cuda.synchronize().is_ok());
    ASSERT_TRUE(aether::CudaDriver::instance().memcpy_dtoh(x_step0_gpu.data(), d_x, H * sizeof(float)).is_ok());

    ASSERT_TRUE(aether::CudaDriver::instance().memcpy_htod(d_x, x_cpu.data(), H * sizeof(float)).is_ok());
    ASSERT_TRUE(rt_gpu.begin_step_prefetch(prompt).is_ok());
    ASSERT_TRUE(rt_gpu.apply_layer_cuda(cuda, 0, prompt, d_x).is_ok());
    ASSERT_TRUE(cuda.synchronize().is_ok());
    ASSERT_TRUE(aether::CudaDriver::instance().memcpy_dtoh(x_step1_gpu.data(), d_x, H * sizeof(float)).is_ok());

    for (int i = 0; i < H; ++i) {
      EXPECT_NEAR(x_step0_gpu[i], x_step0_cpu[i], 1e-4f);
      EXPECT_NEAR(x_step1_gpu[i], x_step1_cpu[i], 1e-4f);
    }
    EXPECT_TRUE(cuda.free_device(d_x).is_ok());
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

}  // namespace
