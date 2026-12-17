#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/core/tensor.hpp"
#include "aether/format/json.hpp"
#include "aether/model/hybrid_model.hpp"
#include "aether/scheduler/schedulers.hpp"
#include "test_utils.hpp"

namespace {

std::filesystem::path write_synthetic_moe_checkpoint(const char* tag, aether::ModelConfig& cfg_out) {
  auto dir = std::filesystem::temp_directory_path() / tag;
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  cfg_out = aether::ModelConfig{};
  cfg_out.model_type = "qwen3_moe";
  cfg_out.architectures = {"Qwen3MoeForCausalLM"};
  cfg_out.vocab_size = 32;
  cfg_out.hidden_size = 64;
  cfg_out.intermediate_size = 128;
  cfg_out.moe_intermediate_size = 128;
  cfg_out.num_hidden_layers = 2;
  cfg_out.num_attention_heads = 4;
  cfg_out.num_key_value_heads = 2;
  cfg_out.head_dim = 16;
  cfg_out.num_local_experts = 8;
  cfg_out.num_experts_per_tok = 2;
  cfg_out.rms_norm_eps = 1e-6;
  cfg_out.rope_theta = 10000.0;
  cfg_out.max_position_embeddings = 128;
  cfg_out.tie_word_embeddings = false;

  // Write config.json
  {
    std::ofstream cf(dir / "config.json", std::ios::binary);
    cf << "{\n"
       << "  \"model_type\": \"qwen3_moe\",\n"
       << "  \"architectures\": [\"Qwen3MoeForCausalLM\"],\n"
       << "  \"vocab_size\": 32,\n"
       << "  \"hidden_size\": 64,\n"
       << "  \"intermediate_size\": 128,\n"
       << "  \"moe_intermediate_size\": 128,\n"
       << "  \"num_hidden_layers\": 2,\n"
       << "  \"num_attention_heads\": 4,\n"
       << "  \"num_key_value_heads\": 2,\n"
       << "  \"head_dim\": 16,\n"
       << "  \"num_local_experts\": 8,\n"
       << "  \"num_experts_per_tok\": 2,\n"
       << "  \"rms_norm_eps\": 1e-6,\n"
       << "  \"rope_theta\": 10000.0,\n"
       << "  \"max_position_embeddings\": 128,\n"
       << "  \"tie_word_embeddings\": false\n"
       << "}\n";
  }

  uint64_t seed = 1337;
  auto make_f32 = [&](std::vector<int64_t> shape, float scale, float offset = 0.0f) {
    uint64_t n = 1;
    for (auto d : shape) n *= static_cast<uint64_t>(d);
    std::vector<float> data(static_cast<size_t>(n));
    for (size_t i = 0; i < data.size(); ++i) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      const float r = static_cast<float>((seed >> 33) & 0xFFFFu) / 65535.0f - 0.5f;
      data[i] = offset + scale * r;
    }
    return aether::Tensor::from_f32(std::move(shape), std::move(data)).value();
  };

  std::vector<std::pair<std::string, aether::Tensor>> tensors;
  tensors.emplace_back("model.embed_tokens.weight", make_f32({32, 64}, 0.25f));
  tensors.emplace_back("model.norm.weight", make_f32({64}, 0.1f, 1.0f));
  tensors.emplace_back("lm_head.weight", make_f32({32, 64}, 0.2f));

  for (int l = 0; l < 2; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    tensors.emplace_back(p + "input_layernorm.weight", make_f32({64}, 0.1f, 1.0f));
    tensors.emplace_back(p + "self_attn.q_proj.weight", make_f32({64, 64}, 0.15f));
    tensors.emplace_back(p + "self_attn.k_proj.weight", make_f32({32, 64}, 0.15f));
    tensors.emplace_back(p + "self_attn.v_proj.weight", make_f32({32, 64}, 0.15f));
    tensors.emplace_back(p + "self_attn.o_proj.weight", make_f32({64, 64}, 0.15f));
    tensors.emplace_back(p + "post_attention_layernorm.weight", make_f32({64}, 0.1f, 1.0f));
    tensors.emplace_back(p + "mlp.gate.weight", make_f32({8, 64}, 0.8f));
    tensors.emplace_back(p + "mlp.shared_expert.gate_proj.weight", make_f32({128, 64}, 0.1f));
    tensors.emplace_back(p + "mlp.shared_expert.up_proj.weight", make_f32({128, 64}, 0.1f));
    tensors.emplace_back(p + "mlp.shared_expert.down_proj.weight", make_f32({64, 128}, 0.1f));
    for (int e = 0; e < 8; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      tensors.emplace_back(ep + "gate_proj.weight", make_f32({128, 64}, 0.12f));
      tensors.emplace_back(ep + "up_proj.weight", make_f32({128, 64}, 0.12f));
      tensors.emplace_back(ep + "down_proj.weight", make_f32({64, 128}, 0.12f));
    }
  }

  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto& [name, t] = tensors[i];
    const uint64_t b = t.raw_bytes().size();
    hdr << aether::json_escape(name) << ":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t s = 0; s < t.shape().size(); ++s) {
      if (s > 0) hdr << ",";
      hdr << t.shape()[s];
    }
    hdr << "],\"data_offsets\":[" << off << "," << (off + b) << "]}";
    off += b;
  }
  hdr << "}";
  const std::string hdr_s = hdr.str();
  const uint64_t hdr_len = hdr_s.size();

  std::ofstream sf(dir / "model.safetensors", std::ios::binary);
  sf.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  sf.write(hdr_s.data(), static_cast<std::streamsize>(hdr_s.size()));
  for (const auto& [name, t] : tensors) {
    (void)name;
    sf.write(reinterpret_cast<const char*>(t.raw_bytes().data()),
             static_cast<std::streamsize>(t.raw_bytes().size()));
  }
  return dir;
}

TEST(CudaMoeStreamingTest, SharedGateScalesOnDeviceAndClearsAbsentBranch) {
  auto& drv = aether::CudaDriver::instance();
  if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
  auto backend = aether::CudaBackend::create(0);
  ASSERT_TRUE(backend.is_ok()) << backend.status().to_string();
  auto& cuda = *backend.value();
  constexpr uint32_t n = 513;
  std::vector<float> x(n), result(n);
  for (uint32_t i = 0; i < n; ++i) x[i] = static_cast<float>(i) / 64 - 4;
  auto dst = cuda.upload_bytes(x.data(), n * sizeof(float));
  ASSERT_TRUE(dst.is_ok());
  for (float logit : {-12.f, -1.f, 0.f, 2.f, 12.f}) {
    auto gate = cuda.upload_bytes(&logit, sizeof(float));
    ASSERT_TRUE(gate.is_ok());
    ASSERT_TRUE(drv.memcpy_htod(dst.value(), x.data(), n * sizeof(float)).is_ok());
    ASSERT_TRUE(cuda.launch_shared_gate(dst.value(), gate.value(), n).is_ok());
    ASSERT_TRUE(cuda.synchronize().is_ok());
    ASSERT_TRUE(drv.memcpy_dtoh(result.data(), dst.value(), n * sizeof(float)).is_ok());
    for (uint32_t i = 0; i < n; ++i)
      EXPECT_NEAR(result[i], x[i] / (1.f + std::exp(-logit)), 1e-6f);
    ASSERT_TRUE(cuda.free_device(gate.value()).is_ok());
  }
  ASSERT_TRUE(cuda.launch_shared_gate(dst.value(), 0, n).is_ok());
  ASSERT_TRUE(cuda.synchronize().is_ok());
  ASSERT_TRUE(drv.memcpy_dtoh(result.data(), dst.value(), n * sizeof(float)).is_ok());
  for (float value : result) EXPECT_EQ(value, 0.f);
  ASSERT_TRUE(cuda.free_device(dst.value()).is_ok());
}

void check_streaming_parity(bool stress) {
  if (aether::testing::aether_skip_gpu_tests()) {
    GTEST_SKIP() << "AETHER_SKIP_GPU_TESTS=1: skipping CUDA MoE streaming test";
  }
  if (!aether::CudaDriver::instance().available()) {
    GTEST_SKIP() << "CUDA driver unavailable on host";
  }

  aether::ModelConfig cfg;
  const auto dir = write_synthetic_moe_checkpoint(
      stress ? "aether_cuda_moe_stress" : "aether_cuda_moe_stream_test", cfg);

  auto arch_res = aether::SafetensorsArchive::open(dir);
  ASSERT_TRUE(arch_res.is_ok()) << arch_res.status().to_string();

  // CPU Reference
  aether::CpuBackend cpu(2);
  auto cpu_moe_res = aether::HybridTransformerModel::load_moe(cfg, *arch_res.value());
  ASSERT_TRUE(cpu_moe_res.is_ok()) << cpu_moe_res.status().to_string();
  auto state_res = cpu_moe_res.value().create_state(32);
  ASSERT_TRUE(state_res.is_ok());

  const std::vector<int32_t> tokens = {1, 5, 11, 19, 3, 27};
  std::vector<float> cpu_logits(cfg.vocab_size, 0.0f);
  ASSERT_TRUE(cpu_moe_res.value()
                  .forward_sequence(cpu, tokens, state_res.value(), cpu_logits, nullptr)
                  .is_ok());

  // CUDA MoE streaming with baseline budget (all fits) and tight budget (forces VRAM eviction!)
  auto cuda_res = aether::CudaBackend::create(0);
  ASSERT_TRUE(cuda_res.is_ok()) << cuda_res.status().to_string();
  auto& cuda = *cuda_res.value();

  aether::SchedulerConfig sc;
  sc.num_layers = 2;
  sc.experts_per_layer = 8;
  sc.vram_expert_capacity = 3;
  sc.ram_expert_capacity = 8;
  aether::PredictiveCoActivationScheduler scheduler(sc);

  // One expert is 3 * (128 * 64 * 4) = 98,304 bytes -> give tight 256 KB expert VRAM budget (~2 experts)
  // Compute dense base VRAM first by running with unbounded budget, then set tight cap.
  uint64_t dense_base_vram = 0;
  {
    auto full_runner = aether::CudaModelRunner::create(cuda, cfg, *arch_res.value(), 32, 0,
                                                       nullptr, false, 0);
    ASSERT_TRUE(full_runner.is_ok()) << full_runner.status().to_string();
    dense_base_vram =
        full_runner.value()->allocated_vram_bytes() -
        full_runner.value()->moe_streamer_stats().vram_used_bytes;
  }

  const uint64_t tight_moe_budget = 256ull * 1024ull;  // Fits at most 2 of 16 experts in VRAM
  const uint64_t total_vram_cap = dense_base_vram + tight_moe_budget;
  const uint64_t tight_ram_cap = 512ull * 1024ull;

  auto runner_res = aether::CudaModelRunner::create(cuda, cfg, *arch_res.value(), 32,
                                                    total_vram_cap, nullptr, false, tight_ram_cap);
  ASSERT_TRUE(runner_res.is_ok()) << runner_res.status().to_string();
  auto& runner = *runner_res.value();
  runner.set_expert_scheduler(&scheduler);

  std::vector<float> gpu_logits(cfg.vocab_size, 0.0f);
  ASSERT_TRUE(runner.forward_sequence(tokens, gpu_logits).is_ok());

  for (int i = 0; i < cfg.vocab_size; ++i) {
    EXPECT_NEAR(gpu_logits[static_cast<size_t>(i)], cpu_logits[static_cast<size_t>(i)], 1e-3f)
        << "Logit mismatch at vocab index " << i;
  }

  auto ms = runner.moe_streamer_stats();
  EXPECT_TRUE(ms.active);
  EXPECT_EQ(ms.duplicate_weight_bytes, 0u);
  EXPECT_LE(ms.vram_used_bytes, tight_moe_budget);
  EXPECT_LE(ms.vram_experts, 2u);
  EXPECT_GT(ms.h2d_transfers, 0u);
  EXPECT_GT(ms.d2h_evictions, 0u);  // Evicted and demoted to RAM under tight 2-expert cap!

  // Live resize mid-session down to 1 expert slot and run another token (vs CPU next token)
  ASSERT_TRUE(runner.resize_moe_budget(dense_base_vram + 102400ull, tight_ram_cap).is_ok());
  EXPECT_LE(runner.moe_streamer_stats().vram_experts, 1u);

  const int32_t next_tok = 9;
  std::vector<float> cpu_next(cfg.vocab_size), gpu_next(cfg.vocab_size);
  ASSERT_TRUE(cpu_moe_res.value()
                  .forward_token(cpu, next_tok, static_cast<int32_t>(tokens.size()),
                                 state_res.value(), cpu_next)
                  .is_ok());
  ASSERT_TRUE(
      runner.forward_token(next_tok, static_cast<int32_t>(tokens.size()), gpu_next).is_ok());
  for (int i = 0; i < cfg.vocab_size; ++i) {
    EXPECT_NEAR(gpu_next[static_cast<size_t>(i)], cpu_next[static_cast<size_t>(i)], 1e-3f);
  }

  if (stress) {
    for (int pos = 7; pos < 31; ++pos) {
      if (pos % 4 == 0) {
        const uint64_t slots = pos % 8 == 0 ? 1 : 3;
        ASSERT_TRUE(runner.resize_moe_budget(dense_base_vram + slots * 98304, slots * 98304)
                        .is_ok());
        EXPECT_EQ(runner.moe_streamer_stats().vram_used_bytes, slots * 98304);
      }
      ASSERT_TRUE(cpu_moe_res.value()
                      .forward_token(cpu, pos, pos, state_res.value(), cpu_next)
                      .is_ok());
      ASSERT_TRUE(runner.forward_token(pos, pos, gpu_next).is_ok());
      for (int i = 0; i < cfg.vocab_size; ++i)
        EXPECT_NEAR(gpu_next[i], cpu_next[i], 1e-3f) << "position " << pos;
    }
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(CudaMoeStreamingTest, TightVramBudgetStreamsExpertsMatchesCpuAndResizesLive) {
  check_streaming_parity(false);
}

TEST(CudaMoeStreamingTest, ReusesInFlightSlotsAcrossPredictivePrefetchAndResize) {
  check_streaming_parity(true);
}

}  // namespace
