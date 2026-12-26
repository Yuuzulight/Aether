#include <gtest/gtest.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <numeric>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/core/tensor.hpp"
#include "aether/memory/engram.hpp"
#include "aether/format/json.hpp"
#include "aether/model/hybrid_model.hpp"
#include "aether/model/speculative.hpp"
#include "aether/scheduler/schedulers.hpp"
#include "aether/runtime/engine.hpp"
#include "test_utils.hpp"
#include "lora_cache.hpp"

namespace {

std::filesystem::path write_synthetic_moe_checkpoint(const std::filesystem::path& tag, aether::ModelConfig& cfg_out,
    aether::QuantFormat format = aether::QuantFormat::None, aether::QuantManifest* manifest = nullptr,
    bool dense = false, bool embedding_only = false, bool mixed = false, bool hybrid = false,
    bool pack_attention = false, bool short_head = false) {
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

  if (dense) {
    cfg_out.model_type = "llama";
    cfg_out.architectures = {"LlamaForCausalLM"};
    cfg_out.num_local_experts = cfg_out.num_experts_per_tok = cfg_out.moe_intermediate_size = 0;
  }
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
  tensors.emplace_back("lm_head.weight", make_f32({short_head ? 16 : 32, 64}, 0.2f));

  for (int l = 0; l < 2; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    tensors.emplace_back(p + "input_layernorm.weight", make_f32({64}, 0.1f, 1.0f));
    tensors.emplace_back(p + "self_attn.q_proj.weight", make_f32({64, 64}, 0.15f));
    tensors.emplace_back(p + "self_attn.k_proj.weight", make_f32({32, 64}, 0.15f));
    tensors.emplace_back(p + "self_attn.v_proj.weight", make_f32({32, 64}, 0.15f));
    tensors.emplace_back(p + "self_attn.o_proj.weight", make_f32({64, 64}, 0.15f));
    if (hybrid) {
      tensors.emplace_back(p + "self_attn.q_norm.weight", make_f32({16}, 0.1f, 1.0f));
      tensors.emplace_back(p + "self_attn.k_norm.weight", make_f32({16}, 0.1f, 1.0f));
    }
    tensors.emplace_back(p + "post_attention_layernorm.weight", make_f32({64}, 0.1f, 1.0f));
    if (dense || (hybrid && l == 1)) {
      tensors.emplace_back(p + "mlp.gate_proj.weight", make_f32({128, 64}, 0.1f));
      tensors.emplace_back(p + "mlp.up_proj.weight", make_f32({128, 64}, 0.1f));
      tensors.emplace_back(p + "mlp.down_proj.weight", make_f32({64, 128}, 0.1f));
      continue;
    }
    tensors.emplace_back(p + "mlp.gate.weight", make_f32({8, 64}, 0.8f));
    tensors.emplace_back(p + "mlp.shared_expert.gate_proj.weight", make_f32({128, 64}, 0.1f));
    tensors.emplace_back(p + "mlp.shared_expert.up_proj.weight", make_f32({128, 64}, 0.1f));
    tensors.emplace_back(p + "mlp.shared_expert.down_proj.weight", make_f32({64, 128}, 0.1f));
    if (hybrid) tensors.emplace_back(p + "mlp.shared_expert_gate.weight", make_f32({1, 64}, 0.1f));
    for (int e = 0; e < 8; ++e) {
      const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
      tensors.emplace_back(ep + "gate_proj.weight", make_f32({128, 64}, 0.12f));
      tensors.emplace_back(ep + "up_proj.weight", make_f32({128, 64}, 0.12f));
      tensors.emplace_back(ep + "down_proj.weight", make_f32({64, 128}, 0.12f));
    }
  }

  if (format != aether::QuantFormat::None) {
    for (auto& [name, tensor] : tensors) {
      const bool linear = pack_attention &&
          (name == "lm_head.weight" || name.find(".self_attn.") != std::string::npos);
      if (embedding_only ? name != "model.embed_tokens.weight"
                         : !linear && name.find(".experts.") == std::string::npos) continue;
      const auto rows = tensor.shape()[0], cols = tensor.shape()[1];
      const auto fmt = mixed && name.find("up_proj") != std::string::npos
                           ? aether::QuantFormat::AQ4_0 : format;
      const auto stride = aether::quant_row_bytes(fmt, cols).value();
      auto packed = aether::Tensor::zeros({rows * int64_t(stride)}, aether::DType::U8).value();
      for (int64_t r = 0; r < rows; ++r) {
        auto bytes = packed.raw_bytes().subspan(r * stride, stride);
        auto values = tensor.mutable_f32().subspan(r * cols, cols);
        EXPECT_TRUE(aether::quantize_row(fmt, values, bytes).is_ok());
        if (!manifest) EXPECT_TRUE(aether::dequantize_row(fmt, bytes, values).is_ok());
      }
      if (manifest) {
        manifest->tensors[name] = {name, fmt, rows, cols};
        tensor = std::move(packed);
      }
    }
  }
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr << ",";
    const auto& [name, t] = tensors[i];
    const uint64_t b = t.raw_bytes().size();
    hdr << aether::json_escape(name) << ":{\"dtype\":\""
        << (t.as_view().dtype == aether::DType::U8 ? "U8" : "F32") << "\",\"shape\":[";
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

TEST(CudaMoeStreamingTest, MixedLayerAdapters) {
  AdapterTemp tmp;
  aether::ModelConfig cfg;
  auto model = write_synthetic_moe_checkpoint(tmp.dir / "model", cfg, aether::QuantFormat::None,
                                               nullptr, false, false, false, true);
  verify_adapters(model, tmp.dir, {
      {"blk.0.attn_q", 64, 64}, {"blk.0.attn_k", 64, 32}, {"blk.0.attn_v", 64, 32},
      {"blk.0.attn_output", 64, 64}, {"blk.0.ffn_gate_shexp", 64, 128},
      {"blk.0.ffn_up_shexp", 64, 128}, {"blk.0.ffn_down_shexp", 128, 64},
      {"blk.0.ffn_gate_inp_shexp", 64, 1}, {"blk.1.ffn_gate", 64, 128},
      {"blk.1.ffn_up", 64, 128}, {"blk.1.ffn_down", 128, 64}, {"output", 64, 32}},
      false, !aether::testing::aether_skip_gpu_tests() && aether::CudaDriver::instance().available());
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
    ASSERT_TRUE(drv.stream_synchronize(nullptr).is_ok());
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

TEST(CudaMoeStreamingTest, DenseDecodeGraphReuseAndFallback) {
  using namespace aether;
  auto& drv = CudaDriver::instance();
  if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
  ModelConfig cfg;
  auto dir = write_synthetic_moe_checkpoint("aether_dense_graph", cfg, QuantFormat::None,
                                             nullptr, true);
  auto archive = SafetensorsArchive::open(dir);
  ASSERT_TRUE(archive.is_ok());
  auto gpu = CudaBackend::create();
  ASSERT_TRUE(gpu.is_ok()) << gpu.status().to_string();
  gpu.value()->enable_dp4a(false);
  auto model = CudaModelRunner::create(*gpu.value(), cfg, *archive.value(), 16);
  ASSERT_TRUE(model.is_ok());
  auto& runner = *model.value();
  const int ids[] = {3, 19, 4, 7, 1};
  std::vector<std::vector<float>> ref(5, std::vector<float>(32));
  runner.enable_decode_graph(false);
  for (int i = 0; i < 5; ++i) ASSERT_TRUE(runner.forward_token(ids[i], i, ref[i]).is_ok());
  EXPECT_EQ(runner.decode_stats().launches, 0u);
  runner.enable_decode_graph(true);
  std::vector<float> out(32);
  for (int run = 0; run < 2; ++run) {
    runner.reset_kv();
    for (int i = 0; i < 5; ++i) {
      ASSERT_TRUE(runner.forward_token(ids[i], i, out).is_ok());
      EXPECT_EQ(out, ref[i]);
      EXPECT_EQ(runner.seq_len(), i + 1);
    }
    runner.rollback_kv(2);
    ASSERT_TRUE(runner.forward_token(ids[2], 2, out).is_ok());
    EXPECT_EQ(out, ref[2]);
  }
  const auto stats = runner.decode_stats();
  EXPECT_EQ(stats.captures, drv.graphs_available() ? 1u : 0u);
  EXPECT_EQ(stats.launches, drv.graphs_available() ? 12u : 0u);
  ASSERT_TRUE(runner.forward_token_pos(2, 3, 4, 4, 4, out).is_ok());
  std::atomic<bool> cancel{true};
  EXPECT_EQ(runner.forward_token(1, 4, out, &cancel).code, ErrorCode::Cancelled);
  EXPECT_EQ(runner.decode_stats().launches, stats.launches);
  runner.enable_decode_graph(false);
  runner.reset_kv();
  ASSERT_TRUE(runner.forward_token(ids[0], 0, out).is_ok());
  EXPECT_EQ(out, ref[0]);
  EXPECT_EQ(runner.decode_stats().launches, stats.launches);
}

TEST(CudaMoeStreamingTest, FullPromptRestoresCacheAcrossDecodeAndRetry) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  ModelConfig cfg;
  auto archive = SafetensorsArchive::open(write_synthetic_moe_checkpoint("aether_full_restore", cfg));
  ASSERT_TRUE(archive.is_ok());
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok());
  auto create = [&] { return CudaModelRunner::create(*gpu.value(), cfg, *archive.value(), 96); };
  const char* env = std::getenv("AETHER_MOE_PREFILL_ROWS");
  const std::string previous = env ? env : "";
#ifdef _WIN32
  _putenv_s("AETHER_MOE_PREFILL_ROWS", "full");
#else
  setenv("AETHER_MOE_PREFILL_ROWS", "full", 1);
#endif
  auto model = create();
#ifdef _WIN32
  _putenv_s("AETHER_MOE_PREFILL_ROWS", previous.c_str());
#else
  if (env) setenv("AETHER_MOE_PREFILL_ROWS", previous.c_str(), 1);
  else unsetenv("AETHER_MOE_PREFILL_ROWS");
#endif
  ASSERT_TRUE(model.is_ok());
  auto& runner = *model.value();
  const auto total = runner.allocated_vram_bytes();
  const auto cache = runner.moe_streamer_stats().vram_used_bytes;
  std::vector<int32_t> prompt(65, 3);
  std::vector<float> out(cfg.vocab_size), first;
  ASSERT_TRUE(runner.resize_moe_budget(total - cache + 1, 1));
  EXPECT_FALSE(runner.forward_sequence(prompt, out));
  ASSERT_TRUE(runner.resize_moe_budget(total, 0));
  EXPECT_FALSE(runner.forward_sequence(prompt, {}));
  EXPECT_EQ(runner.allocated_vram_bytes(), total);
  for (int pass = 0; pass < 2; ++pass) {
    runner.reset_kv();
    ASSERT_TRUE(runner.forward_sequence(prompt, out));
    EXPECT_EQ(runner.allocated_vram_bytes(), total);
    EXPECT_EQ(runner.moe_streamer_stats().vram_used_bytes, cache);
    ASSERT_TRUE(runner.forward_token(2, 65, out));
    if (pass) EXPECT_EQ(out, first);
    else first = out;
  }
  EXPECT_EQ(runner.prefill_batches(), 2u);
}

TEST(CudaMoeStreamingTest, NextLayerPredictionPreservesChangingRoutes) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  ModelConfig cfg;
  auto dir = write_synthetic_moe_checkpoint("aether_moe_predict", cfg);
  auto archive = SafetensorsArchive::open(dir);
  ASSERT_TRUE(archive.is_ok());
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok());
  auto model = CudaModelRunner::create(*gpu.value(), cfg, *archive.value(), 32);
  ASSERT_TRUE(model.is_ok());
  auto& runner = *model.value();
  const auto base = runner.allocated_vram_bytes() - runner.moe_streamer_stats().vram_used_bytes;
  ASSERT_TRUE(runner.resize_moe_budget(base + 2 * 102400, 512 * 1024).is_ok());
  const std::vector<int> tokens{5, 5, 2, 13, 7, 3, 3, 9};
  std::vector<std::vector<float>> expected(tokens.size(), std::vector<float>(cfg.vocab_size));
  for (int i = 0; i < int(tokens.size()); ++i)
    ASSERT_TRUE(runner.forward_token(tokens[i], i, expected[i]).is_ok());
  const auto before = runner.moe_streamer_stats();
  EXPECT_EQ(before.prefetch_requests, 0u);
  runner.reset_kv();
  runner.enable_expert_prefetch(true);
  std::vector<float> out(cfg.vocab_size);
  for (int i = 0; i < int(tokens.size()); ++i) {
    ASSERT_TRUE(runner.forward_token(tokens[i], i, out).is_ok());
    EXPECT_EQ(out, expected[i]) << i;
  }
  const auto stats = runner.moe_streamer_stats();
  EXPECT_GT(stats.prefetch_requests, 0u);
  EXPECT_GT(stats.prefetch_misses, before.prefetch_misses);
  std::cout << "two-layer requests=" << stats.prefetch_requests
            << " submitted=" << stats.prefetch_submitted << " hits=" << stats.prefetch_hits
            << " misses=" << stats.prefetch_misses - before.prefetch_misses << " skipped=" << stats.prefetch_skipped << '\n';
  model.value().reset();
  archive.value().reset();
  std::filesystem::remove_all(dir);
}

TEST(CudaMoeStreamingTest, VerifyDraft) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  ModelConfig cfg;
  auto dir = write_synthetic_moe_checkpoint("aether_moe_verify", cfg);
  auto archive = SafetensorsArchive::open(dir);
  ASSERT_TRUE(archive.is_ok());
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok());
  auto model = CudaModelRunner::create(*gpu.value(), cfg, *archive.value(), 32);
  ASSERT_TRUE(model.is_ok());
  auto& runner = *model.value();
  auto base = runner.allocated_vram_bytes() - runner.moe_streamer_stats().vram_used_bytes;
  ASSERT_TRUE(runner.resize_moe_budget(base + 102400, 512 * 1024).is_ok());

  // The identical prefix leaves the same final layer expert in the single slot.
  std::vector<int32_t> repeated(8, 5);
  std::vector<std::vector<float>> serial(9, std::vector<float>(32));
  ASSERT_TRUE(runner.forward_token(5, 0, serial[0]).is_ok());
  auto before = runner.moe_streamer_stats();
  for (int i = 1; i <= 8; ++i)
    ASSERT_TRUE(runner.forward_token(5, i, serial[i]).is_ok());
  auto after = runner.moe_streamer_stats();
  runner.reset_kv();
  std::vector<std::vector<float>> rows(1, std::vector<float>(32));
  ASSERT_TRUE(runner.forward_token(5, 0, rows[0]).is_ok());
  auto start = runner.moe_streamer_stats();
  VerificationStats stats;
  ASSERT_TRUE(runner.verify_draft(repeated, rows, stats).is_ok());
  auto end = runner.moe_streamer_stats();
  EXPECT_EQ(rows, serial);
  EXPECT_EQ(stats.batches, 1u);
  EXPECT_EQ(stats.h2d, 4u);
  EXPECT_EQ(stats.h2d, end.h2d_transfers - start.h2d_transfers);
  EXPECT_EQ(stats.bytes, end.bytes_h2d - start.bytes_h2d);
  EXPECT_LT(stats.h2d, after.h2d_transfers - before.h2d_transfers);
  EXPECT_LT(stats.bytes, after.bytes_h2d - before.bytes_h2d);
  std::cout << "K=8 serial copies=" << after.h2d_transfers - before.h2d_transfers
            << " bytes=" << after.bytes_h2d - before.bytes_h2d
            << " grouped copies=" << stats.h2d << " bytes=" << stats.bytes
            << " serial estimate=" << stats.serial_h2d_estimate << std::endl;

  runner.rollback_kv(1);
  VerificationStats capped;
  rows.resize(1);
  ASSERT_TRUE(runner.verify_draft(repeated, rows, capped, 1).is_ok());
  EXPECT_EQ(capped.h2d, 2u);
  EXPECT_EQ(capped.dropped_experts, 2u);
  EXPECT_NE(rows, serial);

  std::vector<int32_t> greedy;
  runner.reset_kv();
  ASSERT_TRUE(runner.forward_token(3, 0, serial[0]).is_ok());
  for (int i = 0; i < 5; ++i) {
    auto& l = serial[i];
    greedy.push_back(static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin()));
    ASSERT_TRUE(runner.forward_token(greedy.back(), i + 1, serial[i + 1]).is_ok());
  }
  for (int hits = 0; hits <= 4; ++hits) {
    auto draft = std::vector<int32_t>(greedy.begin(), greedy.begin() + 4);
    if (hits < 4) draft[hits] = (draft[hits] + 1) % 32;
    runner.rollback_kv(1);
    rows.assign(1, serial[0]);
    ASSERT_TRUE(runner.verify_draft(draft, rows, stats).is_ok());
    ASSERT_EQ(runner.seq_len(), 5);
    auto result = SpeculativeVerifier::verify_greedy(draft, rows);
    ASSERT_EQ(result.draft_hits, hits);
    EXPECT_EQ(result.accepted_tokens, std::vector<int32_t>(greedy.begin(), greedy.begin() + hits + 1));
    runner.rollback_kv(1 + hits);
    std::vector<float> continuation(32);
    ASSERT_TRUE(runner.forward_token(result.accepted_tokens.back(), 1 + hits, continuation).is_ok());
    EXPECT_EQ(continuation, serial[hits + 1]);
  }

  // With all experts resident a cap must leave all selected contributions intact.
  ASSERT_TRUE(runner.resize_moe_budget(0, 0).is_ok());
  for (int pass = 0; pass < 2; ++pass) {
    runner.reset_kv();
    rows.assign(1, std::vector<float>(32));
    ASSERT_TRUE(runner.forward_token(3, 0, rows[0]).is_ok());
    VerificationStats warm;
    ASSERT_TRUE(runner.verify_draft(greedy, rows, warm, pass).is_ok());
    if (pass) {
      EXPECT_EQ(warm.h2d, 0u);
      EXPECT_EQ(warm.dropped_experts, 0u);
      EXPECT_TRUE(std::equal(rows.begin(), rows.end(), serial.begin()));
    }
  }
}

TEST(CudaMoeStreamingTest, QuantizedEmbeddingDraftRollback) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  ModelConfig cfg;
  QuantManifest manifest;
  auto dir = write_synthetic_moe_checkpoint("aether_verify_host_embedding", cfg,
                                             QuantFormat::AQ8_0, &manifest, false, true);
  auto archive = SafetensorsArchive::open(dir);
  ASSERT_TRUE(archive.is_ok());
  // Only the embedding table is packed. This forces host dequantization and
  // the pageable upload in both serial decode and grouped verification.
  ASSERT_FALSE(cfg.is_qwen35_hybrid());
  ASSERT_EQ(manifest.tensors.size(), 1u);
  ASSERT_EQ(manifest.tensors.at("model.embed_tokens.weight").format, QuantFormat::AQ8_0);
  auto table = archive.value()->tensor("model.embed_tokens.weight");
  ASSERT_TRUE(table.is_ok());
  ASSERT_EQ(table.value().dtype, DType::U8);
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok());
  auto model = CudaModelRunner::create(*gpu.value(), cfg, *archive.value(), 16, 0, &manifest);
  ASSERT_TRUE(model.is_ok()) << model.status().to_string();
  auto& runner = *model.value();
  // Keep expert streaming active even after the serial reference warms the cache.
  ASSERT_TRUE(runner.resize_moe_budget(1, 512 * 1024).is_ok());
  auto argmax = [](const std::vector<float>& row) {
    return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
  };
  VerificationStats stats;
  for (int trial = 0; trial < 32; ++trial) {
    SCOPED_TRACE(trial);
    std::vector<std::vector<float>> serial(9, std::vector<float>(32));
    runner.reset_kv();
    ASSERT_TRUE(runner.forward_token(trial, 0, serial[0]).is_ok());
    std::vector<int32_t> draft{argmax(serial[0])};
    ASSERT_TRUE(runner.forward_token(draft[0], 1, serial[1]).is_ok());
    const auto correction = argmax(serial[1]);
    // Accept the first token, then force a mismatch and overwrite the
    // remaining speculative KV rows with a correction and a follow-up.
    for (int offset = 1; draft.size() < 8; ++offset) {
      const int id = (draft.front() + offset) % 32;
      if (id != correction) draft.push_back(id);
    }
    for (int i = 1; i < 8; ++i)
      ASSERT_TRUE(runner.forward_token(draft[i], i + 1, serial[i + 1]).is_ok());
    // Build the reference continuation without any speculative suffix.
    runner.reset_kv();
    std::vector<float> corrected(32), continued(32), actual(32);
    ASSERT_TRUE(runner.forward_token(trial, 0, actual).is_ok());
    ASSERT_TRUE(runner.forward_token(draft[0], 1, actual).is_ok());
    ASSERT_TRUE(runner.forward_token(correction, 2, corrected).is_ok());
    ASSERT_TRUE(runner.forward_token(argmax(corrected), 3, continued).is_ok());

    runner.reset_kv();
    std::vector<std::vector<float>> rows(1, std::vector<float>(32));
    ASSERT_TRUE(runner.forward_token(trial, 0, rows[0]).is_ok());
    ASSERT_TRUE(runner.verify_draft(draft, rows, stats).is_ok());
    ASSERT_EQ(rows, serial);
    auto result = SpeculativeVerifier::verify_greedy(draft, rows);
    ASSERT_EQ(result.draft_hits, 1u);
    ASSERT_EQ(result.accepted_tokens.back(), correction);
    runner.rollback_kv(2);
    ASSERT_TRUE(runner.forward_token(correction, 2, actual).is_ok());
    ASSERT_EQ(actual, corrected);
    ASSERT_TRUE(runner.forward_token(argmax(actual), 3, actual).is_ok());
    ASSERT_EQ(actual, continued);
  }
  EXPECT_EQ(stats.batches, 32u);
  EXPECT_GT(stats.h2d, 0u);
}

TEST(CudaMoeStreamingTest, EngineSpeculativeGreedy) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  ModelConfig cfg;
  auto dir = write_synthetic_moe_checkpoint("aether_engine_verify", cfg);
  EngineOptions opts;
  opts.device = DeviceSelection::Cuda;
  opts.context_limit = 32;
  SamplingParams sampling;
  sampling.temperature = 0;
  sampling.repeat_penalty = 1;
  std::vector<int32_t> prompt(8, 5), reference;
  for (int mode = 0; mode < 4; ++mode) {
    opts.enable_speculative = mode != 0;
    opts.speculative_expert_cap = mode >= 2 ? 1 : 0;
    opts.speculative_exact = mode == 3;
    auto engine = InferenceEngine::load(dir, opts);
    ASSERT_TRUE(engine.is_ok()) << engine.status().to_string();
    ASSERT_TRUE(engine.value()->using_cuda());
    TierBudget budget{};
    budget.vram_bytes = 1;  // Force a single streaming slot after loading dense weights.
    engine.value()->set_tier_budget(budget);
    auto result = engine.value()->generate(prompt, 12, sampling);
    ASSERT_TRUE(result.is_ok()) << result.status().to_string();
    const auto& r = result.value();
    if (!mode) {
      reference = r.generated_tokens;
      EXPECT_EQ(r.verification.batches, 0u);
      continue;
    }
    EXPECT_GT(r.verification.batches, 0u);
    EXPECT_GE(r.speculative_drafted, 4u);
    if (mode == 2) {
      EXPECT_GT(r.verification.dropped_experts, 0u);
      EXPECT_LE(r.verification.h2d, 2 * r.verification.batches);
    } else {
      EXPECT_EQ(r.verification.dropped_experts, 0u);
      EXPECT_EQ(r.generated_tokens, reference);
    }
  }
}

void check_chunked_prefill(bool dense) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  ModelConfig cfg;
  auto dir = write_synthetic_moe_checkpoint(dense ? "aether_dense_chunk" : "aether_moe_chunk",
                                             cfg, QuantFormat::None, nullptr, dense);
  auto archive = SafetensorsArchive::open(dir);
  ASSERT_TRUE(archive.is_ok());
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok()) << gpu.status().to_string();
  auto model = CudaModelRunner::create(*gpu.value(), cfg, *archive.value(), 128);
  ASSERT_TRUE(model.is_ok()) << model.status().to_string();
  auto& runner = *model.value();
  std::unique_ptr<StandaloneEngramRuntime> runtime;
  if (dense) {
    EngramConfig ec;
    ec.hidden_size = 64;
    ec.min_ngram_size = 2;
    ec.max_ngram_size = 3;
    ec.num_heads_per_order = 2;
    ec.head_dim = 4;
    ec.conv_kernel_size = 3;
    ec.table_dtype = DType::F32;
    ec.layer_ids = {0};
    ec.table_sizes = {17, 19, 23, 29};
    ec.compressed_vocab_map.resize(32);
    std::iota(ec.compressed_vocab_map.begin(), ec.compressed_vocab_map.end(), 0);
    std::vector<float> table(88 * 4);
    for (size_t i = 0; i < table.size(); ++i) table[i] = 0.2f * std::sin(float(i));
    std::vector<std::pair<std::string, Tensor>> weights;
    auto add = [&](std::string name, int cols) {
      std::vector<int64_t> shape{64};
      if (cols > 1) shape.push_back(cols);
      std::vector<float> data(64 * cols, 1.f);
      if (cols > 1)
        for (size_t i = 0; i < data.size(); ++i) data[i] = 0.2f * std::cos(float(i));
      weights.emplace_back("engram.layers.0." + name + ".weight",
                           Tensor::from_f32(shape, std::move(data)).value());
    };
    add("w_k", ec.engram_dim());
    add("w_v", ec.engram_dim());
    add("norm_h", 1);
    add("norm_k", 1);
    add("conv_norm", 1);
    add("conv", 3);
    auto path = dir / "engram";
    ASSERT_TRUE(StandaloneEngramRuntime::write_standalone_package(path, ec, table, weights).is_ok());
    auto loaded = StandaloneEngramRuntime::load(path, 0, 0, gpu.value().get());
    ASSERT_TRUE(loaded.is_ok()) << loaded.status().to_string();
    runtime = std::move(loaded.value());
    runner.set_engram_runtime(runtime.get());
  } else {
    auto base = runner.allocated_vram_bytes() - runner.moe_streamer_stats().vram_used_bytes;
    ASSERT_TRUE(runner.resize_moe_budget(base + 102400, 512 * 1024).is_ok());
  }
  std::vector<int32_t> prompt(8, 5);
  std::vector<float> ref(32), got(32), next(32);
  using Clock = std::chrono::steady_clock;
  auto before = runner.moe_streamer_stats();
  auto start = Clock::now();
  auto report = [&](const char* mode) {
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    auto after = runner.moe_streamer_stats();
    std::cout << "fixture " << (dense ? "engram" : "moe") << " " << mode
              << " tps=" << prompt.size() / seconds
              << " h2d=" << after.h2d_transfers - before.h2d_transfers
              << " bytes=" << after.bytes_h2d - before.bytes_h2d
              << " evictions=" << after.d2h_evictions - before.d2h_evictions
              << " vram=" << after.vram_hits - before.vram_hits
              << " ram=" << after.ram_hits - before.ram_hits
              << " backing=" << after.nvme_misses - before.nvme_misses << std::endl;
    return after.h2d_transfers - before.h2d_transfers;
  };
  for (int i = 0; i < 8; ++i) ASSERT_TRUE(runner.forward_token(5, i, ref).is_ok());
  EXPECT_EQ(runner.decode_stats().captures, 0u);
  auto serial = report("serial");
  ASSERT_TRUE(runner.forward_token(7, 8, next).is_ok());
  runner.reset_kv();
  before = runner.moe_streamer_stats();
  start = Clock::now();
  ASSERT_TRUE(runner.forward_sequence(prompt, got).is_ok());
  auto copies = report("grouped");
  EXPECT_EQ(runner.prefill_batches(), 1u);
  if (!dense) {
    EXPECT_EQ(copies, 4u);
    EXPECT_GT(runner.moe_streamer_stats().d2h_evictions, before.d2h_evictions);
    EXPECT_LT(copies, serial);
  }
  auto compare = [&](const std::vector<float>& expected) {
    float diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_NEAR(got[i], expected[i], 1e-4f);
      diff = std::max(diff, std::abs(got[i] - expected[i]));
    }
    std::cout << "max abs " << diff << std::endl;
  };
  compare(ref);
  const auto demotions = runner.moe_streamer_stats().d2h_evictions;
  ASSERT_TRUE(runner.forward_token(7, 8, got).is_ok());
  EXPECT_EQ(runner.moe_streamer_stats().d2h_evictions, demotions);
  compare(next);
  runner.reset_kv();
  prompt.resize(67);
  for (int i = 0; i < 67; ++i) {
    prompt[i] = (i * 7) % 32;
    ASSERT_TRUE(runner.forward_token(prompt[i], i, ref).is_ok());
  }
  ASSERT_TRUE(runner.forward_token(4, 67, next).is_ok());
  runner.reset_kv();
  ASSERT_TRUE(runner.forward_sequence(prompt, got).is_ok());
  EXPECT_GE(runner.prefill_batches(), 3u);
  compare(ref);
  ASSERT_TRUE(runner.forward_token(4, 67, got).is_ok());
  compare(next);
  runner.set_engram_runtime(nullptr);
}

TEST(CudaMoeStreamingTest, ChunkedEngram) { check_chunked_prefill(true); }
TEST(CudaMoeStreamingTest, ChunkedMoe) { check_chunked_prefill(false); }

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

  if (!stress) {
    const char* original = std::getenv("AETHER_MOE_STAGING_ONLY");
    const bool present = original != nullptr;
    const std::string previous = present ? original : "";
#ifdef _WIN32
    _putenv_s("AETHER_MOE_STAGING_ONLY", "1");
#else
    setenv("AETHER_MOE_STAGING_ONLY", "1", 1);
#endif
    auto staged = aether::CudaModelRunner::create(cuda, cfg, *arch_res.value(), 32,
                                                  total_vram_cap, nullptr, false, tight_ram_cap);
#ifdef _WIN32
    _putenv_s("AETHER_MOE_STAGING_ONLY", previous.c_str());
#else
    if (present) setenv("AETHER_MOE_STAGING_ONLY", previous.c_str(), 1);
    else unsetenv("AETHER_MOE_STAGING_ONLY");
#endif
    ASSERT_TRUE(staged.is_ok());
    std::vector<float> replay(cfg.vocab_size);
    ASSERT_TRUE(staged.value()->forward_sequence(tokens, replay).is_ok());
    EXPECT_EQ(replay, gpu_logits);
    auto stats = staged.value()->moe_streamer_stats();
    EXPECT_GT(stats.pinned_host_bytes, 0u);
    EXPECT_LT(stats.pinned_host_bytes, ms.pinned_host_bytes);
    EXPECT_EQ(stats.d2h_evictions, 0u);
    EXPECT_EQ(stats.ram_used_bytes, 0u);
    ASSERT_TRUE(staged.value()->resize_moe_budget(total_vram_cap, 1).is_ok());
    EXPECT_LT(staged.value()->moe_streamer_stats().pinned_host_bytes, stats.pinned_host_bytes);
    // Exercise a partial slab shrink, one-slot recycling and regrowth.
    for (uint64_t slots : {12, 5, 1, 8}) {
      const auto budget = dense_base_vram + slots * 98304;
      ASSERT_TRUE(staged.value()->resize_moe_budget(budget, slots == 5 ? 1 : tight_ram_cap));
      EXPECT_EQ(staged.value()->moe_streamer_stats().vram_used_bytes, slots * 98304);
      staged.value()->reset_kv();
      ASSERT_TRUE(staged.value()->forward_sequence(tokens, replay));
      EXPECT_EQ(replay, gpu_logits);
    }
  }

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

TEST(CudaMoeStreamingTest, FloatTransferBaselinesAndInvalidPackedViews) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto cuda = CudaBackend::create(0);
  ASSERT_TRUE(cuda.is_ok());
  MoeConfig mc;
  mc.num_routed_experts = 2;
  mc.num_experts_per_tok = 2;
  for (int h : {64, 256}) {
    mc.moe_intermediate_size = 2 * h;
    for (auto dtype : {DType::F16, DType::F32}) {
      const size_t bytes = 2 * h * h * dtype_size(dtype);
      std::vector<std::byte> weights(bytes);
      TensorView gate{weights.data(), bytes, {2 * h, h}, dtype};
      TensorView down{weights.data(), bytes, {h, 2 * h}, dtype};
      LayerExpertSources layer;
      layer.experts.resize(2, ExpertSourceSpec{gate, gate, down, {}});
      auto cache = CudaMoeStreamer::create(*cuda.value(), mc, h, {layer}, 1, 1);
      ASSERT_TRUE(cache.is_ok());
      const int transfers = h == 64 ? 20 : 8;
      for (int i = 0; i < transfers; ++i)
        ASSERT_TRUE(cache.value()->prefetch_expert_async(0, i % 2).is_ok() &&
                    cache.value()->synchronize_prefetch().is_ok());
      auto stats = cache.value()->stats();
      EXPECT_EQ(stats.vram_used_bytes, bytes * 3);
      EXPECT_EQ(stats.bytes_h2d, bytes * 3 * transfers);
      std::cout << "H=" << h << " float bits=" << 8 * dtype_size(dtype)
                << " slot=" << stats.vram_used_bytes << " H2D=" << stats.bytes_h2d << '\n';

      auto& src = layer.experts.front();
      src.gate_proj.dtype = DType::U8;
      src.types.gate = uint32_t(GgmlType::Q4_K);
      src.gate_proj.byte_size = size_t(h) * 2 * h * 144 / 256;
      if (h == 256) --src.gate_proj.byte_size;  // Truncated block, or unaligned rows for h=64.
      EXPECT_FALSE(CudaMoeStreamer::create(*cuda.value(), mc, h, {layer}, 1, 1).is_ok());
    }
  }
}

void check_packed_aq(aether::QuantFormat format, size_t slot, bool mixed = false,
                     bool pack_attention = false) {
  if (aether::testing::aether_skip_gpu_tests() || !aether::CudaDriver::instance().available())
    GTEST_SKIP();
  aether::ModelConfig cfg;
  aether::QuantManifest manifest;
  const std::string tag = std::string("aether_test_") + aether::quant_format_name(format) +
                          (mixed ? "_mixed" : "") + (pack_attention ? "_attention" : "");
  auto packed = aether::SafetensorsArchive::open(
      write_synthetic_moe_checkpoint(tag.c_str(), cfg, format, &manifest, false, false, mixed, false, pack_attention));
  auto ref = aether::SafetensorsArchive::open(
      write_synthetic_moe_checkpoint((tag + "_ref").c_str(), cfg, format, nullptr, false, false, mixed, false, pack_attention));
  ASSERT_TRUE(packed && ref);
  auto model = aether::HybridTransformerModel::load_moe(cfg, *ref.value());
  ASSERT_TRUE(model.is_ok());
  auto state = model.value().create_state(16);
  ASSERT_TRUE(state.is_ok());
  aether::CpuBackend cpu(2);
  auto cuda = aether::CudaBackend::create(0);
  ASSERT_TRUE(cuda.is_ok());
  auto runner = aether::CudaModelRunner::create(*cuda.value(), cfg, *packed.value(), 16, 0, &manifest);
  ASSERT_TRUE(runner.is_ok()) << runner.status().to_string();
  ASSERT_TRUE(runner.value()->resize_moe_budget(1, slot * 4).is_ok());
  std::vector<float> observed(cfg.vocab_size), expected(cfg.vocab_size);
  float max_error = 0;
  for (int pos = 0; pos < 5; ++pos) {
    ASSERT_TRUE(model.value().forward_token(cpu, pos, pos, state.value(), expected).is_ok());
    ASSERT_TRUE(runner.value()->forward_token(pos, pos, observed).is_ok());
    for (int i = 0; i < cfg.vocab_size; ++i) {
      max_error = std::max(max_error, std::abs(expected[i] - observed[i]));
      EXPECT_NEAR(expected[i], observed[i], 1e-3f);
    }
  }
  const auto stats = runner.value()->moe_streamer_stats();
  EXPECT_EQ(stats.vram_used_bytes, slot);
  EXPECT_EQ(stats.h2d_transfers, 20u);
  EXPECT_EQ(stats.bytes_h2d, slot * stats.h2d_transfers);
  EXPECT_GT(stats.d2h_evictions, 0u);
  runner.value()->reset_kv();
  const std::vector<int32_t> packed_prompt{0, 1, 2, 3, 4};
  ASSERT_TRUE(runner.value()->forward_sequence(packed_prompt, observed).is_ok());
  EXPECT_EQ(runner.value()->prefill_batches(), 1u);
  for (int i = 0; i < cfg.vocab_size; ++i) EXPECT_NEAR(expected[i], observed[i], 1e-3f);
  if (pack_attention) {
    runner.value()->reset_kv();
    aether::VerificationStats verification;
    std::vector<std::vector<float>> logits;
    ASSERT_TRUE(runner.value()->verify_draft(packed_prompt, logits, verification));
    ASSERT_EQ(logits.size(), packed_prompt.size());
    ASSERT_TRUE(aether::CudaDriver::instance().stream_synchronize(cuda.value()->stream()));
    for (int i = 0; i < cfg.vocab_size; ++i) EXPECT_NEAR(expected[i], logits.back()[i], 1e-3f);
  }
  EXPECT_EQ(stats.bytes_padding, 0u);
  if (format == aether::QuantFormat::AQ2_0) {
    EXPECT_EQ(stats.bytes_aq2, mixed ? 122880u : 184320u);
    EXPECT_EQ(stats.bytes_aq4, mixed ? 92160u : 0u);
  }
  if (format == aether::QuantFormat::AQ4_0) EXPECT_EQ(stats.bytes_aq4, 276480u);
  std::cout << tag << " max_decode_error=" << max_error << " slot=" << stats.vram_used_bytes << " H2D=" << stats.bytes_h2d << '\n';
}

TEST(CudaMoeStreamingTest, PackedAQ2) { check_packed_aq(aether::QuantFormat::AQ2_0, 9216); }
TEST(CudaMoeStreamingTest, PackedAQ2RejectsWrongModelShapeBeforePrefill) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto cuda = CudaBackend::create();
  ASSERT_TRUE(cuda);
  for (bool short_head : {true, false}) {
    ModelConfig cfg;
    QuantManifest manifest;
    auto archive = SafetensorsArchive::open(write_synthetic_moe_checkpoint(
        short_head ? "aether_aq2_short_head" : "aether_aq2_wrong_shape", cfg,
        QuantFormat::AQ2_0, &manifest, false, false, false, false, true, short_head));
    ASSERT_TRUE(archive);
    auto& head = manifest.tensors.at("lm_head.weight");
    ASSERT_EQ(head.rows, short_head ? 16 : 32);
    ASSERT_EQ(head.cols, 64);
    auto tensor = archive.value()->tensor(head.name);
    ASSERT_TRUE(tensor);
    ASSERT_EQ(tensor.value().byte_size, short_head ? 384u : 768u);
    auto reject = [&](const std::string& name) {
      auto runner = CudaModelRunner::create(*cuda.value(), cfg, *archive.value(), 16, 0, &manifest);
      ASSERT_FALSE(runner);
      EXPECT_EQ(runner.status().code, ErrorCode::BoundsError);
      EXPECT_NE(runner.status().message.find(name), std::string::npos);
      EXPECT_TRUE(CudaDriver::instance().stream_synchronize(cuda.value()->stream()));
    };
    if (!short_head) std::swap(head.rows, head.cols);
    reject(head.name);
    if (!short_head) {
      std::swap(head.rows, head.cols);
      auto& q = manifest.tensors.at("model.layers.0.self_attn.q_proj.weight");
      q.rows = 32;
      q.cols = 128;
      reject(q.name);
    }
  }
}

TEST(CudaMoeStreamingTest, PackedAQ2AttentionAndHead) {
  check_packed_aq(aether::QuantFormat::AQ2_0, 9216, false, true);
}
TEST(CudaMoeStreamingTest, PackedMixedAQ2AQ4) {
  check_packed_aq(aether::QuantFormat::AQ2_0, 10752, true);
}
TEST(CudaMoeStreamingTest, PackedAQ4) { check_packed_aq(aether::QuantFormat::AQ4_0, 13824); }
TEST(CudaMoeStreamingTest, PackedAQ8) { check_packed_aq(aether::QuantFormat::AQ8_0, 26112); }


// Zero attention and an identity LM head expose every residual component as a logit.
void check_gguf_slabs(uint32_t gate, uint32_t up, uint32_t down, size_t slot, int tokens = 0,
                      bool fused = false, int malformed = 0,
                      std::vector<float>* parity = nullptr, bool host_only = false,
                      bool shared_mx = false) {
  if (!host_only && (aether::testing::aether_skip_gpu_tests() || !aether::CudaDriver::instance().available()))
    GTEST_SKIP();
  constexpr int h = 256, m = 512;
  // Only the process that atomically created the directory may clean it up.
  std::random_device random;
  std::filesystem::path owned;
  for (int attempt = 0; attempt < 64; ++attempt) {
    auto candidate = std::filesystem::temp_directory_path() /
                     ("aether_slab_" + std::to_string(random()) + "_" + std::to_string(attempt));
    if (std::filesystem::create_directory(candidate)) {
      owned = std::move(candidate);
      break;
    }
  }
  ASSERT_FALSE(owned.empty());
  struct SlabCleanup {
    std::filesystem::path dir;
    ~SlabCleanup() {
      std::error_code ec;
      std::filesystem::remove(dir / "model.gguf", ec);
      std::filesystem::remove(dir, ec);
      EXPECT_FALSE(ec) << ec.message();
    }
  } cleanup{owned};
  const auto path = owned / "model.gguf";
  std::ofstream file(path, std::ios::binary);
  auto put = [&](auto v) { file.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
  auto str = [&](std::string_view v) {
    put(uint64_t(v.size()));
    file.write(v.data(), v.size());
  };
  file.write("GGUF", 4);
  put(3u);
  constexpr int dense = 3 * h;
  put(uint64_t((tokens ? 22 : 13) - int(fused) + 4 * int(shared_mx)));
  put(uint64_t(tokens ? 8 : 7));
  str("general.architecture");
  put(8u);
  str("qwen3moe");
  auto meta = [&](std::string key, uint32_t value) {
    str("qwen3moe." + key);
    put(4u);
    put(value);
  };
  meta("block_count", tokens ? 2 : 1);
  if (tokens) meta("feed_forward_length", dense);
  meta("embedding_length", h);
  meta("attention.head_count", 4);
  meta("expert_count", 2);
  meta("expert_used_count", 2);
  meta("expert_feed_forward_length", m);
  std::vector<std::byte> data;
  auto tensor = [&](std::string name, std::initializer_list<int> dims, uint32_t type,
                    std::span<const std::byte> bytes) {
    str(name + ".weight");
    put(uint32_t(dims.size()));
    for (auto d : dims) put(uint64_t(d));
    put(type);
    uint64_t offset = data.size();
    if (name == "blk.0.ffn_down_exps") {
      if (malformed == 2) offset = UINT64_MAX;
      if (malformed == 3) offset = 0;
    }
    put(offset);
    data.insert(data.end(), bytes.begin(), bytes.end());
  };
  std::mt19937 rng(709);
  std::vector<float> x(h), matrix(h * h), ones(h, 1.f);
  for (auto& v : x) v = float(int(rng() % 201) - 100) / 100;
  std::copy(x.begin(), x.end(), matrix.begin());
  tensor("token_embd", {h, h}, 0, std::as_bytes(std::span(matrix)));
  std::fill(matrix.begin(), matrix.end(), 0.f);
  for (int i = 0; i < h; ++i) matrix[i * h + i] = 1;
  tensor("output", {h, h}, 0, std::as_bytes(std::span(matrix)));
  for (auto name : {"output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"})
    tensor(name, {h}, 0, std::as_bytes(std::span(ones)));
  std::fill(matrix.begin(), matrix.end(), 0.f);
  for (auto name : {"attn_q", "attn_k", "attn_v", "attn_output"})
    tensor(std::string("blk.0.") + name, {h, h}, 0, std::as_bytes(std::span(matrix)));
  tensor("blk.0.ffn_gate_inp", {h, 2}, 0, std::as_bytes(std::span(matrix).first(2 * h)));

  std::vector<std::byte> gates;
  auto slab = [&](std::string name, int rows, int cols, uint32_t type) {
    const bool aq2 = type == aether::ExpertTypes::aq2;
    const int stride = type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 :
                       type == 39 ? 17 : aq2 ? 12 : 18;
    const int block = aq2 || type == 2 || type == 39 ? 32 : 256;
    std::vector<std::byte> bytes(2 * rows * cols / block * stride);
    for (size_t i = 0; i < bytes.size(); i += stride) {
      for (int j = 0; j < stride; ++j) bytes[i + j] = std::byte(rng() & 255);
      if (type == 39) {
        bytes[i] = std::byte{119};
        continue;
      }
      const auto d = aether::f32_to_f16(type == 13 ? 0.00004f : type == 12 ? 0.00008f : type == 14 ? 0.00002f : 0.002f);
      std::memcpy(bytes.data() + i + (type == 14 ? 208 : 0), &d, 2);
      if (type == 12 || type == 13 || aq2) {
        const auto dmin = aether::f32_to_f16(0.0006f);
        std::memcpy(bytes.data() + i + 2, &dmin, 2);
      }
    }
    if (fused && name == "gate") {
      gates = bytes;
    } else if (fused && name == "up") {
      std::vector<std::byte> combined;
      const auto stride_bytes = bytes.size() / 2;
      for (int e = 0; e < 2; ++e) {
        for (auto* part : {&gates, &bytes}) {
          const auto start = part->begin() + e * stride_bytes;
          combined.insert(combined.end(), start, start + stride_bytes);
        }
      }
      tensor("blk.0.ffn_gate_up_exps", {cols, 2 * rows, 2}, type, combined);
    } else {
      if (malformed == 1 && name == "down") std::swap(cols, rows);
      tensor("blk.0.ffn_" + name + "_exps", {cols, rows, 2}, type, bytes);
    }
    std::vector<float> reference(2 * rows * cols);
    if (aq2) {
      EXPECT_TRUE(aether::dequantize_row(aether::QuantFormat::AQ2_0, bytes, reference).is_ok());
    } else {
      EXPECT_TRUE(aether::gguf_dequantize_row(type, bytes, reference).is_ok());
    }
    return reference;
  };
  auto g = slab("gate", m, h, gate);
  auto u = slab("up", m, h, up);
  auto d = slab("down", h, m, down);
  if (shared_mx) {
    // Identity E2M1 projections, F32 down and a zero scalar gate (sigmoid = 1/2).
    std::vector<std::byte> packed(h * h / 32 * 17);
    std::vector<float> identity(h * h);
    for (int i = 0; i < h; ++i) {
      int pos = (i * h + i) / 32 * 17;
      packed[pos] = std::byte{127};
      packed[pos + 1 + i % 16] = std::byte(i % 32 < 16 ? 2 : 32);
      identity[i * h + i] = 1;
    }
    tensor("blk.0.ffn_gate_shexp", {h, h}, 39, packed);
    tensor("blk.0.ffn_up_shexp", {h, h}, 39, packed);
    tensor("blk.0.ffn_down_shexp", {h, h}, 0, std::as_bytes(std::span(identity)));
    tensor("blk.0.ffn_gate_inp_shexp", {h}, 0, std::as_bytes(std::span(matrix).first(h)));
  }
  if (tokens) {
    for (auto name : {"blk.1.attn_norm", "blk.1.ffn_norm"})
      tensor(name, {h}, 0, std::as_bytes(std::span(ones)));
    for (auto name : {"attn_q", "attn_k", "attn_v", "attn_output"})
      tensor(std::string("blk.1.") + name, {h, h}, 0, std::as_bytes(std::span(matrix)));
    // Select the last h channels to exercise the end of each dense scratch row.
    std::vector<float> expand(dense * h), reduce(h * dense);
    for (int i = 0; i < h; ++i) {
      expand[(dense - h + i) * h + i] = 1;
      reduce[i * dense + dense - h + i] = 1;
    }
    for (auto name : {"blk.1.ffn_gate", "blk.1.ffn_up"})
      tensor(name, {h, dense}, 0, std::as_bytes(std::span(expand)));
    tensor("blk.1.ffn_down", {dense, h}, 0, std::as_bytes(std::span(reduce)));
  }
  while (file && int64_t(file.tellp()) % 32) file.put(0);
  file.write(reinterpret_cast<const char*>(data.data()), data.size());
  file.close();
  ASSERT_TRUE(file.good());

  auto normalize = [](std::vector<float> v) {
    const auto sum = std::inner_product(v.begin(), v.end(), v.begin(), 0.);
    for (auto& f : v) f /= float(std::sqrt(sum / v.size() + 1e-6));
    return v;
  };
  auto dot = [](const std::vector<float>& w, int row, const std::vector<float>& v) {
    return float(std::inner_product(v.begin(), v.end(), w.begin() + row * v.size(), 0.));
  };
  auto input = normalize(x);
  if (shared_mx) {
    for (int i = 0; i < h; ++i) x[i] += .5f * input[i] * input[i] / (1 + std::exp(-input[i]));
  }
  std::vector<float> first_only;
  for (int e = 0; e < 2; ++e) {
    std::vector<float> swi(m);
    for (int i = 0; i < m; ++i) {
      float a = dot(g, e * m + i, input);
      swi[i] = a / (1 + std::exp(-a)) * dot(u, e * m + i, input);
    }
    for (int i = 0; i < h; ++i) x[i] += 0.5f * dot(d, e * h + i, swi);
    if (!e) first_only = normalize(x);
  }
  if (tokens) {
    const auto v = normalize(x);
    for (int i = 0; i < h; ++i) x[i] += v[i] * v[i] / (1 + std::exp(-v[i]));
  }
  auto expected = normalize(x);
  auto gguf = aether::GgufFile::open(path);
  if (malformed >= 2) {
    EXPECT_FALSE(gguf.is_ok());
    return;
  }
  ASSERT_TRUE(gguf.is_ok()) << gguf.status().to_string();
  auto cfg = aether::ModelConfig::load_from_gguf(*gguf.value());
  ASSERT_TRUE(cfg.is_ok()) << cfg.status().to_string();
  ASSERT_EQ(cfg.value().moe_intermediate_size, m);
  if (host_only) {
    aether::MoeConfig mc{};
    mc.moe_intermediate_size = m;
    mc.num_routed_experts = 2;
    auto layers = aether::load_gguf_experts(*gguf.value(), mc, h, 1);
    ASSERT_TRUE(layers.is_ok()) << layers.status().to_string();
    for (int e = 0; e < 2; ++e) {
      const auto& src = layers.value()[0].experts[e];
      auto check = [&](const aether::TensorView& v, uint32_t type, const std::vector<float>& weights) {
        const int rows = int(v.shape[0]), cols = int(v.shape[1]);
        std::vector<float> in(cols, 1.f), out(rows);
        ASSERT_TRUE(aether::matvec_gguf_cpu(out, {v.data, v.byte_size}, type, rows, cols, in));
        for (int i = 0; i < rows; ++i)
          ASSERT_NEAR(out[i], dot(weights, e * rows + i, in), 1e-4f);
      };
      check(src.gate_proj, src.types.gate, g);
      check(src.up_proj, src.types.up, u);
      check(src.down_proj, src.types.down, d);
    }
    return;
  }
  auto cuda = aether::CudaBackend::create(0);
  ASSERT_TRUE(cuda.is_ok());
  auto runner = aether::CudaModelRunner::create_from_gguf(*cuda.value(), cfg.value(), *gguf.value(), 8);
  if (malformed == 1) {
    EXPECT_FALSE(runner.is_ok());
    gguf.value().reset();
    return;
  }
  ASSERT_TRUE(runner.is_ok()) << runner.status().to_string();
  ASSERT_TRUE(runner.value()->resize_moe_budget(1, 2 * slot).is_ok());
  std::vector<float> observed(h);
  std::vector<std::vector<float>> serial;
  for (int pos = 0; pos < 4; ++pos) {
    auto status = runner.value()->forward_token(0, pos, observed);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    serial.push_back(observed);
    for (int i = 0; i < h; ++i) ASSERT_NEAR(expected[i], observed[i], 1e-3f) << i;
  }
  const auto stats = runner.value()->moe_streamer_stats();
  EXPECT_EQ(stats.vram_used_bytes, slot);
  EXPECT_EQ(stats.h2d_transfers, 8u);
  EXPECT_EQ(stats.bytes_h2d, slot * stats.h2d_transfers);
  EXPECT_EQ(stats.d2h_evictions, 7u);
  EXPECT_GT(stats.ram_hits, 0u);
  runner.value()->reset_kv();
  EXPECT_EQ(stats.prefetch_requests, 0u);
  if (parity) {
    if (parity->empty()) *parity = serial.front();
    else EXPECT_EQ(*parity, serial.front());
  }
  // The last serial expert is still in the only slot. Consume it first,
  // then load the other expert without losing either contribution.
  aether::VerificationStats verification;
  std::vector<std::vector<float>> rows;
  ASSERT_TRUE(runner.value()->verify_draft(std::vector<int32_t>(4, 0), rows, verification, 1).is_ok());
  EXPECT_EQ(rows, serial);
  EXPECT_EQ(verification.h2d, 1u);
  EXPECT_EQ(verification.dropped_experts, 0u);
  runner.value()->reset_kv();
  const std::vector<int32_t> packed_prompt(tokens ? tokens : 4, 0);
  ASSERT_TRUE(runner.value()->forward_sequence(packed_prompt, observed).is_ok());
  EXPECT_EQ(runner.value()->prefill_batches(), 1u);
  for (int i = 0; i < h; ++i) EXPECT_NEAR(expected[i], observed[i], 1e-3f);
  if (parity) {
    runner.value()->reset_kv();
    runner.value()->enable_expert_prefetch(true);
    for (int pos = 0; pos < 4; ++pos) {
      ASSERT_TRUE(runner.value()->forward_token(0, pos, observed).is_ok());
      EXPECT_EQ(observed, serial[pos]);
    }
    const auto prefetched = runner.value()->moe_streamer_stats();
    EXPECT_GT(prefetched.prefetch_requests, 0u);
    std::cout << "forward requests=" << prefetched.prefetch_requests
              << " submitted=" << prefetched.prefetch_submitted
              << " hits=" << prefetched.prefetch_hits << " skipped=" << prefetched.prefetch_skipped << '\n';
  }
  std::cout << path.filename() << " slot=" << stats.vram_used_bytes << " H2D=" << stats.bytes_h2d << '\n';
  runner.value().reset();
  if (!tokens) {
    // Both router logits are zero. A cold cap of one must pick expert 0
    // and retain its original half weight.
    auto cold = aether::CudaModelRunner::create_from_gguf(*cuda.value(), cfg.value(), *gguf.value(), 8);
    ASSERT_TRUE(cold.is_ok());
    rows.clear();
    verification = {};
    ASSERT_TRUE(cold.value()->verify_draft(packed_prompt, rows, verification, 1).is_ok());
    EXPECT_EQ(verification.h2d, 1u);
    EXPECT_EQ(verification.dropped_experts, 1u);
    for (const auto& row : rows)
      for (int i = 0; i < h; ++i) ASSERT_NEAR(first_only[i], row[i], 1e-3f);
  }
  gguf.value().reset();
  if (gate != down) {
    aether::EngineOptions opts;
    opts.device = aether::DeviceSelection::Cuda;
    opts.context_limit = 8;
    auto engine = aether::InferenceEngine::load(path, opts);
    ASSERT_TRUE(engine.is_ok()) << engine.status().to_string();
    ASSERT_TRUE(engine.value()->using_cuda());
    const std::vector<int32_t> prompt{0, 0};
    auto logits = engine.value()->forward(prompt);
    ASSERT_TRUE(logits.is_ok()) << logits.status().to_string();
    for (int i = 0; i < h; ++i) ASSERT_NEAR(expected[i], logits.value()[i], 1e-3f);
  }
}

TEST(CudaMoeStreamingTest, MixedDenseMoe2) { check_gguf_slabs(12, 12, 12, 221184, 2); }
TEST(CudaMoeStreamingTest, MixedDenseMoe8) { check_gguf_slabs(12, 12, 12, 221184, 8); }
TEST(CudaMoeStreamingTest, SlabQ4K) { check_gguf_slabs(12, 12, 12, 221184); }
TEST(QuantTest, HostFusedSlabQ5K) {
  check_gguf_slabs(13, 13, 13, 270336, 0, true, 0, nullptr, true);
}
TEST(CudaMoeStreamingTest, SlabQ5K) { check_gguf_slabs(13, 13, 13, 270336); }
TEST(CudaMoeStreamingTest, MXFP4RoutedMixed) { check_gguf_slabs(39, 12, 14, 250880); }
TEST(CudaMoeStreamingTest, MXFP4SharedMixedRouted) {
  check_gguf_slabs(12, 13, 14, 271360, 0, false, 0, nullptr, false, true);
}
TEST(CudaMoeStreamingTest, SlabMixedQ5K) { check_gguf_slabs(12, 13, 14, 271360); }
TEST(CudaMoeStreamingTest, SlabQ6K) { check_gguf_slabs(14, 14, 14, 322560); }
TEST(CudaMoeStreamingTest, FusedAndSeparateForwardPrefetchParity) {
  std::vector<float> parity;
  check_gguf_slabs(12, 12, 14, 254976, 0, false, 0, &parity);
  check_gguf_slabs(12, 12, 14, 254976, 0, true, 0, &parity);
}
TEST(CudaMoeStreamingTest, RejectInvalidSlabDimensionsAndOffset) {
  check_gguf_slabs(12, 12, 14, 254976, 0, true, 1);
  check_gguf_slabs(12, 12, 14, 254976, 0, true, 2);
  check_gguf_slabs(12, 12, 14, 254976, 0, true, 3);
}
TEST(CudaMoeStreamingTest, SlabAQ4AndPrivateAQ2) {
  std::vector<float> parity;
  for (bool fused : {false, true})
    check_gguf_slabs(2, 2, aether::ExpertTypes::aq2, 196608, 0, fused, 0, &parity);
}
TEST(CudaMoeStreamingTest, SlabMixed) { check_gguf_slabs(12, 12, 14, 254976); }

}  // namespace

namespace aether {
struct MoeTransferProbe {
  static auto pause_admission(CudaMoeStreamer& cache) {
    return std::unique_lock<std::mutex>(cache.mu_);
  }
  static void attach(CudaMoeStreamer& cache, CuEvent start, CuEvent end) {
    cache.profile_start_ = start;
    cache.profile_end_ = end;
  }
};
}  // namespace aether

TEST(CudaMoeStreamingTest, PrefetchOrderingAndOverlap) {
  using namespace aether;
  auto& drv = CudaDriver::instance();
  if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok()) << gpu.status().to_string();
  auto& backend = *gpu.value();
  constexpr int h = 1024;
  constexpr size_t stride = h * sizeof(float);
  MoeConfig mc{};
  mc.num_routed_experts = 2;
  mc.num_experts_per_tok = 1;
  mc.norm_topk_prob = true;
  mc.moe_intermediate_size = h;
  std::vector<std::byte> weights(h * h / 32 * 12), zeros(weights.size());
  // Constant 1/1024 from each AQ2 block minimum, zero scale.
  for (size_t i = 3; i < weights.size(); i += 12) weights[i] = std::byte{0x14};
  LayerExpertSources layer;
  for (auto* data : {weights.data(), zeros.data()}) {
    TensorView v{data, weights.size(), {h, h}, DType::U8};
    layer.experts.push_back({v, v, v, {ExpertTypes::aq2, ExpertTypes::aq2, ExpertTypes::aq2}});
  }
  auto buf = drv.mem_alloc((h + 9) * stride);
  ASSERT_TRUE(buf.is_ok());
  const auto w = buf.value(), x = w + h * stride;
  std::vector<float> init((h + 9) * h);
  std::fill_n(init.begin() + h * h, h, 1.f);
  ASSERT_TRUE(drv.memcpy_htod(w, init.data(), init.size() * sizeof(float)).is_ok());
  ASSERT_TRUE(drv.stream_synchronize(nullptr).is_ok());
  CuEvent begin, end, copy, copied;
  for (auto* ev : {&begin, &end, &copy, &copied}) {
    auto created = drv.create_event(true);
    ASSERT_TRUE(created.is_ok());
    *ev = created.value();
  }
  auto consume = [&](CudaMoeStreamer& cache, int l, ExpertScheduler* scheduler = nullptr) {
    return cache.forward_layer(l, w, DType::F32, x, x + stride, x + 2 * stride,
        x + 3 * stride, x + 4 * stride, x + 5 * stride, x + 6 * stride, nullptr, scheduler);
  };
  const int32_t ids[] = {0, 0, -1, 2};
  for (bool enabled : {false, true}) {
    auto made = CudaMoeStreamer::create(backend, mc, h, {layer, layer}, 1, 1);
    ASSERT_TRUE(made.is_ok()) << made.status().to_string();
    auto& cache = *made.value();
    ASSERT_TRUE(cache.prefetch_expert_async(0, 1).is_ok());
    ASSERT_TRUE(cache.synchronize_prefetch().is_ok());
    ASSERT_TRUE(consume(cache, 0).is_ok());
    ASSERT_TRUE(drv.stream_synchronize(backend.stream()).is_ok());
    EXPECT_EQ(cache.stats().prefetch_unused, 1u);
    EXPECT_EQ(cache.stats().prefetch_misses, 1u);
    MoeTransferProbe::attach(cache, copy, copied);
    float overlap = 0, compute_ms = 0, copy_ms = 0;
    int overlaps = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 1; i <= 8; ++i) {
      ASSERT_TRUE(drv.event_record(begin, backend.stream()).is_ok());
      // Independent current-layer work with a disjoint output.
      for (int j = 0; j < 32; ++j)
        ASSERT_TRUE(backend.launch_matvec(x + 7 * stride, w, DType::F32, x, h, h).is_ok());
      ASSERT_TRUE(drv.event_record(end, backend.stream()).is_ok());
      if (enabled) ASSERT_TRUE(cache.prefetch_experts(i % 2, ids).is_ok());
      ASSERT_TRUE(consume(cache, i % 2).is_ok());
      ASSERT_TRUE(drv.stream_synchronize(backend.stream()).is_ok());
      ASSERT_TRUE(cache.synchronize_prefetch().is_ok());
      const float duration = drv.elapsed_ms(begin, end).value();
      const float left = drv.elapsed_ms(begin, copy).value();
      const float right = drv.elapsed_ms(begin, copied).value();
      const float common = std::max(0.f, std::min(duration, right) - std::max(0.f, left));
      overlap += common;
      overlaps += common > 0;
      compute_ms += duration;
      copy_ms += drv.elapsed_ms(copy, copied).value();
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::vector<float> out(h);
    ASSERT_TRUE(drv.memcpy_dtoh(out.data(), x + stride, stride).is_ok());
    for (float value : out) ASSERT_NEAR(value, 0.73105858f, 1e-5f);
    auto stats = cache.stats();
    EXPECT_EQ(stats.h2d_transfers, 10u);
    EXPECT_EQ(stats.prefetch_hits + stats.prefetch_misses, 9u);
    if (!enabled) EXPECT_EQ(stats.prefetch_hits, 0u);
    std::cout << "prefetch=" << enabled << " wall_ms=" << ms << " compute_ms=" << compute_ms
              << " dma_ms=" << copy_ms << " overlap_ms=" << overlap << " overlaps=" << overlaps
              << " hits=" << stats.prefetch_hits << " misses=" << stats.prefetch_misses
              << " unused=" << stats.prefetch_unused << " submitted=" << stats.prefetch_submitted
              << " skipped=" << stats.prefetch_skipped << '\n';
    ASSERT_TRUE(cache.prefetch_experts(1, ids).is_ok());
    ASSERT_TRUE(cache.synchronize_prefetch().is_ok());
    ASSERT_TRUE(consume(cache, 1).is_ok());
    EXPECT_EQ(cache.stats().prefetch_hits, stats.prefetch_hits + 1);
    EXPECT_EQ(cache.stats().h2d_transfers, 11u);
    // Keep even a dequeued request from passing its generation check.
    {
      auto paused = MoeTransferProbe::pause_admission(cache);
      ASSERT_TRUE(cache.prefetch_experts(0, ids).is_ok());
      cache.cancel_prefetch();
    }
    ASSERT_TRUE(cache.synchronize_prefetch().is_ok());
    auto canceled = cache.stats();
    EXPECT_EQ(canceled.prefetch_requests, stats.prefetch_requests + 2);
    EXPECT_EQ(canceled.prefetch_requests, canceled.prefetch_completed);
    EXPECT_EQ(canceled.h2d_transfers, 11u);
    EXPECT_EQ(canceled.prefetch_unused, 1u);
    // A canceled prediction can be retried. Evict it without consuming,
    // then check that the requested expert still produces the correct result.
    ASSERT_TRUE(drv.stream_synchronize(backend.stream()).is_ok());
    ASSERT_TRUE(cache.prefetch_experts(0, ids).is_ok());
    ASSERT_TRUE(cache.synchronize_prefetch().is_ok());
    EXPECT_EQ(cache.stats().h2d_transfers, 12u);
    ASSERT_TRUE(consume(cache, 1).is_ok());
    ASSERT_TRUE(drv.stream_synchronize(backend.stream()).is_ok());
    EXPECT_EQ(cache.stats().prefetch_unused, 2u);
    EXPECT_EQ(cache.stats().h2d_transfers, 13u);
    ASSERT_TRUE(drv.memcpy_dtoh(out.data(), x + stride, stride).is_ok());
    for (float value : out) ASSERT_NEAR(value, 0.73105858f, 1e-5f);
  }
  // Train the actual scheduler, then leave a second device and staging slot free.
  SchedulerConfig sc;
  sc.num_layers = sc.experts_per_layer = 2;
  sc.vram_expert_capacity = sc.ram_expert_capacity = 2;
  PredictiveCoActivationScheduler scheduler(sc);
  for (int i = 0; i < 4; ++i) {
    ExpertAccessRecord route{i % 2, 0, 1.f};
    ASSERT_TRUE(scheduler.observe_routing({&route, 1}).is_ok());
  }
  const size_t budget = 6 * weights.size();
  auto pair = CudaMoeStreamer::create(backend, mc, h, {layer, layer}, budget, budget);
  ASSERT_TRUE(pair.is_ok());
  ASSERT_TRUE(consume(*pair.value(), 0, &scheduler).is_ok());
  ASSERT_TRUE(pair.value()->synchronize_prefetch().is_ok());
  EXPECT_EQ(pair.value()->stats().prefetch_submitted, 1u);
  ASSERT_TRUE(consume(*pair.value(), 1, &scheduler).is_ok());
  ASSERT_TRUE(drv.stream_synchronize(backend.stream()).is_ok());
  EXPECT_EQ(pair.value()->stats().prefetch_hits, 1u);
  EXPECT_EQ(pair.value()->stats().h2d_transfers, 2u);
  for (auto ev : {begin, end, copy, copied}) drv.destroy_event(ev);
  drv.mem_free(w);
}

TEST(CudaMoeStreamingTest, AQ2ExactDyadicMatvec) {
  using namespace aether;
  auto& drv = CudaDriver::instance();
  if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok());
  constexpr int rows = 9, cols = 96;
  std::vector<float> x(cols), row(cols), expected(rows), actual(rows);
  std::vector<std::byte> packed(rows * 36);
  for (int i = 0; i < cols; ++i) x[i] = float(i % 11 - 5);
  for (int r = 0; r < rows; ++r) {
    auto bytes = std::span(packed).subspan(r * 36, 36);
    for (int i = 0; i < cols; ++i) row[i] = float((i * 7 + r) % 4) * 0.5f - r;
    ASSERT_TRUE(quantize_row(QuantFormat::AQ2_0, row, bytes).is_ok());
    ASSERT_TRUE(dequantize_row(QuantFormat::AQ2_0, bytes, row).is_ok());
    expected[r] = std::inner_product(row.begin(), row.end(), x.begin(), 0.f);
  }
  auto buf = drv.mem_alloc(packed.size() + (rows + cols) * sizeof(float));
  ASSERT_TRUE(buf.is_ok());
  const auto dx = buf.value() + packed.size(), dy = dx + cols * sizeof(float);
  ASSERT_TRUE(drv.memcpy_htod(buf.value(), packed.data(), packed.size()).is_ok());
  ASSERT_TRUE(drv.memcpy_htod(dx, x.data(), cols * sizeof(float)).is_ok());
  ASSERT_TRUE(drv.stream_synchronize(nullptr).is_ok());
  const auto odd = gpu.value()->launch_matvec_gguf(dy, buf.value() + 1, ExpertTypes::aq2,
                                                    dx, rows, cols);
  ASSERT_EQ(odd.code, ErrorCode::InvalidArgument);
  ASSERT_TRUE(gpu.value()->launch_matvec_gguf(dy, buf.value(), ExpertTypes::aq2, dx, rows, cols));
  ASSERT_TRUE(drv.stream_synchronize(gpu.value()->stream()).is_ok());
  ASSERT_TRUE(drv.memcpy_dtoh(actual.data(), dy, rows * sizeof(float)).is_ok());
  EXPECT_EQ(actual, expected);
  drv.mem_free(buf.value());
}

TEST(CudaMoeStreamingTest, PackedWeightsBitwiseAndReduction) {
  using namespace aether;
  auto& drv = CudaDriver::instance();
  if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
  auto gpu = CudaBackend::create(0);
  ASSERT_TRUE(gpu.is_ok());
  CpuBackend cpu(1);
  constexpr int rows = 17, cols = 96;
  // A basis vector isolates each weight through the production matvec.
  // The final vector exercises accumulation with non-dyadic inputs.
  std::vector<float> inputs((cols + 1) * cols), outputs((cols + 1) * rows);
  auto* x = inputs.data() + cols * cols;
  for (int i = 0; i < cols; ++i) {
    inputs[i * cols + i] = 1.f;
    x[i] = float(i % 17 - 8) / 13.f;
  }
  for (auto fmt : {QuantFormat::AQ2_0, QuantFormat::AQ4_0}) {
    const auto stride = quant_row_bytes(fmt, cols).value();
    std::vector<std::byte> packed(rows * stride);
    std::vector<float> decoded(rows * cols), reference(rows);
    for (int r = 0; r < rows; ++r) {
      auto row = std::span(decoded).subspan(r * cols, cols);
      auto bytes = std::span(packed).subspan(r * stride, stride);
      for (int i = 0; i < cols; ++i)
        row[i] = float((i * 73 + r * 11 + i * r) % 101 - 47) / (17 + r + i / 32);
      ASSERT_TRUE(quantize_row(fmt, row, bytes).is_ok());
      ASSERT_TRUE(dequantize_row(fmt, bytes, row).is_ok());
    }
    TensorView weights{reinterpret_cast<const std::byte*>(decoded.data()),
                       decoded.size() * sizeof(float), {rows, cols}, DType::F32};
    ASSERT_TRUE(cpu.matvec(reference, weights, {x, cols}).is_ok());
    const auto offset = (packed.size() + 3) & ~size_t{3};
    const auto in_bytes = inputs.size() * sizeof(float), out_bytes = outputs.size() * sizeof(float);
    auto buf = drv.mem_alloc(offset + in_bytes + out_bytes);
    ASSERT_TRUE(buf.is_ok());
    const auto dx = buf.value() + offset, dy = dx + in_bytes;
    ASSERT_TRUE(drv.memcpy_htod(buf.value(), packed.data(), packed.size()).is_ok());
    ASSERT_TRUE(drv.memcpy_htod(dx, inputs.data(), in_bytes).is_ok());
    ASSERT_TRUE(drv.stream_synchronize(nullptr).is_ok());
    const auto type = fmt == QuantFormat::AQ2_0 ? ExpertTypes::aq2 : uint32_t(GgmlType::Q4_0);
    for (int i = 0; i <= cols; ++i)
      ASSERT_TRUE(gpu.value()->launch_matvec_gguf(dy + i * rows * sizeof(float), buf.value(),
                                                  type, dx + i * cols * sizeof(float), rows, cols));
    ASSERT_TRUE(drv.stream_synchronize(gpu.value()->stream()).is_ok());
    ASSERT_TRUE(drv.memcpy_dtoh(outputs.data(), dy, out_bytes).is_ok());
    drv.mem_free(buf.value());
    float max_error = 0;
    for (int r = 0; r < rows; ++r) {
      float lanes[32]{};
      for (int i = 0; i < cols; ++i) {
        const float weight = decoded[r * cols + i];
        ASSERT_EQ(std::bit_cast<uint32_t>(outputs[i * rows + r]), std::bit_cast<uint32_t>(weight))
            << quant_format_name(fmt) << " row=" << r << " col=" << i;
        lanes[i % 32] = std::fma(weight, x[i], lanes[i % 32]);
      }
      for (int delta = 16; delta; delta /= 2)
        for (int i = 0; i < delta; ++i) lanes[i] += lanes[i + delta];
      const float dot = outputs[cols * rows + r];
      EXPECT_EQ(std::bit_cast<uint32_t>(dot), std::bit_cast<uint32_t>(lanes[0]));
      max_error = std::max(max_error, std::abs(dot - reference[r]));
    }
    std::cout << quant_format_name(fmt) << " bitwise_weights=" << rows * cols
              << " warp_replay_rows=" << rows << " cpu_dot_max_error=" << max_error << '\n';
  }
}
namespace {
// Pack known logical weights independently of the decoder's scale extraction.
void check_q5k_reference(bool cuda) {
  using namespace aether;
  constexpr int rows = 9, cols = 512;
  std::vector<std::byte> raw(rows * 2 * 176);
  std::vector<float> ref(rows * cols), decoded(ref.size()), x(cols * 2), expected(rows * 2), got(rows * 2);
  for (int block = 0; block < rows * 2; ++block) {
    auto* p = reinterpret_cast<uint8_t*>(raw.data()) + block * 176;
    p[1] = 0x38;  // half 0.5
    p[3] = 0x34;  // half 0.25
    for (int group = 0; group < 8; ++group) {
      int scale = (11 * group + block + 1) % 64;
      int minimum = (17 * group + block + 7) % 64;
      if (group < 4) {
        p[4 + group] = static_cast<uint8_t>(scale);
        p[8 + group] = static_cast<uint8_t>(minimum);
      } else {
        p[group] |= (scale >> 4) << 6;
        p[group + 4] |= (minimum >> 4) << 6;
        p[group + 8] = (scale & 15) | ((minimum & 15) << 4);
      }
      for (int lane = 0; lane < 32; ++lane) {
        int code = (7 * lane + 3 * group + block) % 32;
        p[16 + lane] |= (code >> 4) << group;
        p[48 + 32 * (group / 2) + lane] |= (code & 15) << (4 * (group % 2));
        ref[block * 256 + group * 32 + lane] = 0.5f * scale * code - 0.25f * minimum;
      }
    }
  }
  ASSERT_TRUE(gguf_dequantize_row(13, raw, decoded));
  ASSERT_EQ(decoded, ref);
  std::vector<std::byte> cold(rows * 2 * 96), cold_ref(cold.size());
  ASSERT_TRUE(q5k_to_aq2(raw, cold));
  ASSERT_TRUE(quantize_row(QuantFormat::AQ2_0, ref, cold_ref));
  ASSERT_EQ(cold, cold_ref);
  EXPECT_FALSE(q5k_to_aq2(std::span(raw).subspan(1), cold));
  EXPECT_FALSE(q5k_to_aq2(raw, std::span(cold).subspan(1)));
  for (int i = 0; i < cols * 2; ++i) x[i] = float(i % 7 - 3);
  for (int b = 0; b < 2; ++b)
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < cols; ++i)
        expected[b * rows + r] += ref[r * cols + i] * x[b * cols + i];
  if (!cuda) {
    for (int b = 0; b < 2; ++b)
      ASSERT_TRUE(matvec_gguf_cpu(std::span(got).subspan(b * rows, rows), raw, 13, rows, cols,
                                  std::span(x).subspan(b * cols, cols)));
  } else {
    auto& drv = CudaDriver::instance();
    if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
    auto gpu = CudaBackend::create(0);
    ASSERT_TRUE(gpu.is_ok());
    auto buf = drv.mem_alloc(raw.size() + (x.size() + got.size()) * sizeof(float));
    ASSERT_TRUE(buf.is_ok());
    auto dx = buf.value() + raw.size(), dy = dx + x.size() * sizeof(float);
    ASSERT_TRUE(drv.memcpy_htod(buf.value(), raw.data(), raw.size()));
    ASSERT_TRUE(drv.memcpy_htod(dx, x.data(), x.size() * sizeof(float)));
    ASSERT_TRUE(drv.stream_synchronize(nullptr));
    ASSERT_TRUE(gpu.value()->launch_projection(dy, buf.value(), DType::U8, QuantFormat::None,
                                                13, true, dx, 2, rows, cols));
    ASSERT_TRUE(drv.stream_synchronize(gpu.value()->stream()));
    ASSERT_TRUE(drv.memcpy_dtoh(got.data(), dy, got.size() * sizeof(float)));
    drv.mem_free(buf.value());
  }
  EXPECT_EQ(got, expected);
}
}  // namespace

TEST(QuantTest, Q5KIndependentReference) { check_q5k_reference(false); }
TEST(CudaMoeStreamingTest, Q5KIndependentReference) { check_q5k_reference(true); }

namespace {
void check_mxfp4(bool cuda) {
  using namespace aether;
  constexpr int rows = 12, cols = 64;
  constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  std::vector<std::byte> raw(rows * 34);
  std::vector<float> x(cols * cols), expected(rows * cols), got(expected.size());
  for (int i = 0; i < cols; ++i) x[i * cols + i] = 1;
  for (int b = 0; b < rows * 2; ++b) {
    int e = b < 3 ? b : b == 3 ? 252 : 120 + b;
    auto block = std::span(raw).subspan(17 * b, 17);
    block[0] = std::byte(e);
    for (int j = 0; j < 16; ++j) block[j + 1] = std::byte(j | ((15 - j) << 4));
    float decoded[32];
    ASSERT_TRUE(gguf_dequantize_row(39, block, decoded));
    for (int j = 0; j < 32; ++j) {
      int code = j < 16 ? j : 31 - j;
      float ref = std::ldexp(levels[code % 8], e - 127);
      if (code >= 8) ref = -ref;
      EXPECT_EQ(decoded[j], ref);
      expected[(b % 2 * 32 + j) * rows + b / 2] = ref;
    }
  }
  float edge[32];
  raw[0] = std::byte{255};
  ASSERT_TRUE(gguf_dequantize_row(39, std::span(raw).first(17), edge));
  EXPECT_EQ(edge[1], std::ldexp(1.f, 127));
  EXPECT_TRUE(std::isinf(edge[2]));
  EXPECT_FALSE(gguf_dequantize_row(39, std::span(raw).first(16), edge));
  raw[0] = std::byte{0};
  if (!cuda) {
    for (int b = 0; b < cols; ++b)
      ASSERT_TRUE(matvec_gguf_cpu(std::span(got).subspan(b * rows, rows), raw, 39, rows, cols,
                                  std::span(x).subspan(b * cols, cols)));
  } else {
    auto& drv = CudaDriver::instance();
    if (aether::testing::aether_skip_gpu_tests() || !drv.available()) GTEST_SKIP();
    auto gpu = CudaBackend::create(0);
    ASSERT_TRUE(gpu.is_ok());
    auto buf = drv.mem_alloc(raw.size() + (x.size() + got.size()) * sizeof(float));
    ASSERT_TRUE(buf.is_ok());
    auto dx = buf.value() + raw.size(), dy = dx + x.size() * sizeof(float);
    ASSERT_TRUE(drv.memcpy_htod(buf.value(), raw.data(), raw.size()));
    ASSERT_TRUE(drv.memcpy_htod(dx, x.data(), x.size() * sizeof(float)));
    ASSERT_TRUE(drv.stream_synchronize(nullptr));
    ASSERT_TRUE(gpu.value()->launch_projection(dy, buf.value(), DType::U8, QuantFormat::None,
                                                39, true, dx, cols, rows, cols));
    ASSERT_TRUE(drv.stream_synchronize(gpu.value()->stream()));
    ASSERT_TRUE(drv.memcpy_dtoh(got.data(), dy, got.size() * sizeof(float)));
    drv.mem_free(buf.value());
  }
  EXPECT_EQ(got, expected);
}
}  // namespace

TEST(QuantTest, MXFP4IndependentReference) { check_mxfp4(false); }
TEST(CudaMoeStreamingTest, MXFP4IndependentReference) { check_mxfp4(true); }
