#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "test_utils.hpp"
#include "aether/backend/cpu_backend.hpp"
#include "aether/model/rope.hpp"
#include "aether/runtime/engine.hpp"

namespace {

void push_le64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

struct TensorDef {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> data;
};

void add_filled_tensor(std::vector<TensorDef>& list, const std::string& name,
                       std::vector<int64_t> shape, float base_val) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  std::vector<float> data(static_cast<size_t>(n));
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = base_val * (static_cast<float>(static_cast<int>(i % 7) - 3) * 0.1f + 0.05f);
  }
  list.push_back({name, std::move(shape), std::move(data)});
}

std::filesystem::path write_synthetic_qwen3_dir() {
  auto dir = std::filesystem::temp_directory_path() / "aether_synthetic_qwen3";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  {
    std::ofstream cfg(dir / "config.json");
    cfg << R"({
      "architectures": ["Qwen3ForCausalLM"],
      "model_type": "qwen3",
      "vocab_size": 16,
      "hidden_size": 8,
      "intermediate_size": 16,
      "num_hidden_layers": 2,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 4,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0,
      "max_position_embeddings": 64,
      "tie_word_embeddings": true,
      "eos_token_id": [15]
    })";
  }

  std::vector<TensorDef> tensors;
  add_filled_tensor(tensors, "model.embed_tokens.weight", {16, 8}, 0.5f);
  add_filled_tensor(tensors, "model.norm.weight", {8}, 1.0f);
  for (int l = 0; l < 2; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add_filled_tensor(tensors, p + "input_layernorm.weight", {8}, 1.0f);
    add_filled_tensor(tensors, p + "self_attn.q_proj.weight", {8, 8}, 0.25f);
    add_filled_tensor(tensors, p + "self_attn.k_proj.weight", {4, 8}, 0.25f);
    add_filled_tensor(tensors, p + "self_attn.v_proj.weight", {4, 8}, 0.25f);
    add_filled_tensor(tensors, p + "self_attn.o_proj.weight", {8, 8}, 0.25f);
    add_filled_tensor(tensors, p + "self_attn.q_norm.weight", {4}, 1.0f);
    add_filled_tensor(tensors, p + "self_attn.k_norm.weight", {4}, 1.0f);
    add_filled_tensor(tensors, p + "post_attention_layernorm.weight", {8}, 1.0f);
    add_filled_tensor(tensors, p + "mlp.gate_proj.weight", {16, 8}, 0.2f);
    add_filled_tensor(tensors, p + "mlp.up_proj.weight", {16, 8}, 0.2f);
    add_filled_tensor(tensors, p + "mlp.down_proj.weight", {8, 16}, 0.2f);
  }

  std::ostringstream hdr;
  hdr << "{";
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr << ",";
    const uint64_t bytes = tensors[i].data.size() * sizeof(float);
    hdr << "\"" << tensors[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << tensors[i].shape[d];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
    offset += bytes;
  }
  hdr << "}";
  const std::string hdr_str = hdr.str();

  std::vector<uint8_t> bin;
  push_le64(bin, hdr_str.size());
  bin.insert(bin.end(), hdr_str.begin(), hdr_str.end());
  for (const auto& t : tensors) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(t.data.data());
    bin.insert(bin.end(), ptr, ptr + t.data.size() * sizeof(float));
  }
  std::ofstream out(dir / "model.safetensors", std::ios::binary);
  out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
  return dir;
}

TEST(TransformerTest, ForwardLayerStatsDeterministicAndCancellation) {
  const auto dir = write_synthetic_qwen3_dir();
  aether::EngineOptions opts;
  opts.context_limit = 32;
  opts.num_threads = 2;

  {
    auto eng_res = aether::InferenceEngine::load(dir, opts);
    ASSERT_TRUE(eng_res.is_ok()) << eng_res.status().to_string();
    auto& engine = *eng_res.value();

    std::vector<aether::LayerStats> stats;
    const std::vector<int32_t> prompt = {1, 2, 3};
    auto logits1 = engine.forward(prompt, &stats);
    ASSERT_TRUE(logits1.is_ok());
    EXPECT_EQ(logits1.value().size(), 16u);
    // embed (-1), layer 0, layer 1, final norm (2) -> 4 stats entries
    EXPECT_EQ(stats.size(), 4u);

    // Seeded greedy generation must be deterministic across runs.
    aether::SamplingParams greedy;
    greedy.temperature = 0.0f;
    auto g1 = engine.generate(prompt, 4, greedy);
    auto g2 = engine.generate(prompt, 4, greedy);
    ASSERT_TRUE(g1.is_ok());
    ASSERT_TRUE(g2.is_ok());
    EXPECT_EQ(g1.value().generated_tokens, g2.value().generated_tokens);
    EXPECT_FALSE(g1.value().generated_tokens.empty());

    // Cancellation flag stops immediately.
    std::atomic<bool> cancel{true};
    auto cancelled = engine.forward(prompt, nullptr, &cancel);
    EXPECT_FALSE(cancelled.is_ok());
    EXPECT_EQ(cancelled.status().code, aether::ErrorCode::Cancelled);
  }

  std::filesystem::remove_all(dir);
}

std::filesystem::path write_synthetic_kv32_dir(bool is_moe) {
  auto dir = std::filesystem::temp_directory_path() /
             (is_moe ? "aether_synthetic_moe32" : "aether_synthetic_kv32");
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  {
    std::ofstream cfg(dir / "config.json");
    if (is_moe) {
      cfg << R"({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 32,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true
      })";
    } else {
      cfg << R"({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": true
      })";
    }
  }

  std::vector<TensorDef> tensors;
  add_filled_tensor(tensors, "model.embed_tokens.weight", {16, 32}, 0.5f);
  add_filled_tensor(tensors, "model.norm.weight", {32}, 1.0f);
  for (int l = 0; l < 2; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add_filled_tensor(tensors, p + "input_layernorm.weight", {32}, 1.0f);
    add_filled_tensor(tensors, p + "self_attn.q_proj.weight", {32, 32}, 0.15f);
    add_filled_tensor(tensors, p + "self_attn.k_proj.weight", {32, 32}, 0.15f);
    add_filled_tensor(tensors, p + "self_attn.v_proj.weight", {32, 32}, 0.15f);
    add_filled_tensor(tensors, p + "self_attn.o_proj.weight", {32, 32}, 0.15f);
    add_filled_tensor(tensors, p + "post_attention_layernorm.weight", {32}, 1.0f);
    if (is_moe) {
      add_filled_tensor(tensors, p + "mlp.gate.weight", {4, 32}, 0.25f);
      for (int e = 0; e < 4; ++e) {
        const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
        add_filled_tensor(tensors, ep + "gate_proj.weight", {16, 32}, 0.12f * (e + 1));
        add_filled_tensor(tensors, ep + "up_proj.weight", {16, 32}, 0.12f);
        add_filled_tensor(tensors, ep + "down_proj.weight", {32, 16}, 0.12f);
      }
    } else {
      add_filled_tensor(tensors, p + "mlp.gate_proj.weight", {32, 32}, 0.15f);
      add_filled_tensor(tensors, p + "mlp.up_proj.weight", {32, 32}, 0.15f);
      add_filled_tensor(tensors, p + "mlp.down_proj.weight", {32, 32}, 0.15f);
    }
  }

  std::ostringstream hdr;
  hdr << "{";
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr << ",";
    const uint64_t bytes = tensors[i].data.size() * sizeof(float);
    hdr << "\"" << tensors[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << tensors[i].shape[d];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
    offset += bytes;
  }
  hdr << "}";
  const std::string hdr_str = hdr.str();
  std::vector<uint8_t> bin;
  push_le64(bin, hdr_str.size());
  bin.insert(bin.end(), hdr_str.begin(), hdr_str.end());
  for (const auto& t : tensors) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(t.data.data());
    bin.insert(bin.end(), ptr, ptr + t.data.size() * sizeof(float));
  }
  std::ofstream out(dir / "model.safetensors", std::ios::binary);
  out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
  return dir;
}

TEST(TransformerTest, SpeculativeGenerationMatchesStandardGreedy) {
  const auto dir = write_synthetic_qwen3_dir();
  aether::EngineOptions base_opts;
  base_opts.context_limit = 64;
  base_opts.num_threads = 2;
  base_opts.device = aether::DeviceSelection::Cpu;

  aether::EngineOptions spec_opts = base_opts;
  spec_opts.enable_speculative = true;
  spec_opts.speculative_draft_tokens = 3;

  {
    auto e_std = aether::InferenceEngine::load(dir, base_opts);
    auto e_spec = aether::InferenceEngine::load(dir, spec_opts);
    ASSERT_TRUE(e_std.is_ok()) << e_std.status().to_string();
    ASSERT_TRUE(e_spec.is_ok()) << e_spec.status().to_string();

    aether::SamplingParams greedy;
    greedy.temperature = 0.0f;
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 1, 2};
    auto r_std = e_std.value()->generate(prompt, 12, greedy);
    auto r_spec = e_spec.value()->generate(prompt, 12, greedy);
    ASSERT_TRUE(r_std.is_ok()) << r_std.status().to_string();
    ASSERT_TRUE(r_spec.is_ok()) << r_spec.status().to_string();
    EXPECT_EQ(r_spec.value().generated_tokens, r_std.value().generated_tokens);
    EXPECT_GT(r_spec.value().speculative_drafted, 0u);
  }
  std::filesystem::remove_all(dir);
}

TEST(TransformerTest, RotatedCudaCache) {
  using namespace aether;
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  const auto dir = write_synthetic_kv32_dir(false);
  const std::vector<int32_t> prompt = {1, 4, 7, 3, 9};
  EngineOptions options;
  options.context_limit = 32;
  options.num_threads = 1;
  options.kv_quant = QuantFormat::AQ4_0;
  options.device = DeviceSelection::Cpu;
  auto cpu = InferenceEngine::load(dir, options);
  ASSERT_TRUE(cpu) << cpu.status().message;
  auto ref = cpu.value()->forward(prompt);
  ASSERT_TRUE(ref);
  options.device = DeviceSelection::Cuda;
  auto gpu = InferenceEngine::load(dir, options);
  ASSERT_TRUE(gpu) << gpu.status().message;
  ASSERT_EQ(gpu.value()->cuda_kv_bytes(), 2 * 2 * 32 * 18);
  auto got = gpu.value()->forward(prompt);
  ASSERT_TRUE(got) << got.status().message;
  ASSERT_EQ(got.value().size(), ref.value().size());
  for (size_t i = 0; i < ref.value().size(); ++i)
    EXPECT_NEAR(ref.value()[i], got.value()[i], 1e-4f);
  gpu.value().reset();
  cpu.value().reset();
  std::filesystem::remove_all(dir);
}

TEST(TransformerTest, QuantizedKvCacheAndAutoMoeSchedulerWorkEndToEnd) {
  const auto dense_dir = write_synthetic_kv32_dir(false);
  const auto moe_dir = write_synthetic_kv32_dir(true);
  {
    aether::EngineOptions f32_opts;
    f32_opts.context_limit = 32;
    f32_opts.device = aether::DeviceSelection::Cpu;
    aether::EngineOptions q8_opts = f32_opts;
    q8_opts.kv_quant = aether::QuantFormat::AQ8_0;

    auto e_f32 = aether::InferenceEngine::load(dense_dir, f32_opts);
    auto e_q8 = aether::InferenceEngine::load(dense_dir, q8_opts);
    ASSERT_TRUE(e_f32.is_ok());
    ASSERT_TRUE(e_q8.is_ok());

    const std::vector<int32_t> prompt = {1, 4, 7};
    auto l_f32 = e_f32.value()->forward(prompt);
    auto l_q8 = e_q8.value()->forward(prompt);
    ASSERT_TRUE(l_f32.is_ok());
    ASSERT_TRUE(l_q8.is_ok());
    ASSERT_EQ(l_f32.value().size(), l_q8.value().size());
    for (size_t i = 0; i < l_f32.value().size(); ++i) {
      EXPECT_NEAR(l_q8.value()[i], l_f32.value()[i], 0.05f);
    }
    aether::SamplingParams greedy;
    greedy.temperature = 0.0f;
    auto g_f32 = e_f32.value()->generate(prompt, 3, greedy);
    auto g_q8 = e_q8.value()->generate(prompt, 3, greedy);
    ASSERT_TRUE(g_f32.is_ok());
    ASSERT_TRUE(g_q8.is_ok());
    EXPECT_LT(g_q8.value().memory_stats.ram_state_bytes,
              g_f32.value().memory_stats.ram_state_bytes);

    aether::EngineOptions moe_opts;
    moe_opts.context_limit = 32;
    moe_opts.device = aether::DeviceSelection::Cpu;
    moe_opts.scheduler_policy = "lru";
    moe_opts.ram_budget_bytes = 1024;
    auto e_moe = aether::InferenceEngine::load(moe_dir, moe_opts);
    ASSERT_TRUE(e_moe.is_ok()) << e_moe.status().to_string();
    EXPECT_TRUE(e_moe.value()->hybrid_mode());
    auto g_moe = e_moe.value()->generate(prompt, 4, greedy);
    ASSERT_TRUE(g_moe.is_ok()) << g_moe.status().to_string();
    const auto& st = g_moe.value().scheduler_telemetry;
    EXPECT_GT(st.vram_hits + st.ram_hits + st.nvme_misses, 0u);
  }
  std::filesystem::remove_all(dense_dir);
  std::filesystem::remove_all(moe_dir);
}

TEST(TransformerTest, PrefixCacheReusesMultiTurnKvWithoutChangingGreedyOutput) {
  const auto dir = write_synthetic_qwen3_dir();
  {
    aether::EngineOptions cached_opts;
    cached_opts.context_limit = 64;
    cached_opts.num_threads = 2;
    cached_opts.device = aether::DeviceSelection::Cpu;
    cached_opts.enable_prefix_cache = true;

    aether::EngineOptions uncached_opts = cached_opts;
    uncached_opts.enable_prefix_cache = false;

    auto e_cached = aether::InferenceEngine::load(dir, cached_opts);
    auto e_uncached = aether::InferenceEngine::load(dir, uncached_opts);
    ASSERT_TRUE(e_cached.is_ok()) << e_cached.status().to_string();
    ASSERT_TRUE(e_uncached.is_ok()) << e_uncached.status().to_string();

    aether::SamplingParams greedy;
    greedy.temperature = 0.0f;

    const std::vector<int32_t> turn1_prompt = {1, 2, 3};
    auto c1 = e_cached.value()->generate(turn1_prompt, 4, greedy);
    auto u1 = e_uncached.value()->generate(turn1_prompt, 4, greedy);
    ASSERT_TRUE(c1.is_ok()) << c1.status().to_string();
    ASSERT_TRUE(u1.is_ok()) << u1.status().to_string();
    EXPECT_EQ(c1.value().prefix_cache_hit_tokens, 0);
    EXPECT_EQ(u1.value().prefix_cache_hit_tokens, 0);
    EXPECT_EQ(c1.value().generated_tokens, u1.value().generated_tokens);

    // Turn 2 extends turn 1 prompt + generated tokens + new user tokens.
    std::vector<int32_t> turn2_prompt = turn1_prompt;
    turn2_prompt.insert(turn2_prompt.end(), c1.value().generated_tokens.begin(),
                        c1.value().generated_tokens.end());
    turn2_prompt.push_back(5);
    turn2_prompt.push_back(6);

    auto c2 = e_cached.value()->generate(turn2_prompt, 4, greedy);
    auto u2 = e_uncached.value()->generate(turn2_prompt, 4, greedy);
    ASSERT_TRUE(c2.is_ok()) << c2.status().to_string();
    ASSERT_TRUE(u2.is_ok()) << u2.status().to_string();
    EXPECT_GT(c2.value().prefix_cache_hit_tokens, 0);
    EXPECT_EQ(u2.value().prefix_cache_hit_tokens, 0);
    EXPECT_EQ(c2.value().generated_tokens, u2.value().generated_tokens);

    // Turn 3 diverges after token {1, 2, 3}: verify rollback to diverging LCP matches uncached.
    const std::vector<int32_t> turn3_prompt = {1, 2, 3, 9, 10};
    auto c3 = e_cached.value()->generate(turn3_prompt, 4, greedy);
    auto u3 = e_uncached.value()->generate(turn3_prompt, 4, greedy);
    ASSERT_TRUE(c3.is_ok()) << c3.status().to_string();
    ASSERT_TRUE(u3.is_ok()) << u3.status().to_string();
    EXPECT_EQ(c3.value().prefix_cache_hit_tokens, 3);
    EXPECT_EQ(u3.value().prefix_cache_hit_tokens, 0);
    EXPECT_EQ(c3.value().generated_tokens, u3.value().generated_tokens);

    bool stopped = false;
    auto stop = [&](int32_t, std::string_view) { stopped = true; };
    auto early = e_cached.value()->generate(turn3_prompt, 4, greedy, stop, nullptr, nullptr, {}, &stopped);
    ASSERT_TRUE(early);
    EXPECT_EQ(early.value().generated_tokens.size(), 1u);
    auto replay = e_cached.value()->generate(turn3_prompt, 4, greedy);
    ASSERT_TRUE(replay);
    EXPECT_EQ(replay.value().prefix_cache_hit_tokens, static_cast<int>(turn3_prompt.size()));
    EXPECT_EQ(replay.value().generated_tokens, u3.value().generated_tokens);
  }
  std::filesystem::remove_all(dir);
}

TEST(TransformerTest, RopeScalingTableAndForwardDiffersFromDefault) {
  aether::ModelConfig base_cfg;
  base_cfg.head_dim = 16;
  base_cfg.rope_theta = 10000.0;
  base_cfg.max_position_embeddings = 128;

  const auto base_tbl = aether::build_rope_cos_sin_table(base_cfg, 8);
  ASSERT_EQ(base_tbl.size(), 8u * 16u);
  EXPECT_NEAR(aether::rope_mscale(base_cfg), 1.0, 1e-9);

  aether::ModelConfig lin_cfg = base_cfg;
  lin_cfg.rope_scaling_type = "linear";
  lin_cfg.rope_scaling_factor = 2.0;
  const auto lin_inv = aether::compute_rope_inv_freq(lin_cfg);
  const auto base_inv = aether::compute_rope_inv_freq(base_cfg);
  ASSERT_EQ(lin_inv.size(), base_inv.size());
  for (size_t i = 0; i < base_inv.size(); ++i) {
    EXPECT_NEAR(lin_inv[i], base_inv[i] * 0.5, 1e-12);
  }

  aether::ModelConfig yarn_cfg = base_cfg;
  yarn_cfg.rope_scaling_type = "yarn";
  yarn_cfg.rope_scaling_factor = 4.0;
  yarn_cfg.rope_original_max_pos = 32;
  const double ms = aether::rope_mscale(yarn_cfg);
  EXPECT_GT(ms, 1.0);
  const auto yarn_tbl = aether::build_rope_cos_sin_table(yarn_cfg, 8);
  // At pos=0, cos=mscale and sin=0.
  EXPECT_NEAR(yarn_tbl[0], static_cast<float>(ms), 1e-5f);
  EXPECT_NEAR(yarn_tbl[1], 0.0f, 1e-6f);

  aether::ModelConfig l3_cfg = base_cfg;
  l3_cfg.rope_scaling_type = "llama3";
  l3_cfg.rope_scaling_factor = 8.0;
  l3_cfg.rope_original_max_pos = 64;
  const auto l3_inv = aether::compute_rope_inv_freq(l3_cfg);
  EXPECT_LT(l3_inv.back(), base_inv.back());

  aether::ModelConfig gguf_rf_cfg = base_cfg;
  gguf_rf_cfg.rope_freq_factors.assign(8, 4.0);
  const auto rf_inv = aether::compute_rope_inv_freq(gguf_rf_cfg);
  for (size_t i = 0; i < rf_inv.size(); ++i) {
    EXPECT_NEAR(rf_inv[i], base_inv[i] / 4.0, 1e-12);
  }

  // Verify CpuBackend::rope_inplace matches CpuBackend::rope_inplace_cs for default RoPE.
  aether::CpuBackend cpu(1);
  std::vector<float> a = {1.0f, 0.5f, -0.25f, 0.75f, 0.1f, 0.2f, 0.3f, 0.4f};
  std::vector<float> b = a;
  aether::ModelConfig small_cfg = base_cfg;
  small_cfg.head_dim = 4;
  const auto small_tbl = aether::build_rope_cos_sin_table(small_cfg, 4);
  ASSERT_TRUE(cpu.rope_inplace(a, 2, 4, 2, small_cfg.rope_theta).is_ok());
  ASSERT_TRUE(cpu.rope_inplace_cs(b, 2, 4, std::span<const float>(small_tbl.data() + 2 * 4, 4)).is_ok());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_NEAR(a[i], b[i], 1e-5f);
  }

  // End-to-end forward comparison: synthetic tiny model unscaled vs YaRN scaling.
  const auto dir_base = write_synthetic_qwen3_dir();
  const auto dir_yarn = std::filesystem::temp_directory_path() / "aether_test_qwen3_yarn";
  std::filesystem::remove_all(dir_yarn);
  std::filesystem::copy(dir_base, dir_yarn, std::filesystem::copy_options::recursive);
  {
    std::ifstream ifs(dir_yarn / "config.json");
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string cfg_txt = oss.str();
    const size_t pos = cfg_txt.rfind('}');
    ASSERT_NE(pos, std::string::npos);
    cfg_txt.replace(
        pos, 1,
        ",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":16}}");
    std::ofstream ofs(dir_yarn / "config.json", std::ios::binary | std::ios::trunc);
    ofs << cfg_txt;
  }

  double max_diff = 0.0;
  {
    aether::EngineOptions opts;
    opts.context_limit = 32;
    opts.num_threads = 2;
    auto eb = aether::InferenceEngine::load(dir_base, opts);
    auto ey = aether::InferenceEngine::load(dir_yarn, opts);
    ASSERT_TRUE(eb.is_ok()) << eb.status().to_string();
    ASSERT_TRUE(ey.is_ok()) << ey.status().to_string();
    const std::vector<int32_t> tokens = {1, 2, 3, 4};
    auto fb = eb.value()->forward(tokens);
    auto fy = ey.value()->forward(tokens);
    ASSERT_TRUE(fb.is_ok());
    ASSERT_TRUE(fy.is_ok());
    ASSERT_EQ(fb.value().size(), fy.value().size());
    for (size_t i = 0; i < fb.value().size(); ++i) {
      max_diff = std::max(max_diff, std::abs(static_cast<double>(fb.value()[i]) -
                                             static_cast<double>(fy.value()[i])));
    }
  }
  EXPECT_GT(max_diff, 1e-5);

  std::filesystem::remove_all(dir_base);
  std::filesystem::remove_all(dir_yarn);
}

}  // namespace
