#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

}  // namespace
