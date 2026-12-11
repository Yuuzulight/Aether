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
    data[i] = base_val * (static_cast<float>((i % 7) - 3) * 0.1f + 0.05f);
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

}  // namespace
