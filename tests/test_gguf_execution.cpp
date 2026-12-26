#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "aether/core/dtype.hpp"
#include "aether/format/gguf.hpp"
#include "aether/quant/formats.hpp"
#include "aether/runtime/engine.hpp"

namespace {

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void push_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void push_f32(std::vector<uint8_t>& b, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  push_u32(b, u);
}

void push_str(std::vector<uint8_t>& b, std::string_view s) {
  push_u64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

void push_kv_str(std::vector<uint8_t>& b, std::string_view k, std::string_view v) {
  push_str(b, k);
  push_u32(b, 8);
  push_str(b, v);
}

void push_kv_u32(std::vector<uint8_t>& b, std::string_view k, uint32_t v) {
  push_str(b, k);
  push_u32(b, 4);
  push_u32(b, v);
}

void push_kv_f32(std::vector<uint8_t>& b, std::string_view k, float v) {
  push_str(b, k);
  push_u32(b, 6);
  push_f32(b, v);
}

TEST(GgufExecutionTest, LoadsConfigTokenizerAndQ8TensorAndGeneratesOnCpu) {
  const auto path = std::filesystem::temp_directory_path() / "aether_mini_exec.gguf";
  std::filesystem::remove(path);

  // Dimensions aligned cleanly to 32 for Q8_0 quantized weights (hidden=32, inter=32, vocab=16)
  constexpr int64_t VOCAB = 16;
  constexpr int64_t HIDDEN = 32;
  constexpr int64_t INTER = 32;

  std::vector<std::string> tokens = {
      "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
      "h", "e", "l", "o", " ", "u", "s", "r", "", std::string("i\0d", 3), "he", "he"
  };

  struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;  // 0=F32, 8=Q8_0
    std::vector<uint8_t> bytes;
  };
  std::vector<TensorSpec> specs;

  auto make_f32_1d = [&](const std::string& name, size_t n, float val) {
    std::vector<uint8_t> d;
    d.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) push_f32(d, val);
    specs.push_back({name, {static_cast<uint64_t>(n)}, 0, std::move(d)});
  };

  auto make_q8_2d = [&](const std::string& name, int64_t cols, int64_t rows, float scale) {
    // Q8_0: cols must be multiple of 32; 34 bytes per 32-weight block
    const size_t nblocks = static_cast<size_t>(rows) * (static_cast<size_t>(cols) / 32);
    std::vector<uint8_t> d(nblocks * 34, 0);
    const uint16_t s16 = aether::f32_to_f16(scale);
    for (size_t b = 0; b < nblocks; ++b) {
      std::memcpy(d.data() + b * 34, &s16, 2);
      for (int i = 0; i < 32; ++i) {
        d[b * 34 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7) - 3));
      }
    }
    specs.push_back({name, {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)}, 8, std::move(d)});
  };

  make_q8_2d("token_embd.weight", HIDDEN, VOCAB, 0.02f);
  make_f32_1d("output_norm.weight", HIDDEN, 1.0f);
  make_q8_2d("output.weight", HIDDEN, VOCAB, 0.02f);
  make_f32_1d("blk.0.attn_norm.weight", HIDDEN, 1.0f);
  make_q8_2d("blk.0.attn_q.weight", HIDDEN, HIDDEN, 0.01f);
  make_q8_2d("blk.0.attn_k.weight", HIDDEN, 16, 0.01f);  // error guard: hidden!=16? wait kv_heads=1, head_dim=16 -> 16! Use 32x32!
  specs.pop_back();
  make_q8_2d("blk.0.attn_k.weight", HIDDEN, HIDDEN, 0.01f);
  make_q8_2d("blk.0.attn_v.weight", HIDDEN, HIDDEN, 0.01f);
  make_q8_2d("blk.0.attn_output.weight", HIDDEN, HIDDEN, 0.01f);
  make_f32_1d("blk.0.attn_q_norm.weight", 16, 1.0f);
  make_f32_1d("blk.0.attn_k_norm.weight", 16, 1.0f);
  make_f32_1d("blk.0.ffn_norm.weight", HIDDEN, 1.0f);
  make_q8_2d("blk.0.ffn_gate.weight", HIDDEN, INTER, 0.01f);
  make_q8_2d("blk.0.ffn_up.weight", HIDDEN, INTER, 0.01f);
  make_q8_2d("blk.0.ffn_down.weight", INTER, HIDDEN, 0.01f);

  std::vector<uint8_t> buf;
  push_u32(buf, aether::GgufFile::kMagic);
  push_u32(buf, 3);
  push_u64(buf, specs.size());
  push_u64(buf, 14);

  push_kv_str(buf, "general.architecture", "qwen3");
  push_kv_u32(buf, "qwen3.block_count", 1);
  push_kv_u32(buf, "qwen3.embedding_length", HIDDEN);
  push_kv_u32(buf, "qwen3.feed_forward_length", INTER);
  push_kv_u32(buf, "qwen3.attention.head_count", 2);
  push_kv_u32(buf, "qwen3.attention.head_count_kv", 2);
  push_kv_u32(buf, "qwen3.attention.key_length", 16);
  push_kv_f32(buf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
  push_kv_f32(buf, "qwen3.rope.freq_base", 10000.0f);
  push_kv_u32(buf, "qwen3.context_length", 64);
  push_kv_u32(buf, "tokenizer.ggml.eos_token_id", 3);

  // Array: tokenizer.ggml.tokens
  push_str(buf, "tokenizer.ggml.tokens");
  push_u32(buf, 9);
  push_u32(buf, 8);
  push_u64(buf, tokens.size());
  for (const auto& t : tokens) push_str(buf, t);

  // Array: tokenizer.ggml.token_type (int32 = 5)
  push_str(buf, "tokenizer.ggml.token_type");
  push_u32(buf, 9);
  push_u32(buf, 5);
  push_u64(buf, tokens.size());
  for (size_t i = 0; i < tokens.size(); ++i) push_u32(buf, (i >= 1 && i <= 3) ? 3u : 1u);

  // Array: tokenizer.ggml.merges
  push_str(buf, "tokenizer.ggml.merges");
  push_u32(buf, 9);
  push_u32(buf, 8);
  push_u64(buf, 3);
  push_str(buf, "invalid");
  push_str(buf, "h e");
  push_str(buf, "h e");

  uint64_t off = 0;
  for (const auto& s : specs) {
    push_str(buf, s.name);
    push_u32(buf, static_cast<uint32_t>(s.dims.size()));
    for (uint64_t d : s.dims) push_u64(buf, d);
    push_u32(buf, s.type);
    push_u64(buf, off);
    off += s.bytes.size();
  }
  while ((buf.size() % 32) != 0) buf.push_back(0);
  for (const auto& s : specs) buf.insert(buf.end(), s.bytes.begin(), s.bytes.end());

  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }

  {
    aether::EngineOptions opts;
    opts.device = aether::DeviceSelection::Cpu;
    opts.context_limit = 32;
    auto eng_res = aether::InferenceEngine::load(path, opts);
    ASSERT_TRUE(eng_res.is_ok()) << eng_res.status().to_string();
    auto& eng = *eng_res.value();
    ASSERT_TRUE(eng.has_tokenizer());
    auto enc = eng.tokenizer().encode("<|im_start|>he");
    ASSERT_TRUE(enc.is_ok()) << enc.status().to_string();
    EXPECT_EQ(eng.tokenizer().vocab_size(), tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i)
      EXPECT_EQ(eng.tokenizer().token_string(static_cast<int32_t>(i)), tokens[i]);
    ASSERT_EQ(enc.value(), (std::vector<int32_t>{1, 14}));
    auto copy = eng.tokenizer();
    EXPECT_EQ(copy.find_token_id("he"), 14);
    EXPECT_EQ(copy.find_token_id(""), 12);
    EXPECT_EQ(copy.find_token_id(std::string_view("i\0d", 3)), 13);
    EXPECT_EQ(copy.find_token_id("absent"), -1);
    EXPECT_TRUE(copy.token_string(-1).empty());
    EXPECT_TRUE(copy.token_string(16).empty());
    const std::vector<int32_t> edge{12, 13, 15};
    auto edge_decoded = copy.decode(edge);
    ASSERT_TRUE(edge_decoded);
    EXPECT_EQ(edge_decoded.value(), std::string("i\0dhe", 5));
    EXPECT_FALSE(copy.decode(std::vector<int32_t>{-1}));
    EXPECT_FALSE(copy.decode(std::vector<int32_t>{16}));
    auto decoded = eng.tokenizer().decode(enc.value(), true);
    ASSERT_TRUE(decoded);
    EXPECT_EQ(decoded.value(), "he");
    auto gen = eng.generate(enc.value(), 4);
    ASSERT_TRUE(gen.is_ok()) << gen.status().to_string();
    EXPECT_EQ(gen.value().generated_tokens.size(), 4u);
  }
  std::filesystem::remove(path);
}

}  // namespace
