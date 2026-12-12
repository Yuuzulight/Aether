#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/core/sha256.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/json.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/memory/paged_table.hpp"
#include "aether/runtime/engine.hpp"
#include "test_utils.hpp"

namespace {

std::filesystem::path write_temp_file(const std::filesystem::path& path,
                                      const std::vector<uint8_t>& bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return path;
}

void push_le64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

struct MiniTensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> data;
};

std::filesystem::path build_synthetic_model_dir(const std::filesystem::path& dir) {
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
      "num_hidden_layers": 1,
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

  std::vector<MiniTensor> list;
  auto add = [&](const std::string& n, std::vector<int64_t> s) {
    int64_t count = 1;
    for (int64_t d : s) count *= d;
    std::vector<float> vals(static_cast<size_t>(count), 0.05f);
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = ((i % 5) - 2) * 0.04f;
    list.push_back({n, std::move(s), std::move(vals)});
  };
  add("model.embed_tokens.weight", {16, 8});
  add("model.norm.weight", {8});
  add("model.layers.0.input_layernorm.weight", {8});
  add("model.layers.0.post_attention_layernorm.weight", {8});
  add("model.layers.0.self_attn.q_proj.weight", {8, 8});
  add("model.layers.0.self_attn.k_proj.weight", {4, 8});
  add("model.layers.0.self_attn.v_proj.weight", {4, 8});
  add("model.layers.0.self_attn.o_proj.weight", {8, 8});
  add("model.layers.0.self_attn.q_norm.weight", {4});
  add("model.layers.0.self_attn.k_norm.weight", {4});
  add("model.layers.0.mlp.gate_proj.weight", {16, 8});
  add("model.layers.0.mlp.up_proj.weight", {16, 8});
  add("model.layers.0.mlp.down_proj.weight", {8, 16});

  std::string hdr = "{";
  uint64_t offset = 0;
  std::vector<uint8_t> raw;
  for (size_t i = 0; i < list.size(); ++i) {
    if (i > 0) hdr += ",";
    const uint64_t bytes = list[i].data.size() * sizeof(float);
    hdr += "\"" + list[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t d = 0; d < list[i].shape.size(); ++d) {
      if (d > 0) hdr += ",";
      hdr += std::to_string(list[i].shape[d]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," +
           std::to_string(offset + bytes) + "]}";
    const size_t old = raw.size();
    raw.resize(old + bytes);
    std::memcpy(raw.data() + old, list[i].data.data(), bytes);
    offset += bytes;
  }
  hdr += "}";

  std::vector<uint8_t> file_bytes;
  push_le64(file_bytes, hdr.size());
  file_bytes.insert(file_bytes.end(), hdr.begin(), hdr.end());
  file_bytes.insert(file_bytes.end(), raw.begin(), raw.end());
  write_temp_file(dir / "model.safetensors", file_bytes);
  return dir;
}

TEST(ReliabilityTest, RejectsMalformedTruncatedAndOverflowFormats) {
  const auto tmp = std::filesystem::temp_directory_path() / "aether_rel_formats";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  // 1. Truncated Safetensors (< 8 bytes)
  {
    const auto p = write_temp_file(tmp / "tiny.safetensors", {1, 2, 3, 4});
    EXPECT_FALSE(aether::SafetensorsFile::open(p).is_ok());
  }
  // 2. Huge bogus header length in Safetensors
  {
    std::vector<uint8_t> b;
    push_le64(b, 0x00FFFFFFFFFFFFFFull);
    b.push_back('{');
    b.push_back('}');
    const auto p = write_temp_file(tmp / "huge_hdr.safetensors", b);
    EXPECT_FALSE(aether::SafetensorsFile::open(p).is_ok());
  }
  // 3. Out-of-bounds tensor data_offsets
  {
    const std::string hdr = R"({"x":{"dtype":"F32","shape":[100],"data_offsets":[0,400]}})";
    std::vector<uint8_t> b;
    push_le64(b, hdr.size());
    b.insert(b.end(), hdr.begin(), hdr.end());
    b.resize(b.size() + 16, 0);
    const auto p = write_temp_file(tmp / "oob.safetensors", b);
    EXPECT_FALSE(aether::SafetensorsFile::open(p).is_ok());
  }
  // 4. Bad GGUF magic & unsupported version
  {
    const auto p = write_temp_file(tmp / "bad_magic.gguf", {'N', 'O', 'P', 'E', 3, 0, 0, 0});
    EXPECT_FALSE(aether::GgufFile::open(p).is_ok());
  }
  {
    const auto p = write_temp_file(tmp / "bad_ver.gguf",
                                   {'G', 'G', 'U', 'F', 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    EXPECT_FALSE(aether::GgufFile::open(p).is_ok());
  }
  // 5. Deeply nested JSON (> 64)
  {
    std::string deep(80, '[');
    deep += "1";
    deep.append(80, ']');
    auto j = aether::parse_json(deep, 64);
    EXPECT_FALSE(j.is_ok());
    EXPECT_EQ(j.status().code, aether::ErrorCode::ParseError);
  }
  std::filesystem::remove_all(tmp);
}

TEST(ReliabilityTest, RejectsOobTokensAndRecoversFromZeroBudget) {
  const auto dir = std::filesystem::temp_directory_path() / "aether_rel_engine";
  {
    build_synthetic_model_dir(dir);
    aether::EngineOptions opts;
    opts.device = aether::DeviceSelection::Cpu;
    opts.context_limit = 32;
    auto eng = aether::InferenceEngine::load(dir, opts);
    ASSERT_TRUE(eng.is_ok()) << eng.status().to_string();

    const int32_t neg_tok[1] = {-1};
    EXPECT_FALSE(eng.value()->forward(neg_tok).is_ok());
    const int32_t high_tok[1] = {16};
    EXPECT_FALSE(eng.value()->forward(high_tok).is_ok());
    const int32_t max_tok[1] = {std::numeric_limits<int32_t>::max()};
    EXPECT_FALSE(eng.value()->forward(max_tok).is_ok());

    // Valid call afterward must succeed cleanly
    const int32_t ok_toks[2] = {1, 2};
    auto logits = eng.value()->forward(ok_toks);
    ASSERT_TRUE(logits.is_ok());
    EXPECT_EQ(logits.value().size(), 16u);
  }
  std::filesystem::remove_all(dir);

  // Zero VRAM budget rejection + live recovery in ThreeTierPagedTable
  const auto page_path = std::filesystem::temp_directory_path() / "aether_rel_paged.bin";
  {
    std::vector<uint8_t> zeros(8192, 0x3A);
    write_temp_file(page_path, zeros);
    aether::ThreeTierConfig cfg;
    cfg.page_count = 2;
    cfg.page_bytes = 4096;
    cfg.vram_budget_bytes = 0;  // reject GPU placement initially (non-unified, zero VRAM budget)
    cfg.ram_budget_bytes = 4096;
    cfg.unified_memory = false;
    auto tbl = aether::ThreeTierPagedTable::create(page_path, cfg, nullptr);
    ASSERT_TRUE(tbl.is_ok()) << tbl.status().to_string();

    EXPECT_TRUE(tbl.value()->ensure_resident(0, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.value()->resize_budget(4096, 4096).is_ok());
    // With CUDA present (and GPU tests enabled), promoting to GpuVram after expanding budget succeeds cleanly.
    if (!aether::testing::aether_skip_gpu_tests() && aether::CudaDriver::instance().available()) {
      auto cuda = aether::CudaBackend::create(0);
      if (cuda) {
        auto tbl_gpu = aether::ThreeTierPagedTable::create(page_path, cfg, cuda.value().get());
        ASSERT_TRUE(tbl_gpu.is_ok());
        EXPECT_FALSE(tbl_gpu.value()->ensure_resident(0, aether::MemoryTier::GpuVram).is_ok());
        EXPECT_TRUE(tbl_gpu.value()->resize_budget(4096, 4096).is_ok());
        EXPECT_TRUE(tbl_gpu.value()->ensure_resident(0, aether::MemoryTier::GpuVram).is_ok());
      }
    }
  }
  std::filesystem::remove(page_path);
}

TEST(ReliabilityTest, Sha256TamperDetectionThreadSafetyAndCancellation) {
  const auto f = std::filesystem::temp_directory_path() / "aether_rel_tamper.bin";
  write_temp_file(f, {10, 20, 30, 40, 50, 60});
  const auto h1 = aether::Sha256::hash_file_hex(f).value();
  write_temp_file(f, {10, 20, 31, 40, 50, 60});
  const auto h2 = aether::Sha256::hash_file_hex(f).value();
  EXPECT_NE(h1, h2);
  std::filesystem::remove(f);

  // Concurrent CpuBackend operations across 4 threads
  aether::CpuBackend cpu(2);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t]() {
      std::vector<float> a(64, static_cast<float>(t + 1) * 0.25f);
      std::vector<float> b(64, 0.5f);
      std::vector<float> out(64);
      auto w = aether::Tensor::from_f32({64}, b).value();
      for (int iter = 0; iter < 50; ++iter) {
        if (!cpu.rms_norm(out, a, w.as_view(), 1e-6).is_ok() ||
            !cpu.swiglu(out, a, b).is_ok() ||
            !cpu.add_inplace(out, a).is_ok()) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(failures.load(), 0);

  // Cancellation race + clean recovery
  const auto dir = std::filesystem::temp_directory_path() / "aether_rel_cancel";
  {
    build_synthetic_model_dir(dir);
    aether::EngineOptions opts;
    opts.device = aether::DeviceSelection::Cpu;
    opts.context_limit = 32;
    auto eng = aether::InferenceEngine::load(dir, opts).value();
    std::atomic<bool> cancel{true};
    const int32_t prompt[2] = {1, 2};
    auto r1 = eng->generate(prompt, 16, {}, nullptr, &cancel);
    EXPECT_FALSE(r1.is_ok());
    EXPECT_EQ(r1.status().code, aether::ErrorCode::Cancelled);

    cancel.store(false);
    auto r2 = eng->generate(prompt, 4, {}, nullptr, &cancel);
    ASSERT_TRUE(r2.is_ok());
    EXPECT_EQ(r2.value().generated_tokens.size(), 4u);
  }
  std::filesystem::remove_all(dir);
}

}  // namespace
