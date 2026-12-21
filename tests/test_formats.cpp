#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "aether/format/gguf.hpp"
#include "aether/format/json.hpp"
#include "aether/format/safetensors.hpp"

namespace {

std::filesystem::path make_temp_dir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / ("aether_fmt_" + name);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
  std::ofstream out(p, std::ios::binary);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

void push_le32(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void push_le64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void push_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
  push_le64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

TEST(FormatsJsonTest, ValidAndDepthLimited) {
  auto ok = aether::parse_json(R"({"a":[1,-2.5,true,null,"\u0041\uD83D\uDE00"]})");
  ASSERT_TRUE(ok.is_ok());
  EXPECT_TRUE(ok.value().is_object());
  const auto* arr = ok.value().get("a");
  ASSERT_NE(arr, nullptr);
  EXPECT_EQ(arr->as_array().size(), 5u);
  EXPECT_EQ(arr->as_array()[0].as_int(), 1);
  EXPECT_NEAR(arr->as_array()[1].as_double(), -2.5, 1e-9);
  EXPECT_TRUE(arr->as_array()[2].as_bool());
  EXPECT_TRUE(arr->as_array()[3].is_null());

  // Deep nesting > 64 must fail cleanly.
  std::string deep(80, '[');
  deep += std::string(80, ']');
  auto fail = aether::parse_json(deep, 64);
  EXPECT_FALSE(fail.is_ok());
  EXPECT_EQ(fail.status().code, aether::ErrorCode::ParseError);
}

TEST(FormatsSafetensorsTest, ValidAndRejectsOutOfBounds) {
  const auto dir = make_temp_dir("st");
  const std::string hdr =
      R"({"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
  std::vector<uint8_t> st;
  push_le64(st, hdr.size());
  st.insert(st.end(), hdr.begin(), hdr.end());
  const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const auto* vp = reinterpret_cast<const uint8_t*>(vals);
  st.insert(st.end(), vp, vp + sizeof(vals));

  const auto good_path = dir / "model.safetensors";
  write_bytes(good_path, st);

  {
    auto sf = aether::SafetensorsFile::open(good_path);
    ASSERT_TRUE(sf.is_ok());
    EXPECT_EQ(sf.value()->tensor_count(), 1u);
    auto tv = sf.value()->tensor("w");
    ASSERT_TRUE(tv.is_ok());
    EXPECT_FLOAT_EQ(tv.value().at_f32(3).value(), 4.0f);
    EXPECT_TRUE(sf.value()->verify_all().is_ok());
  }

  // Truncate payload -> must reject bounds
  st.resize(st.size() - 4);
  const auto bad_path = dir / "bad.safetensors";
  write_bytes(bad_path, st);
  {
    auto bad_sf = aether::SafetensorsFile::open(bad_path);
    EXPECT_FALSE(bad_sf.is_ok());
  }

  std::filesystem::remove_all(dir);
}

TEST(FormatsGgufTest, MXFP4RowLayout) {
  const auto dir = make_temp_dir("mxfp4");
  for (uint64_t cols : {16, 32}) {
    std::vector<uint8_t> g;
    push_le32(g, aether::GgufFile::kMagic);
    push_le32(g, 3);
    push_le64(g, 1);
    push_le64(g, 0);
    push_gguf_str(g, "blk.0.ffn_gate_shexp.weight");
    push_le32(g, 2);
    push_le64(g, cols);
    push_le64(g, 2);
    push_le32(g, 39);
    push_le64(g, 0);
    while (g.size() % 32) g.push_back(0);
    g.resize(g.size() + 34, 127);
    auto path = dir / "shared.gguf";
    write_bytes(path, g);
    auto file = aether::GgufFile::open(path);
    if (cols == 16) {
      EXPECT_FALSE(file.is_ok());
      continue;
    }
    ASSERT_TRUE(file.is_ok()) << file.status().message;
    auto raw = file.value()->tensor_bytes("blk.0.ffn_gate_shexp.weight");
    ASSERT_TRUE(raw.is_ok());
    EXPECT_EQ(raw.value().size(), 34u);
    EXPECT_STREQ(aether::ggml_type_name(39), "MXFP4");
  }
  std::filesystem::remove_all(dir);
}

TEST(FormatsGgufTest, ValidV3AndCorruptRejection) {
  const auto dir = make_temp_dir("gguf");
  std::vector<uint8_t> g;
  push_le32(g, aether::GgufFile::kMagic);
  push_le32(g, 3);      // version 3
  push_le64(g, 1);      // tensor_count = 1
  push_le64(g, 1);      // kv_count = 1
  push_gguf_str(g, "general.architecture");
  push_le32(g, 8);      // string type
  push_gguf_str(g, "llama");

  // Tensor descriptor: shape [2, 2] in ggml order -> [2, 2], F32, offset 0
  push_gguf_str(g, "tok.weight");
  push_le32(g, 2);
  push_le64(g, 2);
  push_le64(g, 2);
  push_le32(g, 0);      // F32
  push_le64(g, 0);      // offset

  while (g.size() % 32 != 0) g.push_back(0);
  const float vals[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  const auto* vp = reinterpret_cast<const uint8_t*>(vals);
  g.insert(g.end(), vp, vp + sizeof(vals));

  const auto good_path = dir / "valid.gguf";
  write_bytes(good_path, g);

  {
    auto gf = aether::GgufFile::open(good_path);
    ASSERT_TRUE(gf.is_ok());
    EXPECT_EQ(gf.value()->version(), 3u);
    EXPECT_EQ(gf.value()->tensor_count(), 1u);
    auto tv = gf.value()->tensor_view("tok.weight");
    ASSERT_TRUE(tv.is_ok());
    EXPECT_FLOAT_EQ(tv.value().at_f32(2).value(), 30.0f);
  }

  // Corrupt magic -> must fail
  g[0] = 'X';
  const auto bad_magic = dir / "bad_magic.gguf";
  write_bytes(bad_magic, g);
  {
    EXPECT_FALSE(aether::GgufFile::open(bad_magic).is_ok());
  }

  std::filesystem::remove_all(dir);
}

}  // namespace
