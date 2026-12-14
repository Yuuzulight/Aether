#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "aether/format/gguf.hpp"
#include "aether/vision/vision_encoder.hpp"

namespace {

std::vector<uint8_t> make_2x2_bmp() {
  std::vector<uint8_t> bmp(70, 0);
  bmp[0] = 'B';
  bmp[1] = 'M';
  bmp[2] = 70;
  bmp[10] = 54;  // pixel offset
  bmp[14] = 40;  // DIB header size
  bmp[18] = 2;   // width = 2
  bmp[22] = 2;   // height = 2
  bmp[26] = 1;   // planes
  bmp[28] = 24;  // 24 bpp
  // Row 0 (bottom): (B, G, R) x 2 + 2 bytes pad
  bmp[54] = 255; bmp[55] = 0;   bmp[56] = 0;    // blue
  bmp[57] = 0;   bmp[58] = 255; bmp[59] = 0;    // green
  // Row 1 (top):
  bmp[62] = 0;   bmp[63] = 0;   bmp[64] = 255;  // red
  bmp[65] = 255; bmp[66] = 255; bmp[67] = 255;  // white
  return bmp;
}

std::string to_base64(const std::vector<uint8_t>& data) {
  static constexpr char kTbl[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < data.size(); i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < data.size()) ? data[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < data.size()) ? data[i + 2] : 0u;
    const uint32_t t = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTbl[(t >> 18) & 63]);
    out.push_back(kTbl[(t >> 12) & 63]);
    out.push_back((i + 1 < data.size()) ? kTbl[(t >> 6) & 63] : '=');
    out.push_back((i + 2 < data.size()) ? kTbl[t & 63] : '=');
  }
  return out;
}

TEST(VisionTest, DecodesBase64BmpAndPpmAndEncodesPatches) {
  const auto bmp = make_2x2_bmp();
  const std::string uri = "data:image/bmp;base64," + to_base64(bmp);

  auto enc = aether::VisionEncoder::create_default();
  auto feats_res = enc.encode_image_url(uri);
  ASSERT_TRUE(feats_res.is_ok()) << feats_res.status().to_string();
  const auto& f = feats_res.value();
  EXPECT_EQ(f.orig_width, 2);
  EXPECT_EQ(f.orig_height, 2);
  EXPECT_EQ(f.num_patches, 4);
  EXPECT_GT(f.embed_dim, 0);
  EXPECT_FALSE(f.pooled_embedding.empty());
  for (float v : f.pooled_embedding) EXPECT_TRUE(std::isfinite(v));
  EXPECT_NE(f.prompt_tag.find("[vision: 2x2"), std::string::npos);

  // PPM P6 test
  const std::string ppm_hdr = "P6\n2 1\n255\n";
  std::vector<uint8_t> ppm(ppm_hdr.begin(), ppm_hdr.end());
  ppm.insert(ppm.end(), {255, 0, 0, 0, 255, 0});
  auto ppm_img = aether::decode_image_bytes(ppm);
  ASSERT_TRUE(ppm_img.is_ok()) << ppm_img.status().to_string();
  EXPECT_EQ(ppm_img.value().width, 2);
  EXPECT_EQ(ppm_img.value().height, 1);
  EXPECT_NEAR(ppm_img.value().rgb_hwc[0], 1.0f, 1e-4f);
  EXPECT_NEAR(ppm_img.value().rgb_hwc[4], 1.0f, 1e-4f);
}

TEST(VisionTest, RejectsMalformedRemoteAndUnsupportedPayloadsCleanly) {
  auto enc = aether::VisionEncoder::create_default();
  EXPECT_FALSE(enc.encode_image_url("https://example.com/pic.png").is_ok());
  EXPECT_FALSE(enc.encode_image_url("data:image/bmp;base64,!!!invalid!!!").is_ok());

  const uint8_t fake_png[] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  auto st_png = aether::decode_image_bytes(fake_png);
  EXPECT_FALSE(st_png.is_ok());
  EXPECT_EQ(st_png.status().code, aether::ErrorCode::ParseError);
}

TEST(VisionTest, DecodesCompressedPngJpegGifAndWebpAndEnforcesMaxDim) {
  static const std::vector<uint8_t> kPng4x4 = {
      137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4,
      0, 0, 0, 4, 8, 2, 0, 0, 0, 38, 147, 9, 41, 0, 0, 0, 20, 73, 68, 65,
      84, 120, 156, 99, 248, 207, 192, 192, 0, 195, 196, 128, 255, 255, 255, 3, 0, 146, 161, 5,
      251, 36, 2, 172, 230, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130};
  static const std::vector<uint8_t> kJpeg4x4 = {
      255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
      255, 219, 0, 67, 0, 8, 6, 6, 7, 6, 5, 8, 7, 7, 7, 9, 9, 8, 10, 12,
      20, 13, 12, 11, 11, 12, 25, 18, 19, 15, 20, 29, 26, 31, 30, 29, 26, 28, 28, 32,
      36, 46, 39, 32, 34, 44, 35, 28, 28, 40, 55, 41, 44, 48, 49, 52, 52, 52, 31, 39,
      57, 61, 56, 50, 60, 46, 51, 52, 50, 255, 219, 0, 67, 1, 9, 9, 9, 12, 11, 12,
      24, 13, 13, 24, 50, 33, 28, 33, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
      50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
      50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
      50, 50, 255, 192, 0, 17, 8, 0, 4, 0, 4, 3, 1, 34, 0, 2, 17, 1, 3, 17, 1,
      255, 196, 0, 31, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 16, 0, 2, 1, 3,
      3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33,
      49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21,
      82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41,
      42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86,
      87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122,
      131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164,
      165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198,
      199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231,
      232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 196, 0, 31, 1, 0,
      3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4,
      5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 17, 0, 2, 1, 2, 4, 4, 3, 4,
      7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65,
      81, 7, 97, 113, 19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240,
      21, 98, 114, 209, 10, 22, 36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42,
      53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88,
      89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131,
      132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165,
      166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199,
      200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233,
      234, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3,
      17, 0, 63, 0, 199, 248, 89, 240, 183, 71, 248, 137, 225, 155, 173, 99, 91, 212, 53, 81,
      117, 21, 227, 90, 175, 147, 50, 96, 162, 199, 25, 25, 220, 140, 115, 243, 17, 215, 160, 20,
      81, 69, 0, 127, 255, 217};
  static const std::vector<uint8_t> kGif4x4 = {
      71, 73, 70, 56, 55, 97, 4, 0, 4, 0, 130, 0, 0, 255, 255, 255, 0, 255, 0, 255,
      0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 44, 0, 0,
      0, 0, 4, 0, 4, 0, 0, 8, 13, 0, 5, 4, 24, 64, 160, 160, 193, 131, 5, 1,
      4, 4, 0, 59};
  static const std::vector<uint8_t> kWebp4x4 = {
      82, 73, 70, 70, 68, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 32, 56, 0, 0, 0,
      144, 1, 0, 157, 1, 42, 4, 0, 4, 0, 1, 64, 38, 37, 148, 0, 2, 231, 69, 172,
      0, 0, 254, 254, 94, 161, 255, 158, 127, 137, 97, 63, 57, 233, 103, 125, 219, 19, 225, 95,
      130, 168, 84, 0, 128, 103, 252, 125, 249, 184, 70, 104, 99, 121, 32, 0};

  for (const auto* fixture : {&kPng4x4, &kJpeg4x4, &kGif4x4, &kWebp4x4}) {
    auto res = aether::decode_image_bytes(*fixture);
    ASSERT_TRUE(res.is_ok()) << res.status().to_string();
    EXPECT_EQ(res.value().width, 4);
    EXPECT_EQ(res.value().height, 4);
    EXPECT_EQ(res.value().channels, 3);
    ASSERT_EQ(res.value().rgb_hwc.size(), 4u * 4u * 3u);
    for (float v : res.value().rgb_hwc) {
      EXPECT_GE(v, 0.0f);
      EXPECT_LE(v, 1.0f);
    }
    auto too_big = aether::decode_image_bytes(*fixture, 2);
    EXPECT_FALSE(too_big.is_ok());
    EXPECT_EQ(too_big.status().code, aether::ErrorCode::BoundsError);
  }
  // Exact pixel spot-check on lossless 4x4 PNG (red top-left pixel).
  auto png_img = aether::decode_image_bytes(kPng4x4);
  ASSERT_TRUE(png_img.is_ok());
  EXPECT_NEAR(png_img.value().rgb_hwc[0], 1.0f, 1e-4f);
  EXPECT_NEAR(png_img.value().rgb_hwc[1], 0.0f, 1e-4f);
  EXPECT_NEAR(png_img.value().rgb_hwc[2], 0.0f, 1e-4f);
}

TEST(VisionTest, Qwen3VlSyntheticMmprojVitAndMergerForward) {
  const auto path = std::filesystem::temp_directory_path() / "aether_synth_mmproj.gguf";
  std::filesystem::remove(path);

  auto push_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  auto push_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  auto push_f32 = [&](std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
  };
  auto push_str = [&](std::vector<uint8_t>& b, std::string_view s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  };
  auto push_kv_str = [&](std::vector<uint8_t>& b, std::string_view k, std::string_view v) {
    push_str(b, k);
    push_u32(b, 8);
    push_str(b, v);
  };
  auto push_kv_u32 = [&](std::vector<uint8_t>& b, std::string_view k, uint32_t v) {
    push_str(b, k);
    push_u32(b, 4);
    push_u32(b, v);
  };

  constexpr int64_t P = 4, M = 2, D = 16, H = 2, F = 32, PROJ = 12, SIDE = 4;
  constexpr int64_t MERGED_D = D * M * M;  // 64

  struct Spec {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<uint8_t> bytes;
  };
  std::vector<Spec> specs;
  auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, float base, float step) {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    std::vector<uint8_t> d;
    d.reserve(static_cast<size_t>(n) * 4);
    for (uint64_t i = 0; i < n; ++i) {
      push_f32(d, base + step * static_cast<float>(static_cast<int64_t>(i % 11) - 5));
    }
    specs.push_back({name, std::move(dims), std::move(d)});
  };

  add_f32("v.patch_embd.weight", {P, P, 3, D}, 0.01f, 0.005f);
  add_f32("v.patch_embd.weight.1", {P, P, 3, D}, 0.01f, 0.005f);
  add_f32("v.patch_embd.bias", {D}, 0.0f, 0.01f);
  add_f32("v.position_embd.weight", {D, SIDE * SIDE}, 0.0f, 0.01f);
  add_f32("v.blk.0.ln1.weight", {D}, 1.0f, 0.0f);
  add_f32("v.blk.0.ln1.bias", {D}, 0.0f, 0.0f);
  add_f32("v.blk.0.ln2.weight", {D}, 1.0f, 0.0f);
  add_f32("v.blk.0.ln2.bias", {D}, 0.0f, 0.0f);
  add_f32("v.blk.0.attn_qkv.weight", {D, 3 * D}, 0.02f, 0.004f);
  add_f32("v.blk.0.attn_qkv.bias", {3 * D}, 0.0f, 0.01f);
  add_f32("v.blk.0.attn_out.weight", {D, D}, 0.02f, 0.004f);
  add_f32("v.blk.0.attn_out.bias", {D}, 0.0f, 0.0f);
  add_f32("v.blk.0.ffn_up.weight", {D, F}, 0.02f, 0.003f);
  add_f32("v.blk.0.ffn_up.bias", {F}, 0.0f, 0.0f);
  add_f32("v.blk.0.ffn_down.weight", {F, D}, 0.02f, 0.003f);
  add_f32("v.blk.0.ffn_down.bias", {D}, 0.0f, 0.0f);
  add_f32("v.post_ln.weight", {D}, 1.0f, 0.0f);
  add_f32("v.post_ln.bias", {D}, 0.0f, 0.0f);
  add_f32("mm.0.weight", {MERGED_D, MERGED_D}, 0.02f, 0.002f);
  add_f32("mm.0.bias", {MERGED_D}, 0.0f, 0.01f);
  add_f32("mm.2.weight", {MERGED_D, PROJ}, 0.02f, 0.003f);
  add_f32("mm.2.bias", {PROJ}, 0.0f, 0.01f);

  std::vector<uint8_t> buf;
  push_u32(buf, aether::GgufFile::kMagic);
  push_u32(buf, 3);
  push_u64(buf, specs.size());
  push_u64(buf, 10);

  push_kv_str(buf, "general.architecture", "clip");
  push_kv_str(buf, "clip.projector_type", "qwen3vl_merger");
  push_kv_u32(buf, "clip.vision.image_size", 16);
  push_kv_u32(buf, "clip.vision.patch_size", P);
  push_kv_u32(buf, "clip.vision.embedding_length", D);
  push_kv_u32(buf, "clip.vision.feed_forward_length", F);
  push_kv_u32(buf, "clip.vision.block_count", 1);
  push_kv_u32(buf, "clip.vision.attention.head_count", H);
  push_kv_u32(buf, "clip.vision.spatial_merge_size", M);
  push_kv_u32(buf, "clip.vision.projection_dim", PROJ);

  uint64_t data_off = 0;
  for (const auto& sp : specs) {
    push_str(buf, sp.name);
    push_u32(buf, static_cast<uint32_t>(sp.dims.size()));
    for (uint64_t d : sp.dims) push_u64(buf, d);
    push_u32(buf, 0);
    push_u64(buf, data_off);
    data_off += sp.bytes.size();
  }
  while ((buf.size() % 32) != 0) buf.push_back(0);
  for (const auto& sp : specs) buf.insert(buf.end(), sp.bytes.begin(), sp.bytes.end());

  {
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out.good());
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }

  auto enc = aether::VisionEncoder::load(path);
  ASSERT_TRUE(enc.is_ok()) << enc.status().message;
  EXPECT_TRUE(enc.value().is_full_vit());
  EXPECT_EQ(enc.value().projection_dim(), PROJ);

  aether::DecodedImage red;
  red.width = 16;
  red.height = 16;
  red.channels = 3;
  red.rgb_hwc.resize(16 * 16 * 3, 0.0f);
  for (int i = 0; i < 16 * 16; ++i) red.rgb_hwc[static_cast<size_t>(i) * 3] = 0.9f;

  aether::DecodedImage blue = red;
  for (int i = 0; i < 16 * 16; ++i) {
    blue.rgb_hwc[static_cast<size_t>(i) * 3] = 0.1f;
    blue.rgb_hwc[static_cast<size_t>(i) * 3 + 2] = 0.9f;
  }

  auto rf = enc.value().encode_image(red);
  auto bf = enc.value().encode_image(blue);
  ASSERT_TRUE(rf.is_ok()) << rf.status().message;
  ASSERT_TRUE(bf.is_ok()) << bf.status().message;
  EXPECT_EQ(rf.value().merged_h, 2);
  EXPECT_EQ(rf.value().merged_w, 2);
  EXPECT_EQ(rf.value().num_patches, 4);
  EXPECT_EQ(rf.value().embed_dim, PROJ);
  EXPECT_EQ(rf.value().patch_embeddings.size(), static_cast<size_t>(4 * PROJ));

  float diff = 0.0f;
  for (size_t i = 0; i < rf.value().patch_embeddings.size(); ++i) {
    EXPECT_TRUE(std::isfinite(rf.value().patch_embeddings[i]));
    diff += std::fabs(rf.value().patch_embeddings[i] - bf.value().patch_embeddings[i]);
  }
  EXPECT_GT(diff, 1e-4f);

  std::filesystem::remove(path);
}

}  // namespace
