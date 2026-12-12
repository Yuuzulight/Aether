#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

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
  EXPECT_EQ(st_png.status().code, aether::ErrorCode::Unimplemented);
}

}  // namespace
