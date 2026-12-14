#include "aether/vision/vision_encoder.hpp"

#include <cstring>
#include "stb_image.h"
#ifdef AETHER_HAVE_WEBP
#include "webp/decode.h"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "aether/core/dtype.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/safetensors.hpp"

namespace aether {

namespace {

uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

int32_t read_i32_le(const uint8_t* p) {
  const uint32_t u = read_u32_le(p);
  int32_t v = 0;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

int decode_b64_char(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
  if (c >= '0' && c <= '9') return 52 + (c - '0');
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

void tensor_view_to_f32(const TensorView& tv, std::vector<float>& dst) {
  auto n_res = tv.numel();
  if (!n_res) {
    dst.clear();
    return;
  }
  const size_t n = static_cast<size_t>(n_res.value());
  dst.resize(n);
  if (tv.dtype == DType::F32) {
    std::memcpy(dst.data(), tv.data, n * sizeof(float));
  } else if (tv.dtype == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(p[i]);
  } else if (tv.dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
  }
}

std::string skip_ppm_ws_and_comments(std::span<const uint8_t> raw, size_t& pos) {
  std::string tok;
  while (pos < raw.size()) {
    const unsigned char c = raw[pos];
    if (c == '#') {
      while (pos < raw.size() && raw[pos] != '\n') ++pos;
      continue;
    }
    if (std::isspace(c)) {
      if (!tok.empty()) break;
      ++pos;
      continue;
    }
    tok.push_back(static_cast<char>(c));
    ++pos;
  }
  return tok;
}

}  // namespace

Result<std::vector<uint8_t>> decode_base64(std::string_view encoded, size_t max_bytes) {
  std::string clean;
  clean.reserve(encoded.size());
  for (unsigned char c : encoded) {
    if (!std::isspace(c)) clean.push_back(static_cast<char>(c));
  }
  if (clean.empty() || (clean.size() % 4) != 0) {
    return Status::err(ErrorCode::ParseError, "Invalid Base64 string length");
  }
  const size_t est_out = (clean.size() / 4) * 3;
  if (est_out > max_bytes + 3) {
    return Status::err(ErrorCode::BoundsError, "Base64 payload exceeds configured maximum size");
  }

  std::vector<uint8_t> out;
  out.reserve(est_out);
  for (size_t i = 0; i < clean.size(); i += 4) {
    const unsigned char c0 = static_cast<unsigned char>(clean[i]);
    const unsigned char c1 = static_cast<unsigned char>(clean[i + 1]);
    const unsigned char c2 = static_cast<unsigned char>(clean[i + 2]);
    const unsigned char c3 = static_cast<unsigned char>(clean[i + 3]);
    const int v0 = decode_b64_char(c0);
    const int v1 = decode_b64_char(c1);
    if (v0 < 0 || v1 < 0) {
      return Status::err(ErrorCode::ParseError, "Invalid Base64 character");
    }
    const bool p2 = (c2 == '=');
    const bool p3 = (c3 == '=');
    if ((p2 && !p3) || ((p2 || p3) && i + 4 != clean.size())) {
      return Status::err(ErrorCode::ParseError, "Invalid Base64 padding placement");
    }
    const int v2 = p2 ? 0 : decode_b64_char(c2);
    const int v3 = p3 ? 0 : decode_b64_char(c3);
    if (v2 < 0 || v3 < 0) {
      return Status::err(ErrorCode::ParseError, "Invalid Base64 character");
    }
    const uint32_t triple = (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12) |
                            (static_cast<uint32_t>(v2) << 6) | static_cast<uint32_t>(v3);
    out.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
    if (!p2) out.push_back(static_cast<uint8_t>((triple >> 8) & 0xFFu));
    if (!p3) out.push_back(static_cast<uint8_t>(triple & 0xFFu));
    if (out.size() > max_bytes) {
      return Status::err(ErrorCode::BoundsError, "Decoded Base64 exceeds maximum payload bytes");
    }
  }
  return out;
}

Result<DecodedImage> decode_image_bytes(std::span<const uint8_t> raw, int32_t max_dim) {
  if (raw.size() < 4) {
    return Status::err(ErrorCode::ParseError, "Image payload too short");
  }

  // 1. Uncompressed 24-bit or 32-bit BI_RGB BMP
  if (raw.size() >= 54 && raw[0] == 'B' && raw[1] == 'M') {
    const uint32_t pix_off = read_u32_le(raw.data() + 10);
    const uint32_t dib_size = read_u32_le(raw.data() + 14);
    if (dib_size < 40 || pix_off > raw.size()) {
      return Status::err(ErrorCode::ParseError, "Invalid BMP header or pixel offset");
    }
    const int32_t w = read_i32_le(raw.data() + 18);
    const int32_t h_raw = read_i32_le(raw.data() + 22);
    const int32_t h = h_raw < 0 ? -h_raw : h_raw;
    const bool top_down = (h_raw < 0);
    const uint16_t bpp = read_u16_le(raw.data() + 28);
    const uint32_t comp = read_u32_le(raw.data() + 30);
    if (w <= 0 || h <= 0 || w > max_dim || h > max_dim || (bpp != 24 && bpp != 32) || comp != 0) {
      return Status::err(ErrorCode::InvalidArgument, "Unsupported BMP geometry or compression");
    }
    const uint64_t row_stride = ((static_cast<uint64_t>(w) * bpp + 31ull) / 32ull) * 4ull;
    const uint64_t needed = static_cast<uint64_t>(pix_off) + row_stride * static_cast<uint64_t>(h);
    if (needed > raw.size()) {
      return Status::err(ErrorCode::BoundsError, "Truncated BMP pixel payload");
    }
    DecodedImage img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.rgb_hwc.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    const size_t px_bytes = bpp / 8;
    for (int32_t y = 0; y < h; ++y) {
      const int32_t src_y = top_down ? y : (h - 1 - y);
      const uint8_t* row = raw.data() + pix_off + static_cast<size_t>(src_y) * row_stride;
      for (int32_t x = 0; x < w; ++x) {
        const size_t dst_idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
        img.rgb_hwc[dst_idx + 0] = static_cast<float>(row[x * px_bytes + 2]) / 255.0f;  // R
        img.rgb_hwc[dst_idx + 1] = static_cast<float>(row[x * px_bytes + 1]) / 255.0f;  // G
        img.rgb_hwc[dst_idx + 2] = static_cast<float>(row[x * px_bytes + 0]) / 255.0f;  // B
      }
    }
    return img;
  }

  // 2. Binary PPM (P6) or PGM (P5)
  if (raw[0] == 'P' && (raw[1] == '5' || raw[1] == '6')) {
    const bool is_color = (raw[1] == '6');
    size_t pos = 2;
    const std::string ws = skip_ppm_ws_and_comments(raw, pos);
    const std::string hs = skip_ppm_ws_and_comments(raw, pos);
    const std::string ms = skip_ppm_ws_and_comments(raw, pos);
    if (ws.empty() || hs.empty() || ms.empty() || pos >= raw.size()) {
      return Status::err(ErrorCode::ParseError, "Malformed PPM/PGM header");
    }
    const int32_t w = std::stoi(ws);
    const int32_t h = std::stoi(hs);
    const int32_t maxv = std::stoi(ms);
    if (w <= 0 || h <= 0 || w > max_dim || h > max_dim || maxv <= 0 || maxv > 255) {
      return Status::err(ErrorCode::InvalidArgument, "Unsupported PPM/PGM dimensions or depth");
    }
    ++pos;  // skip single whitespace delimiter
    const size_t chans = is_color ? 3u : 1u;
    const size_t needed = static_cast<size_t>(w) * static_cast<size_t>(h) * chans;
    if (pos + needed > raw.size()) {
      return Status::err(ErrorCode::BoundsError, "Truncated PPM/PGM raster payload");
    }
    DecodedImage img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.rgb_hwc.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    const float inv = 1.0f / static_cast<float>(maxv);
    for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
      if (is_color) {
        img.rgb_hwc[i * 3 + 0] = static_cast<float>(raw[pos + i * 3 + 0]) * inv;
        img.rgb_hwc[i * 3 + 1] = static_cast<float>(raw[pos + i * 3 + 1]) * inv;
        img.rgb_hwc[i * 3 + 2] = static_cast<float>(raw[pos + i * 3 + 2]) * inv;
      } else {
        const float v = static_cast<float>(raw[pos + i]) * inv;
        img.rgb_hwc[i * 3 + 0] = v;
        img.rgb_hwc[i * 3 + 1] = v;
        img.rgb_hwc[i * 3 + 2] = v;
      }
    }
    return img;
  }

  // 3. WebP (RIFF....WEBP) via libwebp
  if (raw.size() >= 12 && std::memcmp(raw.data(), "RIFF", 4) == 0 &&
      std::memcmp(raw.data() + 8, "WEBP", 4) == 0) {
#ifdef AETHER_HAVE_WEBP
    int w = 0;
    int h = 0;
    if (!WebPGetInfo(raw.data(), raw.size(), &w, &h)) {
      return Status::err(ErrorCode::ParseError, "Malformed WebP header");
    }
    if (w <= 0 || h <= 0 || w > max_dim || h > max_dim) {
      return Status::err(ErrorCode::BoundsError, "WebP dimensions exceed max_dim");
    }
    uint8_t* rgb = WebPDecodeRGB(raw.data(), raw.size(), &w, &h);
    if (!rgb) {
      return Status::err(ErrorCode::ParseError, "Failed to decode WebP image payload");
    }
    DecodedImage img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    img.rgb_hwc.resize(n);
    for (size_t i = 0; i < n; ++i) {
      img.rgb_hwc[i] = static_cast<float>(rgb[i]) / 255.0f;
    }
    WebPFree(rgb);
    return img;
#else
    return Status::err(ErrorCode::Unimplemented,
                       "WebP image decoding was disabled at configure time (AETHER_WITH_WEBP=OFF)");
#endif
  }

  // 4. PNG, JPEG, and GIF via stb_image
  const bool is_png = (raw.size() >= 8 && raw[0] == 0x89 && raw[1] == 0x50 &&
                       raw[2] == 0x4E && raw[3] == 0x47);
  const bool is_jpeg = (raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF);
  const bool is_gif = (raw.size() >= 6 && std::memcmp(raw.data(), "GIF8", 4) == 0);
  if (is_png || is_jpeg || is_gif) {
    int w = 0;
    int h = 0;
    int comp = 0;
    if (!stbi_info_from_memory(raw.data(), static_cast<int>(raw.size()), &w, &h, &comp)) {
      return Status::err(ErrorCode::ParseError, "Malformed compressed PNG/JPEG/GIF header");
    }
    if (w <= 0 || h <= 0 || w > max_dim || h > max_dim) {
      return Status::err(ErrorCode::BoundsError, "Image dimensions exceed max_dim");
    }
    uint8_t* pixels = stbi_load_from_memory(raw.data(), static_cast<int>(raw.size()), &w, &h, &comp, 3);
    if (!pixels) {
      return Status::err(ErrorCode::ParseError, "Failed to decode PNG/JPEG/GIF image payload");
    }
    DecodedImage img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    img.rgb_hwc.resize(n);
    for (size_t i = 0; i < n; ++i) {
      img.rgb_hwc[i] = static_cast<float>(pixels[i]) / 255.0f;
    }
    stbi_image_free(pixels);
    return img;
  }

  return Status::err(ErrorCode::InvalidArgument,
                     "Unrecognized image format (supported: PNG, JPEG, GIF, WebP, uncompressed BMP, PPM P6, PGM P5)");
}

Result<DecodedImage> decode_image_data_uri(std::string_view url, size_t max_bytes) {
  std::string_view b64 = url;
  if (url.rfind("data:", 0) == 0) {
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
      return Status::err(ErrorCode::ParseError, "Malformed data URI missing comma separator");
    }
    const std::string_view meta = url.substr(0, comma);
    if (meta.find(";base64") == std::string_view::npos) {
      return Status::err(ErrorCode::InvalidArgument, "Only base64 data URIs are supported offline");
    }
    b64 = url.substr(comma + 1);
  } else if (url.find("://") != std::string_view::npos) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Remote image URLs disabled in offline mode; pass data:image/...;base64,...");
  }
  auto raw = decode_base64(b64, max_bytes);
  if (!raw) return raw.status();
  return decode_image_bytes(raw.value());
}

VisionEncoder VisionEncoder::create_default(VisionConfig cfg) {
  VisionEncoder enc;
  enc.cfg_ = cfg;
  return enc;
}

Result<VisionEncoder> VisionEncoder::load(const std::filesystem::path& path, VisionConfig cfg) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return Status::err(ErrorCode::IoError, "Vision model/projector path does not exist: " + path.string());
  }
  VisionEncoder enc;
  enc.cfg_ = cfg;
  enc.source_path_ = path;

  if (std::filesystem::is_regular_file(path, ec) &&
      (path.extension() == ".gguf" || path.extension() == ".GGUF")) {
    auto gf_res = GgufFile::open(path);
    if (!gf_res) return gf_res.status();
    const auto& gf = *gf_res.value();
    if (auto isz = gf.get_int("clip.vision.image_size"); isz && isz.value() > 0) {
      enc.cfg_.image_size = static_cast<int32_t>(isz.value());
    }
    if (auto ps = gf.get_int("clip.vision.patch_size"); ps && ps.value() > 0) {
      enc.cfg_.patch_size = static_cast<int32_t>(ps.value());
    }
    const char* cand_names[] = {"mm.0.weight", "vision_proj.weight", "mm.2.weight"};
    for (const char* cname : cand_names) {
      if (const auto* info = gf.find_tensor(cname); info && info->dims.size() == 2) {
        auto tv = gf.tensor_view(cname);
        if (tv) {
          enc.proj_in_dim_ = static_cast<int32_t>(info->dims[0]);
          enc.proj_out_dim_ = static_cast<int32_t>(info->dims[1]);
          tensor_view_to_f32(tv.value(), enc.proj_weight_);
          break;
        }
      }
    }
    return enc;
  }

  auto arch_res = SafetensorsArchive::open(path);
  if (!arch_res) return arch_res.status();
  auto& arch = *arch_res.value();
  const char* weight_names[] = {"vision_proj.weight", "mm_projector.weight", "visual.merger.mlp.0.weight"};
  for (const char* wn : weight_names) {
    if (arch.contains(wn)) {
      auto tv = arch.tensor(wn);
      if (tv && tv.value().shape.size() == 2) {
        enc.proj_out_dim_ = static_cast<int32_t>(tv.value().shape[0]);
        enc.proj_in_dim_ = static_cast<int32_t>(tv.value().shape[1]);
        tensor_view_to_f32(tv.value(), enc.proj_weight_);
        break;
      }
    }
  }
  const char* bias_names[] = {"vision_proj.bias", "mm_projector.bias"};
  for (const char* bn : bias_names) {
    if (arch.contains(bn)) {
      auto bv = arch.tensor(bn);
      if (bv && bv.value().shape.size() == 1 &&
          static_cast<int32_t>(bv.value().shape[0]) == enc.proj_out_dim_) {
        tensor_view_to_f32(bv.value(), enc.proj_bias_);
        break;
      }
    }
  }
  return enc;
}

Result<VisionFeatures> VisionEncoder::encode_image(const DecodedImage& img) const {
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb_hwc.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid DecodedImage geometry");
  }
  const int32_t patch = std::max(1, cfg_.patch_size);
  const int32_t grid = std::max(1, cfg_.image_size / patch);
  const int32_t target_dim = grid * patch;

  // Bilinear resize to target_dim x target_dim
  std::vector<float> resized(static_cast<size_t>(target_dim) * static_cast<size_t>(target_dim) * 3u);
  for (int32_t y = 0; y < target_dim; ++y) {
    const float sy = (target_dim > 1)
                         ? (static_cast<float>(y) * static_cast<float>(img.height - 1) / static_cast<float>(target_dim - 1))
                         : 0.0f;
    const int32_t y0 = static_cast<int32_t>(sy);
    const int32_t y1 = std::min(img.height - 1, y0 + 1);
    const float fy = sy - static_cast<float>(y0);
    for (int32_t x = 0; x < target_dim; ++x) {
      const float sx = (target_dim > 1)
                           ? (static_cast<float>(x) * static_cast<float>(img.width - 1) / static_cast<float>(target_dim - 1))
                           : 0.0f;
      const int32_t x0 = static_cast<int32_t>(sx);
      const int32_t x1 = std::min(img.width - 1, x0 + 1);
      const float fx = sx - static_cast<float>(x0);
      for (int32_t c = 0; c < 3; ++c) {
        const float v00 = img.rgb_hwc[(static_cast<size_t>(y0) * img.width + x0) * 3 + c];
        const float v10 = img.rgb_hwc[(static_cast<size_t>(y0) * img.width + x1) * 3 + c];
        const float v01 = img.rgb_hwc[(static_cast<size_t>(y1) * img.width + x0) * 3 + c];
        const float v11 = img.rgb_hwc[(static_cast<size_t>(y1) * img.width + x1) * 3 + c];
        const float top = v00 * (1.0f - fx) + v10 * fx;
        const float bot = v01 * (1.0f - fx) + v11 * fx;
        resized[(static_cast<size_t>(y) * target_dim + x) * 3 + c] = top * (1.0f - fy) + bot * fy;
      }
    }
  }

  const int32_t patch_flat = patch * patch * 3;
  const int32_t num_patches = grid * grid;
  const bool use_proj = has_projector_weights() && proj_in_dim_ == patch_flat && proj_out_dim_ > 0;
  const int32_t out_dim = use_proj ? proj_out_dim_ : patch_flat;

  VisionFeatures feats;
  feats.orig_width = img.width;
  feats.orig_height = img.height;
  feats.num_patches = num_patches;
  feats.embed_dim = out_dim;
  feats.has_loaded_projector = use_proj;
  feats.patch_embeddings.resize(static_cast<size_t>(num_patches) * static_cast<size_t>(out_dim));
  feats.pooled_embedding.assign(static_cast<size_t>(out_dim), 0.0f);

  std::vector<float> patch_vec(static_cast<size_t>(patch_flat));
  for (int32_t py = 0; py < grid; ++py) {
    for (int32_t px = 0; px < grid; ++px) {
      size_t k = 0;
      for (int32_t dy = 0; dy < patch; ++dy) {
        for (int32_t dx = 0; dx < patch; ++dx) {
          const int32_t yy = py * patch + dy;
          const int32_t xx = px * patch + dx;
          for (int32_t c = 0; c < 3; ++c) {
            patch_vec[k++] = resized[(static_cast<size_t>(yy) * target_dim + xx) * 3 + c];
          }
        }
      }
      const int32_t p_idx = py * grid + px;
      float* dst = feats.patch_embeddings.data() + static_cast<size_t>(p_idx) * static_cast<size_t>(out_dim);
      if (use_proj) {
        for (int32_t r = 0; r < out_dim; ++r) {
          float acc = (r < static_cast<int32_t>(proj_bias_.size())) ? proj_bias_[static_cast<size_t>(r)] : 0.0f;
          const float* wrow = proj_weight_.data() + static_cast<size_t>(r) * static_cast<size_t>(patch_flat);
          for (int32_t c = 0; c < patch_flat; ++c) {
            acc += wrow[c] * patch_vec[static_cast<size_t>(c)];
          }
          dst[r] = acc;
          feats.pooled_embedding[static_cast<size_t>(r)] += acc / static_cast<float>(num_patches);
        }
      } else {
        for (int32_t c = 0; c < patch_flat; ++c) {
          dst[c] = patch_vec[static_cast<size_t>(c)];
          feats.pooled_embedding[static_cast<size_t>(c)] += dst[c] / static_cast<float>(num_patches);
        }
      }
    }
  }

  double norm_sq = 0.0;
  for (float v : feats.pooled_embedding) norm_sq += static_cast<double>(v) * static_cast<double>(v);
  std::ostringstream tag;
  tag << "[vision: " << img.width << "x" << img.height << " patches=" << num_patches
      << " dim=" << out_dim << " l2=" << std::fixed << std::setprecision(3) << std::sqrt(norm_sq) << "]";
  feats.prompt_tag = tag.str();
  return feats;
}

Result<VisionFeatures> VisionEncoder::encode_image_url(std::string_view image_url) const {
  auto img_res = decode_image_data_uri(image_url, cfg_.max_payload_bytes);
  if (!img_res) return img_res.status();
  return encode_image(img_res.value());
}

}  // namespace aether
