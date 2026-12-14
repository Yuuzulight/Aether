#include "aether/vision/vision_encoder.hpp"
#include "aether/core/thread_pool.hpp"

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
#include <limits>
#include <sstream>
#include <thread>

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

Status load_gguf_f32_tensor(const GgufFile& gf, const std::string& name, std::vector<float>& dst) {
  auto tv = gf.tensor_view(name);
  if (!tv) return tv.status();
  tensor_view_to_f32(tv.value(), dst);
  return Status::ok();
}

void layer_norm_rows(const float* src, const float* w, const float* b, float* dst,
                     int32_t rows, int32_t dim, double eps) {
  for (int32_t r = 0; r < rows; ++r) {
    const float* x = src + static_cast<size_t>(r) * dim;
    float* y = dst + static_cast<size_t>(r) * dim;
    double mean = 0.0;
    for (int32_t d = 0; d < dim; ++d) mean += static_cast<double>(x[d]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double diff = static_cast<double>(x[d]) - mean;
      var += diff * diff;
    }
    var /= static_cast<double>(dim);
    const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
    const float fmean = static_cast<float>(mean);
    for (int32_t d = 0; d < dim; ++d) {
      const float norm = (x[d] - fmean) * inv;
      const float wd = w ? w[d] : 1.0f;
      const float bd = b ? b[d] : 0.0f;
      y[d] = norm * wd + bd;
    }
  }
}

void linear_batch_mt(ThreadPool& pool, const float* x, const float* w, const float* b,
                     float* out, int32_t M, int32_t I, int32_t O) {
  pool.parallel_for(
      static_cast<size_t>(O),
      [&](size_t b_o, size_t e_o) {
        int32_t t = 0;
        for (; t + 3 < M; t += 4) {
          const float* x0 = x + static_cast<size_t>(t + 0) * I;
          const float* x1 = x + static_cast<size_t>(t + 1) * I;
          const float* x2 = x + static_cast<size_t>(t + 2) * I;
          const float* x3 = x + static_cast<size_t>(t + 3) * I;
          for (size_t o = b_o; o < e_o; ++o) {
            const float* wr = w + o * static_cast<size_t>(I);
            const float bv = b ? b[o] : 0.0f;
            float a0 = bv, a1 = bv, a2 = bv, a3 = bv;
            for (int32_t k = 0; k < I; ++k) {
              const float wk = wr[k];
              a0 += x0[k] * wk;
              a1 += x1[k] * wk;
              a2 += x2[k] * wk;
              a3 += x3[k] * wk;
            }
            out[static_cast<size_t>(t + 0) * O + o] = a0;
            out[static_cast<size_t>(t + 1) * O + o] = a1;
            out[static_cast<size_t>(t + 2) * O + o] = a2;
            out[static_cast<size_t>(t + 3) * O + o] = a3;
          }
        }
        for (; t < M; ++t) {
          const float* xt = x + static_cast<size_t>(t) * I;
          for (size_t o = b_o; o < e_o; ++o) {
            const float* wr = w + o * static_cast<size_t>(I);
            float acc = b ? b[o] : 0.0f;
            for (int32_t k = 0; k < I; ++k) acc += xt[k] * wr[k];
            out[static_cast<size_t>(t) * O + o] = acc;
          }
        }
      },
      32);
}

inline float gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x3)));
}

inline float gelu_exact(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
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
    if (auto pd = gf.get_int("clip.vision.projection_dim"); pd && pd.value() > 0) {
      enc.cfg_.projection_dim = static_cast<int32_t>(pd.value());
    }

    const bool has_full_vit =
        (gf.find_tensor("v.patch_embd.weight") != nullptr &&
         gf.find_tensor("v.blk.0.attn_qkv.weight") != nullptr &&
         gf.find_tensor("mm.0.weight") != nullptr);
    if (has_full_vit) {
      auto& v = enc.vit_;
      v.patch_size = enc.cfg_.patch_size;
      if (auto ed = gf.get_int("clip.vision.embedding_length"); ed && ed.value() > 0) {
        v.embed_dim = static_cast<int32_t>(ed.value());
      }
      if (auto fd = gf.get_int("clip.vision.feed_forward_length"); fd && fd.value() > 0) {
        v.ffn_dim = static_cast<int32_t>(fd.value());
      }
      if (auto nb = gf.get_int("clip.vision.block_count"); nb && nb.value() > 0) {
        v.num_blocks = static_cast<int32_t>(nb.value());
      }
      if (auto nh = gf.get_int("clip.vision.attention.head_count"); nh && nh.value() > 0) {
        v.num_heads = static_cast<int32_t>(nh.value());
      }
      if (auto sm = gf.get_int("clip.vision.spatial_merge_size"); sm && sm.value() > 0) {
        v.spatial_merge = static_cast<int32_t>(sm.value());
      }
      if (auto pd = gf.get_int("clip.vision.projection_dim"); pd && pd.value() > 0) {
        v.projection_dim = static_cast<int32_t>(pd.value());
      }
      if (auto eps = gf.get_double("clip.vision.attention.layer_norm_epsilon"); eps) {
        v.ln_eps = eps.value();
      }
      if (auto m = gf.get_float_array("clip.vision.image_mean"); m && m.value().size() >= 3) {
        for (int c = 0; c < 3; ++c) v.image_mean[c] = static_cast<float>(m.value()[c]);
      }
      if (auto s = gf.get_float_array("clip.vision.image_std"); s && s.value().size() >= 3) {
        for (int c = 0; c < 3; ++c) v.image_std[c] = static_cast<float>(s.value()[c]);
      }
      if (v.embed_dim <= 0 || v.ffn_dim <= 0 || v.num_blocks <= 0 || v.num_heads <= 0 ||
          (v.embed_dim % v.num_heads) != 0 || v.projection_dim <= 0) {
        return Status::err(ErrorCode::InvalidArgument, "Invalid mmproj CLIP/ViT dimensions");
      }
      v.head_dim = v.embed_dim / v.num_heads;
      // Qwen3-VL / Qwen3.5 merger uses gelu_pytorch_tanh in ViT blocks
      if (auto pt = gf.get_string("clip.projector_type"); pt && pt.value() == "qwen3vl_merger") {
        v.use_gelu_tanh = true;
      }

      Status st = load_gguf_f32_tensor(gf, "v.patch_embd.weight", v.patch_w);
      if (!st) return st;
      if (gf.find_tensor("v.patch_embd.weight.1") != nullptr) {
        std::vector<float> pw1;
        st = load_gguf_f32_tensor(gf, "v.patch_embd.weight.1", pw1);
        if (!st) return st;
        if (pw1.size() != v.patch_w.size()) {
          return Status::err(ErrorCode::BoundsError, "v.patch_embd.weight.1 size mismatch");
        }
        for (size_t i = 0; i < v.patch_w.size(); ++i) v.patch_w[i] += pw1[i];
      }
      if (gf.find_tensor("v.patch_embd.bias") != nullptr) {
        st = load_gguf_f32_tensor(gf, "v.patch_embd.bias", v.patch_b);
        if (!st) return st;
      }
      st = load_gguf_f32_tensor(gf, "v.position_embd.weight", v.pos_embd);
      if (!st) return st;
      const int32_t num_pos = static_cast<int32_t>(v.pos_embd.size() / static_cast<size_t>(v.embed_dim));
      v.pos_grid_side = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(num_pos))));
      if (v.pos_grid_side * v.pos_grid_side != num_pos || v.pos_grid_side <= 0) {
        return Status::err(ErrorCode::BoundsError, "v.position_embd.weight is not a square grid");
      }

      v.blocks.resize(static_cast<size_t>(v.num_blocks));
      for (int32_t b = 0; b < v.num_blocks; ++b) {
        const std::string p = "v.blk." + std::to_string(b) + ".";
        auto& blk = v.blocks[static_cast<size_t>(b)];
        if (st) st = load_gguf_f32_tensor(gf, p + "ln1.weight", blk.ln1_w);
        if (st) st = load_gguf_f32_tensor(gf, p + "ln1.bias", blk.ln1_b);
        if (st) st = load_gguf_f32_tensor(gf, p + "ln2.weight", blk.ln2_w);
        if (st) st = load_gguf_f32_tensor(gf, p + "ln2.bias", blk.ln2_b);
        if (st) st = load_gguf_f32_tensor(gf, p + "attn_qkv.weight", blk.qkv_w);
        if (st) st = load_gguf_f32_tensor(gf, p + "attn_qkv.bias", blk.qkv_b);
        if (st) st = load_gguf_f32_tensor(gf, p + "attn_out.weight", blk.out_w);
        if (st) st = load_gguf_f32_tensor(gf, p + "attn_out.bias", blk.out_b);
        if (st) st = load_gguf_f32_tensor(gf, p + "ffn_up.weight", blk.ffn_up_w);
        if (st) st = load_gguf_f32_tensor(gf, p + "ffn_up.bias", blk.ffn_up_b);
        if (st) st = load_gguf_f32_tensor(gf, p + "ffn_down.weight", blk.ffn_down_w);
        if (st) st = load_gguf_f32_tensor(gf, p + "ffn_down.bias", blk.ffn_down_b);
        if (!st) return st;
      }

      if (st) st = load_gguf_f32_tensor(gf, "v.post_ln.weight", v.post_ln_w);
      if (st) st = load_gguf_f32_tensor(gf, "v.post_ln.bias", v.post_ln_b);
      if (st) st = load_gguf_f32_tensor(gf, "mm.0.weight", v.mm0_w);
      if (st) st = load_gguf_f32_tensor(gf, "mm.0.bias", v.mm0_b);
      if (st) st = load_gguf_f32_tensor(gf, "mm.2.weight", v.mm2_w);
      if (st) st = load_gguf_f32_tensor(gf, "mm.2.bias", v.mm2_b);
      if (!st) return st;
      v.loaded = true;
      return enc;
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

Result<VisionFeatures> VisionEncoder::encode_image_vit(const DecodedImage& img) const {
  const auto& v = vit_;
  const int32_t P = std::max(1, v.patch_size);
  const int32_t M = std::max(1, v.spatial_merge);
  const int32_t factor = P * M;
  const int32_t max_pix = std::max(factor * factor, cfg_.max_pixels);

  double scale = 1.0;
  const double orig_pix = static_cast<double>(img.width) * static_cast<double>(img.height);
  if (orig_pix > static_cast<double>(max_pix)) {
    scale = std::sqrt(static_cast<double>(max_pix) / orig_pix);
  }
  int32_t new_h = std::max(
      factor, static_cast<int32_t>(std::lround(static_cast<double>(img.height) * scale / factor)) * factor);
  int32_t new_w = std::max(
      factor, static_cast<int32_t>(std::lround(static_cast<double>(img.width) * scale / factor)) * factor);
  while (static_cast<int64_t>(new_h) * static_cast<int64_t>(new_w) > max_pix &&
         (new_h > factor || new_w > factor)) {
    if (new_h >= new_w && new_h > factor) new_h -= factor;
    else if (new_w > factor) new_w -= factor;
    else break;
  }

  // Bilinear resize (or exact copy when dimensions match) + normalize (pixel - mean) / std
  std::vector<float> norm_hwc(static_cast<size_t>(new_h) * static_cast<size_t>(new_w) * 3u);
  const bool exact_dim = (new_w == img.width && new_h == img.height);
  for (int32_t y = 0; y < new_h; ++y) {
    const float sy = (!exact_dim && new_h > 1)
                         ? (static_cast<float>(y) * static_cast<float>(img.height - 1) / static_cast<float>(new_h - 1))
                         : static_cast<float>(y);
    const int32_t y0 = exact_dim ? y : static_cast<int32_t>(sy);
    const int32_t y1 = exact_dim ? y : std::min(img.height - 1, y0 + 1);
    const float fy = exact_dim ? 0.0f : (sy - static_cast<float>(y0));
    for (int32_t x = 0; x < new_w; ++x) {
      const float sx = (!exact_dim && new_w > 1)
                           ? (static_cast<float>(x) * static_cast<float>(img.width - 1) / static_cast<float>(new_w - 1))
                           : static_cast<float>(x);
      const int32_t x0 = exact_dim ? x : static_cast<int32_t>(sx);
      const int32_t x1 = exact_dim ? x : std::min(img.width - 1, x0 + 1);
      const float fx = exact_dim ? 0.0f : (sx - static_cast<float>(x0));
      for (int32_t c = 0; c < 3; ++c) {
        float val = 0.0f;
        if (exact_dim) {
          val = img.rgb_hwc[(static_cast<size_t>(y) * img.width + x) * 3u + c];
        } else {
          const float v00 = img.rgb_hwc[(static_cast<size_t>(y0) * img.width + x0) * 3u + c];
          const float v10 = img.rgb_hwc[(static_cast<size_t>(y0) * img.width + x1) * 3u + c];
          const float v01 = img.rgb_hwc[(static_cast<size_t>(y1) * img.width + x0) * 3u + c];
          const float v11 = img.rgb_hwc[(static_cast<size_t>(y1) * img.width + x1) * 3u + c];
          val = (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
        }
        norm_hwc[(static_cast<size_t>(y) * new_w + x) * 3u + c] =
            (val - v.image_mean[c]) / v.image_std[c];
      }
    }
  }

  const int32_t grid_h = new_h / P;
  const int32_t grid_w = new_w / P;
  const int32_t merged_h = grid_h / M;
  const int32_t merged_w = grid_w / M;
  const int32_t N = grid_h * grid_w;
  const int32_t merged_N = merged_h * merged_w;
  const int32_t D = v.embed_dim;
  const int32_t patch_chw_len = 3 * P * P;

  const size_t n_threads =
      std::min<size_t>(16, std::max<size_t>(2, std::thread::hardware_concurrency()));
  ThreadPool pool(n_threads);

  // Extract patches in 2x2 merge block order (bh, bw, mh, mw) in CHW layout matching patch_embd
  std::vector<float> patch_in(static_cast<size_t>(N) * patch_chw_len);
  std::vector<int32_t> pos_rows(static_cast<size_t>(N));
  std::vector<int32_t> pos_cols(static_cast<size_t>(N));
  for (int32_t bh = 0; bh < merged_h; ++bh) {
    for (int32_t bw = 0; bw < merged_w; ++bw) {
      for (int32_t mh = 0; mh < M; ++mh) {
        for (int32_t mw = 0; mw < M; ++mw) {
          const int32_t r = bh * M + mh;
          const int32_t c_grid = bw * M + mw;
          const int32_t p = ((bh * merged_w + bw) * M + mh) * M + mw;
          pos_rows[static_cast<size_t>(p)] = r;
          pos_cols[static_cast<size_t>(p)] = c_grid;
          float* dst = patch_in.data() + static_cast<size_t>(p) * patch_chw_len;
          for (int32_t ch = 0; ch < 3; ++ch) {
            for (int32_t dy = 0; dy < P; ++dy) {
              const int32_t yy = r * P + dy;
              for (int32_t dx = 0; dx < P; ++dx) {
                const int32_t xx = c_grid * P + dx;
                dst[(static_cast<size_t>(ch) * P + dy) * P + dx] =
                    norm_hwc[(static_cast<size_t>(yy) * new_w + xx) * 3u + ch];
              }
            }
          }
        }
      }
    }
  }

  std::vector<float> hidden(static_cast<size_t>(N) * D, 0.0f);
  linear_batch_mt(pool, patch_in.data(), v.patch_w.data(),
                  v.patch_b.empty() ? nullptr : v.patch_b.data(),
                  hidden.data(), N, patch_chw_len, D);

  // Add bilinearly interpolated 2D learned position embeddings
  const int32_t side = v.pos_grid_side;
  for (int32_t p = 0; p < N; ++p) {
    const float hr = (grid_h > 1)
                         ? (static_cast<float>(pos_rows[static_cast<size_t>(p)]) *
                            static_cast<float>(side - 1) / static_cast<float>(grid_h - 1))
                         : 0.0f;
    const float wc = (grid_w > 1)
                         ? (static_cast<float>(pos_cols[static_cast<size_t>(p)]) *
                            static_cast<float>(side - 1) / static_cast<float>(grid_w - 1))
                         : 0.0f;
    const int32_t hf = std::min(side - 1, static_cast<int32_t>(hr));
    const int32_t hc = std::min(side - 1, hf + 1);
    const float hfrac = hr - static_cast<float>(hf);
    const int32_t wf = std::min(side - 1, static_cast<int32_t>(wc));
    const int32_t wc2 = std::min(side - 1, wf + 1);
    const float wfrac = wc - static_cast<float>(wf);

    const float* e00 = v.pos_embd.data() + static_cast<size_t>(hf * side + wf) * D;
    const float* e01 = v.pos_embd.data() + static_cast<size_t>(hf * side + wc2) * D;
    const float* e10 = v.pos_embd.data() + static_cast<size_t>(hc * side + wf) * D;
    const float* e11 = v.pos_embd.data() + static_cast<size_t>(hc * side + wc2) * D;
    const float w00 = (1.0f - hfrac) * (1.0f - wfrac);
    const float w01 = (1.0f - hfrac) * wfrac;
    const float w10 = hfrac * (1.0f - wfrac);
    const float w11 = hfrac * wfrac;
    float* hp = hidden.data() + static_cast<size_t>(p) * D;
    for (int32_t d = 0; d < D; ++d) {
      hp[d] += w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
    }
  }

  // Precompute 2D Vision RoPE cos/sin table [N, head_dim]
  const int32_t hd = v.head_dim;
  const int32_t half_hd = hd / 2;
  const int32_t half_rot = half_hd / 2;
  std::vector<double> inv_freq(static_cast<size_t>(half_rot));
  for (int32_t i = 0; i < half_rot; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        1.0 / std::pow(10000.0, static_cast<double>(2 * i) / static_cast<double>(half_hd));
  }
  std::vector<float> rope_cos(static_cast<size_t>(N) * half_hd);
  std::vector<float> rope_sin(static_cast<size_t>(N) * half_hd);
  for (int32_t p = 0; p < N; ++p) {
    const double pr = static_cast<double>(pos_rows[static_cast<size_t>(p)]);
    const double pc = static_cast<double>(pos_cols[static_cast<size_t>(p)]);
    float* cp = rope_cos.data() + static_cast<size_t>(p) * half_hd;
    float* sp = rope_sin.data() + static_cast<size_t>(p) * half_hd;
    for (int32_t i = 0; i < half_rot; ++i) {
      const double ar = pr * inv_freq[static_cast<size_t>(i)];
      const double ac = pc * inv_freq[static_cast<size_t>(i)];
      cp[i] = static_cast<float>(std::cos(ar));
      sp[i] = static_cast<float>(std::sin(ar));
      cp[half_rot + i] = static_cast<float>(std::cos(ac));
      sp[half_rot + i] = static_cast<float>(std::sin(ac));
    }
  }

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<float> norm_buf(static_cast<size_t>(N) * D);
  std::vector<float> qkv_buf(static_cast<size_t>(N) * 3 * D);
  std::vector<float> attn_out(static_cast<size_t>(N) * D);
  std::vector<float> proj_buf(static_cast<size_t>(N) * D);
  std::vector<float> ffn_mid(static_cast<size_t>(N) * v.ffn_dim);

  for (int32_t b = 0; b < v.num_blocks; ++b) {
    const auto& blk = v.blocks[static_cast<size_t>(b)];
    layer_norm_rows(hidden.data(), blk.ln1_w.data(), blk.ln1_b.data(), norm_buf.data(), N, D, v.ln_eps);
    linear_batch_mt(pool, norm_buf.data(), blk.qkv_w.data(), blk.qkv_b.data(), qkv_buf.data(), N, D, 3 * D);

    // Apply 2D Vision RoPE in-place to Q and K (qkv_buf token layout: [Q (D), K (D), V (D)])
    for (int32_t p = 0; p < N; ++p) {
      float* tok = qkv_buf.data() + static_cast<size_t>(p) * 3 * D;
      const float* cp = rope_cos.data() + static_cast<size_t>(p) * half_hd;
      const float* sp = rope_sin.data() + static_cast<size_t>(p) * half_hd;
      for (int32_t h = 0; h < v.num_heads; ++h) {
        float* qh = tok + static_cast<size_t>(h) * hd;
        float* kh = tok + D + static_cast<size_t>(h) * hd;
        for (int32_t d = 0; d < half_hd; ++d) {
          const float c = cp[d], s = sp[d];
          const float q0 = qh[d], q1 = qh[d + half_hd];
          qh[d] = q0 * c - q1 * s;
          qh[d + half_hd] = q1 * c + q0 * s;
          const float k0 = kh[d], k1 = kh[d + half_hd];
          kh[d] = k0 * c - k1 * s;
          kh[d + half_hd] = k1 * c + k0 * s;
        }
      }
    }

    // Bidirectional multi-head self-attention across all N vision tokens
    pool.parallel_for(
        static_cast<size_t>(v.num_heads),
        [&](size_t b_h, size_t e_h) {
          std::vector<float> scores(static_cast<size_t>(N));
          for (size_t h_s = b_h; h_s < e_h; ++h_s) {
            const int32_t h = static_cast<int32_t>(h_s);
            for (int32_t t = 0; t < N; ++t) {
              const float* qt = qkv_buf.data() + static_cast<size_t>(t) * 3 * D + h * hd;
              float max_s = -std::numeric_limits<float>::infinity();
              for (int32_t s = 0; s < N; ++s) {
                const float* ks = qkv_buf.data() + static_cast<size_t>(s) * 3 * D + D + h * hd;
                float dot = 0.0f;
                for (int32_t d = 0; d < hd; ++d) dot += qt[d] * ks[d];
                const float sc = dot * attn_scale;
                scores[static_cast<size_t>(s)] = sc;
                if (sc > max_s) max_s = sc;
              }
              double sum_e = 0.0;
              for (int32_t s = 0; s < N; ++s) {
                const float e = std::exp(scores[static_cast<size_t>(s)] - max_s);
                scores[static_cast<size_t>(s)] = e;
                sum_e += static_cast<double>(e);
              }
              const float inv_s = static_cast<float>(1.0 / sum_e);
              float* oh = attn_out.data() + static_cast<size_t>(t) * D + h * hd;
              std::fill_n(oh, hd, 0.0f);
              for (int32_t s = 0; s < N; ++s) {
                const float prob = scores[static_cast<size_t>(s)] * inv_s;
                const float* vs = qkv_buf.data() + static_cast<size_t>(s) * 3 * D + 2 * D + h * hd;
                for (int32_t d = 0; d < hd; ++d) oh[d] += prob * vs[d];
              }
            }
          }
        },
        1);

    linear_batch_mt(pool, attn_out.data(), blk.out_w.data(), blk.out_b.data(), proj_buf.data(), N, D, D);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_buf[i];

    layer_norm_rows(hidden.data(), blk.ln2_w.data(), blk.ln2_b.data(), norm_buf.data(), N, D, v.ln_eps);
    linear_batch_mt(pool, norm_buf.data(), blk.ffn_up_w.data(), blk.ffn_up_b.data(),
                    ffn_mid.data(), N, D, v.ffn_dim);
    if (v.use_gelu_tanh) {
      for (float& val : ffn_mid) val = gelu_tanh(val);
    } else {
      for (float& val : ffn_mid) val = gelu_exact(val);
    }
    linear_batch_mt(pool, ffn_mid.data(), blk.ffn_down_w.data(), blk.ffn_down_b.data(),
                    proj_buf.data(), N, v.ffn_dim, D);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj_buf[i];
  }

  // qwen3vl_merger: post_ln -> concat M*M=4 consecutive patches -> mm.0 -> GELU -> mm.2
  layer_norm_rows(hidden.data(), v.post_ln_w.data(), v.post_ln_b.data(), norm_buf.data(), N, D, v.ln_eps);
  const int32_t merged_dim = D * M * M;
  std::vector<float> merge_h(static_cast<size_t>(merged_N) * merged_dim);
  linear_batch_mt(pool, norm_buf.data(), v.mm0_w.data(), v.mm0_b.data(),
                  merge_h.data(), merged_N, merged_dim, merged_dim);
  for (float& val : merge_h) val = gelu_exact(val);

  VisionFeatures feats;
  feats.orig_width = img.width;
  feats.orig_height = img.height;
  feats.grid_h = grid_h;
  feats.grid_w = grid_w;
  feats.merged_h = merged_h;
  feats.merged_w = merged_w;
  feats.num_patches = merged_N;
  feats.embed_dim = v.projection_dim;
  feats.has_loaded_projector = true;
  feats.patch_embeddings.resize(static_cast<size_t>(merged_N) * v.projection_dim);
  linear_batch_mt(pool, merge_h.data(), v.mm2_w.data(), v.mm2_b.data(),
                  feats.patch_embeddings.data(), merged_N, merged_dim, v.projection_dim);

  feats.pooled_embedding.assign(static_cast<size_t>(v.projection_dim), 0.0f);
  for (int32_t m = 0; m < merged_N; ++m) {
    const float* row = feats.patch_embeddings.data() + static_cast<size_t>(m) * v.projection_dim;
    for (int32_t d = 0; d < v.projection_dim; ++d) {
      feats.pooled_embedding[static_cast<size_t>(d)] += row[d] / static_cast<float>(merged_N);
    }
  }
  double norm_sq = 0.0;
  for (float val : feats.pooled_embedding) norm_sq += static_cast<double>(val) * static_cast<double>(val);
  std::ostringstream tag;
  tag << "[vision: " << img.width << "x" << img.height << " tokens=" << merged_N
      << " grid=" << merged_h << "x" << merged_w << " dim=" << v.projection_dim
      << " l2=" << std::fixed << std::setprecision(3) << std::sqrt(norm_sq) << "]";
  feats.prompt_tag = tag.str();
  return feats;
}

Result<VisionFeatures> VisionEncoder::encode_image(const DecodedImage& img) const {
  if (img.width <= 0 || img.height <= 0 ||
      img.rgb_hwc.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3u) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid DecodedImage geometry");
  }
  if (vit_.loaded) {
    return encode_image_vit(img);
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
