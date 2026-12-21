#include <bit>
#include "aether/quant/formats.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace aether {

namespace {

void write_u16(std::byte* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); }
uint16_t read_u16(const std::byte* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
uint32_t read_u32(const std::byte* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void pack_bits(const uint8_t* vals, int bits, int count, std::byte* dst) {
  const size_t total_bytes = (static_cast<size_t>(bits) * static_cast<size_t>(count) + 7) / 8;
  std::memset(dst, 0, total_bytes);
  auto* out = reinterpret_cast<uint8_t*>(dst);
  int bit_pos = 0;
  for (int i = 0; i < count; ++i) {
    uint32_t v = vals[i] & ((1u << bits) - 1u);
    for (int b = 0; b < bits; ++b) {
      if ((v >> b) & 1u) {
        out[bit_pos >> 3] |= static_cast<uint8_t>(1u << (bit_pos & 7));
      }
      ++bit_pos;
    }
  }
}

void unpack_bits(const std::byte* src, int bits, int count, uint8_t* vals) {
  const auto* in = reinterpret_cast<const uint8_t*>(src);
  int bit_pos = 0;
  for (int i = 0; i < count; ++i) {
    uint32_t v = 0;
    for (int b = 0; b < bits; ++b) {
      const uint32_t bit = (in[bit_pos >> 3] >> (bit_pos & 7)) & 1u;
      v |= (bit << b);
      ++bit_pos;
    }
    vals[i] = static_cast<uint8_t>(v);
  }
}

void read_tensor_row_f32(const TensorView& tv, int64_t row, std::span<float> dst) {
  const auto rb = tv.row_bytes(row).value();
  const size_t n = dst.size();
  if (tv.dtype == DType::F32) {
    std::memcpy(dst.data(), rb, n * sizeof(float));
  } else if (tv.dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(rb);
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
  } else if (tv.dtype == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(rb);
    for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(p[i]);
  }
}

}  // namespace

const char* quant_format_name(QuantFormat fmt) {
  switch (fmt) {
    case QuantFormat::None: return "none";
    case QuantFormat::AQ8_0: return "aq8_0";
    case QuantFormat::AQ6_0: return "aq6_0";
    case QuantFormat::AQ5_0: return "aq5_0";
    case QuantFormat::AQ4_0: return "aq4_0";
    case QuantFormat::AQ4_1: return "aq4_1";
    case QuantFormat::AQ3_0: return "aq3_0";
    case QuantFormat::AQ2_0: return "aq2_0";
  }
  return "unknown";
}

Result<QuantFormat> parse_quant_format(std::string_view name) {
  if (name == "none") return QuantFormat::None;
  if (name == "aq8_0") return QuantFormat::AQ8_0;
  if (name == "aq6_0") return QuantFormat::AQ6_0;
  if (name == "aq5_0") return QuantFormat::AQ5_0;
  if (name == "aq4_0") return QuantFormat::AQ4_0;
  if (name == "aq4_1") return QuantFormat::AQ4_1;
  if (name == "aq3_0") return QuantFormat::AQ3_0;
  if (name == "aq2_0") return QuantFormat::AQ2_0;
  return Status::err(ErrorCode::InvalidArgument, "Unknown quant format: " + std::string(name));
}

size_t quant_block_bytes(QuantFormat fmt) {
  switch (fmt) {
    case QuantFormat::None: return 0;
    case QuantFormat::AQ8_0: return 34;
    case QuantFormat::AQ6_0: return 26;
    case QuantFormat::AQ5_0: return 24;
    case QuantFormat::AQ4_0: return 18;
    case QuantFormat::AQ4_1: return 20;
    case QuantFormat::AQ3_0: return 14;
    case QuantFormat::AQ2_0: return 12;
  }
  return 0;
}

Result<size_t> quant_row_bytes(QuantFormat fmt, int64_t cols) {
  if (cols <= 0 || (cols % kQuantGroupSize) != 0) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Quantized row length must be a positive multiple of 32");
  }
  const size_t blk = quant_block_bytes(fmt);
  if (blk == 0) return Status::err(ErrorCode::InvalidArgument, "QuantFormat::None has no block bytes");
  return static_cast<size_t>(cols / kQuantGroupSize) * blk;
}

Status quantize_row(QuantFormat fmt, std::span<const float> src, std::span<std::byte> dst) {
  auto rb_res = quant_row_bytes(fmt, static_cast<int64_t>(src.size()));
  if (!rb_res) return rb_res.status();
  if (dst.size() != rb_res.value()) {
    return Status::err(ErrorCode::BoundsError, "quantize_row dst buffer size mismatch");
  }
  const size_t blocks = src.size() / kQuantGroupSize;
  const size_t blk_bytes = quant_block_bytes(fmt);

  for (size_t b = 0; b < blocks; ++b) {
    const float* g = src.data() + b * kQuantGroupSize;
    std::byte* bd = dst.data() + b * blk_bytes;

    if (fmt == QuantFormat::AQ8_0) {
      float amax = 0.0f;
      for (int i = 0; i < kQuantGroupSize; ++i) amax = std::max(amax, std::abs(g[i]));
      const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
      const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
      write_u16(bd, f32_to_f16(scale));
      auto* q = reinterpret_cast<int8_t*>(bd + 2);
      for (int i = 0; i < kQuantGroupSize; ++i) {
        const long v = std::lround(g[i] * inv);
        q[i] = static_cast<int8_t>(std::clamp<long>(v, -127, 127));
      }
    } else if (fmt == QuantFormat::AQ4_0) {
      float amax = 0.0f;
      for (int i = 0; i < kQuantGroupSize; ++i) amax = std::max(amax, std::abs(g[i]));
      const float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
      const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
      write_u16(bd, f32_to_f16(scale));
      auto* packed = reinterpret_cast<uint8_t*>(bd + 2);
      for (int i = 0; i < 16; ++i) {
        const long q0 = std::clamp<long>(std::lround(g[i] * inv) + 8, 0, 15);
        const long q1 = std::clamp<long>(std::lround(g[i + 16] * inv) + 8, 0, 15);
        packed[i] = static_cast<uint8_t>(q0 | (q1 << 4));
      }
    } else if (fmt == QuantFormat::AQ6_0 || fmt == QuantFormat::AQ3_0) {
      const int bits = (fmt == QuantFormat::AQ6_0) ? 6 : 3;
      const int qmax = (fmt == QuantFormat::AQ6_0) ? 31 : 3;
      const int bias = (fmt == QuantFormat::AQ6_0) ? 32 : 4;
      const long max_q = (fmt == QuantFormat::AQ6_0) ? 63L : 7L;
      float amax = 0.0f;
      for (int i = 0; i < kQuantGroupSize; ++i) amax = std::max(amax, std::abs(g[i]));
      const float scale = amax > 0.0f ? (amax / static_cast<float>(qmax)) : 0.0f;
      const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
      write_u16(bd, f32_to_f16(scale));
      uint8_t q[kQuantGroupSize];
      for (int i = 0; i < kQuantGroupSize; ++i) {
        q[i] = static_cast<uint8_t>(
            std::clamp<long>(std::lround(g[i] * inv) + bias, 0L, max_q));
      }
      pack_bits(q, bits, kQuantGroupSize, bd + 2);
    } else {
      // Asymmetric AQ5_0, AQ4_1, AQ2_0
      const int bits = (fmt == QuantFormat::AQ5_0) ? 5 : (fmt == QuantFormat::AQ4_1) ? 4 : 2;
      const long levels = (fmt == QuantFormat::AQ5_0) ? 31L : (fmt == QuantFormat::AQ4_1) ? 15L : 3L;
      float vmin = g[0], vmax = g[0];
      for (int i = 1; i < kQuantGroupSize; ++i) {
        if (g[i] < vmin) vmin = g[i];
        if (g[i] > vmax) vmax = g[i];
      }
      const float span = vmax - vmin;
      const float scale = (span > 0.0f) ? (span / static_cast<float>(levels)) : 0.0f;
      const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
      write_u16(bd, f32_to_f16(scale));
      write_u16(bd + 2, f32_to_f16(vmin));
      uint8_t q[kQuantGroupSize];
      for (int i = 0; i < kQuantGroupSize; ++i) {
        q[i] = static_cast<uint8_t>(
            std::clamp<long>(std::lround((g[i] - vmin) * inv), 0L, levels));
      }
      pack_bits(q, bits, kQuantGroupSize, bd + 4);
    }
  }
  return Status::ok();
}

Status dequantize_row(QuantFormat fmt, std::span<const std::byte> src, std::span<float> dst) {
  auto rb_res = quant_row_bytes(fmt, static_cast<int64_t>(dst.size()));
  if (!rb_res) return rb_res.status();
  if (src.size() != rb_res.value()) {
    return Status::err(ErrorCode::BoundsError, "dequantize_row src buffer size mismatch");
  }
  const size_t blocks = dst.size() / kQuantGroupSize;
  const size_t blk_bytes = quant_block_bytes(fmt);

  for (size_t b = 0; b < blocks; ++b) {
    const std::byte* bd = src.data() + b * blk_bytes;
    float* out = dst.data() + b * kQuantGroupSize;

    if (fmt == QuantFormat::AQ8_0) {
      const float s = f16_to_f32(read_u16(bd));
      const auto* q = reinterpret_cast<const int8_t*>(bd + 2);
      for (int i = 0; i < kQuantGroupSize; ++i) out[i] = static_cast<float>(q[i]) * s;
    } else if (fmt == QuantFormat::AQ4_0) {
      const float s = f16_to_f32(read_u16(bd));
      const auto* packed = reinterpret_cast<const uint8_t*>(bd + 2);
      for (int i = 0; i < 16; ++i) {
        const uint8_t byte = packed[i];
        out[i] = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * s;
        out[i + 16] = static_cast<float>(static_cast<int>(byte >> 4) - 8) * s;
      }
    } else if (fmt == QuantFormat::AQ6_0 || fmt == QuantFormat::AQ3_0) {
      const int bits = (fmt == QuantFormat::AQ6_0) ? 6 : 3;
      const int bias = 1 << (bits - 1);
      const float s = f16_to_f32(read_u16(bd));
      uint8_t q[kQuantGroupSize];
      unpack_bits(bd + 2, bits, kQuantGroupSize, q);
      for (int i = 0; i < kQuantGroupSize; ++i) {
        out[i] = static_cast<float>(static_cast<int>(q[i]) - bias) * s;
      }
    } else {
      const int bits = (fmt == QuantFormat::AQ5_0) ? 5 : (fmt == QuantFormat::AQ4_1) ? 4 : 2;
      const float s = f16_to_f32(read_u16(bd));
      const float m = f16_to_f32(read_u16(bd + 2));
      uint8_t q[kQuantGroupSize];
      unpack_bits(bd + 4, bits, kQuantGroupSize, q);
      for (int i = 0; i < kQuantGroupSize; ++i) {
        out[i] = static_cast<float>(q[i]) * s + m;
      }
    }
  }
  return Status::ok();
}

Result<std::vector<std::byte>> quantize_matrix(
    QuantFormat fmt, const TensorView& weight, SparseOutlierOverlay* outliers_out,
    float outlier_sigma) {
  if (weight.shape.size() != 2) {
    return Status::err(ErrorCode::BoundsError, "quantize_matrix expects 2D weight");
  }
  const int64_t rows = weight.shape[0];
  const int64_t cols = weight.shape[1];
  auto rb_res = quant_row_bytes(fmt, cols);
  if (!rb_res) return rb_res.status();
  const size_t row_b = rb_res.value();

  std::vector<std::byte> out(static_cast<size_t>(rows) * row_b);
  std::vector<float> row_f32(static_cast<size_t>(cols));
  if (outliers_out) outliers_out->entries.clear();

  for (int64_t r = 0; r < rows; ++r) {
    read_tensor_row_f32(weight, r, row_f32);
    std::vector<std::pair<int32_t, float>> extracted;
    if (outliers_out && outlier_sigma > 0.0f) {
      double sq = 0.0;
      for (float v : row_f32) sq += static_cast<double>(v) * static_cast<double>(v);
      const float rms = static_cast<float>(std::sqrt(sq / static_cast<double>(cols)));
      const float thresh = outlier_sigma * rms;
      if (thresh > 0.0f) {
        for (int64_t c = 0; c < cols; ++c) {
          if (std::abs(row_f32[static_cast<size_t>(c)]) > thresh) {
            extracted.emplace_back(static_cast<int32_t>(c), row_f32[static_cast<size_t>(c)]);
            row_f32[static_cast<size_t>(c)] = 0.0f;
          }
        }
      }
    }

    auto dst_span = std::span<std::byte>(out.data() + static_cast<size_t>(r) * row_b, row_b);
    Status st = quantize_row(fmt, row_f32, dst_span);
    if (!st) return st;

    if (outliers_out && !extracted.empty()) {
      std::vector<float> deq(static_cast<size_t>(cols));
      (void)dequantize_row(fmt, dst_span, deq);
      for (const auto& [c, orig] : extracted) {
        const float residual = orig - deq[static_cast<size_t>(c)];
        outliers_out->entries.push_back(
            {static_cast<int32_t>(r), c, f32_to_f16(residual)});
      }
    }
  }
  return out;
}

Status matvec_quantized_cpu(std::span<float> out, std::span<const std::byte> q_weights,
                            QuantFormat fmt, int64_t rows, int64_t cols,
                            std::span<const float> x, const SparseOutlierOverlay* outliers,
                            ThreadPool* pool) {
  auto rb_res = quant_row_bytes(fmt, cols);
  if (!rb_res) return rb_res.status();
  const size_t row_b = rb_res.value();
  if (static_cast<int64_t>(out.size()) != rows || static_cast<int64_t>(x.size()) != cols ||
      q_weights.size() != static_cast<size_t>(rows) * row_b) {
    return Status::err(ErrorCode::BoundsError, "matvec_quantized_cpu dimension mismatch");
  }

  const size_t blocks = static_cast<size_t>(cols / kQuantGroupSize);
  const size_t blk_bytes = quant_block_bytes(fmt);

  auto run_rows = [&](size_t b_row, size_t e_row) {
    for (size_t r = b_row; r < e_row; ++r) {
      const std::byte* row_ptr = q_weights.data() + r * row_b;
      float acc = 0.0f;

      if (fmt == QuantFormat::AQ8_0) {
        for (size_t b = 0; b < blocks; ++b) {
          const std::byte* bd = row_ptr + b * blk_bytes;
          const float s = f16_to_f32(read_u16(bd));
          const auto* q = reinterpret_cast<const int8_t*>(bd + 2);
          const float* xp = x.data() + b * kQuantGroupSize;
          float blk_sum = 0.0f;
          for (int i = 0; i < kQuantGroupSize; ++i) {
            blk_sum += static_cast<float>(q[i]) * xp[i];
          }
          acc += blk_sum * s;
        }
      } else if (fmt == QuantFormat::AQ4_0) {
        for (size_t b = 0; b < blocks; ++b) {
          const std::byte* bd = row_ptr + b * blk_bytes;
          const float s = f16_to_f32(read_u16(bd));
          const auto* packed = reinterpret_cast<const uint8_t*>(bd + 2);
          const float* xp = x.data() + b * kQuantGroupSize;
          float blk_sum = 0.0f;
          for (int i = 0; i < 16; ++i) {
            const uint8_t byte = packed[i];
            blk_sum += static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * xp[i];
            blk_sum += static_cast<float>(static_cast<int>(byte >> 4) - 8) * xp[i + 16];
          }
          acc += blk_sum * s;
        }
      } else {
        float tmp[kQuantGroupSize];
        for (size_t b = 0; b < blocks; ++b) {
          const std::byte* bd = row_ptr + b * blk_bytes;
          (void)dequantize_row(fmt, std::span<const std::byte>(bd, blk_bytes),
                               std::span<float>(tmp, kQuantGroupSize));
          const float* xp = x.data() + b * kQuantGroupSize;
          for (int i = 0; i < kQuantGroupSize; ++i) acc += tmp[i] * xp[i];
        }
      }
      out[r] = acc;
    }
  };

  if (pool && pool->num_threads() > 1 && rows >= 32) {
    pool->parallel_for(static_cast<size_t>(rows), run_rows, 16);
  } else {
    run_rows(0, static_cast<size_t>(rows));
  }

  if (outliers) {
    for (const auto& oe : outliers->entries) {
      if (oe.row >= 0 && oe.row < rows && oe.col >= 0 && oe.col < cols) {
        out[static_cast<size_t>(oe.row)] +=
            f16_to_f32(oe.residual_f16) * x[static_cast<size_t>(oe.col)];
      }
    }
  }
  return Status::ok();
}

Status gguf_dequantize_row(uint32_t ggml_type, std::span<const std::byte> src,
                           std::span<float> dst) {
  const size_t n = dst.size();
  if (ggml_type == 39) {
    if (n % 32 || src.size() != n / 32 * 17)
      return Status::err(ErrorCode::BoundsError, "GGUF MXFP4 row size mismatch");
    // GGML uses doubled E2M1 values and half the E8M0 scale (including code 255).
    constexpr float levels[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (size_t i = 0; i < n; i += 32) {
      const unsigned e = std::to_integer<unsigned>(src[0]);
      const float d = std::bit_cast<float>(e < 2 ? 0x200000u << e : (e - 1) << 23);
      for (unsigned j = 0; j < 32; ++j) {
        const unsigned q = std::to_integer<unsigned>(src[1 + j % 16]) >> (j / 16 * 4);
        dst[i + j] = (q & 8 ? -d : d) * levels[q & 7];
      }
      src = src.subspan(17);
    }
    return Status::ok();
  }
  if (ggml_type == 2) {  // Q4_0: 32 elems -> 2B f16 d + 16B qs
    if (n % 32 != 0 || src.size() != (n / 32) * 18) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q4_0 row size mismatch");
    }
    for (size_t b = 0; b < n / 32; ++b) {
      const std::byte* bd = src.data() + b * 18;
      const float d = f16_to_f32(read_u16(bd));
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 2);
      float* out = dst.data() + b * 32;
      for (int i = 0; i < 16; ++i) {
        out[i] = static_cast<float>(static_cast<int>(qs[i] & 0x0Fu) - 8) * d;
        out[i + 16] = static_cast<float>(static_cast<int>(qs[i] >> 4) - 8) * d;
      }
    }
    return Status::ok();
  }
  if (ggml_type == 3) {  // Q4_1: 32 elems -> 2B f16 d + 2B f16 m + 16B qs = 20B
    if (n % 32 != 0 || src.size() != (n / 32) * 20) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q4_1 row size mismatch");
    }
    for (size_t b = 0; b < n / 32; ++b) {
      const std::byte* bd = src.data() + b * 20;
      const float d = f16_to_f32(read_u16(bd));
      const float m = f16_to_f32(read_u16(bd + 2));
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 4);
      float* out = dst.data() + b * 32;
      for (int i = 0; i < 16; ++i) {
        out[i] = static_cast<float>(qs[i] & 0x0Fu) * d + m;
        out[i + 16] = static_cast<float>(qs[i] >> 4) * d + m;
      }
    }
    return Status::ok();
  }
  if (ggml_type == 6) {  // Q5_0: 32 elems -> 2B f16 d + 4B qh + 16B qs = 22B
    if (n % 32 != 0 || src.size() != (n / 32) * 22) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q5_0 row size mismatch");
    }
    for (size_t b = 0; b < n / 32; ++b) {
      const std::byte* bd = src.data() + b * 22;
      const float d = f16_to_f32(read_u16(bd));
      const uint32_t qh = read_u32(bd + 2);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 6);
      float* out = dst.data() + b * 32;
      for (int i = 0; i < 16; ++i) {
        const uint32_t xh0 = ((qh >> i) & 1u) << 4;
        const uint32_t xh1 = ((qh >> (i + 16)) & 1u) << 4;
        out[i] = static_cast<float>(static_cast<int>((qs[i] & 0x0Fu) | xh0) - 16) * d;
        out[i + 16] = static_cast<float>(static_cast<int>((qs[i] >> 4) | xh1) - 16) * d;
      }
    }
    return Status::ok();
  }
  if (ggml_type == 7) {  // Q5_1: 32 elems -> 2B f16 d + 2B f16 m + 4B qh + 16B qs = 24B
    if (n % 32 != 0 || src.size() != (n / 32) * 24) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q5_1 row size mismatch");
    }
    for (size_t b = 0; b < n / 32; ++b) {
      const std::byte* bd = src.data() + b * 24;
      const float d = f16_to_f32(read_u16(bd));
      const float m = f16_to_f32(read_u16(bd + 2));
      const uint32_t qh = read_u32(bd + 4);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 8);
      float* out = dst.data() + b * 32;
      for (int i = 0; i < 16; ++i) {
        const uint32_t xh0 = ((qh >> i) & 1u) << 4;
        const uint32_t xh1 = ((qh >> (i + 16)) & 1u) << 4;
        out[i] = static_cast<float>((qs[i] & 0x0Fu) | xh0) * d + m;
        out[i + 16] = static_cast<float>((qs[i] >> 4) | xh1) * d + m;
      }
    }
    return Status::ok();
  }
  if (ggml_type == 8) {  // Q8_0: 32 elems -> 2B f16 d + 32B int8 qs
    if (n % 32 != 0 || src.size() != (n / 32) * 34) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q8_0 row size mismatch");
    }
    for (size_t b = 0; b < n / 32; ++b) {
      const std::byte* bd = src.data() + b * 34;
      const float d = f16_to_f32(read_u16(bd));
      const auto* qs = reinterpret_cast<const int8_t*>(bd + 2);
      float* out = dst.data() + b * 32;
      for (int i = 0; i < 32; ++i) out[i] = static_cast<float>(qs[i]) * d;
    }
    return Status::ok();
  }
  if (ggml_type == 10) {  // Q2_K: 256 elems -> 16B scales + 64B qs + 2B d + 2B dmin = 84B
    if (n % 256 != 0 || src.size() != (n / 256) * 84) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q2_K row size mismatch");
    }
    for (size_t b = 0; b < n / 256; ++b) {
      const std::byte* bd = src.data() + b * 84;
      const auto* scales = reinterpret_cast<const uint8_t*>(bd);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 16);
      const float d = f16_to_f32(read_u16(bd + 80));
      const float dmin = f16_to_f32(read_u16(bd + 82));
      float* y = dst.data() + b * 256;
      for (int n128 = 0; n128 < 2; ++n128) {
        const uint8_t* q = qs + n128 * 32;
        const int sc_base = n128 * 8;
        float* yp = y + n128 * 128;
        for (int s = 0; s < 4; ++s) {
          const int shift = s * 2;
          const int is = sc_base + s * 2;
          const float dl0 = d * static_cast<float>(scales[is] & 0x0Fu);
          const float ml0 = dmin * static_cast<float>(scales[is] >> 4);
          const float dl1 = d * static_cast<float>(scales[is + 1] & 0x0Fu);
          const float ml1 = dmin * static_cast<float>(scales[is + 1] >> 4);
          for (int l = 0; l < 16; ++l) {
            yp[s * 32 + l] = dl0 * static_cast<float>((q[l] >> shift) & 3u) - ml0;
          }
          for (int l = 16; l < 32; ++l) {
            yp[s * 32 + l] = dl1 * static_cast<float>((q[l] >> shift) & 3u) - ml1;
          }
        }
      }
    }
    return Status::ok();
  }
  if (ggml_type == 11) {  // Q3_K: 256 elems -> 32B hmask + 64B qs + 12B scales + 2B d = 110B
    if (n % 256 != 0 || src.size() != (n / 256) * 110) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q3_K row size mismatch");
    }
    for (size_t b = 0; b < n / 256; ++b) {
      const std::byte* bd = src.data() + b * 110;
      const auto* hmask = reinterpret_cast<const uint8_t*>(bd);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 32);
      const auto* scales = reinterpret_cast<const uint8_t*>(bd + 96);
      const float d = f16_to_f32(read_u16(bd + 108));
      int8_t sc[16];
      for (int k = 0; k < 8; ++k) {
        const uint8_t lo = scales[k] & 0x0Fu;
        const uint8_t hi = (scales[8 + (k % 4)] >> (2 * (k / 4))) & 3u;
        sc[k] = static_cast<int8_t>(static_cast<int>(lo | (hi << 4)) - 32);
      }
      for (int j = 0; j < 8; ++j) {
        const uint8_t lo = scales[j] >> 4;
        const uint8_t hi = (scales[8 + (j % 4)] >> (4 + 2 * (j / 4))) & 3u;
        sc[8 + j] = static_cast<int8_t>(static_cast<int>(lo | (hi << 4)) - 32);
      }
      float* y = dst.data() + b * 256;
      for (int n128 = 0; n128 < 2; ++n128) {
        const uint8_t* q = qs + n128 * 32;
        float* yp = y + n128 * 128;
        for (int s = 0; s < 4; ++s) {
          const int shift = s * 2;
          const int hbit = n128 * 4 + s;
          const int is = n128 * 8 + s * 2;
          for (int l = 0; l < 32; ++l) {
            const int sb = is + (l / 16);
            const uint8_t ql = (q[l] >> shift) & 3u;
            const uint8_t qh = (hmask[l] >> hbit) & 1u;
            const int val_q = static_cast<int>(ql) - (qh ? 0 : 4);
            yp[s * 32 + l] = d * static_cast<float>(sc[sb]) * static_cast<float>(val_q);
          }
        }
      }
    }
    return Status::ok();
  }
  if (ggml_type == 12) {  // Q4_K: 256 elems -> 2B d + 2B dmin + 12B scales + 128B qs = 144B
    if (n % 256 != 0 || src.size() != (n / 256) * 144) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q4_K row size mismatch");
    }
    for (size_t b = 0; b < n / 256; ++b) {
      const std::byte* bd = src.data() + b * 144;
      const float d = f16_to_f32(read_u16(bd));
      const float dmin = f16_to_f32(read_u16(bd + 2));
      const auto* scales = reinterpret_cast<const uint8_t*>(bd + 4);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 16);
      float* y = dst.data() + b * 256;

      auto get_scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
        if (j < 4) {
          sc = scales[j] & 63;
          m = scales[j + 4] & 63;
        } else {
          sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
          m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }
      };

      int is = 0;
      for (int j = 0; j < 256; j += 64) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min(is, sc1, m1);
        get_scale_min(is + 1, sc2, m2);
        const float d1 = d * static_cast<float>(sc1);
        const float min1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(sc2);
        const float min2 = dmin * static_cast<float>(m2);
        const uint8_t* q = qs + (j / 2);
        for (int l = 0; l < 32; ++l) {
          y[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
          y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
        }
        is += 2;
      }
    }
    return Status::ok();
  }
  if (ggml_type == 13) {  // Q5_K: 256 elems -> 2B d + 2B dmin + 12B scales + 32B qh + 128B qs = 176B
    if (n % 256 != 0 || src.size() != (n / 256) * 176) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q5_K row size mismatch");
    }
    for (size_t b = 0; b < n / 256; ++b) {
      const std::byte* bd = src.data() + b * 176;
      const float d = f16_to_f32(read_u16(bd));
      const float dmin = f16_to_f32(read_u16(bd + 2));
      const auto* scales = reinterpret_cast<const uint8_t*>(bd + 4);
      const auto* qh = reinterpret_cast<const uint8_t*>(bd + 16);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 48);
      float* y = dst.data() + b * 256;

      auto get_scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
        if (j < 4) {
          sc = scales[j] & 63;
          m = scales[j + 4] & 63;
        } else {
          sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
          m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }
      };

      for (int j = 0; j < 4; ++j) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min(2 * j, sc1, m1);
        get_scale_min(2 * j + 1, sc2, m2);
        const float d1 = d * static_cast<float>(sc1);
        const float min1 = dmin * static_cast<float>(m1);
        const float d2 = d * static_cast<float>(sc2);
        const float min2 = dmin * static_cast<float>(m2);
        const uint8_t* q = qs + j * 32;
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * j + 1));
        for (int l = 0; l < 32; ++l) {
          const uint8_t q_lo = static_cast<uint8_t>((q[l] & 0x0Fu) | ((qh[l] & u1) ? 16u : 0u));
          const uint8_t q_hi = static_cast<uint8_t>((q[l] >> 4) | ((qh[l] & u2) ? 16u : 0u));
          y[j * 64 + l] = d1 * static_cast<float>(q_lo) - min1;
          y[j * 64 + 32 + l] = d2 * static_cast<float>(q_hi) - min2;
        }
      }
    }
    return Status::ok();
  }
  if (ggml_type == 14) {  // Q6_K: 256 elems -> 128B ql + 64B qh + 16B scales + 2B d = 210B
    if (n % 256 != 0 || src.size() != (n / 256) * 210) {
      return Status::err(ErrorCode::BoundsError, "GGUF Q6_K row size mismatch");
    }
    for (size_t b = 0; b < n / 256; ++b) {
      const std::byte* bd = src.data() + b * 210;
      const auto* ql = reinterpret_cast<const uint8_t*>(bd);
      const auto* qh = reinterpret_cast<const uint8_t*>(bd + 128);
      const auto* sc = reinterpret_cast<const int8_t*>(bd + 192);
      const float d = f16_to_f32(read_u16(bd + 208));
      float* y = dst.data() + b * 256;

      for (int n128 = 0; n128 < 2; ++n128) {
        const uint8_t* qlp = ql + n128 * 64;
        const uint8_t* qhp = qh + n128 * 32;
        const int8_t* scp = sc + n128 * 8;
        float* yp = y + n128 * 128;
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16;
          const int8_t q1 = static_cast<int8_t>(((qlp[l] & 0x0Fu) | (((qhp[l] >> 0) & 3u) << 4)) - 32);
          const int8_t q2 = static_cast<int8_t>(((qlp[l + 32] & 0x0Fu) | (((qhp[l] >> 2) & 3u) << 4)) - 32);
          const int8_t q3 = static_cast<int8_t>(((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32);
          const int8_t q4 = static_cast<int8_t>(((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32);
          yp[l + 0] = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
          yp[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
          yp[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
          yp[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
        }
      }
    }
    return Status::ok();
  }
  static constexpr int8_t kIq4NlValues[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
  };
  if (ggml_type == 20) {  // IQ4_NL: 32 elems -> 2B f16 d + 16B qs = 18B
    if (n % 32 != 0 || src.size() != (n / 32) * 18) {
      return Status::err(ErrorCode::BoundsError, "GGUF IQ4_NL row size mismatch");
    }
    for (size_t b = 0; b < n / 32; ++b) {
      const std::byte* bd = src.data() + b * 18;
      const float d = f16_to_f32(read_u16(bd));
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 2);
      float* out = dst.data() + b * 32;
      for (int i = 0; i < 16; ++i) {
        out[i] = d * static_cast<float>(kIq4NlValues[qs[i] & 0x0Fu]);
        out[i + 16] = d * static_cast<float>(kIq4NlValues[qs[i] >> 4]);
      }
    }
    return Status::ok();
  }
  if (ggml_type == 23) {  // IQ4_XS: 256 elems -> 2B d + 2B scales_h + 4B scales_l + 128B qs = 136B
    if (n % 256 != 0 || src.size() != (n / 256) * 136) {
      return Status::err(ErrorCode::BoundsError, "GGUF IQ4_XS row size mismatch");
    }
    for (size_t b = 0; b < n / 256; ++b) {
      const std::byte* bd = src.data() + b * 136;
      const float d = f16_to_f32(read_u16(bd));
      const uint16_t scales_h = read_u16(bd + 2);
      const auto* scales_l = reinterpret_cast<const uint8_t*>(bd + 4);
      const auto* qs = reinterpret_cast<const uint8_t*>(bd + 8);
      float* y = dst.data() + b * 256;
      for (int ib = 0; ib < 8; ++ib) {
        const uint32_t ls =
            ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
            (((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
        const uint8_t* q = qs + ib * 16;
        float* yp = y + ib * 32;
        for (int i = 0; i < 16; ++i) {
          yp[i] = dl * static_cast<float>(kIq4NlValues[q[i] & 0x0Fu]);
          yp[i + 16] = dl * static_cast<float>(kIq4NlValues[q[i] >> 4]);
        }
      }
    }
    return Status::ok();
  }
  return Status::err(ErrorCode::Unimplemented,
                     "GGUF block dequant unsupported for ggml_type=" + std::to_string(ggml_type));
}

Status q5k_to_aq2(std::span<const std::byte> src, std::span<std::byte> dst) {
  if (src.size() % 176 || dst.size() != src.size() / 176 * 96)
    return Status::err(ErrorCode::BoundsError, "Invalid Q5_K to AQ2 block sizes");
  float block[256];
  while (!src.empty()) {
    auto st = gguf_dequantize_row(13, src.first(176), block);
    if (!st) return st;
    st = quantize_row(QuantFormat::AQ2_0, block, dst.first(96));
    if (!st) return st;
    src = src.subspan(176);
    dst = dst.subspan(96);
  }
  return Status::ok();
}

Status matvec_gguf_cpu(std::span<float> out, std::span<const std::byte> raw_weights,
                       uint32_t ggml_type, int64_t rows, int64_t cols,
                       std::span<const float> x, ThreadPool* pool) {
  if (rows <= 0 || cols <= 0 || static_cast<int64_t>(out.size()) != rows ||
      static_cast<int64_t>(x.size()) != cols) {
    return Status::err(ErrorCode::BoundsError, "matvec_gguf_cpu dimension mismatch");
  }
  size_t blk_elems = 0;
  size_t blk_bytes = 0;
  if (ggml_type == 2) { blk_elems = 32; blk_bytes = 18; }
  else if (ggml_type == 3) { blk_elems = 32; blk_bytes = 20; }
  else if (ggml_type == 6) { blk_elems = 32; blk_bytes = 22; }
  else if (ggml_type == 7) { blk_elems = 32; blk_bytes = 24; }
  else if (ggml_type == 8) { blk_elems = 32; blk_bytes = 34; }
  else if (ggml_type == 10) { blk_elems = 256; blk_bytes = 84; }
  else if (ggml_type == 11) { blk_elems = 256; blk_bytes = 110; }
  else if (ggml_type == 12) { blk_elems = 256; blk_bytes = 144; }
  else if (ggml_type == 13) { blk_elems = 256; blk_bytes = 176; }
  else if (ggml_type == 14) { blk_elems = 256; blk_bytes = 210; }
  else if (ggml_type == 39) { blk_elems = 32; blk_bytes = 17; }
  else if (ggml_type == 20) { blk_elems = 32; blk_bytes = 18; }
  else if (ggml_type == 23) { blk_elems = 256; blk_bytes = 136; }
  else {
    return Status::err(ErrorCode::Unimplemented,
                       "matvec_gguf_cpu unsupported ggml_type=" + std::to_string(ggml_type));
  }
  if ((static_cast<size_t>(cols) % blk_elems) != 0) {
    return Status::err(ErrorCode::BoundsError, "matvec_gguf_cpu cols not aligned to GGUF block");
  }
  const size_t row_blocks = static_cast<size_t>(cols) / blk_elems;
  const size_t row_bytes = row_blocks * blk_bytes;
  if (raw_weights.size() != static_cast<size_t>(rows) * row_bytes) {
    return Status::err(ErrorCode::BoundsError, "matvec_gguf_cpu buffer size mismatch");
  }

  auto run_rows = [&](size_t b_row, size_t e_row) {
    float tmp[256];
    for (size_t r = b_row; r < e_row; ++r) {
      const std::byte* rp = raw_weights.data() + r * row_bytes;
      float acc = 0.0f;
      for (size_t b = 0; b < row_blocks; ++b) {
        (void)gguf_dequantize_row(
            ggml_type, std::span<const std::byte>(rp + b * blk_bytes, blk_bytes),
            std::span<float>(tmp, blk_elems));
        const float* xp = x.data() + b * blk_elems;
        float bs = 0.0f;
        for (size_t i = 0; i < blk_elems; ++i) bs += tmp[i] * xp[i];
        acc += bs;
      }
      out[r] = acc;
    }
  };

  if (pool && pool->num_threads() > 1 && rows >= 32) {
    pool->parallel_for(static_cast<size_t>(rows), run_rows, 16);
  } else {
    run_rows(0, static_cast<size_t>(rows));
  }
  return Status::ok();
}

}  // namespace aether
