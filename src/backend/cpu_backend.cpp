#include "aether/backend/cpu_backend.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "aether/core/dtype.hpp"

namespace aether {

namespace {

inline float load_bf16_fast(uint16_t bits) {
  return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

inline float dot_f32(const float* a, const float* b, size_t n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i + 0] * b[i + 0];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  float sum = (s0 + s1) + (s2 + s3);
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

inline float dot_bf16_f32(const uint16_t* w, const float* x, size_t n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 += load_bf16_fast(w[i + 0]) * x[i + 0];
    s1 += load_bf16_fast(w[i + 1]) * x[i + 1];
    s2 += load_bf16_fast(w[i + 2]) * x[i + 2];
    s3 += load_bf16_fast(w[i + 3]) * x[i + 3];
    s4 += load_bf16_fast(w[i + 4]) * x[i + 4];
    s5 += load_bf16_fast(w[i + 5]) * x[i + 5];
    s6 += load_bf16_fast(w[i + 6]) * x[i + 6];
    s7 += load_bf16_fast(w[i + 7]) * x[i + 7];
  }
  float sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
  for (; i < n; ++i) {
    sum += load_bf16_fast(w[i]) * x[i];
  }
  return sum;
}

inline float dot_f16_f32(const uint16_t* w, const float* x, size_t n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += f16_to_f32(w[i + 0]) * x[i + 0];
    s1 += f16_to_f32(w[i + 1]) * x[i + 1];
    s2 += f16_to_f32(w[i + 2]) * x[i + 2];
    s3 += f16_to_f32(w[i + 3]) * x[i + 3];
  }
  float sum = (s0 + s1) + (s2 + s3);
  for (; i < n; ++i) {
    sum += f16_to_f32(w[i]) * x[i];
  }
  return sum;
}

inline float read_scalar_f32(const std::byte* base, DType dt, size_t idx) {
  switch (dt) {
    case DType::F32: {
      float v = 0.0f;
      std::memcpy(&v, base + idx * sizeof(float), sizeof(float));
      return v;
    }
    case DType::F16: {
      uint16_t bits = 0;
      std::memcpy(&bits, base + idx * sizeof(uint16_t), sizeof(uint16_t));
      return f16_to_f32(bits);
    }
    case DType::BF16: {
      uint16_t bits = 0;
      std::memcpy(&bits, base + idx * sizeof(uint16_t), sizeof(uint16_t));
      return load_bf16_fast(bits);
    }
    default:
      return 0.0f;
  }
}

bool is_supported_float_dtype(DType dt) {
  return dt == DType::F32 || dt == DType::F16 || dt == DType::BF16;
}

}  // namespace

CpuBackend::CpuBackend(size_t num_threads) : pool_(num_threads) {}

DeviceInfo CpuBackend::device_info() const {
  DeviceInfo info;
  info.type = DeviceType::Cpu;
  info.name = "Aether CPU Reference Backend";
  info.vendor = "Host CPU";
  info.unified_memory = true;
  return info;
}

Status CpuBackend::rms_norm(std::span<float> out, std::span<const float> x,
                            const TensorView& weight, double eps) {
  if (out.size() != x.size() || x.empty()) {
    return Status::err(ErrorCode::BoundsError, "rms_norm buffer size mismatch");
  }
  if (weight.shape.size() != 1 || static_cast<size_t>(weight.shape[0]) != x.size()) {
    return Status::err(ErrorCode::BoundsError, "rms_norm weight shape mismatch");
  }
  if (!is_supported_float_dtype(weight.dtype)) {
    return Status::err(ErrorCode::InvalidArgument, "Unsupported rms_norm weight dtype");
  }

  double sum_sq = 0.0;
  for (float v : x) {
    const double dv = static_cast<double>(v);
    sum_sq += dv * dv;
  }
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(x.size()) + eps));

  for (size_t i = 0; i < x.size(); ++i) {
    const float w = read_scalar_f32(weight.data, weight.dtype, i);
    out[i] = x[i] * inv_rms * w;
  }
  return Status::ok();
}

Status CpuBackend::rope_inplace(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                int32_t pos, double rope_theta) {
  if (num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid head geometry for RoPE");
  }
  if (pos < 0) {
    return Status::err(ErrorCode::InvalidArgument, "Negative position in RoPE");
  }
  const size_t expected = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
  if (vec.size() != expected) {
    return Status::err(ErrorCode::BoundsError, "RoPE vector length mismatch");
  }

  const int32_t half = head_dim / 2;
  for (int32_t i = 0; i < half; ++i) {
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
    const double inv_freq = 1.0 / std::pow(rope_theta, exponent);
    const double angle = static_cast<double>(pos) * inv_freq;
    const float c = static_cast<float>(std::cos(angle));
    const float s = static_cast<float>(std::sin(angle));
    for (int32_t h = 0; h < num_heads; ++h) {
      float* head_ptr = vec.data() + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
      const float x0 = head_ptr[i];
      const float x1 = head_ptr[i + half];
      head_ptr[i] = x0 * c - x1 * s;
      head_ptr[i + half] = x1 * c + x0 * s;
    }
  }
  return Status::ok();
}

Status CpuBackend::matvec(std::span<float> out, const TensorView& weight,
                          std::span<const float> x) {
  if (weight.shape.size() != 2) {
    return Status::err(ErrorCode::BoundsError, "matvec expects 2D weight matrix");
  }
  if (!is_supported_float_dtype(weight.dtype)) {
    return Status::err(ErrorCode::InvalidArgument, "Unsupported matvec weight dtype");
  }
  const int64_t out_dim = weight.shape[0];
  const int64_t in_dim = weight.shape[1];
  if (out_dim <= 0 || in_dim <= 0) {
    return Status::err(ErrorCode::BoundsError, "Invalid matvec matrix dimensions");
  }
  if (static_cast<int64_t>(out.size()) != out_dim || static_cast<int64_t>(x.size()) != in_dim) {
    return Status::err(ErrorCode::BoundsError, "matvec input/output vector length mismatch");
  }

  const size_t rows = static_cast<size_t>(out_dim);
  const size_t cols = static_cast<size_t>(in_dim);
  const std::byte* base = weight.data;
  const float* x_ptr = x.data();
  float* out_ptr = out.data();

  if (weight.dtype == DType::F32) {
    const auto* w_f32 = reinterpret_cast<const float*>(base);
    pool_.parallel_for(rows, [=](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        out_ptr[r] = dot_f32(w_f32 + r * cols, x_ptr, cols);
      }
    }, 32);
  } else if (weight.dtype == DType::BF16) {
    const auto* w_bf16 = reinterpret_cast<const uint16_t*>(base);
    pool_.parallel_for(rows, [=](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        out_ptr[r] = dot_bf16_f32(w_bf16 + r * cols, x_ptr, cols);
      }
    }, 32);
  } else {
    const auto* w_f16 = reinterpret_cast<const uint16_t*>(base);
    pool_.parallel_for(rows, [=](size_t b, size_t e) {
      for (size_t r = b; r < e; ++r) {
        out_ptr[r] = dot_f16_f32(w_f16 + r * cols, x_ptr, cols);
      }
    }, 32);
  }
  return Status::ok();
}

Status CpuBackend::add_inplace(std::span<float> dst, std::span<const float> src) {
  if (dst.size() != src.size()) {
    return Status::err(ErrorCode::BoundsError, "add_inplace vector size mismatch");
  }
  for (size_t i = 0; i < dst.size(); ++i) {
    dst[i] += src[i];
  }
  return Status::ok();
}

Status CpuBackend::add_bias_inplace(std::span<float> dst, const TensorView& bias) {
  if (bias.shape.size() != 1 || static_cast<size_t>(bias.shape[0]) != dst.size()) {
    return Status::err(ErrorCode::BoundsError, "add_bias_inplace shape mismatch");
  }
  if (!is_supported_float_dtype(bias.dtype)) {
    return Status::err(ErrorCode::InvalidArgument, "Unsupported bias dtype");
  }
  for (size_t i = 0; i < dst.size(); ++i) {
    dst[i] += read_scalar_f32(bias.data, bias.dtype, i);
  }
  return Status::ok();
}

Status CpuBackend::swiglu(std::span<float> out, std::span<const float> gate,
                          std::span<const float> up) {
  if (out.size() != gate.size() || gate.size() != up.size()) {
    return Status::err(ErrorCode::BoundsError, "swiglu vector size mismatch");
  }
  for (size_t i = 0; i < out.size(); ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    out[i] = silu * up[i];
  }
  return Status::ok();
}

Status CpuBackend::gqa_attention(std::span<float> out, std::span<const float> q,
                               std::span<const float> k_cache, std::span<const float> v_cache,
                               int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                               int32_t seq_len) {
  if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || seq_len <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid GQA dimensions");
  }
  if (num_q_heads % num_kv_heads != 0) {
    return Status::err(ErrorCode::InvalidArgument, "num_q_heads must be divisible by num_kv_heads");
  }
  const size_t q_size = static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim);
  const size_t kv_stride = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim);
  const size_t required_kv = static_cast<size_t>(seq_len) * kv_stride;
  if (out.size() != q_size || q.size() != q_size) {
    return Status::err(ErrorCode::BoundsError, "GQA query/output size mismatch");
  }
  if (k_cache.size() < required_kv || v_cache.size() < required_kv) {
    return Status::err(ErrorCode::BoundsError, "GQA KV cache smaller than seq_len");
  }

  const int32_t group_size = num_q_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const size_t hd = static_cast<size_t>(head_dim);

  // Per-head score buffer allocated once outside per-thread work via thread-safe vector per head.
  std::vector<float> all_scores(static_cast<size_t>(num_q_heads) * static_cast<size_t>(seq_len));

  pool_.parallel_for(static_cast<size_t>(num_q_heads), [&](size_t b, size_t e) {
    for (size_t h = b; h < e; ++h) {
      const size_t kv_h = h / static_cast<size_t>(group_size);
      const float* q_head = q.data() + h * hd;
      float* scores = all_scores.data() + h * static_cast<size_t>(seq_len);

      float max_score = -std::numeric_limits<float>::infinity();
      for (int32_t t = 0; t < seq_len; ++t) {
        const float* k_head = k_cache.data() + static_cast<size_t>(t) * kv_stride + kv_h * hd;
        const float s = dot_f32(q_head, k_head, hd) * scale;
        scores[t] = s;
        if (s > max_score) max_score = s;
      }

      double sum_exp = 0.0;
      for (int32_t t = 0; t < seq_len; ++t) {
        const float w = std::exp(scores[t] - max_score);
        scores[t] = w;
        sum_exp += static_cast<double>(w);
      }
      const float inv_sum = static_cast<float>(1.0 / sum_exp);
      for (int32_t t = 0; t < seq_len; ++t) {
        scores[t] *= inv_sum;
      }

      float* out_head = out.data() + h * hd;
      std::fill(out_head, out_head + hd, 0.0f);
      for (int32_t t = 0; t < seq_len; ++t) {
        const float prob = scores[t];
        const float* v_head = v_cache.data() + static_cast<size_t>(t) * kv_stride + kv_h * hd;
        for (size_t d = 0; d < hd; ++d) {
          out_head[d] += prob * v_head[d];
        }
      }
    }
  }, 1);

  return Status::ok();
}

Status CpuBackend::embed_lookup(std::span<float> out, const TensorView& embed_weight,
                                int32_t token_id) {
  if (embed_weight.shape.size() != 2) {
    return Status::err(ErrorCode::BoundsError, "Embedding weight must be 2D");
  }
  if (!is_supported_float_dtype(embed_weight.dtype)) {
    return Status::err(ErrorCode::InvalidArgument, "Unsupported embedding dtype");
  }
  const int64_t vocab_size = embed_weight.shape[0];
  const int64_t hidden = embed_weight.shape[1];
  if (token_id < 0 || static_cast<int64_t>(token_id) >= vocab_size) {
    return Status::err(ErrorCode::BoundsError,
                       "Token ID out of embedding range: " + std::to_string(token_id));
  }
  if (static_cast<int64_t>(out.size()) != hidden) {
    return Status::err(ErrorCode::BoundsError, "Embedding output length mismatch");
  }
  auto row_res = embed_weight.row_bytes(token_id);
  if (!row_res) return row_res.status();
  const std::byte* row = row_res.value();
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = read_scalar_f32(row, embed_weight.dtype, i);
  }
  return Status::ok();
}

}  // namespace aether
