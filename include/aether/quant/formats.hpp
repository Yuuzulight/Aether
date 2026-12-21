#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aether/core/dtype.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/core/thread_pool.hpp"

namespace aether {

inline constexpr int32_t kQuantGroupSize = 32;

enum class QuantFormat {
  None = 0,
  AQ8_0,  // 8-bit symmetric: 2B f16 scale + 32B int8 = 34B / 32 weights
  AQ6_0,  // 6-bit symmetric: 2B f16 scale + 24B packed 6-bit = 26B / 32 weights
  AQ5_0,  // 5-bit asymmetric: 2B f16 scale + 2B f16 min + 20B packed 5-bit = 24B / 32 weights
  AQ4_0,  // 4-bit symmetric: 2B f16 scale + 16B packed nibbles = 18B / 32 weights
  AQ4_1,  // 4-bit asymmetric: 2B f16 scale + 2B f16 min + 16B packed nibbles = 20B / 32 weights
  AQ3_0,  // 3-bit symmetric: 2B f16 scale + 12B packed 3-bit = 14B / 32 weights
  AQ2_0,  // 2-bit asymmetric: 2B f16 scale + 2B f16 min + 8B packed 2-bit = 12B / 32 weights
};

const char* quant_format_name(QuantFormat fmt);
Result<QuantFormat> parse_quant_format(std::string_view name);
size_t quant_block_bytes(QuantFormat fmt);
Result<size_t> quant_row_bytes(QuantFormat fmt, int64_t cols);

struct OutlierEntry {
  int32_t row = 0;
  int32_t col = 0;
  uint16_t residual_f16 = 0;
};

struct SparseOutlierOverlay {
  std::vector<OutlierEntry> entries;
};

Status quantize_row(QuantFormat fmt, std::span<const float> src, std::span<std::byte> dst);
Status dequantize_row(QuantFormat fmt, std::span<const std::byte> src, std::span<float> dst);

// Quantizes a 2D weight matrix [rows, cols] with optional outlier extraction (magnitude > threshold).
Result<std::vector<std::byte>> quantize_matrix(
    QuantFormat fmt, const TensorView& weight,
    SparseOutlierOverlay* outliers_out = nullptr, float outlier_sigma = 0.0f);

// Fused CPU dequantization + matvec directly from quantized rows without full-matrix expansion.
Status matvec_quantized_cpu(std::span<float> out, std::span<const std::byte> q_weights,
                            QuantFormat fmt, int64_t rows, int64_t cols,
                            std::span<const float> x,
                            const SparseOutlierOverlay* outliers = nullptr,
                            ThreadPool* pool = nullptr);

// Independent GGUF block dequantizers (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, MXFP4) from public block layouts.
Status gguf_dequantize_row(uint32_t ggml_type, std::span<const std::byte> src,
                           std::span<float> dst);

// Explicit lossy conversion for cold expert storage. Each Q5_K block yields eight AQ2 blocks.
Status q5k_to_aq2(std::span<const std::byte> src, std::span<std::byte> dst);

// Fused CPU matvec directly over quantized GGUF blocks (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, MXFP4) without heap expansion.
Status matvec_gguf_cpu(std::span<float> out, std::span<const std::byte> raw_weights,
                       uint32_t ggml_type, int64_t rows, int64_t cols,
                       std::span<const float> x, ThreadPool* pool = nullptr);

}  // namespace aether
