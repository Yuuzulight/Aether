#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "aether/core/status.hpp"

namespace aether {

enum class DType {
  F32,
  F16,
  BF16,
  I8,
  U8,
  I16,
  I32,
  I64,
};

size_t dtype_size(DType dt);
const char* dtype_name(DType dt);
Result<DType> parse_safetensors_dtype(std::string_view name);

// Exact IEEE-754 conversions (round-to-nearest-even when narrowing).
float f16_to_f32(uint16_t bits);
uint16_t f32_to_f16(float value);
float bf16_to_f32(uint16_t bits);
uint16_t f32_to_bf16(float value);

// Overflow-checked element count and byte size calculations.
Result<uint64_t> checked_numel(std::span<const int64_t> shape);
Result<uint64_t> checked_byte_size(std::span<const int64_t> shape, DType dt);

}  // namespace aether
