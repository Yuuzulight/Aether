#include "aether/core/dtype.hpp"

#include <bit>
#include <limits>

namespace aether {

size_t dtype_size(DType dt) {
  switch (dt) {
    case DType::F32: return 4;
    case DType::F16: return 2;
    case DType::BF16: return 2;
    case DType::I8: return 1;
    case DType::U8: return 1;
    case DType::I16: return 2;
    case DType::I32: return 4;
    case DType::I64: return 8;
  }
  return 0;
}

const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::I8: return "I8";
    case DType::U8: return "U8";
    case DType::I16: return "I16";
    case DType::I32: return "I32";
    case DType::I64: return "I64";
  }
  return "UNKNOWN";
}

Result<DType> parse_safetensors_dtype(std::string_view name) {
  if (name == "F32") return DType::F32;
  if (name == "F16") return DType::F16;
  if (name == "BF16") return DType::BF16;
  if (name == "I8") return DType::I8;
  if (name == "U8") return DType::U8;
  if (name == "I16") return DType::I16;
  if (name == "I32") return DType::I32;
  if (name == "I64") return DType::I64;
  return Status::err(ErrorCode::ParseError, "Unsupported safetensors dtype: " + std::string(name));
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;

  uint32_t f_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      // Subnormal: normalize mantissa
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      const uint32_t f_exp = exp + (127 - 15);
      f_bits = sign | (f_exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    // Inf / NaN
    f_bits = sign | 0x7F800000u | (mant << 13);
    if (mant != 0) {
      f_bits |= 0x00400000u;  // quiet NaN
    }
  } else {
    const uint32_t f_exp = exp + (127 - 15);
    f_bits = sign | (f_exp << 23) | (mant << 13);
  }
  return std::bit_cast<float>(f_bits);
}

uint16_t f32_to_f16(float value) {
  const uint32_t f = std::bit_cast<uint32_t>(value);
  const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
  const uint32_t exp = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x007FFFFFu;

  if (exp == 0xFFu) {
    if (mant != 0) {
      uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
      if (nan_mant == 0) nan_mant = 1;
      return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }

  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);  // overflow to inf
  }
  // Exponent -25 straddles the tie between zero and the smallest half.
  if (unbiased < -25) {
    return sign;  // underflow to signed zero
  }
  if (unbiased < -14) {
    // Subnormal f16
    const uint32_t full_mant = 0x00800000u | mant;
    const uint32_t shift = static_cast<uint32_t>(-14 - unbiased + 13);
    uint32_t rounded = full_mant >> shift;
    const uint32_t rem = full_mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (rounded & 1u) != 0)) {
      ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
  }

  const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0)) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0;
      if (h_exp + 1 >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
      return static_cast<uint16_t>(sign | ((h_exp + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

float bf16_to_f32(uint16_t bits) {
  const uint32_t f_bits = static_cast<uint32_t>(bits) << 16;
  return std::bit_cast<float>(f_bits);
}

uint16_t f32_to_bf16(float value) {
  const uint32_t f = std::bit_cast<uint32_t>(value);
  if ((f & 0x7FFFFFFFu) > 0x7F800000u) {
    // Preserve NaN as quiet NaN
    return static_cast<uint16_t>((f >> 16) | 0x0040u);
  }
  // Round-to-nearest-even
  const uint32_t lsb = (f >> 16) & 1u;
  const uint32_t rounded = f + 0x7FFFu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

Result<uint64_t> checked_numel(std::span<const int64_t> shape) {
  uint64_t total = 1;
  for (int64_t dim : shape) {
    if (dim < 0) {
      return Status::err(ErrorCode::BoundsError, "Negative tensor dimension encountered");
    }
    const uint64_t udim = static_cast<uint64_t>(dim);
    if (udim == 0) {
      total = 0;
      continue;
    }
    if (total > std::numeric_limits<uint64_t>::max() / udim) {
      return Status::err(ErrorCode::BoundsError, "Tensor element count overflow");
    }
    total *= udim;
  }
  return total;
}

Result<uint64_t> checked_byte_size(std::span<const int64_t> shape, DType dt) {
  auto numel_res = checked_numel(shape);
  if (!numel_res) return numel_res.status();
  const uint64_t elem_size = static_cast<uint64_t>(dtype_size(dt));
  if (elem_size == 0) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid tensor dtype");
  }
  const uint64_t n = numel_res.value();
  if (n > std::numeric_limits<uint64_t>::max() / elem_size) {
    return Status::err(ErrorCode::BoundsError, "Tensor byte size overflow");
  }
  return n * elem_size;
}

}  // namespace aether
