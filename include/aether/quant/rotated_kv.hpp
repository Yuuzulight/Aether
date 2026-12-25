#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include "aether/core/dtype.hpp"
#include "aether/quant/trellis.hpp"

namespace aether {
constexpr size_t aq4_kv_bytes(size_t dim) { return ((dim + 31) / 32) * 18; }

// Unlike weight blocks, KV uses symmetric codes biased by 8 and pairs
// lanes i and i+16. Pad each head independently before rotating.
inline Status pack_kv4(std::span<const float> row, size_t dim, std::span<std::byte> packed) {
  if (!dim || row.empty() || row.size() % dim || packed.size() != row.size() / dim * aq4_kv_bytes(dim))
    return Status::err(ErrorCode::InvalidArgument, "Bad AQ4 KV row");
  for (size_t i = 0; i < row.size();) {
    std::array<float, 32> x{};
    const size_t n = std::min<size_t>(32, dim - i % dim);
    std::copy_n(row.data() + i, n, x.begin());
    fwht_inplace(x);
    float peak = 0;
    for (float v : x) peak = std::max(peak, std::abs(v));
    const auto bits = f32_to_f16(std::min(65504.f, peak / 7));
    std::memcpy(packed.data(), &bits, 2);
    const float scale = f16_to_f32(bits);
    auto code = [scale](float v) {
      return scale ? 8 + int(std::nearbyint(std::clamp(v / scale, -7.f, 7.f))) : 8;
    };
    for (int j = 0; j < 16; ++j)
      packed[j + 2] = std::byte(code(x[j]) | (code(x[j + 16]) << 4));
    packed = packed.subspan(18);
    i += n;
  }
  return Status::ok();
}

inline Status unpack_kv4(std::span<const std::byte> packed, size_t dim, std::span<float> row) {
  if (!dim || row.empty() || row.size() % dim || packed.size() != row.size() / dim * aq4_kv_bytes(dim))
    return Status::err(ErrorCode::InvalidArgument, "Bad AQ4 KV row");
  for (size_t i = 0; i < row.size();) {
    uint16_t bits;
    std::memcpy(&bits, packed.data(), 2);
    const float scale = f16_to_f32(bits);
    std::array<float, 32> x{};
    for (int j = 0; j < 32; ++j)
      x[j] = scale * (((int(packed[2 + j % 16]) >> (4 * (j / 16))) & 15) - 8);
    fwht_inplace(x);
    const size_t n = std::min<size_t>(32, dim - i % dim);
    std::copy_n(x.begin(), n, row.data() + i);
    packed = packed.subspan(18);
    i += n;
  }
  return Status::ok();
}
}  // namespace aether
