#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aether/core/status.hpp"

namespace aether {

// Orthogonal Fast Walsh-Hadamard Transform (incoherence processing, QuIP#/QTIP prior art).
Status fwht_inplace(std::span<float> vec);

struct TrellisResult {
  std::vector<uint8_t> path_bits;
  float scale = 1.0f;
  std::vector<float> reconstructed;
  double mse = 0.0;
  uint8_t initial_state = 0;  // Starting state chosen by Viterbi, not necessarily zero.
};

// Experimental 2-bit Viterbi trellis quantizer on shift-register trellis (L=4 states).
Result<TrellisResult> trellis_quantize_2bit(std::span<const float> vec, bool use_fwht = true);

// One independent FWHT-256 block. Pad the input with zeros before quantizing.
// Little-endian float scale, state byte, three reserved zeros, low pair first.
inline constexpr size_t kTrellisBlockBytes = 72;
Status pack_fwht256(std::span<const float> input, std::span<std::byte> block);

}  // namespace aether
