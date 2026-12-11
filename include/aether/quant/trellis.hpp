#pragma once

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
};

// Experimental 2-bit Viterbi trellis quantizer on shift-register trellis (L=4 states).
Result<TrellisResult> trellis_quantize_2bit(std::span<const float> vec, bool use_fwht = true);

}  // namespace aether
