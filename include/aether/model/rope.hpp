#pragma once

#include <cstdint>
#include <vector>

#include "aether/model/config.hpp"

namespace aether {

// Computes per-pair inverse RoPE frequencies (length head_dim / 2) in double precision,
// supporting default, linear, YaRN, Llama3, and GGUF rope_freqs.weight scaling.
std::vector<double> compute_rope_inv_freq(const ModelConfig& cfg);

// Computes the RoPE attention/magnitude scaling factor (mscale) applied to cos and sin.
double rope_mscale(const ModelConfig& cfg);

// Builds a [max_pos, head_dim] row-major table of interleaved [cos_0, sin_0, ...]
// floats pre-multiplied by rope_mscale(cfg).
std::vector<float> build_rope_cos_sin_table(const ModelConfig& cfg, int32_t max_pos);

}  // namespace aether
