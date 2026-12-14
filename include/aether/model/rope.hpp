#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/model/config.hpp"

namespace aether {

// Returns the number of head dimensions rotated by RoPE (rope_dim when set, else head_dim).
inline int32_t effective_rope_dim(const ModelConfig& cfg) {
  return (cfg.rope_dim > 0 && cfg.rope_dim < cfg.head_dim) ? cfg.rope_dim : cfg.head_dim;
}

// Computes per-pair inverse RoPE frequencies (length effective_rope_dim(cfg) / 2) in double precision,
// supporting default, linear, YaRN, Llama3, and GGUF rope_freqs.weight scaling.
std::vector<double> compute_rope_inv_freq(const ModelConfig& cfg);

// Computes the RoPE attention/magnitude scaling factor (mscale) applied to cos and sin.
double rope_mscale(const ModelConfig& cfg);

// Builds a [max_pos, effective_rope_dim(cfg)] row-major table of interleaved [cos_0, sin_0, ...]
// floats pre-multiplied by rope_mscale(cfg).
std::vector<float> build_rope_cos_sin_table(const ModelConfig& cfg, int32_t max_pos);

// Builds a single [effective_rope_dim(cfg)] interleaved [cos_0, sin_0, ...] M-RoPE row for (T, H, W).
void build_mrope_cos_sin_row(const ModelConfig& cfg, const std::vector<double>& inv_freq,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w,
                             std::span<float> out_cs_row);

// Applies partial NeoX split-half RoPE to dims [0 .. rotary_dim) of each head in vec.
Status apply_partial_rope_inplace_cs(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                     int32_t rotary_dim, std::span<const float> cs_row);

}  // namespace aether
