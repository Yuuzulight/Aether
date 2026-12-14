#include "aether/model/rope.hpp"
#include "aether/backend/device.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

namespace aether {

namespace {

constexpr double kPi = 3.14159265358979323846;

double yarn_get_mscale(double scale, double mscale) {
  if (scale <= 1.0) return 1.0;
  return 0.1 * mscale * std::log(scale) + 1.0;
}

double find_correction_dim(double num_rotations, int32_t dim, double base, double max_pos) {
  return (static_cast<double>(dim) * std::log(max_pos / (num_rotations * 2.0 * kPi))) /
         (2.0 * std::log(base));
}

}  // namespace

double rope_mscale(const ModelConfig& cfg) {
  if (cfg.rope_attention_factor > 0.0) {
    return cfg.rope_attention_factor;
  }
  if (cfg.rope_scaling_type == "yarn") {
    const double factor = cfg.rope_scaling_factor;
    if (cfg.yarn_mscale > 0.0 && cfg.yarn_mscale_all_dim > 0.0) {
      return yarn_get_mscale(factor, cfg.yarn_mscale) /
             yarn_get_mscale(factor, cfg.yarn_mscale_all_dim);
    }
    if (cfg.yarn_mscale > 0.0) {
      return yarn_get_mscale(factor, cfg.yarn_mscale);
    }
    return yarn_get_mscale(factor, 1.0);
  }
  return 1.0;
}

std::vector<double> compute_rope_inv_freq(const ModelConfig& cfg) {
  const int32_t rdim = effective_rope_dim(cfg);
  const int32_t half = rdim / 2;
  if (half <= 0) return {};

  std::vector<double> base_inv(static_cast<size_t>(half));
  const double dim = static_cast<double>(rdim);
  for (int32_t i = 0; i < half; ++i) {
    base_inv[static_cast<size_t>(i)] =
        1.0 / std::pow(cfg.rope_theta, static_cast<double>(2 * i) / dim);
  }

  // GGUF rope_freqs.weight supplies exact per-pair frequency divisors directly.
  if (!cfg.rope_freq_factors.empty()) {
    for (int32_t i = 0; i < half; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const double f = (idx < cfg.rope_freq_factors.size() && cfg.rope_freq_factors[idx] != 0.0)
                           ? cfg.rope_freq_factors[idx]
                           : 1.0;
      base_inv[idx] /= f;
    }
    return base_inv;
  }

  const std::string_view type = cfg.rope_scaling_type;
  if (type.empty() || type == "default" || type == "none") {
    return base_inv;
  }

  const double factor = (cfg.rope_scaling_factor > 0.0) ? cfg.rope_scaling_factor : 1.0;

  if (type == "linear") {
    for (double& f : base_inv) {
      f /= factor;
    }
    return base_inv;
  }

  const double orig_max_pos = static_cast<double>(
      cfg.rope_original_max_pos > 0 ? cfg.rope_original_max_pos : cfg.max_position_embeddings);

  if (type == "yarn") {
    double low = find_correction_dim(cfg.yarn_beta_fast, rdim, cfg.rope_theta, orig_max_pos);
    double high = find_correction_dim(cfg.yarn_beta_slow, rdim, cfg.rope_theta, orig_max_pos);
    if (cfg.yarn_truncate) {
      low = std::floor(low);
      high = std::ceil(high);
    }
    low = std::max(low, 0.0);
    high = std::min(high, static_cast<double>(rdim - 1));
    if (std::abs(low - high) < 1e-12) {
      high += 0.001;
    }

    std::vector<double> out(static_cast<size_t>(half));
    for (int32_t i = 0; i < half; ++i) {
      const double extrap_inv = base_inv[static_cast<size_t>(i)];
      const double interp_inv = extrap_inv / factor;
      const double ramp = std::clamp((static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
      const double extrap_factor = 1.0 - ramp;
      out[static_cast<size_t>(i)] =
          interp_inv * (1.0 - extrap_factor) + extrap_inv * extrap_factor;
    }
    return out;
  }

  if (type == "llama3") {
    const double low_freq_factor = cfg.llama3_low_freq_factor;
    const double high_freq_factor = cfg.llama3_high_freq_factor;
    const double low_freq_wavelen = orig_max_pos / low_freq_factor;
    const double high_freq_wavelen = orig_max_pos / high_freq_factor;
    const double denom = high_freq_factor - low_freq_factor;

    std::vector<double> out(static_cast<size_t>(half));
    for (int32_t i = 0; i < half; ++i) {
      const double freq = base_inv[static_cast<size_t>(i)];
      const double wavelen = (2.0 * kPi) / freq;
      const double inv_freq_llama = (wavelen > low_freq_wavelen) ? (freq / factor) : freq;
      const bool is_medium = !(wavelen < high_freq_wavelen) && !(wavelen > low_freq_wavelen);
      if (is_medium && std::abs(denom) > 1e-12) {
        const double smooth = (orig_max_pos / wavelen - low_freq_factor) / denom;
        out[static_cast<size_t>(i)] =
            (1.0 - smooth) * (inv_freq_llama / factor) + smooth * inv_freq_llama;
      } else {
        out[static_cast<size_t>(i)] = inv_freq_llama;
      }
    }
    return out;
  }

  return base_inv;
}

std::vector<float> build_rope_cos_sin_table(const ModelConfig& cfg, int32_t max_pos) {
  const int32_t rdim = effective_rope_dim(cfg);
  if (max_pos <= 0 || rdim <= 0) return {};
  const int32_t half = rdim / 2;
  const std::vector<double> inv_freq = compute_rope_inv_freq(cfg);
  const double mscale = rope_mscale(cfg);

  std::vector<float> table(static_cast<size_t>(max_pos) * static_cast<size_t>(rdim));
  for (int32_t p = 0; p < max_pos; ++p) {
    float* row = table.data() + static_cast<size_t>(p) * static_cast<size_t>(rdim);
    const double dp = static_cast<double>(p);
    for (int32_t i = 0; i < half; ++i) {
      const double angle = dp * inv_freq[static_cast<size_t>(i)];
      row[2 * i + 0] = static_cast<float>(std::cos(angle) * mscale);
      row[2 * i + 1] = static_cast<float>(std::sin(angle) * mscale);
    }
  }
  return table;
}

void build_mrope_cos_sin_row(const ModelConfig& cfg, const std::vector<double>& inv_freq,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w,
                             std::span<float> out_cs_row) {
  const int32_t rdim = effective_rope_dim(cfg);
  const int32_t half = rdim / 2;
  if (half <= 0 || static_cast<int32_t>(out_cs_row.size()) < rdim ||
      static_cast<int32_t>(inv_freq.size()) < half) {
    return;
  }
  const int32_t sec_h = (cfg.mrope_section.size() >= 2 && cfg.mrope_section[1] > 0)
                            ? cfg.mrope_section[1]
                            : (rdim == 64 ? 11 : 0);
  const int32_t sec_w = (cfg.mrope_section.size() >= 3 && cfg.mrope_section[2] > 0)
                            ? cfg.mrope_section[2]
                            : (rdim == 64 ? 10 : 0);
  const double mscale = rope_mscale(cfg);
  for (int32_t i = 0; i < half; ++i) {
    int32_t p = pos_t;
    const int32_t mod = i % 3;
    if (mod == 1 && sec_h > 0 && i < sec_h * 3) {
      p = pos_h;
    } else if (mod == 2 && sec_w > 0 && i < sec_w * 3) {
      p = pos_w;
    }
    const double angle = static_cast<double>(p) * inv_freq[static_cast<size_t>(i)];
    out_cs_row[static_cast<size_t>(2 * i + 0)] = static_cast<float>(std::cos(angle) * mscale);
    out_cs_row[static_cast<size_t>(2 * i + 1)] = static_cast<float>(std::sin(angle) * mscale);
  }
}

Status apply_partial_rope_inplace_cs(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                     int32_t rotary_dim, std::span<const float> cs_row) {
  if (head_dim <= 0 || (head_dim % 2) != 0 || rotary_dim <= 0 || (rotary_dim % 2) != 0 ||
      rotary_dim > head_dim) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid head_dim/rotary_dim for partial RoPE");
  }
  const size_t needed = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
  if (vec.size() < needed) {
    return Status::err(ErrorCode::InvalidArgument, "apply_partial_rope_inplace_cs vector size mismatch");
  }
  if (cs_row.size() < static_cast<size_t>(rotary_dim)) {
    return Status::err(ErrorCode::InvalidArgument, "apply_partial_rope_inplace_cs cs_row size mismatch");
  }
  const int32_t half = rotary_dim / 2;
  for (int32_t h = 0; h < num_heads; ++h) {
    float* head = vec.data() + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    for (int32_t i = 0; i < half; ++i) {
      const float c = cs_row[static_cast<size_t>(2 * i + 0)];
      const float s = cs_row[static_cast<size_t>(2 * i + 1)];
      const float x0 = head[i];
      const float x1 = head[i + half];
      head[i] = x0 * c - x1 * s;
      head[i + half] = x1 * c + x0 * s;
    }
  }
  return Status::ok();
}

Status Backend::rope_inplace_cs(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                std::span<const float> cs_row) {
  if (head_dim <= 0 || head_dim % 2 != 0) {
    return Status::err(ErrorCode::InvalidArgument, "head_dim must be positive even");
  }
  const size_t needed = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
  if (vec.size() < needed) {
    return Status::err(ErrorCode::InvalidArgument, "rope_inplace_cs vector size mismatch");
  }
  if (cs_row.size() < static_cast<size_t>(head_dim)) {
    return Status::err(ErrorCode::InvalidArgument, "rope_inplace_cs cs_row size mismatch");
  }
  const int32_t half = head_dim / 2;
  for (int32_t h = 0; h < num_heads; ++h) {
    float* head = vec.data() + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    for (int32_t i = 0; i < half; ++i) {
      const float c = cs_row[static_cast<size_t>(2 * i + 0)];
      const float s = cs_row[static_cast<size_t>(2 * i + 1)];
      const float x0 = head[i];
      const float x1 = head[i + half];
      head[i] = x0 * c - x1 * s;
      head[i + half] = x1 * c + x0 * s;
    }
  }
  return Status::ok();
}

}  // namespace aether
