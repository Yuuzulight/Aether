#include "aether/quant/trellis.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace aether {

Status fwht_inplace(std::span<float> vec) {
  const size_t n = vec.size();
  if (n == 0 || (n & (n - 1)) != 0) {
    return Status::err(ErrorCode::InvalidArgument, "FWHT requires power-of-two length");
  }
  for (size_t len = 1; len < n; len <<= 1) {
    for (size_t i = 0; i < n; i += (len << 1)) {
      for (size_t j = 0; j < len; ++j) {
        const float u = vec[i + j];
        const float v = vec[i + j + len];
        vec[i + j] = u + v;
        vec[i + j + len] = u - v;
      }
    }
  }
  const float norm = 1.0f / std::sqrt(static_cast<float>(n));
  for (float& x : vec) x *= norm;
  return Status::ok();
}

Result<TrellisResult> trellis_quantize_2bit(std::span<const float> vec, bool use_fwht) {
  if (vec.empty()) return Status::err(ErrorCode::InvalidArgument, "Empty vector for trellis");

  std::vector<float> work(vec.begin(), vec.end());
  if (use_fwht && (work.size() & (work.size() - 1)) == 0) {
    Status st = fwht_inplace(work);
    if (!st) return st;
  }

  // Compute Gaussian optimal 2-bit scale
  double sq = 0.0;
  for (float v : work) sq += static_cast<double>(v) * static_cast<double>(v);
  const float rms = static_cast<float>(std::sqrt(sq / static_cast<double>(work.size())));
  const float scale = rms > 0.0f ? rms : 1.0f;

  // 4-state shift-register trellis with 4 transitions per state (2 bits/step) -> 16 codewords
  // mapped onto Gaussian quantiles / symmetric reconstruction levels [-1.51, -0.45, +0.45, +1.51]
  // with slight state-dependent perturbation to break grid alignment.
  static constexpr int kStates = 4;
  static constexpr float kLevels[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
  auto codeword = [&](int state, int sym) -> float {
    const float base = kLevels[sym] * scale;
    const float jitter = (static_cast<float>(state) - 1.5f) * 0.04f * scale;
    return base + jitter;
  };

  const size_t n = work.size();
  std::vector<double> cost(kStates, 0.0), next_cost(kStates);
  std::vector<int> back_state(n * kStates, 0);
  std::vector<uint8_t> back_sym(n * kStates, 0);

  for (size_t t = 0; t < n; ++t) {
    std::fill(next_cost.begin(), next_cost.end(), std::numeric_limits<double>::infinity());
    for (int s = 0; s < kStates; ++s) {
      for (int sym = 0; sym < 4; ++sym) {
        const int ns = ((s << 1) ^ sym) & (kStates - 1);
        const double diff = static_cast<double>(work[t]) - static_cast<double>(codeword(s, sym));
        const double cand = cost[s] + diff * diff;
        if (cand < next_cost[ns]) {
          next_cost[ns] = cand;
          back_state[t * kStates + ns] = s;
          back_sym[t * kStates + ns] = static_cast<uint8_t>(sym);
        }
      }
    }
    cost.swap(next_cost);
  }

  int best_s = static_cast<int>(
      std::distance(cost.begin(), std::min_element(cost.begin(), cost.end())));
  std::vector<uint8_t> syms(n);
  std::vector<int> states(n);
  for (size_t t = n; t-- > 0;) {
    const int prev_s = back_state[t * kStates + best_s];
    syms[t] = back_sym[t * kStates + best_s];
    states[t] = prev_s;
    best_s = prev_s;
  }

  TrellisResult res;
  res.initial_state = static_cast<uint8_t>(states.front());
  res.scale = scale;
  res.path_bits = std::move(syms);
  res.reconstructed.resize(n);
  for (size_t t = 0; t < n; ++t) {
    res.reconstructed[t] = codeword(states[t], res.path_bits[t]);
  }
  if (use_fwht && (n & (n - 1)) == 0) {
    // FWHT is self-inverse (symmetric orthogonal)!
    (void)fwht_inplace(res.reconstructed);
  }

  double err_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(vec[i]) - static_cast<double>(res.reconstructed[i]);
    err_sq += d * d;
  }
  res.mse = err_sq / static_cast<double>(n);
  return res;
}

Status pack_fwht256(std::span<const float> input, std::span<std::byte> block) {
  if (input.empty() || input.size() > 256 || block.size() != kTrellisBlockBytes)
    return Status::err(ErrorCode::InvalidArgument, "Invalid FWHT-256 block");
  float padded[256]{};
  std::copy(input.begin(), input.end(), padded);
  auto result = trellis_quantize_2bit(padded);
  if (!result) return result.status();
  const auto& q = result.value();
  std::fill(block.begin(), block.end(), std::byte{});
  const auto bits = std::bit_cast<uint32_t>(q.scale);
  for (int i = 0; i < 4; ++i) block[i] = std::byte(bits >> (8 * i));
  block[4] = std::byte(q.initial_state);
  for (size_t i = 0; i < 256; ++i)
    block[8 + i / 4] |= std::byte(q.path_bits[i] << (2 * (i % 4)));
  return Status::ok();
}

}  // namespace aether
