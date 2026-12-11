#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <vector>

#include "aether/core/status.hpp"

namespace aether {

// Context-based N-gram drafter requiring zero extra weights or VRAM.
class NgramDrafter {
 public:
  NgramDrafter(int32_t min_n = 2, int32_t max_n = 4, int32_t max_draft = 4);

  std::vector<int32_t> draft(std::span<const int32_t> history) const;

 private:
  int32_t min_n_;
  int32_t max_n_;
  int32_t max_draft_;
};

// Lossless speculative verification (Leviathan et al.):
// Given target logits at draft steps + verification step and draft tokens,
// guarantees exact target distribution preservation (identical to greedy under temp <= 0).
class SpeculativeVerifier {
 public:
  struct Result {
    std::vector<int32_t> accepted_tokens;
    size_t draft_hits = 0;
  };

  static Result verify_greedy(std::span<const int32_t> draft_tokens,
                              std::span<const std::vector<float>> target_logits);

  static Result verify_stochastic(std::span<const int32_t> draft_tokens,
                                  std::span<const std::vector<float>> target_logits,
                                  std::span<const std::vector<float>> draft_probs,
                                  float temperature, std::mt19937_64& rng);
};

}  // namespace aether
