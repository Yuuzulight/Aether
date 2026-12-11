#pragma once

#include <cstdint>
#include <random>
#include <span>

#include "aether/core/status.hpp"

namespace aether {

struct SamplingParams {
  float temperature = 0.0f;  // <= 0.0 selects greedy argmax
  int32_t top_k = 40;
  float top_p = 0.9f;
  float min_p = 0.0f;
  float repeat_penalty = 1.0f;
  uint64_t seed = 42;
};

class Sampler {
 public:
  explicit Sampler(SamplingParams params = {});

  Result<int32_t> sample(std::span<const float> logits,
                         std::span<const int32_t> recent_tokens = {});

 private:
  SamplingParams params_;
  std::mt19937_64 rng_;
};

}  // namespace aether
