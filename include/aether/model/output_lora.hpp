#pragma once

#include <filesystem>
#include <span>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/model/config.hpp"

namespace aether {

enum class Projection { Q, K, V, O, Gate, Up, Down, Output };

struct LoraPair {
  int layer;
  Projection target;
  uint32_t rank;
  float multiplier;
  std::vector<float> a, b;
};

// GGUF stores input-contiguous A and rank-contiguous B.
class OutputLora {
 public:
  Status load(const std::filesystem::path& path, const ModelConfig& cfg);
  void apply(std::span<const float> x, std::span<float> out,
             int layer = -1, Projection target = Projection::Output) const;
  std::span<const LoraPair> pairs() const { return pairs_; }
  float scale = 0;

 private:
  std::vector<LoraPair> pairs_;
};

}  // namespace aether
