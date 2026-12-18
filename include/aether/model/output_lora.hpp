#pragma once

#include <filesystem>
#include <span>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/model/config.hpp"

namespace aether {

enum class Projection { Q, K, V, O, Gate, Up, Down, Output, Qkv, Z, Alpha, Beta, SsmOut,
                        SharedGate, SharedUp, SharedDown, SharedScalar };

struct LoraPair {
  int layer;
  Projection target;
  uint32_t rank;
  float multiplier;
  std::vector<float> a, b;
  bool matches_layer(bool delta, bool moe, size_t shared_width, bool scalar) const {
    switch (target) {
      case Projection::Q: case Projection::K: case Projection::V: case Projection::O:
        return !delta;
      case Projection::Gate: case Projection::Up: case Projection::Down:
        return !moe;
      case Projection::SharedGate: case Projection::SharedUp:
        return moe && shared_width && b.size() / rank == shared_width;
      case Projection::SharedDown:
        return moe && shared_width && a.size() / rank == shared_width;
      case Projection::SharedScalar: return moe && scalar;
      case Projection::Output: return true;
      default: return delta;
    }
  }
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
