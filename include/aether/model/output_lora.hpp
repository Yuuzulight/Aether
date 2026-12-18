#pragma once

#include <filesystem>
#include <span>
#include <vector>

#include "aether/core/status.hpp"

namespace aether {

// GGUF output.weight.lora_a [hidden, rank] and lora_b [rank, vocab].
// Weights are decoded once at local registration. Selection never opens files.
class OutputLora {
 public:
  Status load(const std::filesystem::path& path, int hidden, int vocab);
  void apply(std::span<const float> hidden, std::span<float> logits) const;
  float scale = 0;

 private:
  size_t rank_ = 0;
  float multiplier_ = 1;
  std::vector<float> a_, b_;
};

}  // namespace aether
