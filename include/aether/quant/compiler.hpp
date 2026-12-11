#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/quant/formats.hpp"

namespace aether {

struct QuantCompileOptions {
  QuantFormat default_format = QuantFormat::AQ4_0;
  bool mixed_precision = false;
  uint64_t target_budget_bytes = 0;  // 0 = uniform default_format (with norms kept BF16/F32)
  float outlier_sigma = 0.0f;
};

struct QuantTensorSpec {
  std::string name;
  QuantFormat format = QuantFormat::None;
  int64_t rows = 0;
  int64_t cols = 0;
};

struct QuantManifest {
  int32_t version = 1;
  std::unordered_map<std::string, QuantTensorSpec> tensors;

  static Result<QuantManifest> load(const std::filesystem::path& path);
  Status save(const std::filesystem::path& path) const;
};

struct QuantCompileReport {
  uint64_t original_bytes = 0;
  uint64_t quantized_bytes = 0;
  double avg_bits_per_weight = 0.0;
  size_t quantized_tensor_count = 0;
  size_t unquantized_tensor_count = 0;
};

class QuantizationCompiler {
 public:
  static Result<QuantCompileReport> compile(const std::filesystem::path& src_model_dir,
                                            const std::filesystem::path& dst_model_dir,
                                            const QuantCompileOptions& opts);
};

}  // namespace aether
