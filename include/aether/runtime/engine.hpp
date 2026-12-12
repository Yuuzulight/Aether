#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/core/status.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/memory/memory_manager.hpp"
#include "aether/model/config.hpp"
#include "aether/model/sampler.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/model/transformer.hpp"
#include "aether/tokenizer/bpe_tokenizer.hpp"

namespace aether {

enum class DeviceSelection {
  Auto = 0,
  Cpu,
  Cuda,
  Metal,
  Hip,
  Vulkan,
};

struct EngineOptions {
  int32_t context_limit = 2048;
  size_t num_threads = 0;  // 0 = hardware concurrency
  DeviceSelection device = DeviceSelection::Auto;
  uint64_t vram_budget_bytes = 0;  // 0 = no explicit cap
};

struct GenerationResult {
  std::vector<int32_t> prompt_tokens;
  std::vector<int32_t> generated_tokens;
  std::string generated_text;
  std::string device_name;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;
  double prefill_tok_per_sec = 0.0;
  double decode_tok_per_sec = 0.0;
  ResidencyStats memory_stats;
};

class InferenceEngine {
 public:
  static Result<std::unique_ptr<InferenceEngine>> load(const std::filesystem::path& model_dir,
                                                       EngineOptions options = {});

  const ModelConfig& config() const { return config_; }
  bool has_tokenizer() const { return tokenizer_.has_value(); }
  const BpeTokenizer& tokenizer() const { return *tokenizer_; }
  const MemoryManager& memory_manager() const { return memory_manager_; }
  void set_tier_budget(TierBudget budget) {
    memory_manager_.set_budget(budget);
    options_.vram_budget_bytes = budget.vram_bytes;
  }
  const CpuBackend& backend() const { return *backend_; }
  bool using_cuda() const { return cuda_runner_ != nullptr; }
  std::string active_device_name() const;

  Result<std::vector<float>> forward(std::span<const int32_t> prompt_tokens,
                                     std::vector<LayerStats>* layer_stats_out = nullptr,
                                     const std::atomic<bool>* cancel_flag = nullptr);

  Result<GenerationResult> generate(
      std::span<const int32_t> prompt_tokens, int32_t max_new_tokens,
      SamplingParams sampling = {},
      const std::function<void(int32_t, std::string_view)>& on_token = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

 private:
  EngineOptions options_;
  ModelConfig config_;
  std::unique_ptr<SafetensorsArchive> archive_;
  std::unique_ptr<GgufFile> gguf_;
  std::optional<QuantManifest> quant_manifest_;
  std::unique_ptr<CpuBackend> backend_;
  std::unique_ptr<CudaBackend> cuda_backend_;
  std::unique_ptr<CudaModelRunner> cuda_runner_;
  DenseTransformerModel model_;
  std::optional<BpeTokenizer> tokenizer_;
  MemoryManager memory_manager_;
};

}  // namespace aether
