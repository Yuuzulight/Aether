#pragma once
#include <chrono>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "aether/runtime/prefix_cache.hpp"
#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/core/status.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/memory/engram.hpp"
#include "aether/memory/memory_manager.hpp"
#include "aether/model/config.hpp"
#include "aether/model/constraint.hpp"
#include "aether/model/hybrid_model.hpp"
#include "aether/model/sampler.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/model/speculative.hpp"
#include "aether/model/transformer.hpp"
#include "aether/scheduler/schedulers.hpp"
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
  uint64_t ram_budget_bytes = 0;
  uint64_t nvme_budget_bytes = 0;
  std::string scheduler_policy = "predictive";  // static | lru | lfu | cost_aware | predictive
  QuantFormat kv_quant = QuantFormat::None;     // None | AQ8_0 | AQ4_0
  bool enable_speculative = false;
  int32_t speculative_draft_tokens = 4;
  uint32_t speculative_expert_cap = 0;
  bool speculative_exact = false;
  bool prefetch_experts = false;
  bool enable_prefix_cache = true;
  std::filesystem::path engram_path;
  uint64_t engram_ram_budget_bytes = 0;
  uint64_t engram_vram_budget_bytes = 0;
  // Explicit CUDA-only half storage for comparison. None still defaults to F32.
  bool cuda_f16_kv = false;
};

struct MultimodalImageSpan {
  size_t token_offset = 0;
  int32_t num_tokens = 0;
  int32_t merged_h = 0;
  int32_t merged_w = 0;
  std::vector<float> embeddings;  // [num_tokens * hidden_size]
};

struct MultimodalInput {
  std::vector<int32_t> tokens;
  std::vector<MultimodalImageSpan> images;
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
  int32_t prefix_cache_hit_tokens = 0;
  ResidencyStats memory_stats;
  VerificationStats verification;
  uint64_t speculative_drafted = 0;
  uint64_t speculative_accepted = 0;
  SchedulerTelemetry scheduler_telemetry{};
  EngramStats engram_stats{};
  MoeStreamerStats moe_streamer_stats{};
};

class InferenceEngine {
 public:
  static Result<std::unique_ptr<InferenceEngine>> load(const std::filesystem::path& model_dir,
                                                       EngineOptions options = {});

  const EngineOptions& options() const { return options_; }
  const ModelConfig& config() const { return config_; }
  const std::string& chat_template_raw() const { return chat_template_raw_; }
  bool has_tokenizer() const { return tokenizer_.has_value(); }
  const BpeTokenizer& tokenizer() const { return *tokenizer_; }
  uint64_t cuda_kv_bytes() const { return cuda_runner_ ? cuda_runner_->kv_bytes() : 0; }
  const MemoryManager& memory_manager() const { return memory_manager_; }
  void set_tier_budget(TierBudget budget);
  Status attach_engram(const std::filesystem::path& path, uint64_t ram_budget_bytes = 0,
                       uint64_t vram_budget_bytes = 0);
  void detach_engram();
  bool has_engram() const { return engram_ != nullptr; }
  std::filesystem::path engram_path() const {
    return engram_ ? engram_->path() : std::filesystem::path{};
  }
  EngramStats engram_stats() const {
    return engram_ ? engram_->stats() : EngramStats{};
  }
  MoeStreamerStats moe_streamer_stats() const {
    return cuda_runner_ ? cuda_runner_->moe_streamer_stats() : MoeStreamerStats{};
  }
  const Backend& backend() const { return *backend_; }
  CudaModelRunner::DecodeStats decode_stats() const {
    return cuda_runner_ ? cuda_runner_->decode_stats() : CudaModelRunner::DecodeStats{};
  }
  bool using_cuda() const { return cuda_runner_ != nullptr; }
  Status register_loras(const std::vector<std::filesystem::path>& paths);
  std::span<const OutputLora> loras() const { return adapters_; }
  Status set_lora_scales(std::span<const float> scales);
  bool hybrid_mode() const { return hybrid_model_.has_value(); }
  SchedulerTelemetry scheduler_telemetry() const {
    return scheduler_ ? scheduler_->telemetry() : SchedulerTelemetry{};
  }
  CudaProjectionStats cuda_projection_stats() const {
    return cuda_backend_ ? cuda_backend_->projection_stats() : CudaProjectionStats{};
  }
  std::string active_device_name() const;

  Result<std::vector<float>> forward(std::span<const int32_t> prompt_tokens,
                                     std::vector<LayerStats>* layer_stats_out = nullptr,
                                     const std::atomic<bool>* cancel_flag = nullptr);

  Result<GenerationResult> generate(
      std::span<const int32_t> prompt_tokens, int32_t max_new_tokens,
      SamplingParams sampling = {},
      const std::function<void(int32_t, std::string_view)>& on_token = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr,
      TokenConstraint* constraint = nullptr, PromptCacheOptions cache = {},
      const bool* stop_requested = nullptr);

  Result<GenerationResult> generate_multimodal(
      const MultimodalInput& input, int32_t max_new_tokens,
      SamplingParams sampling = {},
      const std::function<void(int32_t, std::string_view)>& on_token = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr,
      TokenConstraint* constraint = nullptr);

 private:
  Result<GenerationResult> run_decode_loop(
      std::chrono::steady_clock::time_point t_start, GenerationResult res,
      std::vector<int32_t> history, std::vector<float> logits,
      int32_t max_new_tokens, int32_t mrope_delta, int32_t ctx_cap, bool use_cuda,
      SequenceState* active_cpu_state, SamplingParams sampling,
      const std::function<void(int32_t, std::string_view)>& on_token,
      const std::atomic<bool>* cancel_flag, TokenConstraint* constraint,
      const bool* stop_requested = nullptr);
  EngineOptions options_;
  std::vector<OutputLora> adapters_;
  ModelConfig config_;
  std::unique_ptr<SafetensorsArchive> archive_;
  std::unique_ptr<GgufFile> gguf_;
  std::optional<QuantManifest> quant_manifest_;
  std::unique_ptr<Backend> backend_;
  std::unique_ptr<CudaBackend> cuda_backend_;
  std::unique_ptr<CudaModelRunner> cuda_runner_;
  DenseTransformerModel model_;
  std::optional<HybridTransformerModel> hybrid_model_;
  std::unique_ptr<ExpertScheduler> scheduler_;
  std::optional<BpeTokenizer> tokenizer_;
  std::string chat_template_raw_;
  std::vector<int32_t> kv_tokens_;
  PrefixScope prefix_scope_;
  size_t logits_position_ = 0;
  std::vector<float> prefix_logits_;
  std::vector<RecurrentDeltaLayerState> hybrid_delta_;
  bool hybrid_cuda_ = false;
  std::unique_ptr<SequenceState> cpu_kv_state_;
  std::unique_ptr<StandaloneEngramRuntime> engram_;
  MemoryManager memory_manager_;
};

}  // namespace aether
