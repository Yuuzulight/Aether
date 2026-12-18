#pragma once

#include "aether/model/output_lora.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/model/config.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/quant/compiler.hpp"

namespace aether {

class StandaloneEngramRuntime;

struct LayerStats {
  int32_t layer_index = 0;  // -1 = embedding, 0..N-1 = layers, N = final norm
  float l2_norm = 0.0f;
  float min_val = 0.0f;
  float max_val = 0.0f;
  float mean_val = 0.0f;
};

using LayerStatsCallback = std::function<void(const LayerStats&)>;

struct LinearWeight {
  TensorView view;
  QuantFormat qfmt = QuantFormat::None;
  int64_t rows = 0;
  int64_t cols = 0;
  uint32_t ggml_type = 0;
  bool is_gguf_quant = false;
};

struct AttentionBlockWeights {
  LinearWeight q_proj;
  LinearWeight k_proj;
  LinearWeight v_proj;
  LinearWeight o_proj;
  std::optional<TensorView> q_bias;
  std::optional<TensorView> k_bias;
  std::optional<TensorView> v_bias;
  std::optional<TensorView> o_bias;
  std::optional<TensorView> q_norm;  // Qwen3 per-head RMSNorm before RoPE
  std::optional<TensorView> k_norm;
};

struct FfnBlockWeights {
  LinearWeight gate_proj;
  LinearWeight up_proj;
  LinearWeight down_proj;
};

// Shared quantized/dense linear and embedding evaluation helpers for dense and hybrid models.
Status eval_linear_weight(Backend& backend, std::span<float> out, const LinearWeight& w,
                          std::span<const float> x);
Status eval_embed_weight(Backend& backend, std::span<float> out, const LinearWeight& emb,
                         int32_t token_id);
Result<LinearWeight> load_gguf_linear_2d(const GgufFile& gguf, const std::string& name,
                                         int64_t rows, int64_t cols);
Result<TensorView> load_gguf_required_1d(const GgufFile& gguf, const std::string& name, int64_t len);
Result<std::optional<TensorView>> load_gguf_optional_1d(const GgufFile& gguf,
                                                        const std::string& name, int64_t len);

struct TransformerLayerWeights {
  TensorView input_layernorm;
  AttentionBlockWeights attn;
  TensorView post_attention_layernorm;
  FfnBlockWeights ffn;
};

class DenseTransformerModel {
  friend class InferenceEngine;
  std::span<const OutputLora> adapters_;

 public:
  static Result<DenseTransformerModel> load(const ModelConfig& cfg, SafetensorsArchive& archive,
                                            const QuantManifest* quant_manifest = nullptr);
  static Result<DenseTransformerModel> load_from_gguf(const ModelConfig& cfg, const GgufFile& gguf);

  const ModelConfig& config() const { return cfg_; }

  Status forward_token(Backend& backend, int32_t token_id, int32_t pos, SequenceState& state,
                       std::span<float> logits_out,
                       const std::atomic<bool>* cancel_flag = nullptr,
                       const LayerStatsCallback& stats_cb = nullptr,
                       StandaloneEngramRuntime* engram = nullptr,
                       std::span<const int32_t> token_history = {}) const;

  Status forward_embedding(Backend& backend, std::span<const float> embedding, int32_t pos,
                           SequenceState& state, std::span<float> logits_out,
                           bool compute_logits = true,
                           const std::atomic<bool>* cancel_flag = nullptr,
                           const LayerStatsCallback& stats_cb = nullptr,
                           StandaloneEngramRuntime* engram = nullptr,
                           std::span<const int32_t> token_history = {}) const;

  Status forward_sequence(Backend& backend, std::span<const int32_t> tokens, SequenceState& state,
                          std::span<float> final_logits_out,
                          const std::atomic<bool>* cancel_flag = nullptr,
                          const LayerStatsCallback& stats_cb = nullptr,
                          StandaloneEngramRuntime* engram = nullptr) const;

 private:
  struct ScratchBuffers {
    std::vector<float> x;
    std::vector<float> xb;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attn_out;
    std::vector<float> proj_out;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> swiglu_out;
    std::vector<float> k_dequant;
    std::vector<float> v_dequant;
  };

  void ensure_scratch() const;
  Status forward_token_impl(Backend& backend, int32_t token_id, int32_t pos, SequenceState& state,
                            std::span<float> logits_out, bool compute_logits,
                            const std::atomic<bool>* cancel_flag,
                            const LayerStatsCallback& stats_cb,
                            StandaloneEngramRuntime* engram = nullptr,
                            std::span<const int32_t> token_history = {}) const;

  ModelConfig cfg_;
  LinearWeight embed_tokens_;
  TensorView final_norm_;
  LinearWeight lm_head_;
  std::vector<TransformerLayerWeights> layers_;
  mutable ScratchBuffers scratch_;
  mutable std::vector<float> rope_cs_table_;
};

}  // namespace aether
