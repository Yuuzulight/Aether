#pragma once

#include <atomic>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/model/config.hpp"
#include "aether/model/hybrid_attention.hpp"
#include "aether/model/moe.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/model/transformer.hpp"
#include "aether/scheduler/expert_scheduler.hpp"

namespace aether {

enum class LayerAttentionKind {
  GqaSoftmax = 0,
  GatedDeltaNet,
  QwenSparseAttention,
};

enum class LayerFfnKind {
  DenseSwiGlu = 0,
  RoutedMoe,
};

struct HybridLayerSpec {
  LayerAttentionKind attn_kind = LayerAttentionKind::GqaSoftmax;
  LayerFfnKind ffn_kind = LayerFfnKind::DenseSwiGlu;
  bool has_ple = false;
};

struct HybridModelConfig {
  ModelConfig base;
  std::vector<HybridLayerSpec> layers;
  MoeConfig moe;
  // Gated DeltaNet geometry
  int32_t delta_num_heads = 8;
  int32_t delta_key_dim = 64;
  int32_t delta_val_dim = 64;
  // Qwen Sparse Attention (QSA) geometry
  int32_t qsa_index_dim = 32;
  int32_t qsa_top_k_tokens = 64;
  int32_t qsa_local_window = 32;
  // PLE geometry
  int32_t ple_dim = 0;

  // Returns verified Qwen4-35B-A3B architectural specification (40 layers: 10 x [3x DeltaNet + 1x QSA], 256 MoE).
  static HybridModelConfig qwen4_35b_a3b_spec();
};

struct HybridLayerWeights {
  TensorView input_layernorm;
  TensorView post_attention_layernorm;

  LayerAttentionKind attn_kind = LayerAttentionKind::GqaSoftmax;
  AttentionBlockWeights gqa;
  GatedDeltaNetWeights delta_net;
  QwenSparseAttentionWeights qsa;

  LayerFfnKind ffn_kind = LayerFfnKind::DenseSwiGlu;
  FfnBlockWeights dense_ffn;
  MoeLayerWeights moe_ffn;

  std::optional<PerLayerEmbeddingWeights> ple;
};

class HybridTransformerModel {
 public:
  HybridTransformerModel(HybridModelConfig cfg, TensorView embed_tokens, TensorView final_norm,
                         TensorView lm_head, std::vector<HybridLayerWeights> layers);

  static Result<HybridTransformerModel> load_moe(const ModelConfig& cfg,
                                                 SafetensorsArchive& archive);

  Result<SequenceState> create_state(int32_t max_seq_len) const;

  Status forward_token(Backend& backend, int32_t token_id, int32_t pos, SequenceState& state,
                       std::span<float> logits_out, ExpertScheduler* scheduler = nullptr,
                       const std::atomic<bool>* cancel_flag = nullptr) const;
  Status forward_sequence(Backend& backend, std::span<const int32_t> tokens, SequenceState& state,
                          std::span<float> final_logits_out, ExpertScheduler* scheduler = nullptr,
                          const std::atomic<bool>* cancel_flag = nullptr) const;

  const HybridModelConfig& config() const { return cfg_; }

 private:
  HybridModelConfig cfg_;
  TensorView embed_tokens_;
  TensorView final_norm_;
  TensorView lm_head_;
  std::vector<HybridLayerWeights> layers_;
};

}  // namespace aether
