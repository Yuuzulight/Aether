#include "aether/model/hybrid_model.hpp"

#include <algorithm>
#include <cmath>

namespace aether {

HybridModelConfig HybridModelConfig::qwen4_35b_a3b_spec() {
  HybridModelConfig cfg;
  cfg.base.model_type = "qwen4_moe";
  cfg.base.architectures = {"Qwen4MoeForConditionalGeneration"};
  cfg.base.vocab_size = 248320;
  cfg.base.hidden_size = 2048;
  cfg.base.intermediate_size = 512;
  cfg.base.num_hidden_layers = 40;
  cfg.base.num_attention_heads = 16;
  cfg.base.num_key_value_heads = 4;
  cfg.base.head_dim = 128;
  cfg.base.rms_norm_eps = 1e-6;
  cfg.base.rope_theta = 1000000.0;
  cfg.base.max_position_embeddings = 1048576;

  cfg.moe.num_routed_experts = 256;
  cfg.moe.num_experts_per_tok = 8;
  cfg.moe.moe_intermediate_size = 512;
  cfg.moe.has_shared_expert = true;
  cfg.moe.shared_intermediate_size = 512;
  cfg.moe.norm_topk_prob = true;

  cfg.ple_dim = 256;

  cfg.layers.resize(40);
  for (int32_t l = 0; l < 40; ++l) {
    // 10 repetitions of [3 x Gated DeltaNet + 1 x Qwen Sparse Attention]
    const bool is_qsa = ((l + 1) % 4 == 0);
    cfg.layers[static_cast<size_t>(l)] = HybridLayerSpec{
        is_qsa ? LayerAttentionKind::QwenSparseAttention : LayerAttentionKind::GatedDeltaNet,
        LayerFfnKind::RoutedMoe,
        true,
    };
  }
  return cfg;
}

HybridTransformerModel::HybridTransformerModel(HybridModelConfig cfg, TensorView embed_tokens,
                                               TensorView final_norm, TensorView lm_head,
                                               std::vector<HybridLayerWeights> layers)
    : cfg_(std::move(cfg)),
      embed_tokens_(std::move(embed_tokens)),
      final_norm_(std::move(final_norm)),
      lm_head_(std::move(lm_head)),
      layers_(std::move(layers)) {}

Result<SequenceState> HybridTransformerModel::create_state(int32_t max_seq_len) const {
  if (max_seq_len <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be positive");
  }
  std::vector<std::unique_ptr<LayerState>> states;
  states.reserve(layers_.size());
  for (const auto& lw : layers_) {
    switch (lw.attn_kind) {
      case LayerAttentionKind::GqaSoftmax:
        states.push_back(std::make_unique<KvCacheLayerState>(
            max_seq_len, cfg_.base.num_key_value_heads, cfg_.base.head_dim));
        break;
      case LayerAttentionKind::GatedDeltaNet:
        states.push_back(std::make_unique<RecurrentDeltaLayerState>(
            cfg_.delta_num_heads, cfg_.delta_key_dim, cfg_.delta_val_dim));
        break;
      case LayerAttentionKind::QwenSparseAttention:
        states.push_back(std::make_unique<SparseIndexLayerState>(
            max_seq_len, cfg_.base.num_key_value_heads, cfg_.base.head_dim, cfg_.qsa_index_dim));
        break;
    }
  }
  return SequenceState::create_hybrid(max_seq_len, std::move(states));
}

Status HybridTransformerModel::forward_token(Backend& backend, int32_t token_id, int32_t pos,
                                             SequenceState& state, std::span<float> logits_out,
                                             ExpertScheduler* scheduler,
                                             const std::atomic<bool>* cancel_flag) const {
  if (pos < 0 || pos >= state.max_seq_len()) {
    return Status::err(ErrorCode::BoundsError, "HybridTransformerModel pos out of bounds");
  }
  if (static_cast<int32_t>(logits_out.size()) != cfg_.base.vocab_size) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch");
  }

  const size_t H = static_cast<size_t>(cfg_.base.hidden_size);
  std::vector<float> x(H), xb(H), attn_out(H), ffn_out(H);

  Status st = backend.embed_lookup(x, embed_tokens_, token_id);
  if (!st) return st;

  const size_t hd = static_cast<size_t>(cfg_.base.head_dim);
  const size_t q_dim = static_cast<size_t>(cfg_.base.num_attention_heads) * hd;
  const size_t kv_dim = static_cast<size_t>(cfg_.base.num_key_value_heads) * hd;
  const size_t inter = static_cast<size_t>(cfg_.base.intermediate_size);

  for (size_t l = 0; l < layers_.size(); ++l) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "Hybrid inference cancelled");
    }
    const auto& lw = layers_[l];
    st = backend.rms_norm(xb, x, lw.input_layernorm, cfg_.base.rms_norm_eps);
    if (!st) return st;

    if (lw.attn_kind == LayerAttentionKind::GqaSoftmax) {
      KvCacheLayerState* kv = state.kv_layer(l);
      if (!kv) return Status::err(ErrorCode::InternalError, "Missing KvCacheLayerState");
      std::vector<float> q(q_dim), k(kv_dim), v(kv_dim), a(q_dim);
      if (st) st = backend.matvec(q, lw.gqa.q_proj.view, xb);
      if (st) st = backend.matvec(k, lw.gqa.k_proj.view, xb);
      if (st) st = backend.matvec(v, lw.gqa.v_proj.view, xb);
      if (st) st = backend.rope_inplace(q, cfg_.base.num_attention_heads, cfg_.base.head_dim, pos, cfg_.base.rope_theta);
      if (st) st = backend.rope_inplace(k, cfg_.base.num_key_value_heads, cfg_.base.head_dim, pos, cfg_.base.rope_theta);
      if (!st) return st;
      std::copy(k.begin(), k.end(), kv->k_at(pos));
      std::copy(v.begin(), v.end(), kv->v_at(pos));
      st = backend.gqa_attention(a, q, kv->k_span(pos + 1), kv->v_span(pos + 1),
                                 cfg_.base.num_attention_heads, cfg_.base.num_key_value_heads,
                                 cfg_.base.head_dim, pos + 1);
      if (st) st = backend.matvec(attn_out, lw.gqa.o_proj.view, a);
    } else if (lw.attn_kind == LayerAttentionKind::GatedDeltaNet) {
      RecurrentDeltaLayerState* ds = state.delta_layer(l);
      if (!ds) return Status::err(ErrorCode::InternalError, "Missing RecurrentDeltaLayerState");
      st = GatedDeltaNetBlock::forward(backend, lw.delta_net, *ds, xb, attn_out, cfg_.base.rms_norm_eps);
    } else {
      SparseIndexLayerState* ss = state.sparse_layer(l);
      if (!ss) return Status::err(ErrorCode::InternalError, "Missing SparseIndexLayerState");
      st = QwenSparseAttentionBlock::forward(
          backend, lw.qsa, *ss, xb, attn_out, pos, cfg_.base.num_attention_heads,
          cfg_.base.num_key_value_heads, cfg_.base.head_dim, cfg_.qsa_top_k_tokens,
          cfg_.qsa_local_window, cfg_.base.rope_theta);
    }
    if (!st) return st;

    st = backend.add_inplace(x, attn_out);
    if (!st) return st;

    st = backend.rms_norm(xb, x, lw.post_attention_layernorm, cfg_.base.rms_norm_eps);
    if (!st) return st;

    if (lw.ffn_kind == LayerFfnKind::DenseSwiGlu) {
      std::vector<float> gate(inter), up(inter), swi(inter);
      st = backend.matvec(gate, lw.dense_ffn.gate_proj.view, xb);
      if (st) st = backend.matvec(up, lw.dense_ffn.up_proj.view, xb);
      if (st) st = backend.swiglu(swi, gate, up);
      if (st) st = backend.matvec(ffn_out, lw.dense_ffn.down_proj.view, swi);
    } else {
      st = MoeLayer::forward(backend, static_cast<int32_t>(l), cfg_.moe, lw.moe_ffn,
                             xb, ffn_out, scheduler);
    }
    if (!st) return st;
    st = backend.add_inplace(x, ffn_out);
    if (!st) return st;

    if (lw.ple) {
      st = PerLayerEmbeddingBlock::apply(backend, *lw.ple, token_id, x);
      if (!st) return st;
    }
  }

  st = backend.rms_norm(xb, x, final_norm_, cfg_.base.rms_norm_eps);
  if (st) st = backend.matvec(logits_out, lm_head_, xb);
  if (st) state.set_seq_len(pos + 1);
  return st;
}

}  // namespace aether
