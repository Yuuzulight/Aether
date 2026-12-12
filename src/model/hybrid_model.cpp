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

Status HybridTransformerModel::forward_sequence(Backend& backend, std::span<const int32_t> tokens,
                                                SequenceState& state,
                                                std::span<float> final_logits_out,
                                                ExpertScheduler* scheduler,
                                                const std::atomic<bool>* cancel_flag) const {
  if (tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "Hybrid forward_sequence requires tokens");
  }
  const int32_t base_pos = state.seq_len();
  for (size_t i = 0; i < tokens.size(); ++i) {
    Status st = forward_token(backend, tokens[i], base_pos + static_cast<int32_t>(i), state,
                              final_logits_out, scheduler, cancel_flag);
    if (!st) return st;
  }
  return Status::ok();
}

Result<HybridTransformerModel> HybridTransformerModel::load_moe(const ModelConfig& cfg,
                                                                SafetensorsArchive& archive) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;
  if (!cfg.is_moe()) {
    return Status::err(ErrorCode::InvalidArgument, "ModelConfig is not an MoE model");
  }

  auto emb = archive.tensor("model.embed_tokens.weight");
  if (!emb) return emb.status();
  auto fn = archive.tensor("model.norm.weight");
  if (!fn) return fn.status();
  TensorView head;
  if (archive.contains("lm_head.weight")) {
    auto hv = archive.tensor("lm_head.weight");
    if (!hv) return hv.status();
    head = hv.value();
  } else if (cfg.tie_word_embeddings) {
    head = emb.value();
  } else {
    return Status::err(ErrorCode::BoundsError, "MoE lm_head.weight missing and embeddings untied");
  }

  HybridModelConfig hcfg;
  hcfg.base = cfg;
  hcfg.moe.num_routed_experts = cfg.num_local_experts;
  hcfg.moe.num_experts_per_tok = std::max(1, cfg.num_experts_per_tok);
  hcfg.moe.moe_intermediate_size =
      cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size : cfg.intermediate_size;
  hcfg.moe.norm_topk_prob = true;

  std::vector<HybridLayerWeights> layers;
  layers.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    HybridLayerWeights lw;
    auto in_ln = archive.tensor(p + "input_layernorm.weight");
    if (!in_ln) return in_ln.status();
    lw.input_layernorm = in_ln.value();
    auto post_ln = archive.tensor(p + "post_attention_layernorm.weight");
    if (!post_ln) return post_ln.status();
    lw.post_attention_layernorm = post_ln.value();

    lw.attn_kind = LayerAttentionKind::GqaSoftmax;
    auto qp = archive.tensor(p + "self_attn.q_proj.weight");
    auto kp = archive.tensor(p + "self_attn.k_proj.weight");
    auto vp = archive.tensor(p + "self_attn.v_proj.weight");
    auto op = archive.tensor(p + "self_attn.o_proj.weight");
    if (!qp) return qp.status();
    if (!kp) return kp.status();
    if (!vp) return vp.status();
    if (!op) return op.status();
    lw.gqa.q_proj = LinearWeight{qp.value(), QuantFormat::None, qp.value().shape[0], qp.value().shape[1]};
    lw.gqa.k_proj = LinearWeight{kp.value(), QuantFormat::None, kp.value().shape[0], kp.value().shape[1]};
    lw.gqa.v_proj = LinearWeight{vp.value(), QuantFormat::None, vp.value().shape[0], vp.value().shape[1]};
    lw.gqa.o_proj = LinearWeight{op.value(), QuantFormat::None, op.value().shape[0], op.value().shape[1]};

    const std::string gate_name = p + "mlp.gate.weight";
    if (archive.contains(gate_name)) {
      lw.ffn_kind = LayerFfnKind::RoutedMoe;
      auto rg = archive.tensor(gate_name);
      if (!rg) return rg.status();
      lw.moe_ffn.router_gate = rg.value();
      lw.moe_ffn.experts.reserve(static_cast<size_t>(cfg.num_local_experts));
      for (int32_t e = 0; e < cfg.num_local_experts; ++e) {
        const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
        auto eg = archive.tensor(ep + "gate_proj.weight");
        auto eu = archive.tensor(ep + "up_proj.weight");
        auto ed = archive.tensor(ep + "down_proj.weight");
        if (!eg) return eg.status();
        if (!eu) return eu.status();
        if (!ed) return ed.status();
        lw.moe_ffn.experts.push_back(ExpertWeights{eg.value(), eu.value(), ed.value()});
      }
      if (archive.contains(p + "mlp.shared_expert.gate_proj.weight")) {
        auto sg = archive.tensor(p + "mlp.shared_expert.gate_proj.weight");
        auto su = archive.tensor(p + "mlp.shared_expert.up_proj.weight");
        auto sd = archive.tensor(p + "mlp.shared_expert.down_proj.weight");
        if (sg && su && sd) {
          lw.moe_ffn.has_shared_expert = true;
          lw.moe_ffn.shared_expert = ExpertWeights{sg.value(), su.value(), sd.value()};
        }
      }
    } else {
      lw.ffn_kind = LayerFfnKind::DenseSwiGlu;
      auto gp = archive.tensor(p + "mlp.gate_proj.weight");
      auto up = archive.tensor(p + "mlp.up_proj.weight");
      auto dp = archive.tensor(p + "mlp.down_proj.weight");
      if (!gp) return gp.status();
      if (!up) return up.status();
      if (!dp) return dp.status();
      lw.dense_ffn.gate_proj = LinearWeight{gp.value(), QuantFormat::None, gp.value().shape[0], gp.value().shape[1]};
      lw.dense_ffn.up_proj = LinearWeight{up.value(), QuantFormat::None, up.value().shape[0], up.value().shape[1]};
      lw.dense_ffn.down_proj = LinearWeight{dp.value(), QuantFormat::None, dp.value().shape[0], dp.value().shape[1]};
    }
    hcfg.layers.push_back(HybridLayerSpec{lw.attn_kind, lw.ffn_kind, false});
    layers.push_back(std::move(lw));
  }
  return HybridTransformerModel(std::move(hcfg), emb.value(), fn.value(), head, std::move(layers));
}

}  // namespace aether
