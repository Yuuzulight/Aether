#include "aether/model/hybrid_model.hpp"
#include "aether/memory/engram.hpp"
#include "aether/model/rope.hpp"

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
      embed_tokens_{embed_tokens, QuantFormat::None,
                    embed_tokens.shape.size() >= 2 ? embed_tokens.shape[0] : 0,
                    embed_tokens.shape.size() >= 2 ? embed_tokens.shape[1] : 0, 0, false},
      final_norm_(std::move(final_norm)),
      lm_head_{lm_head, QuantFormat::None,
               lm_head.shape.size() >= 2 ? lm_head.shape[0] : 0,
               lm_head.shape.size() >= 2 ? lm_head.shape[1] : 0, 0, false},
      layers_(std::move(layers)),
      rope_inv_freq_(compute_rope_inv_freq(cfg_.base)) {}

HybridTransformerModel::HybridTransformerModel(HybridModelConfig cfg, LinearWeight embed_tokens,
                                               TensorView final_norm, LinearWeight lm_head,
                                               std::vector<HybridLayerWeights> layers)
    : cfg_(std::move(cfg)),
      embed_tokens_(std::move(embed_tokens)),
      final_norm_(std::move(final_norm)),
      lm_head_(std::move(lm_head)),
      layers_(std::move(layers)),
      rope_inv_freq_(compute_rope_inv_freq(cfg_.base)) {}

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
            cfg_.delta_num_heads, cfg_.delta_key_dim, cfg_.delta_val_dim,
            cfg_.delta_conv_dim, cfg_.delta_conv_kernel));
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
                                             const std::atomic<bool>* cancel_flag,
                                             StandaloneEngramRuntime* engram,
                                             std::span<const int32_t> token_history) const {
  return forward_token_pos(backend, token_id, pos, pos, pos, pos, state, logits_out, true,
                           scheduler, cancel_flag, engram, token_history);
}

Status HybridTransformerModel::forward_token_pos(Backend& backend, int32_t token_id, int32_t kv_pos,
                                                 int32_t pos_t, int32_t pos_h, int32_t pos_w,
                                                 SequenceState& state, std::span<float> logits_out,
                                                 bool compute_logits, ExpertScheduler* scheduler,
                                                 const std::atomic<bool>* cancel_flag,
                                                 StandaloneEngramRuntime* engram,
                                                 std::span<const int32_t> token_history) const {
  std::vector<float> emb(static_cast<size_t>(cfg_.base.hidden_size));
  Status st = eval_embed_weight(backend, emb, embed_tokens_, token_id);
  if (!st) return st;
  int32_t single_tok[1] = {token_id};
  if (token_history.empty()) token_history = single_tok;
  return forward_embedding(backend, emb, kv_pos, pos_t, pos_h, pos_w, state, logits_out,
                           compute_logits, scheduler, cancel_flag, engram, token_history);
}

Status HybridTransformerModel::forward_embedding(Backend& backend,
                                                 std::span<const float> embedding, int32_t kv_pos,
                                                 int32_t pos_t, int32_t pos_h, int32_t pos_w,
                                                 SequenceState& state, std::span<float> logits_out,
                                                 bool compute_logits,
                                                 ExpertScheduler* scheduler,
                                                 const std::atomic<bool>* cancel_flag,
                                                 StandaloneEngramRuntime* engram,
                                                 std::span<const int32_t> token_history) const {
  if (kv_pos < 0 || kv_pos >= state.max_seq_len()) {
    return Status::err(ErrorCode::BoundsError, "HybridTransformerModel pos out of bounds");
  }
  if (static_cast<int32_t>(embedding.size()) != cfg_.base.hidden_size) {
    return Status::err(ErrorCode::BoundsError, "HybridTransformerModel embedding size mismatch");
  }
  if (compute_logits && static_cast<int32_t>(logits_out.size()) != cfg_.base.vocab_size) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch");
  }

  const size_t H = static_cast<size_t>(cfg_.base.hidden_size);
  std::vector<float> x(embedding.begin(), embedding.end()), xb(H), attn_out(H), ffn_out(H);

  const size_t hd = static_cast<size_t>(cfg_.base.head_dim);
  const size_t q_dim = static_cast<size_t>(cfg_.base.num_attention_heads) * hd;
  const size_t kv_dim = static_cast<size_t>(cfg_.base.num_key_value_heads) * hd;
  const size_t inter = static_cast<size_t>(cfg_.base.intermediate_size);
  const int32_t rdim = effective_rope_dim(cfg_.base);
  std::vector<float> cs_row(static_cast<size_t>(rdim));
  build_mrope_cos_sin_row(cfg_.base, rope_inv_freq_, pos_t, pos_h, pos_w, cs_row);
  Status st;
  if (engram) {
    st = engram->begin_step_prefetch(token_history);
    if (!st) return st;
  }

  for (size_t l = 0; l < layers_.size(); ++l) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "Hybrid inference cancelled");
    }
    if (engram && engram->has_layer(static_cast<int32_t>(l))) {
      st = engram->apply_layer_cpu(backend, static_cast<int32_t>(l), token_history, x);
      if (!st) return st;
    }
    const auto& lw = layers_[l];
    st = backend.rms_norm(xb, x, lw.input_layernorm, cfg_.base.rms_norm_eps);
    if (!st) return st;

    if (lw.attn_kind == LayerAttentionKind::GqaSoftmax) {
      KvCacheLayerState* kv = state.kv_layer(l);
      if (!kv) return Status::err(ErrorCode::InternalError, "Missing KvCacheLayerState");
      std::vector<float> q(q_dim), k(kv_dim), v(kv_dim), a(q_dim), gate;
      if (lw.is_qwen35_gated_attn) {
        std::vector<float> q_gate(q_dim * 2);
        st = eval_linear_weight(backend, q_gate, lw.gqa.q_proj, xb);
        if (st) for (const auto& adapter : adapters_) adapter.apply(xb, q_gate, static_cast<int>(l), Projection::Q);
        if (!st) return st;
        gate.resize(q_dim);
        for (int32_t h = 0; h < cfg_.base.num_attention_heads; ++h) {
          const size_t src = static_cast<size_t>(h) * 2u * hd;
          const size_t dst = static_cast<size_t>(h) * hd;
          std::copy_n(q_gate.data() + src, hd, q.data() + dst);
          std::copy_n(q_gate.data() + src + hd, hd, gate.data() + dst);
        }
      } else {
        st = eval_linear_weight(backend, q, lw.gqa.q_proj, xb);
        if (st) for (const auto& adapter : adapters_) adapter.apply(xb, q, static_cast<int>(l), Projection::Q);
      }
      if (st) st = eval_linear_weight(backend, k, lw.gqa.k_proj, xb);
      if (st) for (const auto& adapter : adapters_) adapter.apply(xb, k, static_cast<int>(l), Projection::K);
      if (st) st = eval_linear_weight(backend, v, lw.gqa.v_proj, xb);
      if (st) for (const auto& adapter : adapters_) adapter.apply(xb, v, static_cast<int>(l), Projection::V);
      if (st && lw.gqa.q_norm) {
        for (int32_t h = 0; h < cfg_.base.num_attention_heads; ++h) {
          std::span<float> qh(q.data() + static_cast<size_t>(h) * hd, hd);
          st = backend.rms_norm(qh, qh, *lw.gqa.q_norm, cfg_.base.rms_norm_eps);
          if (!st) break;
        }
      }
      if (st && lw.gqa.k_norm) {
        for (int32_t h = 0; h < cfg_.base.num_key_value_heads; ++h) {
          std::span<float> kh(k.data() + static_cast<size_t>(h) * hd, hd);
          st = backend.rms_norm(kh, kh, *lw.gqa.k_norm, cfg_.base.rms_norm_eps);
          if (!st) break;
        }
      }
      if (st) {
        st = apply_partial_rope_inplace_cs(q, cfg_.base.num_attention_heads, cfg_.base.head_dim,
                                           rdim, cs_row);
      }
      if (st) {
        st = apply_partial_rope_inplace_cs(k, cfg_.base.num_key_value_heads, cfg_.base.head_dim,
                                           rdim, cs_row);
      }
      if (!st) return st;
      std::copy(k.begin(), k.end(), kv->k_at(kv_pos));
      std::copy(v.begin(), v.end(), kv->v_at(kv_pos));
      st = backend.gqa_attention(a, q, kv->k_span(kv_pos + 1), kv->v_span(kv_pos + 1),
                                 cfg_.base.num_attention_heads, cfg_.base.num_key_value_heads,
                                 cfg_.base.head_dim, kv_pos + 1);
      if (st && lw.is_qwen35_gated_attn) {
        for (size_t i = 0; i < q_dim; ++i) {
          a[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
        }
      }
      if (st) st = eval_linear_weight(backend, attn_out, lw.gqa.o_proj, a);
      if (st) for (const auto& adapter : adapters_) adapter.apply(a, attn_out, static_cast<int>(l), Projection::O);
    } else if (lw.attn_kind == LayerAttentionKind::GatedDeltaNet) {
      RecurrentDeltaLayerState* ds = state.delta_layer(l);
      if (!ds) return Status::err(ErrorCode::InternalError, "Missing RecurrentDeltaLayerState");
      if (lw.qwen35_delta) {
        st = Qwen35DeltaNetBlock::forward(backend, *lw.qwen35_delta, *ds, xb, attn_out,
                                          cfg_.base.rms_norm_eps, adapters_, static_cast<int>(l));
      } else {
        st = GatedDeltaNetBlock::forward(backend, lw.delta_net, *ds, xb, attn_out,
                                         cfg_.base.rms_norm_eps);
      }
    } else {
      SparseIndexLayerState* ss = state.sparse_layer(l);
      if (!ss) return Status::err(ErrorCode::InternalError, "Missing SparseIndexLayerState");
      st = QwenSparseAttentionBlock::forward(
          backend, lw.qsa, *ss, xb, attn_out, kv_pos, cfg_.base.num_attention_heads,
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
      st = eval_linear_weight(backend, gate, lw.dense_ffn.gate_proj, xb);
      if (st) for (const auto& adapter : adapters_) adapter.apply(xb, gate, static_cast<int>(l), Projection::Gate);
      if (st) st = eval_linear_weight(backend, up, lw.dense_ffn.up_proj, xb);
      if (st) for (const auto& adapter : adapters_) adapter.apply(xb, up, static_cast<int>(l), Projection::Up);
      if (st) st = backend.swiglu(swi, gate, up);
      if (st) st = eval_linear_weight(backend, ffn_out, lw.dense_ffn.down_proj, swi);
      if (st) for (const auto& adapter : adapters_) adapter.apply(swi, ffn_out, static_cast<int>(l), Projection::Down);
    } else {
      st = MoeLayer::forward(backend, static_cast<int32_t>(l), cfg_.moe, lw.moe_ffn,
                             xb, ffn_out, scheduler, adapters_);
    }
    if (!st) return st;
    st = backend.add_inplace(x, ffn_out);
    if (!st) return st;
  }

  if (compute_logits) {
    st = backend.rms_norm(xb, x, final_norm_, cfg_.base.rms_norm_eps);
    if (st) st = eval_linear_weight(backend, logits_out, lm_head_, xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(xb, logits_out);
  }
  if (st) state.set_seq_len(kv_pos + 1);
  return st;
}

Status HybridTransformerModel::forward_sequence(Backend& backend, std::span<const int32_t> tokens,
                                                SequenceState& state,
                                                std::span<float> final_logits_out,
                                                ExpertScheduler* scheduler,
                                                const std::atomic<bool>* cancel_flag,
                                                StandaloneEngramRuntime* engram) const {
  if (tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "Hybrid forward_sequence requires tokens");
  }
  const int32_t base_pos = state.seq_len();
  std::vector<float> emb(static_cast<size_t>(cfg_.base.hidden_size));
  for (size_t i = 0; i < tokens.size(); ++i) {
    const int32_t p = base_pos + static_cast<int32_t>(i);
    const bool is_last = (i + 1 == tokens.size());
    Status st = eval_embed_weight(backend, emb, embed_tokens_, tokens[i]);
    if (!st) return st;
    st = forward_embedding(backend, emb, p, p, p, p, state, final_logits_out, is_last,
                           scheduler, cancel_flag, engram, tokens.subspan(0, i + 1));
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
    for (bool query : {true, false}) {
      const auto name = p + (query ? "self_attn.q_norm.weight" : "self_attn.k_norm.weight");
      if (!archive.contains(name)) continue;
      auto norm = archive.tensor(name);
      if (!norm) return norm.status();
      (query ? lw.gqa.q_norm : lw.gqa.k_norm) = norm.value();
    }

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
          hcfg.moe.has_shared_expert = true;
          hcfg.moe.shared_intermediate_size = static_cast<int32_t>(sg.value().shape[0]);
          lw.moe_ffn.has_shared_expert = true;
          lw.moe_ffn.shared_expert = ExpertWeights{sg.value(), su.value(), sd.value()};
          if (archive.contains(p + "mlp.shared_expert_gate.weight")) {
            auto scalar = archive.tensor(p + "mlp.shared_expert_gate.weight");
            if (!scalar) return scalar.status();
            lw.moe_ffn.shared_expert_gate = scalar.value();
            lw.moe_ffn.has_shared_expert_gate = true;
          }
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

Result<HybridTransformerModel> HybridTransformerModel::load_qwen35_gguf(const ModelConfig& cfg,
                                                                        const GgufFile& gguf) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;

  auto emb_res = load_gguf_linear_2d(gguf, "token_embd.weight", cfg.vocab_size, cfg.hidden_size);
  if (!emb_res) return emb_res.status();
  auto fn_res = load_gguf_required_1d(gguf, "output_norm.weight", cfg.hidden_size);
  if (!fn_res) return fn_res.status();

  LinearWeight head;
  if (gguf.find_tensor("output.weight")) {
    auto hr = load_gguf_linear_2d(gguf, "output.weight", cfg.vocab_size, cfg.hidden_size);
    if (!hr) return hr.status();
    head = hr.value();
  } else if (cfg.tie_word_embeddings) {
    head = emb_res.value();
  } else {
    return Status::err(ErrorCode::BoundsError, "GGUF output.weight missing for untied qwen35 model");
  }

  const int32_t kh = cfg.ssm_group_count > 0 ? cfg.ssm_group_count : cfg.num_attention_heads;
  const int32_t vh = cfg.ssm_time_step_rank > 0 ? cfg.ssm_time_step_rank : kh;
  const int32_t dk = cfg.ssm_state_size > 0 ? cfg.ssm_state_size : 128;
  const int32_t inner = cfg.ssm_inner_size > 0 ? cfg.ssm_inner_size : (vh * dk);
  const int32_t dv = (vh > 0) ? (inner / vh) : dk;
  const int32_t conv_k = cfg.ssm_conv_kernel > 0 ? cfg.ssm_conv_kernel : 4;
  const int32_t key_dim = kh * dk;
  const int32_t conv_dim = 2 * key_dim + inner;

  if (kh <= 0 || vh <= 0 || dk <= 0 || dv <= 0 || (vh % kh) != 0 || (vh * dv) != inner) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid qwen35 SSM geometry in GGUF");
  }

  HybridModelConfig hcfg;
  hcfg.base = cfg;
  hcfg.delta_num_heads = vh;
  hcfg.delta_num_k_heads = kh;
  hcfg.delta_key_dim = dk;
  hcfg.delta_val_dim = dv;
  hcfg.delta_conv_kernel = conv_k;
  hcfg.delta_conv_dim = conv_dim;

  const int64_t q_dim = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;

  std::vector<HybridLayerWeights> layers;
  layers.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  hcfg.layers.reserve(static_cast<size_t>(cfg.num_hidden_layers));

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    HybridLayerWeights lw;

    auto in_ln = load_gguf_required_1d(gguf, p + "attn_norm.weight", cfg.hidden_size);
    if (!in_ln) return in_ln.status();
    lw.input_layernorm = in_ln.value();

    const std::string post_name =
        gguf.find_tensor(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight")
                                                           : (p + "ffn_norm.weight");
    auto post_ln = load_gguf_required_1d(gguf, post_name, cfg.hidden_size);
    if (!post_ln) return post_ln.status();
    lw.post_attention_layernorm = post_ln.value();

    if (gguf.find_tensor(p + "attn_qkv.weight") != nullptr) {
      lw.attn_kind = LayerAttentionKind::GatedDeltaNet;
      Qwen35DeltaNetWeights dw;
      dw.num_k_heads = kh;
      dw.num_v_heads = vh;
      dw.head_k_dim = dk;
      dw.head_v_dim = dv;
      dw.conv_kernel = conv_k;

      auto qkv_w = load_gguf_linear_2d(gguf, p + "attn_qkv.weight", conv_dim, cfg.hidden_size);
      auto z_w = load_gguf_linear_2d(gguf, p + "attn_gate.weight", inner, cfg.hidden_size);
      const auto ba = p + "ssm_ba.weight";
      if (gguf.find_tensor(ba)) {
        auto rows = split_ssm_ba(gguf, ba, kh, vh, cfg.hidden_size);
        if (!rows) return rows.status();
        dw.fused_rows = std::make_shared<std::vector<std::byte>>(std::move(rows.value()));
        auto w = load_gguf_linear_2d(gguf, ba, 2LL * vh, cfg.hidden_size);
        if (!w) return w.status();
        auto& beta = dw.beta_proj;
        beta = w.value();
        beta.rows = beta.view.shape[0] = vh;
        beta.view.byte_size /= 2;
        beta.view.data = dw.fused_rows->data();
        dw.alpha_proj = beta;
        dw.alpha_proj.view.data = dw.fused_rows->data() + beta.view.byte_size;
      } else {
        auto a = load_gguf_linear_2d(gguf, p + "ssm_alpha.weight", vh, cfg.hidden_size);
        auto b = load_gguf_linear_2d(gguf, p + "ssm_beta.weight", vh, cfg.hidden_size);
        if (!a) return a.status();
        if (!b) return b.status();
        dw.alpha_proj = a.value();
        dw.beta_proj = b.value();
      }
      auto out_w = load_gguf_linear_2d(gguf, p + "ssm_out.weight", cfg.hidden_size, inner);
      auto conv_w = gguf.tensor_view(p + "ssm_conv1d.weight");
      auto ssm_a = load_gguf_required_1d(gguf, p + "ssm_a", vh);
      auto dt_b = load_gguf_required_1d(gguf, p + "ssm_dt.bias", vh);
      auto sn = load_gguf_required_1d(gguf, p + "ssm_norm.weight", dv);
      if (!qkv_w) return qkv_w.status();
      if (!z_w) return z_w.status();
      if (!out_w) return out_w.status();
      if (!conv_w) return conv_w.status();
      if (conv_w.value().shape.size() != 2 || conv_w.value().shape[0] != conv_dim ||
          conv_w.value().shape[1] != conv_k) {
        return Status::err(ErrorCode::BoundsError, "ssm_conv1d.weight shape mismatch in layer " + std::to_string(l));
      }
      if (!ssm_a) return ssm_a.status();
      if (!dt_b) return dt_b.status();
      if (!sn) return sn.status();
      dw.qkv_proj = qkv_w.value();
      dw.z_proj = z_w.value();
      dw.out_proj = out_w.value();
      dw.conv1d_weight = conv_w.value();
      dw.ssm_a = ssm_a.value();
      dw.dt_bias = dt_b.value();
      dw.out_norm = sn.value();
      lw.qwen35_delta = std::move(dw);
    } else {
      lw.attn_kind = LayerAttentionKind::GqaSoftmax;
      lw.is_qwen35_gated_attn = true;
      auto qp = load_gguf_linear_2d(gguf, p + "attn_q.weight", q_dim * 2, cfg.hidden_size);
      auto kp = load_gguf_linear_2d(gguf, p + "attn_k.weight", kv_dim, cfg.hidden_size);
      auto vp = load_gguf_linear_2d(gguf, p + "attn_v.weight", kv_dim, cfg.hidden_size);
      auto op = load_gguf_linear_2d(gguf, p + "attn_output.weight", cfg.hidden_size, q_dim);
      auto qn = load_gguf_optional_1d(gguf, p + "attn_q_norm.weight", cfg.head_dim);
      auto kn = load_gguf_optional_1d(gguf, p + "attn_k_norm.weight", cfg.head_dim);
      if (!qp) return qp.status();
      if (!kp) return kp.status();
      if (!vp) return vp.status();
      if (!op) return op.status();
      if (!qn) return qn.status();
      if (!kn) return kn.status();
      lw.gqa.q_proj = qp.value();
      lw.gqa.k_proj = kp.value();
      lw.gqa.v_proj = vp.value();
      lw.gqa.o_proj = op.value();
      lw.gqa.q_norm = qn.value();
      lw.gqa.k_norm = kn.value();
    }

    lw.ffn_kind = LayerFfnKind::DenseSwiGlu;
    auto gp = load_gguf_linear_2d(gguf, p + "ffn_gate.weight", cfg.intermediate_size, cfg.hidden_size);
    auto up = load_gguf_linear_2d(gguf, p + "ffn_up.weight", cfg.intermediate_size, cfg.hidden_size);
    auto dp = load_gguf_linear_2d(gguf, p + "ffn_down.weight", cfg.hidden_size, cfg.intermediate_size);
    if (!gp) return gp.status();
    if (!up) return up.status();
    if (!dp) return dp.status();
    lw.dense_ffn.gate_proj = gp.value();
    lw.dense_ffn.up_proj = up.value();
    lw.dense_ffn.down_proj = dp.value();

    hcfg.layers.push_back(HybridLayerSpec{lw.attn_kind, lw.ffn_kind, false});
    layers.push_back(std::move(lw));
  }

  return HybridTransformerModel(std::move(hcfg), emb_res.value(), fn_res.value(), head, std::move(layers));
}

}  // namespace aether
