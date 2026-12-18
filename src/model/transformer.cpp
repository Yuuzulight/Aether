#include "aether/model/transformer.hpp"
#include "aether/memory/engram.hpp"
#include "aether/model/rope.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "aether/backend/cpu_backend.hpp"

namespace aether {

namespace {

Status require_shape(const TensorView& tv, std::initializer_list<int64_t> expected,
                     const std::string& name) {
  if (tv.shape.size() != expected.size()) {
    return Status::err(ErrorCode::BoundsError, "Tensor rank mismatch for: " + name);
  }
  size_t i = 0;
  for (int64_t d : expected) {
    if (tv.shape[i++] != d) {
      return Status::err(ErrorCode::BoundsError, "Tensor shape mismatch for: " + name);
    }
  }
  return tv.validate();
}

Result<LinearWeight> load_linear_2d(SafetensorsArchive& archive, const std::string& name,
                                    int64_t rows, int64_t cols, const QuantManifest* qm) {
  auto tv = archive.tensor(name);
  if (!tv) return tv.status();
  if (qm) {
    const auto it = qm->tensors.find(name);
    if (it != qm->tensors.end()) {
      const auto& spec = it->second;
      if (spec.rows != rows || spec.cols != cols) {
        return Status::err(ErrorCode::BoundsError, "QuantManifest shape mismatch for: " + name);
      }
      auto rb_res = quant_row_bytes(spec.format, cols);
      if (!rb_res) return rb_res.status();
      const size_t expected_bytes = static_cast<size_t>(rows) * rb_res.value();
      if (tv.value().dtype != DType::U8 || tv.value().byte_size != expected_bytes) {
        return Status::err(ErrorCode::BoundsError, "Quantized payload size mismatch for: " + name);
      }
      return LinearWeight{tv.value(), spec.format, rows, cols, 0, false};
    }
  }
  Status st = require_shape(tv.value(), {rows, cols}, name);
  if (!st) return st;
  return LinearWeight{tv.value(), QuantFormat::None, rows, cols, 0, false};
}

Result<TensorView> load_required_1d(SafetensorsArchive& archive, const std::string& name,
                                    int64_t len) {
  auto tv = archive.tensor(name);
  if (!tv) return tv.status();
  Status st = require_shape(tv.value(), {len}, name);
  if (!st) return st;
  return tv.value();
}

Result<std::optional<TensorView>> load_optional_1d(SafetensorsArchive& archive,
                                                   const std::string& name, int64_t len) {
  if (!archive.contains(name)) return std::optional<TensorView>{std::nullopt};
  auto tv = archive.tensor(name);
  if (!tv) return tv.status();
  Status st = require_shape(tv.value(), {len}, name);
  if (!st) return st;
  return std::optional<TensorView>{tv.value()};
}

LayerStats compute_stats(int32_t layer_idx, std::span<const float> vec) {
  LayerStats stats;
  stats.layer_index = layer_idx;
  if (vec.empty()) return stats;
  double sum = 0.0;
  double sum_sq = 0.0;
  float min_v = std::numeric_limits<float>::infinity();
  float max_v = -std::numeric_limits<float>::infinity();
  for (float v : vec) {
    sum += static_cast<double>(v);
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
    if (v < min_v) min_v = v;
    if (v > max_v) max_v = v;
  }
  stats.l2_norm = static_cast<float>(std::sqrt(sum_sq));
  stats.min_val = min_v;
  stats.max_val = max_v;
  stats.mean_val = static_cast<float>(sum / static_cast<double>(vec.size()));
  return stats;
}

}  // namespace

Result<LinearWeight> load_gguf_linear_2d(const GgufFile& gguf, const std::string& name,
                                         int64_t rows, int64_t cols) {
  const GgufTensorInfo* info = gguf.find_tensor(name);
  if (!info) {
    return Status::err(ErrorCode::BoundsError, "Missing GGUF tensor: " + name);
  }
  if (info->dims.size() != 2 || info->dims[0] != cols || info->dims[1] != rows) {
    return Status::err(ErrorCode::BoundsError, "GGUF tensor shape mismatch for: " + name);
  }
  if (info->type == 0 || info->type == 1 || info->type == 30) {
    auto tv = gguf.tensor_view(name);
    if (!tv) return tv.status();
    return LinearWeight{tv.value(), QuantFormat::None, rows, cols, 0, false};
  }
  auto raw = gguf.tensor_bytes(name);
  if (!raw) return raw.status();
  TensorView raw_view{raw.value().data(), raw.value().size(), {rows, cols}, DType::U8};
  return LinearWeight{raw_view, QuantFormat::None, rows, cols, info->type, true};
}

Result<TensorView> load_gguf_required_1d(const GgufFile& gguf, const std::string& name, int64_t len) {
  auto tv = gguf.tensor_view(name);
  if (!tv) return tv.status();
  Status st = require_shape(tv.value(), {len}, name);
  if (!st) return st;
  return tv.value();
}

Result<std::optional<TensorView>> load_gguf_optional_1d(const GgufFile& gguf,
                                                        const std::string& name, int64_t len) {
  if (!gguf.find_tensor(name)) return std::optional<TensorView>{std::nullopt};
  auto tv = gguf.tensor_view(name);
  if (!tv) return tv.status();
  Status st = require_shape(tv.value(), {len}, name);
  if (!st) return st;
  return std::optional<TensorView>{tv.value()};
}

Status eval_linear_weight(Backend& backend, std::span<float> out, const LinearWeight& w,
                          std::span<const float> x) {
  if (w.qfmt == QuantFormat::None && !w.is_gguf_quant) {
    return backend.matvec(out, w.view, x);
  }
  ThreadPool* pool = nullptr;
  if (backend.device_type() == DeviceType::Cpu) {
    pool = &static_cast<CpuBackend&>(backend).thread_pool();
  }
  if (w.is_gguf_quant) {
    return matvec_gguf_cpu(out, std::span<const std::byte>(w.view.data, w.view.byte_size),
                           w.ggml_type, w.rows, w.cols, x, pool);
  }
  return matvec_quantized_cpu(out, std::span<const std::byte>(w.view.data, w.view.byte_size),
                              w.qfmt, w.rows, w.cols, x, nullptr, pool);
}

Status eval_embed_weight(Backend& backend, std::span<float> out, const LinearWeight& emb,
                         int32_t token_id) {
  if (emb.qfmt == QuantFormat::None && !emb.is_gguf_quant) {
    return backend.embed_lookup(out, emb.view, token_id);
  }
  if (token_id < 0 || token_id >= emb.rows) {
    return Status::err(ErrorCode::BoundsError, "Quantized embed token_id out of range");
  }
  if (emb.is_gguf_quant) {
    const size_t row_bytes = emb.view.byte_size / static_cast<size_t>(emb.rows);
    const size_t off = static_cast<size_t>(token_id) * row_bytes;
    return gguf_dequantize_row(emb.ggml_type,
                               std::span<const std::byte>(emb.view.data + off, row_bytes), out);
  }
  auto rb = quant_row_bytes(emb.qfmt, emb.cols);
  if (!rb) return rb.status();
  const size_t off = static_cast<size_t>(token_id) * rb.value();
  return dequantize_row(emb.qfmt, std::span<const std::byte>(emb.view.data + off, rb.value()), out);
}

namespace {
Status eval_linear(Backend& backend, std::span<float> out, const LinearWeight& w,
                   std::span<const float> x) {
  return eval_linear_weight(backend, out, w, x);
}
Status eval_embed(Backend& backend, std::span<float> out, const LinearWeight& emb,
                  int32_t token_id) {
  return eval_embed_weight(backend, out, emb, token_id);
}
}  // namespace

Result<DenseTransformerModel> DenseTransformerModel::load(const ModelConfig& cfg,
                                                          SafetensorsArchive& archive,
                                                          const QuantManifest* quant_manifest) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;

  DenseTransformerModel model;
  model.cfg_ = cfg;

  auto embed_res = load_linear_2d(archive, "model.embed_tokens.weight",
                                  cfg.vocab_size, cfg.hidden_size, quant_manifest);
  if (!embed_res) return embed_res.status();
  model.embed_tokens_ = embed_res.value();

  auto norm_res = load_required_1d(archive, "model.norm.weight", cfg.hidden_size);
  if (!norm_res) return norm_res.status();
  model.final_norm_ = norm_res.value();

  if (archive.contains("lm_head.weight")) {
    auto head_res = load_linear_2d(archive, "lm_head.weight", cfg.vocab_size, cfg.hidden_size,
                                   quant_manifest);
    if (!head_res) return head_res.status();
    model.lm_head_ = head_res.value();
  } else if (cfg.tie_word_embeddings) {
    model.lm_head_ = model.embed_tokens_;
  } else {
    return Status::err(ErrorCode::BoundsError,
                       "lm_head.weight missing and tie_word_embeddings is false");
  }

  const int64_t q_dim = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;

  model.layers_.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    TransformerLayerWeights lw;

    auto in_ln = load_required_1d(archive, p + "input_layernorm.weight", cfg.hidden_size);
    if (!in_ln) return in_ln.status();
    lw.input_layernorm = in_ln.value();

    auto qp = load_linear_2d(archive, p + "self_attn.q_proj.weight", q_dim, cfg.hidden_size, quant_manifest);
    if (!qp) return qp.status();
    lw.attn.q_proj = qp.value();

    auto kp = load_linear_2d(archive, p + "self_attn.k_proj.weight", kv_dim, cfg.hidden_size, quant_manifest);
    if (!kp) return kp.status();
    lw.attn.k_proj = kp.value();

    auto vp = load_linear_2d(archive, p + "self_attn.v_proj.weight", kv_dim, cfg.hidden_size, quant_manifest);
    if (!vp) return vp.status();
    lw.attn.v_proj = vp.value();

    auto op = load_linear_2d(archive, p + "self_attn.o_proj.weight", cfg.hidden_size, q_dim, quant_manifest);
    if (!op) return op.status();
    lw.attn.o_proj = op.value();

    auto qb = load_optional_1d(archive, p + "self_attn.q_proj.bias", q_dim);
    if (!qb) return qb.status();
    lw.attn.q_bias = qb.value();

    auto kb = load_optional_1d(archive, p + "self_attn.k_proj.bias", kv_dim);
    if (!kb) return kb.status();
    lw.attn.k_bias = kb.value();

    auto vb = load_optional_1d(archive, p + "self_attn.v_proj.bias", kv_dim);
    if (!vb) return vb.status();
    lw.attn.v_bias = vb.value();

    auto ob = load_optional_1d(archive, p + "self_attn.o_proj.bias", cfg.hidden_size);
    if (!ob) return ob.status();
    lw.attn.o_bias = ob.value();

    auto qn = load_optional_1d(archive, p + "self_attn.q_norm.weight", cfg.head_dim);
    if (!qn) return qn.status();
    lw.attn.q_norm = qn.value();

    auto kn = load_optional_1d(archive, p + "self_attn.k_norm.weight", cfg.head_dim);
    if (!kn) return kn.status();
    lw.attn.k_norm = kn.value();

    auto post_ln = load_required_1d(archive, p + "post_attention_layernorm.weight", cfg.hidden_size);
    if (!post_ln) return post_ln.status();
    lw.post_attention_layernorm = post_ln.value();

    auto gp = load_linear_2d(archive, p + "mlp.gate_proj.weight",
                             cfg.intermediate_size, cfg.hidden_size, quant_manifest);
    if (!gp) return gp.status();
    lw.ffn.gate_proj = gp.value();

    auto up = load_linear_2d(archive, p + "mlp.up_proj.weight",
                             cfg.intermediate_size, cfg.hidden_size, quant_manifest);
    if (!up) return up.status();
    lw.ffn.up_proj = up.value();

    auto dp = load_linear_2d(archive, p + "mlp.down_proj.weight",
                             cfg.hidden_size, cfg.intermediate_size, quant_manifest);
    if (!dp) return dp.status();
    lw.ffn.down_proj = dp.value();

    model.layers_.push_back(std::move(lw));
  }

  model.ensure_scratch();
  return model;
}

Result<DenseTransformerModel> DenseTransformerModel::load_from_gguf(const ModelConfig& cfg,
                                                                    const GgufFile& gguf) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;

  DenseTransformerModel model;
  model.cfg_ = cfg;

  auto embed_res = load_gguf_linear_2d(gguf, "token_embd.weight", cfg.vocab_size, cfg.hidden_size);
  if (!embed_res) return embed_res.status();
  model.embed_tokens_ = embed_res.value();

  auto norm_res = load_gguf_required_1d(gguf, "output_norm.weight", cfg.hidden_size);
  if (!norm_res) return norm_res.status();
  model.final_norm_ = norm_res.value();

  if (gguf.find_tensor("output.weight")) {
    auto head_res = load_gguf_linear_2d(gguf, "output.weight", cfg.vocab_size, cfg.hidden_size);
    if (!head_res) return head_res.status();
    model.lm_head_ = head_res.value();
  } else if (cfg.tie_word_embeddings) {
    model.lm_head_ = model.embed_tokens_;
  } else {
    return Status::err(ErrorCode::BoundsError, "GGUF missing output.weight for untied model");
  }

  const int64_t q_dim = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;
  const int64_t kv_dim = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;
  model.layers_.reserve(static_cast<size_t>(cfg.num_hidden_layers));

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    TransformerLayerWeights lw;

    auto in_ln = load_gguf_required_1d(gguf, p + "attn_norm.weight", cfg.hidden_size);
    if (!in_ln) return in_ln.status();
    lw.input_layernorm = in_ln.value();

    auto qp = load_gguf_linear_2d(gguf, p + "attn_q.weight", q_dim, cfg.hidden_size);
    if (!qp) return qp.status();
    lw.attn.q_proj = qp.value();

    auto kp = load_gguf_linear_2d(gguf, p + "attn_k.weight", kv_dim, cfg.hidden_size);
    if (!kp) return kp.status();
    lw.attn.k_proj = kp.value();

    auto vp = load_gguf_linear_2d(gguf, p + "attn_v.weight", kv_dim, cfg.hidden_size);
    if (!vp) return vp.status();
    lw.attn.v_proj = vp.value();

    auto op = load_gguf_linear_2d(gguf, p + "attn_output.weight", cfg.hidden_size, q_dim);
    if (!op) return op.status();
    lw.attn.o_proj = op.value();

    auto qb = load_gguf_optional_1d(gguf, p + "attn_q.bias", q_dim);
    if (!qb) return qb.status();
    lw.attn.q_bias = qb.value();

    auto kb = load_gguf_optional_1d(gguf, p + "attn_k.bias", kv_dim);
    if (!kb) return kb.status();
    lw.attn.k_bias = kb.value();

    auto vb = load_gguf_optional_1d(gguf, p + "attn_v.bias", kv_dim);
    if (!vb) return vb.status();
    lw.attn.v_bias = vb.value();

    auto ob = load_gguf_optional_1d(gguf, p + "attn_output.bias", cfg.hidden_size);
    if (!ob) return ob.status();
    lw.attn.o_bias = ob.value();

    auto qn = load_gguf_optional_1d(gguf, p + "attn_q_norm.weight", cfg.head_dim);
    if (!qn) return qn.status();
    lw.attn.q_norm = qn.value();

    auto kn = load_gguf_optional_1d(gguf, p + "attn_k_norm.weight", cfg.head_dim);
    if (!kn) return kn.status();
    lw.attn.k_norm = kn.value();

    auto post_ln = load_gguf_required_1d(gguf, p + "ffn_norm.weight", cfg.hidden_size);
    if (!post_ln) return post_ln.status();
    lw.post_attention_layernorm = post_ln.value();

    auto gp = load_gguf_linear_2d(gguf, p + "ffn_gate.weight", cfg.intermediate_size, cfg.hidden_size);
    if (!gp) return gp.status();
    lw.ffn.gate_proj = gp.value();

    auto up = load_gguf_linear_2d(gguf, p + "ffn_up.weight", cfg.intermediate_size, cfg.hidden_size);
    if (!up) return up.status();
    lw.ffn.up_proj = up.value();

    auto dp = load_gguf_linear_2d(gguf, p + "ffn_down.weight", cfg.hidden_size, cfg.intermediate_size);
    if (!dp) return dp.status();
    lw.ffn.down_proj = dp.value();

    model.layers_.push_back(std::move(lw));
  }

  model.ensure_scratch();
  return model;
}

void DenseTransformerModel::ensure_scratch() const {
  const size_t h = static_cast<size_t>(cfg_.hidden_size);
  const size_t q_dim = static_cast<size_t>(cfg_.num_attention_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t kv_dim = static_cast<size_t>(cfg_.num_key_value_heads) * static_cast<size_t>(cfg_.head_dim);
  const size_t inter = static_cast<size_t>(cfg_.intermediate_size);

  if (scratch_.x.size() != h) scratch_.x.resize(h);
  if (scratch_.xb.size() != h) scratch_.xb.resize(h);
  if (scratch_.q.size() != q_dim) scratch_.q.resize(q_dim);
  if (scratch_.k.size() != kv_dim) scratch_.k.resize(kv_dim);
  if (scratch_.v.size() != kv_dim) scratch_.v.resize(kv_dim);
  if (scratch_.attn_out.size() != q_dim) scratch_.attn_out.resize(q_dim);
  if (scratch_.proj_out.size() != h) scratch_.proj_out.resize(h);
  if (scratch_.gate.size() != inter) scratch_.gate.resize(inter);
  if (scratch_.up.size() != inter) scratch_.up.resize(inter);
  if (scratch_.swiglu_out.size() != inter) scratch_.swiglu_out.resize(inter);
}

Status DenseTransformerModel::forward_token(Backend& backend, int32_t token_id, int32_t pos,
                                            SequenceState& state, std::span<float> logits_out,
                                            const std::atomic<bool>* cancel_flag,
                                            const LayerStatsCallback& stats_cb,
                                            StandaloneEngramRuntime* engram,
                                            std::span<const int32_t> token_history) const {
  return forward_token_impl(backend, token_id, pos, state, logits_out, true, cancel_flag, stats_cb,
                            engram, token_history);
}

Status DenseTransformerModel::forward_embedding(Backend& backend,
                                                std::span<const float> embedding, int32_t pos,
                                                SequenceState& state, std::span<float> logits_out,
                                                bool compute_logits,
                                                const std::atomic<bool>* cancel_flag,
                                                const LayerStatsCallback& stats_cb,
                                                StandaloneEngramRuntime* engram,
                                                std::span<const int32_t> token_history) const {
  if (pos < 0 || pos >= state.max_seq_len()) {
    return Status::err(ErrorCode::BoundsError, "Sequence position exceeds allocated KV context limit");
  }
  if (static_cast<int32_t>(embedding.size()) != cfg_.hidden_size) {
    return Status::err(ErrorCode::BoundsError, "Embedding size mismatch with hidden_size");
  }
  if (compute_logits && static_cast<int32_t>(logits_out.size()) != cfg_.vocab_size) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch with vocab_size");
  }
  if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
    return Status::err(ErrorCode::Cancelled, "Inference cancelled");
  }

  ensure_scratch();
  std::copy(embedding.begin(), embedding.end(), scratch_.x.begin());
  if (stats_cb) stats_cb(compute_stats(-1, scratch_.x));

  const int32_t seq_len = pos + 1;
  const size_t hd = static_cast<size_t>(cfg_.head_dim);
  const int32_t rdim = effective_rope_dim(cfg_);
  Status st;
  if (engram) {
    st = engram->begin_step_prefetch(token_history);
    if (!st) return st;
  }

  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "Inference cancelled");
    }

    if (engram && engram->has_layer(l)) {
      st = engram->apply_layer_cpu(backend, l, token_history, scratch_.x);
      if (!st) return st;
    }

    const TransformerLayerWeights& lw = layers_[static_cast<size_t>(l)];
    KvCacheLayerState* kv = state.kv_layer(static_cast<size_t>(l));
    QuantizedKvCacheLayerState* qkv = state.quantized_kv_layer(static_cast<size_t>(l));
    if (!kv && !qkv) {
      return Status::err(ErrorCode::InternalError, "Expected KV layer state for dense layer");
    }

    st = backend.rms_norm(scratch_.xb, scratch_.x, lw.input_layernorm, cfg_.rms_norm_eps);
    if (!st) return st;

    st = eval_linear(backend, scratch_.q, lw.attn.q_proj, scratch_.xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.xb, scratch_.q, static_cast<int>(l), Projection::Q);
    if (!st) return st;
    st = eval_linear(backend, scratch_.k, lw.attn.k_proj, scratch_.xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.xb, scratch_.k, static_cast<int>(l), Projection::K);
    if (!st) return st;
    st = eval_linear(backend, scratch_.v, lw.attn.v_proj, scratch_.xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.xb, scratch_.v, static_cast<int>(l), Projection::V);
    if (!st) return st;

    if (lw.attn.q_bias) {
      st = backend.add_bias_inplace(scratch_.q, *lw.attn.q_bias);
      if (!st) return st;
    }
    if (lw.attn.k_bias) {
      st = backend.add_bias_inplace(scratch_.k, *lw.attn.k_bias);
      if (!st) return st;
    }
    if (lw.attn.v_bias) {
      st = backend.add_bias_inplace(scratch_.v, *lw.attn.v_bias);
      if (!st) return st;
    }

    if (lw.attn.q_norm) {
      for (int32_t h = 0; h < cfg_.num_attention_heads; ++h) {
        std::span<float> q_head(scratch_.q.data() + static_cast<size_t>(h) * hd, hd);
        st = backend.rms_norm(q_head, q_head, *lw.attn.q_norm, cfg_.rms_norm_eps);
        if (!st) return st;
      }
    }
    if (lw.attn.k_norm) {
      for (int32_t h = 0; h < cfg_.num_key_value_heads; ++h) {
        std::span<float> k_head(scratch_.k.data() + static_cast<size_t>(h) * hd, hd);
        st = backend.rms_norm(k_head, k_head, *lw.attn.k_norm, cfg_.rms_norm_eps);
        if (!st) return st;
      }
    }

    if (pos >= static_cast<int32_t>(rope_cs_table_.size() / static_cast<size_t>(rdim))) {
      const int32_t build_to =
          std::max({pos + 1, state.capacity(), std::min(cfg_.max_position_embeddings, 4096)});
      rope_cs_table_ = build_rope_cos_sin_table(cfg_, build_to);
    }
    const std::span<const float> cs_row(
        rope_cs_table_.data() + static_cast<size_t>(pos) * static_cast<size_t>(rdim),
        static_cast<size_t>(rdim));
    st = apply_partial_rope_inplace_cs(scratch_.q, cfg_.num_attention_heads, cfg_.head_dim, rdim, cs_row);
    if (!st) return st;
    st = apply_partial_rope_inplace_cs(scratch_.k, cfg_.num_key_value_heads, cfg_.head_dim, rdim, cs_row);
    if (!st) return st;

    if (kv) {
      std::copy(scratch_.k.begin(), scratch_.k.end(), kv->k_at(pos));
      std::copy(scratch_.v.begin(), scratch_.v.end(), kv->v_at(pos));
      st = backend.gqa_attention(scratch_.attn_out, scratch_.q, kv->k_span(seq_len),
                                 kv->v_span(seq_len), cfg_.num_attention_heads,
                                 cfg_.num_key_value_heads, cfg_.head_dim, seq_len);
    } else {
      st = qkv->write_kv(pos, scratch_.k, scratch_.v);
      if (!st) return st;
      st = qkv->read_kv_range(seq_len, scratch_.k_dequant, scratch_.v_dequant);
      if (!st) return st;
      st = backend.gqa_attention(scratch_.attn_out, scratch_.q, scratch_.k_dequant,
                                 scratch_.v_dequant, cfg_.num_attention_heads,
                                 cfg_.num_key_value_heads, cfg_.head_dim, seq_len);
    }
    if (!st) return st;

    st = eval_linear(backend, scratch_.proj_out, lw.attn.o_proj, scratch_.attn_out);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.attn_out, scratch_.proj_out, static_cast<int>(l), Projection::O);
    if (!st) return st;
    if (lw.attn.o_bias) {
      st = backend.add_bias_inplace(scratch_.proj_out, *lw.attn.o_bias);
      if (!st) return st;
    }

    st = backend.add_inplace(scratch_.x, scratch_.proj_out);
    if (!st) return st;

    st = backend.rms_norm(scratch_.xb, scratch_.x, lw.post_attention_layernorm, cfg_.rms_norm_eps);
    if (!st) return st;

    st = eval_linear(backend, scratch_.gate, lw.ffn.gate_proj, scratch_.xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.xb, scratch_.gate, static_cast<int>(l), Projection::Gate);
    if (!st) return st;
    st = eval_linear(backend, scratch_.up, lw.ffn.up_proj, scratch_.xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.xb, scratch_.up, static_cast<int>(l), Projection::Up);
    if (!st) return st;
    st = backend.swiglu(scratch_.swiglu_out, scratch_.gate, scratch_.up);
    if (!st) return st;
    st = eval_linear(backend, scratch_.proj_out, lw.ffn.down_proj, scratch_.swiglu_out);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.swiglu_out, scratch_.proj_out, static_cast<int>(l), Projection::Down);
    if (!st) return st;
    st = backend.add_inplace(scratch_.x, scratch_.proj_out);
    if (!st) return st;

    if (stats_cb) stats_cb(compute_stats(l, scratch_.x));
  }

  if (compute_logits) {
    st = backend.rms_norm(scratch_.xb, scratch_.x, final_norm_, cfg_.rms_norm_eps);
    if (!st) return st;
    if (stats_cb) stats_cb(compute_stats(cfg_.num_hidden_layers, scratch_.xb));

    st = eval_linear(backend, logits_out, lm_head_, scratch_.xb);
    if (st) for (const auto& adapter : adapters_) adapter.apply(scratch_.xb, logits_out);
    if (!st) return st;
  }

  state.set_seq_len(seq_len);
  return backend.synchronize();
}

Status DenseTransformerModel::forward_token_impl(Backend& backend, int32_t token_id, int32_t pos,
                                                 SequenceState& state, std::span<float> logits_out,
                                                 bool compute_logits,
                                                 const std::atomic<bool>* cancel_flag,
                                                 const LayerStatsCallback& stats_cb,
                                                 StandaloneEngramRuntime* engram,
                                                 std::span<const int32_t> token_history) const {
  if (pos < 0 || pos >= state.max_seq_len()) {
    return Status::err(ErrorCode::BoundsError, "Sequence position exceeds allocated KV context limit");
  }
  if (compute_logits && static_cast<int32_t>(logits_out.size()) != cfg_.vocab_size) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch with vocab_size");
  }
  std::vector<float> emb(static_cast<size_t>(cfg_.hidden_size), 0.0f);
  Status st = eval_embed(backend, emb, embed_tokens_, token_id);
  if (!st) return st;
  int32_t single_tok[1] = {token_id};
  if (token_history.empty()) token_history = single_tok;
  return forward_embedding(backend, emb, pos, state, logits_out, compute_logits, cancel_flag,
                           stats_cb, engram, token_history);
}

Status DenseTransformerModel::forward_sequence(Backend& backend, std::span<const int32_t> tokens,
                                               SequenceState& state,
                                               std::span<float> final_logits_out,
                                               const std::atomic<bool>* cancel_flag,
                                               const LayerStatsCallback& stats_cb,
                                               StandaloneEngramRuntime* engram) const {
  if (tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "forward_sequence requires at least one token");
  }
  const int32_t base_pos = state.seq_len();
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool is_last = (i + 1 == tokens.size());
    Status st = forward_token_impl(backend, tokens[i], base_pos + static_cast<int32_t>(i), state,
                                   final_logits_out, is_last, cancel_flag,
                                   is_last ? stats_cb : nullptr, engram, tokens.subspan(0, i + 1));
    if (!st) return st;
  }
  return Status::ok();
}

}  // namespace aether
