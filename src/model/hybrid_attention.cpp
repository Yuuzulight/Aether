#include "aether/model/hybrid_attention.hpp"
#include "aether/core/dtype.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aether {

Result<std::vector<std::byte>> split_ssm_ba(const GgufFile& file, const std::string& name,
                                            int kh, int vh, int hidden) {
  if (kh <= 0 || vh <= 0 || vh % kh)
    return Status::err(ErrorCode::BoundsError, "Invalid fused SSM groups");
  auto w = load_gguf_linear_2d(file, name, 2LL * vh, hidden);
  if (!w) return w.status();
  auto raw = file.tensor_bytes(name);
  if (!raw) return raw.status();
  const auto src = raw.value();
  if (src.empty() || src.size() % (2 * size_t(vh)))
    return Status::err(ErrorCode::BoundsError, "Incomplete fused SSM rows");
  const size_t group = src.size() / (2 * size_t(kh));
  std::vector<std::byte> rows(src.size());
  for (size_t k = 0; k < size_t(kh); ++k) {
    std::copy_n(src.data() + 2 * k * group, group, rows.data() + k * group);
    std::copy_n(src.data() + (2 * k + 1) * group, group, rows.data() + (kh + k) * group);
  }
  return rows;
}

namespace {

void l2_normalize(std::span<float> v, float eps = 1e-6f) {
  double sq = 0.0;
  for (float val : v) sq += static_cast<double>(val) * static_cast<double>(val);
  const float inv = static_cast<float>(1.0 / std::sqrt(sq + static_cast<double>(eps)));
  for (float& val : v) val *= inv;
}

float read_tensor_f32(const TensorView& tv, size_t idx) {
  if (tv.dtype == DType::F32) {
    return reinterpret_cast<const float*>(tv.data)[idx];
  }
  if (tv.dtype == DType::F16) {
    return f16_to_f32(reinterpret_cast<const uint16_t*>(tv.data)[idx]);
  }
  if (tv.dtype == DType::BF16) {
    return bf16_to_f32(reinterpret_cast<const uint16_t*>(tv.data)[idx]);
  }
  return 0.0f;
}

}  // namespace

Status GatedDeltaNetBlock::forward(Backend& backend, const GatedDeltaNetWeights& w,
                                   RecurrentDeltaLayerState& state, std::span<const float> x,
                                   std::span<float> out, double rms_norm_eps) {
  const int32_t H = state.num_heads();
  const int32_t K = state.key_dim();
  const int32_t V = state.val_dim();
  const size_t qk_tot = static_cast<size_t>(H) * static_cast<size_t>(K);
  const size_t v_tot = static_cast<size_t>(H) * static_cast<size_t>(V);

  std::vector<float> q(qk_tot), k(qk_tot), v(v_tot), a(static_cast<size_t>(H)),
      b(static_cast<size_t>(H)), g(v_tot), attn_out(v_tot);

  Status st = backend.matvec(q, w.q_proj, x);
  if (st) st = backend.matvec(k, w.k_proj, x);
  if (st) st = backend.matvec(v, w.v_proj, x);
  if (st) st = backend.matvec(a, w.a_proj, x);
  if (st) st = backend.matvec(b, w.b_proj, x);
  if (st) st = backend.matvec(g, w.g_proj, x);
  if (!st) return st;

  for (int32_t h = 0; h < H; ++h) {
    std::span<float> qh(q.data() + static_cast<size_t>(h) * K, static_cast<size_t>(K));
    std::span<float> kh(k.data() + static_cast<size_t>(h) * K, static_cast<size_t>(K));
    std::span<float> vh(v.data() + static_cast<size_t>(h) * V, static_cast<size_t>(V));
    std::span<float> oh(attn_out.data() + static_cast<size_t>(h) * V, static_cast<size_t>(V));
    std::span<float> gh(g.data() + static_cast<size_t>(h) * V, static_cast<size_t>(V));

    l2_normalize(qh);
    l2_normalize(kh);

    // Decay alpha in (0, 1], update rate beta in (0, 1)
    const float softplus_a = std::log1pf(std::exp(a[static_cast<size_t>(h)]));
    const float alpha = std::exp(-softplus_a);
    const float beta = 1.0f / (1.0f + std::exp(-b[static_cast<size_t>(h)]));

    // State S is [V, K] row-major per head:
    //   1. S <- alpha * S
    //   2. pred[i] = sum_j S[i, j] * k[j]
    //   3. err[i] = v[i] - pred[i]
    //   4. S[i, j] += beta * err[i] * k[j]
    //   5. out[i] = sum_j S[i, j] * q[j]
    float* S = state.state_matrix(h);
    for (int32_t i = 0; i < V; ++i) {
      float* S_row = S + static_cast<size_t>(i) * static_cast<size_t>(K);
      double pred = 0.0;
      for (int32_t j = 0; j < K; ++j) {
        S_row[j] *= alpha;
        pred += static_cast<double>(S_row[j]) * static_cast<double>(kh[static_cast<size_t>(j)]);
      }
      const float err = vh[static_cast<size_t>(i)] - static_cast<float>(pred);
      double o_val = 0.0;
      for (int32_t j = 0; j < K; ++j) {
        S_row[j] += beta * err * kh[static_cast<size_t>(j)];
        o_val += static_cast<double>(S_row[j]) * static_cast<double>(qh[static_cast<size_t>(j)]);
      }
      oh[static_cast<size_t>(i)] = static_cast<float>(o_val);
    }

    // Per-head RMSNorm + SiLU output gate
    st = backend.rms_norm(oh, oh, w.out_norm, rms_norm_eps);
    if (!st) return st;
    for (int32_t i = 0; i < V; ++i) {
      const float gv = gh[static_cast<size_t>(i)];
      const float silu_g = gv / (1.0f + std::exp(-gv));
      oh[static_cast<size_t>(i)] *= silu_g;
    }
  }

  return backend.matvec(out, w.o_proj, attn_out);
}

Status Qwen35DeltaNetBlock::forward(Backend& backend, const Qwen35DeltaNetWeights& w,
                                    RecurrentDeltaLayerState& state, std::span<const float> x,
                                    std::span<float> out, double rms_norm_eps,
                                    std::span<const OutputLora> adapters, int layer) {
  const int32_t KH = w.num_k_heads;
  const int32_t VH = w.num_v_heads;
  const int32_t K = w.head_k_dim;
  const int32_t V = w.head_v_dim;
  const int32_t conv_k = std::max(1, w.conv_kernel);
  const int32_t key_dim = KH * K;
  const int32_t val_dim = VH * V;
  const int32_t conv_dim = 2 * key_dim + val_dim;

  if (KH <= 0 || VH <= 0 || K <= 0 || V <= 0 || (VH % KH) != 0 ||
      state.num_heads() != VH || state.key_dim() != K || state.val_dim() != V) {
    return Status::err(ErrorCode::BoundsError, "Qwen35DeltaNetBlock state geometry mismatch");
  }

  std::vector<float> qkv(static_cast<size_t>(conv_dim));
  std::vector<float> z(static_cast<size_t>(val_dim));
  std::vector<float> alpha_raw(static_cast<size_t>(VH));
  std::vector<float> beta_raw(static_cast<size_t>(VH));
  std::vector<float> attn_out(static_cast<size_t>(val_dim));

  Status st = eval_linear_weight(backend, qkv, w.qkv_proj, x);
  if (st) for (const auto& a : adapters) a.apply(x, qkv, layer, Projection::Qkv);
  if (st) st = eval_linear_weight(backend, z, w.z_proj, x);
  if (st) for (const auto& a : adapters) a.apply(x, z, layer, Projection::Z);
  if (st) st = eval_linear_weight(backend, alpha_raw, w.alpha_proj, x);
  if (st) for (const auto& a : adapters) a.apply(x, alpha_raw, layer, Projection::Alpha);
  if (st) st = eval_linear_weight(backend, beta_raw, w.beta_proj, x);
  if (st) for (const auto& a : adapters) a.apply(x, beta_raw, layer, Projection::Beta);
  if (!st) return st;

  // Depthwise causal Conv1D + SiLU activation across conv_dim channels
  const int32_t hist_len = conv_k - 1;
  auto conv_hist = state.conv_state();
  if (hist_len > 0 && static_cast<int32_t>(conv_hist.size()) < conv_dim * hist_len) {
    return Status::err(ErrorCode::BoundsError, "Qwen35DeltaNetBlock conv_state too small");
  }
  const bool conv_f32 = (w.conv1d_weight.dtype == DType::F32);
  const float* conv_w_f32 = conv_f32 ? reinterpret_cast<const float*>(w.conv1d_weight.data) : nullptr;
  for (int32_t c = 0; c < conv_dim; ++c) {
    const size_t w_base = static_cast<size_t>(c) * static_cast<size_t>(conv_k);
    const float cur = qkv[static_cast<size_t>(c)];
    float acc = cur * (conv_f32 ? conv_w_f32[w_base + hist_len]
                                : read_tensor_f32(w.conv1d_weight, w_base + hist_len));
    if (hist_len > 0) {
      float* hbuf = conv_hist.data() + static_cast<size_t>(c) * static_cast<size_t>(hist_len);
      for (int32_t j = 0; j < hist_len; ++j) {
        const float wj = conv_f32 ? conv_w_f32[w_base + j] : read_tensor_f32(w.conv1d_weight, w_base + j);
        acc += hbuf[j] * wj;
      }
      for (int32_t j = 0; j + 1 < hist_len; ++j) {
        hbuf[j] = hbuf[j + 1];
      }
      hbuf[hist_len - 1] = cur;
    }
    qkv[static_cast<size_t>(c)] = acc / (1.0f + std::exp(-acc));
  }

  float* q_all = qkv.data();
  float* k_all = qkv.data() + key_dim;
  const float* v_all = qkv.data() + 2 * key_dim;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(K));
  for (int32_t kh = 0; kh < KH; ++kh) {
    std::span<float> qkh(q_all + static_cast<size_t>(kh) * K, static_cast<size_t>(K));
    std::span<float> kkh(k_all + static_cast<size_t>(kh) * K, static_cast<size_t>(K));
    l2_normalize(qkh);
    l2_normalize(kkh);
    for (float& qv : qkh) qv *= q_scale;
  }

  for (int32_t h = 0; h < VH; ++h) {
    // Fused BA repeats each K head consecutively. Separate projections tile the full K set.
    const int32_t kh = w.fused_rows ? h / (VH / KH) : h % KH;
    const float* qh = q_all + static_cast<size_t>(kh) * K;
    const float* kh_vec = k_all + static_cast<size_t>(kh) * K;
    const float* vh = v_all + static_cast<size_t>(h) * V;
    std::span<float> oh(attn_out.data() + static_cast<size_t>(h) * V, static_cast<size_t>(V));
    const float* zh = z.data() + static_cast<size_t>(h) * V;

    const float a_in = alpha_raw[static_cast<size_t>(h)] + read_tensor_f32(w.dt_bias, static_cast<size_t>(h));
    const float sp = (a_in > 20.0f) ? a_in : std::log1pf(std::exp(a_in));
    const float ssm_a_h = read_tensor_f32(w.ssm_a, static_cast<size_t>(h));
    const float decay = std::exp(ssm_a_h * sp);
    const float b_in = beta_raw[static_cast<size_t>(h)];
    const float beta = 1.0f / (1.0f + std::exp(-b_in));

    float* S = state.state_matrix(h);
    for (int32_t i = 0; i < V; ++i) {
      float* S_row = S + static_cast<size_t>(i) * static_cast<size_t>(K);
      double pred = 0.0;
      for (int32_t j = 0; j < K; ++j) {
        S_row[j] *= decay;
        pred += static_cast<double>(S_row[j]) * static_cast<double>(kh_vec[j]);
      }
      const float err = vh[i] - static_cast<float>(pred);
      double o_val = 0.0;
      for (int32_t j = 0; j < K; ++j) {
        S_row[j] += beta * err * kh_vec[j];
        o_val += static_cast<double>(S_row[j]) * static_cast<double>(qh[j]);
      }
      oh[static_cast<size_t>(i)] = static_cast<float>(o_val);
    }

    st = backend.rms_norm(oh, oh, w.out_norm, rms_norm_eps);
    if (!st) return st;
    for (int32_t i = 0; i < V; ++i) {
      const float gv = zh[i];
      const float silu_g = gv / (1.0f + std::exp(-gv));
      oh[static_cast<size_t>(i)] *= silu_g;
    }
  }

  st = eval_linear_weight(backend, out, w.out_proj, attn_out);
  if (st) for (const auto& a : adapters) a.apply(attn_out, out, layer, Projection::SsmOut);
  return st;
}

Status QwenSparseAttentionBlock::forward(Backend& backend, const QwenSparseAttentionWeights& w,
                                         SparseIndexLayerState& state, std::span<const float> x,
                                         std::span<float> out, int32_t pos, int32_t num_q_heads,
                                         int32_t num_kv_heads, int32_t head_dim,
                                         int32_t top_k_tokens, int32_t local_window,
                                         double rope_theta) {
  if (pos < 0 || pos >= state.max_seq_len()) {
    return Status::err(ErrorCode::BoundsError, "QSA pos out of bounds");
  }
  const size_t q_dim = static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim);
  const size_t kv_dim = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim);
  const size_t idx_dim = static_cast<size_t>(state.index_dim());

  std::vector<float> q(q_dim), k(kv_dim), v(kv_dim), iq(idx_dim), ik(idx_dim), attn_out(q_dim);
  Status st = backend.matvec(q, w.q_proj, x);
  if (st) st = backend.matvec(k, w.k_proj, x);
  if (st) st = backend.matvec(v, w.v_proj, x);
  if (st) st = backend.matvec(iq, w.idx_q_proj, x);
  if (st) st = backend.matvec(ik, w.idx_k_proj, x);
  if (st) st = backend.rope_inplace(q, num_q_heads, head_dim, pos, rope_theta);
  if (st) st = backend.rope_inplace(k, num_kv_heads, head_dim, pos, rope_theta);
  if (!st) return st;

  std::copy(k.begin(), k.end(), state.k_at(pos));
  std::copy(v.begin(), v.end(), state.v_at(pos));
  std::copy(ik.begin(), ik.end(), state.index_key_at(pos));

  const int32_t seq_len = pos + 1;
  // Determine active sparse positions: always include recent local_window + top_k_tokens by indexer score.
  std::vector<int32_t> selected;
  if (top_k_tokens <= 0 || seq_len <= local_window + top_k_tokens) {
    selected.resize(static_cast<size_t>(seq_len));
    std::iota(selected.begin(), selected.end(), 0);
  } else {
    const int32_t win_start = std::max(0, seq_len - std::max(1, local_window));
    std::vector<std::pair<float, int32_t>> scored;
    scored.reserve(static_cast<size_t>(win_start));
    const auto ik_span = state.index_keys_span(win_start);
    for (int32_t t = 0; t < win_start; ++t) {
      float dot = 0.0f;
      const float* ik_t = ik_span.data() + static_cast<size_t>(t) * idx_dim;
      for (size_t d = 0; d < idx_dim; ++d) dot += iq[d] * ik_t[d];
      scored.emplace_back(dot, t);
    }
    const size_t take = std::min(static_cast<size_t>(top_k_tokens), scored.size());
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(take),
                      scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    selected.reserve(take + static_cast<size_t>(seq_len - win_start));
    for (size_t i = 0; i < take; ++i) selected.push_back(scored[i].second);
    for (int32_t t = win_start; t < seq_len; ++t) selected.push_back(t);
    std::sort(selected.begin(), selected.end());
  }

  // Gather sparse K/V slice and run exact GQA over selected tokens.
  const size_t sel_len = selected.size();
  std::vector<float> k_sel(sel_len * kv_dim), v_sel(sel_len * kv_dim);
  const auto full_k = state.k_span(seq_len);
  const auto full_v = state.v_span(seq_len);
  for (size_t i = 0; i < sel_len; ++i) {
    const size_t src_off = static_cast<size_t>(selected[i]) * kv_dim;
    std::copy_n(full_k.data() + src_off, kv_dim, k_sel.data() + i * kv_dim);
    std::copy_n(full_v.data() + src_off, kv_dim, v_sel.data() + i * kv_dim);
  }

  st = backend.gqa_attention(attn_out, q, k_sel, v_sel, num_q_heads, num_kv_heads, head_dim,
                             static_cast<int32_t>(sel_len));
  if (!st) return st;
  return backend.matvec(out, w.o_proj, attn_out);
}

Status PerLayerEmbeddingBlock::apply(Backend& backend, const PerLayerEmbeddingWeights& w,
                                     int32_t token_id, std::span<float> hidden_inout) {
  if (w.table.shape.size() != 2 || w.gate_proj.shape.size() != 2) {
    return Status::err(ErrorCode::BoundsError, "Invalid PLE tensor shapes");
  }
  const size_t ple_dim = static_cast<size_t>(w.table.shape[1]);
  std::vector<float> ple_vec(ple_dim), delta(hidden_inout.size());
  Status st = backend.embed_lookup(ple_vec, w.table, token_id);
  if (st) st = backend.matvec(delta, w.gate_proj, ple_vec);
  if (st) st = backend.add_inplace(hidden_inout, delta);
  return st;
}

}  // namespace aether
