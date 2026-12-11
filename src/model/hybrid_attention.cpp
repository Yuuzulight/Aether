#include "aether/model/hybrid_attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aether {

namespace {

void l2_normalize(std::span<float> v, float eps = 1e-6f) {
  double sq = 0.0;
  for (float val : v) sq += static_cast<double>(val) * static_cast<double>(val);
  const float inv = static_cast<float>(1.0 / std::sqrt(sq + static_cast<double>(eps)));
  for (float& val : v) val *= inv;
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
