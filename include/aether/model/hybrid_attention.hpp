#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/model/sequence_state.hpp"

namespace aether {

// Gated DeltaNet linear attention block (used in Qwen3.5 / Qwen4 3:1 hybrid architectures).
struct GatedDeltaNetWeights {
  TensorView q_proj;      // [num_heads * key_dim, hidden_size]
  TensorView k_proj;      // [num_heads * key_dim, hidden_size]
  TensorView v_proj;      // [num_heads * val_dim, hidden_size]
  TensorView a_proj;      // [num_heads, hidden_size] -> decay alpha = exp(-softplus(a))
  TensorView b_proj;      // [num_heads, hidden_size] -> update rate beta = sigmoid(b)
  TensorView g_proj;      // [num_heads * val_dim, hidden_size] -> output gate silu(g)
  TensorView out_norm;    // [val_dim] per-head RMSNorm
  TensorView o_proj;      // [hidden_size, num_heads * val_dim]
};

class GatedDeltaNetBlock {
 public:
  static Status forward(Backend& backend, const GatedDeltaNetWeights& w,
                        RecurrentDeltaLayerState& state, std::span<const float> x,
                        std::span<float> out, double rms_norm_eps = 1e-6);
};

// Qwen Sparse Attention (QSA) block: top-k indexer scoring + local window + causal GQA over selected tokens.
struct QwenSparseAttentionWeights {
  TensorView q_proj;
  TensorView k_proj;
  TensorView v_proj;
  TensorView o_proj;
  TensorView idx_q_proj;  // [index_dim, hidden_size]
  TensorView idx_k_proj;  // [index_dim, hidden_size]
};

class QwenSparseAttentionBlock {
 public:
  static Status forward(Backend& backend, const QwenSparseAttentionWeights& w,
                        SparseIndexLayerState& state, std::span<const float> x,
                        std::span<float> out, int32_t pos, int32_t num_q_heads,
                        int32_t num_kv_heads, int32_t head_dim, int32_t top_k_tokens,
                        int32_t local_window, double rope_theta);
};

// Per-Layer N-gram / Token Embedding (PLE) residual injection block (Qwen4).
struct PerLayerEmbeddingWeights {
  TensorView table;      // [vocab_size, ple_dim] (dense view or paged in Phase 4)
  TensorView gate_proj;  // [hidden_size, ple_dim]
};

class PerLayerEmbeddingBlock {
 public:
  static Status apply(Backend& backend, const PerLayerEmbeddingWeights& w, int32_t token_id,
                      std::span<float> hidden_inout);
};

}  // namespace aether
