#pragma once
#include "aether/model/output_lora.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/model/transformer.hpp"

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

// Qwen3.5 Gated DeltaNet weights matching GGUF quantized projections + Conv1D/SSM tensors.
// Split each key group's [beta..., alpha...] without changing the packed rows.
Result<std::vector<std::byte>> split_ssm_ba(const GgufFile& file, const std::string& name,
                                            int kh, int vh, int hidden);

struct Qwen35DeltaNetWeights {
  std::shared_ptr<std::vector<std::byte>> fused_rows;
  LinearWeight qkv_proj;    // [conv_dim, hidden_size]
  LinearWeight z_proj;      // [v_dim, hidden_size]
  LinearWeight alpha_proj;  // [num_v_heads, hidden_size]
  LinearWeight beta_proj;   // [num_v_heads, hidden_size]
  LinearWeight out_proj;    // [hidden_size, v_dim]
  TensorView conv1d_weight; // [conv_dim, conv_kernel]
  TensorView ssm_a;         // [num_v_heads] (-exp(A_log))
  TensorView dt_bias;       // [num_v_heads]
  TensorView out_norm;      // [head_v_dim]
  int32_t num_k_heads = 0;
  int32_t num_v_heads = 0;
  int32_t head_k_dim = 0;
  int32_t head_v_dim = 0;
  int32_t conv_kernel = 4;
};

class Qwen35DeltaNetBlock {
 public:
  static Status forward(Backend& backend, const Qwen35DeltaNetWeights& w,
                        RecurrentDeltaLayerState& state, std::span<const float> x,
                        std::span<float> out, double rms_norm_eps = 1e-6,
                        std::span<const OutputLora> adapters = {}, int layer = -1);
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
