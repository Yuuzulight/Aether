#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/model/config.hpp"
#include "aether/quant/formats.hpp"

namespace aether {

enum class LayerStateKind {
  KvCache = 0,
  QuantizedKvCache,
  RecurrentDelta,  // Gated DeltaNet fixed-size recurrent state
  SparseIndex,     // Qwen Sparse Attention (QSA) indexer + KV cache
};

struct LayerState {
  virtual ~LayerState() = default;
  virtual LayerStateKind kind() const = 0;
  virtual void reset() = 0;
  virtual uint64_t byte_size() const = 0;
};

class KvCacheLayerState final : public LayerState {
 public:
  KvCacheLayerState(int32_t max_seq_len, int32_t num_kv_heads, int32_t head_dim);

  LayerStateKind kind() const override { return LayerStateKind::KvCache; }
  void reset() override;
  uint64_t byte_size() const override;

  int32_t max_seq_len() const { return max_seq_len_; }
  int32_t kv_stride() const { return kv_stride_; }

  float* k_at(int32_t pos);
  float* v_at(int32_t pos);
  std::span<const float> k_span(int32_t length) const;
  std::span<const float> v_span(int32_t length) const;

 private:
  int32_t max_seq_len_ = 0;
  int32_t kv_stride_ = 0;
  std::vector<float> k_buf_;
  std::vector<float> v_buf_;
};

// Quantized KV cache storing K/V vectors in groupwise AQ8_0 or AQ4_0 blocks.
class QuantizedKvCacheLayerState final : public LayerState {
 public:
  QuantizedKvCacheLayerState(int32_t max_seq_len, int32_t num_kv_heads, int32_t head_dim,
                             QuantFormat kv_fmt);

  LayerStateKind kind() const override { return LayerStateKind::QuantizedKvCache; }
  void reset() override;
  uint64_t byte_size() const override;

  Status write_kv(int32_t pos, std::span<const float> k, std::span<const float> v);
  Status read_kv_range(int32_t seq_len, std::vector<float>& k_out, std::vector<float>& v_out) const;

 private:
  int32_t max_seq_len_ = 0;
  int32_t kv_stride_ = 0;
  int32_t head_dim_ = 0;
  QuantFormat fmt_ = QuantFormat::AQ8_0;
  size_t row_bytes_ = 0;
  std::vector<std::byte> k_buf_;
  std::vector<std::byte> v_buf_;
};

// Fixed-size recurrent memory state for Gated DeltaNet layers:
// S[num_heads, key_dim, val_dim] plus optional short causal convolution history.
class RecurrentDeltaLayerState final : public LayerState {
 public:
  RecurrentDeltaLayerState(int32_t num_heads, int32_t key_dim, int32_t val_dim,
                           int32_t conv_dim = 0, int32_t conv_kernel = 4);

  LayerStateKind kind() const override { return LayerStateKind::RecurrentDelta; }
  void reset() override;
  uint64_t byte_size() const override;

  int32_t num_heads() const { return num_heads_; }
  int32_t key_dim() const { return key_dim_; }
  int32_t val_dim() const { return val_dim_; }
  int32_t conv_dim() const { return conv_dim_; }
  int32_t conv_kernel() const { return conv_kernel_; }

  float* state_matrix(int32_t head_idx);
  std::span<float> conv_state() { return conv_state_; }

 private:
  int32_t num_heads_ = 0;
  int32_t key_dim_ = 0;
  int32_t val_dim_ = 0;
  int32_t conv_dim_ = 0;
  int32_t conv_kernel_ = 4;
  std::vector<float> s_buf_;
  std::vector<float> conv_state_;
};

// Sparse attention state holding KV cache plus per-position indexer summary keys.
class SparseIndexLayerState final : public LayerState {
 public:
  SparseIndexLayerState(int32_t max_seq_len, int32_t num_kv_heads, int32_t head_dim,
                        int32_t index_dim);

  LayerStateKind kind() const override { return LayerStateKind::SparseIndex; }
  void reset() override;
  uint64_t byte_size() const override;

  int32_t max_seq_len() const { return max_seq_len_; }
  int32_t kv_stride() const { return kv_stride_; }
  int32_t index_dim() const { return index_dim_; }

  float* k_at(int32_t pos);
  float* v_at(int32_t pos);
  float* index_key_at(int32_t pos);
  std::span<const float> k_span(int32_t length) const;
  std::span<const float> v_span(int32_t length) const;
  std::span<const float> index_keys_span(int32_t length) const;

 private:
  int32_t max_seq_len_ = 0;
  int32_t kv_stride_ = 0;
  int32_t index_dim_ = 0;
  std::vector<float> k_buf_;
  std::vector<float> v_buf_;
  std::vector<float> idx_buf_;
};

// Polymorphic per-sequence state container supporting dense KV cache and hybrid DeltaNet/QSA states.
class SequenceState {
 public:
  static Result<SequenceState> create_dense_kv(const ModelConfig& cfg, int32_t max_seq_len);
  static Result<SequenceState> create_kv(const ModelConfig& cfg, int32_t max_seq_len,
                                         QuantFormat kv_quant = QuantFormat::None);
  static Result<SequenceState> create_hybrid(int32_t max_seq_len,
                                             std::vector<std::unique_ptr<LayerState>> layers);

  void reset();
  int32_t seq_len() const { return seq_len_; }
  int32_t max_seq_len() const { return max_seq_len_; }
  int32_t capacity() const { return max_seq_len_; }
  QuantFormat kv_quant() const { return kv_quant_; }
  void set_seq_len(int32_t len) { seq_len_ = len; }
  size_t num_layers() const { return layers_.size(); }
  uint64_t total_byte_size() const;

  LayerState* layer(size_t layer_idx);
  const LayerState* layer(size_t layer_idx) const;
  KvCacheLayerState* kv_layer(size_t layer_idx);
  const KvCacheLayerState* kv_layer(size_t layer_idx) const;
  QuantizedKvCacheLayerState* quantized_kv_layer(size_t layer_idx);
  RecurrentDeltaLayerState* delta_layer(size_t layer_idx);
  SparseIndexLayerState* sparse_layer(size_t layer_idx);

 private:
  int32_t max_seq_len_ = 0;
  int32_t seq_len_ = 0;
  QuantFormat kv_quant_ = QuantFormat::None;
  std::vector<std::unique_ptr<LayerState>> layers_;
};

}  // namespace aether
