#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/model/config.hpp"

namespace aether {

enum class LayerStateKind {
  KvCache = 0,
  RecurrentDelta,  // Phase 3: Gated DeltaNet fixed-size recurrent state
  SparseIndex,     // Phase 3: Qwen Sparse Attention (QSA) indexer + KV slice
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

// Polymorphic per-sequence state container supporting dense KV cache now and hybrid states in Phase 3.
class SequenceState {
 public:
  static Result<SequenceState> create_dense_kv(const ModelConfig& cfg, int32_t max_seq_len);

  void reset();
  int32_t seq_len() const { return seq_len_; }
  int32_t max_seq_len() const { return max_seq_len_; }
  void set_seq_len(int32_t len) { seq_len_ = len; }
  size_t num_layers() const { return layers_.size(); }
  uint64_t total_byte_size() const;

  KvCacheLayerState* kv_layer(size_t layer_idx);
  const KvCacheLayerState* kv_layer(size_t layer_idx) const;

 private:
  int32_t max_seq_len_ = 0;
  int32_t seq_len_ = 0;
  std::vector<std::unique_ptr<LayerState>> layers_;
};

}  // namespace aether
