#include "aether/model/sequence_state.hpp"

#include <algorithm>
#include <limits>

namespace aether {

KvCacheLayerState::KvCacheLayerState(int32_t max_seq_len, int32_t num_kv_heads, int32_t head_dim)
    : max_seq_len_(max_seq_len), kv_stride_(num_kv_heads * head_dim) {
  const size_t elems = static_cast<size_t>(max_seq_len_) * static_cast<size_t>(kv_stride_);
  k_buf_.assign(elems, 0.0f);
  v_buf_.assign(elems, 0.0f);
}

void KvCacheLayerState::reset() {
  std::fill(k_buf_.begin(), k_buf_.end(), 0.0f);
  std::fill(v_buf_.begin(), v_buf_.end(), 0.0f);
}

uint64_t KvCacheLayerState::byte_size() const {
  return static_cast<uint64_t>(k_buf_.size() + v_buf_.size()) * sizeof(float);
}

float* KvCacheLayerState::k_at(int32_t pos) {
  return k_buf_.data() + static_cast<size_t>(pos) * static_cast<size_t>(kv_stride_);
}

float* KvCacheLayerState::v_at(int32_t pos) {
  return v_buf_.data() + static_cast<size_t>(pos) * static_cast<size_t>(kv_stride_);
}

std::span<const float> KvCacheLayerState::k_span(int32_t length) const {
  const size_t elems = static_cast<size_t>(length) * static_cast<size_t>(kv_stride_);
  return std::span<const float>(k_buf_.data(), elems);
}

std::span<const float> KvCacheLayerState::v_span(int32_t length) const {
  const size_t elems = static_cast<size_t>(length) * static_cast<size_t>(kv_stride_);
  return std::span<const float>(v_buf_.data(), elems);
}

Result<SequenceState> SequenceState::create_dense_kv(const ModelConfig& cfg, int32_t max_seq_len) {
  if (max_seq_len <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be positive");
  }
  const uint64_t per_layer_elems =
      static_cast<uint64_t>(max_seq_len) * static_cast<uint64_t>(cfg.num_key_value_heads) *
      static_cast<uint64_t>(cfg.head_dim) * 2ull;
  const uint64_t total_bytes =
      per_layer_elems * static_cast<uint64_t>(cfg.num_hidden_layers) * sizeof(float);
  if (total_bytes > std::numeric_limits<size_t>::max()) {
    return Status::err(ErrorCode::OutOfMemory, "Requested KV cache exceeds host address space");
  }

  SequenceState state;
  state.max_seq_len_ = max_seq_len;
  state.layers_.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    state.layers_.push_back(std::make_unique<KvCacheLayerState>(
        max_seq_len, cfg.num_key_value_heads, cfg.head_dim));
  }
  return state;
}

void SequenceState::reset() {
  seq_len_ = 0;
  for (auto& layer : layers_) {
    layer->reset();
  }
}

uint64_t SequenceState::total_byte_size() const {
  uint64_t total = 0;
  for (const auto& layer : layers_) {
    total += layer->byte_size();
  }
  return total;
}

KvCacheLayerState* SequenceState::kv_layer(size_t layer_idx) {
  if (layer_idx >= layers_.size()) return nullptr;
  if (layers_[layer_idx]->kind() != LayerStateKind::KvCache) return nullptr;
  return static_cast<KvCacheLayerState*>(layers_[layer_idx].get());
}

const KvCacheLayerState* SequenceState::kv_layer(size_t layer_idx) const {
  if (layer_idx >= layers_.size()) return nullptr;
  if (layers_[layer_idx]->kind() != LayerStateKind::KvCache) return nullptr;
  return static_cast<const KvCacheLayerState*>(layers_[layer_idx].get());
}

}  // namespace aether
