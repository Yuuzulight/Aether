#include "aether/model/sequence_state.hpp"

#include "aether/quant/rotated_kv.hpp"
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

QuantizedKvCacheLayerState::QuantizedKvCacheLayerState(int32_t max_seq_len, int32_t num_kv_heads,
                                                       int32_t head_dim, QuantFormat kv_fmt)
    : max_seq_len_(max_seq_len), kv_stride_(num_kv_heads * head_dim), head_dim_(head_dim), fmt_(kv_fmt) {
  auto rb = quant_row_bytes(fmt_, kv_stride_);
  row_bytes_ = fmt_ == QuantFormat::AQ4_0 ? num_kv_heads * aq4_kv_bytes(head_dim)
                                         : (rb ? rb.value() : 0);
  const size_t total = static_cast<size_t>(max_seq_len_) * row_bytes_;
  k_buf_.assign(total, std::byte{0});
  v_buf_.assign(total, std::byte{0});
}

void QuantizedKvCacheLayerState::reset() {
  std::fill(k_buf_.begin(), k_buf_.end(), std::byte{0});
  std::fill(v_buf_.begin(), v_buf_.end(), std::byte{0});
}

uint64_t QuantizedKvCacheLayerState::byte_size() const {
  return static_cast<uint64_t>(k_buf_.size() + v_buf_.size());
}

Status QuantizedKvCacheLayerState::write_kv(int32_t pos, std::span<const float> k,
                                            std::span<const float> v) {
  if (pos < 0 || pos >= max_seq_len_ || row_bytes_ == 0) {
    return Status::err(ErrorCode::BoundsError, "QuantizedKvCacheLayerState pos out of bounds");
  }
  const size_t off = static_cast<size_t>(pos) * row_bytes_;
  if (fmt_ == QuantFormat::AQ4_0) {
    if (k.size() != size_t(kv_stride_) || v.size() != k.size())
      return Status::err(ErrorCode::InvalidArgument, "Bad KV width");
    auto st = pack_kv4(k, head_dim_, {k_buf_.data() + off, row_bytes_});
    if (!st) return st;
    return pack_kv4(v, head_dim_, {v_buf_.data() + off, row_bytes_});
  }
  Status st = quantize_row(fmt_, k, std::span<std::byte>(k_buf_.data() + off, row_bytes_));
  if (st) st = quantize_row(fmt_, v, std::span<std::byte>(v_buf_.data() + off, row_bytes_));
  return st;
}

Status QuantizedKvCacheLayerState::read_kv_range(int32_t seq_len, std::vector<float>& k_out,
                                                 std::vector<float>& v_out) const {
  if (seq_len < 0 || seq_len > max_seq_len_ || row_bytes_ == 0) {
    return Status::err(ErrorCode::BoundsError, "QuantizedKvCacheLayerState seq_len out of bounds");
  }
  const size_t stride = static_cast<size_t>(kv_stride_);
  k_out.resize(static_cast<size_t>(seq_len) * stride);
  v_out.resize(static_cast<size_t>(seq_len) * stride);
  for (int32_t p = 0; p < seq_len; ++p) {
    const size_t q_off = static_cast<size_t>(p) * row_bytes_;
    const size_t f_off = static_cast<size_t>(p) * stride;
    if (fmt_ == QuantFormat::AQ4_0) {
      auto st = unpack_kv4({k_buf_.data() + q_off, row_bytes_}, head_dim_,
                           {k_out.data() + f_off, stride});
      if (!st) return st;
      st = unpack_kv4({v_buf_.data() + q_off, row_bytes_}, head_dim_,
                      {v_out.data() + f_off, stride});
      if (!st) return st;
      continue;
    }
    Status st = dequantize_row(fmt_, std::span<const std::byte>(k_buf_.data() + q_off, row_bytes_),
                               std::span<float>(k_out.data() + f_off, stride));
    if (!st) return st;
    st = dequantize_row(fmt_, std::span<const std::byte>(v_buf_.data() + q_off, row_bytes_),
                        std::span<float>(v_out.data() + f_off, stride));
    if (!st) return st;
  }
  return Status::ok();
}

RecurrentDeltaLayerState::RecurrentDeltaLayerState(int32_t num_heads, int32_t key_dim,
                                                   int32_t val_dim, int32_t conv_dim,
                                                   int32_t conv_kernel)
    : num_heads_(num_heads),
      key_dim_(key_dim),
      val_dim_(val_dim),
      conv_dim_(conv_dim),
      conv_kernel_(conv_kernel) {
  const size_t s_elems =
      static_cast<size_t>(num_heads_) * static_cast<size_t>(key_dim_) * static_cast<size_t>(val_dim_);
  s_buf_.assign(s_elems, 0.0f);
  if (conv_dim_ > 0 && conv_kernel_ > 1) {
    conv_state_.assign(static_cast<size_t>(conv_dim_) * static_cast<size_t>(conv_kernel_ - 1), 0.0f);
  }
}

void RecurrentDeltaLayerState::reset() {
  std::fill(s_buf_.begin(), s_buf_.end(), 0.0f);
  std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
}

uint64_t RecurrentDeltaLayerState::byte_size() const {
  return static_cast<uint64_t>(s_buf_.size() + conv_state_.size()) * sizeof(float);
}

float* RecurrentDeltaLayerState::state_matrix(int32_t head_idx) {
  return s_buf_.data() +
         static_cast<size_t>(head_idx) * static_cast<size_t>(key_dim_) * static_cast<size_t>(val_dim_);
}

SparseIndexLayerState::SparseIndexLayerState(int32_t max_seq_len, int32_t num_kv_heads,
                                             int32_t head_dim, int32_t index_dim)
    : max_seq_len_(max_seq_len), kv_stride_(num_kv_heads * head_dim), index_dim_(index_dim) {
  const size_t elems = static_cast<size_t>(max_seq_len_) * static_cast<size_t>(kv_stride_);
  k_buf_.assign(elems, 0.0f);
  v_buf_.assign(elems, 0.0f);
  idx_buf_.assign(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(index_dim_), 0.0f);
}

void SparseIndexLayerState::reset() {
  std::fill(k_buf_.begin(), k_buf_.end(), 0.0f);
  std::fill(v_buf_.begin(), v_buf_.end(), 0.0f);
  std::fill(idx_buf_.begin(), idx_buf_.end(), 0.0f);
}

uint64_t SparseIndexLayerState::byte_size() const {
  return static_cast<uint64_t>(k_buf_.size() + v_buf_.size() + idx_buf_.size()) * sizeof(float);
}

float* SparseIndexLayerState::k_at(int32_t pos) {
  return k_buf_.data() + static_cast<size_t>(pos) * static_cast<size_t>(kv_stride_);
}

float* SparseIndexLayerState::v_at(int32_t pos) {
  return v_buf_.data() + static_cast<size_t>(pos) * static_cast<size_t>(kv_stride_);
}

float* SparseIndexLayerState::index_key_at(int32_t pos) {
  return idx_buf_.data() + static_cast<size_t>(pos) * static_cast<size_t>(index_dim_);
}

std::span<const float> SparseIndexLayerState::k_span(int32_t length) const {
  return std::span<const float>(k_buf_.data(),
                                static_cast<size_t>(length) * static_cast<size_t>(kv_stride_));
}

std::span<const float> SparseIndexLayerState::v_span(int32_t length) const {
  return std::span<const float>(v_buf_.data(),
                                static_cast<size_t>(length) * static_cast<size_t>(kv_stride_));
}

std::span<const float> SparseIndexLayerState::index_keys_span(int32_t length) const {
  return std::span<const float>(idx_buf_.data(),
                                static_cast<size_t>(length) * static_cast<size_t>(index_dim_));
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
  state.kv_quant_ = QuantFormat::None;
  state.layers_.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    state.layers_.push_back(std::make_unique<KvCacheLayerState>(
        max_seq_len, cfg.num_key_value_heads, cfg.head_dim));
  }
  return state;
}

Result<SequenceState> SequenceState::create_kv(const ModelConfig& cfg, int32_t max_seq_len,
                                               QuantFormat kv_quant) {
  if (kv_quant == QuantFormat::None) {
    return create_dense_kv(cfg, max_seq_len);
  }
  if (kv_quant != QuantFormat::AQ8_0 && kv_quant != QuantFormat::AQ4_0) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Quantized KV cache only supports AQ8_0 or AQ4_0");
  }
  if (max_seq_len <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be positive");
  }
  const int32_t kv_stride = cfg.num_key_value_heads * cfg.head_dim;
  if (kv_quant == QuantFormat::AQ8_0 && (kv_stride % 32) != 0) {
    return Status::err(ErrorCode::InvalidArgument,
                       "AQ8_0 KV cache requires num_key_value_heads * head_dim divisible by 32");
  }
  SequenceState state;
  state.max_seq_len_ = max_seq_len;
  state.kv_quant_ = kv_quant;
  state.layers_.reserve(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    state.layers_.push_back(std::make_unique<QuantizedKvCacheLayerState>(
        max_seq_len, cfg.num_key_value_heads, cfg.head_dim, kv_quant));
  }
  return state;
}

Result<SequenceState> SequenceState::create_hybrid(int32_t max_seq_len,
                                                   std::vector<std::unique_ptr<LayerState>> layers) {
  if (max_seq_len <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be positive");
  }
  SequenceState state;
  state.max_seq_len_ = max_seq_len;
  state.layers_ = std::move(layers);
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

LayerState* SequenceState::layer(size_t layer_idx) {
  return layer_idx < layers_.size() ? layers_[layer_idx].get() : nullptr;
}

const LayerState* SequenceState::layer(size_t layer_idx) const {
  return layer_idx < layers_.size() ? layers_[layer_idx].get() : nullptr;
}

KvCacheLayerState* SequenceState::kv_layer(size_t layer_idx) {
  if (layer_idx >= layers_.size() || layers_[layer_idx]->kind() != LayerStateKind::KvCache) {
    return nullptr;
  }
  return static_cast<KvCacheLayerState*>(layers_[layer_idx].get());
}

const KvCacheLayerState* SequenceState::kv_layer(size_t layer_idx) const {
  if (layer_idx >= layers_.size() || layers_[layer_idx]->kind() != LayerStateKind::KvCache) {
    return nullptr;
  }
  return static_cast<const KvCacheLayerState*>(layers_[layer_idx].get());
}

QuantizedKvCacheLayerState* SequenceState::quantized_kv_layer(size_t layer_idx) {
  if (layer_idx >= layers_.size() || layers_[layer_idx]->kind() != LayerStateKind::QuantizedKvCache) {
    return nullptr;
  }
  return static_cast<QuantizedKvCacheLayerState*>(layers_[layer_idx].get());
}

RecurrentDeltaLayerState* SequenceState::delta_layer(size_t layer_idx) {
  if (layer_idx >= layers_.size() || layers_[layer_idx]->kind() != LayerStateKind::RecurrentDelta) {
    return nullptr;
  }
  return static_cast<RecurrentDeltaLayerState*>(layers_[layer_idx].get());
}

SparseIndexLayerState* SequenceState::sparse_layer(size_t layer_idx) {
  if (layer_idx >= layers_.size() || layers_[layer_idx]->kind() != LayerStateKind::SparseIndex) {
    return nullptr;
  }
  return static_cast<SparseIndexLayerState*>(layers_[layer_idx].get());
}

}  // namespace aether
