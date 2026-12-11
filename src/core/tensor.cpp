#include "aether/core/tensor.hpp"

#include <cstring>
#include <limits>

namespace aether {

Status TensorView::validate() const {
  auto bytes_res = checked_byte_size(shape, dtype);
  if (!bytes_res) return bytes_res.status();
  const uint64_t expected = bytes_res.value();
  if (expected > std::numeric_limits<size_t>::max()) {
    return Status::err(ErrorCode::BoundsError, "Tensor byte size exceeds address space");
  }
  if (static_cast<size_t>(expected) != byte_size) {
    return Status::err(ErrorCode::BoundsError, "TensorView byte_size does not match shape * dtype");
  }
  if (expected > 0 && data == nullptr) {
    return Status::err(ErrorCode::BoundsError, "Non-empty TensorView has null data pointer");
  }
  return Status::ok();
}

Result<uint64_t> TensorView::numel() const {
  return checked_numel(shape);
}

Result<const std::byte*> TensorView::row_bytes(int64_t row) const {
  if (shape.empty()) {
    return Status::err(ErrorCode::BoundsError, "Cannot index row of 0-D tensor");
  }
  if (row < 0 || row >= shape[0]) {
    return Status::err(ErrorCode::BoundsError, "Row index out of bounds");
  }
  uint64_t row_elems = 1;
  for (size_t i = 1; i < shape.size(); ++i) {
    if (shape[i] < 0) {
      return Status::err(ErrorCode::BoundsError, "Negative dimension in shape");
    }
    row_elems *= static_cast<uint64_t>(shape[i]);
  }
  const uint64_t row_bytes_len = row_elems * static_cast<uint64_t>(dtype_size(dtype));
  const uint64_t offset = static_cast<uint64_t>(row) * row_bytes_len;
  if (offset + row_bytes_len > byte_size) {
    return Status::err(ErrorCode::BoundsError, "Row offset exceeds TensorView byte_size");
  }
  return data + offset;
}

Result<float> TensorView::at_f32(size_t flat_index) const {
  const size_t elem_sz = dtype_size(dtype);
  if (elem_sz == 0) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid dtype");
  }
  if (flat_index >= byte_size / elem_sz) {
    return Status::err(ErrorCode::BoundsError, "Flat index out of bounds");
  }
  const std::byte* ptr = data + flat_index * elem_sz;
  switch (dtype) {
    case DType::F32: {
      float v = 0.0f;
      std::memcpy(&v, ptr, sizeof(float));
      return v;
    }
    case DType::F16: {
      uint16_t bits = 0;
      std::memcpy(&bits, ptr, sizeof(uint16_t));
      return f16_to_f32(bits);
    }
    case DType::BF16: {
      uint16_t bits = 0;
      std::memcpy(&bits, ptr, sizeof(uint16_t));
      return bf16_to_f32(bits);
    }
    default:
      return Status::err(ErrorCode::InvalidArgument, "TensorView::at_f32 requires float dtype");
  }
}

Result<Tensor> Tensor::zeros(std::vector<int64_t> shape, DType dtype) {
  auto bytes_res = checked_byte_size(shape, dtype);
  if (!bytes_res) return bytes_res.status();
  if (bytes_res.value() > std::numeric_limits<size_t>::max()) {
    return Status::err(ErrorCode::OutOfMemory, "Tensor exceeds host addressable size");
  }
  Tensor t;
  t.shape_ = std::move(shape);
  t.dtype_ = dtype;
  t.buffer_.resize(static_cast<size_t>(bytes_res.value()), std::byte{0});
  return t;
}

Result<Tensor> Tensor::from_f32(std::vector<int64_t> shape, std::span<const float> values) {
  auto numel_res = checked_numel(shape);
  if (!numel_res) return numel_res.status();
  if (numel_res.value() != values.size()) {
    return Status::err(ErrorCode::BoundsError, "from_f32 value count does not match shape");
  }
  auto t_res = zeros(std::move(shape), DType::F32);
  if (!t_res) return t_res.status();
  Tensor t = std::move(t_res.value());
  if (!values.empty()) {
    std::memcpy(t.buffer_.data(), values.data(), values.size_bytes());
  }
  return t;
}

TensorView Tensor::as_view() const {
  return TensorView{buffer_.data(), buffer_.size(), shape_, dtype_};
}

std::span<float> Tensor::mutable_f32() {
  if (dtype_ != DType::F32 || buffer_.empty()) return {};
  return std::span<float>(reinterpret_cast<float*>(buffer_.data()), buffer_.size() / sizeof(float));
}

std::span<const float> Tensor::f32() const {
  if (dtype_ != DType::F32 || buffer_.empty()) return {};
  return std::span<const float>(reinterpret_cast<const float*>(buffer_.data()), buffer_.size() / sizeof(float));
}

}  // namespace aether
