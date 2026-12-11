#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aether/core/dtype.hpp"
#include "aether/core/status.hpp"

namespace aether {

struct TensorView {
  const std::byte* data = nullptr;
  size_t byte_size = 0;
  std::vector<int64_t> shape;
  DType dtype = DType::F32;

  bool empty() const { return data == nullptr || byte_size == 0; }
  size_t ndim() const { return shape.size(); }

  Status validate() const;
  Result<uint64_t> numel() const;
  Result<const std::byte*> row_bytes(int64_t row) const;
  Result<float> at_f32(size_t flat_index) const;
};

class Tensor {
 public:
  Tensor() = default;

  static Result<Tensor> zeros(std::vector<int64_t> shape, DType dtype);
  static Result<Tensor> from_f32(std::vector<int64_t> shape, std::span<const float> values);

  TensorView as_view() const;
  std::span<float> mutable_f32();
  std::span<const float> f32() const;
  std::span<std::byte> raw_bytes() { return buffer_; }
  std::span<const std::byte> raw_bytes() const { return buffer_; }

  const std::vector<int64_t>& shape() const { return shape_; }
  DType dtype() const { return dtype_; }
  size_t byte_size() const { return buffer_.size(); }

 private:
  std::vector<int64_t> shape_;
  DType dtype_ = DType::F32;
  std::vector<std::byte> buffer_;
};

}  // namespace aether
