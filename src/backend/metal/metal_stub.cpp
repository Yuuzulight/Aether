#include "aether/backend/metal_backend.hpp"

namespace aether {

struct MetalBackend::Impl {};
MetalBackend::~MetalBackend() = default;

std::vector<DeviceInfo> MetalBackend::probe_devices() { return {}; }

Result<std::unique_ptr<MetalBackend>> MetalBackend::create(int) {
  return Status::err(ErrorCode::Unimplemented,
                     "Apple Metal backend is only supported on macOS hosts");
}

Status MetalBackend::rms_norm(std::span<float>, std::span<const float>, const TensorView&, double) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::rope_inplace(std::span<float>, int32_t, int32_t, int32_t, double) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::matvec(std::span<float>, const TensorView&, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::add_inplace(std::span<float>, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::add_bias_inplace(std::span<float>, const TensorView&) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::swiglu(std::span<float>, std::span<const float>, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::gqa_attention(std::span<float>, std::span<const float>, std::span<const float>,
                                   std::span<const float>, int32_t, int32_t, int32_t, int32_t) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::embed_lookup(std::span<float>, const TensorView&, int32_t) {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}
Status MetalBackend::synchronize() {
  return Status::err(ErrorCode::Unimplemented, "Metal unavailable on non-Apple platform");
}

}  // namespace aether
