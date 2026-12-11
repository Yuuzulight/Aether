#pragma once

#include <memory>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"

namespace aether {

class VulkanBackend final : public Backend {
 public:
  ~VulkanBackend() override;

  static std::vector<DeviceInfo> probe_devices();
  static Result<std::unique_ptr<VulkanBackend>> create(int device_index = 0);

  DeviceType device_type() const override { return DeviceType::Vulkan; }
  DeviceInfo device_info() const override { return info_; }
  uint32_t compute_queue_family() const { return compute_queue_family_; }

  Status rms_norm(std::span<float> out, std::span<const float> x,
                  const TensorView& weight, double eps) override;
  Status rope_inplace(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                      int32_t pos, double rope_theta) override;
  Status matvec(std::span<float> out, const TensorView& weight,
                std::span<const float> x) override;
  Status add_inplace(std::span<float> dst, std::span<const float> src) override;
  Status add_bias_inplace(std::span<float> dst, const TensorView& bias) override;
  Status swiglu(std::span<float> out, std::span<const float> gate,
                std::span<const float> up) override;
  Status gqa_attention(std::span<float> out, std::span<const float> q,
                       std::span<const float> k_cache, std::span<const float> v_cache,
                       int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                       int32_t seq_len) override;
  Status embed_lookup(std::span<float> out, const TensorView& embed_weight,
                      int32_t token_id) override;
  Status synchronize() override;

 private:
  struct Impl;
  VulkanBackend() = default;
  DeviceInfo info_;
  uint32_t compute_queue_family_ = 0;
  std::unique_ptr<Impl> impl_;
};

}  // namespace aether
