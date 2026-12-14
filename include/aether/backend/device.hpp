#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"

namespace aether {

enum class DeviceType {
  Cpu = 0,
  Cuda,
  Metal,
  Hip,
  Vulkan,
};

enum class MemoryTier {
  GpuVram = 0,
  SystemRam,
  NvmeStorage,
};

struct DeviceInfo {
  DeviceType type = DeviceType::Cpu;
  std::string name = "CPU";
  std::string vendor = "Generic";
  uint64_t total_memory_bytes = 0;
  uint64_t free_memory_bytes = 0;
  bool unified_memory = false;
};

// Hardware Abstraction Layer (HAL) implemented by CPU reference and future accelerator backends.
class Backend {
 public:
  virtual ~Backend() = default;

  virtual DeviceType device_type() const = 0;
  virtual DeviceInfo device_info() const = 0;

  virtual Status rms_norm(std::span<float> out, std::span<const float> x,
                          const TensorView& weight, double eps) = 0;

  // Hugging Face NeoX split-half RoPE applied in-place across num_heads heads of size head_dim.
  virtual Status rope_inplace(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                              int32_t pos, double rope_theta) = 0;

  // Applies precomputed interleaved [cos_0, sin_0, ...] RoPE row across num_heads heads.
  virtual Status rope_inplace_cs(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                 std::span<const float> cs_row);

  // Matrix-vector product: out[out_dim] = weight[out_dim, in_dim] * x[in_dim].
  virtual Status matvec(std::span<float> out, const TensorView& weight,
                        std::span<const float> x) = 0;

  virtual Status add_inplace(std::span<float> dst, std::span<const float> src) = 0;
  virtual Status add_bias_inplace(std::span<float> dst, const TensorView& bias) = 0;

  // SwiGLU activation: out[i] = silu(gate[i]) * up[i].
  virtual Status swiglu(std::span<float> out, std::span<const float> gate,
                        std::span<const float> up) = 0;

  // Causal single-step Grouped-Query Attention over positions [0, seq_len).
  // k_cache and v_cache layout per step: [seq_len, num_kv_heads, head_dim].
  virtual Status gqa_attention(std::span<float> out, std::span<const float> q,
                               std::span<const float> k_cache, std::span<const float> v_cache,
                               int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                               int32_t seq_len) = 0;

  virtual Status embed_lookup(std::span<float> out, const TensorView& embed_weight,
                              int32_t token_id) = 0;

  virtual Status synchronize() = 0;
};

}  // namespace aether
