// Reference CUDA C++ kernel sources for optional nvcc builds.
// Runtime execution on systems without nvcc uses the equivalent PTX 7.5 kernels in
// cuda_ptx.hpp and cuda_ptx_batch.hpp.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void aether_ref_swiglu_f32(float* out, const float* gate, const float* up,
                                                 unsigned int n) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

extern "C" __global__ void aether_ref_kv_store_q8_0_batch(uint8_t* cache, const float* src,
                                                          unsigned int base_pos,
                                                          unsigned int kv_dim) {
  const unsigned int b = blockIdx.x;
  const unsigned int blk = blockIdx.y;
  const unsigned int lane = threadIdx.x;
  const unsigned int idx = b * kv_dim + blk * 32u + lane;
  const float val = src[idx];
  float amax = fabsf(val);
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
  }
  amax = __shfl_sync(0xffffffffu, amax, 0);
  const __half hscale = __float2half_rn(amax / 127.0f);
  const float scale = __half2float(hscale);
  const unsigned int blocks_per_pos = kv_dim >> 5;
  uint8_t* dst = cache + ((base_pos + b) * blocks_per_pos + blk) * 34u;
  if (lane == 0) {
    *reinterpret_cast<__half*>(dst) = hscale;
  }
  int q = (scale > 0.0f) ? __float2int_rn(val / scale) : 0;
  q = q > 127 ? 127 : (q < -127 ? -127 : q);
  reinterpret_cast<int8_t*>(dst + 2)[lane] = static_cast<int8_t>(q);
}
