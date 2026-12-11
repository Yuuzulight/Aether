#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ void aether_hip_rms_norm_f32(
    const float* x, const float* w, float* out, uint32_t dim, float eps) {
  __shared__ float shared[256];
  uint32_t tid = threadIdx.x;
  float sq = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    float v = x[i];
    sq += v * v;
  }
  shared[tid] = sq;
  __syncthreads();
  for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) shared[tid] += shared[tid + s];
    __syncthreads();
  }
  float inv = rsqrtf(shared[0] / static_cast<float>(dim) + eps);
  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    out[i] = x[i] * inv * w[i];
  }
}

extern "C" __global__ void aether_hip_matvec_f32(
    const float* w, const float* x, float* out, uint32_t rows, uint32_t cols) {
  uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* rp = w + static_cast<uint64_t>(r) * cols;
  float acc = 0.0f;
  for (uint32_t c = 0; c < cols; ++c) acc += rp[c] * x[c];
  out[r] = acc;
}

extern "C" __global__ void aether_hip_swiglu_f32(
    const float* gate, const float* up, float* out, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}
