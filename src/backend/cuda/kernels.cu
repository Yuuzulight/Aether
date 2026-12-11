// Reference CUDA C++ kernel sources for optional nvcc builds.
// Runtime execution on systems without nvcc uses the equivalent PTX kernels in cuda_ptx.hpp.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void aether_ref_swiglu_f32(float* out, const float* gate, const float* up,
                                                 unsigned int n) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}
