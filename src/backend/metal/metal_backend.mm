#include "aether/backend/metal_backend.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <vector>

#include "aether/core/dtype.hpp"

namespace aether {

struct MetalBackend::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLComputePipelineState> pso_rms = nil;
  id<MTLComputePipelineState> pso_rope = nil;
  id<MTLComputePipelineState> pso_matvec = nil;
  id<MTLComputePipelineState> pso_matvec_bf16 = nil;
  id<MTLComputePipelineState> pso_matvec_f16 = nil;
  id<MTLComputePipelineState> pso_add = nil;
  id<MTLComputePipelineState> pso_swiglu = nil;
  id<MTLComputePipelineState> pso_gqa = nil;
  id<MTLBuffer> scratch_buf = nil;
  NSUInteger scratch_bytes = 0;
};

namespace {

// Zero-copy shared-memory buffer creation on Apple Silicon Unified Memory.
id<MTLBuffer> alloc_shared_f32(id<MTLDevice> dev, std::span<const float> data) {
  const NSUInteger bytes = static_cast<NSUInteger>(std::max<size_t>(1, data.size()) * sizeof(float));
  id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (buf && !data.empty()) std::memcpy([buf contents], data.data(), data.size() * sizeof(float));
  return buf;
}

std::vector<float> tensor_to_f32(const TensorView& tv) {
  auto n_res = tv.numel();
  if (!n_res) return {};
  const size_t n = static_cast<size_t>(n_res.value());
  std::vector<float> out(n);
  if (tv.dtype == DType::F32) {
    std::memcpy(out.data(), tv.data, n * sizeof(float));
  } else if (tv.dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
  } else if (tv.dtype == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
  }
  return out;
}

const char* kMetalSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void aether_rms_norm_f32(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]], constant uint& dim [[buffer(3)]], constant float& eps [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {
  threadgroup float sh[256];
  float s = 0.0f;
  for (uint i = tid; i < dim; i += tg) s += x[i] * x[i];
  sh[tid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = tg / 2; st > 0; st >>= 1) { if (tid < st) sh[tid] += sh[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float inv = rsqrt(sh[0] / float(dim) + eps);
  for (uint i = tid; i < dim; i += tg) out[i] = x[i] * inv * w[i];
}
kernel void aether_rope_inplace_f32(device float* vec [[buffer(0)]], constant uint& nh [[buffer(1)]], constant uint& hd [[buffer(2)]], constant float& pos [[buffer(3)]], constant float& theta [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  uint half = hd / 2;
  if (gid >= nh * half) return;
  uint h = gid / half; uint i = gid % half;
  float ang = pos * pow(theta, -float(2 * i) / float(hd));
  float c = cos(ang); float s = sin(ang); uint b = h * hd;
  float x0 = vec[b + i]; float x1 = vec[b + i + half];
  vec[b + i] = x0 * c - x1 * s; vec[b + i + half] = x0 * s + x1 * c;
}
kernel void aether_matvec_f32(device const float* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]], constant uint& rows [[buffer(3)]], constant uint& cols [[buffer(4)]], uint r [[thread_position_in_grid]]) {
  if (r >= rows) return;
  device const float* rp = w + ulong(r) * cols; float acc = 0.0f;
  for (uint c = 0; c < cols; ++c) acc = fma(rp[c], x[c], acc);
  out[r] = acc;
}
kernel void aether_matvec_bf16(device const ushort* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]], constant uint& rows [[buffer(3)]], constant uint& cols [[buffer(4)]], uint r [[thread_position_in_grid]]) {
  if (r >= rows) return;
  device const ushort* rp = w + ulong(r) * cols; float acc = 0.0f;
  for (uint c = 0; c < cols; ++c) acc = fma(as_type<float>(uint(rp[c]) << 16), x[c], acc);
  out[r] = acc;
}
kernel void aether_matvec_f16(device const half* w [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]], constant uint& rows [[buffer(3)]], constant uint& cols [[buffer(4)]], uint r [[thread_position_in_grid]]) {
  if (r >= rows) return;
  device const half* rp = w + ulong(r) * cols; float acc = 0.0f;
  for (uint c = 0; c < cols; ++c) acc = fma(float(rp[c]), x[c], acc);
  out[r] = acc;
}
kernel void aether_add_inplace_f32(device float* dst [[buffer(0)]], device const float* src [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) { if (i < n) dst[i] += src[i]; }
kernel void aether_swiglu_f32(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* o [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) { if (i < n) { float x = g[i]; o[i] = (x / (1.0f + exp(-x))) * u[i]; } }
kernel void aether_gqa_attention_f32(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]], device const float* vc [[buffer(2)]], device float* out [[buffer(3)]], constant uint& nqh [[buffer(4)]], constant uint& nkvh [[buffer(5)]], constant uint& hd [[buffer(6)]], constant uint& sl [[buffer(7)]], uint qh [[thread_position_in_grid]]) {
  if (qh >= nqh) return;
  uint grp = max(1u, nqh / nkvh); uint kvh = min(nkvh - 1, qh / grp); float sc = rsqrt(float(hd)); uint st = nkvh * hd;
  float mx = -1e30f;
  for (uint t = 0; t < sl; ++t) { device const float* kp = kc + ulong(t)*st + ulong(kvh)*hd; float d = 0.0f; for (uint k=0;k<hd;++k) d += q[qh*hd+k]*kp[k]; mx = max(mx, d*sc); }
  float den = 0.0f; for (uint k=0;k<hd;++k) out[qh*hd+k]=0.0f;
  for (uint t = 0; t < sl; ++t) { device const float* kp = kc + ulong(t)*st + ulong(kvh)*hd; device const float* vp = vc + ulong(t)*st + ulong(kvh)*hd; float d=0.0f; for (uint k=0;k<hd;++k) d += q[qh*hd+k]*kp[k]; float w = exp(d*sc - mx); den += w; for (uint k=0;k<hd;++k) out[qh*hd+k] += w*vp[k]; }
  float inv = den > 0.0f ? (1.0f/den) : 0.0f; for (uint k=0;k<hd;++k) out[qh*hd+k] *= inv;
}
)";

}  // namespace

MetalBackend::~MetalBackend() = default;

std::vector<DeviceInfo> MetalBackend::probe_devices() {
  std::vector<DeviceInfo> out;
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev) {
      DeviceInfo info;
      info.type = DeviceType::Metal;
      info.name = [[dev name] UTF8String];
      info.vendor = "Apple";
      info.total_memory_bytes = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
      info.free_memory_bytes = info.total_memory_bytes;
      info.unified_memory = [dev hasUnifiedMemory];
      out.push_back(std::move(info));
    }
  }
  return out;
}

Result<std::unique_ptr<MetalBackend>> MetalBackend::create(int device_index) {
  if (device_index != 0) {
    return Status::err(ErrorCode::InvalidArgument, "Metal device_index out of range");
  }
  auto backend = std::unique_ptr<MetalBackend>(new MetalBackend());
  backend->impl_ = std::make_unique<Impl>();
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      return Status::err(ErrorCode::Unimplemented, "No Metal GPU device available");
    }
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kMetalSource];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
      return Status::err(ErrorCode::InternalError,
                         err ? [[err localizedDescription] UTF8String] : "Metal shader compile error");
    }
    auto mk_pso = [&](NSString* fn) -> id<MTLComputePipelineState> {
      id<MTLFunction> f = [lib newFunctionWithName:fn];
      return f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    };
    backend->impl_->device = dev;
    backend->impl_->queue = [dev newCommandQueue];
    backend->impl_->library = lib;
    backend->impl_->pso_rms = mk_pso(@"aether_rms_norm_f32");
    backend->impl_->pso_rope = mk_pso(@"aether_rope_inplace_f32");
    backend->impl_->pso_matvec = mk_pso(@"aether_matvec_f32");
    backend->impl_->pso_matvec_bf16 = mk_pso(@"aether_matvec_bf16");
    backend->impl_->pso_matvec_f16 = mk_pso(@"aether_matvec_f16");
    backend->impl_->pso_add = mk_pso(@"aether_add_inplace_f32");
    backend->impl_->pso_swiglu = mk_pso(@"aether_swiglu_f32");
    backend->impl_->pso_gqa = mk_pso(@"aether_gqa_attention_f32");
    backend->info_.type = DeviceType::Metal;
    backend->info_.name = [[dev name] UTF8String];
    backend->info_.vendor = "Apple";
    backend->info_.total_memory_bytes = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
    backend->info_.free_memory_bytes = backend->info_.total_memory_bytes;
    backend->info_.unified_memory = [dev hasUnifiedMemory];
  }
  return backend;
}

Status MetalBackend::rms_norm(std::span<float> out, std::span<const float> x,
                              const TensorView& weight, double eps) {
  @autoreleasepool {
    auto w32 = tensor_to_f32(weight);
    id<MTLBuffer> bx = alloc_shared_f32(impl_->device, x);
    id<MTLBuffer> bw = alloc_shared_f32(impl_->device, w32);
    id<MTLBuffer> bo = alloc_shared_f32(impl_->device, out);
    uint32_t dim = static_cast<uint32_t>(x.size());
    float eps_f = static_cast<float>(eps);
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_rms];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:bo offset:0 atIndex:2];
    [enc setBytes:&dim length:sizeof(dim) atIndex:3];
    [enc setBytes:&eps_f length:sizeof(eps_f) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(out.data(), [bo contents], out.size() * sizeof(float));
  }
  return Status::ok();
}

Status MetalBackend::rope_inplace(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                  int32_t pos, double rope_theta) {
  @autoreleasepool {
    id<MTLBuffer> bv = alloc_shared_f32(impl_->device, vec);
    uint32_t nh = static_cast<uint32_t>(num_heads);
    uint32_t hd = static_cast<uint32_t>(head_dim);
    float pos_f = static_cast<float>(pos);
    float theta_f = static_cast<float>(rope_theta);
    NSUInteger n = static_cast<NSUInteger>(nh * (hd / 2));
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_rope];
    [enc setBuffer:bv offset:0 atIndex:0];
    [enc setBytes:&nh length:sizeof(nh) atIndex:1];
    [enc setBytes:&hd length:sizeof(hd) atIndex:2];
    [enc setBytes:&pos_f length:sizeof(pos_f) atIndex:3];
    [enc setBytes:&theta_f length:sizeof(theta_f) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(vec.data(), [bv contents], vec.size() * sizeof(float));
  }
  return Status::ok();
}

Status MetalBackend::matvec(std::span<float> out, const TensorView& weight, std::span<const float> x) {
  @autoreleasepool {
    id<MTLComputePipelineState> pso = impl_->pso_matvec;
    id<MTLBuffer> bw = nil;
    if (weight.dtype == DType::BF16 && impl_->pso_matvec_bf16) {
      pso = impl_->pso_matvec_bf16;
      const NSUInteger bytes = static_cast<NSUInteger>(weight.byte_size);
      bw = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (bw) std::memcpy([bw contents], weight.data, bytes);
    } else if (weight.dtype == DType::F16 && impl_->pso_matvec_f16) {
      pso = impl_->pso_matvec_f16;
      const NSUInteger bytes = static_cast<NSUInteger>(weight.byte_size);
      bw = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (bw) std::memcpy([bw contents], weight.data, bytes);
    } else {
      auto w32 = tensor_to_f32(weight);
      bw = alloc_shared_f32(impl_->device, w32);
    }
    id<MTLBuffer> bx = alloc_shared_f32(impl_->device, x);
    id<MTLBuffer> bo = alloc_shared_f32(impl_->device, out);
    uint32_t rows = static_cast<uint32_t>(weight.shape[0]);
    uint32_t cols = static_cast<uint32_t>(weight.shape[1]);
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bw offset:0 atIndex:0];
    [enc setBuffer:bx offset:0 atIndex:1];
    [enc setBuffer:bo offset:0 atIndex:2];
    [enc setBytes:&rows length:sizeof(rows) atIndex:3];
    [enc setBytes:&cols length:sizeof(cols) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(out.data(), [bo contents], out.size() * sizeof(float));
  }
  return Status::ok();
}

Status MetalBackend::add_inplace(std::span<float> dst, std::span<const float> src) {
  @autoreleasepool {
    id<MTLBuffer> bd = alloc_shared_f32(impl_->device, dst);
    id<MTLBuffer> bs = alloc_shared_f32(impl_->device, src);
    uint32_t n = static_cast<uint32_t>(dst.size());
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_add];
    [enc setBuffer:bd offset:0 atIndex:0];
    [enc setBuffer:bs offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(dst.data(), [bd contents], dst.size() * sizeof(float));
  }
  return Status::ok();
}

Status MetalBackend::add_bias_inplace(std::span<float> dst, const TensorView& bias) {
  auto b32 = tensor_to_f32(bias);
  return add_inplace(dst, b32);
}

Status MetalBackend::swiglu(std::span<float> out, std::span<const float> gate, std::span<const float> up) {
  @autoreleasepool {
    id<MTLBuffer> bg = alloc_shared_f32(impl_->device, gate);
    id<MTLBuffer> bu = alloc_shared_f32(impl_->device, up);
    id<MTLBuffer> bo = alloc_shared_f32(impl_->device, out);
    uint32_t n = static_cast<uint32_t>(out.size());
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_swiglu];
    [enc setBuffer:bg offset:0 atIndex:0];
    [enc setBuffer:bu offset:0 atIndex:1];
    [enc setBuffer:bo offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(out.data(), [bo contents], out.size() * sizeof(float));
  }
  return Status::ok();
}

Status MetalBackend::gqa_attention(std::span<float> out, std::span<const float> q,
                                   std::span<const float> k_cache, std::span<const float> v_cache,
                                   int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                                   int32_t seq_len) {
  @autoreleasepool {
    id<MTLBuffer> bq = alloc_shared_f32(impl_->device, q);
    id<MTLBuffer> bk = alloc_shared_f32(impl_->device, k_cache);
    id<MTLBuffer> bv = alloc_shared_f32(impl_->device, v_cache);
    id<MTLBuffer> bo = alloc_shared_f32(impl_->device, out);
    uint32_t nqh = static_cast<uint32_t>(num_q_heads);
    uint32_t nkvh = static_cast<uint32_t>(num_kv_heads);
    uint32_t hd = static_cast<uint32_t>(head_dim);
    uint32_t sl = static_cast<uint32_t>(seq_len);
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->pso_gqa];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bk offset:0 atIndex:1];
    [enc setBuffer:bv offset:0 atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBytes:&nqh length:sizeof(nqh) atIndex:4];
    [enc setBytes:&nkvh length:sizeof(nkvh) atIndex:5];
    [enc setBytes:&hd length:sizeof(hd) atIndex:6];
    [enc setBytes:&sl length:sizeof(sl) atIndex:7];
    [enc dispatchThreads:MTLSizeMake(nqh, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::memcpy(out.data(), [bo contents], out.size() * sizeof(float));
  }
  return Status::ok();
}

Status MetalBackend::embed_lookup(std::span<float> out, const TensorView& embed_weight,
                                  int32_t token_id) {
  if (embed_weight.shape.size() != 2 || token_id < 0 || token_id >= embed_weight.shape[0]) {
    return Status::err(ErrorCode::BoundsError, "Metal embed_lookup token out of bounds");
  }
  const int64_t cols = embed_weight.shape[1];
  const auto row = embed_weight.row_bytes(token_id).value();
  if (embed_weight.dtype == DType::F32) {
    std::memcpy(out.data(), row, static_cast<size_t>(cols) * sizeof(float));
  } else if (embed_weight.dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(row);
    for (int64_t i = 0; i < cols; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(p[i]);
  } else if (embed_weight.dtype == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(row);
    for (int64_t i = 0; i < cols; ++i) out[static_cast<size_t>(i)] = f16_to_f32(p[i]);
  }
  return Status::ok();
}

Status MetalBackend::synchronize() { return Status::ok(); }

}  // namespace aether
