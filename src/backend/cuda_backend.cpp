#include "aether/backend/cuda_backend.hpp"
#include "aether/core/thread_pool.hpp"
#include "aether/memory/engram.hpp"
#include "aether/model/rope.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include "cuda/projection_ptx.hpp"
#include "cuda/rotated_kv.hpp"
#include "cuda/two_bit_ptx.hpp"
#include "aether/quant/trellis.hpp"
#include "cuda/mxfp4_ptx.hpp"
#include "aether/model/hybrid_attention.hpp"
#include <limits>
#include <mutex>
#include <thread>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "aether/backend/cuda_ptx.hpp"
#include "aether/backend/cuda_ptx_batch.hpp"
#include "aether/backend/cuda_ptx_engram.hpp"
#include "aether/backend/cuda_ptx_hybrid.hpp"
#include "aether/core/dtype.hpp"
#include "aether/quant/formats.hpp"

namespace aether {

namespace {

// The 5080 sweep found a crossover between 4M and 12M weights.
bool large_q4k(uint32_t rows, uint32_t cols) {
  return uint64_t(rows) * cols >= 12ull * 1024 * 1024;
}

// Wide Qwen3 projections showed no consistent gain from vector headers.
// 144-byte blocks preserve either alignment throughout a matrix.
bool vector_q4k_header(uint32_t cols) { return cols < 4096; }

int projection_index(uint32_t type) {
  return type == 2 ? 0 : type == 12 ? 1 : type == 14 ? 2 : -1;
}

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

Status upload_and_alloc(CudaDriver& drv, const void* src, size_t bytes, CuDevicePtr* out_ptr) {
  auto alloc = drv.mem_alloc(bytes);
  if (!alloc) return alloc.status();
  Status cp = drv.memcpy_htod(alloc.value(), src, bytes);
  if (!cp) {
    drv.mem_free(alloc.value());
    return cp;
  }
  *out_ptr = alloc.value();
  return Status::ok();
}

}  // namespace

Result<std::unique_ptr<CudaBackend>> CudaBackend::create(int device_ordinal) {
  auto& drv = CudaDriver::instance();
  if (!drv.available()) {
    return Status::err(ErrorCode::Unimplemented, "CUDA unavailable: " + drv.load_error());
  }
  auto props_res = drv.device_props(device_ordinal);
  if (!props_res) return props_res.status();

  auto ctx_res = drv.create_context(device_ordinal);
  if (!ctx_res) return ctx_res.status();

  auto backend = std::unique_ptr<CudaBackend>(new CudaBackend());
  backend->ordinal_ = device_ordinal;
  backend->props_ = props_res.value();
  backend->ctx_ = ctx_res.value();

  auto st_res = drv.create_stream();
  if (!st_res) return st_res.status();
  backend->stream_ = st_res.value();

  auto mod_res = drv.load_ptx((std::string(kAetherCudaPtx) + kTwoBitPtx).c_str());
  if (!mod_res) return mod_res.status();
  backend->mod_ = mod_res.value();

  const auto batch_ptx = std::string(kAetherCudaBatchPtx) + rotated_kv_ptx() + kMxFp4Ptx + q4k_decode_ptx() + q4k_decode_ptx(true)
                       + q4k_decode_ptx(false, false) + q4k_decode_ptx(true, false)
                       + q4k_decode_ptx(false, false, true);
  auto batch_res = drv.load_ptx(batch_ptx.c_str());
  if (!batch_res) return batch_res.status();
  backend->batch_mod_ = batch_res.value();

  const char* dp = std::getenv("AETHER_CUDA_DP4A");
  backend->enable_dp4a(dp && std::strcmp(dp, "1") == 0);

  auto hybrid_res = drv.load_ptx(kAetherCudaHybridPtx);
  if (!hybrid_res) return hybrid_res.status();
  backend->hybrid_mod_ = hybrid_res.value();

  auto engram_res = drv.load_ptx(kAetherCudaEngramPtx);
  if (!engram_res) return engram_res.status();
  backend->engram_mod_ = engram_res.value();

  auto load_fn = [&](CuFunction& dst, const char* name) -> Status {
    auto f = drv.get_function(backend->mod_, name);
    if (!f) return f.status();
    dst = f.value();
    return Status::ok();
  };
  auto load_batch_fn = [&](CuFunction& dst, const char* name) -> Status {
    auto f = drv.get_function(backend->batch_mod_, name);
    if (!f) return f.status();
    dst = f.value();
    return Status::ok();
  };
  auto load_hybrid_fn = [&](CuFunction& dst, const char* name) -> Status {
    auto f = drv.get_function(backend->hybrid_mod_, name);
    if (!f) return f.status();
    dst = f.value();
    return Status::ok();
  };
  auto load_engram_fn = [&](CuFunction& dst, const char* name) -> Status {
    auto f = drv.get_function(backend->engram_mod_, name);
    if (!f) return f.status();
    dst = f.value();
    return Status::ok();
  };

  Status st = load_fn(backend->fn_rms_f32_, "rms_norm_f32");
  if (st) st = load_fn(backend->fn_rms_bf16_, "rms_norm_bf16");
  if (st) st = load_fn(backend->fn_rms_f16_, "rms_norm_f16");
  if (st) st = load_fn(backend->fn_rope_f32_, "rope_inplace_f32");
  if (st) st = load_fn(backend->fn_mv_f32_, "matvec_f32");
  if (st) st = load_fn(backend->fn_mv_bf16_, "matvec_bf16");
  if (st) st = load_fn(backend->fn_mv_f16_, "matvec_f16");
  if (st) st = load_fn(backend->fn_mv_aq8_, "matvec_aq8_0");
  if (st) st = load_fn(backend->two_bit_, "packed_two_bit");
  if (st) st = load_fn(backend->fn_mv_aq2_, "matvec_aq2_0");
  if (st) st = load_fn(backend->fn_mv_aq4_, "matvec_aq4_0");
  if (st) st = load_fn(backend->fn_add_f32_, "add_inplace_f32");
  if (st) st = load_fn(backend->fn_bias_bf16_, "add_bias_bf16");
  if (st) st = load_fn(backend->fn_bias_f16_, "add_bias_f16");
  if (st) st = load_fn(backend->fn_swiglu_f32_, "swiglu_f32");
  if (st) st = load_fn(backend->fn_emb_f32_, "embed_lookup_f32");
  if (st) st = load_fn(backend->fn_emb_bf16_, "embed_lookup_bf16");
  if (st) st = load_fn(backend->fn_emb_f16_, "embed_lookup_f16");
  if (st) st = load_fn(backend->fn_gqa_f32_, "gqa_attention_f32");
  if (st) st = load_batch_fn(backend->fn_group_q4k_, "group_q4k");
  if (st) st = load_batch_fn(backend->fn_mv_q4k_unrolled_, "matvec_q4k_unrolled");
  if (st) st = load_batch_fn(backend->fn_mv_q4k_scalar_, "matvec_q4k_unrolled_scalar");
  if (st) st = load_batch_fn(backend->fn_group_q4k_scalar_, "group_q4k_scalar");
  if (st) st = load_batch_fn(backend->fn_mv_mxfp4_, "matvec_mxfp4");
  if (st) st = load_batch_fn(backend->fn_mv_q5k_, "matvec_q5k_scalar");
  if (st) st = load_batch_fn(backend->fn_mv_q4k_, "matvec_gguf_q4_k");
  if (st) st = load_batch_fn(backend->fn_mv_q6k_, "matvec_gguf_q6_k");
  if (st) st = load_batch_fn(backend->fn_rope_batch_, "rope_batch_f32");
  if (st) st = load_batch_fn(backend->fn_bias_batch_f32_, "add_bias_batch_f32");
  if (st) st = load_batch_fn(backend->fn_bias_batch_bf16_, "add_bias_batch_bf16");
  if (st) st = load_batch_fn(backend->fn_bias_batch_f16_, "add_bias_batch_f16");
  if (st) st = load_batch_fn(backend->fn_kv_store_batch_f32_, "kv_store_batch_f32");
  if (st) st = load_batch_fn(backend->fn_store_rotated_, "kv_store_rotated");
  if (st) st = load_batch_fn(backend->fn_gqa_rotated_, "gqa_rotated");
  if (st) st = load_batch_fn(backend->fn_gqa_rotated_aq4_256_, "gqa_rotated_aq4_256");
  if (st) st = load_batch_fn(backend->fn_kv_store_q8_batch_, "kv_store_q8_0_batch");
  if (st) st = load_batch_fn(backend->fn_gqa_q8_, "gqa_attention_kv_q8_0");
  if (st) st = load_batch_fn(backend->fn_gqa_prefill_f32_, "gqa_attention_prefill_f32");
  if (st) st = load_batch_fn(backend->fn_gemm_f32_, "gemm_f32_b8");
  if (st) st = load_batch_fn(backend->fn_gemm_bf16_, "gemm_bf16_b8");
  if (st) st = load_batch_fn(backend->fn_gemm_f16_, "gemm_f16_b8");
  if (st) st = load_batch_fn(backend->fn_gemm_aq8_, "gemm_aq8_0_b8");
  if (st) st = load_batch_fn(backend->fn_gemm_aq4_, "gemm_aq4_0_b8");
  if (st) st = load_batch_fn(backend->fn_gemm_q4k_, "gemm_gguf_q4_k_b8");
  if (st) st = load_batch_fn(backend->fn_gemm_q6k_, "gemm_gguf_q6_k_b8");
  if (st) st = load_hybrid_fn(backend->fn_rope_partial_, "rope_partial_f32");
  if (st) st = load_hybrid_fn(backend->fn_split_q_gate_, "split_q_gate_f32");
  if (st) st = load_hybrid_fn(backend->fn_mul_sigmoid_, "mul_sigmoid_inplace_f32");
  if (st) st = load_hybrid_fn(backend->fn_conv1d_silu_, "conv1d_silu_step_f32");
  if (st) st = load_hybrid_fn(backend->fn_gated_delta_, "gated_delta_step_f32");
  if (st) st = load_hybrid_fn(backend->fn_rmsnorm_silu_, "rmsnorm_silu_gate_f32");
  if (st) st = load_engram_fn(backend->fn_shared_gate_, "shared_gate_f32");
  if (st) st = load_engram_fn(backend->fn_axpy_f32_, "axpy_f32");
  if (st) st = load_engram_fn(backend->fn_engram_gate_dot_, "engram_gate_dot_f32");
  if (st) st = load_engram_fn(backend->fn_engram_scale_ptr_, "engram_scale_ptr_f32");
  if (st) st = load_engram_fn(backend->fn_engram_shortconv_silu_add_, "engram_shortconv_silu_add_f32");
  if (!st) return st;

  return backend;
}

CudaBackend::~CudaBackend() {
  auto& drv = CudaDriver::instance();
  if (ctx_) drv.set_current_context(ctx_);
  if (engram_mod_) drv.unload_module(engram_mod_);
  if (hybrid_mod_) drv.unload_module(hybrid_mod_);
  if (packed_x_) drv.mem_free(packed_x_);
  if (projection_mod_) drv.unload_module(projection_mod_);
  if (batch_mod_) drv.unload_module(batch_mod_);
  if (mod_) drv.unload_module(mod_);
  if (stream_) drv.destroy_stream(stream_);
  if (ctx_) drv.destroy_context(ctx_);
}

DeviceInfo CudaBackend::device_info() const {
  DeviceInfo info;
  info.type = DeviceType::Cuda;
  info.name = props_.name + " (sm_" + std::to_string(props_.sm_major) +
              std::to_string(props_.sm_minor) + ")";
  info.vendor = "NVIDIA";
  info.total_memory_bytes = props_.total_mem_bytes;
  auto mem = CudaDriver::instance().mem_info();
  info.free_memory_bytes = mem ? mem.value().first : 0;
  info.unified_memory = false;
  return info;
}

Result<CuDevicePtr> CudaBackend::upload_bytes(const void* data, size_t bytes) {
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr ptr = 0;
  Status st = upload_and_alloc(drv, data, bytes, &ptr);
  if (!st) return st;
  return ptr;
}

Status CudaBackend::free_device(CuDevicePtr ptr) {
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  return drv.mem_free(ptr);
}

Status CudaBackend::launch_rms_norm(CuDevicePtr d_out, CuDevicePtr d_x, CuDevicePtr d_w,
                                    DType w_dtype, uint32_t num_vecs, uint32_t n, double eps) {
  CuFunction fn = nullptr;
  if (w_dtype == DType::F32) fn = fn_rms_f32_;
  else if (w_dtype == DType::BF16) fn = fn_rms_bf16_;
  else if (w_dtype == DType::F16) fn = fn_rms_f16_;
  else return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA rms_norm weight dtype");
  void* params[] = {&d_out, &d_x, &d_w, &n, &eps};
  return CudaDriver::instance().launch_kernel(fn, num_vecs, 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_rope_inplace(CuDevicePtr d_vec, CuDevicePtr d_cs_row,
                                        uint32_t num_heads, uint32_t head_dim) {
  const uint32_t pairs = num_heads * (head_dim / 2);
  void* params[] = {&d_vec, &d_cs_row, &num_heads, &head_dim};
  return CudaDriver::instance().launch_kernel(
      fn_rope_f32_, ceil_div(pairs, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_matvec(CuDevicePtr d_out, CuDevicePtr d_w, DType w_dtype,
                                  CuDevicePtr d_x, uint32_t out_dim, uint32_t in_dim) {
  CuFunction fn = nullptr;
  if (w_dtype == DType::F32) fn = fn_mv_f32_;
  else if (w_dtype == DType::BF16) fn = fn_mv_bf16_;
  else if (w_dtype == DType::F16) fn = fn_mv_f16_;
  else return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA matvec weight dtype");
  void* params[] = {&d_out, &d_w, &d_x, &out_dim, &in_dim};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(out_dim, 8), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_matvec_quant(CuDevicePtr d_out, CuDevicePtr d_w, bool is_aq4,
                                        CuDevicePtr d_x, uint32_t out_dim, uint32_t in_dim) {
  if ((in_dim % 32) != 0) {
    return Status::err(ErrorCode::InvalidArgument, "Quantized CUDA matvec requires in_dim % 32 == 0");
  }
  if (is_aq4 && dp4a_ && in_dim >= 128) return launch_dp4a(d_out, d_w, 2, d_x, out_dim, in_dim);
  CuFunction fn = is_aq4 ? fn_mv_aq4_ : fn_mv_aq8_;
  void* params[] = {&d_out, &d_w, &d_x, &out_dim, &in_dim};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(out_dim, 8), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::validate_two_bit_weights(TwoBit format, int64_t rows, int64_t cols,
                                              TwoBitBuffers buffers) {
  if (rows <= 0 || cols <= 0 || rows > INT32_MAX || cols > INT32_MAX ||
      buffers.rows != rows || buffers.cols != cols ||
      (format != TwoBit::AQ2_0 && format != TwoBit::FWHT256))
    return Status::err(ErrorCode::BoundsError, "Invalid two-bit tensor shape");
  // With both dimensions bounded by INT32_MAX even a padded matrix fits uint64_t.
  const uint64_t stride = format == TwoBit::AQ2_0 ? ((cols + 31) / 32) * 12
                                                  : ((cols + 255) / 256) * kTrellisBlockBytes;
  if (stride * rows != buffers.weights)
    return Status::err(ErrorCode::BoundsError, "Invalid packed tensor byte count");
  return Status::ok();
}

Status CudaBackend::launch_two_bit_batch(TwoBit format, uint32_t batch, uint32_t rows,
                                         uint32_t cols, CuDevicePtr w, CuDevicePtr y,
                                         CuDevicePtr x, TwoBitBuffers buffers) {
  auto st = validate_two_bit_weights(format, rows, cols, buffers);
  if (!st) return st;
  const uint64_t step_y = uint64_t(rows) * 4, step_x = uint64_t(cols) * 4;
  if (!batch || !x || !y || !w || batch > buffers.output / step_y ||
      batch > buffers.input / step_x || w > UINT64_MAX - buffers.weights ||
      y > UINT64_MAX - step_y * batch || x > UINT64_MAX - step_x * batch)
    return Status::err(ErrorCode::BoundsError, "Invalid two-bit batch range");
  // Check all rows before the first enqueue, including cross-token overlaps.
  const auto end_y = y + step_y * batch, end_x = x + step_x * batch;
  if ((y < end_x && x < end_y) || (w < end_y && y < w + buffers.weights) ||
      (w < end_x && x < w + buffers.weights))
    return Status::err(ErrorCode::BoundsError, "Overlapping two-bit batch");
  for (uint32_t i = 0; i < batch; ++i) {
    st = launch_two_bit(format, rows, cols, w, buffers.weights,
                        y + i * step_y, buffers.output - i * step_y,
                        x + i * step_x, buffers.input - i * step_x);
    if (!st) return st;
  }
  return Status::ok();
}

Status CudaBackend::launch_two_bit(TwoBit format, uint32_t rows, uint32_t cols,
                                    CuDevicePtr weights, size_t weight_bytes,
                                    CuDevicePtr out, size_t out_bytes,
                                    CuDevicePtr x, size_t x_bytes) {
  static_assert(kTrellisBlockBytes == 72);
  uint32_t fwht = format == TwoBit::FWHT256;
  if ((!fwht && format != TwoBit::AQ2_0) || !rows || !cols ||
      rows > INT32_MAX || cols > INT32_MAX || !weights || !out ||
      weights % (fwht ? 4 : 2) || out % 4 || x % 4 || (!x && x_bytes))
    return Status::err(ErrorCode::InvalidArgument, "Invalid two-bit launch");
  uint32_t stride = fwht ? ceil_div(cols, 256) * 72 : ceil_div(cols, 32) * 12;
  const uint64_t w = uint64_t(rows) * stride;
  const uint64_t y = uint64_t(rows) * (x ? 1 : cols) * 4;
  const uint64_t v = x ? uint64_t(cols) * 4 : 0;
  if (w > weight_bytes || y > out_bytes || v > x_bytes ||
      weights > UINT64_MAX - w || out > UINT64_MAX - y || x > UINT64_MAX - v ||
      (weights < out + y && out < weights + w) ||
      (x && ((x < out + y && out < x + v) || (x < weights + w && weights < x + v))))
    return Status::err(ErrorCode::BoundsError, "Invalid two-bit buffer range");
  void* args[] = {&weights, &out, &x, &cols, &stride, &fwht};
  return CudaDriver::instance().launch_kernel(two_bit_, rows, 1, 1, 256, 1, 1, 0, stream_, args);
}

Status CudaBackend::launch_matvec_gguf(CuDevicePtr d_out, CuDevicePtr d_w, uint32_t ggml_type,
                                       CuDevicePtr d_x, uint32_t out_dim, uint32_t in_dim,
                                       TwoBitBuffers buffers) {
  CuFunction fn = nullptr;
  if (ggml_type == kFwht256)
    return launch_two_bit_batch(TwoBit::FWHT256, 1, out_dim, in_dim, d_w, d_out, d_x, buffers);
  if (in_dim == 0 || in_dim % (ggml_type >= 12 && ggml_type <= 14 ? 256 : 32))
    return Status::err(ErrorCode::InvalidArgument, "Incomplete GGUF block");
  if (dp4a_ && projection_index(ggml_type) >= 0 && in_dim >= 128)
    return launch_dp4a(d_out, d_w, ggml_type, d_x, out_dim, in_dim);
  if (ggml_type == ExpertTypes::aq2) {
    // The scale and minimum are loaded directly with ld.global.b16.
    if (d_w & 1)
      return Status::err(ErrorCode::InvalidArgument, "AQ2_0 weights require 2-byte alignment");
    fn = fn_mv_aq2_;
  } else if (ggml_type == 2) fn = fn_mv_aq4_;
  else if (ggml_type == 8) fn = fn_mv_aq8_;
  else if (ggml_type == 12) {
    if (d_w & 3) fn = fn_mv_q4k_;
    else if (!(d_w & 15) && vector_q4k_header(in_dim)) fn = fn_mv_q4k_unrolled_;
    else fn = fn_mv_q4k_scalar_;
  }
  else if (ggml_type == 39) fn = fn_mv_mxfp4_;
  else if (ggml_type == 13) {
    if (d_w & 3) return Status::err(ErrorCode::InvalidArgument, "Q5_K requires 4-byte alignment");
    fn = fn_mv_q5k_;
  } else if (ggml_type == 14) fn = fn_mv_q6k_;
  else return Status::err(ErrorCode::Unimplemented, "Unsupported GGUF CUDA weight type");
  void* params[] = {&d_out, &d_w, &d_x, &out_dim, &in_dim};
  // Spread narrow expert projections across more SMs without changing
  // weight layout, arithmetic or the eight-warp launch for larger matrices.
  const uint32_t warps = fn == fn_mv_q4k_unrolled_ && out_dim <= 1024 ? 2 : 8;
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(out_dim, warps), 1, 1, 32 * warps, 1, 1, 0, stream_, params);
}

// Called under projection_mutex_. Keep optional JIT cost off the default path.
Status CudaBackend::load_projections() {
  if (projection_mod_) return Status::ok();
  auto& drv = CudaDriver::instance();
  auto proj = drv.load_ptx(projection_ptx().c_str());
  if (!proj) return proj.status();

  auto pack = drv.get_function(proj.value(), "pack_x");
  if (!pack) {
    drv.unload_module(proj.value());
    return pack.status();
  }
  pack_ = pack.value();
  for (uint32_t type : {2u, 12u, 14u}) {
    int index = 0;
    for (int b : {1, 32, 64}) {
      auto name = "proj_" + std::to_string(type) + "_" + std::to_string(b);
      auto fn = drv.get_function(proj.value(), name.c_str());
      if (!fn) {
        drv.unload_module(proj.value());
        return fn.status();
      }
      projections_[projection_index(type)][index++] = fn.value();
    }
  }
  projection_mod_ = proj.value();
  return Status::ok();
}

Status CudaBackend::launch_dp4a(CuDevicePtr out, CuDevicePtr w, uint32_t type, CuDevicePtr x,
                                 uint32_t rows, uint32_t cols) {
  auto& drv = CudaDriver::instance();
  // Keep pack and dot adjacent on the stream when reusing activation scratch.
  std::lock_guard lock(projection_mutex_);
  auto loaded = load_projections();
  if (!loaded) return loaded;
  const size_t bytes = size_t(cols / 32) * 36;
  if (bytes > packed_bytes_) {
    auto mem = drv.mem_alloc(bytes);
    if (!mem) return mem.status();
    if (packed_x_) drv.mem_free(packed_x_);
    packed_x_ = mem.value();
    packed_bytes_ = bytes;
  }
  void* pack_args[] = {&packed_x_, &x};
  auto st = drv.launch_kernel(pack_, cols / 32, 1, 1, 32, 1, 1, 0, stream_, pack_args);
  if (!st) return st;
  void* args[] = {&out, &w, &packed_x_, &rows, &cols};
  st = drv.launch_kernel(projections_[projection_index(type)][0], ceil_div(rows, 8),
                           1, 1, 256, 1, 1, 0, stream_, args);
  if (st) ++dp4a_launches_;
  return st;
}

Status CudaBackend::launch_projection(CuDevicePtr out, CuDevicePtr w, DType dtype, QuantFormat fmt,
                                      uint32_t type, bool gguf, CuDevicePtr x,
                                      uint32_t batch, uint32_t rows, uint32_t cols,
                                      TwoBitBuffers buffers) {
  if ((!gguf && fmt == QuantFormat::AQ2_0) ||
      (gguf && (type == kFwht256 || type == ExpertTypes::aq2)))
    return launch_two_bit_batch(gguf && type == kFwht256 ? TwoBit::FWHT256 : TwoBit::AQ2_0,
                                batch, rows, cols, w, out, x, buffers);
  auto index = projection_index(gguf ? type : fmt == QuantFormat::AQ4_0 ? 2 : 0);
  if (!batch || !rows || !cols || (index >= 0 && cols % (index ? 256 : 32)))
    return Status::err(ErrorCode::InvalidArgument, "Invalid projection dimensions");
  while (batch) {
    uint32_t b = std::min(batch, 8u);
    if (index >= 0 && batch >= 64) b = 64;
    else if (index >= 0 && batch >= 32 && !(index == 1 && large_q4k(rows, cols))) b = 32;
    Status st;
    if (b >= 32) {
      std::lock_guard lock(projection_mutex_);
      st = load_projections();
      if (!st) return st;
      void* args[] = {&out, &w, &x, &rows, &cols};
      st = CudaDriver::instance().launch_kernel(projections_[index][b == 32 ? 1 : 2],
          ceil_div(rows, 8), 1, 1, 256, 1, 1, 0, stream_, args);
    } else {
      st = launch_gemm_b8(out, w, dtype, fmt, type, gguf, x, b, rows, cols);
    }
    if (!st) return st;
    // Count successful batched launches only. A singleton uses matvec.
    if (b == 64) ++b64_launches_;
    else if (b == 32) ++b32_launches_;
    else if (b > 1 && !(gguf && (type == 13 || type == 39)))
      ++b8_launches_;
    batch -= b;
    out += size_t(b) * rows * sizeof(float);
    x += size_t(b) * cols * sizeof(float);
  }
  return Status::ok();
}

Status CudaBackend::launch_gemm_b8(CuDevicePtr d_out, CuDevicePtr d_w, DType w_dtype,
                                   QuantFormat qfmt, uint32_t ggml_type, bool is_gguf_quant,
                                   CuDevicePtr d_x, uint32_t batch, uint32_t out_dim,
                                   uint32_t in_dim, TwoBitBuffers buffers) {
  if (batch == 0 || batch > 8) {
    return Status::err(ErrorCode::InvalidArgument, "GEMM b8 batch must be in 1..8");
  }
  if ((!is_gguf_quant && qfmt == QuantFormat::AQ2_0) ||
      (is_gguf_quant && (ggml_type == kFwht256 || ggml_type == ExpertTypes::aq2)))
    return launch_two_bit_batch(is_gguf_quant && ggml_type == kFwht256
                                    ? TwoBit::FWHT256 : TwoBit::AQ2_0,
                                batch, out_dim, in_dim, d_w, d_out, d_x, buffers);
  if (is_gguf_quant && (ggml_type == 13 || ggml_type == 39)) {
    // Reuse the packed decode kernel for each prefill token.
    for (uint32_t i = 0; i < batch; ++i) {
      auto st = launch_matvec_gguf(d_out, d_w, ggml_type, d_x, out_dim, in_dim);
      if (!st) return st;
      d_out += size_t(out_dim) * sizeof(float);
      d_x += size_t(in_dim) * sizeof(float);
    }
    return Status::ok();
  }
  if (batch == 1) {
    if (is_gguf_quant) return launch_matvec_gguf(d_out, d_w, ggml_type, d_x, out_dim, in_dim);
    if (qfmt == QuantFormat::AQ8_0 || qfmt == QuantFormat::AQ4_0) {
      return launch_matvec_quant(d_out, d_w, qfmt == QuantFormat::AQ4_0, d_x, out_dim, in_dim);
    }
    return launch_matvec(d_out, d_w, w_dtype, d_x, out_dim, in_dim);
  }
  CuFunction fn = nullptr;
  if (is_gguf_quant) {
    if (ggml_type == 2) fn = fn_gemm_aq4_;
    else if (ggml_type == 8) fn = fn_gemm_aq8_;
    else if (ggml_type == 12) fn = fn_gemm_q4k_;
    else if (ggml_type == 14) fn = fn_gemm_q6k_;
    else return Status::err(ErrorCode::Unimplemented, "Unsupported GGUF CUDA GEMM weight type");
  } else if (qfmt == QuantFormat::AQ8_0) {
    fn = fn_gemm_aq8_;
  } else if (qfmt == QuantFormat::AQ4_0) {
    fn = fn_gemm_aq4_;
  } else if (w_dtype == DType::F32) {
    fn = fn_gemm_f32_;
  } else if (w_dtype == DType::BF16) {
    fn = fn_gemm_bf16_;
  } else if (w_dtype == DType::F16) {
    fn = fn_gemm_f16_;
  } else {
    return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA GEMM dtype");
  }
  void* params[] = {&d_out, &d_w, &d_x, &batch, &out_dim, &in_dim};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(out_dim, 8), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_rope_batch(CuDevicePtr d_vec, CuDevicePtr d_cs_table, uint32_t base_pos,
                                      uint32_t batch, uint32_t num_heads, uint32_t head_dim) {
  void* params[] = {&d_vec, &d_cs_table, &base_pos, &num_heads, &head_dim};
  return CudaDriver::instance().launch_kernel(
      fn_rope_batch_, batch, num_heads, 1, 128, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_add_bias_batch(CuDevicePtr d_dst, CuDevicePtr d_bias, DType b_dtype,
                                          uint32_t batch, uint32_t dim) {
  CuFunction fn = nullptr;
  if (b_dtype == DType::F32) fn = fn_bias_batch_f32_;
  else if (b_dtype == DType::BF16) fn = fn_bias_batch_bf16_;
  else if (b_dtype == DType::F16) fn = fn_bias_batch_f16_;
  else return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA bias batch dtype");
  uint32_t total = batch * dim;
  void* params[] = {&d_dst, &d_bias, &total, &dim};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(total, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_kv_store_batch(CuDevicePtr d_cache, CuDevicePtr d_src,
                                          uint32_t base_pos, uint32_t batch, uint32_t kv_dim,
                                          CudaKV mode, CuDevicePtr pos, uint32_t hd) {
  if (mode == CudaKV::AQ4 || mode == CudaKV::F16) {
    if (!batch || !hd || !kv_dim || kv_dim % hd || pos ||
        batch > UINT32_MAX / kv_dim || base_pos > UINT32_MAX - batch ||
        (kv_dim / hd) * ((hd + 31ull) / 32) > 65535)
      return Status::err(ErrorCode::InvalidArgument, "Invalid packed KV store shape");
    uint32_t half = mode == CudaKV::F16;
    void* params[] = {&d_cache, &d_src, &base_pos, &kv_dim, &hd, &half};
    return CudaDriver::instance().launch_kernel(fn_store_rotated_, batch,
        (kv_dim / hd) * ceil_div(hd, 32), 1, 32, 1, 1, 0, stream_, params);
  }
  if (mode == CudaKV::AQ8) {
    if ((kv_dim % 32) != 0) {
      return Status::err(ErrorCode::InvalidArgument, "Q8_0 KV cache requires kv_dim % 32 == 0");
    }
    void* params[] = {&d_cache, &d_src, &base_pos, &kv_dim};
    return CudaDriver::instance().launch_kernel(
        fn_kv_store_q8_batch_, batch, kv_dim / 32, 1, 32, 1, 1, 0, stream_, params);
  }
  void* params[] = {&d_cache, &d_src, &base_pos, &kv_dim, &pos};
  return CudaDriver::instance().launch_kernel(
      fn_kv_store_batch_f32_, batch, ceil_div(kv_dim, 256), 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_gqa_prefill(CuDevicePtr d_out, CuDevicePtr d_q, CuDevicePtr d_k,
                                       CuDevicePtr d_v, CuDevicePtr d_scores,
                                       uint32_t scores_stride, uint32_t base_pos, uint32_t batch,
                                       uint32_t num_q_heads, uint32_t num_kv_heads,
                                       uint32_t head_dim, float scale, CudaKV mode) {
  if (mode == CudaKV::AQ4 || mode == CudaKV::F16) {
    if (!batch || !head_dim || !num_kv_heads || !num_q_heads || num_q_heads % num_kv_heads ||
        batch > scores_stride || base_pos > scores_stride - batch ||
        batch > INT32_MAX / num_q_heads || num_kv_heads * ((head_dim + 31ull) / 32) > 65535)
      return Status::err(ErrorCode::InvalidArgument, "Invalid packed GQA shape");
    uint32_t half = mode == CudaKV::F16;
    void* params[] = {&d_out, &d_q, &d_k, &d_v, &base_pos, &num_q_heads,
                      &num_kv_heads, &head_dim, &scale, &half};
    const auto fn = !half && head_dim == 256 ? fn_gqa_rotated_aq4_256_ : fn_gqa_rotated_;
    return CudaDriver::instance().launch_kernel(fn, batch * num_q_heads,
        ceil_div(head_dim, 32), 1, 32, 1, 1, 0, stream_, params);
  }
  CuFunction fn = mode == CudaKV::AQ8 ? fn_gqa_q8_ : fn_gqa_prefill_f32_;
  void* params[] = {&d_out, &d_q, &d_k, &d_v, &d_scores, &scores_stride,
                    &base_pos, &num_q_heads, &num_kv_heads, &head_dim, &scale};
  return CudaDriver::instance().launch_kernel(
      fn, batch * num_q_heads, 1, 1, 128, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_add_inplace(CuDevicePtr d_dst, CuDevicePtr d_src, uint32_t n) {
  void* params[] = {&d_dst, &d_src, &n};
  return CudaDriver::instance().launch_kernel(
      fn_add_f32_, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_add_bias_inplace(CuDevicePtr d_dst, CuDevicePtr d_bias, DType b_dtype,
                                            uint32_t n) {
  CuFunction fn = nullptr;
  if (b_dtype == DType::F32) fn = fn_add_f32_;
  else if (b_dtype == DType::BF16) fn = fn_bias_bf16_;
  else if (b_dtype == DType::F16) fn = fn_bias_f16_;
  else return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA bias dtype");
  void* params[] = {&d_dst, &d_bias, &n};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_swiglu(CuDevicePtr d_out, CuDevicePtr d_gate, CuDevicePtr d_up,
                                  uint32_t n) {
  void* params[] = {&d_out, &d_gate, &d_up, &n};
  return CudaDriver::instance().launch_kernel(
      fn_swiglu_f32_, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_embed_lookup(CuDevicePtr d_out, CuDevicePtr d_tbl, DType t_dtype,
                                        uint32_t row, uint32_t n) {
  CuFunction fn = nullptr;
  if (t_dtype == DType::F32) fn = fn_emb_f32_;
  else if (t_dtype == DType::BF16) fn = fn_emb_bf16_;
  else if (t_dtype == DType::F16) fn = fn_emb_f16_;
  else return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA embed dtype");
  void* params[] = {&d_out, &d_tbl, &row, &n};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_gqa_attention(CuDevicePtr d_out, CuDevicePtr d_q, CuDevicePtr d_k,
                                         CuDevicePtr d_v, CuDevicePtr d_scores,
                                         uint32_t scores_stride, uint32_t num_q_heads,
                                         uint32_t num_kv_heads, uint32_t head_dim,
                                         uint32_t seq_len, float scale, CuDevicePtr pos) {
  void* params[] = {&d_out, &d_q, &d_k, &d_v, &d_scores, &scores_stride,
                    &num_q_heads, &num_kv_heads, &head_dim, &seq_len, &scale, &pos};
  return CudaDriver::instance().launch_kernel(
      fn_gqa_f32_, num_q_heads, 1, 1, 128, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_rope_partial(CuDevicePtr d_vec, CuDevicePtr d_cs_row, uint32_t num_heads,
                                        uint32_t head_dim, uint32_t rotary_dim, CuDevicePtr pos) {
  const uint32_t pairs = num_heads * (rotary_dim / 2);
  void* params[] = {&d_vec, &d_cs_row, &num_heads, &head_dim, &rotary_dim, &pos};
  return CudaDriver::instance().launch_kernel(
      fn_rope_partial_, ceil_div(pairs, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_split_q_gate(CuDevicePtr d_q, CuDevicePtr d_gate, CuDevicePtr d_q_gate,
                                        uint32_t num_heads, uint32_t head_dim) {
  const uint32_t total = num_heads * head_dim;
  void* params[] = {&d_q, &d_gate, &d_q_gate, &num_heads, &head_dim};
  return CudaDriver::instance().launch_kernel(
      fn_split_q_gate_, ceil_div(total, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_mul_sigmoid_inplace(CuDevicePtr d_dst, CuDevicePtr d_gate, uint32_t n) {
  void* params[] = {&d_dst, &d_gate, &n};
  return CudaDriver::instance().launch_kernel(
      fn_mul_sigmoid_, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_conv1d_silu_step(CuDevicePtr d_qkv, CuDevicePtr d_state, CuDevicePtr d_w,
                                            uint32_t conv_dim, uint32_t conv_kernel) {
  void* params[] = {&d_qkv, &d_state, &d_w, &conv_dim, &conv_kernel};
  return CudaDriver::instance().launch_kernel(
      fn_conv1d_silu_, ceil_div(conv_dim, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_gated_delta_step(CuDevicePtr d_out, CuDevicePtr d_s, CuDevicePtr d_qkv,
                                            CuDevicePtr d_alpha, CuDevicePtr d_beta, CuDevicePtr d_ssma,
                                            CuDevicePtr d_dt, uint32_t kh, uint32_t vh, uint32_t hd, uint32_t grouped) {
  void* params[] = {&d_out, &d_s, &d_qkv, &d_alpha, &d_beta, &d_ssma, &d_dt, &kh, &vh, &hd, &grouped};
  return CudaDriver::instance().launch_kernel(
      fn_gated_delta_, vh, 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_rmsnorm_silu_gate(CuDevicePtr d_out, CuDevicePtr d_z, CuDevicePtr d_w,
                                             uint32_t num_heads, uint32_t head_dim, double eps) {
  void* params[] = {&d_out, &d_z, &d_w, &head_dim, &eps};
  return CudaDriver::instance().launch_kernel(
      fn_rmsnorm_silu_, num_heads, 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_shared_gate(CuDevicePtr dst, CuDevicePtr scalar, uint32_t n) {
  void* params[] = {&dst, &scalar, &n};
  return CudaDriver::instance().launch_kernel(
      fn_shared_gate_, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_axpy(CuDevicePtr d_dst, CuDevicePtr d_src, float scale, uint32_t n) {
  void* params[] = {&d_dst, &d_src, &scale, &n};
  return CudaDriver::instance().launch_kernel(
      fn_axpy_f32_, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_engram_gate_dot(CuDevicePtr d_alpha_out, CuDevicePtr d_h_norm,
                                           CuDevicePtr d_k_norm, uint32_t n, float inv_sqrt_d,
                                           uint32_t use_sqrt_gate) {
  void* params[] = {&d_alpha_out, &d_h_norm, &d_k_norm, &n, &inv_sqrt_d, &use_sqrt_gate};
  return CudaDriver::instance().launch_kernel(
      fn_engram_gate_dot_, 1, 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_engram_scale_ptr(CuDevicePtr d_out, CuDevicePtr d_v,
                                            CuDevicePtr d_alpha_ptr, uint32_t n) {
  void* params[] = {&d_out, &d_v, &d_alpha_ptr, &n};
  return CudaDriver::instance().launch_kernel(
      fn_engram_scale_ptr_, ceil_div(n, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::launch_engram_shortconv_silu_add(CuDevicePtr d_x, CuDevicePtr d_gated,
                                                     CuDevicePtr d_conv_in, CuDevicePtr d_conv_state,
                                                     CuDevicePtr d_conv_w, uint32_t dim,
                                                     uint32_t kernel, uint32_t batch) {
  if (!batch || kernel == 0) {
    return Status::err(ErrorCode::InvalidArgument, "engram shortconv kernel must be positive");
  }
  void* params[] = {&d_x, &d_gated, &d_conv_in, &d_conv_state, &d_conv_w, &dim, &kernel, &batch};
  return CudaDriver::instance().launch_kernel(
      fn_engram_shortconv_silu_add_, ceil_div(dim, 256), 1, 1, 256, 1, 1, 0, stream_, params);
}

Status CudaBackend::rms_norm(std::span<float> out, std::span<const float> x,
                             const TensorView& weight, double eps) {
  if (out.size() != x.size() || x.empty() || weight.shape.size() != 1 ||
      static_cast<size_t>(weight.shape[0]) != x.size()) {
    return Status::err(ErrorCode::BoundsError, "CUDA rms_norm size mismatch");
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dx = 0, dw = 0, dout = 0;
  Status st = upload_and_alloc(drv, x.data(), x.size_bytes(), &dx);
  if (st) st = upload_and_alloc(drv, weight.data, weight.byte_size, &dw);
  if (st) {
    auto a = drv.mem_alloc(out.size_bytes());
    if (!a) st = a.status();
    else dout = a.value();
  }
  if (st) st = launch_rms_norm(dout, dx, dw, weight.dtype, 1, static_cast<uint32_t>(x.size()), eps);
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(out.data(), dout, out.size_bytes());
  drv.mem_free(dx);
  drv.mem_free(dw);
  drv.mem_free(dout);
  return st;
}

Status CudaBackend::rope_inplace(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                                 int32_t pos, double rope_theta) {
  if (num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0 || pos < 0 ||
      vec.size() != static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim)) {
    return Status::err(ErrorCode::BoundsError, "CUDA rope_inplace invalid arguments");
  }
  std::vector<float> cs(static_cast<size_t>(head_dim));
  const int32_t half = head_dim / 2;
  for (int32_t i = 0; i < half; ++i) {
    const double inv_freq = 1.0 / std::pow(rope_theta, static_cast<double>(2 * i) / head_dim);
    const double ang = static_cast<double>(pos) * inv_freq;
    cs[2 * i] = static_cast<float>(std::cos(ang));
    cs[2 * i + 1] = static_cast<float>(std::sin(ang));
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dv = 0, dcs = 0;
  Status st = upload_and_alloc(drv, vec.data(), vec.size_bytes(), &dv);
  if (st) st = upload_and_alloc(drv, cs.data(), cs.size() * sizeof(float), &dcs);
  if (st) st = launch_rope_inplace(dv, dcs, static_cast<uint32_t>(num_heads), static_cast<uint32_t>(head_dim));
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(vec.data(), dv, vec.size_bytes());
  drv.mem_free(dv);
  drv.mem_free(dcs);
  return st;
}

Status CudaBackend::matvec(std::span<float> out, const TensorView& weight,
                           std::span<const float> x) {
  if (weight.shape.size() != 2 || static_cast<int64_t>(out.size()) != weight.shape[0] ||
      static_cast<int64_t>(x.size()) != weight.shape[1]) {
    return Status::err(ErrorCode::BoundsError, "CUDA matvec dimension mismatch");
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dw = 0, dx = 0, dout = 0;
  Status st = upload_and_alloc(drv, weight.data, weight.byte_size, &dw);
  if (st) st = upload_and_alloc(drv, x.data(), x.size_bytes(), &dx);
  if (st) {
    auto a = drv.mem_alloc(out.size_bytes());
    if (!a) st = a.status();
    else dout = a.value();
  }
  if (st) {
    st = launch_matvec(dout, dw, weight.dtype, dx,
                       static_cast<uint32_t>(weight.shape[0]),
                       static_cast<uint32_t>(weight.shape[1]));
  }
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(out.data(), dout, out.size_bytes());
  drv.mem_free(dw);
  drv.mem_free(dx);
  drv.mem_free(dout);
  return st;
}

Status CudaBackend::add_inplace(std::span<float> dst, std::span<const float> src) {
  if (dst.size() != src.size()) return Status::err(ErrorCode::BoundsError, "add_inplace mismatch");
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dd = 0, ds = 0;
  Status st = upload_and_alloc(drv, dst.data(), dst.size_bytes(), &dd);
  if (st) st = upload_and_alloc(drv, src.data(), src.size_bytes(), &ds);
  if (st) st = launch_add_inplace(dd, ds, static_cast<uint32_t>(dst.size()));
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(dst.data(), dd, dst.size_bytes());
  drv.mem_free(dd);
  drv.mem_free(ds);
  return st;
}

Status CudaBackend::add_bias_inplace(std::span<float> dst, const TensorView& bias) {
  if (bias.shape.size() != 1 || static_cast<size_t>(bias.shape[0]) != dst.size()) {
    return Status::err(ErrorCode::BoundsError, "CUDA add_bias_inplace mismatch");
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dd = 0, db = 0;
  Status st = upload_and_alloc(drv, dst.data(), dst.size_bytes(), &dd);
  if (st) st = upload_and_alloc(drv, bias.data, bias.byte_size, &db);
  if (st) st = launch_add_bias_inplace(dd, db, bias.dtype, static_cast<uint32_t>(dst.size()));
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(dst.data(), dd, dst.size_bytes());
  drv.mem_free(dd);
  drv.mem_free(db);
  return st;
}

Status CudaBackend::swiglu(std::span<float> out, std::span<const float> gate,
                           std::span<const float> up) {
  if (out.size() != gate.size() || gate.size() != up.size()) {
    return Status::err(ErrorCode::BoundsError, "CUDA swiglu mismatch");
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dout = 0, dg = 0, du = 0;
  Status st = upload_and_alloc(drv, gate.data(), gate.size_bytes(), &dg);
  if (st) st = upload_and_alloc(drv, up.data(), up.size_bytes(), &du);
  if (st) {
    auto a = drv.mem_alloc(out.size_bytes());
    if (!a) st = a.status();
    else dout = a.value();
  }
  if (st) st = launch_swiglu(dout, dg, du, static_cast<uint32_t>(out.size()));
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(out.data(), dout, out.size_bytes());
  drv.mem_free(dout);
  drv.mem_free(dg);
  drv.mem_free(du);
  return st;
}

Status CudaBackend::gqa_attention(std::span<float> out, std::span<const float> q,
                                  std::span<const float> k_cache, std::span<const float> v_cache,
                                  int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                                  int32_t seq_len) {
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  const size_t scores_bytes =
      static_cast<size_t>(num_q_heads) * static_cast<size_t>(seq_len) * sizeof(float);
  CuDevicePtr dout = 0, dq = 0, dk = 0, dv = 0, dsc = 0;
  Status st = upload_and_alloc(drv, q.data(), q.size_bytes(), &dq);
  if (st) st = upload_and_alloc(drv, k_cache.data(), k_cache.size_bytes(), &dk);
  if (st) st = upload_and_alloc(drv, v_cache.data(), v_cache.size_bytes(), &dv);
  if (st) {
    auto a1 = drv.mem_alloc(out.size_bytes());
    auto a2 = drv.mem_alloc(scores_bytes);
    if (!a1) st = a1.status();
    else if (!a2) st = a2.status();
    else { dout = a1.value(); dsc = a2.value(); }
  }
  if (st) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    st = launch_gqa_attention(dout, dq, dk, dv, dsc, static_cast<uint32_t>(seq_len),
                              static_cast<uint32_t>(num_q_heads),
                              static_cast<uint32_t>(num_kv_heads),
                              static_cast<uint32_t>(head_dim),
                              static_cast<uint32_t>(seq_len), scale);
  }
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(out.data(), dout, out.size_bytes());
  drv.mem_free(dout);
  drv.mem_free(dq);
  drv.mem_free(dk);
  drv.mem_free(dv);
  drv.mem_free(dsc);
  return st;
}

Status CudaBackend::embed_lookup(std::span<float> out, const TensorView& embed_weight,
                                 int32_t token_id) {
  if (embed_weight.shape.size() != 2 || token_id < 0 || token_id >= embed_weight.shape[0] ||
      static_cast<int64_t>(out.size()) != embed_weight.shape[1]) {
    return Status::err(ErrorCode::BoundsError, "CUDA embed_lookup mismatch");
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  CuDevicePtr dtbl = 0, dout = 0;
  Status st = upload_and_alloc(drv, embed_weight.data, embed_weight.byte_size, &dtbl);
  if (st) {
    auto a = drv.mem_alloc(out.size_bytes());
    if (!a) st = a.status();
    else dout = a.value();
  }
  if (st) {
    st = launch_embed_lookup(dout, dtbl, embed_weight.dtype,
                             static_cast<uint32_t>(token_id),
                             static_cast<uint32_t>(out.size()));
  }
  if (st) st = drv.stream_synchronize(stream_);
  if (st) st = drv.memcpy_dtoh(out.data(), dout, out.size_bytes());
  drv.mem_free(dtbl);
  drv.mem_free(dout);
  return st;
}

Status CudaBackend::synchronize() {
  auto& drv = CudaDriver::instance();
  drv.set_current_context(ctx_);
  return drv.stream_synchronize(stream_);
}

// -----------------------------------------------------------------------------
// CudaModelRunner
// -----------------------------------------------------------------------------

CudaModelRunner::~CudaModelRunner() { release_all(); }

void CudaModelRunner::release_all() {
  moe_streamer_.reset();
  if (!backend_) return;
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  drv.destroy_graph(decode_graph_);
  for (auto& layer : layers_) drv.destroy_graph(layer.delta_graph);
  for (CuDevicePtr p : owned_allocs_) {
    drv.mem_free(p);
  }
  owned_allocs_.clear();
}

Status CudaModelRunner::resize_moe_budget(uint64_t vram_budget_bytes, uint64_t ram_budget_bytes) {
  vram_budget_ = vram_budget_bytes;
  if (!moe_streamer_) return Status::ok();
  const auto avail_vram = resized_expert_budget(vram_budget_bytes, total_vram_bytes_,
      lora_ ? lora_->bytes : 0, delta_checkpoint_ != 0, checkpoint_reserve_);
  auto st = moe_streamer_->resize_budget(avail_vram, ram_budget_bytes);
  if (st) expert_ram_budget_ = ram_budget_bytes;
  return st;
}

Result<CudaModelRunner::GpuTensor> CudaModelRunner::upload_tensor(
    SafetensorsArchive& archive, const std::string& name, bool required,
    const QuantManifest* quant_manifest) {
  if (!archive.contains(name)) {
    if (required) {
      return Status::err(ErrorCode::BoundsError, "Missing tensor for CUDA upload: " + name);
    }
    return GpuTensor{};
  }
  auto tv_res = archive.tensor(name);
  if (!tv_res) return tv_res.status();
  const auto& tv = tv_res.value();

  if (quant_manifest) {
    const auto it = quant_manifest->tensors.find(name);
    if (it != quant_manifest->tensors.end()) {
      const auto& spec = it->second;
      // Only linear projections can consume packed AQ2. Leave embeddings,
      // convolution and other specialized operators on their previous path.
      if (spec.format == QuantFormat::AQ2_0 &&
          (name.ends_with("_proj.weight") || name == "lm_head.weight")) {
        const int64_t hidden = cfg_.hidden_size;
        const int64_t q = int64_t(cfg_.num_attention_heads) * cfg_.head_dim;
        const int64_t kv = int64_t(cfg_.num_key_value_heads) * cfg_.head_dim;
        int64_t rows = hidden, cols = hidden;
        if (name == "lm_head.weight") rows = cfg_.vocab_size;
        else if (name.ends_with(".q_proj.weight")) rows = q;
        else if (name.ends_with(".k_proj.weight") || name.ends_with(".v_proj.weight")) rows = kv;
        else if (name.ends_with(".o_proj.weight")) cols = q;
        else if (name.ends_with(".down_proj.weight")) cols = cfg_.intermediate_size;
        else if (name.ends_with(".gate_proj.weight") || name.ends_with(".up_proj.weight"))
          rows = cfg_.intermediate_size;
        else return Status::err(ErrorCode::InvalidArgument, "Unknown AQ2 projection: " + name);
        if (tv.dtype != DType::U8 || spec.cols % 32 ||
            !CudaBackend::validate_two_bit_weights(CudaBackend::TwoBit::AQ2_0, rows, cols,
                                                   {spec.rows, spec.cols, tv.byte_size}))
          return Status::err(ErrorCode::BoundsError, "Invalid AQ2 matrix: " + name);
        auto ptr = backend_->upload_bytes(tv.data, tv.byte_size);
        if (!ptr) return ptr.status();
        owned_allocs_.push_back(ptr.value());
        total_vram_bytes_ += tv.byte_size;
        return GpuTensor{ptr.value(), DType::U8, spec.format, spec.rows, spec.cols,
                         tv.byte_size};
      }
      if (spec.format == QuantFormat::AQ8_0 || spec.format == QuantFormat::AQ4_0) {
        auto ptr_res = backend_->upload_bytes(tv.data, tv.byte_size);
        if (!ptr_res) return ptr_res.status();
        owned_allocs_.push_back(ptr_res.value());
        total_vram_bytes_ += tv.byte_size;
        return GpuTensor{ptr_res.value(), DType::U8, spec.format, spec.rows, spec.cols, tv.byte_size};
      }
      // Expand other bit-widths (AQ6_0/5_0/4_1/3_0/2_0) to BF16 for GPU execution.
      auto rb_res = quant_row_bytes(spec.format, spec.cols);
      if (!rb_res) return rb_res.status();
      const size_t row_b = rb_res.value();
      std::vector<uint16_t> bf16_buf(static_cast<size_t>(spec.rows) * static_cast<size_t>(spec.cols));
      std::vector<float> tmp(static_cast<size_t>(spec.cols));
      for (int64_t r = 0; r < spec.rows; ++r) {
        Status st = dequantize_row(
            spec.format, std::span<const std::byte>(tv.data + static_cast<size_t>(r) * row_b, row_b),
            tmp);
        if (!st) return st;
        for (int64_t c = 0; c < spec.cols; ++c) {
          bf16_buf[static_cast<size_t>(r) * static_cast<size_t>(spec.cols) + static_cast<size_t>(c)] =
              f32_to_bf16(tmp[static_cast<size_t>(c)]);
        }
      }
      const size_t bytes = bf16_buf.size() * sizeof(uint16_t);
      auto ptr_res = backend_->upload_bytes(bf16_buf.data(), bytes);
      if (!ptr_res) return ptr_res.status();
      owned_allocs_.push_back(ptr_res.value());
      total_vram_bytes_ += bytes;
      return GpuTensor{ptr_res.value(), DType::BF16, QuantFormat::None, spec.rows, spec.cols, bytes};
    }
  }

  auto ptr_res = backend_->upload_bytes(tv.data, tv.byte_size);
  if (!ptr_res) return ptr_res.status();
  owned_allocs_.push_back(ptr_res.value());
  total_vram_bytes_ += tv.byte_size;
  const int64_t r = tv.shape.size() >= 1 ? tv.shape[0] : 0;
  const int64_t c = tv.shape.size() >= 2 ? tv.shape[1] : 0;
  return GpuTensor{ptr_res.value(), tv.dtype, QuantFormat::None, r, c, tv.byte_size};
}

Result<CudaModelRunner::GpuTensor> CudaModelRunner::upload_gguf_tensor(
    const GgufFile& gguf, const std::string& name, bool required,
    std::span<const std::byte> half) {
  const GgufTensorInfo* info = gguf.find_tensor(name);
  if (!info) {
    if (required) {
      return Status::err(ErrorCode::BoundsError, "Missing GGUF tensor for CUDA upload: " + name);
    }
    return GpuTensor{};
  }
  auto bytes_res = gguf.tensor_bytes(name);
  if (!bytes_res) return bytes_res.status();
  const auto raw = half.empty() ? bytes_res.value() : half;

  // GGUF stores 2D dims as [cols, rows].
  const int64_t rows = info->dims.size() >= 2
                           ? info->dims[1] / (half.empty() ? 1 : 2)
                           : (info->dims.size() == 1 ? info->dims[0] : 0);
  const int64_t cols = info->dims.size() >= 2 ? info->dims[0] : 0;

  DType dtype = DType::F32;
  QuantFormat qfmt = QuantFormat::None;
  bool is_gguf_quant = false;
  uint32_t out_ggml_type = info->type;
  const std::byte* upload_src = raw.data();
  size_t upload_bytes = raw.size();
  std::vector<std::byte> transcoded_buf;

  switch (info->type) {
    case static_cast<uint32_t>(GgmlType::F32):
      dtype = DType::F32;
      break;
    case static_cast<uint32_t>(GgmlType::F16):
      dtype = DType::F16;
      break;
    case static_cast<uint32_t>(GgmlType::BF16):
      dtype = DType::BF16;
      break;
    case static_cast<uint32_t>(GgmlType::Q4_0):
      dtype = DType::U8;
      qfmt = QuantFormat::AQ4_0;
      is_gguf_quant = true;
      break;
    case static_cast<uint32_t>(GgmlType::Q8_0):
      dtype = DType::U8;
      qfmt = QuantFormat::AQ8_0;
      is_gguf_quant = true;
      break;
    case static_cast<uint32_t>(GgmlType::Q4_K):
    case static_cast<uint32_t>(GgmlType::MXFP4):
    case static_cast<uint32_t>(GgmlType::Q5_K):
    case static_cast<uint32_t>(GgmlType::Q6_K):
      dtype = DType::U8;
      qfmt = QuantFormat::None;
      is_gguf_quant = true;
      break;
    case static_cast<uint32_t>(GgmlType::Q4_1):
    case static_cast<uint32_t>(GgmlType::Q5_0):
    case static_cast<uint32_t>(GgmlType::Q5_1):
    case static_cast<uint32_t>(GgmlType::Q2_K):
    case static_cast<uint32_t>(GgmlType::Q3_K):
    case static_cast<uint32_t>(GgmlType::IQ4_NL):
    case static_cast<uint32_t>(GgmlType::IQ4_XS): {
      const int64_t eff_rows = (info->dims.size() >= 2) ? rows : 1;
      const int64_t eff_cols = (info->dims.size() >= 2) ? cols : (info->dims.size() == 1 ? info->dims[0] : 0);
      if (eff_rows <= 0 || eff_cols <= 0 || (raw.size() % static_cast<size_t>(eff_rows)) != 0) {
        return Status::err(ErrorCode::BoundsError, "Invalid quantized tensor shape for CUDA transcode: " + name);
      }
      const size_t src_row_bytes = raw.size() / static_cast<size_t>(eff_rows);
      if ((eff_cols % 32) == 0) {
        const size_t blocks_per_row = static_cast<size_t>(eff_cols) / 32;
        const size_t q8_row_bytes = blocks_per_row * 34;
        transcoded_buf.resize(static_cast<size_t>(eff_rows) * q8_row_bytes);
        std::mutex err_mu;
        Status transcode_err = Status::ok();
        auto transcode_range = [&](size_t b_row, size_t e_row) {
          std::vector<float> tmp_row(static_cast<size_t>(eff_cols));
          for (size_t r = b_row; r < e_row; ++r) {
            Status dst_st = gguf_dequantize_row(
                info->type,
                std::span<const std::byte>(raw.data() + r * src_row_bytes, src_row_bytes), tmp_row);
            if (!dst_st) {
              std::lock_guard<std::mutex> lk(err_mu);
              if (transcode_err.is_ok()) transcode_err = dst_st;
              return;
            }
            std::byte* dst_row = transcoded_buf.data() + r * q8_row_bytes;
            for (size_t b = 0; b < blocks_per_row; ++b) {
              const float* bp = tmp_row.data() + b * 32;
              float max_abs = 0.0f;
              for (int i = 0; i < 32; ++i) max_abs = std::max(max_abs, std::fabs(bp[i]));
              const float d = max_abs / 127.0f;
              const uint16_t d16 = f32_to_f16(d);
              std::byte* blk = dst_row + b * 34;
              std::memcpy(blk, &d16, sizeof(d16));
              auto* qs = reinterpret_cast<int8_t*>(blk + 2);
              const float d16_val = f16_to_f32(d16);
              const float inv_d = (d16_val > 0.0f) ? (1.0f / d16_val) : 0.0f;
              for (int i = 0; i < 32; ++i) {
                const long qv = std::lround(bp[i] * inv_d);
                qs[i] = static_cast<int8_t>(std::clamp<long>(qv, -127, 127));
              }
            }
          }
        };
        if (eff_rows >= 256) {
          const size_t nth = std::min<size_t>(
              8, std::max<size_t>(2, std::thread::hardware_concurrency()));
          ThreadPool pool(nth);
          pool.parallel_for(static_cast<size_t>(eff_rows), transcode_range, 64);
        } else {
          transcode_range(0, static_cast<size_t>(eff_rows));
        }
        if (!transcode_err) return transcode_err;
        dtype = DType::U8;
        qfmt = QuantFormat::AQ8_0;
        is_gguf_quant = true;
        out_ggml_type = static_cast<uint32_t>(GgmlType::Q8_0);
      } else {
        std::vector<float> tmp_row(static_cast<size_t>(eff_cols));
        transcoded_buf.resize(static_cast<size_t>(eff_rows) * static_cast<size_t>(eff_cols) * sizeof(uint16_t));
        auto* f16_out = reinterpret_cast<uint16_t*>(transcoded_buf.data());
        for (int64_t r = 0; r < eff_rows; ++r) {
          Status dst_st = gguf_dequantize_row(
              info->type,
              std::span<const std::byte>(raw.data() + static_cast<size_t>(r) * src_row_bytes, src_row_bytes),
              tmp_row);
          if (!dst_st) return dst_st;
          for (int64_t c = 0; c < eff_cols; ++c) {
            f16_out[static_cast<size_t>(r) * static_cast<size_t>(eff_cols) + static_cast<size_t>(c)] =
                f32_to_f16(tmp_row[static_cast<size_t>(c)]);
          }
        }
        dtype = DType::F16;
        qfmt = QuantFormat::None;
        is_gguf_quant = false;
        out_ggml_type = static_cast<uint32_t>(GgmlType::F16);
      }
      upload_src = transcoded_buf.data();
      upload_bytes = transcoded_buf.size();
      break;
    }
    default:
      return Status::err(ErrorCode::Unimplemented,
                         "Unsupported GGUF tensor type (" +
                             std::string(ggml_type_name(info->type)) + ") for CUDA: " + name);
  }

  auto ptr_res = backend_->upload_bytes(upload_src, upload_bytes);
  if (!ptr_res) return ptr_res.status();
  owned_allocs_.push_back(ptr_res.value());
  total_vram_bytes_ += upload_bytes;

  return GpuTensor{ptr_res.value(), dtype, qfmt, rows, cols, upload_bytes, out_ggml_type, is_gguf_quant};
}

Result<CudaModelRunner::GpuTensor> CudaModelRunner::upload_gguf_tensor_f32(
    const GgufFile& gguf, const std::string& name, bool required) {
  const GgufTensorInfo* info = gguf.find_tensor(name);
  if (!info) {
    if (required) {
      return Status::err(ErrorCode::BoundsError, "Missing GGUF tensor for CUDA F32 upload: " + name);
    }
    return GpuTensor{};
  }
  if (info->type == static_cast<uint32_t>(GgmlType::F32)) {
    return upload_gguf_tensor(gguf, name, required);
  }
  auto tv = gguf.tensor_view(name);
  if (!tv) return tv.status();
  auto n_res = tv.value().numel();
  if (!n_res) return n_res.status();
  const size_t n = static_cast<size_t>(n_res.value());
  std::vector<float> buf(n);
  for (size_t i = 0; i < n; ++i) {
    auto v = tv.value().at_f32(i);
    if (!v) return v.status();
    buf[i] = v.value();
  }
  const size_t bytes = n * sizeof(float);
  auto ptr_res = backend_->upload_bytes(buf.data(), bytes);
  if (!ptr_res) return ptr_res.status();
  owned_allocs_.push_back(ptr_res.value());
  total_vram_bytes_ += bytes;
  const int64_t rows = info->dims.size() >= 2 ? info->dims[1] : (info->dims.size() == 1 ? info->dims[0] : 0);
  const int64_t cols = info->dims.size() >= 2 ? info->dims[0] : 0;
  return GpuTensor{ptr_res.value(), DType::F32, QuantFormat::None, rows, cols, bytes, 0, false};
}

TwoBitBuffers CudaModelRunner::projection_buffers(const GpuTensor& w, CuDevicePtr out,
                                                   CuDevicePtr x) const {
  auto capacity = [&](CuDevicePtr ptr) {
    auto it = runtime_bytes_.find(ptr);
    return it == runtime_bytes_.end() ? size_t{0} : it->second;
  };
  return {w.rows, w.cols, w.bytes, capacity(out), capacity(x)};
}

Status CudaModelRunner::allocate_runtime_buffers(CudaBackend& backend, const ModelConfig& cfg,
                                                 int32_t max_seq_len, uint64_t vram_budget_bytes) {
  vram_budget_ = vram_budget_bytes;
  auto& drv = CudaDriver::instance();
  auto alloc_tracked = [&](size_t bytes, CuDevicePtr& dst) -> Status {
    if (bytes == 0) return Status::ok();
    if (vram_budget_bytes > 0 && total_vram_bytes_ + bytes > vram_budget_bytes) {
      return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded during CudaModelRunner setup");
    }
    auto res = drv.mem_alloc(bytes);
    if (!res) return res.status();
    dst = res.value();
    runtime_bytes_.emplace(dst, bytes);
    owned_allocs_.push_back(dst);
    total_vram_bytes_ += bytes;
    return Status::ok();
  };

  rope_inv_freq_ = compute_rope_inv_freq(cfg);
  const int32_t rdim = effective_rope_dim(cfg);

  // Precompute RoPE cos/sin table on host in double for exact parity (supports RoPE scaling + mscale)
  std::vector<float> rope_cs = build_rope_cos_sin_table(cfg, max_seq_len);
  const size_t rope_bytes = rope_cs.size() * sizeof(float);
  if (vram_budget_bytes > 0 && total_vram_bytes_ + rope_bytes > vram_budget_bytes) {
    return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded allocating RoPE table");
  }
  auto cs_ptr = backend.upload_bytes(rope_cs.data(), rope_bytes);
  if (!cs_ptr) return cs_ptr.status();
  d_rope_cs_ = cs_ptr.value();
  owned_allocs_.push_back(d_rope_cs_);
  total_vram_bytes_ += rope_bytes;

  const char* batch = std::getenv("AETHER_CUDA_PREFILL_BATCH");
  if (!is_moe_ && !is_qwen35_hybrid_ && batch) {
    if (std::strcmp(batch, "32") == 0) prefill_batch_ = 32;
    if (std::strcmp(batch, "64") == 0) prefill_batch_ = 64;
  }
  if (is_moe_ && is_qwen35_hybrid_) {
    prefill_batch_ = moe_prefill_rows(std::getenv("AETHER_MOE_PREFILL_ROWS"));
  }
  full_prefill_ = is_moe_ && full_prefill_requested(std::getenv("AETHER_MOE_PREFILL_ROWS"));
  if (full_prefill_) {
    const size_t width = std::max<size_t>({
        size_t(cfg.hidden_size) * std::max(1, cfg.num_experts_per_tok),
        size_t(cfg.num_attention_heads) * cfg.head_dim * 2,
        size_t(cfg.num_key_value_heads) * cfg.head_dim,
        size_t(cfg.intermediate_size), size_t(delta_conv_dim_),
        size_t(delta_vh_) * delta_hd_});
    if (!moe_batch_fits(max_seq_len, width))
      return Status::err(ErrorCode::BoundsError, "Full MoE context exceeds kernel index range");
    prefill_batch_ = static_cast<uint32_t>(max_seq_len);
  }
  const size_t B = full_prefill_ ? moe_tile_rows : prefill_batch_;
  // Dense layers process the entire chunk. Routed and shared experts reuse one row.
  size_t inter_elements = 1;
  for (const auto& gl : layers_) {
    if (!gl.is_moe) {
      inter_elements = std::max(inter_elements, B * static_cast<size_t>(cfg.intermediate_size));
    } else {
      const auto routed = cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size : cfg.intermediate_size;
      inter_elements = std::max(inter_elements, static_cast<size_t>(routed));
      if (gl.has_shared_expert)
        inter_elements = std::max(inter_elements, static_cast<size_t>(gl.shared_inter_size));
    }
  }
  const size_t h_bytes = B * static_cast<size_t>(cfg.hidden_size) * sizeof(float);
  const size_t q_bytes =
      B * static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(cfg.head_dim) * sizeof(float);
  const size_t kv_bytes =
      B * static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * sizeof(float);
  const size_t inter_bytes = inter_elements * sizeof(float);
  const size_t logits_bytes = static_cast<size_t>(cfg.vocab_size) * sizeof(float);
  const size_t scores_bytes =
      (full_prefill_ ? moe_tile_rows : B) * static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(max_seq_len) * sizeof(float);

  const size_t inner_bytes = B * static_cast<size_t>(delta_vh_) * static_cast<size_t>(delta_hd_) * sizeof(float);
  const size_t attn_out_bytes = std::max(q_bytes, inner_bytes);

  Status st = alloc_tracked(h_bytes, d_x_);
  if (st) st = alloc_tracked(h_bytes, d_xb_);
  if (st) st = alloc_tracked(q_bytes, d_q_);
  if (st) st = alloc_tracked(kv_bytes, d_k_);
  if (st) st = alloc_tracked(kv_bytes, d_v_);
  if (st) st = alloc_tracked(attn_out_bytes, d_attn_out_);
  if (st) st = alloc_tracked(h_bytes, d_proj_out_);
  if (st) st = alloc_tracked(inter_bytes, d_gate_);
  if (st) st = alloc_tracked(inter_bytes, d_up_);
  if (st) st = alloc_tracked(inter_bytes, d_swi_);
  if (st) st = alloc_tracked(logits_bytes, d_logits_);
  if (st && kv_mode_ != CudaKV::AQ4 && kv_mode_ != CudaKV::F16) st = alloc_tracked(scores_bytes, d_scores_);
  if (st) st = alloc_tracked(static_cast<size_t>(rdim) * sizeof(float), d_mrope_cs_);

  if (st && kv_mode_ == CudaKV::F32 && !is_moe_ && !is_qwen35_hybrid_ &&
      CudaDriver::instance().graphs_available()) {
    // Optional scratch. A tight model budget must still allow eager execution.
    if (!alloc_tracked(sizeof(int32_t), d_decode_pos_)) d_decode_pos_ = 0;
  }
  if (st && is_qwen35_hybrid_) {
    const size_t qkv_b = B * static_cast<size_t>(delta_conv_dim_) * sizeof(float);
    const size_t vh_b = B * static_cast<size_t>(delta_vh_) * sizeof(float);
    const size_t q1_b = B * static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(cfg.head_dim) * sizeof(float);
    st = alloc_tracked(qkv_b, d_qkv_);
    if (st) st = alloc_tracked(inner_bytes, d_z_);
    if (st) st = alloc_tracked(vh_b, d_alpha_);
    if (st) st = alloc_tracked(vh_b, d_beta_);
    if (st) st = alloc_tracked(2u * q1_b, d_q_gate_);
    if (st) st = alloc_tracked(q1_b, d_attn_gate_);
  }
  if (st && is_moe_) {
    st = alloc_tracked(static_cast<size_t>(std::max(1, cfg.num_local_experts)) * sizeof(float),
                       d_router_logits_);
    if (st) st = alloc_tracked(B * std::max(1, cfg.num_experts_per_tok) *
                               static_cast<size_t>(cfg.hidden_size) * sizeof(float), d_exp_out_);
  }
  return st;
}

Result<std::unique_ptr<CudaModelRunner>> CudaModelRunner::create(
    CudaBackend& backend, const ModelConfig& cfg, SafetensorsArchive& archive,
    int32_t max_seq_len, uint64_t vram_budget_bytes, const QuantManifest* quant_manifest,
    bool kv_quant_q8, uint64_t ram_budget_bytes, CudaKV storage) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;
  if (max_seq_len <= 0) return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be > 0");
  if (int64_t(cfg.num_attention_heads) * cfg.head_dim > INT32_MAX ||
      int64_t(cfg.num_key_value_heads) * cfg.head_dim > INT32_MAX)
    return Status::err(ErrorCode::BoundsError, "CUDA projection width overflow");
  const size_t kv_stride =
      static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim);
  if (storage != CudaKV::F32 &&
      (kv_quant_q8 || (storage != CudaKV::AQ4 && storage != CudaKV::F16) ||
       cfg.num_key_value_heads * ((cfg.head_dim + 31ull) / 32) > 65535))
    return Status::err(ErrorCode::InvalidArgument, "Invalid packed KV configuration");
  if (kv_quant_q8 && ((cfg.head_dim % 32) != 0 || (kv_stride % 32) != 0)) {
    return Status::err(ErrorCode::InvalidArgument, "CUDA Q8_0 KV cache requires head_dim % 32 == 0");
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend.context());

  auto runner = std::unique_ptr<CudaModelRunner>(new CudaModelRunner());
  runner->backend_ = &backend;
  runner->cfg_ = cfg;
  runner->is_moe_ = cfg.is_moe();
  runner->max_seq_len_ = max_seq_len;
  runner->quant_manifest_ = quant_manifest;
  runner->kv_mode_ = kv_quant_q8 ? CudaKV::AQ8 : storage;

  auto alloc_tracked = [&](size_t bytes, CuDevicePtr& dst) -> Status {
    if (vram_budget_bytes > 0 && runner->total_vram_bytes_ + bytes > vram_budget_bytes) {
      return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded during CudaModelRunner setup");
    }
    auto res = drv.mem_alloc(bytes);
    if (!res) return res.status();
    dst = res.value();
    runner->owned_allocs_.push_back(dst);
    runner->total_vram_bytes_ += bytes;
    return Status::ok();
  };

  auto check_and_upload = [&](const std::string& name, bool req, GpuTensor& dst) -> Status {
    auto r = runner->upload_tensor(archive, name, req, quant_manifest);
    if (!r) return r.status();
    dst = r.value();
    if (vram_budget_bytes > 0 && runner->total_vram_bytes_ > vram_budget_bytes) {
      return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded uploading: " + name);
    }
    return Status::ok();
  };

  Status st = check_and_upload("model.embed_tokens.weight", true, runner->embed_tokens_);
  if (st) {
    auto emb_tv = archive.tensor("model.embed_tokens.weight");
    if (emb_tv) runner->host_embed_view_ = emb_tv.value();
    if (quant_manifest) {
      const auto it = quant_manifest->tensors.find("model.embed_tokens.weight");
      if (it != quant_manifest->tensors.end()) runner->host_embed_qfmt_ = it->second.format;
    }
  }
  if (st) st = check_and_upload("model.norm.weight", true, runner->final_norm_);
  if (!st) return st;

  if (archive.contains("lm_head.weight")) {
    st = check_and_upload("lm_head.weight", true, runner->lm_head_);
    if (!st) return st;
  } else if (cfg.tie_word_embeddings) {
    runner->lm_head_ = runner->embed_tokens_;
    runner->tied_lm_head_ = true;
  } else {
    return Status::err(ErrorCode::BoundsError, "lm_head.weight missing and tie_word_embeddings=false");
  }

  const size_t kv_layer_bytes =
      static_cast<size_t>(max_seq_len) * cfg.num_key_value_heads *
      kv_head_bytes(runner->kv_mode_, cfg.head_dim);

  runner->layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
  std::vector<LayerExpertSources> moe_sources;
  if (runner->is_moe_) moe_sources.resize(static_cast<size_t>(cfg.num_hidden_layers));

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    auto& gl = runner->layers_[static_cast<size_t>(l)];
    if (st) st = check_and_upload(p + "input_layernorm.weight", true, gl.in_ln);
    if (st) st = check_and_upload(p + "self_attn.q_proj.weight", true, gl.q_proj);
    if (st) st = check_and_upload(p + "self_attn.k_proj.weight", true, gl.k_proj);
    if (st) st = check_and_upload(p + "self_attn.v_proj.weight", true, gl.v_proj);
    if (st) st = check_and_upload(p + "self_attn.o_proj.weight", true, gl.o_proj);
    if (st) st = check_and_upload(p + "self_attn.q_proj.bias", false, gl.q_bias);
    if (st) st = check_and_upload(p + "self_attn.k_proj.bias", false, gl.k_bias);
    if (st) st = check_and_upload(p + "self_attn.v_proj.bias", false, gl.v_bias);
    if (st) st = check_and_upload(p + "self_attn.o_proj.bias", false, gl.o_bias);
    if (st) st = check_and_upload(p + "self_attn.q_norm.weight", false, gl.q_norm);
    if (st) st = check_and_upload(p + "self_attn.k_norm.weight", false, gl.k_norm);
    if (st) st = check_and_upload(p + "post_attention_layernorm.weight", true, gl.post_ln);
    if (runner->is_moe_ && archive.contains(p + "mlp.gate.weight")) {
      gl.is_moe = true;
      if (st) st = check_and_upload(p + "mlp.gate.weight", true, gl.router_gate);
      auto& ls = moe_sources[static_cast<size_t>(l)];
      ls.experts.reserve(static_cast<size_t>(cfg.num_local_experts));
      for (int32_t e = 0; e < cfg.num_local_experts; ++e) {
        const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
        auto eg = archive.tensor(ep + "gate_proj.weight");
        auto eu = archive.tensor(ep + "up_proj.weight");
        auto ed = archive.tensor(ep + "down_proj.weight");
        if (!eg) return eg.status();
        if (!eu) return eu.status();
        if (!ed) return ed.status();
        ExpertSourceSpec src{eg.value(), eu.value(), ed.value(), {}};
        if (quant_manifest) {
          auto format = [&](const std::string& name, uint32_t& type, bool down) -> Status {
            auto it = quant_manifest->tensors.find(ep + name);
            if (it == quant_manifest->tensors.end()) return Status::ok();
            const auto& q = it->second;
            const int inter = cfg.moe_intermediate_size > 0 ? cfg.moe_intermediate_size
                                                            : cfg.intermediate_size;
            if (q.rows != (down ? cfg.hidden_size : inter) ||
                q.cols != (down ? inter : cfg.hidden_size))
              return Status::err(ErrorCode::BoundsError, "Wrong expert shape: " + ep + name);
            if (q.format == QuantFormat::AQ2_0) type = ExpertTypes::aq2;
            else if (q.format == QuantFormat::AQ4_0) type = uint32_t(GgmlType::Q4_0);
            else if (q.format == QuantFormat::AQ8_0) type = uint32_t(GgmlType::Q8_0);
            else return Status::err(ErrorCode::Unimplemented, "Unsupported expert: " + ep + name);
            return Status::ok();
          };
          if (st) st = format("gate_proj.weight", src.types.gate, false);
          if (st) st = format("up_proj.weight", src.types.up, false);
          if (st) st = format("down_proj.weight", src.types.down, true);
          if (!st) return st;
        }
        ls.experts.push_back(std::move(src));
      }
      if (st && archive.contains(p + "mlp.shared_expert.gate_proj.weight")) {
        if (quant_manifest) {
          for (auto name : {"mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
                            "mlp.shared_expert.down_proj.weight", "mlp.shared_expert_gate.weight"}) {
            auto it = quant_manifest->tensors.find(p + name);
            if (it != quant_manifest->tensors.end() && it->second.format != QuantFormat::AQ4_0 &&
                it->second.format != QuantFormat::AQ8_0)
              return Status::err(ErrorCode::Unimplemented, "Unsupported packed shared expert");
          }
        }
        gl.has_shared_expert = true;
        if (st) st = check_and_upload(p + "mlp.shared_expert.gate_proj.weight", true, gl.shared_gate);
        if (st) gl.shared_inter_size = static_cast<int32_t>(gl.shared_gate.rows);
        if (st) st = check_and_upload(p + "mlp.shared_expert.up_proj.weight", true, gl.shared_up);
        if (st) st = check_and_upload(p + "mlp.shared_expert.down_proj.weight", true, gl.shared_down);
        if (st) st = check_and_upload(p + "mlp.shared_expert_gate.weight", false, gl.shared_gate_scalar);
      }
    } else {
      if (st) st = check_and_upload(p + "mlp.gate_proj.weight", true, gl.gate_proj);
      if (st) st = check_and_upload(p + "mlp.up_proj.weight", true, gl.up_proj);
      if (st) st = check_and_upload(p + "mlp.down_proj.weight", true, gl.down_proj);
    }
    if (st) st = alloc_tracked(kv_layer_bytes, gl.k_cache);
    if (st) st = alloc_tracked(kv_layer_bytes, gl.v_cache);
    if (!st) return st;
    runner->kv_bytes_ += 2ull * kv_layer_bytes;
  }

  st = runner->allocate_runtime_buffers(backend, cfg, max_seq_len, vram_budget_bytes);
  if (!st) return st;

  if (runner->is_moe_) {
    st = runner->init_streamer(std::move(moe_sources), vram_budget_bytes, ram_budget_bytes);
    if (!st) return st;
  }
  return runner;
}

Status CudaModelRunner::init_streamer(std::vector<LayerExpertSources> sources,
                                      uint64_t vram, uint64_t ram, const GgufFile* gguf) {
  MoeConfig mc;
  mc.num_routed_experts = cfg_.num_local_experts;
  mc.num_experts_per_tok = std::max(1, cfg_.num_experts_per_tok);
  mc.moe_intermediate_size = cfg_.moe_intermediate_size > 0 ? cfg_.moe_intermediate_size
                                                          : cfg_.intermediate_size;
  mc.norm_topk_prob = true;
  // Leave room for the first prompt checkpoint before filling the expert cache.
  const char* reserve = std::getenv("AETHER_MOE_RESERVE_CHECKPOINT");
  if (is_qwen35_hybrid_ && reserve && std::strcmp(reserve, "1") == 0) {
    for (const auto& gl : layers_)
      checkpoint_reserve_ += gl.delta_s_bytes + gl.conv_state_bytes;
  }
  vram = expert_budget(vram, total_vram_bytes_, checkpoint_reserve_);
  auto ms = gguf ? CudaMoeStreamer::create_from_gguf(
                       *backend_, mc, cfg_.hidden_size, cfg_.num_hidden_layers, *gguf, vram, ram)
                 : CudaMoeStreamer::create(*backend_, mc, cfg_.hidden_size, std::move(sources), vram, ram);
  if (!ms) return ms.status();
  expert_ram_budget_ = ram;
  moe_streamer_ = std::move(ms.value());
  return Status::ok();
}

Result<std::unique_ptr<CudaModelRunner>> CudaModelRunner::create_from_gguf(
    CudaBackend& backend, const ModelConfig& cfg, const GgufFile& gguf,
    int32_t max_seq_len, uint64_t vram_budget_bytes, bool kv_quant_q8,
    uint64_t ram_budget_bytes, CudaKV storage) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;
  if (max_seq_len <= 0) return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be > 0");
  const size_t kv_stride =
      static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim);
  if (storage != CudaKV::F32 &&
      (kv_quant_q8 || (storage != CudaKV::AQ4 && storage != CudaKV::F16) ||
       cfg.num_key_value_heads * ((cfg.head_dim + 31ull) / 32) > 65535))
    return Status::err(ErrorCode::InvalidArgument, "Invalid packed KV configuration");
  if (kv_quant_q8 && ((cfg.head_dim % 32) != 0 || (kv_stride % 32) != 0)) {
    return Status::err(ErrorCode::InvalidArgument, "CUDA Q8_0 KV cache requires head_dim % 32 == 0");
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend.context());

  auto runner = std::unique_ptr<CudaModelRunner>(new CudaModelRunner());
  runner->backend_ = &backend;
  runner->cfg_ = cfg;
  runner->max_seq_len_ = max_seq_len;
  runner->kv_mode_ = kv_quant_q8 ? CudaKV::AQ8 : storage;

  auto alloc_tracked = [&](size_t bytes, CuDevicePtr& dst) -> Status {
    if (vram_budget_bytes > 0 && runner->total_vram_bytes_ + bytes > vram_budget_bytes) {
      return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded during GGUF CudaModelRunner setup");
    }
    auto res = drv.mem_alloc(bytes);
    if (!res) return res.status();
    dst = res.value();
    runner->owned_allocs_.push_back(dst);
    runner->total_vram_bytes_ += bytes;
    return Status::ok();
  };

  auto check_and_upload = [&](const std::string& name, bool req, GpuTensor& dst) -> Status {
    auto r = runner->upload_gguf_tensor(gguf, name, req);
    if (!r) return r.status();
    dst = r.value();
    if (vram_budget_bytes > 0 && runner->total_vram_bytes_ > vram_budget_bytes) {
      return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded uploading GGUF tensor: " + name);
    }
    return Status::ok();
  };

  // Both decode and prefill dequantize native GGUF embedding rows on the
  // host. With a separate output matrix, leave that VRAM for routed experts.
  const auto* emb = gguf.find_tensor("token_embd.weight");
  const bool host_only = cfg.is_moe() && gguf.find_tensor("output.weight") && emb &&
      (emb->type == uint32_t(GgmlType::Q4_K) || emb->type == uint32_t(GgmlType::Q5_K) ||
       emb->type == uint32_t(GgmlType::Q6_K) || emb->type == uint32_t(GgmlType::Q8_0));
  Status st = host_only ? Status::ok()
                        : check_and_upload("token_embd.weight", true, runner->embed_tokens_);
  if (st && (host_only || runner->embed_tokens_.is_gguf_quant)) {
    auto emb_bytes = gguf.tensor_bytes("token_embd.weight");
    if (!emb_bytes) return emb_bytes.status();
    const auto* emb_info = gguf.find_tensor("token_embd.weight");
    runner->host_embed_view_.data = emb_bytes.value().data();
    runner->host_embed_view_.byte_size = emb_bytes.value().size();
    runner->host_embed_ggml_type_ =
        emb_info ? emb_info->type : runner->embed_tokens_.ggml_type;
    runner->host_embed_is_gguf_quant_ = true;
  }
  if (st) st = check_and_upload("output_norm.weight", true, runner->final_norm_);
  if (!st) return st;

  if (gguf.find_tensor("output.weight")) {
    st = check_and_upload("output.weight", true, runner->lm_head_);
    if (!st) return st;
  } else if (cfg.tie_word_embeddings) {
    runner->lm_head_ = runner->embed_tokens_;
    runner->tied_lm_head_ = true;
  } else {
    return Status::err(ErrorCode::BoundsError, "GGUF output.weight missing and tie_word_embeddings=false");
  }

  const size_t kv_layer_bytes =
      static_cast<size_t>(max_seq_len) * cfg.num_key_value_heads *
      kv_head_bytes(runner->kv_mode_, cfg.head_dim);

  runner->is_moe_ = cfg.is_moe();

  runner->is_qwen35_hybrid_ = cfg.is_qwen35_hybrid();
  if (runner->is_qwen35_hybrid_) {
    const int32_t kh = cfg.ssm_group_count > 0 ? cfg.ssm_group_count : cfg.num_attention_heads;
    const int32_t vh = cfg.ssm_time_step_rank > 0 ? cfg.ssm_time_step_rank : kh;
    const int32_t dk = cfg.ssm_state_size > 0 ? cfg.ssm_state_size : 128;
    const int32_t inner = cfg.ssm_inner_size > 0 ? cfg.ssm_inner_size : (vh * dk);
    const int32_t dv = (vh > 0) ? (inner / vh) : dk;
    const int32_t conv_k = cfg.ssm_conv_kernel > 0 ? cfg.ssm_conv_kernel : 4;
    if (kh <= 0 || vh <= 0 || dk <= 0 || dk != dv || dk > 256 || (vh % kh) != 0 ||
        (vh * dv) != inner) {
      return Status::err(ErrorCode::InvalidArgument,
                         "Unsupported qwen35 SSM geometry for CUDA runner");
    }
    runner->delta_kh_ = kh;
    runner->delta_vh_ = vh;
    runner->delta_hd_ = dk;
    runner->delta_conv_k_ = conv_k;
    runner->delta_conv_dim_ = 2 * kh * dk + inner;
  }

  runner->layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto& gl = runner->layers_[static_cast<size_t>(l)];
    if (st) st = check_and_upload(p + "attn_norm.weight", true, gl.in_ln);
    const std::string post_name =
        gguf.find_tensor(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight")
                                                           : (p + "ffn_norm.weight");

    if (runner->is_qwen35_hybrid_ && gguf.find_tensor(p + "attn_qkv.weight") != nullptr) {
      gl.is_delta_net = true;
      auto up_f32 = [&](const std::string& tname, GpuTensor& dst) -> Status {
        auto r = runner->upload_gguf_tensor_f32(gguf, tname, true);
        if (!r) return r.status();
        dst = r.value();
        return Status::ok();
      };
      if (st) st = check_and_upload(p + "attn_qkv.weight", true, gl.qkv_proj);
      if (st) st = check_and_upload(p + "attn_gate.weight", true, gl.z_proj);
      const auto ba = p + "ssm_ba.weight";
      if (st && gguf.find_tensor(ba)) {
        gl.grouped = true;
        auto rows = split_ssm_ba(gguf, ba, runner->delta_kh_, runner->delta_vh_, cfg.hidden_size);
        if (!rows) return rows.status();
        const std::span<const std::byte> data(rows.value());
        auto beta = runner->upload_gguf_tensor(gguf, ba, true, data.first(data.size() / 2));
        if (!beta) return beta.status();
        gl.beta_proj = beta.value();
        auto alpha = runner->upload_gguf_tensor(gguf, ba, true, data.last(data.size() / 2));
        if (!alpha) return alpha.status();
        gl.alpha_proj = alpha.value();
        if (vram_budget_bytes && runner->total_vram_bytes_ > vram_budget_bytes)
          return Status::err(ErrorCode::OutOfMemory, "VRAM budget exceeded uploading " + ba);
      } else if (st) {
        // Decode and prefill use the configured dimensions. Check both descriptors
        // before allocating either projection, including packed GGUF weights.
        const auto alpha = p + "ssm_alpha.weight";
        const auto beta = p + "ssm_beta.weight";
        for (const auto& name : {alpha, beta}) {
          auto weight = load_gguf_linear_2d(gguf, name, runner->delta_vh_, cfg.hidden_size);
          if (!weight) return weight.status();
        }
        st = check_and_upload(alpha, true, gl.alpha_proj);
        if (st) st = check_and_upload(beta, true, gl.beta_proj);
      }
      if (st) st = check_and_upload(p + "ssm_out.weight", true, gl.ssm_out);
      if (st) st = up_f32(p + "ssm_conv1d.weight", gl.conv1d_w);
      if (st) st = up_f32(p + "ssm_a", gl.ssm_a);
      if (st) st = up_f32(p + "ssm_dt.bias", gl.dt_bias);
      if (st) st = up_f32(p + "ssm_norm.weight", gl.ssm_norm);

      gl.delta_s_bytes = static_cast<size_t>(runner->delta_vh_) *
                         static_cast<size_t>(runner->delta_hd_) *
                         static_cast<size_t>(runner->delta_hd_) * sizeof(float);
      gl.conv_state_bytes = static_cast<size_t>(runner->delta_conv_dim_) *
                            static_cast<size_t>(std::max(0, runner->delta_conv_k_ - 1)) *
                            sizeof(float);
      if (st) st = alloc_tracked(gl.delta_s_bytes, gl.delta_s);
      if (st && gl.conv_state_bytes > 0) st = alloc_tracked(gl.conv_state_bytes, gl.conv_state);
    } else {
      gl.is_gated_attn = runner->is_qwen35_hybrid_;
      if (st) st = check_and_upload(p + "attn_q.weight", true, gl.q_proj);
      if (st) st = check_and_upload(p + "attn_k.weight", true, gl.k_proj);
      if (st) st = check_and_upload(p + "attn_v.weight", true, gl.v_proj);
      if (st) st = check_and_upload(p + "attn_output.weight", true, gl.o_proj);
      if (st) st = check_and_upload(p + "attn_q.bias", false, gl.q_bias);
      if (st) st = check_and_upload(p + "attn_k.bias", false, gl.k_bias);
      if (st) st = check_and_upload(p + "attn_v.bias", false, gl.v_bias);
      if (st) st = check_and_upload(p + "attn_output.bias", false, gl.o_bias);
      if (st) st = check_and_upload(p + "attn_q_norm.weight", false, gl.q_norm);
      if (st) st = check_and_upload(p + "attn_k_norm.weight", false, gl.k_norm);
      if (st) st = alloc_tracked(kv_layer_bytes, gl.k_cache);
      if (st) st = alloc_tracked(kv_layer_bytes, gl.v_cache);
      if (st) runner->kv_bytes_ += 2ull * kv_layer_bytes;
    }
    if (st) st = check_and_upload(post_name, true, gl.post_ln);
    if (!st) return st;
    if (runner->is_moe_ && gguf.find_tensor(p + "ffn_gate_inp.weight")) {
      gl.is_moe = true;
      st = check_and_upload(p + "ffn_gate_inp.weight", true, gl.router_gate);
      if (!st) return st;
      const int h = cfg.hidden_size, n = cfg.num_local_experts;
      if (gl.router_gate.rows != n || gl.router_gate.cols != h)
        return Status::err(ErrorCode::BoundsError, "Invalid GGUF router shape");
      if (st && gguf.find_tensor(p + "ffn_gate_shexp.weight")) {
        const auto& dims = gguf.find_tensor(p + "ffn_gate_shexp.weight")->dims;
        if (dims.size() != 2 || dims[0] != h || dims[1] <= 0 || dims[1] > INT32_MAX)
          return Status::err(ErrorCode::BoundsError, "Invalid GGUF shared gate shape");
        const auto* scalar = gguf.find_tensor(p + "ffn_gate_inp_shexp.weight");
        if (scalar && (scalar->dims != std::vector<int64_t>{h} &&
                       scalar->dims != std::vector<int64_t>{h, 1}))
          return Status::err(ErrorCode::BoundsError, "Invalid GGUF shared gate vector");
        for (auto name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                          "ffn_gate_inp_shexp.weight"}) {
          const auto* info = gguf.find_tensor(p + name);
          if (!info) continue;
          switch (static_cast<GgmlType>(info->type)) {
            case GgmlType::F32:
            case GgmlType::F16:
            case GgmlType::BF16: break;
            case GgmlType::Q4_0:
            case GgmlType::MXFP4:
            case GgmlType::Q8_0:
              if (!info->dims.empty() && info->dims[0] % 32 == 0) break;
              return Status::err(ErrorCode::InvalidArgument, "Invalid shared expert block");
            case GgmlType::Q4_K:
            case GgmlType::Q5_K:
            case GgmlType::Q6_K:
              if (!info->dims.empty() && info->dims[0] % 256 == 0) break;
              return Status::err(ErrorCode::InvalidArgument, "Invalid shared expert K block");
            default: return Status::err(ErrorCode::Unimplemented, "Unsupported GGUF shared expert");
          }
        }
        gl.has_shared_expert = true;
        st = check_and_upload(p + "ffn_gate_shexp.weight", true, gl.shared_gate);
        if (st) st = check_and_upload(p + "ffn_up_shexp.weight", true, gl.shared_up);
        if (st) st = check_and_upload(p + "ffn_down_shexp.weight", true, gl.shared_down);
        if (st) st = check_and_upload(p + "ffn_gate_inp_shexp.weight", false, gl.shared_gate_scalar);
        gl.shared_inter_size = static_cast<int32_t>(gl.shared_gate.rows);
        if (st && (gl.shared_up.rows != gl.shared_inter_size || gl.shared_up.cols != h ||
                   gl.shared_down.rows != h || gl.shared_down.cols != gl.shared_inter_size))
          return Status::err(ErrorCode::BoundsError, "Invalid GGUF shared expert shape");
      }
    } else {
      if (st) st = check_and_upload(p + "ffn_gate.weight", true, gl.gate_proj);
      if (st) st = check_and_upload(p + "ffn_up.weight", true, gl.up_proj);
      if (st) st = check_and_upload(p + "ffn_down.weight", true, gl.down_proj);
    }
    if (!st) return st;
  }

  st = runner->allocate_runtime_buffers(backend, cfg, max_seq_len, vram_budget_bytes);
  if (!st) return st;
  if (runner->is_moe_) {
    st = runner->init_streamer({}, vram_budget_bytes, ram_budget_bytes, &gguf);
    if (!st) return st;
  }
  if (runner->is_qwen35_hybrid_) {
    runner->reset_kv();
  }
  return runner;
}

// KV rows before the checkpoint stay in place. Only the two mutable recurrent
// buffers per layer need a copy. The engine owns the key and boundary logits.
Status CudaModelRunner::copy_delta_checkpoint(bool restore) {
  if (restore && !checkpoint_valid_)
    return Status::err(ErrorCode::InvalidArgument, "Expired recurrent checkpoint");
  if (!restore) checkpoint_valid_ = false;
  auto& drv = CudaDriver::instance();
  auto st = drv.set_current_context(backend_->context());
  if (!st) return st;
  if (!delta_checkpoint_) {
    size_t bytes = 0;
    for (const auto& gl : layers_) bytes += gl.delta_s_bytes + gl.conv_state_bytes;
    const auto used = allocated_vram_bytes();
    if (restore || !bytes || (vram_budget_ && (used >= vram_budget_ || bytes > vram_budget_ - used)))
      return Status::err(ErrorCode::OutOfMemory, "No space for hybrid checkpoint");
    auto ptr = drv.mem_alloc(bytes);
    if (!ptr) return ptr.status();
    delta_checkpoint_ = ptr.value();
    owned_allocs_.push_back(delta_checkpoint_);
    total_vram_bytes_ += bytes;
  }
  auto cursor = delta_checkpoint_;
  auto copy = [&](CuDevicePtr live, size_t bytes) {
    if (!st || !bytes) return;
    st = drv.memcpy_dtod_async(restore ? live : cursor, restore ? cursor : live,
                                bytes, backend_->stream());
    cursor += bytes;
  };
  for (const auto& gl : layers_) {
    copy(gl.delta_s, gl.delta_s_bytes);
    copy(gl.conv_state, gl.conv_state_bytes);
  }
  if (st) st = drv.stream_synchronize(backend_->stream());
  checkpoint_valid_ = bool(st);
  return st;
}

void CudaModelRunner::reset_kv() {
  decode_window_ = {};
  checkpoint_valid_ = false;
  seq_len_ = 0;
  engram_token_history_.clear();
  if (engram_) engram_->reset_state();
  if (!is_qwen35_hybrid_ || !backend_) return;
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  drv.stream_synchronize(backend_->stream());
  size_t max_bytes = 0;
  for (const auto& gl : layers_) {
    max_bytes = std::max(max_bytes, std::max(gl.delta_s_bytes, gl.conv_state_bytes));
  }
  if (max_bytes == 0) return;
  std::vector<std::byte> zeros(max_bytes, std::byte{0});
  for (const auto& gl : layers_) {
    if (gl.delta_s && gl.delta_s_bytes > 0) {
      drv.memcpy_htod(gl.delta_s, zeros.data(), gl.delta_s_bytes);
    }
    if (gl.conv_state && gl.conv_state_bytes > 0) {
      drv.memcpy_htod(gl.conv_state, zeros.data(), gl.conv_state_bytes);
    }
  }
  drv.stream_synchronize(nullptr);
}

void CudaModelRunner::enable_decode_graph(bool enabled) {
  graph_enabled_ = enabled;
  if (!enabled && backend_) {
    auto& drv = CudaDriver::instance();
    drv.set_current_context(backend_->context());
    drv.destroy_graph(decode_graph_);
    decode_graph_ = nullptr;
    for (auto& layer : layers_) {
      drv.destroy_graph(layer.delta_graph);
      layer.delta_graph = nullptr;
      layer.delta_attempted = false;
    }
  }
}

// The embedding has already been refreshed. Only immutable weights, runner-owned
// buffers and the position pointer are captured, so reset/rollback can reuse it.
Status CudaModelRunner::decode(int32_t pos, std::span<float> logits,
                               const std::atomic<bool>* cancel) {
  auto& drv = CudaDriver::instance();
  auto stream = backend_->stream();
  if (!decode_graph_) {
    const auto start = std::chrono::steady_clock::now();
    if (drv.begin_capture(stream)) {
      Status recorded;
      try {
        recorded = forward_x_device(pos, pos, pos, pos, logits, true, cancel, d_decode_pos_);
      } catch (...) {
        drv.end_capture(stream, false);
        throw;
      }
      decode_graph_ = drv.end_capture(stream, static_cast<bool>(recorded));
      if (decode_graph_) ++decode_stats_.captures;
    }
    decode_stats_.capture_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
  }

  if (cancel && cancel->load(std::memory_order_acquire))
    return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
  if (decode_graph_ && drv.set_decode_pos(d_decode_pos_, static_cast<unsigned>(pos), stream) &&
      drv.launch_graph(decode_graph_, stream)) {
    ++decode_stats_.launches;
    auto st = drv.stream_synchronize(stream);
    if (st) st = read_logits(logits);
    // After submission d_x_ may have been overwritten. Never retry that input.
    if (!st) enable_decode_graph(false);
    else seq_len_ = pos + 1;
    return st;
  }
  enable_decode_graph(false);
  auto drained = drv.stream_synchronize(stream);
  if (!drained) return drained;
  return forward_x_device(pos, pos, pos, pos, logits, true, cancel);
}

Status CudaModelRunner::forward_x_device(int32_t kv_pos, int32_t pos_t, int32_t pos_h,
                                         int32_t pos_w, std::span<float> logits_out,
                                         bool compute_logits,
                                         const std::atomic<bool>* cancel_flag, CuDevicePtr pos) {
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());

  const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
  const uint32_t QH = static_cast<uint32_t>(cfg_.num_attention_heads);
  const uint32_t KVH = static_cast<uint32_t>(cfg_.num_key_value_heads);
  const uint32_t HD = static_cast<uint32_t>(cfg_.head_dim);
  const uint32_t RDIM = static_cast<uint32_t>(effective_rope_dim(cfg_));
  const uint32_t Q_DIM = QH * HD;
  const uint32_t KV_DIM = KVH * HD;
  const uint32_t INTER = static_cast<uint32_t>(cfg_.intermediate_size);
  const uint32_t VOCAB = static_cast<uint32_t>(cfg_.vocab_size);
  const uint32_t seq_len = static_cast<uint32_t>(kv_pos + 1);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const uint64_t kv_pos_off =
      static_cast<uint64_t>(kv_pos) * static_cast<uint64_t>(KV_DIM) * sizeof(float);

  CuDevicePtr cs_row = 0;
  if (pos) {
    cs_row = d_rope_cs_;
  } else if (pos_t == pos_h && pos_t == pos_w && pos_t >= 0 && pos_t < max_seq_len_) {
    cs_row = d_rope_cs_ + static_cast<uint64_t>(pos_t) * static_cast<uint64_t>(RDIM) * sizeof(float);
  } else {
    std::vector<float> mrope_host(RDIM);
    build_mrope_cos_sin_row(cfg_, rope_inv_freq_, pos_t, pos_h, pos_w, mrope_host);
    Status mst = drv.stream_synchronize(backend_->stream());
    if (mst) mst = drv.memcpy_htod(d_mrope_cs_, mrope_host.data(), mrope_host.size() * sizeof(float));
    if (!mst) return mst;
    cs_row = d_mrope_cs_;
  }

  auto launch_linear = [&](CuDevicePtr dst, const GpuTensor& w, CuDevicePtr x_ptr,
                           uint32_t out_d, uint32_t in_d) -> Status {
    if (w.qfmt == QuantFormat::AQ2_0 || w.ggml_type == CudaBackend::kFwht256)
      return backend_->launch_projection(dst, w.ptr, w.dtype, w.qfmt, w.ggml_type,
                                         w.is_gguf_quant, x_ptr, 1, out_d, in_d,
                                         projection_buffers(w, dst, x_ptr));
    if (w.is_gguf_quant) {
      return backend_->launch_matvec_gguf(dst, w.ptr, w.ggml_type, x_ptr, out_d, in_d);
    }
    if (w.qfmt == QuantFormat::AQ8_0 || w.qfmt == QuantFormat::AQ4_0) {
      return backend_->launch_matvec_quant(dst, w.ptr, w.qfmt == QuantFormat::AQ4_0,
                                           x_ptr, out_d, in_d);
    }
    return backend_->launch_matvec(dst, w.ptr, w.dtype, x_ptr, out_d, in_d);
  };

  Status st = Status::ok();
  const uint32_t inner_dim = static_cast<uint32_t>(delta_vh_ * delta_hd_);
  auto compatible = [](const GpuTensor& w) {
    return w.is_gguf_quant && w.ggml_type == 12 && !(w.ptr & 15);
  };
  auto grouped = [&](CuDevicePtr a, CuDevicePtr wa, uint32_t rows,
                     CuDevicePtr b, CuDevicePtr wb, uint32_t rows2,
                     CuDevicePtr c = 0, CuDevicePtr wc = 0) {
    uint32_t cols = H;
    void* args[] = {&a, &wa, &d_xb_, &rows, &cols, &b, &wb, &rows2, &c, &wc};
    auto fn = vector_q4k_header(cols) ? backend_->fn_group_q4k_ : backend_->fn_group_q4k_scalar_;
    return drv.launch_kernel(fn, (rows + rows2 * (c ? 2 : 1)) / 8,
                             1, 1, 256, 1, 1, 0, backend_->stream(), args);
  };

  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
    }
    auto& gl = layers_[static_cast<size_t>(l)];

    if (engram_ && engram_->has_layer(l)) {
      st = engram_->apply_layer_cuda(*backend_, l, engram_token_history_, d_x_);
      if (!st) return st;
    }

    if (gl.is_delta_net) {
      // Only fixed runner-owned buffers participate. Routing and position-
      // dependent attention remain eager. Reset updates state in place.
      auto segment = [&]() -> Status {
        Status st = backend_->launch_rms_norm(d_xb_, d_x_, gl.in_ln.ptr, gl.in_ln.dtype, 1, H, cfg_.rms_norm_eps);
        if (st) st = launch_linear(d_qkv_, gl.qkv_proj, d_xb_, static_cast<uint32_t>(delta_conv_dim_), H);
        if (st && lora_) st = apply_lora(l, Projection::Qkv, d_xb_, d_qkv_, H, delta_conv_dim_, 1);
        if (st) st = launch_linear(d_z_, gl.z_proj, d_xb_, inner_dim, H);
        if (st && lora_) st = apply_lora(l, Projection::Z, d_xb_, d_z_, H, inner_dim, 1);
        if (st) st = launch_linear(d_alpha_, gl.alpha_proj, d_xb_, static_cast<uint32_t>(delta_vh_), H);
        if (st && lora_) st = apply_lora(l, Projection::Alpha, d_xb_, d_alpha_, H, delta_vh_, 1);
        if (st) st = launch_linear(d_beta_, gl.beta_proj, d_xb_, static_cast<uint32_t>(delta_vh_), H);
        if (st && lora_) st = apply_lora(l, Projection::Beta, d_xb_, d_beta_, H, delta_vh_, 1);
        if (st) {
          st = backend_->launch_conv1d_silu_step(d_qkv_, gl.conv_state, gl.conv1d_w.ptr,
                                                 static_cast<uint32_t>(delta_conv_dim_),
                                                 static_cast<uint32_t>(delta_conv_k_));
        }
        if (st) {
          st = backend_->launch_gated_delta_step(
              d_attn_out_, gl.delta_s, d_qkv_, d_alpha_, d_beta_, gl.ssm_a.ptr, gl.dt_bias.ptr,
              static_cast<uint32_t>(delta_kh_), static_cast<uint32_t>(delta_vh_),
              static_cast<uint32_t>(delta_hd_), gl.grouped);
        }
        if (st) {
          st = backend_->launch_rmsnorm_silu_gate(d_attn_out_, d_z_, gl.ssm_norm.ptr,
                                                  static_cast<uint32_t>(delta_vh_),
                                                  static_cast<uint32_t>(delta_hd_), cfg_.rms_norm_eps);
        }
        if (st) st = launch_linear(d_proj_out_, gl.ssm_out, d_attn_out_, H, inner_dim);
        if (st && lora_) st = apply_lora(l, Projection::SsmOut, d_attn_out_, d_proj_out_, inner_dim, H, 1);
        if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, H);
        if (st) st = backend_->launch_rms_norm(d_xb_, d_x_, gl.post_ln.ptr, gl.post_ln.dtype, 1, H, cfg_.rms_norm_eps);
        return st;
      };
      const bool eligible = gl.is_moe && graph_enabled_ && !pos && !lora_ &&
                            !engram_ && !backend_->dp4a_ && compute_logits;
      if (eligible && !gl.delta_attempted) {
        gl.delta_attempted = true;
        const auto start = std::chrono::steady_clock::now();
        if (drv.begin_capture(backend_->stream())) {
          Status recorded;
          try {
            recorded = segment();
          } catch (...) {
            drv.end_capture(backend_->stream(), false);
            throw;
          }
          gl.delta_graph = drv.end_capture(backend_->stream(), static_cast<bool>(recorded));
          if (gl.delta_graph) ++decode_stats_.delta_captures;
        }
        decode_stats_.delta_capture_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
      }
      if (eligible && gl.delta_graph) {
        // Never replay a potentially submitted recurrent state update.
        if (!drv.launch_graph(gl.delta_graph, backend_->stream()))
          return Status::err(ErrorCode::InternalError, "CUDA delta graph launch failed");
        ++decode_stats_.delta_launches;
        st = Status::ok();
      } else {
        st = segment();
      }
    } else {
      st = backend_->launch_rms_norm(d_xb_, d_x_, gl.in_ln.ptr, gl.in_ln.dtype, 1, H, cfg_.rms_norm_eps);
      if (!st) return st;
      const bool fuse = pos && !gl.is_gated_attn && H % 256 == 0 &&
                        Q_DIM % 8 == 0 && KV_DIM % 8 == 0 &&
                        compatible(gl.q_proj) && compatible(gl.k_proj) && compatible(gl.v_proj);
      if (fuse) {
        st = grouped(d_q_, gl.q_proj.ptr, Q_DIM, d_k_, gl.k_proj.ptr, KV_DIM, d_v_, gl.v_proj.ptr);
        if (st) ++decode_stats_.qkv;
      } else if (gl.is_gated_attn) {
        st = launch_linear(d_q_gate_, gl.q_proj, d_xb_, Q_DIM * 2, H);
        if (st && lora_) st = apply_lora(l, Projection::Q, d_xb_, d_q_gate_, H, Q_DIM * 2, 1);
        if (st) st = backend_->launch_split_q_gate(d_q_, d_attn_gate_, d_q_gate_, QH, HD);
      } else {
        st = launch_linear(d_q_, gl.q_proj, d_xb_, Q_DIM, H);
        if (st && lora_) st = apply_lora(l, Projection::Q, d_xb_, d_q_, H, Q_DIM, 1);
      }
      if (st && !fuse) st = launch_linear(d_k_, gl.k_proj, d_xb_, KV_DIM, H);
      if (st && lora_) st = apply_lora(l, Projection::K, d_xb_, d_k_, H, KV_DIM, 1);
      if (st && !fuse) st = launch_linear(d_v_, gl.v_proj, d_xb_, KV_DIM, H);
      if (st && lora_) st = apply_lora(l, Projection::V, d_xb_, d_v_, H, KV_DIM, 1);
      if (st && gl.q_bias.ptr && !gl.is_gated_attn) {
        st = backend_->launch_add_bias_inplace(d_q_, gl.q_bias.ptr, gl.q_bias.dtype, Q_DIM);
      }
      if (st && gl.k_bias.ptr) st = backend_->launch_add_bias_inplace(d_k_, gl.k_bias.ptr, gl.k_bias.dtype, KV_DIM);
      if (st && gl.v_bias.ptr) st = backend_->launch_add_bias_inplace(d_v_, gl.v_bias.ptr, gl.v_bias.dtype, KV_DIM);

      if (st && gl.q_norm.ptr) {
        st = backend_->launch_rms_norm(d_q_, d_q_, gl.q_norm.ptr, gl.q_norm.dtype, QH, HD, cfg_.rms_norm_eps);
      }
      if (st && gl.k_norm.ptr) {
        st = backend_->launch_rms_norm(d_k_, d_k_, gl.k_norm.ptr, gl.k_norm.dtype, KVH, HD, cfg_.rms_norm_eps);
      }

      if (st) st = backend_->launch_rope_partial(d_q_, cs_row, QH, HD, RDIM, pos);
      if (st) st = backend_->launch_rope_partial(d_k_, cs_row, KVH, HD, RDIM, pos);

      if (kv_mode_ != CudaKV::F32) {
        if (st) st = backend_->launch_kv_store_batch(gl.k_cache, d_k_, static_cast<uint32_t>(kv_pos), 1, KV_DIM, kv_mode_, 0, HD);
        if (st) st = backend_->launch_kv_store_batch(gl.v_cache, d_v_, static_cast<uint32_t>(kv_pos), 1, KV_DIM, kv_mode_, 0, HD);
        if (st) {
          st = backend_->launch_gqa_prefill(
              d_attn_out_, d_q_, gl.k_cache, gl.v_cache, d_scores_,
              static_cast<uint32_t>(max_seq_len_), static_cast<uint32_t>(kv_pos), 1,
              QH, KVH, HD, scale, kv_mode_);
        }
      } else {
        if (pos) {
          if (st) st = backend_->launch_kv_store_batch(gl.k_cache, d_k_, 0, 1, KV_DIM, CudaKV::F32, pos);
          if (st) st = backend_->launch_kv_store_batch(gl.v_cache, d_v_, 0, 1, KV_DIM, CudaKV::F32, pos);
        } else {
          if (st) st = drv.memcpy_dtod_async(gl.k_cache + kv_pos_off, d_k_, KV_DIM * sizeof(float), backend_->stream());
          if (st) st = drv.memcpy_dtod_async(gl.v_cache + kv_pos_off, d_v_, KV_DIM * sizeof(float), backend_->stream());
        }
        if (st) {
          st = backend_->launch_gqa_attention(
              d_attn_out_, d_q_, gl.k_cache, gl.v_cache, d_scores_,
              static_cast<uint32_t>(max_seq_len_), QH, KVH, HD, seq_len, scale, pos);
        }
      }
      if (st && gl.is_gated_attn) {
        st = backend_->launch_mul_sigmoid_inplace(d_attn_out_, d_attn_gate_, Q_DIM);
      }
      if (st) st = launch_linear(d_proj_out_, gl.o_proj, d_attn_out_, H, Q_DIM);
      if (st && lora_) st = apply_lora(l, Projection::O, d_attn_out_, d_proj_out_, Q_DIM, H, 1);
      if (st && gl.o_bias.ptr) st = backend_->launch_add_bias_inplace(d_proj_out_, gl.o_bias.ptr, gl.o_bias.dtype, H);
      if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, H);
      if (st) st = backend_->launch_rms_norm(d_xb_, d_x_, gl.post_ln.ptr, gl.post_ln.dtype, 1, H, cfg_.rms_norm_eps);
    }
    if (st) {
      if (gl.is_moe && moe_streamer_) {
        st = run_moe(l, gl, 1, nullptr, 0, decode_window_);
      } else {
        if (pos && H % 256 == 0 && INTER % 8 == 0 &&
            compatible(gl.gate_proj) && compatible(gl.up_proj)) {
          st = grouped(d_gate_, gl.gate_proj.ptr, INTER, d_up_, gl.up_proj.ptr, INTER);
          if (st) ++decode_stats_.gate_up;
        } else {
          st = launch_linear(d_gate_, gl.gate_proj, d_xb_, INTER, H);
          if (st && lora_) st = apply_lora(l, Projection::Gate, d_xb_, d_gate_, H, INTER, 1);
          if (st) st = launch_linear(d_up_, gl.up_proj, d_xb_, INTER, H);
          if (st && lora_) st = apply_lora(l, Projection::Up, d_xb_, d_up_, H, INTER, 1);
        }
        if (st) st = backend_->launch_swiglu(d_swi_, d_gate_, d_up_, INTER);
        if (st) st = launch_linear(d_proj_out_, gl.down_proj, d_swi_, H, INTER);
        if (st && lora_) st = apply_lora(l, Projection::Down, d_swi_, d_proj_out_, INTER, H, 1);
      }
    }
    if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, H);
    if (!st) return st;
  }

  if (compute_logits) {
    st = backend_->launch_rms_norm(d_xb_, d_x_, final_norm_.ptr, final_norm_.dtype, 1, H, cfg_.rms_norm_eps);
    if (st) st = launch_linear(d_logits_, lm_head_, d_xb_, VOCAB, H);
    if (st && lora_) st = apply_lora(-1, Projection::Output, d_xb_, d_logits_, H, VOCAB, 1);
    if (pos) return st;  // Capture ends before host synchronization and readback.
    if (st) st = drv.stream_synchronize(backend_->stream());
    if (st) st = read_logits(logits_out);
  }
  if (st) seq_len_ = kv_pos + 1;
  return st;
}

Status CudaModelRunner::upload_embeddings(std::span<const float> rows) {
  auto& drv = CudaDriver::instance();
  // Finish previous reads of d_x_ before overwriting it. Pageable HtoD may
  // return after staging, so also fence default-stream DMA before compute
  // on the nonblocking stream can consume the new rows.
  Status st = drv.stream_synchronize(backend_->stream());
  if (st) st = drv.memcpy_htod(d_x_, rows.data(), rows.size_bytes());
  if (st) st = drv.stream_synchronize(nullptr);
  return st;
}

Status CudaModelRunner::forward_embedding(std::span<const float> embedding, int32_t kv_pos,
                                          int32_t pos_t, int32_t pos_h, int32_t pos_w,
                                          std::span<float> logits_out, bool compute_logits,
                                          const std::atomic<bool>* cancel_flag) {
  if (kv_pos < 0 || kv_pos >= max_seq_len_) {
    return Status::err(ErrorCode::BoundsError, "CUDA sequence position exceeds context limit");
  }
  if (static_cast<int32_t>(embedding.size()) != cfg_.hidden_size) {
    return Status::err(ErrorCode::BoundsError, "CUDA embedding size mismatch");
  }
  if (compute_logits && logits_out.size() != size_t(cfg_.vocab_size)) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch");
  }
  if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
    return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  Status st = upload_embeddings(embedding);
  if (!st) return st;
  if (static_cast<int32_t>(engram_token_history_.size()) > kv_pos) {
    engram_token_history_.resize(static_cast<size_t>(kv_pos));
  }
  engram_token_history_.push_back(0);
  if (engram_) {
    st = engram_->begin_step_prefetch(engram_token_history_);
    if (!st) return st;
  }
  return forward_x_device(kv_pos, pos_t, pos_h, pos_w, logits_out, compute_logits, cancel_flag);
}

Status CudaModelRunner::forward_token_impl(int32_t token_id, int32_t pos,
                                           std::span<float> logits_out, bool compute_logits,
                                           const std::atomic<bool>* cancel_flag) {
  return forward_token_pos_impl(token_id, pos, pos, pos, pos, logits_out, compute_logits, cancel_flag);
}

Status CudaModelRunner::forward_token_pos(int32_t token_id, int32_t kv_pos, int32_t pos_t,
                                          int32_t pos_h, int32_t pos_w,
                                          std::span<float> logits_out, bool compute_logits,
                                          const std::atomic<bool>* cancel_flag) {
  return forward_token_pos_impl(token_id, kv_pos, pos_t, pos_h, pos_w, logits_out, compute_logits,
                                cancel_flag);
}

Status CudaModelRunner::forward_token_pos_impl(int32_t token_id, int32_t kv_pos, int32_t pos_t,
                                               int32_t pos_h, int32_t pos_w,
                                               std::span<float> logits_out, bool compute_logits,
                                               const std::atomic<bool>* cancel_flag) {
  if (kv_pos < 0 || kv_pos >= max_seq_len_) {
    return Status::err(ErrorCode::BoundsError, "CUDA sequence position exceeds context limit");
  }
  if (token_id < 0 || token_id >= cfg_.vocab_size) {
    return Status::err(ErrorCode::BoundsError, "Token ID out of range");
  }
  if (compute_logits && logits_out.size() != size_t(cfg_.vocab_size)) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch");
  }
  if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
    return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
  Status st;
  if (host_embed_is_gguf_quant_) {
    const size_t row_bytes = host_embed_view_.byte_size / static_cast<size_t>(cfg_.vocab_size);
    std::vector<float> emb_row(H);
    const size_t off = static_cast<size_t>(token_id) * row_bytes;
    st = gguf_dequantize_row(
        host_embed_ggml_type_,
        std::span<const std::byte>(host_embed_view_.data + off, row_bytes), emb_row);
    if (st) st = upload_embeddings(emb_row);
  } else if (host_embed_qfmt_ != QuantFormat::None) {
    auto rb = quant_row_bytes(host_embed_qfmt_, H);
    if (!rb) return rb.status();
    std::vector<float> emb_row(H);
    const size_t off = static_cast<size_t>(token_id) * rb.value();
    st = dequantize_row(host_embed_qfmt_,
                        std::span<const std::byte>(host_embed_view_.data + off, rb.value()),
                        emb_row);
    if (st) st = upload_embeddings(emb_row);
  } else {
    st = backend_->launch_embed_lookup(
        d_x_, embed_tokens_.ptr, embed_tokens_.dtype, static_cast<uint32_t>(token_id), H);
  }
  if (!st) return st;
  if (static_cast<int32_t>(engram_token_history_.size()) > kv_pos) {
    engram_token_history_.resize(static_cast<size_t>(kv_pos));
  }
  engram_token_history_.push_back(token_id);
  if (engram_) {
    st = engram_->begin_step_prefetch(engram_token_history_);
    if (!st) return st;
  }
  if (compute_logits && !lora_ && graph_enabled_ && d_decode_pos_ && !engram_ && !backend_->dp4a_ &&
      kv_pos == pos_t && kv_pos == pos_h && kv_pos == pos_w)
    return decode(kv_pos, logits_out, cancel_flag);
  return forward_x_device(kv_pos, pos_t, pos_h, pos_w, logits_out, compute_logits, cancel_flag);
}

Status CudaModelRunner::forward_token(int32_t token_id, int32_t pos, std::span<float> logits_out,
                                      const std::atomic<bool>* cancel_flag) {
  return forward_token_impl(token_id, pos, logits_out, true, cancel_flag);
}

Status CudaModelRunner::read_logits(std::span<float> logits) {
  auto& drv = CudaDriver::instance();
  return drv.memcpy_dtoh(logits.data(), d_logits_, logits.size_bytes());
}

CudaModelRunner::DeviceLora::~DeviceLora() {
  // A partial upload or a failed publication fence still owns all staged allocations.
  if (uploads_pending) (void)CudaDriver::instance().stream_synchronize(nullptr);
  for (auto& p : pairs) {
    if (p.a) backend->free_device(p.a);
    if (p.b) backend->free_device(p.b);
  }
  if (low) backend->free_device(low);
  if (delta) backend->free_device(delta);
}

Status CudaModelRunner::select_loras(std::span<const OutputLora> adapters,
                                     std::span<const float> scales) {
  // Stage a complete replacement before publishing it. Old weights remain usable on failure.
  if (scales.size() != adapters.size())
    return Status::err(ErrorCode::InvalidArgument, "Invalid adapter count");
  auto st = backend_->synchronize();
  if (!st) return st;
  // Both selections must fit concurrently, including both scratch vectors.
  const auto available = lora_headroom(vram_budget_, allocated_vram_bytes());
  uint64_t bytes = 0;
  auto reserve_floats = [&](size_t count) {
    if (count > (available - bytes) / sizeof(float)) return false;
    bytes += count * sizeof(float);
    return true;
  };
  size_t scratch = 0;
  for (size_t i = 0; i < adapters.size(); ++i) {
    if (!std::isfinite(scales[i]))
      return Status::err(ErrorCode::InvalidArgument, "Invalid adapter scale");
    if (!scales[i]) continue;
    for (const auto& p : adapters[i].pairs()) {
      if (p.layer >= static_cast<int>(layers_.size()))
        return Status::err(ErrorCode::InvalidArgument, "Invalid adapter layer");
      if (p.layer >= 0) {
        const auto& gl = layers_[p.layer];
        if (!p.matches_layer(gl.is_delta_net, gl.is_moe, gl.shared_inter_size, gl.shared_gate_scalar.ptr != 0))
          return Status::err(ErrorCode::InvalidArgument, "Absent adapter target");
      }
      const float factor = scales[i] * p.multiplier;
      if (!std::isfinite(factor) || std::any_of(p.b.begin(), p.b.end(),
            [factor](float v) { return !std::isfinite(v * factor); }))
        return Status::err(ErrorCode::InvalidArgument, "LoRA scale overflow");
      if (!reserve_floats(p.a.size()) || !reserve_floats(p.b.size()))
        return Status::err(ErrorCode::OutOfMemory, "LoRA weights exceed peak VRAM budget");
      scratch = std::max({scratch, size_t(p.rank), p.b.size() / p.rank});
    }
  }
  if (!reserve_floats(scratch) || !reserve_floats(scratch))
    return Status::err(ErrorCode::OutOfMemory, "LoRA scratch exceeds peak VRAM budget");

  auto next = std::make_unique<DeviceLora>();
  next->backend = backend_;
  next->bytes = bytes;
  next->uploads_pending = scratch != 0;
  auto upload = [&](CuDevicePtr& ptr, const std::vector<float>& data) {
    auto result = backend_->upload_bytes(data.data(), data.size() * sizeof(float));
    if (!result) return result.status();
    ptr = result.value();
    return Status::ok();
  };
  for (size_t i = 0; i < adapters.size(); ++i) {
    if (!scales[i]) continue;
    for (const auto& p : adapters[i].pairs()) {
      auto& d = next->pairs.emplace_back(DevicePair{p.layer, p.target, p.rank, 0, 0});
      auto b = p.b;
      for (float& v : b) v *= scales[i] * p.multiplier;
      st = upload(d.a, p.a);
      if (st) st = upload(d.b, b);
      if (!st) return st;
    }
  }
  if (scratch) {
    std::vector<float> zeros(scratch);
    st = upload(next->low, zeros);
    if (st) st = upload(next->delta, zeros);
    if (!st) return st;
    // Pageable HtoD can return after staging. The nonblocking inference stream
    // does not implicitly wait for the default stream to finish those copies.
    st = CudaDriver::instance().stream_synchronize(nullptr);
    if (!st) return st;
    next->uploads_pending = false;
  } else {
    next.reset();
  }
  lora_.swap(next);
  if (decode_graph_) {
    CudaDriver::instance().destroy_graph(decode_graph_);
    decode_graph_ = nullptr;
  }
  reset_kv();
  return Status::ok();
}

Status CudaModelRunner::apply_lora(int layer, Projection target, CuDevicePtr x, CuDevicePtr out,
                                   uint32_t in, uint32_t rows, uint32_t batch) {
  for (const auto& p : lora_->pairs) {
    if (p.layer != layer || p.target != target) continue;
    for (uint32_t i = 0; i < batch; ++i) {
      auto st = backend_->launch_matvec(lora_->low, p.a, DType::F32,
                                        x + sizeof(float) * i * in, p.rank, in);
      if (st) st = backend_->launch_matvec(lora_->delta, p.b, DType::F32, lora_->low, rows, p.rank);
      if (st) st = backend_->launch_add_inplace(out + sizeof(float) * i * rows, lora_->delta, rows);
      if (!st) return st;
    }
  }
  return Status::ok();
}

Status CudaModelRunner::run_moe(int32_t l, const GpuLayer& gl, uint32_t batch,
                                VerificationStats* verification, uint32_t cap, MoePrefillWindow window) {
  auto packed_type = [](const GpuTensor& w) -> uint32_t {
    if (w.is_gguf_quant) return w.ggml_type;
    if (w.qfmt == QuantFormat::AQ2_0) return ExpertTypes::aq2;
    if (w.qfmt == QuantFormat::AQ4_0) return uint32_t(GgmlType::Q4_0);
    if (w.qfmt == QuantFormat::AQ8_0) return uint32_t(GgmlType::Q8_0);
    return 0;
  };
  SharedExpertGpu shared{};
  const SharedExpertGpu* shared_ptr = nullptr;
  if (gl.has_shared_expert) {
    shared.gate_ptr = gl.shared_gate.ptr;
    if (lora_) {
      shared.adapt = [this, l](Projection target, CuDevicePtr x, CuDevicePtr out, uint32_t in, uint32_t rows) {
        return apply_lora(l, target, x, out, in, rows, 1);
      };
    }
    shared.up_ptr = gl.shared_up.ptr;
    shared.down_ptr = gl.shared_down.ptr;
    shared.gate_scalar_ptr = gl.shared_gate_scalar.ptr;
    shared.gate_dtype = gl.shared_gate.dtype;
    shared.up_dtype = gl.shared_up.dtype;
    shared.down_dtype = gl.shared_down.dtype;
    shared.gate_scalar_dtype = gl.shared_gate_scalar.dtype;
    shared.gate_scalar_type = packed_type(gl.shared_gate_scalar);
    shared.intermediate_size = gl.shared_inter_size;
    shared.types = {packed_type(gl.shared_gate), packed_type(gl.shared_up),
                    packed_type(gl.shared_down)};
    shared_ptr = &shared;
  }
  int next = l;
  if (expert_prefetch_ && !verification && !window.full) {
    for (size_t distance = 1; distance < layers_.size(); ++distance) {
      const int candidate = static_cast<int>((l + distance) % layers_.size());
      if (layers_[candidate].is_moe) {
        next = candidate;
        break;
      }
    }
    // For a single routed layer, use the previous step during router compute.
    if (next == l) (void)moe_streamer_->prefetch_experts(l, moe_streamer_->previous_route(l));
  }
  std::vector<int32_t> predictions;
  auto st = moe_streamer_->forward_layer(
      l, gl.router_gate.ptr, gl.router_gate.dtype, d_xb_, d_proj_out_, d_gate_, d_up_,
      d_swi_, d_exp_out_, d_router_logits_, shared_ptr, verification ? nullptr : expert_scheduler_,
      packed_type(gl.router_gate), batch, verification, cap, &predictions,
      !verification && batch > moe_tile_rows && (is_qwen35_hybrid_ || window.full), window);
  if (!st || next == l) return st;

  // Queue after consumption fences are recorded. Before this layer runs,
  // predicted weights may still be resident but about to be evicted.
  const auto& ids = next == l + 1 && !predictions.empty()
                        ? predictions : moe_streamer_->previous_route(next);
  (void)moe_streamer_->prefetch_experts(next, ids);
  return st;
}

Status CudaModelRunner::verify_draft(std::span<const int32_t> draft,
                                     std::vector<std::vector<float>>& logits,
                                     VerificationStats& stats, uint32_t cap,
                                     const std::atomic<bool>* cancel) {
  if (draft.empty() || draft.size() > verification_capacity() || is_qwen35_hybrid_ || engram_)
    return Status::err(ErrorCode::InvalidArgument, "Unsupported CUDA verification batch");
  if (moe_streamer_) {
    auto st = moe_streamer_->synchronize_prefetch();
    if (!st) return st;
  }
  const auto start = logits.size();
  auto st = forward_prefill_batch(draft, seq_len_, {}, false, cancel, &logits, &stats, cap);
  if (!st) logits.resize(start);
  else ++stats.batches;
  return st;
}

Status CudaModelRunner::forward_prefill_batch(std::span<const int32_t> tokens, int32_t base_pos,
                                              std::span<float> logits_out, bool compute_logits,
                                              const std::atomic<bool>* cancel_flag,
                                              std::vector<std::vector<float>>* rows,
                                              VerificationStats* verification, uint32_t cap, MoePrefillWindow window) {
  if (tokens.empty() || tokens.size() > prefill_batch_) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid CUDA prefill batch size");
  }
  const auto batch = static_cast<uint32_t>(tokens.size());
  if (base_pos < 0 || int64_t(base_pos) + batch > max_seq_len_) {
    return Status::err(ErrorCode::BoundsError, "CUDA prefill batch exceeds context limit");
  }
  if (compute_logits && logits_out.size() != size_t(cfg_.vocab_size)) {
    return Status::err(ErrorCode::BoundsError, "logits_out size mismatch");
  }
  if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
    return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());

  const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
  const uint32_t QH = static_cast<uint32_t>(cfg_.num_attention_heads);
  const uint32_t KVH = static_cast<uint32_t>(cfg_.num_key_value_heads);
  const uint32_t HD = static_cast<uint32_t>(cfg_.head_dim);
  const uint32_t Q_DIM = QH * HD;
  const uint32_t KV_DIM = KVH * HD;
  const uint32_t INTER = static_cast<uint32_t>(cfg_.intermediate_size);
  const uint32_t VOCAB = static_cast<uint32_t>(cfg_.vocab_size);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

  Status st;
  if (host_embed_is_gguf_quant_ || host_embed_qfmt_ != QuantFormat::None) {
    std::vector<float> emb_batch(static_cast<size_t>(batch) * H);
    const size_t gguf_row_bytes =
        host_embed_is_gguf_quant_ ? (host_embed_view_.byte_size / static_cast<size_t>(cfg_.vocab_size)) : 0;
    size_t quant_rb = 0;
    if (!host_embed_is_gguf_quant_) {
      auto rb = quant_row_bytes(host_embed_qfmt_, H);
      if (!rb) return rb.status();
      quant_rb = rb.value();
    }
    for (uint32_t b = 0; b < batch; ++b) {
      const int32_t tid = tokens[b];
      if (tid < 0 || tid >= cfg_.vocab_size) {
        return Status::err(ErrorCode::BoundsError, "Token ID out of range");
      }
      std::span<float> dst_span(emb_batch.data() + static_cast<size_t>(b) * H, H);
      if (host_embed_is_gguf_quant_) {
        const size_t off = static_cast<size_t>(tid) * gguf_row_bytes;
        st = gguf_dequantize_row(
            host_embed_ggml_type_,
            std::span<const std::byte>(host_embed_view_.data + off, gguf_row_bytes), dst_span);
      } else {
        const size_t off = static_cast<size_t>(tid) * quant_rb;
        st = dequantize_row(host_embed_qfmt_,
                            std::span<const std::byte>(host_embed_view_.data + off, quant_rb),
                            dst_span);
      }
      if (!st) return st;
    }
    st = upload_embeddings(emb_batch);
    if (!st) return st;
  } else {
    for (uint32_t b = 0; b < batch; ++b) {
      const int32_t tid = tokens[b];
      if (tid < 0 || tid >= cfg_.vocab_size) {
        return Status::err(ErrorCode::BoundsError, "Token ID out of range");
      }
      const CuDevicePtr dst_x = d_x_ + static_cast<uint64_t>(b) * H * sizeof(float);
      st = backend_->launch_embed_lookup(
          dst_x, embed_tokens_.ptr, embed_tokens_.dtype, static_cast<uint32_t>(tid), H);
      if (!st) return st;
    }
  }

  auto launch_gemm = [&](CuDevicePtr dst, const GpuTensor& w, CuDevicePtr x_ptr,
                         uint32_t out_d, uint32_t in_d) -> Status {
    // Validate the whole allocation before slicing into tiles. Two-bit
    // dispatch already uses one GEMV per token, including verification.
    if (w.qfmt == QuantFormat::AQ2_0 || w.ggml_type == CudaBackend::kFwht256)
      return backend_->launch_projection(dst, w.ptr, w.dtype, w.qfmt, w.ggml_type,
                                         w.is_gguf_quant, x_ptr, batch, out_d, in_d,
                                         projection_buffers(w, dst, x_ptr));
    // Match decode reductions even for packed weights.
    if (verification) {
      for (uint32_t i = 0; i < batch; ++i) {
        auto status = backend_->launch_gemm_b8(dst + sizeof(float) * i * out_d, w.ptr,
            w.dtype, w.qfmt, w.ggml_type, w.is_gguf_quant,
            x_ptr + sizeof(float) * i * in_d, 1, out_d, in_d);
        if (!status) return status;
      }
      return Status::ok();
    }
    // Preserve the original projection reduction order across wider MoE windows.
    const auto tile = is_moe_ && (is_qwen35_hybrid_ || window.full) ? moe_tile_rows : batch;
    for (uint32_t row = 0; row < batch; row += tile) {
      auto status = backend_->launch_projection(
          dst + size_t(row) * sizeof(float) * out_d, w.ptr, w.dtype, w.qfmt, w.ggml_type,
          w.is_gguf_quant, x_ptr + size_t(row) * sizeof(float) * in_d,
          std::min(tile, batch - row), out_d, in_d);
      if (!status) return status;
    }
    return Status::ok();
  };

  if (engram_) {
    engram_token_history_.resize(base_pos);
    engram_token_history_.insert(engram_token_history_.end(), tokens.begin(), tokens.end());
    for (uint32_t i = 1; i <= batch; ++i) {
      st = engram_->begin_step_prefetch(std::span(engram_token_history_).first(base_pos + i));
      if (!st) return st;
    }
  }
  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
    }
    const auto& gl = layers_[static_cast<size_t>(l)];

    if (engram_ && engram_->has_layer(l)) {
      st = engram_->apply_layer_cuda(*backend_, l, engram_token_history_, d_x_, batch);
      if (!st) return st;
    }
    st = backend_->launch_rms_norm(d_xb_, d_x_, gl.in_ln.ptr, gl.in_ln.dtype, batch, H, cfg_.rms_norm_eps);
    if (gl.is_delta_net) {
      const uint32_t inner = delta_vh_ * delta_hd_;
      if (st) st = launch_gemm(d_qkv_, gl.qkv_proj, d_xb_, delta_conv_dim_, H);
      if (st && lora_) st = apply_lora(l, Projection::Qkv, d_xb_, d_qkv_, H, delta_conv_dim_, batch);
      if (st) st = launch_gemm(d_z_, gl.z_proj, d_xb_, inner, H);
      if (st && lora_) st = apply_lora(l, Projection::Z, d_xb_, d_z_, H, inner, batch);
      if (st) st = launch_gemm(d_alpha_, gl.alpha_proj, d_xb_, delta_vh_, H);
      if (st && lora_) st = apply_lora(l, Projection::Alpha, d_xb_, d_alpha_, H, delta_vh_, batch);
      if (st) st = launch_gemm(d_beta_, gl.beta_proj, d_xb_, delta_vh_, H);
      if (st && lora_) st = apply_lora(l, Projection::Beta, d_xb_, d_beta_, H, delta_vh_, batch);

      // The stream orders both recurrent updates across rows and chunk boundaries.
      for (uint32_t row = 0; st && row < batch; ++row) {
        const size_t stride = row * sizeof(float);
        const auto qkv = d_qkv_ + stride * delta_conv_dim_;
        st = backend_->launch_conv1d_silu_step(qkv, gl.conv_state, gl.conv1d_w.ptr,
                                               delta_conv_dim_, delta_conv_k_);
        if (st) st = backend_->launch_gated_delta_step(
            d_attn_out_ + stride * inner, gl.delta_s, qkv, d_alpha_ + stride * delta_vh_,
            d_beta_ + stride * delta_vh_, gl.ssm_a.ptr, gl.dt_bias.ptr,
            delta_kh_, delta_vh_, delta_hd_, gl.grouped);
      }
      if (st) st = backend_->launch_rmsnorm_silu_gate(
          d_attn_out_, d_z_, gl.ssm_norm.ptr, batch * delta_vh_, delta_hd_, cfg_.rms_norm_eps);
      if (st) st = launch_gemm(d_proj_out_, gl.ssm_out, d_attn_out_, H, inner);
      if (st && lora_) st = apply_lora(l, Projection::SsmOut, d_attn_out_, d_proj_out_, inner, H, batch);
    } else {
      if (gl.is_gated_attn) {
        if (st) st = launch_gemm(d_q_gate_, gl.q_proj, d_xb_, 2 * Q_DIM, H);
        if (st && lora_) st = apply_lora(l, Projection::Q, d_xb_, d_q_gate_, H, 2 * Q_DIM, batch);
        if (st) st = backend_->launch_split_q_gate(d_q_, d_attn_gate_, d_q_gate_, batch * QH, HD);
      } else if (st) {
        st = launch_gemm(d_q_, gl.q_proj, d_xb_, Q_DIM, H);
        if (st && lora_) st = apply_lora(l, Projection::Q, d_xb_, d_q_, H, Q_DIM, batch);
      }
      if (st) st = launch_gemm(d_k_, gl.k_proj, d_xb_, KV_DIM, H);
      if (st && lora_) st = apply_lora(l, Projection::K, d_xb_, d_k_, H, KV_DIM, batch);
      if (st) st = launch_gemm(d_v_, gl.v_proj, d_xb_, KV_DIM, H);
      if (st && lora_) st = apply_lora(l, Projection::V, d_xb_, d_v_, H, KV_DIM, batch);
      if (st && !gl.is_gated_attn && gl.q_bias.ptr) st = backend_->launch_add_bias_batch(d_q_, gl.q_bias.ptr, gl.q_bias.dtype, batch, Q_DIM);
      if (st && gl.k_bias.ptr) st = backend_->launch_add_bias_batch(d_k_, gl.k_bias.ptr, gl.k_bias.dtype, batch, KV_DIM);
      if (st && gl.v_bias.ptr) st = backend_->launch_add_bias_batch(d_v_, gl.v_bias.ptr, gl.v_bias.dtype, batch, KV_DIM);

      if (st && gl.q_norm.ptr) {
        st = backend_->launch_rms_norm(d_q_, d_q_, gl.q_norm.ptr, gl.q_norm.dtype, batch * QH, HD, cfg_.rms_norm_eps);
      }
      if (st && gl.k_norm.ptr) {
        st = backend_->launch_rms_norm(d_k_, d_k_, gl.k_norm.ptr, gl.k_norm.dtype, batch * KVH, HD, cfg_.rms_norm_eps);
      }

      const uint32_t rotary = effective_rope_dim(cfg_);
      if (gl.is_gated_attn && rotary != HD) {
        for (uint32_t row = 0; st && row < batch; ++row) {
          const auto cs = d_rope_cs_ + (base_pos + row) * sizeof(float) * rotary;
          st = backend_->launch_rope_partial(d_q_ + row * sizeof(float) * Q_DIM, cs, QH, HD, rotary);
          if (st) st = backend_->launch_rope_partial(d_k_ + row * sizeof(float) * KV_DIM, cs, KVH, HD, rotary);
        }
      } else {
        if (st) st = backend_->launch_rope_batch(d_q_, d_rope_cs_, static_cast<uint32_t>(base_pos), batch, QH, HD);
        if (st) st = backend_->launch_rope_batch(d_k_, d_rope_cs_, static_cast<uint32_t>(base_pos), batch, KVH, HD);
      }
      if (st) st = backend_->launch_kv_store_batch(gl.k_cache, d_k_, static_cast<uint32_t>(base_pos), batch, KV_DIM, kv_mode_, 0, HD);
      if (st) st = backend_->launch_kv_store_batch(gl.v_cache, d_v_, static_cast<uint32_t>(base_pos), batch, KV_DIM, kv_mode_, 0, HD);

      if (verification && kv_mode_ == CudaKV::F32) {
        for (uint32_t i = 0; st && i < batch; ++i) {
          const auto offset = sizeof(float) * i * Q_DIM;
          st = backend_->launch_gqa_attention(d_attn_out_ + offset, d_q_ + offset,
              gl.k_cache, gl.v_cache, d_scores_, max_seq_len_, QH, KVH, HD, base_pos + i + 1, scale);
        }
      } else if (st) {
        // Reuse score scratch across causal tiles, even for a full context.
        const auto step = window.full ? moe_tile_rows : batch;
        for (uint32_t row = 0; st && row < batch; row += step) {
          const auto offset = sizeof(float) * row * Q_DIM;
          st = backend_->launch_gqa_prefill(
              d_attn_out_ + offset, d_q_ + offset, gl.k_cache, gl.v_cache, d_scores_,
              static_cast<uint32_t>(max_seq_len_), base_pos + row, std::min(step, batch - row),
              QH, KVH, HD, scale, kv_mode_);
        }
      }
      if (st && gl.is_gated_attn)
        st = backend_->launch_mul_sigmoid_inplace(d_attn_out_, d_attn_gate_, batch * Q_DIM);
      if (st) st = launch_gemm(d_proj_out_, gl.o_proj, d_attn_out_, H, Q_DIM);
      if (st && lora_) st = apply_lora(l, Projection::O, d_attn_out_, d_proj_out_, Q_DIM, H, batch);
      if (st && gl.o_bias.ptr) st = backend_->launch_add_bias_batch(d_proj_out_, gl.o_bias.ptr, gl.o_bias.dtype, batch, H);
    }
    if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, batch * H);

    if (st) st = backend_->launch_rms_norm(d_xb_, d_x_, gl.post_ln.ptr, gl.post_ln.dtype, batch, H, cfg_.rms_norm_eps);
    if (gl.is_moe && moe_streamer_) {
      if (st) st = run_moe(l, gl, batch, verification, cap, window);
    } else {
      if (st) st = launch_gemm(d_gate_, gl.gate_proj, d_xb_, INTER, H);
      if (st && lora_) st = apply_lora(l, Projection::Gate, d_xb_, d_gate_, H, INTER, batch);
      if (st) st = launch_gemm(d_up_, gl.up_proj, d_xb_, INTER, H);
      if (st && lora_) st = apply_lora(l, Projection::Up, d_xb_, d_up_, H, INTER, batch);
      if (st) st = backend_->launch_swiglu(d_swi_, d_gate_, d_up_, batch * INTER);
      if (st) st = launch_gemm(d_proj_out_, gl.down_proj, d_swi_, H, INTER);
      if (st && lora_) st = apply_lora(l, Projection::Down, d_swi_, d_proj_out_, INTER, H, batch);
    }
    if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, batch * H);
    if (!st) return st;
  }

  for (uint32_t i = rows ? 0 : batch - 1; (rows || compute_logits) && i < batch; ++i) {
    if (rows) logits_out = rows->emplace_back(VOCAB);
    const CuDevicePtr last_x = d_x_ + static_cast<uint64_t>(i) * H * sizeof(float);
    st = backend_->launch_rms_norm(d_xb_, last_x, final_norm_.ptr, final_norm_.dtype, 1, H, cfg_.rms_norm_eps);
    if (st) {
      st = backend_->launch_gemm_b8(
          d_logits_, lm_head_.ptr, lm_head_.dtype, lm_head_.qfmt, lm_head_.ggml_type,
          lm_head_.is_gguf_quant, d_xb_, 1, VOCAB, H,
          projection_buffers(lm_head_, d_logits_, d_xb_));
    }
    if (st && lora_) st = apply_lora(-1, Projection::Output, d_xb_, d_logits_, H, VOCAB, 1);
    if (st) st = drv.stream_synchronize(backend_->stream());
    if (st) st = read_logits(logits_out);
    if (!st) return st;
  }

  if (!verification) ++prefill_batches_;
  seq_len_ = base_pos + static_cast<int32_t>(batch);
  return Status::ok();
}

Status CudaModelRunner::forward_wide_moe(std::span<const int32_t> tokens,
                                          std::span<float> logits,
                                          const std::atomic<bool>* cancel,
                                          MoePrefillWindow window) {
  auto& drv = CudaDriver::instance();
  auto st = drv.set_current_context(backend_->context());
  if (!st) return st;
  if (cancel && cancel->load(std::memory_order_acquire))
    return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");

  // Keep decode pointers stable outside this call. Only tensors whose first
  // dimension is the row count need slices of the temporary allocation.
  struct Slice { CuDevicePtr* field; CuDevicePtr saved; size_t offset, bytes; };
  std::vector<Slice> slices;
  size_t total = 0;
  const bool dense = std::any_of(layers_.begin(), layers_.end(),
                                 [](const auto& layer) { return !layer.is_moe; });
  for (auto field : {&d_x_, &d_xb_, &d_q_, &d_k_, &d_v_, &d_attn_out_, &d_proj_out_,
                     &d_qkv_, &d_z_, &d_alpha_, &d_beta_, &d_q_gate_, &d_attn_gate_,
                     &d_exp_out_, &d_gate_, &d_up_, &d_swi_}) {
    if (!*field) continue;
    const bool mlp = field == &d_gate_ || field == &d_up_ || field == &d_swi_;
    if (mlp && !dense) continue;
    const size_t base = runtime_bytes_.at(*field);
    const size_t row = mlp ? size_t(cfg_.intermediate_size) * sizeof(float)
                           : base / moe_tile_rows;
    if (row > SIZE_MAX / tokens.size())
      return Status::err(ErrorCode::BoundsError, "MoE row size overflow");
    const size_t bytes = row * tokens.size();
    if (bytes <= base) continue;
    slices.push_back({field, *field, total, bytes});
    if (!append_moe_scratch(bytes, total))
      return Status::err(ErrorCode::BoundsError, "MoE scratch overflow");
  }
  const auto fixed = total_vram_bytes_ + (lora_ ? lora_->bytes : 0);
  if (vram_budget_ && (fixed >= vram_budget_ || total > vram_budget_ - fixed ||
      moe_streamer_->slot_bytes() > vram_budget_ - fixed - total))
    return Status::err(ErrorCode::OutOfMemory, "Full prompt needs scratch and one expert");
  owned_allocs_.reserve(owned_allocs_.size() + 1);
  st = moe_streamer_->synchronize_prefetch();
  if (!st) return st;
  const auto reduced = resized_expert_budget(vram_budget_, total_vram_bytes_ + total,
      lora_ ? lora_->bytes : 0, delta_checkpoint_ != 0, checkpoint_reserve_);
  st = moe_streamer_->resize_budget(reduced, expert_ram_budget_);
  if (!st) return st;
  auto arena = drv.mem_alloc(total);
  if (!arena) {
    auto restored = resize_moe_budget(vram_budget_, expert_ram_budget_);
    return restored ? arena.status() : restored;
  }
  total_vram_bytes_ += total;
  owned_allocs_.push_back(arena.value());
  auto release = [&]() -> Status {
    // On a failed fence retain ownership until runner destruction.
    auto done = drv.stream_synchronize(backend_->stream());
    for (auto& slice : slices) {
      runtime_bytes_.erase(arena.value() + slice.offset);
      *slice.field = slice.saved;
    }
    if (!done) return done;
    done = drv.mem_free(arena.value());
    if (!done) return done;
    owned_allocs_.pop_back();
    total_vram_bytes_ -= total;
    return resize_moe_budget(vram_budget_, expert_ram_budget_);
  };
  try {
    for (auto& slice : slices) {
      *slice.field = arena.value() + slice.offset;
      runtime_bytes_.emplace(*slice.field, slice.bytes);
    }
    st = forward_prefill_batch(tokens, seq_len_, logits, true, cancel, nullptr, nullptr, 0, window);
  } catch (...) {
    (void)release();
    throw;
  }
  auto restored = release();
  return restored ? st : restored;
}

Status CudaModelRunner::forward_sequence(std::span<const int32_t> tokens,
                                         std::span<float> final_logits_out,
                                         const std::atomic<bool>* cancel_flag) {
  if (tokens.empty()) return Status::err(ErrorCode::InvalidArgument, "Empty token span");
  if (seq_len_ < 0 || seq_len_ > max_seq_len_ ||
      tokens.size() > size_t(max_seq_len_ - seq_len_))
    return Status::err(ErrorCode::BoundsError, "CUDA sequence exceeds context limit");
  if (tokens.size() == 1) {
    return forward_token(tokens[0], seq_len_, final_logits_out, cancel_flag);
  }
  auto window = moe_streamer_ ? moe_streamer_->begin_prefill() : MoePrefillWindow{};
  window.full = full_prefill_;
  if (window.full) {
    auto st = tokens.size() > moe_tile_rows
        ? forward_wide_moe(tokens, final_logits_out, cancel_flag, window)
        : forward_prefill_batch(tokens, seq_len_, final_logits_out, true, cancel_flag,
                                nullptr, nullptr, 0, window);
    if (st) {
      decode_window_ = window;
      decode_window_.full = false;
      decode_window_.decode = true;
    }
    return st;
  }
  size_t offset = 0;
  while (offset < tokens.size()) {
    const size_t chunk = std::min(static_cast<size_t>(prefill_batch_), tokens.size() - offset);
    const bool is_last = (offset + chunk == tokens.size());
    Status st = forward_prefill_batch(tokens.subspan(offset, chunk), seq_len_,
                                      final_logits_out, is_last, cancel_flag, nullptr, nullptr, 0, window);
    if (!st) return st;
    offset += chunk;
  }
  // Immutable experts can be reloaded from backing storage. As after a
  // full prefill, avoid copying every victim to host on the decode path.
  // Keep tiled prefill's ordinary LRU policy by leaving the window inactive.
  decode_window_ = {};
  decode_window_.decode = true;
  return Status::ok();
}

}  // namespace aether
