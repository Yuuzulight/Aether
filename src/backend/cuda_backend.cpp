#include "aether/backend/cuda_backend.hpp"

#include <cmath>
#include <cstring>

#include "aether/backend/cuda_ptx.hpp"
#include "aether/core/dtype.hpp"

namespace aether {

namespace {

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

  auto mod_res = drv.load_ptx(kAetherCudaPtx);
  if (!mod_res) return mod_res.status();
  backend->mod_ = mod_res.value();

  auto load_fn = [&](CuFunction& dst, const char* name) -> Status {
    auto f = drv.get_function(backend->mod_, name);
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
  if (st) st = load_fn(backend->fn_mv_aq4_, "matvec_aq4_0");
  if (st) st = load_fn(backend->fn_add_f32_, "add_inplace_f32");
  if (st) st = load_fn(backend->fn_bias_bf16_, "add_bias_bf16");
  if (st) st = load_fn(backend->fn_bias_f16_, "add_bias_f16");
  if (st) st = load_fn(backend->fn_swiglu_f32_, "swiglu_f32");
  if (st) st = load_fn(backend->fn_emb_f32_, "embed_lookup_f32");
  if (st) st = load_fn(backend->fn_emb_bf16_, "embed_lookup_bf16");
  if (st) st = load_fn(backend->fn_emb_f16_, "embed_lookup_f16");
  if (st) st = load_fn(backend->fn_gqa_f32_, "gqa_attention_f32");
  if (!st) return st;

  return backend;
}

CudaBackend::~CudaBackend() {
  auto& drv = CudaDriver::instance();
  if (ctx_) drv.set_current_context(ctx_);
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
  CuFunction fn = is_aq4 ? fn_mv_aq4_ : fn_mv_aq8_;
  void* params[] = {&d_out, &d_w, &d_x, &out_dim, &in_dim};
  return CudaDriver::instance().launch_kernel(
      fn, ceil_div(out_dim, 8), 1, 1, 256, 1, 1, 0, stream_, params);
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
                                         uint32_t seq_len, float scale) {
  void* params[] = {&d_out, &d_q, &d_k, &d_v, &d_scores, &scores_stride,
                    &num_q_heads, &num_kv_heads, &head_dim, &seq_len, &scale};
  return CudaDriver::instance().launch_kernel(
      fn_gqa_f32_, num_q_heads, 1, 1, 128, 1, 1, 0, stream_, params);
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
  if (!backend_) return;
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  for (CuDevicePtr p : owned_allocs_) {
    drv.mem_free(p);
  }
  owned_allocs_.clear();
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

Result<std::unique_ptr<CudaModelRunner>> CudaModelRunner::create(
    CudaBackend& backend, const ModelConfig& cfg, SafetensorsArchive& archive,
    int32_t max_seq_len, uint64_t vram_budget_bytes, const QuantManifest* quant_manifest) {
  Status cfg_ok = cfg.validate();
  if (!cfg_ok) return cfg_ok;
  if (max_seq_len <= 0) return Status::err(ErrorCode::InvalidArgument, "max_seq_len must be > 0");

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend.context());

  auto runner = std::unique_ptr<CudaModelRunner>(new CudaModelRunner());
  runner->backend_ = &backend;
  runner->cfg_ = cfg;
  runner->max_seq_len_ = max_seq_len;
  runner->quant_manifest_ = quant_manifest;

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

  const size_t kv_stride =
      static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim);
  const size_t kv_layer_bytes =
      static_cast<size_t>(max_seq_len) * kv_stride * sizeof(float);

  runner->layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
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
    if (st) st = check_and_upload(p + "mlp.gate_proj.weight", true, gl.gate_proj);
    if (st) st = check_and_upload(p + "mlp.up_proj.weight", true, gl.up_proj);
    if (st) st = check_and_upload(p + "mlp.down_proj.weight", true, gl.down_proj);
    if (st) st = alloc_tracked(kv_layer_bytes, gl.k_cache);
    if (st) st = alloc_tracked(kv_layer_bytes, gl.v_cache);
    if (!st) return st;
    runner->kv_bytes_ += 2ull * kv_layer_bytes;
  }

  // Precompute RoPE cos/sin table on host in double for exact parity
  std::vector<float> rope_cs(static_cast<size_t>(max_seq_len) * static_cast<size_t>(cfg.head_dim));
  const int32_t half = cfg.head_dim / 2;
  for (int32_t pos = 0; pos < max_seq_len; ++pos) {
    for (int32_t i = 0; i < half; ++i) {
      const double inv_freq =
          1.0 / std::pow(cfg.rope_theta, static_cast<double>(2 * i) / cfg.head_dim);
      const double ang = static_cast<double>(pos) * inv_freq;
      const size_t base = static_cast<size_t>(pos) * static_cast<size_t>(cfg.head_dim) +
                          static_cast<size_t>(2 * i);
      rope_cs[base] = static_cast<float>(std::cos(ang));
      rope_cs[base + 1] = static_cast<float>(std::sin(ang));
    }
  }
  auto cs_ptr = backend.upload_bytes(rope_cs.data(), rope_cs.size() * sizeof(float));
  if (!cs_ptr) return cs_ptr.status();
  runner->d_rope_cs_ = cs_ptr.value();
  runner->owned_allocs_.push_back(runner->d_rope_cs_);
  runner->total_vram_bytes_ += rope_cs.size() * sizeof(float);

  const size_t h_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(float);
  const size_t q_bytes =
      static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(cfg.head_dim) * sizeof(float);
  const size_t kv_bytes =
      static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * sizeof(float);
  const size_t inter_bytes = static_cast<size_t>(cfg.intermediate_size) * sizeof(float);
  const size_t logits_bytes = static_cast<size_t>(cfg.vocab_size) * sizeof(float);
  const size_t scores_bytes =
      static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(max_seq_len) * sizeof(float);

  if (st) st = alloc_tracked(h_bytes, runner->d_x_);
  if (st) st = alloc_tracked(h_bytes, runner->d_xb_);
  if (st) st = alloc_tracked(q_bytes, runner->d_q_);
  if (st) st = alloc_tracked(kv_bytes, runner->d_k_);
  if (st) st = alloc_tracked(kv_bytes, runner->d_v_);
  if (st) st = alloc_tracked(q_bytes, runner->d_attn_out_);
  if (st) st = alloc_tracked(h_bytes, runner->d_proj_out_);
  if (st) st = alloc_tracked(inter_bytes, runner->d_gate_);
  if (st) st = alloc_tracked(inter_bytes, runner->d_up_);
  if (st) st = alloc_tracked(inter_bytes, runner->d_swi_);
  if (st) st = alloc_tracked(logits_bytes, runner->d_logits_);
  if (st) st = alloc_tracked(scores_bytes, runner->d_scores_);
  if (!st) return st;

  return runner;
}

void CudaModelRunner::reset_kv() { seq_len_ = 0; }

Status CudaModelRunner::forward_token(int32_t token_id, int32_t pos, std::span<float> logits_out,
                                      const std::atomic<bool>* cancel_flag) {
  if (pos < 0 || pos >= max_seq_len_) {
    return Status::err(ErrorCode::BoundsError, "CUDA sequence position exceeds context limit");
  }
  if (token_id < 0 || token_id >= cfg_.vocab_size) {
    return Status::err(ErrorCode::BoundsError, "Token ID out of range");
  }
  if (static_cast<int32_t>(logits_out.size()) != cfg_.vocab_size) {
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
  const uint32_t seq_len = static_cast<uint32_t>(pos + 1);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  const CuDevicePtr cs_row =
      d_rope_cs_ + static_cast<uint64_t>(pos) * static_cast<uint64_t>(HD) * sizeof(float);
  const uint64_t kv_pos_off =
      static_cast<uint64_t>(pos) * static_cast<uint64_t>(KV_DIM) * sizeof(float);

  auto launch_linear = [&](CuDevicePtr dst, const GpuTensor& w, CuDevicePtr x_ptr,
                           uint32_t out_d, uint32_t in_d) -> Status {
    if (w.qfmt == QuantFormat::AQ8_0 || w.qfmt == QuantFormat::AQ4_0) {
      return backend_->launch_matvec_quant(dst, w.ptr, w.qfmt == QuantFormat::AQ4_0,
                                           x_ptr, out_d, in_d);
    }
    return backend_->launch_matvec(dst, w.ptr, w.dtype, x_ptr, out_d, in_d);
  };

  Status st;
  if (host_embed_qfmt_ != QuantFormat::None) {
    auto rb = quant_row_bytes(host_embed_qfmt_, H);
    if (!rb) return rb.status();
    std::vector<float> emb_row(H);
    const size_t off = static_cast<size_t>(token_id) * rb.value();
    st = dequantize_row(host_embed_qfmt_,
                        std::span<const std::byte>(host_embed_view_.data + off, rb.value()),
                        emb_row);
    if (st) st = drv.memcpy_htod_async(d_x_, emb_row.data(), H * sizeof(float), backend_->stream());
  } else {
    st = backend_->launch_embed_lookup(
        d_x_, embed_tokens_.ptr, embed_tokens_.dtype, static_cast<uint32_t>(token_id), H);
  }
  if (!st) return st;

  for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "CUDA inference cancelled");
    }
    const auto& gl = layers_[static_cast<size_t>(l)];

    st = backend_->launch_rms_norm(d_xb_, d_x_, gl.in_ln.ptr, gl.in_ln.dtype, 1, H, cfg_.rms_norm_eps);
    if (st) st = launch_linear(d_q_, gl.q_proj, d_xb_, Q_DIM, H);
    if (st) st = launch_linear(d_k_, gl.k_proj, d_xb_, KV_DIM, H);
    if (st) st = launch_linear(d_v_, gl.v_proj, d_xb_, KV_DIM, H);
    if (st && gl.q_bias.ptr) st = backend_->launch_add_bias_inplace(d_q_, gl.q_bias.ptr, gl.q_bias.dtype, Q_DIM);
    if (st && gl.k_bias.ptr) st = backend_->launch_add_bias_inplace(d_k_, gl.k_bias.ptr, gl.k_bias.dtype, KV_DIM);
    if (st && gl.v_bias.ptr) st = backend_->launch_add_bias_inplace(d_v_, gl.v_bias.ptr, gl.v_bias.dtype, KV_DIM);

    if (st && gl.q_norm.ptr) {
      st = backend_->launch_rms_norm(d_q_, d_q_, gl.q_norm.ptr, gl.q_norm.dtype, QH, HD, cfg_.rms_norm_eps);
    }
    if (st && gl.k_norm.ptr) {
      st = backend_->launch_rms_norm(d_k_, d_k_, gl.k_norm.ptr, gl.k_norm.dtype, KVH, HD, cfg_.rms_norm_eps);
    }

    if (st) st = backend_->launch_rope_inplace(d_q_, cs_row, QH, HD);
    if (st) st = backend_->launch_rope_inplace(d_k_, cs_row, KVH, HD);

    if (st) st = drv.memcpy_dtod_async(gl.k_cache + kv_pos_off, d_k_, KV_DIM * sizeof(float), backend_->stream());
    if (st) st = drv.memcpy_dtod_async(gl.v_cache + kv_pos_off, d_v_, KV_DIM * sizeof(float), backend_->stream());

    if (st) {
      st = backend_->launch_gqa_attention(
          d_attn_out_, d_q_, gl.k_cache, gl.v_cache, d_scores_,
          static_cast<uint32_t>(max_seq_len_), QH, KVH, HD, seq_len, scale);
    }
    if (st) st = launch_linear(d_proj_out_, gl.o_proj, d_attn_out_, H, Q_DIM);
    if (st && gl.o_bias.ptr) st = backend_->launch_add_bias_inplace(d_proj_out_, gl.o_bias.ptr, gl.o_bias.dtype, H);
    if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, H);

    if (st) st = backend_->launch_rms_norm(d_xb_, d_x_, gl.post_ln.ptr, gl.post_ln.dtype, 1, H, cfg_.rms_norm_eps);
    if (st) st = launch_linear(d_gate_, gl.gate_proj, d_xb_, INTER, H);
    if (st) st = launch_linear(d_up_, gl.up_proj, d_xb_, INTER, H);
    if (st) st = backend_->launch_swiglu(d_swi_, d_gate_, d_up_, INTER);
    if (st) st = launch_linear(d_proj_out_, gl.down_proj, d_swi_, H, INTER);
    if (st) st = backend_->launch_add_inplace(d_x_, d_proj_out_, H);
    if (!st) return st;
  }

  st = backend_->launch_rms_norm(d_xb_, d_x_, final_norm_.ptr, final_norm_.dtype, 1, H, cfg_.rms_norm_eps);
  if (st) st = launch_linear(d_logits_, lm_head_, d_xb_, VOCAB, H);
  if (st) st = drv.stream_synchronize(backend_->stream());
  if (st) st = drv.memcpy_dtoh(logits_out.data(), d_logits_, logits_out.size_bytes());
  if (st) seq_len_ = pos + 1;
  return st;
}

Status CudaModelRunner::forward_sequence(std::span<const int32_t> tokens,
                                         std::span<float> final_logits_out,
                                         const std::atomic<bool>* cancel_flag) {
  if (tokens.empty()) return Status::err(ErrorCode::InvalidArgument, "Empty token span");
  const int32_t base_pos = seq_len_;
  for (size_t i = 0; i < tokens.size(); ++i) {
    Status st = forward_token(tokens[i], base_pos + static_cast<int32_t>(i),
                              final_logits_out, cancel_flag);
    if (!st) return st;
  }
  return Status::ok();
}

}  // namespace aether
