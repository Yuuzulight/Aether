#include "aether/backend/cuda_driver.hpp"

#include <cstring>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace aether {

namespace {

using CUresult = int;
constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
constexpr int CU_JIT_INFO_LOG_BUFFER = 3;
constexpr int CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4;
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5;
constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 1;
constexpr unsigned int CU_EVENT_DISABLE_TIMING = 2;

#ifdef _WIN32
#define CUDAAPI __stdcall
#else
#define CUDAAPI
#endif

using fn_cuInit = CUresult(CUDAAPI*)(unsigned int);
using fn_cuDeviceGetCount = CUresult(CUDAAPI*)(int*);
using fn_cuDeviceGet = CUresult(CUDAAPI*)(int*, int);
using fn_cuDeviceGetName = CUresult(CUDAAPI*)(char*, int, int);
using fn_cuDeviceTotalMem_v2 = CUresult(CUDAAPI*)(size_t*, int);
using fn_cuDeviceGetAttribute = CUresult(CUDAAPI*)(int*, int, int);
using fn_cuCtxCreate_v2 = CUresult(CUDAAPI*)(void**, unsigned int, int);
using fn_cuCtxDestroy_v2 = CUresult(CUDAAPI*)(void*);
using fn_cuCtxSetCurrent = CUresult(CUDAAPI*)(void*);
using fn_cuCtxSynchronize = CUresult(CUDAAPI*)();
using fn_cuMemGetInfo_v2 = CUresult(CUDAAPI*)(size_t*, size_t*);
using fn_cuMemAlloc_v2 = CUresult(CUDAAPI*)(uint64_t*, size_t);
using fn_cuMemFree_v2 = CUresult(CUDAAPI*)(uint64_t);
using fn_cuMemAllocHost_v2 = CUresult(CUDAAPI*)(void**, size_t);
using fn_cuMemFreeHost = CUresult(CUDAAPI*)(void*);
using fn_cuMemcpyHtoD_v2 = CUresult(CUDAAPI*)(uint64_t, const void*, size_t);
using fn_cuMemcpyDtoH_v2 = CUresult(CUDAAPI*)(void*, uint64_t, size_t);
using fn_cuMemcpyHtoDAsync_v2 = CUresult(CUDAAPI*)(uint64_t, const void*, size_t, void*);
using fn_cuMemcpyDtoHAsync_v2 = CUresult(CUDAAPI*)(void*, uint64_t, size_t, void*);
using fn_cuMemcpyDtoDAsync_v2 = CUresult(CUDAAPI*)(uint64_t, uint64_t, size_t, void*);
using fn_cuStreamCreate = CUresult(CUDAAPI*)(void**, unsigned int);
using fn_cuStreamDestroy_v2 = CUresult(CUDAAPI*)(void*);
using fn_cuStreamSynchronize = CUresult(CUDAAPI*)(void*);
using fn_cuEventQuery = CUresult(CUDAAPI*)(void*);
using fn_cuEventElapsedTime = CUresult(CUDAAPI*)(float*, void*, void*);
using fn_cuEventCreate = CUresult(CUDAAPI*)(void**, unsigned int);
using fn_cuEventDestroy_v2 = CUresult(CUDAAPI*)(void*);
using fn_cuEventSynchronize = CUresult(CUDAAPI*)(void*);
using fn_cuEventRecord = CUresult(CUDAAPI*)(void*, void*);
using fn_cuStreamWaitEvent = CUresult(CUDAAPI*)(void*, void*, unsigned int);
using fn_cuModuleLoadDataEx = CUresult(CUDAAPI*)(void**, const void*, unsigned int, int*, void**);
using fn_cuModuleUnload = CUresult(CUDAAPI*)(void*);
using fn_cuModuleGetFunction = CUresult(CUDAAPI*)(void**, void*, const char*);
using fn_cuLaunchKernel = CUresult(CUDAAPI*)(void*, unsigned int, unsigned int, unsigned int,
                                             unsigned int, unsigned int, unsigned int,
                                             unsigned int, void*, void**, void**);

void* load_symbol(void* lib, const char* name) {
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}

Status cu_err(const char* op, CUresult r) {
  return Status::err(ErrorCode::InternalError,
                     std::string("CUDA driver error in ") + op + " (code " + std::to_string(r) + ")");
}

}  // namespace

struct CudaDriver::Api {
  fn_cuInit cuInit = nullptr;
  fn_cuDeviceGetCount cuDeviceGetCount = nullptr;
  fn_cuDeviceGet cuDeviceGet = nullptr;
  fn_cuDeviceGetName cuDeviceGetName = nullptr;
  fn_cuDeviceTotalMem_v2 cuDeviceTotalMem = nullptr;
  fn_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
  fn_cuCtxCreate_v2 cuCtxCreate = nullptr;
  fn_cuCtxDestroy_v2 cuCtxDestroy = nullptr;
  fn_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
  fn_cuCtxSynchronize cuCtxSynchronize = nullptr;
  fn_cuMemGetInfo_v2 cuMemGetInfo = nullptr;
  fn_cuMemAlloc_v2 cuMemAlloc = nullptr;
  fn_cuMemFree_v2 cuMemFree = nullptr;
  fn_cuMemAllocHost_v2 cuMemAllocHost = nullptr;
  fn_cuMemFreeHost cuMemFreeHost = nullptr;
  fn_cuMemcpyHtoD_v2 cuMemcpyHtoD = nullptr;
  fn_cuMemcpyDtoH_v2 cuMemcpyDtoH = nullptr;
  fn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync = nullptr;
  fn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync = nullptr;
  fn_cuMemcpyDtoDAsync_v2 cuMemcpyDtoDAsync = nullptr;
  fn_cuStreamCreate cuStreamCreate = nullptr;
  fn_cuStreamDestroy_v2 cuStreamDestroy = nullptr;
  fn_cuStreamSynchronize cuStreamSynchronize = nullptr;
  fn_cuEventQuery cuEventQuery = nullptr;
  fn_cuEventElapsedTime cuEventElapsedTime = nullptr;
  fn_cuEventCreate cuEventCreate = nullptr;
  fn_cuEventDestroy_v2 cuEventDestroy = nullptr;
  fn_cuEventSynchronize cuEventSynchronize = nullptr;
  fn_cuEventRecord cuEventRecord = nullptr;
  fn_cuStreamWaitEvent cuStreamWaitEvent = nullptr;
  fn_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
  fn_cuModuleUnload cuModuleUnload = nullptr;
  fn_cuModuleGetFunction cuModuleGetFunction = nullptr;
  CUresult(CUDAAPI* cuMemsetD32Async)(CuDevicePtr, unsigned int, size_t, void*) = nullptr;
  CUresult(CUDAAPI* cuStreamBeginCapture_v2)(void*, int) = nullptr;
  CUresult(CUDAAPI* cuStreamEndCapture)(void*, void**) = nullptr;
  CUresult(CUDAAPI* cuGraphInstantiateWithFlags)(void**, void*, unsigned long long) = nullptr;
  CUresult(CUDAAPI* cuGraphDestroy)(void*) = nullptr;
  CUresult(CUDAAPI* cuGraphExecDestroy)(void*) = nullptr;
  CUresult(CUDAAPI* cuGraphLaunch)(void*, void*) = nullptr;
  fn_cuLaunchKernel cuLaunchKernel = nullptr;
};

CudaDriver& CudaDriver::instance() {
  static CudaDriver inst;
  return inst;
}

CudaDriver::~CudaDriver() {
  delete api_;
  api_ = nullptr;
  if (lib_handle_) {
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(lib_handle_));
#else
    dlclose(lib_handle_);
#endif
    lib_handle_ = nullptr;
  }
}

bool CudaDriver::ensure_loaded() {
  if (attempted_) return loaded_;
  attempted_ = true;

#ifdef _WIN32
  HMODULE mod = LoadLibraryW(L"nvcuda.dll");
  if (!mod) {
    load_error_ = "nvcuda.dll not found";
    return false;
  }
  lib_handle_ = mod;
#else
  void* mod = dlopen("libcuda.so.1", RTLD_LAZY);
  if (!mod) mod = dlopen("libcuda.so", RTLD_LAZY);
  if (!mod) {
    load_error_ = "libcuda.so.1 not found";
    return false;
  }
  lib_handle_ = mod;
#endif

  api_ = new Api();
  // Optional entry points must never prevent eager CUDA initialization.
  api_->cuMemsetD32Async = reinterpret_cast<decltype(api_->cuMemsetD32Async)>(
      load_symbol(lib_handle_, "cuMemsetD32Async"));
  api_->cuStreamBeginCapture_v2 = reinterpret_cast<decltype(api_->cuStreamBeginCapture_v2)>(
      load_symbol(lib_handle_, "cuStreamBeginCapture_v2"));
  api_->cuStreamEndCapture = reinterpret_cast<decltype(api_->cuStreamEndCapture)>(
      load_symbol(lib_handle_, "cuStreamEndCapture"));
  api_->cuGraphInstantiateWithFlags = reinterpret_cast<decltype(api_->cuGraphInstantiateWithFlags)>(
      load_symbol(lib_handle_, "cuGraphInstantiateWithFlags"));
  api_->cuGraphDestroy = reinterpret_cast<decltype(api_->cuGraphDestroy)>(
      load_symbol(lib_handle_, "cuGraphDestroy"));
  api_->cuGraphExecDestroy = reinterpret_cast<decltype(api_->cuGraphExecDestroy)>(
      load_symbol(lib_handle_, "cuGraphExecDestroy"));
  api_->cuGraphLaunch = reinterpret_cast<decltype(api_->cuGraphLaunch)>(
      load_symbol(lib_handle_, "cuGraphLaunch"));

  auto req = [&](auto& dst, const char* sym) -> bool {
    dst = reinterpret_cast<std::decay_t<decltype(dst)>>(load_symbol(lib_handle_, sym));
    if (!dst) {
      load_error_ = std::string("Missing CUDA symbol: ") + sym;
      return false;
    }
    return true;
  };

  const bool ok =
      req(api_->cuInit, "cuInit") &&
      req(api_->cuDeviceGetCount, "cuDeviceGetCount") &&
      req(api_->cuDeviceGet, "cuDeviceGet") &&
      req(api_->cuDeviceGetName, "cuDeviceGetName") &&
      req(api_->cuDeviceTotalMem, "cuDeviceTotalMem_v2") &&
      req(api_->cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
      req(api_->cuCtxCreate, "cuCtxCreate_v2") &&
      req(api_->cuCtxDestroy, "cuCtxDestroy_v2") &&
      req(api_->cuCtxSetCurrent, "cuCtxSetCurrent") &&
      req(api_->cuCtxSynchronize, "cuCtxSynchronize") &&
      req(api_->cuMemGetInfo, "cuMemGetInfo_v2") &&
      req(api_->cuMemAlloc, "cuMemAlloc_v2") &&
      req(api_->cuMemFree, "cuMemFree_v2") &&
      req(api_->cuMemAllocHost, "cuMemAllocHost_v2") &&
      req(api_->cuMemFreeHost, "cuMemFreeHost") &&
      req(api_->cuMemcpyHtoD, "cuMemcpyHtoD_v2") &&
      req(api_->cuMemcpyDtoH, "cuMemcpyDtoH_v2") &&
      req(api_->cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") &&
      req(api_->cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") &&
      req(api_->cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2") &&
      req(api_->cuStreamCreate, "cuStreamCreate") &&
      req(api_->cuStreamDestroy, "cuStreamDestroy_v2") &&
      req(api_->cuStreamSynchronize, "cuStreamSynchronize") &&
      req(api_->cuEventQuery, "cuEventQuery") &&
      req(api_->cuEventElapsedTime, "cuEventElapsedTime") &&
      req(api_->cuEventCreate, "cuEventCreate") &&
      req(api_->cuEventDestroy, "cuEventDestroy_v2") &&
      req(api_->cuEventSynchronize, "cuEventSynchronize") &&
      req(api_->cuEventRecord, "cuEventRecord") &&
      req(api_->cuStreamWaitEvent, "cuStreamWaitEvent") &&
      req(api_->cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
      req(api_->cuModuleUnload, "cuModuleUnload") &&
      req(api_->cuModuleGetFunction, "cuModuleGetFunction") &&
      req(api_->cuLaunchKernel, "cuLaunchKernel");

  if (!ok) return false;

  const CUresult init_res = api_->cuInit(0);
  if (init_res != CUDA_SUCCESS) {
    load_error_ = "cuInit failed (code " + std::to_string(init_res) + ")";
    return false;
  }

  int count = 0;
  if (api_->cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) {
    load_error_ = "No CUDA devices detected";
    return false;
  }

  loaded_ = true;
  return true;
}

bool CudaDriver::available() { return ensure_loaded(); }

Result<int> CudaDriver::device_count() {
  if (!ensure_loaded()) return Status::err(ErrorCode::Unimplemented, load_error_);
  int count = 0;
  const CUresult r = api_->cuDeviceGetCount(&count);
  if (r != CUDA_SUCCESS) return cu_err("cuDeviceGetCount", r);
  return count;
}

Result<CudaDeviceProps> CudaDriver::device_props(int ordinal) {
  if (!ensure_loaded()) return Status::err(ErrorCode::Unimplemented, load_error_);
  int dev = 0;
  CUresult r = api_->cuDeviceGet(&dev, ordinal);
  if (r != CUDA_SUCCESS) return cu_err("cuDeviceGet", r);

  char name[256]{};
  r = api_->cuDeviceGetName(name, sizeof(name), dev);
  if (r != CUDA_SUCCESS) return cu_err("cuDeviceGetName", r);

  size_t total = 0;
  r = api_->cuDeviceTotalMem(&total, dev);
  if (r != CUDA_SUCCESS) return cu_err("cuDeviceTotalMem_v2", r);

  int major = 0, minor = 0;
  api_->cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  api_->cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

  CudaDeviceProps p;
  p.ordinal = ordinal;
  p.name = name;
  p.total_mem_bytes = static_cast<uint64_t>(total);
  p.sm_major = major;
  p.sm_minor = minor;
  return p;
}

Result<CuContext> CudaDriver::create_context(int ordinal) {
  if (!ensure_loaded()) return Status::err(ErrorCode::Unimplemented, load_error_);
  int dev = 0;
  CUresult r = api_->cuDeviceGet(&dev, ordinal);
  if (r != CUDA_SUCCESS) return cu_err("cuDeviceGet", r);
  void* ctx = nullptr;
  r = api_->cuCtxCreate(&ctx, 0, dev);
  if (r != CUDA_SUCCESS) return cu_err("cuCtxCreate_v2", r);
  return ctx;
}

Status CudaDriver::destroy_context(CuContext ctx) {
  if (!loaded_ || !ctx) return Status::ok();
  const CUresult r = api_->cuCtxDestroy(ctx);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuCtxDestroy_v2", r);
}

Status CudaDriver::set_current_context(CuContext ctx) {
  if (!loaded_) return Status::err(ErrorCode::Unimplemented, load_error_);
  const CUresult r = api_->cuCtxSetCurrent(ctx);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuCtxSetCurrent", r);
}

Status CudaDriver::ctx_synchronize() {
  if (!loaded_) return Status::err(ErrorCode::Unimplemented, load_error_);
  const CUresult r = api_->cuCtxSynchronize();
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuCtxSynchronize", r);
}

Result<std::pair<uint64_t, uint64_t>> CudaDriver::mem_info() {
  if (!ensure_loaded()) return Status::err(ErrorCode::Unimplemented, load_error_);
  size_t free_b = 0, total_b = 0;
  const CUresult r = api_->cuMemGetInfo(&free_b, &total_b);
  if (r != CUDA_SUCCESS) return cu_err("cuMemGetInfo_v2", r);
  return std::make_pair(static_cast<uint64_t>(free_b), static_cast<uint64_t>(total_b));
}

Result<CuDevicePtr> CudaDriver::mem_alloc(size_t bytes) {
  if (!loaded_) return Status::err(ErrorCode::Unimplemented, load_error_);
  uint64_t ptr = 0;
  const CUresult r = api_->cuMemAlloc(&ptr, bytes == 0 ? 4 : bytes);
  if (r != CUDA_SUCCESS) return Status::err(ErrorCode::OutOfMemory, "cuMemAlloc_v2 failed (code " + std::to_string(r) + ")");
  return ptr;
}

Status CudaDriver::mem_free(CuDevicePtr ptr) {
  if (!loaded_ || ptr == 0) return Status::ok();
  const CUresult r = api_->cuMemFree(ptr);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemFree_v2", r);
}

Result<void*> CudaDriver::mem_alloc_host(size_t bytes) {
  if (!ensure_loaded()) return Status::err(ErrorCode::Unimplemented, load_error_);
  void* ptr = nullptr;
  const CUresult r = api_->cuMemAllocHost(&ptr, bytes == 0 ? 4 : bytes);
  if (r != CUDA_SUCCESS) return Status::err(ErrorCode::OutOfMemory, "cuMemAllocHost_v2 failed");
  return ptr;
}

Status CudaDriver::mem_free_host(void* ptr) {
  if (!loaded_ || !ptr) return Status::ok();
  const CUresult r = api_->cuMemFreeHost(ptr);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemFreeHost", r);
}

Status CudaDriver::memcpy_htod(CuDevicePtr dst, const void* src, size_t bytes) {
  if (bytes == 0) return Status::ok();
  const CUresult r = api_->cuMemcpyHtoD(dst, src, bytes);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemcpyHtoD_v2", r);
}

Status CudaDriver::memcpy_dtoh(void* dst, CuDevicePtr src, size_t bytes) {
  if (bytes == 0) return Status::ok();
  const CUresult r = api_->cuMemcpyDtoH(dst, src, bytes);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemcpyDtoH_v2", r);
}

Status CudaDriver::memcpy_htod_async(CuDevicePtr dst, const void* src, size_t bytes, CuStream stream) {
  if (bytes == 0) return Status::ok();
  const CUresult r = api_->cuMemcpyHtoDAsync(dst, src, bytes, stream);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemcpyHtoDAsync_v2", r);
}

Status CudaDriver::memcpy_dtoh_async(void* dst, CuDevicePtr src, size_t bytes, CuStream stream) {
  if (bytes == 0) return Status::ok();
  const CUresult r = api_->cuMemcpyDtoHAsync(dst, src, bytes, stream);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemcpyDtoHAsync_v2", r);
}

Status CudaDriver::memcpy_dtod_async(CuDevicePtr dst, CuDevicePtr src, size_t bytes, CuStream stream) {
  if (bytes == 0) return Status::ok();
  const CUresult r = api_->cuMemcpyDtoDAsync(dst, src, bytes, stream);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuMemcpyDtoDAsync_v2", r);
}

Result<CuStream> CudaDriver::create_stream() {
  void* s = nullptr;
  const CUresult r = api_->cuStreamCreate(&s, CU_STREAM_NON_BLOCKING);
  if (r != CUDA_SUCCESS) return cu_err("cuStreamCreate", r);
  return s;
}

Status CudaDriver::destroy_stream(CuStream stream) {
  if (!loaded_ || !stream) return Status::ok();
  const CUresult r = api_->cuStreamDestroy(stream);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuStreamDestroy_v2", r);
}

bool CudaDriver::graphs_available() const {
  return api_ && api_->cuMemsetD32Async && api_->cuStreamBeginCapture_v2 && api_->cuStreamEndCapture &&
         api_->cuGraphInstantiateWithFlags && api_->cuGraphDestroy &&
         api_->cuGraphExecDestroy && api_->cuGraphLaunch;
}

bool CudaDriver::set_decode_pos(CuDevicePtr dst, unsigned int value, CuStream stream) {
  return api_->cuMemsetD32Async(dst, value, 1, stream) == CUDA_SUCCESS;
}

bool CudaDriver::begin_capture(CuStream stream) {
  // Thread-local capture avoids imposing restrictions on unrelated threads.
  return graphs_available() && api_->cuStreamBeginCapture_v2(stream, 1) == CUDA_SUCCESS;
}

void* CudaDriver::end_capture(CuStream stream, bool instantiate) {
  void* graph = nullptr;
  void* exec = nullptr;
  auto result = api_->cuStreamEndCapture(stream, &graph);
  if (graph) {
    if (instantiate && result == CUDA_SUCCESS &&
        api_->cuGraphInstantiateWithFlags(&exec, graph, 0) != CUDA_SUCCESS)
      exec = nullptr;
    api_->cuGraphDestroy(graph);
  }
  return exec;
}

bool CudaDriver::launch_graph(void* exec, CuStream stream) {
  return api_->cuGraphLaunch(exec, stream) == CUDA_SUCCESS;
}

void CudaDriver::destroy_graph(void* exec) {
  if (exec) api_->cuGraphExecDestroy(exec);
}

Status CudaDriver::stream_synchronize(CuStream stream) {
  const CUresult r = api_->cuStreamSynchronize(stream);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuStreamSynchronize", r);
}

Result<CuEvent> CudaDriver::create_event(bool timing) {
  void* ev = nullptr;
  const CUresult r = api_->cuEventCreate(&ev, timing ? 0 : CU_EVENT_DISABLE_TIMING);
  if (r != CUDA_SUCCESS) return cu_err("cuEventCreate", r);
  return ev;
}

bool CudaDriver::event_ready(CuEvent ev) {
  return api_->cuEventQuery(ev) == CUDA_SUCCESS;
}

Result<float> CudaDriver::elapsed_ms(CuEvent start, CuEvent end) {
  float ms;
  auto r = api_->cuEventElapsedTime(&ms, start, end);
  if (r != CUDA_SUCCESS) return cu_err("cuEventElapsedTime", r);
  return ms;
}

Status CudaDriver::destroy_event(CuEvent ev) {
  if (!loaded_ || !ev) return Status::ok();
  const CUresult r = api_->cuEventDestroy(ev);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuEventDestroy_v2", r);
}

Status CudaDriver::event_synchronize(CuEvent ev) {
  const CUresult r = api_->cuEventSynchronize(ev);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuEventSynchronize", r);
}

Status CudaDriver::event_record(CuEvent ev, CuStream stream) {
  const CUresult r = api_->cuEventRecord(ev, stream);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuEventRecord", r);
}

Status CudaDriver::stream_wait_event(CuStream stream, CuEvent ev) {
  const CUresult r = api_->cuStreamWaitEvent(stream, ev, 0);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuStreamWaitEvent", r);
}

Result<CuModule> CudaDriver::load_ptx(const char* ptx_source) {
  if (!loaded_) return Status::err(ErrorCode::Unimplemented, load_error_);
  char err_log[8192]{};
  char info_log[4096]{};
  int opts[4] = {
      CU_JIT_ERROR_LOG_BUFFER,
      CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_INFO_LOG_BUFFER,
      CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
  };
  void* opt_vals[4] = {
      err_log,
      reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(err_log))),
      info_log,
      reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(info_log))),
  };
  void* mod = nullptr;
  const CUresult r = api_->cuModuleLoadDataEx(&mod, ptx_source, 4, opts, opt_vals);
  if (r != CUDA_SUCCESS) {
    return Status::err(ErrorCode::InternalError,
                       std::string("PTX JIT failed (code ") + std::to_string(r) + "): " + err_log);
  }
  return mod;
}

Status CudaDriver::unload_module(CuModule mod) {
  if (!loaded_ || !mod) return Status::ok();
  const CUresult r = api_->cuModuleUnload(mod);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuModuleUnload", r);
}

Result<CuFunction> CudaDriver::get_function(CuModule mod, const char* name) {
  void* fn = nullptr;
  const CUresult r = api_->cuModuleGetFunction(&fn, mod, name);
  if (r != CUDA_SUCCESS) {
    return Status::err(ErrorCode::InternalError,
                       std::string("cuModuleGetFunction failed for ") + name);
  }
  return fn;
}

Status CudaDriver::launch_kernel(CuFunction fn, unsigned int gx, unsigned int gy, unsigned int gz,
                                 unsigned int bx, unsigned int by, unsigned int bz,
                                 unsigned int shared_mem_bytes, CuStream stream,
                                 void** kernel_params) {
  const CUresult r =
      api_->cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared_mem_bytes, stream, kernel_params, nullptr);
  return r == CUDA_SUCCESS ? Status::ok() : cu_err("cuLaunchKernel", r);
}

}  // namespace aether
