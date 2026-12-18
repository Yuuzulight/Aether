#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "aether/core/status.hpp"

namespace aether {

using CuDevice = int;
using CuContext = void*;
using CuModule = void*;
using CuFunction = void*;
using CuStream = void*;
using CuEvent = void*;
using CuDevicePtr = uint64_t;

struct CudaDeviceProps {
  int ordinal = 0;
  std::string name;
  uint64_t total_mem_bytes = 0;
  int sm_major = 0;
  int sm_minor = 0;
};

// Dynamic loader for the CUDA Driver API (nvcuda.dll / libcuda.so.1).
// Requires only an NVIDIA display driver at runtime; no nvcc/cudart dependency.
class CudaDriver {
 public:
  static CudaDriver& instance();

  bool available();
  std::string load_error() const { return load_error_; }

  Result<int> device_count();
  Result<CudaDeviceProps> device_props(int ordinal);

  Result<CuContext> create_context(int ordinal);
  Status destroy_context(CuContext ctx);
  Status set_current_context(CuContext ctx);
  Status ctx_synchronize();

  Result<std::pair<uint64_t, uint64_t>> mem_info();
  Result<CuDevicePtr> mem_alloc(size_t bytes);
  Status mem_free(CuDevicePtr ptr);
  Result<void*> mem_alloc_host(size_t bytes);
  Status mem_free_host(void* ptr);

  Status memcpy_htod(CuDevicePtr dst, const void* src, size_t bytes);
  Status memcpy_dtoh(void* dst, CuDevicePtr src, size_t bytes);
  Status memcpy_htod_async(CuDevicePtr dst, const void* src, size_t bytes, CuStream stream);
  Status memcpy_dtoh_async(void* dst, CuDevicePtr src, size_t bytes, CuStream stream);
  Status memcpy_dtod_async(CuDevicePtr dst, CuDevicePtr src, size_t bytes, CuStream stream);

  Result<CuStream> create_stream();
  Status destroy_stream(CuStream stream);
  bool graphs_available() const;
  bool set_decode_pos(CuDevicePtr dst, unsigned int value, CuStream stream);
  bool begin_capture(CuStream stream);
  void* end_capture(CuStream stream, bool instantiate);
  bool launch_graph(void* executable, CuStream stream);
  void destroy_graph(void* executable);

  Status stream_synchronize(CuStream stream);

  Result<CuEvent> create_event(bool timing = false);
  bool event_ready(CuEvent ev);
  Result<float> elapsed_ms(CuEvent start, CuEvent end);
  Status destroy_event(CuEvent ev);
  Status event_synchronize(CuEvent ev);
  Status event_record(CuEvent ev, CuStream stream);
  Status stream_wait_event(CuStream stream, CuEvent ev);

  Result<CuModule> load_ptx(const char* ptx_source);
  Status unload_module(CuModule mod);
  Result<CuFunction> get_function(CuModule mod, const char* name);

  Status launch_kernel(CuFunction fn, unsigned int gx, unsigned int gy, unsigned int gz,
                       unsigned int bx, unsigned int by, unsigned int bz,
                       unsigned int shared_mem_bytes, CuStream stream, void** kernel_params);

 private:
  CudaDriver() = default;
  ~CudaDriver();
  bool ensure_loaded();

  bool attempted_ = false;
  bool loaded_ = false;
  std::string load_error_;
  void* lib_handle_ = nullptr;

  struct Api;
  Api* api_ = nullptr;
};

}  // namespace aether
