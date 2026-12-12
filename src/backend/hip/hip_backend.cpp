#include "aether/backend/hip_backend.hpp"

#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace aether {

namespace {

using HipError = int;
constexpr int kHipSuccess = 0;

// Minimal ROCm HIP runtime ABI subset probed dynamically via amdhip64.
struct HipApi {
  void* lib = nullptr;
  HipError (*hipGetDeviceCount)(int* count) = nullptr;
  HipError (*hipSetDevice)(int deviceId) = nullptr;
  HipError (*hipDeviceGetName)(char* name, int len, int device) = nullptr;
  HipError (*hipDeviceTotalMem)(size_t* bytes, int device) = nullptr;
  HipError (*hipMemGetInfo)(size_t* free_bytes, size_t* total_bytes) = nullptr;
  HipError (*hipDeviceSynchronize)() = nullptr;
  HipError (*hipDeviceGetAttribute)(int* value, int attr, int deviceId) = nullptr;
  HipError (*hipMalloc)(void** ptr, size_t size) = nullptr;
  HipError (*hipFree)(void* ptr) = nullptr;
  HipError (*hipMemcpy)(void* dst, const void* src, size_t sizeBytes, int kind) = nullptr;
  HipError (*hipModuleLoadData)(void** module, const void* image) = nullptr;
  HipError (*hipModuleUnload)(void* module) = nullptr;
  HipError (*hipModuleGetFunction)(void** function, void* module, const char* kname) = nullptr;
  HipError (*hipModuleLaunchKernel)(void* f, unsigned int gx, unsigned int gy, unsigned int gz,
                                    unsigned int bx, unsigned int by, unsigned int bz,
                                    unsigned int sharedMemBytes, void* stream, void** kernelParams,
                                    void** extra) = nullptr;

  bool load() {
#ifdef _WIN32
    HMODULE h = ::LoadLibraryA("amdhip64.dll");
    if (!h) h = ::LoadLibraryA("amdhip64_6.dll");
    if (!h) return false;
    lib = reinterpret_cast<void*>(h);
    auto sym = [h](const char* n) -> void* {
      return reinterpret_cast<void*>(::GetProcAddress(h, n));
    };
#else
    void* h = ::dlopen("libamdhip64.so", RTLD_LAZY);
    if (!h) h = ::dlopen("libamdhip64.so.6", RTLD_LAZY);
    if (!h) return false;
    lib = h;
    auto sym = [h](const char* n) -> void* { return ::dlsym(h, n); };
#endif
    hipGetDeviceCount = reinterpret_cast<decltype(hipGetDeviceCount)>(sym("hipGetDeviceCount"));
    hipSetDevice = reinterpret_cast<decltype(hipSetDevice)>(sym("hipSetDevice"));
    hipDeviceGetName = reinterpret_cast<decltype(hipDeviceGetName)>(sym("hipDeviceGetName"));
    hipDeviceTotalMem = reinterpret_cast<decltype(hipDeviceTotalMem)>(sym("hipDeviceTotalMem"));
    hipMemGetInfo = reinterpret_cast<decltype(hipMemGetInfo)>(sym("hipMemGetInfo"));
    hipDeviceSynchronize = reinterpret_cast<decltype(hipDeviceSynchronize)>(sym("hipDeviceSynchronize"));
    hipDeviceGetAttribute = reinterpret_cast<decltype(hipDeviceGetAttribute)>(sym("hipDeviceGetAttribute"));
    hipMalloc = reinterpret_cast<decltype(hipMalloc)>(sym("hipMalloc"));
    hipFree = reinterpret_cast<decltype(hipFree)>(sym("hipFree"));
    hipMemcpy = reinterpret_cast<decltype(hipMemcpy)>(sym("hipMemcpy"));
    hipModuleLoadData = reinterpret_cast<decltype(hipModuleLoadData)>(sym("hipModuleLoadData"));
    hipModuleUnload = reinterpret_cast<decltype(hipModuleUnload)>(sym("hipModuleUnload"));
    hipModuleGetFunction = reinterpret_cast<decltype(hipModuleGetFunction)>(sym("hipModuleGetFunction"));
    hipModuleLaunchKernel = reinterpret_cast<decltype(hipModuleLaunchKernel)>(sym("hipModuleLaunchKernel"));
    return hipGetDeviceCount && hipDeviceGetName && hipDeviceTotalMem;
  }

  void unload() {
    if (!lib) return;
#ifdef _WIN32
    ::FreeLibrary(reinterpret_cast<HMODULE>(lib));
#else
    ::dlclose(lib);
#endif
    lib = nullptr;
  }
};

}  // namespace

struct HipBackend::Impl {
  HipApi api;
  int device_index = 0;
  ~Impl() { api.unload(); }
};

HipBackend::~HipBackend() = default;

std::vector<DeviceInfo> HipBackend::probe_devices() {
  std::vector<DeviceInfo> out;
  HipApi api;
  if (!api.load()) return out;
  int count = 0;
  if (api.hipGetDeviceCount(&count) == kHipSuccess && count > 0) {
    for (int i = 0; i < count; ++i) {
      DeviceInfo info;
      info.type = DeviceType::Hip;
      info.vendor = "AMD";
      char name[256]{};
      if (api.hipDeviceGetName(name, sizeof(name), i) == kHipSuccess && name[0] != '\0') {
        info.name = name;
      } else {
        info.name = "AMD ROCm HIP GPU #" + std::to_string(i);
      }
      size_t total = 0;
      if (api.hipDeviceTotalMem(&total, i) == kHipSuccess) info.total_memory_bytes = total;
      info.free_memory_bytes = info.total_memory_bytes;
      if (api.hipDeviceGetAttribute) {
        int integrated = 0;
        // hipDeviceAttributeIntegrated == 32 in HIP ABI
        if (api.hipDeviceGetAttribute(&integrated, 32, i) == kHipSuccess) {
          info.unified_memory = (integrated != 0);
        }
      }
      out.push_back(std::move(info));
    }
  }
  api.unload();
  return out;
}

Result<std::unique_ptr<HipBackend>> HipBackend::create(int device_index) {
  auto impl = std::make_unique<Impl>();
  if (!impl->api.load()) {
    return Status::err(ErrorCode::Unimplemented,
                       "AMD ROCm HIP runtime (amdhip64) not found on this host");
  }
  int count = 0;
  if (impl->api.hipGetDeviceCount(&count) != kHipSuccess || device_index < 0 || device_index >= count) {
    return Status::err(ErrorCode::Unimplemented,
                       "No AMD HIP device available at index " + std::to_string(device_index));
  }
  if (impl->api.hipSetDevice && impl->api.hipSetDevice(device_index) != kHipSuccess) {
    return Status::err(ErrorCode::InternalError, "hipSetDevice failed");
  }
  impl->device_index = device_index;
  auto b = std::unique_ptr<HipBackend>(new HipBackend());
  const auto devs = probe_devices();
  if (device_index < static_cast<int>(devs.size())) b->info_ = devs[device_index];
  b->impl_ = std::move(impl);
  return b;
}

Status HipBackend::rms_norm(std::span<float>, std::span<const float>, const TensorView&, double) {
  return Status::err(ErrorCode::Unimplemented,
                     "HIP kernel binary dispatch requires compiling src/backend/hip/kernels.hip via hipcc");
}
Status HipBackend::rope_inplace(std::span<float>, int32_t, int32_t, int32_t, double) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::matvec(std::span<float>, const TensorView&, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::add_inplace(std::span<float>, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::add_bias_inplace(std::span<float>, const TensorView&) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::swiglu(std::span<float>, std::span<const float>, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::gqa_attention(std::span<float>, std::span<const float>, std::span<const float>,
                                 std::span<const float>, int32_t, int32_t, int32_t, int32_t) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::embed_lookup(std::span<float>, const TensorView&, int32_t) {
  return Status::err(ErrorCode::Unimplemented, "HIP kernel dispatch requires hipcc HSACO module");
}
Status HipBackend::synchronize() {
  if (impl_ && impl_->api.hipDeviceSynchronize) {
    (void)impl_->api.hipDeviceSynchronize();
    return Status::ok();
  }
  return Status::err(ErrorCode::Unimplemented, "HIP runtime unavailable");
}

}  // namespace aether
