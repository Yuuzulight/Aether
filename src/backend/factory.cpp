#include "aether/backend/factory.hpp"

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/backend/hip_backend.hpp"
#include "aether/backend/metal_backend.hpp"
#include "aether/backend/vulkan_backend.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <unistd.h>
#endif

namespace aether {

const char* device_type_name(DeviceType type) {
  switch (type) {
    case DeviceType::Cpu: return "cpu";
    case DeviceType::Cuda: return "cuda";
    case DeviceType::Metal: return "metal";
    case DeviceType::Hip: return "hip";
    case DeviceType::Vulkan: return "vulkan";
  }
  return "unknown";
}

std::vector<ProbedDevice> enumerate_devices() {
  std::vector<ProbedDevice> out;

  // 1. CPU reference backend (always available)
  {
    CpuBackend cpu(1);
    DeviceInfo di = cpu.device_info();
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
      di.total_memory_bytes = ms.ullTotalPhys;
      di.free_memory_bytes = ms.ullAvailPhys;
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (::sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
      di.total_memory_bytes = memsize;
      di.free_memory_bytes = memsize;
    }
    di.unified_memory = true;
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long avail = ::sysconf(_SC_AVPHYS_PAGES);
    const long psize = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
      di.total_memory_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
      di.free_memory_bytes =
          (avail > 0) ? (static_cast<uint64_t>(avail) * static_cast<uint64_t>(psize)) : 0;
    }
#endif
    out.push_back(ProbedDevice{std::move(di), 0, true, "cpu",
                               "Full reference + fused AQ8..AQ2 quantized kernels ready"});
  }

  // 2. NVIDIA CUDA (Driver API + PTX JIT)
  {
    auto cb = CudaBackend::create(0);
    if (cb) {
      out.push_back(ProbedDevice{cb.value()->device_info(), 0, true, "cuda",
                                 "CUDA Driver API + PTX JIT execution ready"});
    }
  }

  // 3. Apple Metal
  {
    size_t i = 0;
    for (const auto& di : MetalBackend::probe_devices()) {
      out.push_back(ProbedDevice{di, static_cast<int>(i++), true, "metal",
                                 "Metal unified-memory compute pipeline ready"});
    }
  }

  // 4. AMD ROCm HIP
  {
    size_t i = 0;
    for (const auto& di : HipBackend::probe_devices()) {
      out.push_back(ProbedDevice{di, static_cast<int>(i++), true, "hip",
                                 "HIP device detected; requires compiled HSACO kernels"});
    }
  }

  // 5. Vulkan compute enumeration
  {
    size_t i = 0;
    for (const auto& di : VulkanBackend::probe_devices()) {
      out.push_back(ProbedDevice{di, static_cast<int>(i++), true, "vulkan",
                                 "Vulkan physical device + compute queue ready (GLSL .comp shaders)"});
    }
  }

  return out;
}

Result<std::unique_ptr<Backend>> create_backend(DeviceType type, int device_index,
                                                size_t cpu_threads) {
  switch (type) {
    case DeviceType::Cpu:
      return std::unique_ptr<Backend>(std::make_unique<CpuBackend>(cpu_threads));
    case DeviceType::Cuda: {
      auto r = CudaBackend::create(device_index);
      if (!r) return r.status();
      return std::unique_ptr<Backend>(std::move(r.value()));
    }
    case DeviceType::Metal: {
      auto r = MetalBackend::create(device_index);
      if (!r) return r.status();
      return std::unique_ptr<Backend>(std::move(r.value()));
    }
    case DeviceType::Hip: {
      auto r = HipBackend::create(device_index);
      if (!r) return r.status();
      return std::unique_ptr<Backend>(std::move(r.value()));
    }
    case DeviceType::Vulkan: {
      auto r = VulkanBackend::create(device_index);
      if (!r) return r.status();
      return std::unique_ptr<Backend>(std::move(r.value()));
    }
  }
  return Status::err(ErrorCode::InvalidArgument, "Unknown DeviceType");
}

}  // namespace aether
