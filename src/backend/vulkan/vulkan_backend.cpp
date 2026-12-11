#include "aether/backend/vulkan_backend.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define VKAPI_CALL __stdcall
#else
#include <dlfcn.h>
#define VKAPI_CALL
#endif

namespace aether {

namespace {

// Minimal Khronos Vulkan 1.0 C ABI structures for dynamic enumeration without requiring SDK headers.
using VkResult = int32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;

constexpr VkResult VK_SUCCESS = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1;
constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001u;

struct VkApplicationInfo {
  uint32_t sType;
  const void* pNext;
  const char* pApplicationName;
  uint32_t applicationVersion;
  const char* pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  const VkApplicationInfo* pApplicationInfo;
  uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
};

struct VkPhysicalDeviceLimits {
  uint8_t raw[504];  // Exact 504-byte Vulkan 1.0 VkPhysicalDeviceLimits layout
};

struct VkPhysicalDeviceSparseProperties {
  uint32_t residencyStandard2DBlockShape;
  uint32_t residencyStandard2DMultisampleBlockShape;
  uint32_t residencyStandard3DBlockShape;
  uint32_t residencyAlignedMipSize;
  uint32_t residencyNonResidentStrict;
};

struct VkPhysicalDeviceProperties {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  uint32_t deviceType;
  char deviceName[256];
  uint8_t pipelineCacheUUID[16];
  VkPhysicalDeviceLimits limits;
  VkPhysicalDeviceSparseProperties sparseProperties;
};

struct VkMemoryType {
  uint32_t propertyFlags;
  uint32_t heapIndex;
};

struct VkMemoryHeap {
  VkDeviceSize size;
  uint32_t flags;
};

struct VkPhysicalDeviceMemoryProperties {
  uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[16];
};

struct VkQueueFamilyProperties {
  uint32_t queueFlags;
  uint32_t queueCount;
  uint32_t timestampValidBits;
  uint32_t minImageTransferGranularity[3];
};

struct VkDeviceQueueCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
  uint32_t queueCount;
  const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo* pQueueCreateInfos;
  uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
  const void* pEnabledFeatures;
};

struct VulkanApi {
  void* lib = nullptr;
  void* (VKAPI_CALL* vkGetInstanceProcAddr)(VkInstance, const char*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
  void (VKAPI_CALL* vkDestroyInstance)(VkInstance, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
  void (VKAPI_CALL* vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
  void (VKAPI_CALL* vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
  void (VKAPI_CALL* vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
  void (VKAPI_CALL* vkDestroyDevice)(VkDevice, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkDeviceWaitIdle)(VkDevice) = nullptr;

  bool load() {
#ifdef _WIN32
    HMODULE h = ::LoadLibraryA("vulkan-1.dll");
    if (!h) return false;
    lib = reinterpret_cast<void*>(h);
    vkGetInstanceProcAddr = reinterpret_cast<decltype(vkGetInstanceProcAddr)>(
        ::GetProcAddress(h, "vkGetInstanceProcAddr"));
#elif defined(__APPLE__)
    void* h = ::dlopen("libMoltenVK.dylib", RTLD_LAZY);
    if (!h) h = ::dlopen("libvulkan.1.dylib", RTLD_LAZY);
    if (!h) return false;
    lib = h;
    vkGetInstanceProcAddr = reinterpret_cast<decltype(vkGetInstanceProcAddr)>(
        ::dlsym(h, "vkGetInstanceProcAddr"));
#else
    void* h = ::dlopen("libvulkan.so.1", RTLD_LAZY);
    if (!h) h = ::dlopen("libvulkan.so", RTLD_LAZY);
    if (!h) return false;
    lib = h;
    vkGetInstanceProcAddr = reinterpret_cast<decltype(vkGetInstanceProcAddr)>(
        ::dlsym(h, "vkGetInstanceProcAddr"));
#endif
    if (!vkGetInstanceProcAddr) {
      unload();
      return false;
    }
    vkCreateInstance = reinterpret_cast<decltype(vkCreateInstance)>(
        vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    return vkCreateInstance != nullptr;
  }

  void resolve_instance(VkInstance inst) {
    auto p = [&](const char* name) -> void* { return vkGetInstanceProcAddr(inst, name); };
    vkDestroyInstance = reinterpret_cast<decltype(vkDestroyInstance)>(p("vkDestroyInstance"));
    vkEnumeratePhysicalDevices = reinterpret_cast<decltype(vkEnumeratePhysicalDevices)>(p("vkEnumeratePhysicalDevices"));
    vkGetPhysicalDeviceProperties = reinterpret_cast<decltype(vkGetPhysicalDeviceProperties)>(p("vkGetPhysicalDeviceProperties"));
    vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<decltype(vkGetPhysicalDeviceMemoryProperties)>(p("vkGetPhysicalDeviceMemoryProperties"));
    vkGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<decltype(vkGetPhysicalDeviceQueueFamilyProperties)>(p("vkGetPhysicalDeviceQueueFamilyProperties"));
    vkCreateDevice = reinterpret_cast<decltype(vkCreateDevice)>(p("vkCreateDevice"));
    vkDestroyDevice = reinterpret_cast<decltype(vkDestroyDevice)>(p("vkDestroyDevice"));
    vkDeviceWaitIdle = reinterpret_cast<decltype(vkDeviceWaitIdle)>(p("vkDeviceWaitIdle"));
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

std::string vendor_name_from_id(uint32_t vendor_id) {
  switch (vendor_id) {
    case 0x10DEu: return "NVIDIA";
    case 0x1002u: return "AMD";
    case 0x8086u: return "Intel";
    case 0x106Bu: return "Apple";
    case 0x5143u: return "Qualcomm";
    case 0x13B5u: return "ARM";
    default: return "Vulkan";
  }
}

}  // namespace

struct VulkanBackend::Impl {
  VulkanApi api;
  VkInstance instance = nullptr;
  VkPhysicalDevice phys = nullptr;
  VkDevice device = nullptr;
  ~Impl() {
    if (device && api.vkDestroyDevice) api.vkDestroyDevice(device, nullptr);
    if (instance && api.vkDestroyInstance) api.vkDestroyInstance(instance, nullptr);
    api.unload();
  }
};

VulkanBackend::~VulkanBackend() = default;

std::vector<DeviceInfo> VulkanBackend::probe_devices() {
  std::vector<DeviceInfo> out;
  VulkanApi api;
  if (!api.load()) return out;

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "Aether";
  app.pEngineName = "Aether";
  app.apiVersion = (1u << 22);

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;

  VkInstance inst = nullptr;
  if (api.vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
    api.unload();
    return out;
  }
  api.resolve_instance(inst);

  uint32_t count = 0;
  if (api.vkEnumeratePhysicalDevices &&
      api.vkEnumeratePhysicalDevices(inst, &count, nullptr) == VK_SUCCESS && count > 0) {
    std::vector<VkPhysicalDevice> devs(count);
    if (api.vkEnumeratePhysicalDevices(inst, &count, devs.data()) == VK_SUCCESS) {
      for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        api.vkGetPhysicalDeviceProperties(pd, &props);
        VkPhysicalDeviceMemoryProperties mem{};
        api.vkGetPhysicalDeviceMemoryProperties(pd, &mem);

        uint64_t device_local_bytes = 0;
        for (uint32_t h = 0; h < std::min<uint32_t>(mem.memoryHeapCount, 16); ++h) {
          if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            device_local_bytes += mem.memoryHeaps[h].size;
          }
        }

        DeviceInfo di;
        di.type = DeviceType::Vulkan;
        di.name = props.deviceName;
        di.vendor = vendor_name_from_id(props.vendorID);
        di.total_memory_bytes = device_local_bytes;
        di.free_memory_bytes = device_local_bytes;
        di.unified_memory = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        out.push_back(std::move(di));
      }
    }
  }
  if (api.vkDestroyInstance) api.vkDestroyInstance(inst, nullptr);
  api.unload();
  return out;
}

Result<std::unique_ptr<VulkanBackend>> VulkanBackend::create(int device_index) {
  auto impl = std::make_unique<Impl>();
  if (!impl->api.load()) {
    return Status::err(ErrorCode::Unimplemented, "Vulkan loader library not found on host");
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "Aether";
  app.pEngineName = "Aether";
  app.apiVersion = (1u << 22);

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;

  if (impl->api.vkCreateInstance(&ici, nullptr, &impl->instance) != VK_SUCCESS || !impl->instance) {
    return Status::err(ErrorCode::IoError, "vkCreateInstance failed");
  }
  impl->api.resolve_instance(impl->instance);

  uint32_t count = 0;
  if (!impl->api.vkEnumeratePhysicalDevices ||
      impl->api.vkEnumeratePhysicalDevices(impl->instance, &count, nullptr) != VK_SUCCESS ||
      device_index < 0 || static_cast<uint32_t>(device_index) >= count) {
    return Status::err(ErrorCode::Unimplemented, "No Vulkan physical device at requested index");
  }
  std::vector<VkPhysicalDevice> devs(count);
  impl->api.vkEnumeratePhysicalDevices(impl->instance, &count, devs.data());
  impl->phys = devs[static_cast<size_t>(device_index)];

  uint32_t qcount = 0;
  impl->api.vkGetPhysicalDeviceQueueFamilyProperties(impl->phys, &qcount, nullptr);
  std::vector<VkQueueFamilyProperties> qprops(qcount);
  if (qcount > 0) {
    impl->api.vkGetPhysicalDeviceQueueFamilyProperties(impl->phys, &qcount, qprops.data());
  }
  uint32_t compute_family = UINT32_MAX;
  for (uint32_t i = 0; i < qcount; ++i) {
    if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      compute_family = i;
      break;
    }
  }
  if (compute_family == UINT32_MAX) {
    return Status::err(ErrorCode::Unimplemented, "Vulkan physical device has no compute queue");
  }

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = compute_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;

  if (impl->api.vkCreateDevice(impl->phys, &dci, nullptr, &impl->device) != VK_SUCCESS || !impl->device) {
    return Status::err(ErrorCode::InternalError, "vkCreateDevice failed for Vulkan compute queue");
  }

  auto b = std::unique_ptr<VulkanBackend>(new VulkanBackend());
  const auto probed = probe_devices();
  if (device_index < static_cast<int>(probed.size())) b->info_ = probed[device_index];
  b->compute_queue_family_ = compute_family;
  b->impl_ = std::move(impl);
  return b;
}

Status VulkanBackend::rms_norm(std::span<float>, std::span<const float>, const TensorView&, double) {
  return Status::err(ErrorCode::Unimplemented,
                     "Vulkan compute pipeline requires precompiled SPIR-V from src/backend/vulkan/shaders/rms_norm.comp");
}
Status VulkanBackend::rope_inplace(std::span<float>, int32_t, int32_t, int32_t, double) {
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline not yet linked");
}
Status VulkanBackend::matvec(std::span<float>, const TensorView&, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented,
                     "Vulkan compute pipeline requires precompiled SPIR-V from src/backend/vulkan/shaders/matvec.comp");
}
Status VulkanBackend::add_inplace(std::span<float>, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline not yet linked");
}
Status VulkanBackend::add_bias_inplace(std::span<float>, const TensorView&) {
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline not yet linked");
}
Status VulkanBackend::swiglu(std::span<float>, std::span<const float>, std::span<const float>) {
  return Status::err(ErrorCode::Unimplemented,
                     "Vulkan compute pipeline requires precompiled SPIR-V from src/backend/vulkan/shaders/swiglu.comp");
}
Status VulkanBackend::gqa_attention(std::span<float>, std::span<const float>, std::span<const float>,
                                    std::span<const float>, int32_t, int32_t, int32_t, int32_t) {
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline not yet linked");
}
Status VulkanBackend::embed_lookup(std::span<float>, const TensorView&, int32_t) {
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline not yet linked");
}
Status VulkanBackend::synchronize() {
  if (impl_ && impl_->device && impl_->api.vkDeviceWaitIdle) {
    (void)impl_->api.vkDeviceWaitIdle(impl_->device);
    return Status::ok();
  }
  return Status::err(ErrorCode::Unimplemented, "Vulkan device unavailable");
}

}  // namespace aether
