#include "aether/backend/vulkan_backend.hpp"
#include "aether/backend/vulkan_spirv.hpp"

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
using VkQueue = void*;
using VkCommandBuffer = void*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using VkPipelineCache = uint64_t;

constexpr VkResult VK_SUCCESS = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
constexpr uint32_t VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
constexpr uint32_t VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr uint32_t VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
constexpr uint32_t VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr uint32_t VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr uint32_t VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1;
constexpr uint32_t VK_QUEUE_COMPUTE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020u;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u;
constexpr uint32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr uint64_t VK_WHOLE_SIZE = ~0ull;

struct VkBufferCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  VkDeviceSize size;
  uint32_t usage;
  uint32_t sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
  VkDeviceSize size;
  VkDeviceSize alignment;
  uint32_t memoryTypeBits;
};
struct VkMemoryAllocateInfo {
  uint32_t sType;
  const void* pNext;
  VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex;
};
struct VkShaderModuleCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  size_t codeSize;
  const uint32_t* pCode;
};
struct VkDescriptorSetLayoutBinding {
  uint32_t binding;
  uint32_t descriptorType;
  uint32_t descriptorCount;
  uint32_t stageFlags;
  const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPushConstantRange {
  uint32_t stageFlags;
  uint32_t offset;
  uint32_t size;
};
struct VkPipelineLayoutCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t setLayoutCount;
  const VkDescriptorSetLayout* pSetLayouts;
  uint32_t pushConstantRangeCount;
  const VkPushConstantRange* pPushConstantRanges;
};
struct VkPipelineShaderStageCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t stage;
  VkShaderModule module;
  const char* pName;
  const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize {
  uint32_t type;
  uint32_t descriptorCount;
};
struct VkDescriptorPoolCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t maxSets;
  uint32_t poolSizeCount;
  const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
  uint32_t sType;
  const void* pNext;
  VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount;
  const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
};
struct VkWriteDescriptorSet {
  uint32_t sType;
  const void* pNext;
  VkDescriptorSet dstSet;
  uint32_t dstBinding;
  uint32_t dstArrayElement;
  uint32_t descriptorCount;
  uint32_t descriptorType;
  const void* pImageInfo;
  const VkDescriptorBufferInfo* pBufferInfo;
  const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
  uint32_t sType;
  const void* pNext;
  VkCommandPool commandPool;
  uint32_t level;
  uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
  uint32_t sType;
  const void* pNext;
  VkFlags flags;
  const void* pInheritanceInfo;
};
struct VkSubmitInfo {
  uint32_t sType;
  const void* pNext;
  uint32_t waitSemaphoreCount;
  const void* pWaitSemaphores;
  const uint32_t* pWaitDstStageMask;
  uint32_t commandBufferCount;
  const VkCommandBuffer* pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const void* pSignalSemaphores;
};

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

struct alignas(8) VkPhysicalDeviceLimits {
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
static_assert(sizeof(VkPhysicalDeviceProperties) == 824, "Vulkan 1.0 VkPhysicalDeviceProperties ABI size");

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
  void* (VKAPI_CALL* vkGetDeviceProcAddr)(VkDevice, const char*) = nullptr;

  void (VKAPI_CALL* vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
  void (VKAPI_CALL* vkDestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
  void (VKAPI_CALL* vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
  VkResult (VKAPI_CALL* vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
  void (VKAPI_CALL* vkFreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
  VkResult (VKAPI_CALL* vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
  void (VKAPI_CALL* vkUnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
  VkResult (VKAPI_CALL* vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
  void (VKAPI_CALL* vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
  void (VKAPI_CALL* vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
  void (VKAPI_CALL* vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
  void (VKAPI_CALL* vkDestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
  void (VKAPI_CALL* vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
  void (VKAPI_CALL* vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
  void (VKAPI_CALL* vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
  VkResult (VKAPI_CALL* vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
  void (VKAPI_CALL* vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) = nullptr;
  VkResult (VKAPI_CALL* vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
  VkResult (VKAPI_CALL* vkEndCommandBuffer)(VkCommandBuffer) = nullptr;
  void (VKAPI_CALL* vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
  void (VKAPI_CALL* vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
  void (VKAPI_CALL* vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, uint32_t, uint32_t, uint32_t, const void*) = nullptr;
  void (VKAPI_CALL* vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
  VkResult (VKAPI_CALL* vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
  VkResult (VKAPI_CALL* vkQueueWaitIdle)(VkQueue) = nullptr;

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
    vkGetDeviceProcAddr = reinterpret_cast<decltype(vkGetDeviceProcAddr)>(p("vkGetDeviceProcAddr"));
  }

  bool resolve_device(VkDevice dev) {
    if (!vkGetDeviceProcAddr) return false;
    auto d = [&](const char* name) -> void* { return vkGetDeviceProcAddr(dev, name); };
    vkGetDeviceQueue = reinterpret_cast<decltype(vkGetDeviceQueue)>(d("vkGetDeviceQueue"));
    vkCreateBuffer = reinterpret_cast<decltype(vkCreateBuffer)>(d("vkCreateBuffer"));
    vkDestroyBuffer = reinterpret_cast<decltype(vkDestroyBuffer)>(d("vkDestroyBuffer"));
    vkGetBufferMemoryRequirements = reinterpret_cast<decltype(vkGetBufferMemoryRequirements)>(d("vkGetBufferMemoryRequirements"));
    vkAllocateMemory = reinterpret_cast<decltype(vkAllocateMemory)>(d("vkAllocateMemory"));
    vkFreeMemory = reinterpret_cast<decltype(vkFreeMemory)>(d("vkFreeMemory"));
    vkBindBufferMemory = reinterpret_cast<decltype(vkBindBufferMemory)>(d("vkBindBufferMemory"));
    vkMapMemory = reinterpret_cast<decltype(vkMapMemory)>(d("vkMapMemory"));
    vkUnmapMemory = reinterpret_cast<decltype(vkUnmapMemory)>(d("vkUnmapMemory"));
    vkCreateShaderModule = reinterpret_cast<decltype(vkCreateShaderModule)>(d("vkCreateShaderModule"));
    vkDestroyShaderModule = reinterpret_cast<decltype(vkDestroyShaderModule)>(d("vkDestroyShaderModule"));
    vkCreateDescriptorSetLayout = reinterpret_cast<decltype(vkCreateDescriptorSetLayout)>(d("vkCreateDescriptorSetLayout"));
    vkDestroyDescriptorSetLayout = reinterpret_cast<decltype(vkDestroyDescriptorSetLayout)>(d("vkDestroyDescriptorSetLayout"));
    vkCreatePipelineLayout = reinterpret_cast<decltype(vkCreatePipelineLayout)>(d("vkCreatePipelineLayout"));
    vkDestroyPipelineLayout = reinterpret_cast<decltype(vkDestroyPipelineLayout)>(d("vkDestroyPipelineLayout"));
    vkCreateComputePipelines = reinterpret_cast<decltype(vkCreateComputePipelines)>(d("vkCreateComputePipelines"));
    vkDestroyPipeline = reinterpret_cast<decltype(vkDestroyPipeline)>(d("vkDestroyPipeline"));
    vkCreateDescriptorPool = reinterpret_cast<decltype(vkCreateDescriptorPool)>(d("vkCreateDescriptorPool"));
    vkDestroyDescriptorPool = reinterpret_cast<decltype(vkDestroyDescriptorPool)>(d("vkDestroyDescriptorPool"));
    vkAllocateDescriptorSets = reinterpret_cast<decltype(vkAllocateDescriptorSets)>(d("vkAllocateDescriptorSets"));
    vkUpdateDescriptorSets = reinterpret_cast<decltype(vkUpdateDescriptorSets)>(d("vkUpdateDescriptorSets"));
    vkCreateCommandPool = reinterpret_cast<decltype(vkCreateCommandPool)>(d("vkCreateCommandPool"));
    vkDestroyCommandPool = reinterpret_cast<decltype(vkDestroyCommandPool)>(d("vkDestroyCommandPool"));
    vkAllocateCommandBuffers = reinterpret_cast<decltype(vkAllocateCommandBuffers)>(d("vkAllocateCommandBuffers"));
    vkFreeCommandBuffers = reinterpret_cast<decltype(vkFreeCommandBuffers)>(d("vkFreeCommandBuffers"));
    vkBeginCommandBuffer = reinterpret_cast<decltype(vkBeginCommandBuffer)>(d("vkBeginCommandBuffer"));
    vkEndCommandBuffer = reinterpret_cast<decltype(vkEndCommandBuffer)>(d("vkEndCommandBuffer"));
    vkCmdBindPipeline = reinterpret_cast<decltype(vkCmdBindPipeline)>(d("vkCmdBindPipeline"));
    vkCmdBindDescriptorSets = reinterpret_cast<decltype(vkCmdBindDescriptorSets)>(d("vkCmdBindDescriptorSets"));
    vkCmdPushConstants = reinterpret_cast<decltype(vkCmdPushConstants)>(d("vkCmdPushConstants"));
    vkCmdDispatch = reinterpret_cast<decltype(vkCmdDispatch)>(d("vkCmdDispatch"));
    vkQueueSubmit = reinterpret_cast<decltype(vkQueueSubmit)>(d("vkQueueSubmit"));
    vkQueueWaitIdle = reinterpret_cast<decltype(vkQueueWaitIdle)>(d("vkQueueWaitIdle"));
    return vkGetDeviceQueue && vkCreateBuffer && vkDestroyBuffer && vkGetBufferMemoryRequirements &&
           vkAllocateMemory && vkFreeMemory && vkBindBufferMemory && vkMapMemory && vkUnmapMemory &&
           vkCreateShaderModule && vkDestroyShaderModule && vkCreateDescriptorSetLayout &&
           vkDestroyDescriptorSetLayout && vkCreatePipelineLayout && vkDestroyPipelineLayout &&
           vkCreateComputePipelines && vkDestroyPipeline && vkCreateDescriptorPool &&
           vkDestroyDescriptorPool && vkAllocateDescriptorSets && vkUpdateDescriptorSets &&
           vkCreateCommandPool && vkDestroyCommandPool && vkAllocateCommandBuffers &&
           vkFreeCommandBuffers && vkBeginCommandBuffer && vkEndCommandBuffer &&
           vkCmdBindPipeline && vkCmdBindDescriptorSets && vkCmdPushConstants &&
           vkCmdDispatch && vkQueueSubmit && vkQueueWaitIdle;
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
  VkQueue queue = nullptr;
  VkCommandPool cmd_pool = 0;
  VkPhysicalDeviceMemoryProperties mem_props{};
  bool compute_ready = false;

  struct ComputePipeline {
    VkShaderModule shader = 0;
    VkDescriptorSetLayout dsl = 0;
    VkPipelineLayout pl = 0;
    VkPipeline pipe = 0;
  };
  ComputePipeline pipe_add;
  ComputePipeline pipe_swiglu;

  void destroy_pipeline(ComputePipeline& cp) {
    if (!device) return;
    if (cp.pipe && api.vkDestroyPipeline) api.vkDestroyPipeline(device, cp.pipe, nullptr);
    if (cp.pl && api.vkDestroyPipelineLayout) api.vkDestroyPipelineLayout(device, cp.pl, nullptr);
    if (cp.dsl && api.vkDestroyDescriptorSetLayout) api.vkDestroyDescriptorSetLayout(device, cp.dsl, nullptr);
    if (cp.shader && api.vkDestroyShaderModule) api.vkDestroyShaderModule(device, cp.shader, nullptr);
    cp = {};
  }

  ~Impl() {
    destroy_pipeline(pipe_add);
    destroy_pipeline(pipe_swiglu);
    if (cmd_pool && device && api.vkDestroyCommandPool) api.vkDestroyCommandPool(device, cmd_pool, nullptr);
    if (device && api.vkDestroyDevice) api.vkDestroyDevice(device, nullptr);
    if (instance && api.vkDestroyInstance) api.vkDestroyInstance(instance, nullptr);
    api.unload();
  }

  bool create_compute_pipeline(std::span<const uint32_t> spv, uint32_t num_ssbos, ComputePipeline& out) {
    if (!compute_ready || !validate_spirv_module(spv)) return false;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  spv.size_bytes(), spv.data()};
    if (api.vkCreateShaderModule(device, &smci, nullptr, &out.shader) != VK_SUCCESS) return false;
    std::vector<VkDescriptorSetLayoutBinding> bindings(num_ssbos);
    for (uint32_t i = 0; i < num_ssbos; ++i) {
      bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                          0, num_ssbos, bindings.data()};
    if (api.vkCreateDescriptorSetLayout(device, &dslci, nullptr, &out.dsl) != VK_SUCCESS) {
      destroy_pipeline(out);
      return false;
    }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                    &out.dsl, 1, &pcr};
    if (api.vkCreatePipelineLayout(device, &plci, nullptr, &out.pl) != VK_SUCCESS) {
      destroy_pipeline(out);
      return false;
    }
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, out.shader, "main", nullptr};
    cpci.layout = out.pl;
    cpci.basePipelineIndex = -1;
    if (api.vkCreateComputePipelines(device, 0, 1, &cpci, nullptr, &out.pipe) != VK_SUCCESS) {
      destroy_pipeline(out);
      return false;
    }
    return true;
  }

  uint32_t find_host_mem_type(uint32_t type_bits) const {
    const uint32_t req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < std::min<uint32_t>(mem_props.memoryTypeCount, 32); ++i) {
      if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & req) == req) {
        return i;
      }
    }
    return UINT32_MAX;
  }

  Status run_ssbo_kernel(const ComputePipeline& cp, uint32_t num_elems,
                         const std::vector<std::span<const float>>& inputs,
                         const std::vector<std::span<float>>& outputs) {
    if (!compute_ready || !cp.pipe) {
      return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline unavailable");
    }
    if (num_elems == 0) return Status::ok();
    const uint32_t total_bufs = static_cast<uint32_t>(inputs.size() + outputs.size());
    std::vector<VkBuffer> bufs(total_bufs, 0);
    std::vector<VkDeviceMemory> mems(total_bufs, 0);
    auto cleanup = [&]() {
      for (uint32_t i = 0; i < total_bufs; ++i) {
        if (bufs[i]) api.vkDestroyBuffer(device, bufs[i], nullptr);
        if (mems[i]) api.vkFreeMemory(device, mems[i], nullptr);
      }
    };
    auto mk_buf = [&](uint32_t idx, size_t bytes, const void* init_data) -> Status {
      VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0,
                             static_cast<VkDeviceSize>(std::max<size_t>(4, bytes)),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, 0, nullptr};
      if (api.vkCreateBuffer(device, &bci, nullptr, &bufs[idx]) != VK_SUCCESS) {
        return Status::err(ErrorCode::InternalError, "vkCreateBuffer failed");
      }
      VkMemoryRequirements mr{};
      api.vkGetBufferMemoryRequirements(device, bufs[idx], &mr);
      const uint32_t mt = find_host_mem_type(mr.memoryTypeBits);
      if (mt == UINT32_MAX) return Status::err(ErrorCode::OutOfMemory, "No host-visible Vulkan memory");
      VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
      if (api.vkAllocateMemory(device, &mai, nullptr, &mems[idx]) != VK_SUCCESS) {
        return Status::err(ErrorCode::OutOfMemory, "vkAllocateMemory failed");
      }
      if (api.vkBindBufferMemory(device, bufs[idx], mems[idx], 0) != VK_SUCCESS) {
        return Status::err(ErrorCode::InternalError, "vkBindBufferMemory failed");
      }
      if (init_data && bytes > 0) {
        void* mapped = nullptr;
        if (api.vkMapMemory(device, mems[idx], 0, bytes, 0, &mapped) != VK_SUCCESS) {
          return Status::err(ErrorCode::InternalError, "vkMapMemory failed");
        }
        std::memcpy(mapped, init_data, bytes);
        api.vkUnmapMemory(device, mems[idx]);
      }
      return Status::ok();
    };
    for (size_t i = 0; i < inputs.size(); ++i) {
      Status st = mk_buf(static_cast<uint32_t>(i), inputs[i].size_bytes(), inputs[i].data());
      if (!st) { cleanup(); return st; }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      Status st = mk_buf(static_cast<uint32_t>(inputs.size() + i), outputs[i].size_bytes(), outputs[i].data());
      if (!st) { cleanup(); return st; }
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_bufs};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &ps};
    VkDescriptorPool pool = 0;
    if (api.vkCreateDescriptorPool(device, &dpci, nullptr, &pool) != VK_SUCCESS) {
      cleanup();
      return Status::err(ErrorCode::InternalError, "vkCreateDescriptorPool failed");
    }
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &cp.dsl};
    VkDescriptorSet ds = 0;
    if (api.vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) {
      api.vkDestroyDescriptorPool(device, pool, nullptr);
      cleanup();
      return Status::err(ErrorCode::InternalError, "vkAllocateDescriptorSets failed");
    }
    std::vector<VkDescriptorBufferInfo> dbis(total_bufs);
    std::vector<VkWriteDescriptorSet> writes(total_bufs);
    for (uint32_t i = 0; i < total_bufs; ++i) {
      dbis[i] = {bufs[i], 0, VK_WHOLE_SIZE};
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1,
                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
    }
    api.vkUpdateDescriptorSets(device, total_bufs, writes.data(), 0, nullptr);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool, 0, 1};
    VkCommandBuffer cb = nullptr;
    if (api.vkAllocateCommandBuffers(device, &cbai, &cb) != VK_SUCCESS) {
      api.vkDestroyDescriptorPool(device, pool, nullptr);
      cleanup();
      return Status::err(ErrorCode::InternalError, "vkAllocateCommandBuffers failed");
    }
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 1, nullptr};
    api.vkBeginCommandBuffer(cb, &cbbi);
    api.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pipe);
    api.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cp.pl, 0, 1, &ds, 0, nullptr);
    api.vkCmdPushConstants(cb, cp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &num_elems);
    api.vkCmdDispatch(cb, (num_elems + 63u) / 64u, 1, 1);
    api.vkEndCommandBuffer(cb);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
    VkResult sr = api.vkQueueSubmit(queue, 1, &si, 0);
    if (sr == VK_SUCCESS) sr = api.vkQueueWaitIdle(queue);
    api.vkFreeCommandBuffers(device, cmd_pool, 1, &cb);
    if (sr == VK_SUCCESS) {
      for (size_t i = 0; i < outputs.size(); ++i) {
        const uint32_t idx = static_cast<uint32_t>(inputs.size() + i);
        void* mapped = nullptr;
        if (api.vkMapMemory(device, mems[idx], 0, outputs[i].size_bytes(), 0, &mapped) == VK_SUCCESS) {
          std::memcpy(outputs[i].data(), mapped, outputs[i].size_bytes());
          api.vkUnmapMemory(device, mems[idx]);
        }
      }
    }
    api.vkDestroyDescriptorPool(device, pool, nullptr);
    cleanup();
    return sr == VK_SUCCESS ? Status::ok() : Status::err(ErrorCode::InternalError, "Vulkan compute dispatch failed");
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
      api.vkGetPhysicalDeviceProperties &&
      api.vkGetPhysicalDeviceMemoryProperties &&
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
      !impl->api.vkGetPhysicalDeviceQueueFamilyProperties ||
      !impl->api.vkGetPhysicalDeviceMemoryProperties ||
      !impl->api.vkCreateDevice ||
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
  impl->api.vkGetPhysicalDeviceMemoryProperties(impl->phys, &impl->mem_props);
  if (impl->api.resolve_device(impl->device)) {
    impl->api.vkGetDeviceQueue(impl->device, compute_family, 0, &impl->queue);
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, compute_family};
    if (impl->api.vkCreateCommandPool(impl->device, &cpci, nullptr, &impl->cmd_pool) == VK_SUCCESS &&
        impl->queue && impl->cmd_pool) {
      impl->compute_ready = true;
      impl->create_compute_pipeline(kSpvAddInplaceF32, 2, impl->pipe_add);
      impl->create_compute_pipeline(kSpvSwigluF32, 3, impl->pipe_swiglu);
    }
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
Status VulkanBackend::add_inplace(std::span<float> dst, std::span<const float> src) {
  if (dst.size() != src.size()) {
    return Status::err(ErrorCode::BoundsError, "Vulkan add_inplace size mismatch");
  }
  if (impl_ && impl_->pipe_add.pipe) {
    // Binding 0 = src (in), Binding 1 = dst (in/out)
    return impl_->run_ssbo_kernel(impl_->pipe_add, static_cast<uint32_t>(dst.size()),
                                  {src}, {dst});
  }
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V compute pipeline not linked");
}
Status VulkanBackend::add_bias_inplace(std::span<float> dst, const TensorView& bias) {
  if (bias.dtype == DType::F32 && bias.shape.size() == 1 &&
      static_cast<size_t>(bias.shape[0]) == dst.size() && impl_ && impl_->pipe_add.pipe) {
    std::span<const float> src(reinterpret_cast<const float*>(bias.data), dst.size());
    return add_inplace(dst, src);
  }
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V bias dtype requires F32 shader");
}
Status VulkanBackend::swiglu(std::span<float> out, std::span<const float> gate, std::span<const float> up) {
  if (out.size() != gate.size() || gate.size() != up.size()) {
    return Status::err(ErrorCode::BoundsError, "Vulkan swiglu size mismatch");
  }
  if (impl_ && impl_->pipe_swiglu.pipe) {
    // Binding 0 = gate, Binding 1 = up, Binding 2 = out
    return impl_->run_ssbo_kernel(impl_->pipe_swiglu, static_cast<uint32_t>(out.size()),
                                  {gate, up}, {out});
  }
  return Status::err(ErrorCode::Unimplemented, "Vulkan SPIR-V swiglu pipeline unavailable");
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
