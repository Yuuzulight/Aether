#include <gtest/gtest.h>

#include "aether/backend/factory.hpp"
#include "aether/backend/hip_backend.hpp"
#include "aether/backend/metal_backend.hpp"
#include "aether/backend/vulkan_backend.hpp"
#include "test_utils.hpp"

TEST(BackendFactoryTest, EnumeratesCpuAndHostAcceleratorsCleanly) {
  auto cpu_res = aether::create_backend(aether::DeviceType::Cpu, 0, 2);
  ASSERT_TRUE(cpu_res.is_ok());
  EXPECT_EQ(cpu_res.value()->device_type(), aether::DeviceType::Cpu);
  if (aether::testing::aether_skip_gpu_tests()) {
    GTEST_SKIP() << "AETHER_SKIP_GPU_TESTS=1: skipping CUDA/Vulkan hardware device enumeration";
  }
  const auto devs = aether::enumerate_devices();
  ASSERT_FALSE(devs.empty());

  bool saw_cpu = false;
  for (const auto& d : devs) {
    if (d.info.type == aether::DeviceType::Cpu) {
      saw_cpu = true;
      EXPECT_TRUE(d.available);
      EXPECT_GT(d.info.total_memory_bytes, 0u);
    }
    if (d.info.type == aether::DeviceType::Vulkan) {
      EXPECT_FALSE(d.info.name.empty());
      auto vk = aether::VulkanBackend::create(d.device_index);
      EXPECT_TRUE(vk.is_ok()) << vk.status().to_string();
      if (vk) {
        EXPECT_TRUE(vk.value()->synchronize().is_ok());
        // Uncompiled SPIR-V compute kernels must honestly report Unimplemented, never fake pass.
        std::vector<float> dummy(4, 1.0f);
        auto st = vk.value()->add_inplace(dummy, dummy);
        EXPECT_EQ(st.code, aether::ErrorCode::Unimplemented);
      }
    }
  }
  EXPECT_TRUE(saw_cpu);
}

TEST(BackendFactoryTest, AbsentPlatformBackendsReturnCleanUnimplemented) {
#ifndef __APPLE__
  auto m = aether::MetalBackend::create(0);
  EXPECT_FALSE(m.is_ok());
  EXPECT_EQ(m.status().code, aether::ErrorCode::Unimplemented);
#endif
  if (aether::HipBackend::probe_devices().empty()) {
    auto h = aether::HipBackend::create(0);
    EXPECT_FALSE(h.is_ok());
    EXPECT_EQ(h.status().code, aether::ErrorCode::Unimplemented);
  }
}
