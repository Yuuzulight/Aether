#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "aether/backend/factory.hpp"
#include "aether/backend/hip_backend.hpp"
#include "aether/backend/metal_backend.hpp"
#include "aether/backend/vulkan_backend.hpp"
#include "aether/backend/vulkan_spirv.hpp"
#include "test_utils.hpp"

TEST(BackendFactoryTest, SpirvModulesPassStructuralValidation) {
  EXPECT_TRUE(aether::validate_spirv_module(aether::kSpvAddInplaceF32));
  EXPECT_TRUE(aether::validate_spirv_module(aether::kSpvSwigluF32));
  const uint32_t corrupt[] = {0x12345678u, 0x00010000u, 0u, 2u, 0u};
  EXPECT_FALSE(aether::validate_spirv_module(corrupt));
}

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
        std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> b = {0.5f, -1.0f, 2.5f, 0.25f};
        auto st_add = vk.value()->add_inplace(a, b);
        if (st_add.is_ok()) {
          EXPECT_NEAR(a[0], 1.5f, 1e-4f);
          EXPECT_NEAR(a[1], 1.0f, 1e-4f);
          EXPECT_NEAR(a[2], 5.5f, 1e-4f);
          EXPECT_NEAR(a[3], 4.25f, 1e-4f);
          std::vector<float> sw_out(4);
          ASSERT_TRUE(vk.value()->swiglu(sw_out, b, a).is_ok());
          for (size_t i = 0; i < 4; ++i) {
            const float ref = (b[i] / (1.0f + std::exp(-b[i]))) * a[i];
            EXPECT_NEAR(sw_out[i], ref, 1e-4f);
          }
        } else {
          EXPECT_EQ(st_add.code, aether::ErrorCode::Unimplemented);
        }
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
