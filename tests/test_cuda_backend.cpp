#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/backend/cuda_ptx.hpp"
#include "aether/backend/cuda_ptx_batch.hpp"
#include "aether/backend/cuda_ptx_engram.hpp"
#include "aether/core/dtype.hpp"
#include "test_utils.hpp"

namespace {

TEST(CudaBackendTest, PtxModulesContainAllExpectedEntryPoints) {
  const std::string ptx_base(aether::kAetherCudaPtx);
  const std::string ptx_batch(aether::kAetherCudaBatchPtx);

  const char* base_entries[] = {
      "rms_norm_f32", "rms_norm_bf16", "rms_norm_f16", "rope_inplace_f32",
      "matvec_f32", "matvec_bf16", "matvec_f16", "matvec_aq8_0", "matvec_aq4_0",
      "add_inplace_f32", "add_bias_bf16", "add_bias_f16", "swiglu_f32",
      "embed_lookup_f32", "embed_lookup_bf16", "embed_lookup_f16", "gqa_attention_f32",
  };
  for (const char* name : base_entries) {
    EXPECT_NE(ptx_base.find(std::string(".visible .entry ") + name), std::string::npos)
        << "Missing base PTX entry: " << name;
  }

  const char* batch_entries[] = {
      "matvec_gguf_q4_k", "matvec_gguf_q6_k", "rope_batch_f32",
      "add_bias_batch_f32", "add_bias_batch_bf16", "add_bias_batch_f16",
      "kv_store_q8_0_batch", "kv_store_batch_f32",
      "gqa_attention_kv_q8_0", "gqa_attention_prefill_f32",
      "gemm_bf16_b8", "gemm_aq8_0_b8", "gemm_aq4_0_b8",
      "gemm_f32_b8", "gemm_f16_b8", "gemm_gguf_q4_k_b8", "gemm_gguf_q6_k_b8",
  };
  for (const char* name : batch_entries) {
    EXPECT_NE(ptx_batch.find(std::string(".visible .entry ") + name), std::string::npos)
        << "Missing batch PTX entry: " << name;
  }

  const std::string ptx_engram(aether::kAetherCudaEngramPtx);
  const char* engram_entries[] = {
      "axpy_f32",
      "engram_gate_dot_f32",
      "engram_scale_ptr_f32",
      "engram_shortconv_silu_add_f32",
  };
  for (const char* name : engram_entries) {
    EXPECT_NE(ptx_engram.find(std::string(".visible .entry ") + name), std::string::npos)
        << "Missing engram PTX entry: " << name;
  }
}

TEST(CudaBackendTest, AllKernelsMatchCpuReference) {
  if (aether::testing::aether_skip_gpu_tests()) {
    GTEST_SKIP() << "AETHER_SKIP_GPU_TESTS=1: skipping GPU kernel test";
  }
  if (!aether::CudaDriver::instance().available()) {
    GTEST_SKIP() << "CUDA driver not available on this host";
  }

  auto cuda_res = aether::CudaBackend::create(0);
  ASSERT_TRUE(cuda_res.is_ok()) << cuda_res.status().to_string();
  auto& cuda = *cuda_res.value();
  aether::CpuBackend cpu(2);

  const auto info = cuda.device_info();
  EXPECT_EQ(info.type, aether::DeviceType::Cuda);
  EXPECT_GT(info.total_memory_bytes, 0u);

  // 1. RMSNorm (F32 & BF16)
  {
    std::vector<float> x = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.25f, 2.0f};
    auto wf32 = aether::Tensor::from_f32({8}, std::vector<float>{1, 0.5f, 2, 1, 1.5f, 0.25f, 1, 2});
    ASSERT_TRUE(wf32.is_ok());
    std::vector<float> out_cpu(8), out_gpu(8);
    ASSERT_TRUE(cpu.rms_norm(out_cpu, x, wf32.value().as_view(), 1e-6).is_ok());
    ASSERT_TRUE(cuda.rms_norm(out_gpu, x, wf32.value().as_view(), 1e-6).is_ok());
    for (size_t i = 0; i < 8; ++i) {
      EXPECT_NEAR(out_gpu[i], out_cpu[i], 1e-5f);
    }
  }

  // 2. Split-half RoPE
  {
    std::vector<float> v_cpu = {1, 2, 3, 4, -1, 0.5f, 2.5f, -3.0f};
    std::vector<float> v_gpu = v_cpu;
    ASSERT_TRUE(cpu.rope_inplace(v_cpu, 2, 4, 7, 1000000.0).is_ok());
    ASSERT_TRUE(cuda.rope_inplace(v_gpu, 2, 4, 7, 1000000.0).is_ok());
    for (size_t i = 0; i < v_cpu.size(); ++i) {
      EXPECT_NEAR(v_gpu[i], v_cpu[i], 1e-5f);
    }
  }

  // 3. MatVec F32, BF16, F16
  {
    const std::vector<float> x = {1.0f, -0.5f, 2.0f, 0.25f, -1.5f, 0.75f};
    const std::vector<float> w_vals = {
        0.5f, -1.0f, 2.0f, 0.25f, 1.5f, -0.5f,
        -0.25f, 0.5f, 1.0f, -2.0f, 0.75f, 1.25f,
        1.5f, 0.25f, -0.5f, 0.5f, -1.0f, 2.0f,
    };
    auto wf32 = aether::Tensor::from_f32({3, 6}, w_vals);
    auto wbf16 = aether::Tensor::zeros({3, 6}, aether::DType::BF16);
    auto wf16 = aether::Tensor::zeros({3, 6}, aether::DType::F16);
    auto* pbf = reinterpret_cast<uint16_t*>(wbf16.value().raw_bytes().data());
    auto* p16 = reinterpret_cast<uint16_t*>(wf16.value().raw_bytes().data());
    for (size_t i = 0; i < w_vals.size(); ++i) {
      pbf[i] = aether::f32_to_bf16(w_vals[i]);
      p16[i] = aether::f32_to_f16(w_vals[i]);
    }
    std::vector<float> oc(3), og(3);
    ASSERT_TRUE(cpu.matvec(oc, wf32.value().as_view(), x).is_ok());
    ASSERT_TRUE(cuda.matvec(og, wf32.value().as_view(), x).is_ok());
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(og[i], oc[i], 1e-5f);

    ASSERT_TRUE(cpu.matvec(oc, wbf16.value().as_view(), x).is_ok());
    ASSERT_TRUE(cuda.matvec(og, wbf16.value().as_view(), x).is_ok());
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(og[i], oc[i], 1e-4f);

    ASSERT_TRUE(cpu.matvec(oc, wf16.value().as_view(), x).is_ok());
    ASSERT_TRUE(cuda.matvec(og, wf16.value().as_view(), x).is_ok());
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(og[i], oc[i], 1e-4f);
  }

  // 4. SwiGLU
  {
    std::vector<float> g = {-2.0f, 0.0f, 1.5f, 3.0f};
    std::vector<float> u = {0.5f, -1.0f, 2.0f, -0.5f};
    std::vector<float> oc(4), og(4);
    ASSERT_TRUE(cpu.swiglu(oc, g, u).is_ok());
    ASSERT_TRUE(cuda.swiglu(og, g, u).is_ok());
    for (int i = 0; i < 4; ++i) EXPECT_NEAR(og[i], oc[i], 1e-4f);
  }

  // 5. GQA Attention
  {
    std::vector<float> q = {1.0f, 0.5f, -0.25f, 1.0f, 0.0f, 1.0f, 0.5f, -0.5f};
    std::vector<float> k = {1.0f, 0.0f, 0.5f, 0.5f, -0.5f, 1.0f, 0.25f, -0.25f};
    std::vector<float> v = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<float> oc(8), og(8);
    ASSERT_TRUE(cpu.gqa_attention(oc, q, k, v, 4, 2, 2, 2).is_ok());
    ASSERT_TRUE(cuda.gqa_attention(og, q, k, v, 4, 2, 2, 2).is_ok());
    for (int i = 0; i < 8; ++i) EXPECT_NEAR(og[i], oc[i], 1e-3f);
  }

  // 6. Engram & AXPY kernels
  {
    auto& drv = aether::CudaDriver::instance();
    drv.set_current_context(cuda.context());
    const uint32_t dim = 6;
    const uint32_t K = 3;
    std::vector<float> h_x = {1.0f, -0.5f, 2.0f, 0.25f, -1.0f, 0.5f};
    std::vector<float> h_hnorm = {0.5f, 1.0f, -0.5f, 0.25f, 2.0f, -1.0f};
    std::vector<float> h_knorm = {1.0f, 0.5f, 0.5f, -0.5f, 1.0f, -0.25f};
    std::vector<float> h_v = {0.2f, -0.4f, 0.6f, 0.8f, -1.0f, 1.2f};
    std::vector<float> h_conv_in = {0.3f, -0.2f, 0.5f, -0.1f, 0.4f, 0.6f};
    std::vector<float> h_conv_w(dim * K);
    for (size_t i = 0; i < h_conv_w.size(); ++i) h_conv_w[i] = 0.1f * static_cast<float>((i % 5) + 1);
    std::vector<float> h_state(dim * (K - 1), 0.25f);

    // CPU reference
    double dot = 0.0;
    for (uint32_t i = 0; i < dim; ++i) dot += double(h_hnorm[i]) * double(h_knorm[i]);
    const float raw_s = static_cast<float>(dot) / std::sqrt(static_cast<float>(dim));
    const float sq_s = std::copysign(std::sqrt(std::abs(raw_s)), raw_s);
    const float alpha_cpu = 1.0f / (1.0f + std::exp(-sq_s));
    std::vector<float> expected_x(dim);
    for (uint32_t d = 0; d < dim; ++d) {
      const float gated = alpha_cpu * h_v[d];
      float acc = h_conv_in[d] * h_conv_w[d * K + (K - 1)];
      for (uint32_t j = 0; j < K - 1; ++j) acc += h_state[d * (K - 1) + j] * h_conv_w[d * K + j];
      const float silu = acc / (1.0f + std::exp(-acc));
      expected_x[d] = h_x[d] + gated + silu + 0.5f * h_v[d];  // includes final axpy(0.5)
    }

    auto dx = cuda.upload_bytes(h_x.data(), h_x.size() * sizeof(float)).value();
    auto dhn = cuda.upload_bytes(h_hnorm.data(), h_hnorm.size() * sizeof(float)).value();
    auto dkn = cuda.upload_bytes(h_knorm.data(), h_knorm.size() * sizeof(float)).value();
    auto dv = cuda.upload_bytes(h_v.data(), h_v.size() * sizeof(float)).value();
    auto dci = cuda.upload_bytes(h_conv_in.data(), h_conv_in.size() * sizeof(float)).value();
    auto dcw = cuda.upload_bytes(h_conv_w.data(), h_conv_w.size() * sizeof(float)).value();
    auto dcs = cuda.upload_bytes(h_state.data(), h_state.size() * sizeof(float)).value();
    auto dalpha = drv.mem_alloc(sizeof(float)).value();
    auto dgated = drv.mem_alloc(dim * sizeof(float)).value();

    ASSERT_TRUE(cuda.launch_engram_gate_dot(dalpha, dhn, dkn, dim,
                                            1.0f / std::sqrt(static_cast<float>(dim)), 1)
                    .is_ok());
    ASSERT_TRUE(cuda.launch_engram_scale_ptr(dgated, dv, dalpha, dim).is_ok());
    ASSERT_TRUE(cuda.launch_engram_shortconv_silu_add(dx, dgated, dci, dcs, dcw, dim, K).is_ok());
    ASSERT_TRUE(cuda.launch_axpy(dx, dv, 0.5f, dim).is_ok());
    ASSERT_TRUE(cuda.synchronize().is_ok());

    std::vector<float> got_x(dim);
    float got_alpha = 0.0f;
    ASSERT_TRUE(drv.memcpy_dtoh(&got_alpha, dalpha, sizeof(float)).is_ok());
    ASSERT_TRUE(drv.memcpy_dtoh(got_x.data(), dx, dim * sizeof(float)).is_ok());
    EXPECT_NEAR(got_alpha, alpha_cpu, 1e-4f);
    for (uint32_t d = 0; d < dim; ++d) {
      EXPECT_NEAR(got_x[d], expected_x[d], 1e-4f);
    }

    for (auto p : {dx, dhn, dkn, dv, dci, dcw, dcs, dalpha, dgated}) {
      EXPECT_TRUE(cuda.free_device(p).is_ok());
    }
  }
}

}  // namespace
