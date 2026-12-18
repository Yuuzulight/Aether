#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <random>
#include "aether/quant/formats.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/backend/cuda_ptx.hpp"
#include "aether/backend/cuda_ptx_batch.hpp"
#include "../src/backend/cuda/projection_ptx.hpp"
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

namespace {
using namespace aether;

void check_projection(CudaBackend& cuda, uint32_t type, uint32_t rows, uint32_t cols,
                      uint32_t batch, bool bench = false, bool integral = false,
                      CuFunction forced_tile = nullptr, bool exact_only = false) {
  SCOPED_TRACE(::testing::Message() << type << " " << rows << "x" << cols << " b" << batch);
  auto& drv = CudaDriver::instance();
  const uint32_t block = type == 2 ? 32 : 256;
  const uint32_t bytes = type == 2 ? 18 : type == 12 ? 144 : 210;
  const size_t stride = cols / block * bytes;
  std::mt19937 rng(341);
  std::vector<std::byte> w(rows * stride);
  for (auto& b : w) b = std::byte(rng() & 255);
  for (size_t i = 0; i < w.size(); i += bytes) {
    auto put = [&](size_t offset, float scale) {
      auto h = f32_to_f16(integral ? 1.f : scale);
      std::memcpy(w.data() + i + offset, &h, sizeof(h));
    };
    const float scale = (1 + rng() % 11) / 11.f;
    put(type == 14 ? 208 : 0, scale / (type == 2 ? 8 : type == 12 ? 1024 : 4096));
    if (type == 12) put(2, scale / 128);
  }
  std::vector<float> x(batch * cols), ref(batch * rows), actual(ref.size());
  for (float& a : x) a = std::uniform_real_distribution<float>(-1, 1)(rng);
  if (cols > 32) std::fill_n(x.begin(), 32, 0.f);
  // Unit scales and bounded integers make all partial sums exactly representable.
  if (integral) {
    for (uint32_t i = 0; i < cols; ++i)
      x[i] = i % 32 == 0 ? 127.f : (rng() & 1 ? -1.f : 1.f);
  }
  auto dw = cuda.upload_bytes(w.data(), w.size());
  auto dx = cuda.upload_bytes(x.data(), x.size() * 4);
  auto dy = cuda.upload_bytes(actual.data(), actual.size() * 4);
  ASSERT_TRUE(dw && dx && dy);
  const auto fmt = type == 2 ? QuantFormat::AQ4_0 : QuantFormat::None;
  auto run = [&](bool fast) {
    cuda.enable_dp4a(fast && batch == 1 && !exact_only);
    if (fast && forced_tile) {
      auto out = dy.value(), weights = dw.value(), input = dx.value();
      void* args[] = {&out, &weights, &input, &rows, &cols};
      return drv.launch_kernel(forced_tile, (rows + 7) / 8, 1, 1, 256, 1, 1, 0, cuda.stream(), args);
    }
    if (fast) return cuda.launch_projection(dy.value(), dw.value(), DType::F32, fmt, type,
                                            type != 2, dx.value(), batch, rows, cols);
    for (uint32_t b = 0; b < batch; b += 8) {
      auto st = cuda.launch_gemm_b8(dy.value() + b * rows * 4, dw.value(), DType::F32, fmt,
                                    type, type != 2, dx.value() + b * cols * 4,
                                    std::min(batch - b, 8u), rows, cols);
      if (!st) return st;
    }
    return Status::ok();
  };
  // Poison the destination before each launch to catch missing tail writes.
  for (bool fast : {false, true}) {
    auto& out = fast ? actual : ref;
    std::fill(out.begin(), out.end(), NAN);
    ASSERT_TRUE(drv.memcpy_htod(dy.value(), out.data(), out.size() * 4));
    // The pageable poison upload uses the default stream. The projection
    // stream is nonblocking and can otherwise race the tail of this copy.
    ASSERT_TRUE(drv.stream_synchronize(nullptr));
    ASSERT_TRUE(run(fast));
    ASSERT_TRUE(cuda.synchronize());
    ASSERT_TRUE(drv.memcpy_dtoh(out.data(), dy.value(), out.size() * 4));
  }
  if (batch == 1 && (type == 2 || type == 12) && !bench) {
    // Exercise production exact dispatch separately from the DP4A comparison.
    // End the allocation at the last payload byte, even for offset views.
    cuda.enable_dp4a(false);
    for (unsigned offset : {0u, 1u, 2u, 4u}) {
      SCOPED_TRACE(offset);
      std::vector<std::byte> storage(offset + w.size());
      std::copy(w.begin(), w.end(), storage.begin() + offset);
      auto base = cuda.upload_bytes(storage.data(), storage.size());
      ASSERT_TRUE(base);
      auto weights = base.value() + offset;
      std::vector<float> result(rows, NAN);
      ASSERT_TRUE(drv.memcpy_htod(dy.value(), result.data(), rows * 4));
      ASSERT_TRUE(drv.stream_synchronize(nullptr));
      if (type == 2) {
        ASSERT_TRUE(cuda.launch_matvec_quant(dy.value(), weights, true, dx.value(), rows, cols));
      } else {
        ASSERT_TRUE(cuda.launch_matvec_gguf(dy.value(), weights, type, dx.value(), rows, cols));
      }
      ASSERT_TRUE(cuda.synchronize());
      ASSERT_TRUE(drv.memcpy_dtoh(result.data(), dy.value(), rows * 4));
      ASSERT_EQ(std::memcmp(result.data(), ref.data(), rows * 4), 0);
      ASSERT_TRUE(cuda.free_device(base.value()));
    }
  }
  if (type == 12 && batch == 1) {
    auto mod = drv.load_ptx((std::string(kAetherCudaBatchPtx) + q4k_decode_ptx()).c_str());
    ASSERT_TRUE(mod) << mod.status().to_string();
    auto old = drv.get_function(mod.value(), "matvec_gguf_q4_k");
    auto exact = drv.get_function(mod.value(), "matvec_q4k_unrolled");
    ASSERT_TRUE(old && exact);
    auto out = dy.value(), weights = dw.value(), input = dx.value();
    void* args[] = {&out, &weights, &input, &rows, &cols};
    std::vector<float> result(rows);
    for (auto fn : {old.value(), exact.value()}) {
      std::fill(result.begin(), result.end(), NAN);
      ASSERT_TRUE(drv.memcpy_htod(out, result.data(), rows * 4));
      ASSERT_TRUE(drv.stream_synchronize(nullptr));
      ASSERT_TRUE(drv.launch_kernel(fn, (rows + 7) / 8, 1, 1, 256, 1, 1, 0, cuda.stream(), args));
      ASSERT_TRUE(cuda.synchronize());
      ASSERT_TRUE(drv.memcpy_dtoh(result.data(), out, rows * 4));
      ASSERT_EQ(std::memcmp(result.data(), ref.data(), rows * 4), 0);
    }
    ASSERT_TRUE(drv.unload_module(mod.value()));
  }
  const bool approximate = !exact_only && batch == 1 && cols >= 128;
  float max_delta = 0, max_cpu = 0, max_packed = 0;
  size_t changed = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ASSERT_TRUE(std::isfinite(ref[i]) && std::isfinite(actual[i]));
    max_delta = std::max(max_delta, std::abs(ref[i] - actual[i]));
    changed += std::memcmp(&actual[i], &ref[i], sizeof(float)) != 0;
  }
  if (!approximate || integral) EXPECT_EQ(changed, 0u);
  if (bench) {
    std::vector<double> times[2];
    for (int round = 0; round < 9; ++round) {
      for (int j = 0; j < 2; ++j) {
        bool fast = (round + j) % 2;
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 50; ++i) ASSERT_TRUE(run(fast));
        ASSERT_TRUE(cuda.synchronize());
        auto elapsed = std::chrono::steady_clock::now() - start;
        times[fast].push_back(std::chrono::duration<double, std::micro>(elapsed).count() / 50);
      }
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    std::cout << (forced_tile ? "forced " : "dispatch ") << rows << "x" << cols << " type " << type << " b" << batch << " us " << times[0][4] << " -> "
              << times[1][4] << " max_delta " << max_delta << " changed " << changed << "\n";
  } else {
    std::vector<float> row(cols), packed = x;
    if (approximate) {
      for (uint32_t i = 0; i < cols; i += 32) {
        float m = 0;
        for (int j = 0; j < 32; ++j) m = std::max(m, std::abs(x[i+j]));
        float s = m / 127;
        if (s) for (int j = 0; j < 32; ++j) packed[i+j] = std::nearbyint(x[i+j] / s) * s;
      }
    }
    for (uint32_t r = 0; r < rows; ++r) {
      ASSERT_TRUE(gguf_dequantize_row(type, std::span(w).subspan(r * stride, stride), row));
      for (uint32_t b = 0; b < batch; ++b) {
        // Reproduce GPU reduction order separately from the double reference.
        float lanes[32]{};
        double cpu = 0, converted = 0;
        for (uint32_t i = 0; i < cols; ++i) {
          auto a = x[b * cols + i];
          lanes[i % 32] = std::fma(row[i], a, lanes[i % 32]);
          cpu += double(row[i]) * a;
          converted += double(row[i]) * packed[b * cols + i];
        }
        for (int d = 16; d; d /= 2)
          for (int i = 0; i < d; ++i) lanes[i] += lanes[i+d];
        auto idx = b * rows + r;
        ASSERT_EQ(std::memcmp(lanes, &ref[idx], 4), 0) << lanes[0] << " vs " << ref[idx];
        max_cpu = std::max(max_cpu, float(std::abs(cpu - actual[idx])));
        max_packed = std::max(max_packed, float(std::abs(converted - actual[idx])));
      }
    }
    EXPECT_LT(max_packed, 1e-5f);
    EXPECT_LT(max_cpu, approximate ? 0.1f : 1e-5f);
    if (integral) EXPECT_EQ(max_cpu, 0.f);
    if (approximate && !integral) EXPECT_GT(changed, 0u);
    std::cout << "type " << type << " k" << cols << " b" << batch << " max_cpu "
              << max_cpu << " max_converted " << max_packed << " max_delta " << max_delta
              << " changed " << changed << "\n";
  }
  for (auto ptr : {dx.value(), dw.value(), dy.value()}) EXPECT_TRUE(cuda.free_device(ptr));
}

TEST(CudaBackendTest, Qwen3GroupedGraphMatchesEager) {
  const char* path = std::getenv("AETHER_TEST_QWEN3_Q4_K_M");
  auto& drv = CudaDriver::instance();
  if (!path || aether::testing::aether_skip_gpu_tests() || !drv.available() ||
      !drv.graphs_available()) GTEST_SKIP() << "Requires Qwen3 Q4_K_M and CUDA Graph support";
  auto gpu = CudaBackend::create();
  ASSERT_TRUE(gpu.is_ok()) << gpu.status().to_string();
  gpu.value()->enable_dp4a(false);
  auto file = GgufFile::open(path);
  ASSERT_TRUE(file.is_ok());
  auto cfg = ModelConfig::load_from_gguf(*file.value());
  ASSERT_TRUE(cfg.is_ok());
  auto model = CudaModelRunner::create_from_gguf(*gpu.value(), cfg.value(), *file.value(), 64);
  ASSERT_TRUE(model.is_ok()) << model.status().to_string();
  auto& runner = *model.value();
  std::vector<float> out(cfg.value().vocab_size);
  std::vector<std::vector<float>> ref(6, out);
  runner.enable_decode_graph(false);
  for (int i = 0; i < 6; ++i)
    ASSERT_TRUE(runner.forward_token(100 + i, i, ref[i]).is_ok());
  runner.reset_kv();
  runner.enable_decode_graph(true);
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(runner.forward_token(100 + i, i, out).is_ok());
    EXPECT_EQ(std::memcmp(out.data(), ref[i].data(), out.size() * sizeof(float)), 0);
  }
  auto stats = runner.decode_stats();
  EXPECT_EQ(stats.captures, 1u);
  EXPECT_EQ(stats.launches, 6u);
  EXPECT_GT(stats.qkv, 0u);
  EXPECT_GT(stats.gate_up, 0u);
}

TEST(CudaBackendTest, ExactDecodeBlockTails) {
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto device = CudaBackend::create();
  ASSERT_TRUE(device) << device.status().to_string();
  for (auto cols : {64u, 224u, 384u})
    check_projection(*device.value(), 2, 9, cols, 1, false, false, nullptr, true);
  check_projection(*device.value(), 12, 9, 768, 1, false, false, nullptr, true);
  EXPECT_FALSE(device.value()->launch_matvec_quant(0, 0, true, 0, 9, 31));
  EXPECT_FALSE(device.value()->launch_matvec_gguf(0, 0, 12, 0, 9, 255));
}

TEST(CudaBackendTest, QuantizedProjections) {
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto device = CudaBackend::create();
  ASSERT_TRUE(device) << device.status().to_string();
  // Exercise the production size cutoff and compare the actual default
  // against both the original entry and the independent CPU reduction.
  check_projection(*device.value(), 12, 6144, 2048, 1);
  check_projection(*device.value(), 12, 6144, 2048, 32);
  const auto fallback = device.value()->projection_stats();
  EXPECT_EQ(fallback.b8, 4u);
  EXPECT_EQ(fallback.b32, 0u);
  EXPECT_EQ(fallback.b64, 0u);
  EXPECT_GT(fallback.dp4a, 0u);
  check_projection(*device.value(), 12, 11, 512, 96);
  const auto tiled = device.value()->projection_stats();
  EXPECT_EQ(tiled.b8, fallback.b8);
  EXPECT_EQ(tiled.b32, 1u);
  EXPECT_EQ(tiled.b64, 1u);
  for (uint32_t t : {2u, 12u, 14u}) {
    for (uint32_t b : {1u, 7u, 8u, 9u, 31u, 32u, 33u, 63u, 64u, 65u, 96u})
      check_projection(*device.value(), t, 11, t == 2 ? 160 : 512, b);
    check_projection(*device.value(), t, 9, 256, 1, false, true);
    check_projection(*device.value(), t, 1, t == 2 ? 32 : 256, 1);
    check_projection(*device.value(), t, 3, t == 2 ? 32 : 256, 64);
    EXPECT_FALSE(device.value()->launch_projection(0, 0, DType::F32, QuantFormat::None,
                                                  t, true, 0, 32, 1, 255));
  }
}

// Same resident buffers and stream for all cases. Replay a shared-input
// triplet to isolate the most that eliminating two pack launches can save.
void profile_decode(CudaBackend& cuda, uint32_t rows, uint32_t cols) {
  auto& drv = CudaDriver::instance();
  auto mod = drv.load_ptx((projection_ptx() + q4k_decode_ptx()).c_str());
  auto legacy = drv.load_ptx(kAetherCudaBatchPtx);
  ASSERT_TRUE(mod && legacy);
  auto pack = drv.get_function(mod.value(), "pack_x");
  auto dot = drv.get_function(mod.value(), "proj_12_1");
  auto old = drv.get_function(legacy.value(), "matvec_gguf_q4_k");
  auto exact = drv.get_function(mod.value(), "matvec_q4k_unrolled");
  ASSERT_TRUE(pack && dot && old && exact);
  std::vector<float> x(cols);
  std::vector<unsigned char> w(size_t(rows) * (cols / 256) * 144);
  std::mt19937 rng(735);
  for (auto& a : x) a = std::uniform_real_distribution<float>(-1, 1)(rng);
  for (auto& b : w) b = rng() & 255;
  for (size_t i = 0; i < w.size(); i += 144) {
    w[i+1] = 0x14;
    w[i+3] = 0x20;
  }
  auto dx = cuda.upload_bytes(x.data(), cols * 4);
  auto dw = cuda.upload_bytes(w.data(), w.size());
  auto dy = drv.mem_alloc(rows * 4);
  auto scratch = drv.mem_alloc(cols / 32 * 36);
  ASSERT_TRUE(dx && dw && dy && scratch);
  auto out = dy.value(), weights = dw.value(), input = dx.value(), packed = scratch.value();
  void* convert[] = {&packed, &input};
  void* mmvq[] = {&out, &weights, &packed, &rows, &cols};
  void* fp[] = {&out, &weights, &input, &rows, &cols};
  auto launch = [&](CuFunction fn, void** args) {
    bool packing = fn == pack.value();
    return drv.launch_kernel(fn, packing ? cols / 32 : (rows + 7) / 8, 1, 1,
                             packing ? 32 : 256, 1, 1, 0, cuda.stream(), args);
  };
  ASSERT_TRUE(launch(pack.value(), convert));
  ASSERT_TRUE(cuda.synchronize());
  std::vector<double> times[6];
  for (int r = 0; r < 13; ++r) {
    for (int j = 0; j < 6; ++j) {
      int mode = (r + j) % 6;
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 90; ++i) {
        if (mode == 0 || mode == 3 || (mode == 4 && i % 3 == 0))
          ASSERT_TRUE(launch(pack.value(), convert));
        if (mode == 1) ASSERT_TRUE(launch(old.value(), fp));
        if (mode == 2) ASSERT_TRUE(launch(exact.value(), fp));
        if (mode >= 3) ASSERT_TRUE(launch(dot.value(), mmvq));
      }
      ASSERT_TRUE(cuda.synchronize());
      auto elapsed = std::chrono::steady_clock::now() - start;
      if (r) times[mode].push_back(std::chrono::duration<double, std::micro>(elapsed).count() / 90);
    }
  }
  std::cout << rows << "x" << cols << " Q4_K us pack old unrolled pack+dot shared3 dot";
  for (auto& t : times) {
    std::sort(t.begin(), t.end());
    std::cout << " " << (t[5] + t[6]) / 2;
  }
  std::cout << "\n";
  for (auto ptr : {input, weights, out, packed}) ASSERT_TRUE(cuda.free_device(ptr));
  ASSERT_TRUE(drv.unload_module(mod.value()));
  ASSERT_TRUE(drv.unload_module(legacy.value()));
}

TEST(CudaBackendTest, DISABLED_ProjectionProfile) {
  auto device = CudaBackend::create();
  ASSERT_TRUE(device) << device.status().to_string();
  auto& drv = CudaDriver::instance();
  auto mod = drv.load_ptx(projection_ptx().c_str());
  ASSERT_TRUE(mod);
  auto tile = drv.get_function(mod.value(), "proj_12_32");
  ASSERT_TRUE(tile);
  for (auto [rows, cols] : {std::pair{1024u, 2048u}, {2048u, 2048u}, {6144u, 2048u},
                            {2048u, 6144u}, {4096u, 4096u}}) {
    profile_decode(*device.value(), rows, cols);
    check_projection(*device.value(), 12, rows, cols, 32, true, false, tile.value());
    check_projection(*device.value(), 12, rows, cols, 32, true);
  }
  ASSERT_TRUE(drv.unload_module(mod.value()));
}

TEST(CudaBackendTest, DISABLED_ProjectionTiming) {
  auto device = CudaBackend::create();
  ASSERT_TRUE(device) << device.status().to_string();
  std::cout << device.value()->device_info().name << "\n";
  for (uint32_t t : {2u, 12u, 14u})
    for (uint32_t b : {1u, 32u, 64u}) check_projection(*device.value(), t, 4096, 4096, b, true);
}
}  // namespace
