#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/quant/compiler.hpp"
#include "aether/quant/formats.hpp"
#include "aether/quant/trellis.hpp"
#include "test_utils.hpp"

namespace {

double compute_mse(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

TEST(QuantTest, AllSixBitWidthsMseMonotonicAndFusedMatvecMatchesDequant) {
  const int64_t rows = 16;
  const int64_t cols = 64;
  std::vector<float> w_vals(static_cast<size_t>(rows * cols));
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = 0.35f * std::sin(static_cast<float>(i + 1) * 0.29f);
  }
  auto w_tensor = aether::Tensor::from_f32({rows, cols}, w_vals).value();
  std::vector<float> x(static_cast<size_t>(cols));
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.13f);

  aether::CpuBackend cpu(2);
  std::vector<float> ref_out(static_cast<size_t>(rows));
  ASSERT_TRUE(cpu.matvec(ref_out, w_tensor.as_view(), x).is_ok());

  const aether::QuantFormat fmts[] = {
      aether::QuantFormat::AQ8_0, aether::QuantFormat::AQ6_0, aether::QuantFormat::AQ5_0,
      aether::QuantFormat::AQ4_0, aether::QuantFormat::AQ3_0, aether::QuantFormat::AQ2_0,
  };
  double prev_mse = 0.0;
  for (auto fmt : fmts) {
    auto q_res = aether::quantize_matrix(fmt, w_tensor.as_view());
    ASSERT_TRUE(q_res.is_ok()) << q_res.status().to_string();

    // Check dequantized matrix MSE increases monotonically as bit-width drops
    const size_t row_b = aether::quant_row_bytes(fmt, cols).value();
    std::vector<float> deq(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
      ASSERT_TRUE(aether::dequantize_row(
          fmt, std::span<const std::byte>(q_res.value().data() + r * row_b, row_b),
          std::span<float>(deq.data() + r * cols, static_cast<size_t>(cols))).is_ok());
    }
    const double mse = compute_mse(w_vals, deq);
    SCOPED_TRACE(aether::quant_format_name(fmt));
    EXPECT_GE(mse, prev_mse * 0.9) << "format=" << aether::quant_format_name(fmt)
                                   << " mse=" << mse << " prev=" << prev_mse;
    prev_mse = mse;

    // Fused matvec must match dequantized F32 matvec
    std::vector<float> fused_out(static_cast<size_t>(rows));
    ASSERT_TRUE(aether::matvec_quantized_cpu(
        fused_out, q_res.value(), fmt, rows, cols, x, nullptr, &cpu.thread_pool()).is_ok());
    auto deq_t = aether::Tensor::from_f32({rows, cols}, deq).value();
    std::vector<float> deq_out(static_cast<size_t>(rows));
    ASSERT_TRUE(cpu.matvec(deq_out, deq_t.as_view(), x).is_ok());
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
      EXPECT_NEAR(fused_out[r], deq_out[r], 1e-4f);
    }

    // Also test fused CUDA AQ8_0 and AQ4_0 kernels when RTX 5080 / CUDA is present and GPU tests are enabled
    if ((fmt == aether::QuantFormat::AQ8_0 || fmt == aether::QuantFormat::AQ4_0) &&
        !aether::testing::aether_skip_gpu_tests() &&
        aether::CudaDriver::instance().available()) {
      auto cuda = aether::CudaBackend::create(0);
      ASSERT_TRUE(cuda.is_ok());
      auto dw = cuda.value()->upload_bytes(q_res.value().data(), q_res.value().size());
      auto dx = cuda.value()->upload_bytes(x.data(), x.size() * sizeof(float));
      auto d_out = aether::CudaDriver::instance().mem_alloc(rows * sizeof(float));
      ASSERT_TRUE(dw.is_ok() && dx.is_ok() && d_out.is_ok());
      ASSERT_TRUE(cuda.value()->launch_matvec_quant(
          d_out.value(), dw.value(), fmt == aether::QuantFormat::AQ4_0, dx.value(),
          static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)).is_ok());
      ASSERT_TRUE(cuda.value()->synchronize().is_ok());
      std::vector<float> gpu_out(static_cast<size_t>(rows));
      ASSERT_TRUE(aether::CudaDriver::instance().memcpy_dtoh(
          gpu_out.data(), d_out.value(), gpu_out.size() * sizeof(float)).is_ok());
      for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
        EXPECT_NEAR(gpu_out[r], fused_out[r], 1e-3f);
      }
      cuda.value()->free_device(dw.value());
      cuda.value()->free_device(dx.value());
      cuda.value()->free_device(d_out.value());
    }
  }
}

TEST(QuantTest, OutlierPreservationReducesErrorAndQuantizedKvWorks) {
  std::vector<float> w_vals(64, 0.05f);
  for (size_t i = 0; i < 64; ++i) w_vals[i] = 0.05f * std::sin(static_cast<float>(i));
  w_vals[7] = 15.0f;   // extreme outlier!
  w_vals[42] = -12.0f; // extreme outlier!
  auto wt = aether::Tensor::from_f32({1, 64}, w_vals).value();
  std::vector<float> x(64, 1.0f);

  auto q_plain = aether::quantize_matrix(aether::QuantFormat::AQ4_0, wt.as_view()).value();
  aether::SparseOutlierOverlay ov;
  auto q_out = aether::quantize_matrix(aether::QuantFormat::AQ4_0, wt.as_view(), &ov, 3.0f).value();
  EXPECT_GE(ov.entries.size(), 2u);

  std::vector<float> ref(1), out_plain(1), out_ov(1);
  aether::CpuBackend cpu(1);
  ASSERT_TRUE(cpu.matvec(ref, wt.as_view(), x).is_ok());
  ASSERT_TRUE(aether::matvec_quantized_cpu(out_plain, q_plain, aether::QuantFormat::AQ4_0, 1, 64, x).is_ok());
  ASSERT_TRUE(aether::matvec_quantized_cpu(out_ov, q_out, aether::QuantFormat::AQ4_0, 1, 64, x, &ov).is_ok());
  EXPECT_LT(std::abs(out_ov[0] - ref[0]), std::abs(out_plain[0] - ref[0]));

  // Quantized KV cache round-trip
  aether::QuantizedKvCacheLayerState qkv(4, 2, 32, aether::QuantFormat::AQ8_0);
  std::vector<float> k(64), v(64);
  for (size_t i = 0; i < 64; ++i) { k[i] = std::sin(static_cast<float>(i)); v[i] = std::cos(static_cast<float>(i)); }
  ASSERT_TRUE(qkv.write_kv(0, k, v).is_ok());
  std::vector<float> ko, vo;
  ASSERT_TRUE(qkv.read_kv_range(1, ko, vo).is_ok());
  for (size_t i = 0; i < 64; ++i) {
    EXPECT_NEAR(ko[i], k[i], 0.02f);
    EXPECT_NEAR(vo[i], v[i], 0.02f);
  }
}

TEST(QuantTest, FwhtOrthogonalityTrellis2BitAndGgufDequant) {
  std::vector<float> v(64);
  for (size_t i = 0; i < 64; ++i) v[i] = std::sin(static_cast<float>(i + 1) * 0.41f);
  std::vector<float> h = v;
  ASSERT_TRUE(aether::fwht_inplace(h).is_ok());
  ASSERT_TRUE(aether::fwht_inplace(h).is_ok());
  for (size_t i = 0; i < 64; ++i) EXPECT_NEAR(h[i], v[i], 1e-4f);

  auto tr = aether::trellis_quantize_2bit(v, true);
  ASSERT_TRUE(tr.is_ok());
  EXPECT_LT(tr.value().mse, 0.25);

  // GGUF Q8_0 dequant check (type=8: 2B f16 scale + 32B int8)
  std::vector<std::byte> g_blk(34, std::byte{0});
  const uint16_t s = aether::f32_to_f16(0.5f);
  std::memcpy(g_blk.data(), &s, 2);
  for (int i = 0; i < 32; ++i) g_blk[2 + i] = static_cast<std::byte>(static_cast<int8_t>(i - 16));
  std::vector<float> out(32);
  ASSERT_TRUE(aether::gguf_dequantize_row(8, g_blk, out).is_ok());
  EXPECT_NEAR(out[0], -8.0f, 1e-3f);
  EXPECT_NEAR(out[16], 0.0f, 1e-3f);
}

}  // namespace
