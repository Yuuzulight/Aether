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

TEST(QuantTest, BroaderGgufDequantAndMatvecRoundTrip) {
  auto write_u16 = [](std::byte* p, uint16_t v) { std::memcpy(p, &v, 2); };
  auto write_u32 = [](std::byte* p, uint32_t v) { std::memcpy(p, &v, 4); };
  const uint16_t one_f16 = aether::f32_to_f16(1.0f);
  const uint16_t half_f16 = aether::f32_to_f16(0.5f);
  const uint16_t quarter_f16 = aether::f32_to_f16(0.25f);

  auto verify_type = [&](uint32_t ggml_type, const std::vector<std::byte>& blk, size_t n)
      -> std::vector<float> {
    std::vector<float> deq(n, 0.0f);
    EXPECT_TRUE(aether::gguf_dequantize_row(ggml_type, blk, deq).is_ok()) << "type=" << ggml_type;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = 0.05f * static_cast<float>((i % 7) - 3);
    std::vector<float> mv(1, 0.0f);
    EXPECT_TRUE(aether::matvec_gguf_cpu(mv, blk, ggml_type, 1, static_cast<int64_t>(n), x, nullptr).is_ok());
    float dot = 0.0f;
    for (size_t i = 0; i < n; ++i) dot += deq[i] * x[i];
    EXPECT_NEAR(mv[0], dot, 1e-4f) << "type=" << ggml_type;
    return deq;
  };

  // Q4_1 (type 3): 32 elems, 20 B -> d=0.5, m=1.0, byte0=0x53 -> elem0=3*0.5+1=2.5, elem16=5*0.5+1=3.5
  {
    std::vector<std::byte> blk(20, std::byte{0});
    write_u16(blk.data(), half_f16);
    write_u16(blk.data() + 2, one_f16);
    blk[4] = std::byte{0x53};
    auto deq = verify_type(3, blk, 32);
    EXPECT_NEAR(deq[0], 2.5f, 1e-3f);
    EXPECT_NEAR(deq[16], 3.5f, 1e-3f);
  }

  // Q5_0 (type 6): 32 elems, 22 B -> d=1.0, qh bit0=1 (16+3-16=3), bit16=0 (0+2-16=-14)
  {
    std::vector<std::byte> blk(22, std::byte{0});
    write_u16(blk.data(), one_f16);
    write_u32(blk.data() + 2, 0x00000001u);
    blk[6] = std::byte{0x23};
    auto deq = verify_type(6, blk, 32);
    EXPECT_NEAR(deq[0], 3.0f, 1e-3f);
    EXPECT_NEAR(deq[16], -14.0f, 1e-3f);
  }

  // Q5_1 (type 7): 32 elems, 24 B -> d=0.5, m=2.0, qh bit0=1 (16+3=19 -> 11.5), bit16=0 (2 -> 3.0)
  {
    std::vector<std::byte> blk(24, std::byte{0});
    write_u16(blk.data(), half_f16);
    write_u16(blk.data() + 2, aether::f32_to_f16(2.0f));
    write_u32(blk.data() + 4, 0x00000001u);
    blk[8] = std::byte{0x23};
    auto deq = verify_type(7, blk, 32);
    EXPECT_NEAR(deq[0], 11.5f, 1e-3f);
    EXPECT_NEAR(deq[16], 3.0f, 1e-3f);
  }

  // Q2_K (type 10): 256 elems, 84 B -> scales[0]=(min=1,sc=2)->0x12, d=1.0, dmin=0.5, qs[0]=0x03 -> q0=3
  {
    std::vector<std::byte> blk(84, std::byte{0});
    blk[0] = std::byte{0x12};
    blk[16] = std::byte{0x03};
    write_u16(blk.data() + 80, one_f16);
    write_u16(blk.data() + 82, half_f16);
    auto deq = verify_type(10, blk, 256);
    EXPECT_NEAR(deq[0], 2.0f * 3.0f - 0.5f, 1e-3f);
  }

  // Q3_K (type 11): 256 elems, 110 B -> sc[0]=35 -> lo=scales[0]&0xF=3, hi=scales[8]&3=2 -> 35-32=+3; hmask[0]=1, qs[0]=2
  {
    std::vector<std::byte> blk(110, std::byte{0});
    blk[0] = std::byte{0x01};
    blk[32] = std::byte{0x02};
    blk[96] = std::byte{0x03};
    blk[104] = std::byte{0x02};
    write_u16(blk.data() + 108, half_f16);
    auto deq = verify_type(11, blk, 256);
    EXPECT_NEAR(deq[0], 0.5f * 3.0f * 2.0f, 1e-3f);
  }

  // Q5_K (type 13): 256 elems, 176 B -> scales[0]=2, scales[4]=1, qh[0]=1 (bit0->+16), qs[0]=0x03
  {
    std::vector<std::byte> blk(176, std::byte{0});
    write_u16(blk.data(), one_f16);
    write_u16(blk.data() + 2, quarter_f16);
    blk[4] = std::byte{2};
    blk[8] = std::byte{1};
    blk[16] = std::byte{0x01};
    blk[48] = std::byte{0x03};
    auto deq = verify_type(13, blk, 256);
    EXPECT_NEAR(deq[0], 2.0f * 19.0f - 0.25f, 1e-3f);
  }

  // IQ4_NL (type 20): 32 elems, 18 B -> d=0.5, byte0=0x80 -> idx0=0 (-127 -> -63.5), idx16=8 (1 -> 0.5)
  {
    std::vector<std::byte> blk(18, std::byte{0});
    write_u16(blk.data(), half_f16);
    blk[2] = std::byte{0x80};
    auto deq = verify_type(20, blk, 32);
    EXPECT_NEAR(deq[0], -63.5f, 1e-3f);
    EXPECT_NEAR(deq[16], 0.5f, 1e-3f);
  }

  // IQ4_XS (type 23): 256 elems, 136 B -> d=0.5, scales_l[0]=0x02, scales_h=0x0002 -> ls0 = 2 | (2<<4) = 34 -> dl = 0.5*(34-32)=1
  {
    std::vector<std::byte> blk(136, std::byte{0});
    write_u16(blk.data(), half_f16);
    write_u16(blk.data() + 2, 0x0002u);
    blk[4] = std::byte{0x02};
    blk[8] = std::byte{0x80};
    auto deq = verify_type(23, blk, 256);
    EXPECT_NEAR(deq[0], -127.0f, 1e-3f);
    EXPECT_NEAR(deq[16], 1.0f, 1e-3f);
  }
}

}  // namespace
