#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/quant/formats.hpp"
#include "aether/quant/trellis.hpp"
#include "test_utils.hpp"

namespace {
using namespace aether;
using Format = CudaBackend::TwoBit;

TEST(TwoBitLayout, PackedBlocks) {
  float input[256]{};
  std::byte block[72]{};
  EXPECT_FALSE(pack_fwht256({}, block));
  EXPECT_FALSE(pack_fwht256(input, std::span(block).first(71)));
  unsigned states = 0;
  std::mt19937 rng(90);
  for (int j = 0; j < 64; ++j) {
    for (float& v : input) v = float(int(rng() % 257) - 128);
    auto ref = trellis_quantize_2bit(input);
    ASSERT_TRUE(ref);
    ASSERT_TRUE(pack_fwht256(input, block));
    const auto& q = ref.value();
    states |= 1u << q.initial_state;
    for (int i = 0; i < 4; ++i)
      EXPECT_EQ(block[i], std::byte(std::bit_cast<uint32_t>(q.scale) >> (8*i)));
    EXPECT_EQ(block[4], std::byte(q.initial_state));
    for (int i = 5; i < 8; ++i) EXPECT_EQ(block[i], std::byte{});
    for (int i = 0; i < 256; ++i)
      EXPECT_EQ((int(block[8+i/4]) >> (2*(i%4))) & 3, q.path_bits[i]);
  }
  EXPECT_EQ(states, 15u);
  std::byte aq[12]{};
  aq[1] = std::byte{0x3c};  // 1
  aq[3] = std::byte{0xbc};  // -1
  aq[4] = std::byte{0xe4};
  float decoded[32];
  ASSERT_TRUE(dequantize_row(QuantFormat::AQ2_0, aq, decoded));
  for (int i = 0; i < 4; ++i) EXPECT_EQ(decoded[i], i-1);
}

TEST(TwoBitLayout, RejectsIncorrectModelShapesAndSizes) {
  for (auto fmt : {Format::AQ2_0, Format::FWHT256}) {
    const size_t bytes = fmt == Format::AQ2_0 ? 768 : 2304;
    auto check = [&](TwoBitBuffers view) {
      return CudaBackend::validate_two_bit_weights(fmt, 32, 64, view);
    };
    EXPECT_TRUE(check({32, 64, bytes}));
    EXPECT_FALSE(check({16, 64, bytes / 2}));
    EXPECT_FALSE(check({32, 64, bytes / 2}));
    EXPECT_FALSE(check({32, 64, bytes + 1}));
    EXPECT_FALSE(check({32, 64, 0}));
    EXPECT_FALSE(check({INT64_MAX, 64, bytes}));
    EXPECT_FALSE(check({32, INT64_MAX, bytes}));
    EXPECT_FALSE(check({0, 64, bytes}));
    EXPECT_FALSE(check(fmt == Format::AQ2_0 ? TwoBitBuffers{64, 32, bytes}
                                            : TwoBitBuffers{32, 32, bytes}));
    EXPECT_FALSE(CudaBackend::validate_two_bit_weights(
        fmt, INT64_MAX, 64, {INT64_MAX, 64, bytes}));
  }
}

struct Resources {
  CudaDriver& drv = CudaDriver::instance();
  CuDevicePtr w{}, y{}, x{};
  CuEvent begin{}, end{};
  ~Resources() {
    if (begin) EXPECT_TRUE(drv.destroy_event(begin));
    if (end) EXPECT_TRUE(drv.destroy_event(end));
    for (auto ptr : {w,y,x}) if (ptr) EXPECT_TRUE(drv.mem_free(ptr));
  }
};

void run(CudaBackend& gpu, Format fmt, int rows, int cols, bool bench) {
  const bool fw = fmt == Format::FWHT256;
  const int width = fw ? 256 : 32, bytes = fw ? 72 : 12;
  const int blocks = (cols + width - 1) / width;
  std::vector<std::byte> packed(rows * blocks * bytes);
  std::vector<float> ref(rows * cols), dot(rows), x(blocks * width);
  std::mt19937 rng(401);
  auto sample = [&] { return float(int(rng() % 2049)-1024) / 1024; };
  std::generate_n(x.begin(), cols, sample);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < blocks; ++b) {
      int count = std::min(width, cols - b * width);
      float input[256]{}, aq[32]{};
      for (int i = 0; i < count; ++i)
        input[i] = r == 0 ? 0.f : r == 1 ? -1.f : r == 2 ? (i%2 ? 8.f : -8.f) : sample();
      auto dst = std::span(packed).subspan((r*blocks+b)*bytes, bytes);
      auto out = ref.data() + r*cols + b*width;
      if (fw) {
        ASSERT_TRUE(pack_fwht256(std::span(input).first(count), dst));
        auto q = trellis_quantize_2bit(input);
        ASSERT_TRUE(q);
        std::copy_n(q.value().reconstructed.begin(), count, out);
      } else {
        ASSERT_TRUE(quantize_row(QuantFormat::AQ2_0, std::span(input).first(32), dst));
        ASSERT_TRUE(dequantize_row(QuantFormat::AQ2_0, dst, aq));
        std::copy_n(aq, count, out);
      }
    }
  }
  if (fw) {
    CpuBackend cpu(1);
    TensorView view{reinterpret_cast<const std::byte*>(ref.data()), ref.size()*4, {rows,cols}};
    ASSERT_TRUE(cpu.matvec(dot, view, std::span(x).first(cols)));
  } else {
    ASSERT_TRUE(matvec_quantized_cpu(dot, packed, QuantFormat::AQ2_0, rows, blocks*width, x));
  }
  Resources res;
  auto& d = res.drv;
  const size_t wb = packed.size(), yb = ref.size()*4, xb = cols*4;
  for (auto [ptr, size] : {std::pair{&res.w,wb}, {&res.y,yb+8}, {&res.x,xb}}) {
    auto alloc = d.mem_alloc(size);
    ASSERT_TRUE(alloc);
    *ptr = alloc.value();
  }
  ASSERT_TRUE(d.memcpy_htod(res.w, packed.data(), wb));
  ASSERT_TRUE(d.memcpy_htod(res.x, x.data(), xb));
  auto y = res.y+4;
  EXPECT_FALSE(gpu.launch_two_bit(fmt, rows, cols, res.w, wb-1, y, yb));
  EXPECT_FALSE(gpu.launch_two_bit(fmt, rows, cols, res.w, wb, y, yb-1));
  EXPECT_FALSE(gpu.launch_two_bit(fmt, rows, cols, res.w, wb, y, yb, res.x, xb-1));
  EXPECT_FALSE(gpu.launch_two_bit(fmt, rows, cols, res.w+1, wb, y, yb));
  EXPECT_FALSE(gpu.launch_two_bit(fmt, rows, cols, res.w, wb, res.w, yb));
  EXPECT_FALSE(gpu.launch_two_bit(fmt, rows, 0, res.w, wb, y, yb));
  EXPECT_FALSE(gpu.launch_two_bit(Format(42), rows, cols, res.w, wb, y, yb));
  for (bool mv : {false,true}) {
    const auto& expected = mv ? dot : ref;
    auto launch = [&] {
      return gpu.launch_two_bit(fmt, rows, cols, res.w, wb, y, expected.size()*4,
                                mv ? res.x : 0, mv ? xb : 0);
    };
    std::vector<float> got(expected.size()+2, -12345.f);
    ASSERT_TRUE(d.memcpy_htod(res.y, got.data(), got.size()*4));
    // Pageable uploads on the default stream can outlive the host call.
    ASSERT_TRUE(d.stream_synchronize(nullptr));
    ASSERT_TRUE(launch());
    ASSERT_TRUE(d.stream_synchronize(gpu.stream()));
    ASSERT_TRUE(d.memcpy_dtoh(got.data(), res.y, got.size()*4));
    ASSERT_EQ(got.front(), -12345.f);
    ASSERT_EQ(got.back(), -12345.f);
    double mae=0, aa=0, bb=0, ab=0, worst=0;
    for (size_t i=0; i<expected.size(); ++i) {
      double a=expected[i], b=got[i+1];
      mae+=std::abs(a-b);
      worst=std::max(worst,std::abs(a-b));
      aa+=a*a; bb+=b*b; ab+=a*b;
    }
    mae /= expected.size();
    double cos = aa && bb ? ab/std::sqrt(aa*bb) : double(aa==bb);
    std::cout << std::setprecision(16) << (fw?"FWHT256":"AQ2_0") << " " << rows << "x" << cols
              << (mv?" GEMV":" dequant") << " MAE=" << mae << " cosine=" << cos << " max=" << worst;
    EXPECT_LE(mae, mv ? 0.0002 : 1e-6);
    EXPECT_LE(worst, mv ? 0.005 : 1e-5);
    EXPECT_GT(cos, .999999);
    if (mv && cols == 4096 && !bench) {
      auto pair = d.mem_alloc(2*xb);
      ASSERT_TRUE(pair);
      Resources extra;
      extra.x = pair.value();
      ASSERT_TRUE(d.memcpy_htod(extra.x, x.data(), xb));
      ASSERT_TRUE(d.memcpy_htod(extra.x+xb, x.data(), xb));
      ASSERT_TRUE(d.stream_synchronize(nullptr));
      ASSERT_TRUE(gpu.launch_projection(y, res.w, DType::U8,
                  fw ? QuantFormat::None : QuantFormat::AQ2_0,
                  fw ? CudaBackend::kFwht256 : 0, fw, extra.x, 2, rows, cols,
                  {rows, cols, wb, yb, 2*xb}));
      ASSERT_TRUE(d.stream_synchronize(gpu.stream()));
      std::vector<float> both(rows*2);
      ASSERT_TRUE(d.memcpy_dtoh(both.data(), y, both.size()*4));
      for (int i=0; i<rows*2; ++i) EXPECT_NEAR(both[i], dot[i%rows], 0.005);
    }
    if (bench && mv) {
      auto start = d.create_event(true);
      ASSERT_TRUE(start);
      res.begin = start.value();
      auto stop = d.create_event(true);
      ASSERT_TRUE(stop);
      res.end = stop.value();
      for (int i=0; i<20; ++i) ASSERT_TRUE(launch());
      ASSERT_TRUE(d.stream_synchronize(gpu.stream()));
      ASSERT_TRUE(d.event_record(res.begin,gpu.stream()));
      constexpr int reps = 200;
      for (int i=0; i<reps; ++i) ASSERT_TRUE(launch());
      ASSERT_TRUE(d.event_record(res.end,gpu.stream()));
      ASSERT_TRUE(d.event_synchronize(res.end));
      auto elapsed = d.elapsed_ms(res.begin,res.end);
      ASSERT_TRUE(elapsed);
      double us = elapsed.value()*1000.0/reps;
      ASSERT_GT(us,0);
      auto total = wb+xb+rows*4;
      std::cout << " us=" << us << " bytes=" << total << " GB/s=" << total/us/1000
                << " GFLOP/s=" << 2.0*rows*cols/us/1000;
    }
    std::cout << std::endl;
  }
}

TEST(CudaTwoBit, RejectsBeforeFirstEnqueue) {
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto device = CudaBackend::create();
  ASSERT_TRUE(device);
  auto& gpu = *device.value();
  for (auto fmt : {Format::AQ2_0, Format::FWHT256}) {
    const bool fw = fmt == Format::FWHT256;
    const auto type = fw ? CudaBackend::kFwht256 : 0u;
    const auto quant = fw ? QuantFormat::None : QuantFormat::AQ2_0;
    const size_t bytes = fw ? 2304 : 768;
    Resources res;
    auto& d = res.drv;
    constexpr size_t batch = 9, yb = batch*32*4, xb = batch*64*4;
    for (auto [ptr, size] : {std::pair{&res.w,bytes}, {&res.y,yb}, {&res.x,xb}}) {
      auto alloc = d.mem_alloc(size);
      ASSERT_TRUE(alloc);
      *ptr = alloc.value();
    }
    std::vector<float> sentinel(batch*32, 123.f), got(sentinel.size());
    std::vector<std::byte> zero(bytes);
    ASSERT_TRUE(d.memcpy_htod(res.w, zero.data(), bytes));
    std::vector<float> input(batch*64, 1.f);
    ASSERT_TRUE(d.memcpy_htod(res.x, input.data(), xb));
    ASSERT_TRUE(d.memcpy_htod(res.y, sentinel.data(), yb));
    ASSERT_TRUE(d.stream_synchronize(nullptr));
    auto project = [&](TwoBitBuffers view, uint32_t n = 9) {
      return gpu.launch_projection(res.y, res.w, DType::U8, quant, type, fw, res.x,
                                   n, 32, 64, view);
    };
    auto small = [&](TwoBitBuffers view) {
      return gpu.launch_gemm_b8(res.y, res.w, DType::U8, quant, type, fw, res.x,
                                1, 32, 64, view);
    };
    const TwoBitBuffers good{32, 64, bytes, yb, xb};
    const TwoBitBuffers wrong = fw ? TwoBitBuffers{32, 32, bytes, yb, xb}
                                   : TwoBitBuffers{64, 32, bytes, yb, xb};
    for (auto view : {TwoBitBuffers{}, TwoBitBuffers{16, 64, bytes/2, yb, xb},
                      TwoBitBuffers{32, 64, bytes/2, yb, xb}, wrong}) {
      EXPECT_FALSE(project(view));
      EXPECT_FALSE(small(view));
      if (fw) EXPECT_FALSE(gpu.launch_matvec_gguf(res.y, res.w, type, res.x, 32, 64, view));
    }
    EXPECT_FALSE(project({32, 64, bytes, yb-1, xb}));
    EXPECT_FALSE(project({32, 64, bytes, yb, xb-1}));
    EXPECT_FALSE(project(good, UINT32_MAX));
    EXPECT_FALSE(small({32, 64, bytes, 127, xb}));
    EXPECT_FALSE(small({32, 64, bytes, yb, 255}));
    EXPECT_FALSE(gpu.launch_projection(UINT64_MAX-3, res.w, DType::U8, quant, type, fw,
                                       res.x, batch, 32, 64, good));
    EXPECT_FALSE(gpu.launch_projection(res.x+256, res.w, DType::U8, quant, type, fw,
                                       res.x, batch, 32, 64, good));
    ASSERT_TRUE(d.stream_synchronize(gpu.stream()));
    ASSERT_TRUE(d.memcpy_dtoh(got.data(), res.y, yb));
    EXPECT_EQ(got, sentinel);
    if (fw) ASSERT_TRUE(gpu.launch_matvec_gguf(res.y, res.w, type, res.x, 32, 64, good));
    ASSERT_TRUE(small(good));
    ASSERT_TRUE(project(good));
    ASSERT_TRUE(d.stream_synchronize(gpu.stream()));
    ASSERT_TRUE(d.memcpy_dtoh(got.data(), res.y, yb));
    EXPECT_EQ(got, std::vector<float>(got.size(), 0.f));
  }
}

TEST(CudaTwoBit, PackedParity) {
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto device = CudaBackend::create();
  ASSERT_TRUE(device) << device.status().to_string();
  for (auto fmt : {Format::AQ2_0, Format::FWHT256}) {
    for (int n : {1,31,32,33,255,256,257,777,4096})
      ASSERT_NO_FATAL_FAILURE(run(*device.value(),fmt,11,n,false));
    if (std::getenv("AETHER_TWO_BIT_BENCH")) {
      ASSERT_NO_FATAL_FAILURE(run(*device.value(),fmt,4096,4096,true));
      ASSERT_NO_FATAL_FAILURE(run(*device.value(),fmt,2048,8192,true));
    }
  }
}
}  // namespace
