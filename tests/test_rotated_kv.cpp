#include "aether/backend/cuda_backend.hpp"
#include "aether/model/sequence_state.hpp"
#include "aether/runtime/engine.hpp"
#include <cstdlib>
#include "aether/quant/rotated_kv.hpp"
#include "test_utils.hpp"
#include <gtest/gtest.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

namespace {
using namespace aether;
using Vec = std::vector<float>;

TEST(RotatedKV, FactoryTail) {
  ModelConfig cfg{};
  cfg.num_hidden_layers = 1;
  cfg.num_key_value_heads = 2;
  cfg.head_dim = 50;
  EXPECT_FALSE(SequenceState::create_kv(cfg, 2, QuantFormat::AQ8_0));
  auto state = SequenceState::create_kv(cfg, 2, QuantFormat::AQ4_0);
  ASSERT_TRUE(state);
  EXPECT_EQ(state.value().total_byte_size(), 2 * 2 * 2 * 2 * 18);
  auto* layer = state.value().quantized_kv_layer(0);
  ASSERT_NE(layer, nullptr);
  Vec row(100), k, v;
  row[49] = 100;
  row[50] = -0.01f;
  ASSERT_TRUE(layer->write_kv(1, row, row));
  ASSERT_TRUE(layer->read_kv_range(2, k, v));
  EXPECT_EQ(k, v);
  EXPECT_NEAR(k.at(149), 100, 0.1);
  EXPECT_NEAR(k.at(150), -0.01, 1e-5);
}

// Single impulses whose normalized FWHT peak / 7 rounds to the float
// immediately below, exactly at, and immediately above the half-way point.
std::array<float, 4> tiny_impulses() {
  constexpr float tie = 1.1801117807408446e-6f;
  return {std::nextafter(tie, 0.f), tie, std::nextafter(tie, 1.f), 0x1p-19f};
}

TEST(RotatedKV, Underflow) {
  constexpr float tie = 0x1p-25f;
  const float below = std::nextafter(tie, 0.f), above = std::nextafter(tie, 1.f);
  const float scales[] = {below, tie, above};
  EXPECT_EQ(f32_to_f16(-tie), 0x8000);
  EXPECT_EQ(f32_to_f16(-above), 0x8001);
  const unsigned codes[] = {0x88, 0x88, 0xcc, 0xee};
  for (int i = 0; i < 4; ++i) {
    Vec x(32);
    x[0] = tiny_impulses()[i];
    std::array<std::byte, 18> block{};
    ASSERT_TRUE(pack_kv4(x, 32, block));
    ASSERT_TRUE(fwht_inplace(x));
    if (i < 3) EXPECT_EQ(x[0] / 7, scales[i]);
    EXPECT_EQ(block[0], std::byte(i >= 2));
    EXPECT_EQ(block[1], std::byte{0});
    for (int j = 2; j < 18; ++j) EXPECT_EQ(block[j], std::byte(codes[i]));
  }
}

TEST(RotatedKV, Cpu) {
  for (int d : {1, 15, 31, 32, 33, 65, 128}) {
    QuantizedKvCacheLayerState cache(2, 2, d, QuantFormat::AQ4_0);
    EXPECT_EQ(cache.byte_size(), 8 * kv_head_bytes(CudaKV::AQ4, d));
    Vec k(d * 2), v(d * 2), a, b;
    k[d] = -13;
    v[d - 1] = 0.0005f;
    EXPECT_FALSE(cache.write_kv(-1, k, v));
    EXPECT_FALSE(cache.write_kv(2, k, v));
    EXPECT_FALSE(cache.write_kv(0, k, {}));
    ASSERT_TRUE(cache.write_kv(1, k, v));
    EXPECT_FALSE(cache.read_kv_range(3, a, b));
    ASSERT_TRUE(cache.read_kv_range(2, a, b));
    for (int i = 0; i < d * 2; ++i) {
      EXPECT_EQ(a[i], 0);
      EXPECT_NEAR(a[2*d + i], k[i], 0.01);
      EXPECT_NEAR(b[2*d + i], v[i], 2e-6);
    }
  }
  Vec row(32);
  std::array<std::byte, 18> block{};
  EXPECT_FALSE(pack_kv4(row, 32, std::span(block).first(17)));
  EXPECT_FALSE(unpack_kv4(block, 0, row));
  ASSERT_TRUE(pack_kv4(row, 32, block));
  EXPECT_EQ(block[0], std::byte{0});
  EXPECT_EQ(block[1], std::byte{0});
  for (int i = 2; i < 18; ++i) EXPECT_EQ(block[i], std::byte{0x88});
  row[0] = 7 * std::sqrt(32.f);
  ASSERT_TRUE(pack_kv4(row, 32, block));
  EXPECT_EQ(block[1], std::byte{0x3c});
  for (int i = 2; i < 18; ++i) EXPECT_EQ(block[i], std::byte{0xff});
}

constexpr int qh = 4, kh = 2, pre = 64, total = pre + 16;
Vec reference(const Vec& q, const Vec& k, const Vec& v, int d) {
  Vec result(q.size());
  for (int i = 0; i < total * qh; ++i) {
    double denom = 0;
    for (int t = 0; t <= i / qh; ++t) {
      int off = (t * kh + (i % qh) / (qh / kh)) * d;
      double dot = 0;
      for (int j = 0; j < d; ++j) dot += double(q[i*d+j]) * k[off+j];
      double w = std::exp(dot / std::sqrt(double(d)));
      denom += w;
      for (int j = 0; j < d; ++j) result[i*d+j] += float(w * v[off+j]);
    }
    for (int j = 0; j < d; ++j) result[i*d+j] /= float(denom);
  }
  return result;
}

double compare(const char* name, const Vec& a, const Vec& b) {
  double mae = 0, dot = 0, aa = 0, bb = 0, worst = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double x = a[i], y = b[i];
    mae += std::abs(x-y);
    worst = std::max(worst, std::abs(x-y));
    aa += x*x;
    bb += y*y;
    dot += x*y;
  }
  EXPECT_TRUE(std::isfinite(mae));
  std::cout << std::setprecision(15) << name << " mae=" << mae/a.size()
            << " cosine=" << dot/std::sqrt(aa*bb) << " max=" << worst << '\n';
  return worst;
}

void exercise(CudaBackend& gpu, int d) {
  auto& drv = CudaDriver::instance();
  std::mt19937 rng(183);
  Vec q(total*qh*d), k(total*kh*d), v(k.size());
  for (Vec* x : {&q, &k, &v})
    for (float& f : *x) f = float(int(rng() % 8193) - 4096) / 4096;
  std::fill_n(k.begin(), d, 0.f);
  if (d == 256) {
    // A 255-wide query will supply this same zero via tail padding.
    for (int i = 0; i < total * qh; ++i) q[(i + 1) * d - 1] = 0.f;
  }
  if (d == 32) {
    // Device K and V are checked byte for byte against pack_kv4 below.
    for (int i = 0; i < 4; ++i) {
      std::fill_n(k.begin() + i*d, d, 0.f);
      std::fill_n(v.begin() + i*d, d, 0.f);
      k[i*d] = v[i*d] = tiny_impulses()[i];
    }
  }
  Vec f16, q8;
  for (auto mode : {CudaKV::F16, CudaKV::AQ8, CudaKV::AQ4}) {
    if ((d % 32 || d == 32) && mode != CudaKV::AQ4) continue;
    const int cap = d == 64 ? 32768 : total;
    const size_t bytes = cap * kh * kv_head_bytes(mode, d);
    std::cout << "dim=" << d << " mode=" << int(mode) << " KV=" << 2*bytes << '\n';
    Vec output(q.size()), scores(total * qh * total);
    auto dq = gpu.upload_bytes(q.data(), q.size()*4).value();
    auto dk = gpu.upload_bytes(k.data(), k.size()*4).value();
    auto dv = gpu.upload_bytes(v.data(), v.size()*4).value();
    auto out = gpu.upload_bytes(output.data(), output.size()*4).value();
    auto ds = gpu.upload_bytes(scores.data(), scores.size()*4).value();
    std::vector<std::byte> raw(bytes + 16, std::byte{0x55});
    ASSERT_TRUE(gpu.synchronize());
    auto before = drv.mem_info().value();
    auto kc = gpu.upload_bytes(raw.data(), raw.size()).value();
    auto vc = gpu.upload_bytes(raw.data(), raw.size()).value();
    ASSERT_TRUE(gpu.synchronize());
    auto after = drv.mem_info().value();
    std::cout << "free_before=" << before.first << " free_after=" << after.first
              << " total=" << after.second << '\n';
    auto step = [&](int t, int n) {
      size_t src = t*kh*d*4, dst = t*qh*d*4;
      ASSERT_TRUE(gpu.launch_kv_store_batch(kc, dk+src, t, n, kh*d, mode, 0, d));
      ASSERT_TRUE(gpu.launch_kv_store_batch(vc, dv+src, t, n, kh*d, mode, 0, d));
      ASSERT_TRUE(gpu.launch_gqa_prefill(out+dst, dq+dst, kc, vc, ds, total, t, n,
                                         qh, kh, d, 1/std::sqrt(float(d)), mode));
    };
    using Clock = std::chrono::steady_clock;
    double pf = 0, dec = 0;
    const int reps = d == 64 ? 30 : 1;
    for (int r = 0; r <= reps; ++r) {
      auto start = Clock::now();
      step(0, pre);
      ASSERT_TRUE(gpu.synchronize());
      auto mid = Clock::now();
      for (int t = pre; t < total; ++t) step(t, 1);
      ASSERT_TRUE(gpu.synchronize());
      auto end = Clock::now();
      if (r) {
        pf += std::chrono::duration<double>(mid-start).count();
        dec += std::chrono::duration<double>(end-mid).count();
      }
    }
    std::cout << std::setprecision(12) << "prefill=" << reps*pre/pf
              << " decode=" << reps*(total-pre)/dec << '\n';
    ASSERT_TRUE(drv.memcpy_dtoh(output.data(), out, output.size()*4));
    Vec a = k, b = v;
    if (mode == CudaKV::AQ4) {
      if (d == 256) {
        // Force generic attention on identical packed blocks and scale.
        // The padded lane participates in the transform but is not stored.
        Vec narrow(total * qh * (d - 1));
        for (int i = 0; i < total * qh; ++i)
          std::copy_n(q.data() + i*d, d - 1, narrow.data() + i*(d - 1));
        ASSERT_TRUE(drv.memcpy_htod(dq, narrow.data(), narrow.size()*sizeof(float)));
        // A pageable host copy can return after staging. The backend's
        // nonblocking stream does not wait for the default stream copy.
        ASSERT_TRUE(drv.ctx_synchronize());
        ASSERT_TRUE(gpu.launch_gqa_prefill(out, dq, kc, vc, ds, total, 0, total,
                                           qh, kh, d - 1, 1/std::sqrt(float(d)), mode));
        ASSERT_TRUE(gpu.synchronize());
        ASSERT_TRUE(drv.memcpy_dtoh(narrow.data(), out, narrow.size()*sizeof(float)));
        for (int i = 0; i < total * qh; ++i)
          ASSERT_EQ(0, std::memcmp(output.data() + i*d, narrow.data() + i*(d - 1),
                                   (d - 1)*sizeof(float))) << "query head " << i;
      }
      EXPECT_FALSE(gpu.launch_kv_store_batch(kc, dk, 0, 1, kh*d, mode, 0, 0));
      EXPECT_FALSE(gpu.launch_gqa_prefill(out, dq, kc, vc, ds, total, total, 1, qh, kh, d, 1, mode));
      for (auto ptr : {kc, vc}) {
        ASSERT_TRUE(drv.memcpy_dtoh(raw.data(), ptr, raw.size()));
        auto& x = ptr == kc ? a : b;
        std::vector<std::byte> expected(total * kh * aq4_kv_bytes(d));
        ASSERT_TRUE(pack_kv4(x, d, expected));
        ASSERT_TRUE(std::equal(expected.begin(), expected.end(), raw.begin()));
        EXPECT_TRUE(std::all_of(raw.begin()+expected.size(), raw.end(),
                                [](auto c){ return c == std::byte{0x55}; }));
        ASSERT_TRUE(unpack_kv4(expected, d, x));
      }
      if (!f16.empty()) {
        EXPECT_LT(compare("AQ4-F16", output, f16), 0.2);
        compare("AQ4-AQ8", output, q8);
      }
    } else if (mode == CudaKV::F16) {
      for (Vec* x : {&a, &b})
        for (float& f : *x) f = f16_to_f32(f32_to_f16(f));
      f16 = output;
    } else {
      // Check the existing AQ8 attention reader against its actual signed bytes.
      for (auto ptr : {kc, vc}) {
        ASSERT_TRUE(drv.memcpy_dtoh(raw.data(), ptr, raw.size()));
        auto& x = ptr == kc ? a : b;
        for (size_t i = 0; i < x.size(); i += 32) {
          const auto* block = raw.data() + (i / 32) * 34;
          uint16_t bits;
          std::memcpy(&bits, block, 2);
          for (int j = 0; j < 32; ++j)
            x[i+j] = f16_to_f32(bits) * std::to_integer<int8_t>(block[2+j]);
        }
      }
      q8 = output;
      EXPECT_LT(compare("AQ8-F16", output, f16), 0.01);
    }
    EXPECT_LT(compare("device-CPU", output, reference(q, a, b, d)), 1e-5);
    for (auto ptr : {dq, dk, dv, out, ds, kc, vc}) EXPECT_TRUE(gpu.free_device(ptr));
  }
}

TEST(RotatedKV, Device) {
  if (aether::testing::aether_skip_gpu_tests() || !CudaDriver::instance().available()) GTEST_SKIP();
  auto gpu = CudaBackend::create();
  ASSERT_TRUE(gpu) << gpu.status().message;
  for (int d : {1, 31, 32, 33, 50, 64, 97, 129, 256}) {
    exercise(*gpu.value(), d);
    ASSERT_FALSE(HasFatalFailure());
  }
}
}  // namespace

namespace {
TEST(RotatedKV, EngineBenchmark) {
  const char* model = std::getenv("AETHER_KV_BENCH_GGUF");
  if (!model || !*model || aether::testing::aether_skip_gpu_tests()) GTEST_SKIP();
  ASSERT_TRUE(CudaDriver::instance().available());
  constexpr int context = 64, reps = 3, outputs = 9;
  std::vector<int32_t> prompt;
  for (int i = 0; i < 32; ++i) prompt.push_back(1000 + i);
  Vec f16, q8;
  for (const auto mode : {CudaKV::F16, CudaKV::AQ8, CudaKV::AQ4}) {
    EngineOptions opts;
    opts.device = DeviceSelection::Cuda;
    opts.num_threads = 2;
    opts.context_limit = context;
    opts.enable_prefix_cache = false;
    opts.cuda_f16_kv = mode == CudaKV::F16;
    if (mode == CudaKV::AQ8) opts.kv_quant = QuantFormat::AQ8_0;
    if (mode == CudaKV::AQ4) opts.kv_quant = QuantFormat::AQ4_0;
    auto loaded = InferenceEngine::load(model, opts);
    ASSERT_TRUE(loaded) << loaded.status().message;
    auto& engine = *loaded.value();
    const auto& cfg = engine.config();
    ASSERT_EQ(cfg.model_type, "qwen3");
    ASSERT_EQ(cfg.head_dim % 32, 0);
    const uint64_t block = mode == CudaKV::F16 ? 64 : mode == CudaKV::AQ8 ? 34 : 18;
    ASSERT_EQ(engine.cuda_kv_bytes(), 2 * block * context * cfg.num_hidden_layers *
              cfg.num_key_value_heads * (cfg.head_dim / 32));
    std::cout << std::setprecision(15) << "mode=" << int(mode) << " bytes=" << engine.cuda_kv_bytes()
              << " layers=" << cfg.num_hidden_layers << " kv_heads=" << cfg.num_key_value_heads
              << " hd=" << cfg.head_dim << " vocab=" << cfg.vocab_size << std::endl;
    Vec logits;
    for (int n : {8, 16, 32}) {
      auto result = engine.forward(std::span(prompt).first(n));
      ASSERT_TRUE(result) << result.status().message;
      ASSERT_EQ(result.value().size(), cfg.vocab_size);
      logits.insert(logits.end(), result.value().begin(), result.value().end());
    }
    if (mode == CudaKV::F16) f16 = logits;
    if (mode == CudaKV::AQ8) {
      q8 = logits;
      compare("AQ8-F16 logits", q8, f16);
    }
    if (mode == CudaKV::AQ4) {
      compare("AQ4-F16 logits", logits, f16);
      compare("AQ4-AQ8 logits", logits, q8);
    }
    double pf = 0, dec = 0;
    for (int i = 0; i <= reps; ++i) {
      auto gen = engine.generate(prompt, outputs);
      ASSERT_TRUE(gen) << gen.status().message;
      const auto& r = gen.value();
      ASSERT_EQ(r.prefix_cache_hit_tokens, 0);
      ASSERT_EQ(r.generated_tokens.size(), outputs);
      ASSERT_GT(r.prefill_ms, 0);
      ASSERT_GT(r.decode_ms, 0);
      std::cout << r.device_name << " rep=" << i << " prefill_ms=" << r.prefill_ms
                << " decode_ms=" << r.decode_ms << " tokens=";
      for (auto id : r.generated_tokens) std::cout << " " << id;
      std::cout << std::endl;
      if (i) {
        pf += r.prefill_ms;
        dec += r.decode_ms;
      }
    }
    std::cout << "prefill_tps=" << reps * prompt.size() * 1000 / pf
              << " decode_steps_per_s=" << reps * (outputs - 1) * 1000 / dec
              << " emitted_per_s=" << reps * outputs * 1000 / dec << std::endl;
  }
}
}  // namespace
