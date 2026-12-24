#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "aether/core/dtype.hpp"
#include "aether/core/sha256.hpp"
#include "aether/core/tensor.hpp"
#include "aether/core/thread_pool.hpp"

namespace {

TEST(CoreDTypeTest, F16ConversionsExactAndEdgeCases) {
  EXPECT_FLOAT_EQ(aether::f16_to_f32(0x0000u), 0.0f);
  EXPECT_TRUE(std::signbit(aether::f16_to_f32(0x8000u)));
  EXPECT_FLOAT_EQ(aether::f16_to_f32(0x3C00u), 1.0f);
  EXPECT_FLOAT_EQ(aether::f16_to_f32(0xBC00u), -1.0f);
  EXPECT_TRUE(std::isinf(aether::f16_to_f32(0x7C00u)));
  EXPECT_TRUE(std::isnan(aether::f16_to_f32(0x7E00u)));

  // Smallest positive f16 subnormal = 2^-24
  EXPECT_NEAR(aether::f16_to_f32(0x0001u), std::ldexp(1.0f, -24), 1e-12f);

  const float vals[] = {0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, 0.125f, std::ldexp(1.0f, -15)};
  for (float v : vals) {
    const uint16_t h = aether::f32_to_f16(v);
    EXPECT_NEAR(aether::f16_to_f32(h), v, 1e-3f);
  }
}

TEST(CoreDTypeTest, Bf16RoundTripAndRounding) {
  EXPECT_FLOAT_EQ(aether::bf16_to_f32(0x3F80u), 1.0f);
  EXPECT_FLOAT_EQ(aether::bf16_to_f32(0xBF80u), -1.0f);
  const float vals[] = {0.0f, 1.0f, -3.5f, 1234.5f, 1e-6f};
  for (float v : vals) {
    const uint16_t b = aether::f32_to_bf16(v);
    EXPECT_NEAR(aether::bf16_to_f32(b), v, std::abs(v) * 1e-2f + 1e-7f);
  }
}

TEST(CoreDTypeTest, OverflowCheckedShapes) {
  const int64_t ok_shape[] = {4, 8};
  auto numel = aether::checked_numel(ok_shape);
  ASSERT_TRUE(numel.is_ok());
  EXPECT_EQ(numel.value(), 32u);

  const int64_t neg_shape[] = {4, -1};
  EXPECT_FALSE(aether::checked_numel(neg_shape).is_ok());

  const int64_t huge_shape[] = {1ll << 40, 1ll << 30};
  EXPECT_FALSE(aether::checked_numel(huge_shape).is_ok());
}

TEST(CoreTensorTest, ViewBoundsValidation) {
  auto t_res = aether::Tensor::from_f32({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
  ASSERT_TRUE(t_res.is_ok());
  auto view = t_res.value().as_view();
  EXPECT_TRUE(view.validate().is_ok());
  EXPECT_TRUE(view.row_bytes(0).is_ok());
  EXPECT_TRUE(view.row_bytes(1).is_ok());
  EXPECT_FALSE(view.row_bytes(2).is_ok());
  EXPECT_FALSE(view.row_bytes(-1).is_ok());
  EXPECT_FLOAT_EQ(view.at_f32(4).value(), 5.0f);
  EXPECT_FALSE(view.at_f32(6).is_ok());

  view.byte_size = 4;  // corrupt size
  EXPECT_FALSE(view.validate().is_ok());
}

TEST(CoreSha256Test, NistVectors) {
  // Empty string
  const auto d_empty = aether::Sha256::hash_bytes({});
  EXPECT_EQ(aether::Sha256::to_hex(d_empty),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

  // "abc"
  const std::byte abc[] = {std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
  const auto d_abc = aether::Sha256::hash_bytes(abc);
  EXPECT_EQ(aether::Sha256::to_hex(d_abc),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST(CoreThreadPoolTest, ParallelForCoversAllIndices) {
  aether::ThreadPool pool(4);
  std::vector<int> data(500, 0);
  pool.parallel_for(data.size(), [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) data[i] = static_cast<int>(i + 1);
  });
  for (size_t i = 0; i < data.size(); ++i) {
    EXPECT_EQ(data[i], static_cast<int>(i + 1));
  }
}

}  // namespace

namespace aether {
struct ThreadPoolTestAccess {
  static void fail_second(int& attempts, std::atomic<int>& exits) {
    ThreadPool pool(3, [&](std::function<void()> run) {
      if (++attempts == 2) throw std::runtime_error("spawn");
      return std::thread([run, &exits] {
        run();
        ++exits;
      });
    });
  }
};

TEST(ThreadPoolConstruction, JoinsBeforeRethrowing) {
  int attempts = 0;
  std::atomic<int> exits{0};
  EXPECT_THROW(ThreadPoolTestAccess::fail_second(attempts, exits), std::runtime_error);
  EXPECT_EQ(attempts, 2);
  EXPECT_EQ(exits.load(), 1);
}
}  // namespace aether

#include "aether/backend/projection_reads.hpp"
#include <chrono>

TEST(ProjectionReads, OverlapAndDrainEvenOnPartialFailure) {
  aether::ThreadPool pool(3);
  for (int fail : {-1, 0, 1, 2}) {
    std::mutex mutex;
    std::condition_variable ready;
    int entered = 0;
    int finished[3]{};
    bool timeout = false;
    const bool staged = aether::read_projections(&pool, [&](size_t i) {
      std::unique_lock lock(mutex);
      ++entered;
      ready.notify_all();
      if (!ready.wait_for(lock, std::chrono::seconds(2), [&] { return entered == 3; }))
        timeout = true;
      ++finished[i];
      return static_cast<int>(i) != fail;
    });
    EXPECT_EQ(staged, fail < 0);
    EXPECT_FALSE(timeout);
    for (int count : finished) EXPECT_EQ(count, 1);
  }
}

TEST(ProjectionReads, SerialStopsOnFailure) {
  int calls = 0;
  EXPECT_FALSE(aether::read_projections(nullptr, [&](size_t i) {
    ++calls;
    return i != 1;
  }));
  EXPECT_EQ(calls, 2);
}
