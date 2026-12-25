#pragma once

#include <gtest/gtest.h>
#include "aether/runtime/engine.hpp"

namespace {
class TraceLogits final : public aether::TokenConstraint {
 public:
  mutable std::vector<float> values;
  bool is_complete() const override { return false; }
  aether::Status accept_token(int32_t) override { return aether::Status::ok(); }
  void mask_logits(std::span<float> row, std::span<const int32_t>) const override {
    values.insert(values.end(), row.begin(), row.end());
  }
};

void check_hybrid_cache(aether::InferenceEngine& engine, int n = 9, int suffix = 3) {
  auto trace = [&](std::vector<int32_t> ids, int hits) {
    TraceLogits log;
    auto result = engine.generate(ids, 3, {}, nullptr, nullptr, &log);
    EXPECT_TRUE(result.is_ok());
    if (result) EXPECT_EQ(result.value().prefix_cache_hit_tokens, hits);
    EXPECT_EQ(log.values.size(), 3u * engine.config().vocab_size);
    return log.values;
  };
  std::vector<int32_t> prefix{2, 1, 3, 4, 2, 3, 1, 2, 4};
  prefix.resize(n);
  auto left = prefix, right = prefix;
  left.insert(left.end(), {3,4,1});
  right.insert(right.end(), {2,1,3});
  left.resize(n + suffix, 3);
  right.resize(n + suffix, 2);
  const auto cold_left = trace(left, 0);
  const auto cold_right = trace(right, 0);
  const auto cold = trace(prefix, 0);
  EXPECT_EQ(trace(prefix, n), cold);
  EXPECT_EQ(trace(left, n), cold_left);
  EXPECT_EQ(trace(right, n), cold_right);
  EXPECT_EQ(trace(left, n), cold_left);
  trace({4,2,1}, 0);
  EXPECT_EQ(trace(prefix, 0), cold);
  ASSERT_TRUE(engine.forward(prefix).is_ok());
  EXPECT_EQ(trace(prefix, 0), cold);
  std::atomic<bool> cancelled{true};
  EXPECT_FALSE(engine.generate(prefix, 1, {}, nullptr, &cancelled));
  EXPECT_EQ(trace(prefix, 0), cold);
  aether::PromptCacheOptions rolling;
  rolling.advance_checkpoint = true;
  auto advanced = engine.generate(left, 3, {}, nullptr, nullptr, nullptr, rolling);
  ASSERT_TRUE(advanced);
  EXPECT_EQ(advanced.value().prefix_cache_hit_tokens, n);
  EXPECT_EQ(trace(left, n + suffix), cold_left);
  EXPECT_EQ(trace(right, 0), cold_right);
}

}  // namespace
