#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "aether/scheduler/schedulers.hpp"

namespace {

TEST(SchedulerTest, TraceSuiteRunsAndPredictiveOutperformsStaticAndLru) {
  aether::SchedulerConfig cfg;
  cfg.num_layers = 12;
  cfg.experts_per_layer = 64;
  cfg.vram_expert_capacity = 48;
  cfg.ram_expert_capacity = 128;
  cfg.prefetch_top_m = 4;

  const auto results = aether::run_scheduler_trace_suite(cfg);
  ASSERT_EQ(results.size(), 5u);

  const auto find_by = [&](const std::string& name) {
    for (const auto& r : results) {
      if (r.name == name) return r;
    }
    return aether::TraceBenchmarkResult{};
  };

  const auto stat_r = find_by("Static");
  const auto lru_r = find_by("LRU");
  const auto pred_r = find_by("PredictiveCoAct");

  EXPECT_GT(lru_r.vram_hit_rate, stat_r.vram_hit_rate);
  EXPECT_GE(pred_r.vram_hit_rate, lru_r.vram_hit_rate);
  EXPECT_LT(pred_r.telemetry.nvme_misses, stat_r.telemetry.nvme_misses);
}

TEST(SchedulerTest, LruEvictsLeastRecentlyUsedExpert) {
  aether::SchedulerConfig cfg;
  cfg.num_layers = 1;
  cfg.experts_per_layer = 8;
  cfg.vram_expert_capacity = 2;
  cfg.ram_expert_capacity = 2;

  aether::LruExpertScheduler lru(cfg);
  ASSERT_TRUE(lru.observe_routing(std::vector<aether::ExpertAccessRecord>{{0, 0, 0.5f}}).is_ok());
  ASSERT_TRUE(lru.observe_routing(std::vector<aether::ExpertAccessRecord>{{0, 1, 0.5f}}).is_ok());
  // Touch 0 again so 1 becomes LRU
  ASSERT_TRUE(lru.observe_routing(std::vector<aether::ExpertAccessRecord>{{0, 0, 0.5f}}).is_ok());
  ASSERT_TRUE(lru.observe_routing(std::vector<aether::ExpertAccessRecord>{{0, 2, 0.5f}}).is_ok());

  EXPECT_EQ(lru.resolve_expert_tier(0, 0), aether::MemoryTier::GpuVram);
  EXPECT_EQ(lru.resolve_expert_tier(0, 2), aether::MemoryTier::GpuVram);
  EXPECT_EQ(lru.resolve_expert_tier(0, 1), aether::MemoryTier::SystemRam);
}

}  // namespace
