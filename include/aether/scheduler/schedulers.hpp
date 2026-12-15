#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "aether/scheduler/expert_scheduler.hpp"

namespace aether {

struct SchedulerConfig {
  int32_t num_layers = 40;
  int32_t experts_per_layer = 256;
  size_t vram_expert_capacity = 256;
  size_t ram_expert_capacity = 1024;
  uint64_t expert_bytes = 2ull * 1024ull * 1024ull;  // ~2 MiB per quantized MoE expert
  size_t prefetch_top_m = 4;
  uint64_t decay_period = 512;
};

struct ExpertKey {
  int32_t layer = 0;
  int32_t expert = 0;
  bool operator==(const ExpertKey& o) const { return layer == o.layer && expert == o.expert; }
};

struct ExpertKeyHash {
  size_t operator()(const ExpertKey& k) const {
    return (static_cast<size_t>(k.layer) << 32) ^ static_cast<size_t>(k.expert);
  }
};

// Base tier-tracking helper shared across LRU, LFU, Cost-Aware, and Predictive schedulers.
class TieredExpertSchedulerBase : public ExpertScheduler {
 public:
  explicit TieredExpertSchedulerBase(SchedulerConfig cfg);

  Status observe_routing(std::span<const ExpertAccessRecord> routed) override;
  Status prefetch_hint(int32_t layer_index, std::span<const int32_t> candidate_experts) override;
  MemoryTier resolve_expert_tier(int32_t layer_index, int32_t expert_id) const override;
  SchedulerTelemetry telemetry() const override { return telemetry_; }

 protected:
  struct SlotInfo {
    MemoryTier tier = MemoryTier::NvmeStorage;
    double freq = 0.0;
    uint64_t last_step = 0;
    std::list<ExpertKey>::iterator lru_it;
    bool in_lru = false;
  };

  virtual ExpertKey select_vram_victim() = 0;
  virtual ExpertKey select_ram_victim() = 0;
  virtual void on_access(const ExpertKey& key, SlotInfo& slot, bool was_hit) = 0;
  virtual void after_observe(int32_t, std::span<const ExpertAccessRecord>) {}

  Status promote_to_vram(const ExpertKey& key, bool is_prefetch);
  Status promote_to_ram(const ExpertKey& key, bool is_prefetch);

  SchedulerConfig cfg_;
  SchedulerTelemetry telemetry_{};
  uint64_t step_ = 0;
  std::unordered_map<ExpertKey, SlotInfo, ExpertKeyHash> table_;
  std::list<ExpertKey> vram_order_;
  std::list<ExpertKey> ram_order_;
};

class StaticLayerPlacementScheduler final : public ExpertScheduler {
 public:
  explicit StaticLayerPlacementScheduler(SchedulerConfig cfg);

  ExpertResidencyPolicy policy() const override { return ExpertResidencyPolicy::StaticLayerPlacement; }
  Status observe_routing(std::span<const ExpertAccessRecord> routed) override;
  Status prefetch_hint(int32_t layer_index, std::span<const int32_t> candidate_experts) override;
  MemoryTier resolve_expert_tier(int32_t layer_index, int32_t expert_id) const override;
  SchedulerTelemetry telemetry() const override { return telemetry_; }

 private:
  SchedulerConfig cfg_;
  SchedulerTelemetry telemetry_{};
};

class LruExpertScheduler final : public TieredExpertSchedulerBase {
 public:
  using TieredExpertSchedulerBase::TieredExpertSchedulerBase;
  ExpertResidencyPolicy policy() const override { return ExpertResidencyPolicy::Lru; }

 protected:
  ExpertKey select_vram_victim() override;
  ExpertKey select_ram_victim() override;
  void on_access(const ExpertKey& key, SlotInfo& slot, bool was_hit) override;
};

class LfuExpertScheduler final : public TieredExpertSchedulerBase {
 public:
  using TieredExpertSchedulerBase::TieredExpertSchedulerBase;
  ExpertResidencyPolicy policy() const override { return ExpertResidencyPolicy::Lfu; }

 protected:
  ExpertKey select_vram_victim() override;
  ExpertKey select_ram_victim() override;
  void on_access(const ExpertKey& key, SlotInfo& slot, bool was_hit) override;
};

class CostAwareAdaptiveScheduler final : public TieredExpertSchedulerBase {
 public:
  using TieredExpertSchedulerBase::TieredExpertSchedulerBase;
  ExpertResidencyPolicy policy() const override { return ExpertResidencyPolicy::PredictiveCostAware; }

 protected:
  ExpertKey select_vram_victim() override;
  ExpertKey select_ram_victim() override;
  void on_access(const ExpertKey& key, SlotInfo& slot, bool was_hit) override;
};

// Learns online layer-to-layer expert co-activation transitions with exponential decay
// and prefetches predicted layer l+1 experts immediately after layer l routing.
class PredictiveCoActivationScheduler final : public TieredExpertSchedulerBase {
 public:
  explicit PredictiveCoActivationScheduler(SchedulerConfig cfg);
  ExpertResidencyPolicy policy() const override { return ExpertResidencyPolicy::PredictiveCostAware; }
  std::vector<int32_t> predict_next_layer(
      int32_t layer_index, std::span<const ExpertAccessRecord> routed) const override;

 protected:
  ExpertKey select_vram_victim() override;
  ExpertKey select_ram_victim() override;
  void on_access(const ExpertKey& key, SlotInfo& slot, bool was_hit) override;
  void after_observe(int32_t layer_index, std::span<const ExpertAccessRecord> routed) override;

 private:
  std::vector<int32_t> prev_layer_experts_;
  int32_t prev_layer_idx_ = -1;
  // transitions_[layer][prev_expert][next_expert] -> decayed co-activation score
  std::unordered_map<uint64_t, std::unordered_map<int32_t, double>> transitions_;
};

struct TraceBenchmarkResult {
  std::string name;
  uint64_t total_accesses = 0;
  double vram_hit_rate = 0.0;
  double combined_hit_rate = 0.0;
  SchedulerTelemetry telemetry;
};

std::vector<TraceBenchmarkResult> run_scheduler_trace_suite(const SchedulerConfig& cfg);

}  // namespace aether
