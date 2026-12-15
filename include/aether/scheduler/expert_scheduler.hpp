#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"

namespace aether {

enum class ExpertResidencyPolicy {
  ExactDefault = 0,  // Preserves exact model routing; optimizes placement/prefetch only.
  Lru,
  Lfu,
  StaticLayerPlacement,
  PredictiveCostAware,
};

struct ExpertAccessRecord {
  int32_t layer_index = 0;
  int32_t expert_id = 0;
  float router_weight = 0.0f;
};

struct SchedulerTelemetry {
  uint64_t vram_hits = 0;
  uint64_t ram_hits = 0;
  uint64_t nvme_misses = 0;
  uint64_t bytes_transferred_h2d = 0;
  uint64_t bytes_read_nvme = 0;
};

// Phase 3/5 planned interface for adaptive MoE expert residency and predictive prefetching.
class ExpertScheduler {
 public:
  virtual ~ExpertScheduler() = default;

  virtual ExpertResidencyPolicy policy() const = 0;
  virtual Status observe_routing(std::span<const ExpertAccessRecord> routed) = 0;
  virtual Status prefetch_hint(int32_t layer_index, std::span<const int32_t> candidate_experts) = 0;
  virtual MemoryTier resolve_expert_tier(int32_t layer_index, int32_t expert_id) const = 0;
  virtual std::vector<int32_t> predict_next_layer(
      int32_t /*layer_index*/, std::span<const ExpertAccessRecord> /*routed*/) const {
    return {};
  }
  virtual SchedulerTelemetry telemetry() const = 0;
};

}  // namespace aether
