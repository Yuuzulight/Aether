#include "aether/scheduler/schedulers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace aether {

TieredExpertSchedulerBase::TieredExpertSchedulerBase(SchedulerConfig cfg) : cfg_(cfg) {}

MemoryTier TieredExpertSchedulerBase::resolve_expert_tier(int32_t layer_index,
                                                          int32_t expert_id) const {
  const auto it = table_.find({layer_index, expert_id});
  return it == table_.end() ? MemoryTier::NvmeStorage : it->second.tier;
}

Status TieredExpertSchedulerBase::promote_to_ram(const ExpertKey& key, bool is_prefetch) {
  if (cfg_.ram_expert_capacity == 0) return Status::ok();
  auto& slot = table_[key];
  if (slot.tier == MemoryTier::SystemRam || slot.tier == MemoryTier::GpuVram) {
    return Status::ok();
  }
  while (ram_order_.size() >= cfg_.ram_expert_capacity) {
    const ExpertKey victim = select_ram_victim();
    auto vit = table_.find(victim);
    if (vit != table_.end()) {
      if (vit->second.in_lru) {
        ram_order_.erase(vit->second.lru_it);
        vit->second.in_lru = false;
      }
      vit->second.tier = MemoryTier::NvmeStorage;
    } else {
      break;
    }
  }
  telemetry_.bytes_read_nvme += cfg_.expert_bytes;
  if (!is_prefetch) ++telemetry_.nvme_misses;
  ram_order_.push_front(key);
  slot.tier = MemoryTier::SystemRam;
  slot.lru_it = ram_order_.begin();
  slot.in_lru = true;
  slot.last_step = step_;
  return Status::ok();
}

Status TieredExpertSchedulerBase::promote_to_vram(const ExpertKey& key, bool is_prefetch) {
  if (cfg_.vram_expert_capacity == 0) {
    return promote_to_ram(key, is_prefetch);
  }
  auto& slot = table_[key];
  if (slot.tier == MemoryTier::GpuVram) {
    on_access(key, slot, !is_prefetch);
    return Status::ok();
  }

  const MemoryTier old_tier = slot.tier;
  if (old_tier == MemoryTier::SystemRam) {
    if (!is_prefetch) ++telemetry_.ram_hits;
    if (slot.in_lru) {
      ram_order_.erase(slot.lru_it);
      slot.in_lru = false;
    }
  } else {
    if (!is_prefetch) ++telemetry_.nvme_misses;
    telemetry_.bytes_read_nvme += cfg_.expert_bytes;
  }

  while (vram_order_.size() >= cfg_.vram_expert_capacity) {
    const ExpertKey victim = select_vram_victim();
    auto vit = table_.find(victim);
    if (vit == table_.end()) break;
    if (vit->second.in_lru) {
      vram_order_.erase(vit->second.lru_it);
      vit->second.in_lru = false;
    }
    if (cfg_.ram_expert_capacity > 0) {
      while (ram_order_.size() >= cfg_.ram_expert_capacity) {
        const ExpertKey ram_v = select_ram_victim();
        auto rvit = table_.find(ram_v);
        if (rvit == table_.end()) break;
        if (rvit->second.in_lru) {
          ram_order_.erase(rvit->second.lru_it);
          rvit->second.in_lru = false;
        }
        rvit->second.tier = MemoryTier::NvmeStorage;
      }
      vit->second.tier = MemoryTier::SystemRam;
      ram_order_.push_front(victim);
      vit->second.lru_it = ram_order_.begin();
      vit->second.in_lru = true;
    } else {
      vit->second.tier = MemoryTier::NvmeStorage;
    }
  }

  telemetry_.bytes_transferred_h2d += cfg_.expert_bytes;
  vram_order_.push_front(key);
  slot.tier = MemoryTier::GpuVram;
  slot.lru_it = vram_order_.begin();
  slot.in_lru = true;
  on_access(key, slot, false);
  return Status::ok();
}

Status TieredExpertSchedulerBase::observe_routing(std::span<const ExpertAccessRecord> routed) {
  if (routed.empty()) return Status::ok();
  int32_t layer_idx = routed.front().layer_index;
  for (const auto& rec : routed) {
    ++step_;
    const ExpertKey key{rec.layer_index, rec.expert_id};
    auto it = table_.find(key);
    if (it != table_.end() && it->second.tier == MemoryTier::GpuVram) {
      ++telemetry_.vram_hits;
      on_access(key, it->second, true);
    } else {
      Status st = promote_to_vram(key, false);
      if (!st) return st;
    }
  }
  after_observe(layer_idx, routed);
  return Status::ok();
}

Status TieredExpertSchedulerBase::prefetch_hint(int32_t layer_index,
                                                  std::span<const int32_t> candidate_experts) {
  for (int32_t eid : candidate_experts) {
    const ExpertKey key{layer_index, eid};
    const auto it = table_.find(key);
    if (it != table_.end() && it->second.tier == MemoryTier::GpuVram) continue;
    Status st = promote_to_vram(key, true);
    if (!st) return st;
  }
  return Status::ok();
}

StaticLayerPlacementScheduler::StaticLayerPlacementScheduler(SchedulerConfig cfg) : cfg_(cfg) {}

MemoryTier StaticLayerPlacementScheduler::resolve_expert_tier(int32_t layer_index,
                                                              int32_t expert_id) const {
  const uint64_t linear =
      static_cast<uint64_t>(layer_index) * static_cast<uint64_t>(cfg_.experts_per_layer) +
      static_cast<uint64_t>(expert_id);
  if (linear < cfg_.vram_expert_capacity) return MemoryTier::GpuVram;
  if (linear < cfg_.vram_expert_capacity + cfg_.ram_expert_capacity) return MemoryTier::SystemRam;
  return MemoryTier::NvmeStorage;
}

Status StaticLayerPlacementScheduler::observe_routing(std::span<const ExpertAccessRecord> routed) {
  for (const auto& r : routed) {
    const MemoryTier t = resolve_expert_tier(r.layer_index, r.expert_id);
    if (t == MemoryTier::GpuVram) {
      ++telemetry_.vram_hits;
    } else if (t == MemoryTier::SystemRam) {
      ++telemetry_.ram_hits;
      telemetry_.bytes_transferred_h2d += cfg_.expert_bytes;
    } else {
      ++telemetry_.nvme_misses;
      telemetry_.bytes_read_nvme += cfg_.expert_bytes;
      telemetry_.bytes_transferred_h2d += cfg_.expert_bytes;
    }
  }
  return Status::ok();
}

Status StaticLayerPlacementScheduler::prefetch_hint(int32_t, std::span<const int32_t>) {
  return Status::ok();
}

ExpertKey LruExpertScheduler::select_vram_victim() { return vram_order_.back(); }
ExpertKey LruExpertScheduler::select_ram_victim() { return ram_order_.back(); }

void LruExpertScheduler::on_access(const ExpertKey&, SlotInfo& slot, bool was_hit) {
  slot.last_step = step_;
  if (was_hit && slot.in_lru) {
    vram_order_.splice(vram_order_.begin(), vram_order_, slot.lru_it);
  }
}

ExpertKey LfuExpertScheduler::select_vram_victim() {
  ExpertKey best = vram_order_.back();
  double min_score = std::numeric_limits<double>::infinity();
  for (const auto& k : vram_order_) {
    const auto& s = table_.at(k);
    if (s.freq < min_score) {
      min_score = s.freq;
      best = k;
    }
  }
  return best;
}

ExpertKey LfuExpertScheduler::select_ram_victim() {
  ExpertKey best = ram_order_.back();
  double min_score = std::numeric_limits<double>::infinity();
  for (const auto& k : ram_order_) {
    const auto& s = table_.at(k);
    if (s.freq < min_score) {
      min_score = s.freq;
      best = k;
    }
  }
  return best;
}

void LfuExpertScheduler::on_access(const ExpertKey&, SlotInfo& slot, bool) {
  if (cfg_.decay_period > 0 && (step_ % cfg_.decay_period) == 0) {
    for (auto& [_, s] : table_) s.freq *= 0.5;
  }
  slot.freq += 1.0;
  slot.last_step = step_;
}

ExpertKey CostAwareAdaptiveScheduler::select_vram_victim() {
  ExpertKey best = vram_order_.back();
  double min_val = std::numeric_limits<double>::infinity();
  for (const auto& k : vram_order_) {
    const auto& s = table_.at(k);
    const double age = static_cast<double>(step_ - s.last_step + 1);
    // Higher frequency and lower age protect hot experts; RAM-backed fallback lowers eviction penalty.
    const double score = (s.freq + 1.0) / std::sqrt(age);
    if (score < min_val) {
      min_val = score;
      best = k;
    }
  }
  return best;
}

ExpertKey CostAwareAdaptiveScheduler::select_ram_victim() {
  ExpertKey best = ram_order_.back();
  double min_val = std::numeric_limits<double>::infinity();
  for (const auto& k : ram_order_) {
    const auto& s = table_.at(k);
    const double age = static_cast<double>(step_ - s.last_step + 1);
    const double score = (s.freq + 1.0) / std::sqrt(age);
    if (score < min_val) {
      min_val = score;
      best = k;
    }
  }
  return best;
}

void CostAwareAdaptiveScheduler::on_access(const ExpertKey&, SlotInfo& slot, bool was_hit) {
  slot.freq = slot.freq * 0.98 + 1.0;
  slot.last_step = step_;
  if (was_hit && slot.in_lru) {
    vram_order_.splice(vram_order_.begin(), vram_order_, slot.lru_it);
  }
}

PredictiveCoActivationScheduler::PredictiveCoActivationScheduler(SchedulerConfig cfg)
    : TieredExpertSchedulerBase(cfg) {}

ExpertKey PredictiveCoActivationScheduler::select_vram_victim() {
  ExpertKey best = vram_order_.back();
  double min_val = std::numeric_limits<double>::infinity();
  for (const auto& k : vram_order_) {
    const auto& s = table_.at(k);
    const double age = static_cast<double>(step_ - s.last_step + 1);
    const double score = (s.freq + 1.0) / std::sqrt(age);
    if (score < min_val) {
      min_val = score;
      best = k;
    }
  }
  return best;
}

ExpertKey PredictiveCoActivationScheduler::select_ram_victim() {
  ExpertKey best = ram_order_.back();
  double min_val = std::numeric_limits<double>::infinity();
  for (const auto& k : ram_order_) {
    const auto& s = table_.at(k);
    const double age = static_cast<double>(step_ - s.last_step + 1);
    const double score = (s.freq + 1.0) / std::sqrt(age);
    if (score < min_val) {
      min_val = score;
      best = k;
    }
  }
  return best;
}

void PredictiveCoActivationScheduler::on_access(const ExpertKey&, SlotInfo& slot, bool was_hit) {
  slot.freq = slot.freq * 0.98 + 1.0;
  slot.last_step = step_;
  if (was_hit && slot.in_lru) {
    vram_order_.splice(vram_order_.begin(), vram_order_, slot.lru_it);
  }
}

void PredictiveCoActivationScheduler::after_observe(int32_t layer_index,
                                                    std::span<const ExpertAccessRecord> routed) {
  // Update co-activation transitions from previous layer -> current layer
  if (prev_layer_idx_ + 1 == layer_index && !prev_layer_experts_.empty()) {
    for (int32_t pe : prev_layer_experts_) {
      const uint64_t tkey = (static_cast<uint64_t>(prev_layer_idx_) << 32) |
                            static_cast<uint64_t>(static_cast<uint32_t>(pe));
      auto& row = transitions_[tkey];
      for (auto& [_, val] : row) val *= 0.95;
      for (const auto& rec : routed) row[rec.expert_id] += 1.0;
    }
  }

  prev_layer_idx_ = layer_index;
  prev_layer_experts_.clear();
  for (const auto& rec : routed) prev_layer_experts_.push_back(rec.expert_id);

  // Predict top-m experts for next layer (layer_index + 1) and prefetch
  auto cands = predict_next_layer(layer_index, routed);
  if (!cands.empty()) {
    (void)prefetch_hint(layer_index + 1, cands);
  }
}

std::vector<int32_t> PredictiveCoActivationScheduler::predict_next_layer(
    int32_t layer_index, std::span<const ExpertAccessRecord> routed) const {
  if (layer_index + 1 >= cfg_.num_layers || cfg_.prefetch_top_m == 0) return {};
  std::unordered_map<int32_t, double> scores;
  for (const auto& rec : routed) {
    const uint64_t tkey = (static_cast<uint64_t>(layer_index) << 32) |
                          static_cast<uint64_t>(static_cast<uint32_t>(rec.expert_id));
    const auto it = transitions_.find(tkey);
    if (it == transitions_.end()) continue;
    for (const auto& [next_e, sc] : it->second) {
      scores[next_e] += sc;
    }
  }
  if (scores.empty()) return {};
  std::vector<std::pair<double, int32_t>> ranked;
  ranked.reserve(scores.size());
  for (const auto& [eid, sc] : scores) ranked.emplace_back(sc, eid);
  const size_t m = std::min(cfg_.prefetch_top_m, ranked.size());
  std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(m),
                    ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<int32_t> cands;
  cands.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    if (ranked[i].first >= 1.5) cands.push_back(ranked[i].second);
  }
  return cands;
}

std::vector<TraceBenchmarkResult> run_scheduler_trace_suite(const SchedulerConfig& cfg) {
  // Generate a deterministic multi-phase routing trace (Zipfian hot experts + topic shift + co-activation)
  std::mt19937_64 rng(2026);
  const int32_t num_tokens = 80;
  const int32_t top_k = 4;
  std::vector<std::vector<ExpertAccessRecord>> trace;

  for (int32_t tok = 0; tok < num_tokens; ++tok) {
    const int32_t domain_offset = (tok < num_tokens / 2) ? 0 : (cfg.experts_per_layer / 2);
    int32_t seed_expert = (tok % 4) + domain_offset;
    for (int32_t l = 0; l < cfg.num_layers; ++l) {
      std::vector<ExpertAccessRecord> step;
      for (int32_t k = 0; k < top_k; ++k) {
        int32_t eid;
        if (k < 3) {
          // Strong layer-to-layer co-activation chain across hot domain experts
          eid = (seed_expert + l * 7 + k) % cfg.experts_per_layer;
        } else {
          std::uniform_int_distribution<int32_t> dist(0, cfg.experts_per_layer - 1);
          eid = dist(rng);
        }
        step.push_back({l, eid, 1.0f / static_cast<float>(top_k)});
      }
      seed_expert = step.front().expert_id;
      trace.push_back(std::move(step));
    }
  }

  std::vector<std::pair<std::string, std::unique_ptr<ExpertScheduler>>> scheds;
  scheds.emplace_back("Static", std::make_unique<StaticLayerPlacementScheduler>(cfg));
  scheds.emplace_back("LRU", std::make_unique<LruExpertScheduler>(cfg));
  scheds.emplace_back("LFU-Decay", std::make_unique<LfuExpertScheduler>(cfg));
  scheds.emplace_back("CostAware", std::make_unique<CostAwareAdaptiveScheduler>(cfg));
  scheds.emplace_back("PredictiveCoAct", std::make_unique<PredictiveCoActivationScheduler>(cfg));

  std::vector<TraceBenchmarkResult> results;
  for (auto& [name, sched] : scheds) {
    uint64_t total = 0;
    for (const auto& step : trace) {
      (void)sched->observe_routing(step);
      total += step.size();
    }
    const auto tel = sched->telemetry();
    TraceBenchmarkResult r;
    r.name = name;
    r.total_accesses = total;
    r.vram_hit_rate = total > 0 ? static_cast<double>(tel.vram_hits) / static_cast<double>(total) : 0.0;
    r.combined_hit_rate =
        total > 0 ? static_cast<double>(tel.vram_hits + tel.ram_hits) / static_cast<double>(total) : 0.0;
    r.telemetry = tel;
    results.push_back(std::move(r));
  }
  return results;
}

}  // namespace aether
