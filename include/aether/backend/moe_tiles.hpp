#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aether {

// Best effort: reserve only when at least one byte remains for experts.
// Otherwise keep the full remainder. Slot granularity and later LoRA staging
// can still prevent a checkpoint. The allocation checks actual headroom.
// Zero denotes unlimited. Never let subtracting a checkpoint create that sentinel.
constexpr uint64_t expert_budget(uint64_t limit, uint64_t fixed, uint64_t reserve) {
  if (!limit) return 0;
  if (fixed >= limit) return 1;
  const auto remaining = limit - fixed;
  return reserve < remaining ? remaining - reserve : remaining;
}

constexpr uint64_t resized_expert_budget(uint64_t limit, uint64_t model, uint64_t lora,
                                         bool checkpoint_live, uint64_t reserve) {
  // A live checkpoint is already included in model bytes.
  if (limit && (model >= limit || lora >= limit - model)) return 1;
  return expert_budget(limit, model + lora, checkpoint_live ? 0 : reserve);
}

// Adapter replacement keeps the old selection live. Unallocated checkpoint
// space is available to adapters, which take priority over the optional cache.
constexpr uint64_t lora_headroom(uint64_t limit, uint64_t allocated) {
  if (!limit) limit = UINT64_MAX;
  return allocated < limit ? limit - allocated : 0;
}

inline constexpr uint32_t moe_tile_rows = 8;

inline unsigned moe_prefill_rows(const char* value) {
  if (value && std::strcmp(value, "16") == 0) return 16;
  if (value && std::strcmp(value, "32") == 0) return 32;
  // Larger windows share expert loads across eight independently replayed tiles.
  if (value && std::strcmp(value, "64") == 0) return 64;
  return moe_tile_rows;
}

// Age by distinct group accesses, but credit repeated demand within a window.
// The bonus expires after at most three full cache scans, without pinning slots.
constexpr uint64_t moe_reuse_rank(uint64_t tick, size_t uses, size_t slots) {
  return tick + (uses > 1 ? std::min<size_t>(uses - 1, 3) * slots : 0);
}

// All layers share the same origin. Load order would otherwise give the
// last layers thousands of extra ticks even when their experts are cold.
// Cap the score so live decode requests quickly replace prompt history.
constexpr uint64_t moe_tail_score(size_t recent, size_t tail) {
  return std::min<size_t>(recent, 64) + 4 * std::min<size_t>(tail, 8);
}

// A new prompt starts at the current clock even if the KV cache was reset.
struct MoePrefillWindow {
  bool active = false;
  uint64_t start_tick = 0;
  bool full = false;
  bool decode = false;

  constexpr uint64_t victim_key(uint64_t last_use, uint64_t reuse_rank) const {
    return active && last_use > start_tick ? reuse_rank : last_use;
  }
};

// Evaluate each eligible resident once. Equal keys keep the earliest slot.
struct MoeVictimScan {
  size_t index;
  uint64_t key = 0;
  bool found = false;

  constexpr void consider(size_t slot, uint64_t candidate) {
    if (!found || candidate < key) {
      index = slot;
      key = candidate;
      found = true;
    }
  }
};

using MoeTiles = std::vector<std::vector<int32_t>>;

// Align each temporary tensor independently for vectorized device loads.
constexpr bool append_moe_scratch(size_t bytes, size_t& total) {
  if (!bytes || bytes > SIZE_MAX - 255) return false;
  const size_t aligned = (bytes + 255) & ~size_t{255};
  if (aligned > SIZE_MAX - total) return false;
  total += aligned;
  return true;
}

inline bool full_prefill_requested(const char* rows) {
  return rows && std::strcmp(rows, "full") == 0;
}

constexpr bool moe_batch_fits(size_t rows, size_t width) {
  return rows && width && rows <= INT32_MAX / width;
}

// Stage at most one successor before issuing the current reader. Its victim
// scan must exclude the current slot. A single slot falls back to serial use.
template <class Stage, class Consume>
bool pipeline_experts(const std::vector<int32_t>& order, size_t hosts, size_t devices,
                      Stage stage, Consume consume) {
  const bool overlap = hosts >= 2 && devices >= 2;
  if (order.empty()) return true;
  if (!hosts || !devices || !stage(order.front(), -1)) return false;
  for (size_t i = 0; i < order.size(); ++i) {
    const bool more = i + 1 < order.size();
    if (overlap && more && !stage(order[i + 1], order[i])) return false;
    if (!consume(order[i])) return false;
    if (!overlap && more && !stage(order[i + 1], -1)) return false;
  }
  return true;
}

// Assignments arrive in row order. Record only the first visit per tile.
template <class Group>
void record_moe_tile(MoeTiles& tiles, const Group& group, uint32_t row, int32_t expert) {
  const auto tile = row / moe_tile_rows;
  if (group.empty() || group.back().row / moe_tile_rows != tile)
    tiles[tile].push_back(expert);
}

struct MoeAssignment {
  uint32_t row;
  float weight;
  size_t index;
};

inline void bucket_moe(std::vector<std::vector<MoeAssignment>>& groups,
                       std::vector<int32_t>& order, MoeTiles& tiles,
                       int32_t expert, MoeAssignment item) {
  auto& group = groups[expert];
  if (group.empty()) order.push_back(expert);
  if (!tiles.empty()) record_moe_tile(tiles, group, item.row, expert);
  group.push_back(item);
}

// Independent eight-row tiles encounter experts in different orders. Keep that
// exact order for each tile even when the weights are loaded only once.
template <class Groups, class Add>
bool replay_moe_tiles(const Groups& groups, const MoeTiles& tiles, Add add) {
  std::vector<size_t> cursor(groups.size());
  for (size_t i = 0; i < tiles.size(); ++i) {
    for (auto expert : tiles[i]) {
      const auto& group = groups[expert];
      auto& next = cursor[expert];
      while (next < group.size() && group[next].row / moe_tile_rows == i) {
        if (!add(group[next++])) return false;
      }
    }
  }
  return true;
}
}  // namespace aether
