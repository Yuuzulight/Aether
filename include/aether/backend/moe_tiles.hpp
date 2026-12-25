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

// Created only for a multi-token prompt. A one-row prompt tail shares the
// window, while decode, draft verification and background prefetch use LRU.
// A new sequence starts at the current clock even if the KV cache was reset.
struct MoePrefillWindow {
  bool active = false;
  uint64_t start_tick = 0;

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

// Assignments arrive in row order. Record only the first visit per tile.
template <class Group>
void record_moe_tile(MoeTiles& tiles, const Group& group, uint32_t row, int32_t expert) {
  const auto tile = row / moe_tile_rows;
  if (group.empty() || group.back().row / moe_tile_rows != tile)
    tiles[tile].push_back(expert);
}

// Independent eight-row tiles encounter experts in different orders. Keep that
// exact order for each tile even when the weights are loaded only once.
template <class Groups, class Add>
bool replay_moe_tiles(const Groups& groups, const MoeTiles& tiles, Add add) {
  for (size_t i = 0; i < tiles.size(); ++i) {
    for (auto expert : tiles[i]) {
      for (const auto& entry : groups[expert]) {
        if (entry.row / moe_tile_rows == i && !add(entry)) return false;
      }
    }
  }
  return true;
}
}  // namespace aether
