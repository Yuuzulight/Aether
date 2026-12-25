#ifdef NDEBUG
#undef NDEBUG
#endif
#include "aether/backend/moe_tiles.hpp"

#include <array>
#include <cassert>
using aether::MoePrefillWindow;
using aether::moe_reuse_rank;

// Reuse exactly the same resident entries when swapping victim policies.
struct Entry {
  uint64_t last_use, rank;
};

int victim(MoePrefillWindow window, const std::array<Entry, 2>& entries) {
  const auto key = [&](const Entry& e) { return window.victim_key(e.last_use, e.rank); };
  return key(entries[1]) < key(entries[0]) ? 1 : 0;
}

int main() {
  const std::array<Entry, 2> resident{{{41, moe_reuse_rank(41, 4, 2)}, {42, 42}}};
  const MoePrefillWindow prompt{true, 40};
  assert(victim(prompt, resident) == 1);
  assert(victim({}, resident) == 0);                    // decode and disabled LRU
  assert(victim({false, 40}, resident) == 0);
  assert(victim({true, 42}, resident) == 0);            // reset, previous ranks ignored
  assert(victim({true, 41}, resident) == 0);            // boundary is exclusive
  assert(victim(prompt, resident) == 1);                // no global policy mutation
  // Exhaust all eligibility masks, ties, pre-window entries and disabled mode.
  for (const auto window : {prompt, MoePrefillWindow{}, MoePrefillWindow{true, 42}}) {
    for (unsigned mask = 0; mask < 16; ++mask) {
      for (unsigned order = 0; order < 256; ++order) {
        aether::MoeVictimScan scan{4};
        size_t expected = 4;
        const auto key = [&](size_t i) {
          const auto tick = 40 + ((order >> (2 * i)) & 3u);
          return window.victim_key(tick, moe_reuse_rank(tick, i, 4));
        };
        for (size_t i = 0; i < 4; ++i) {
          if (!(mask & (1u << i))) continue;
          scan.consider(i, key(i));
          if (expected == 4 || key(i) < key(expected)) expected = i;
        }
        assert(scan.index == expected);
      }
    }
  }
  for (unsigned width : {8u, 16u, 32u, 64u}) {
    for (unsigned tail = 1; tail <= width; ++tail) {
      const auto sequence = width * 2 + tail;
      auto state = resident;
      uint64_t tick = 42;
      const MoePrefillWindow current{true, tick};
      for (unsigned row = 0; row < sequence; row += width) {
        if (row) assert(victim(current, state) == 1);
        const auto count = std::min(width, sequence - row);
        ++tick;
        state[0] = {tick, moe_reuse_rank(tick, count, 2)};
        ++tick;
        state[1] = {tick, tick};
      }
      assert(victim(current, state) == (tail > 1 ? 1 : 0));
      assert(victim({}, state) == 0);
      assert(victim({true, tick}, state) == 0);          // next sequence after success or cancel
    }
  }
}
