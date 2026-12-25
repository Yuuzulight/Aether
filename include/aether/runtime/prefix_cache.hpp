#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace aether {

struct PrefixScope {
  std::string model;
  std::vector<std::string> systems;
  uint64_t seed = 42;
  bool operator==(const PrefixScope&) const = default;
};

struct PromptCacheOptions {
  bool enabled = true;
  bool advance_checkpoint = false;
  PrefixScope scope;
};

inline int32_t reusable_prefix(std::span<const int32_t> cached, std::span<const int32_t> prompt,
                               int32_t resident, size_t logits_position, bool recurrent,
                               bool enabled, const PrefixScope& previous, const PrefixScope& next) {
  if (!enabled || previous != next || resident <= 0 || prompt.empty()) return 0;
  const auto limit = std::min({cached.size(), prompt.size(), static_cast<size_t>(resident)});
  size_t n = 0;
  while (n < limit && cached[n] == prompt[n]) ++n;
  // Delta state is recoverable only at its saved boundary.
  if (recurrent && n != cached.size()) return 0;
  // A shortened dense prompt may need one row replayed to reconstruct logits.
  if (n == prompt.size() && n != logits_position) return recurrent ? 0 : static_cast<int32_t>(n - 1);
  return static_cast<int32_t>(n);
}

}  // namespace aether
