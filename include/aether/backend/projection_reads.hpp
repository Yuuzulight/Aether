#pragma once

#include "aether/core/thread_pool.hpp"

namespace aether {
// The caller owns the slot. All disjoint writes must finish before fallback or DMA.
template <class Read>
bool read_projections(ThreadPool* pool, Read read) {
  if (!pool) return read(0) && read(1) && read(2);
  bool ok[3]{};
  pool->parallel_for(3, [&](size_t first, size_t last) {
    for (size_t i = first; i < last; ++i) ok[i] = read(i);
  });
  return ok[0] && ok[1] && ok[2];
}
}  // namespace aether
