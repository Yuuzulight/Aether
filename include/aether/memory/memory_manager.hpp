#pragma once

#include <cstdint>
#include <filesystem>
#include <span>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"

namespace aether {

struct TierBudget {
  uint64_t vram_bytes = 0;
  uint64_t ram_bytes = 0;
  uint64_t nvme_bytes = 0;
};

struct ResidencyStats {
  uint64_t mapped_model_bytes = 0;
  uint64_t vram_allocated_bytes = 0;
  uint64_t ram_state_bytes = 0;
  uint64_t nvme_backed_bytes = 0;
  uint64_t duplicate_weight_bytes = 0;
};

// Phase 4 planned interface for OS-bypassing NVMe reads (Windows Overlapped I/O / POSIX pread).
class DirectIoReader {
 public:
  virtual ~DirectIoReader() = default;
  virtual Status open(const std::filesystem::path& path) = 0;
  virtual Status read_at(uint64_t offset, std::span<std::byte> dst) = 0;
  virtual void close() = 0;
};

// Phase 4 planned interface for 3-tier paged weight/embedding tables (MoE experts & Qwen4 PLE).
class PagedTensorTable {
 public:
  virtual ~PagedTensorTable() = default;
  virtual uint64_t page_count() const = 0;
  virtual uint64_t page_bytes() const = 0;
  virtual MemoryTier page_tier(uint64_t page_id) const = 0;
  virtual Status ensure_resident(uint64_t page_id, MemoryTier target_tier) = 0;
  virtual Status evict_to(uint64_t page_id, MemoryTier target_tier) = 0;
};

// Tracks memory tier budgets and residency across mmap'd weights and runtime state buffers.
class MemoryManager {
 public:
  explicit MemoryManager(TierBudget budget = {});

  void set_budget(TierBudget budget) { budget_ = budget; }
  const TierBudget& budget() const { return budget_; }

  void record_mapped_model(uint64_t bytes);
  void record_ram_state(uint64_t bytes);
  void record_vram_allocation(uint64_t bytes);
  void record_nvme_backed(uint64_t bytes);

  const ResidencyStats& stats() const { return stats_; }

 private:
  TierBudget budget_;
  ResidencyStats stats_;
};

}  // namespace aether
