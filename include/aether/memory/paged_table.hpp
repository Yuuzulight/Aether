#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "aether/backend/cuda_backend.hpp"
#include "aether/core/status.hpp"
#include "aether/memory/direct_io.hpp"
#include "aether/memory/memory_manager.hpp"

namespace aether {

struct ThreeTierConfig {
  uint64_t page_count = 0;
  uint64_t page_bytes = 0;
  uint64_t file_base_offset = 0;
  uint64_t vram_budget_bytes = 0;
  uint64_t ram_budget_bytes = 0;
  bool unified_memory = false;  // When true, VRAM & RAM share a single zero-copy host/unified pool
};

struct PagedTableStats {
  uint64_t vram_pages = 0;
  uint64_t ram_pages = 0;
  uint64_t nvme_pages = 0;
  uint64_t vram_used_bytes = 0;
  uint64_t ram_used_bytes = 0;
  uint64_t nvme_reads = 0;
  uint64_t h2d_transfers = 0;
  uint64_t d2h_evictions = 0;
  uint64_t prefetch_requests = 0;
  uint64_t prefetch_completed = 0;
  uint64_t pinned_pages = 0;
};

// Concrete 3-tier paged weight/embedding table (for MoE experts & Qwen4 PLE tables).
// Guarantees each page lives in AT MOST ONE active memory tier (VRAM, RAM, or NVMe-only)
// to prevent unnecessary weight duplication, and supports live budget resizing.
class ThreeTierPagedTable final : public PagedTensorTable {
 public:
  static Result<std::unique_ptr<ThreeTierPagedTable>> create(
      const std::filesystem::path& backing_file, ThreeTierConfig cfg,
      CudaBackend* cuda_backend = nullptr);
  ~ThreeTierPagedTable() override;

  uint64_t page_count() const override { return cfg_.page_count; }
  uint64_t page_bytes() const override { return cfg_.page_bytes; }
  MemoryTier page_tier(uint64_t page_id) const override;

  Status ensure_resident(uint64_t page_id, MemoryTier target_tier) override;
  Status evict_to(uint64_t page_id, MemoryTier target_tier) override;

  // Asynchronous H2D / NVMe prefetch (overlaps with compute on background I/O worker + transfer stream).
  Status prefetch_async(uint64_t page_id, MemoryTier target_tier);
  Status synchronize_prefetch();

  // Pinning protects active resident pages from LRU eviction until unpinned.
  Status pin_page(uint64_t page_id);
  void unpin_page(uint64_t page_id);

  // Live co-residency control: shrinks or expands tier budgets without restarting the engine.
  Status resize_budget(uint64_t new_vram_budget_bytes, uint64_t new_ram_budget_bytes);

  // Reads page data (or a slice within a page) into caller span (from VRAM, RAM, or NVMe directly).
  Status read_page_bytes(uint64_t page_id, std::span<std::byte> dst);
  Status read_page_slice(uint64_t page_id, uint64_t offset_in_page, std::span<std::byte> dst);
  CuDevicePtr vram_ptr(uint64_t page_id) const;

  PagedTableStats stats() const;

 private:
  struct PageEntry {
    MemoryTier tier = MemoryTier::NvmeStorage;
    CuDevicePtr vram_ptr = 0;
    void* host_ptr = nullptr;
    bool host_pinned = false;
    uint32_t pin_count = 0;
    std::list<uint64_t>::iterator lru_it;
    bool in_lru = false;
  };

  ThreeTierPagedTable() = default;
  MemoryTier normalize_tier(MemoryTier target_tier) const;
  void io_worker_loop();
  Status evict_one_from_vram_locked();
  Status evict_one_from_ram_locked();
  void free_host_slot(PageEntry& pe);
  void free_vram_slot(PageEntry& pe);
  Status enforce_budgets_locked();

  ThreeTierConfig cfg_{};
  CudaBackend* cuda_ = nullptr;
  CuStream transfer_stream_ = nullptr;
  OsDirectIoReader reader_;

  mutable std::mutex mu_;
  std::vector<PageEntry> pages_;
  std::list<uint64_t> vram_lru_;  // front = MRU, back = LRU
  std::list<uint64_t> ram_lru_;   // front = MRU, back = LRU
  uint64_t vram_used_ = 0;
  uint64_t ram_used_ = 0;
  uint64_t nvme_reads_ = 0;
  uint64_t h2d_transfers_ = 0;
  uint64_t d2h_evictions_ = 0;

  mutable std::mutex prefetch_mu_;
  std::condition_variable prefetch_cv_;
  std::deque<std::pair<uint64_t, MemoryTier>> prefetch_queue_;
  std::unordered_set<uint64_t> queued_or_inflight_;
  uint64_t prefetch_requests_ = 0;
  uint64_t prefetch_completed_ = 0;
  bool stop_worker_ = false;
  std::thread io_worker_;
};

}  // namespace aether
