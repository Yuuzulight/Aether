#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "aether/backend/cuda_driver.hpp"
#include "aether/backend/device.hpp"
#include "aether/core/dtype.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/model/moe.hpp"
#include "aether/scheduler/expert_scheduler.hpp"

namespace aether {

class CudaBackend;

struct ExpertSourceSpec {
  TensorView gate_proj;
  TensorView up_proj;
  TensorView down_proj;
};

struct LayerExpertSources {
  std::vector<ExpertSourceSpec> experts;
};

struct SharedExpertGpu {
  CuDevicePtr gate_ptr = 0;
  CuDevicePtr up_ptr = 0;
  CuDevicePtr down_ptr = 0;
  CuDevicePtr gate_scalar_ptr = 0;
  DType gate_dtype = DType::F32;
  DType up_dtype = DType::F32;
  DType down_dtype = DType::F32;
  DType gate_scalar_dtype = DType::F32;
  int32_t intermediate_size = 0;
};

struct MoeStreamerStats {
  bool active = false;
  uint64_t vram_experts = 0;
  uint64_t ram_experts = 0;
  uint64_t nvme_experts = 0;
  uint64_t vram_used_bytes = 0;
  uint64_t ram_used_bytes = 0;
  uint64_t duplicate_weight_bytes = 0;
  uint64_t vram_hits = 0;
  uint64_t ram_hits = 0;
  uint64_t nvme_misses = 0;
  uint64_t h2d_transfers = 0;
  uint64_t d2h_evictions = 0;
  uint64_t bytes_h2d = 0;
  uint64_t bytes_read_backing = 0;
  uint64_t prefetch_requests = 0;
  uint64_t prefetch_completed = 0;
};

// Dynamic 3-tier CUDA MoE expert streaming cache (VRAM / System RAM / mmap-NVMe backing)
// with zero weight duplication, pin-safe eviction, async H2D prefetching, and live resizing.
class CudaMoeStreamer {
 public:
  static Result<std::unique_ptr<CudaMoeStreamer>> create(
      CudaBackend& backend, MoeConfig moe_cfg, int32_t hidden_size,
      std::vector<LayerExpertSources> layer_sources, uint64_t vram_budget_bytes,
      uint64_t ram_budget_bytes);

  ~CudaMoeStreamer();
  CudaMoeStreamer(const CudaMoeStreamer&) = delete;
  CudaMoeStreamer& operator=(const CudaMoeStreamer&) = delete;

  Status prefetch_expert_async(int32_t layer_idx, int32_t expert_id);
  Status synchronize_prefetch();
  Status resize_budget(uint64_t new_vram_budget_bytes, uint64_t new_ram_budget_bytes);

  Status forward_layer(int32_t layer_idx, CuDevicePtr d_router_gate, DType router_dtype,
                       CuDevicePtr d_x, CuDevicePtr d_out, CuDevicePtr d_gate_buf,
                       CuDevicePtr d_up_buf, CuDevicePtr d_swi_buf, CuDevicePtr d_exp_out_buf,
                       CuDevicePtr d_router_logits_buf, const SharedExpertGpu* shared_expert,
                       ExpertScheduler* scheduler);

  MoeStreamerStats stats() const;
  uint64_t vram_used_bytes() const;

 private:
  struct ExpertEntry {
    int32_t layer = 0;
    int32_t expert = 0;
    TensorView gate_view;
    TensorView up_view;
    TensorView down_view;
    DType gate_dtype = DType::F32;
    DType up_dtype = DType::F32;
    DType down_dtype = DType::F32;
    size_t off_gate = 0;
    size_t off_up = 0;
    size_t off_down = 0;
    size_t packed_bytes = 0;

    MemoryTier tier = MemoryTier::NvmeStorage;
    CuDevicePtr vram_ptr = 0;
    void* host_ptr = nullptr;
    bool host_pinned = false;
    uint32_t pin_count = 0;
    std::list<uint64_t>::iterator lru_it;
    bool in_lru = false;
  };

  struct PinnedExpertHandle {
    CuDevicePtr vram_ptr = 0;
    size_t off_gate = 0;
    size_t off_up = 0;
    size_t off_down = 0;
    DType gate_dtype = DType::F32;
    DType up_dtype = DType::F32;
    DType down_dtype = DType::F32;
  };

  CudaMoeStreamer() = default;
  uint64_t flat_id(int32_t layer, int32_t expert) const {
    return static_cast<uint64_t>(layer) * static_cast<uint64_t>(moe_cfg_.num_routed_experts) +
           static_cast<uint64_t>(expert);
  }
  void worker_loop();
  void free_host_slot_locked(ExpertEntry& e);
  void free_vram_slot_locked(ExpertEntry& e);
  Status evict_one_ram_locked();
  Status evict_one_vram_locked();
  Status enforce_budgets_locked();
  Status pin_and_ensure_vram(uint64_t eid, PinnedExpertHandle& out);
  void unpin(uint64_t eid);

  CudaBackend* backend_ = nullptr;
  MoeConfig moe_cfg_{};
  int32_t hidden_size_ = 0;
  int32_t num_layers_ = 0;
  uint64_t vram_budget_bytes_ = 0;
  uint64_t ram_budget_bytes_ = 0;
  size_t max_expert_bytes_ = 0;

  CuStream transfer_stream_ = nullptr;
  CuEvent transfer_done_ = nullptr;

  mutable std::mutex mu_;
  std::vector<ExpertEntry> entries_;
  std::list<uint64_t> vram_lru_;  // front = MRU, back = LRU
  std::list<uint64_t> ram_lru_;   // front = MRU, back = LRU
  uint64_t vram_used_ = 0;
  uint64_t ram_used_ = 0;
  uint64_t vram_hits_ = 0;
  uint64_t ram_hits_ = 0;
  uint64_t nvme_misses_ = 0;
  uint64_t h2d_transfers_ = 0;
  uint64_t d2h_evictions_ = 0;
  uint64_t bytes_h2d_ = 0;
  uint64_t bytes_read_backing_ = 0;

  mutable std::mutex prefetch_mu_;
  std::condition_variable prefetch_cv_;
  std::deque<uint64_t> prefetch_queue_;
  std::unordered_set<uint64_t> queued_or_inflight_;
  uint64_t prefetch_requests_ = 0;
  uint64_t prefetch_completed_ = 0;
  bool stop_worker_ = false;
  std::thread prefetch_worker_;
};

}  // namespace aether
