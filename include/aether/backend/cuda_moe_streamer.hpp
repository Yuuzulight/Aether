#pragma once
#include <functional>
#include "aether/model/output_lora.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <span>
#include <atomic>
#include <unordered_set>
#include <vector>

#include "aether/backend/cuda_driver.hpp"
#include "aether/backend/device.hpp"
#include "aether/backend/moe_tiles.hpp"
#include "aether/core/dtype.hpp"
#include "aether/core/thread_pool.hpp"
#include "aether/format/mmap_file.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/model/moe.hpp"
#include "aether/scheduler/expert_scheduler.hpp"

namespace aether {

class CudaBackend;
class GgufFile;

// Except for the private AQ2 tag, nonzero types select the packed GGML layout (AQ4_0/AQ8_0 use Q4_0/Q8_0).
struct ExpertTypes {
  static constexpr uint32_t aq2 = 0x80000002u;
  uint32_t gate = 0, up = 0, down = 0;
};

struct ExpertSourceSpec {
  TensorView gate_proj;
  TensorView up_proj;
  TensorView down_proj;
  ExpertTypes types;
};

struct LayerExpertSources {
  std::vector<ExpertSourceSpec> experts;
};

// Host-only views borrow the GGUF mapping. No CUDA context or weight expansion required.
Result<std::vector<LayerExpertSources>> load_gguf_experts(
    const GgufFile& gguf, const MoeConfig& cfg, int32_t hidden, int32_t layers);

struct SharedExpertGpu {
  std::function<Status(Projection, CuDevicePtr, CuDevicePtr, uint32_t, uint32_t)> adapt;
  CuDevicePtr gate_ptr = 0;
  CuDevicePtr up_ptr = 0;
  CuDevicePtr down_ptr = 0;
  CuDevicePtr gate_scalar_ptr = 0;
  DType gate_dtype = DType::F32;
  DType up_dtype = DType::F32;
  DType down_dtype = DType::F32;
  DType gate_scalar_dtype = DType::F32;
  uint32_t gate_scalar_type = 0;
  int32_t intermediate_size = 0;
  ExpertTypes types;
};

struct VerificationStats {
  uint64_t batches = 0;
  uint64_t h2d = 0;
  uint64_t bytes = 0;
  uint64_t serial_h2d_estimate = 0;
  uint64_t dropped_experts = 0;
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
  uint64_t bytes_aq2 = 0, bytes_aq4 = 0, bytes_other = 0, bytes_padding = 0;
  uint64_t prefetch_hits = 0, prefetch_misses = 0, prefetch_unused = 0;
  uint64_t prefetch_skipped = 0, prefetch_submitted = 0;
  uint64_t prefetch_requests = 0;
  uint64_t prefetch_completed = 0;
  // Requested page-locked storage, including empty slots and router scratch.
  uint64_t pinned_host_bytes = 0;
  uint64_t positional_stages = 0;
};

// Dynamic 3-tier CUDA MoE expert streaming cache (VRAM / System RAM / mmap-NVMe backing)
// with zero weight duplication, pin-safe eviction, async H2D prefetching, and live resizing.
class CudaMoeStreamer {
 public:
  // Borrowed tensor views require the mapping to outlive this streamer.
  static Result<std::unique_ptr<CudaMoeStreamer>> create_from_gguf(
      CudaBackend& backend, MoeConfig cfg, int32_t hidden, int32_t layers,
      const GgufFile& gguf, uint64_t vram, uint64_t ram);
  const std::vector<int32_t>& previous_route(int layer) const { return previous_routes_[layer]; }
  static Result<std::unique_ptr<CudaMoeStreamer>> create(
      CudaBackend& backend, MoeConfig moe_cfg, int32_t hidden_size,
      std::vector<LayerExpertSources> layer_sources, uint64_t vram_budget_bytes,
      uint64_t ram_budget_bytes);

  ~CudaMoeStreamer();
  CudaMoeStreamer(const CudaMoeStreamer&) = delete;
  CudaMoeStreamer& operator=(const CudaMoeStreamer&) = delete;

  Status prefetch_experts(int32_t layer_idx, std::span<const int32_t> expert_ids);
  void cancel_prefetch();
  Status prefetch_expert_async(int32_t layer_idx, int32_t expert_id);
  Status synchronize_prefetch();
  Status resize_budget(uint64_t new_vram_budget_bytes, uint64_t new_ram_budget_bytes);

  MoePrefillWindow begin_prefill() const;
  Status forward_layer(int32_t layer_idx, CuDevicePtr d_router_gate, DType router_dtype,
                       CuDevicePtr d_x, CuDevicePtr d_out, CuDevicePtr d_gate_buf,
                       CuDevicePtr d_up_buf, CuDevicePtr d_swi_buf, CuDevicePtr d_exp_out_buf,
                       CuDevicePtr d_router_logits_buf, const SharedExpertGpu* shared_expert,
                       ExpertScheduler* scheduler, uint32_t router_type = 0, uint32_t batch = 1,
                       VerificationStats* verification = nullptr, uint32_t cap = 0,
                       std::vector<int32_t>* predictions = nullptr,
                       bool replay_tiles = false, MoePrefillWindow window = {});

  MoeStreamerStats stats() const;
  uint64_t vram_used_bytes() const;
  size_t slot_bytes() const { return max_expert_bytes_; }

 private:
  struct ExpertEntry {
    int32_t layer = 0;
    int32_t expert = 0;
    // Shapes are validated at creation. Keep only the fields used by staging.
    struct ProjectionView {
      const std::byte* data = nullptr;
      size_t byte_size = 0;
      DType dtype = DType::F32;
    };
    struct {
      ProjectionView gate_proj, up_proj, down_proj;
      ExpertTypes types;
    } source;
    size_t off_gate = 0;
    size_t off_up = 0;
    size_t off_down = 0;
    size_t packed_bytes = 0;

    MemoryTier tier = MemoryTier::NvmeStorage;
    size_t slot = 0;
    uint64_t last_use = 0;
    uint64_t reuse_rank = 0;
  };

  CudaMoeStreamer() = default;
  uint64_t flat_id(int32_t layer, int32_t expert) const {
    return static_cast<uint64_t>(layer) * static_cast<uint64_t>(moe_cfg_.num_routed_experts) +
           static_cast<uint64_t>(expert);
  }
  struct DemandRead {
    CudaMoeStreamer& owner;
    uint64_t id = empty;
    std::byte* dst = nullptr;
    bool ok = false;
    bool finish(uint64_t expected);
    ~DemandRead() { finish(empty); }
  };
  DemandRead* demand_ = nullptr;  // Published under prefetch_mu_.
  void worker_loop();
  static constexpr uint64_t empty = UINT64_MAX;
  struct DeviceSlot {
    CuDevicePtr ptr = 0;
    CuEvent consumed = nullptr;
    CuEvent ready = nullptr;
    bool allocation_start = true;
    bool predicted = false;
    uint64_t owner = empty;
  };
  struct HostSlot {
    void* ptr = nullptr;
    CuEvent dma_done = nullptr;
    uint64_t owner = empty;
  };
  std::vector<DeviceSlot> device_;
  std::vector<HostSlot> host_;
  size_t next_host_ = 0;
  bool staging_only_ = false;
  uint64_t clock_ = 0;
  float* logits_ = nullptr;
  CuEvent router_done_ = nullptr;
  Status resize_slots_locked(size_t devices, size_t hosts);
  std::unique_ptr<ThreadPool> projection_reads_;
  MmapFile::Reader down_reader_, up_reader_;
  std::unique_ptr<ThreadPool> decode_reads_;
  MmapFile::Reader mapped_source_;  // Same lifetime as the borrowed expert views.
  bool reuse_cache_ = false;
  bool read_expert(const ExpertEntry& e, std::byte* dst, bool decode = false);
  Status ensure_locked(uint64_t eid, bool speculative = false, size_t uses = 1,
                       MoePrefillWindow window = {}, uint64_t protect = UINT64_MAX,
                       DemandRead* pending = nullptr);
  size_t take_host_locked();
  CudaBackend* backend_ = nullptr;
  MoeConfig moe_cfg_{};
  int32_t hidden_size_ = 0;
  int32_t num_layers_ = 0;
  uint64_t ram_budget_bytes_ = 0;
  size_t max_expert_bytes_ = 0;

  CuStream transfer_stream_ = nullptr;
  MoeStreamerStats counters_;
  std::atomic<int32_t> active_layer_{-1};
  std::atomic<uint64_t> generation_{0};
  // Optional caller-owned timing events for isolated profiling.
  friend struct MoeTransferProbe;
  CuEvent profile_start_ = nullptr, profile_end_ = nullptr;

  mutable std::mutex mu_;
  std::vector<ExpertEntry> entries_;
  uint64_t vram_used_ = 0;
  uint64_t ram_used_ = 0;
  uint64_t vram_hits_ = 0;
  uint64_t ram_hits_ = 0;
  uint64_t nvme_misses_ = 0;
  uint64_t h2d_transfers_ = 0;
  uint64_t d2h_evictions_ = 0;
  uint64_t bytes_h2d_ = 0;
  uint64_t bytes_read_backing_ = 0;

  std::vector<std::vector<int32_t>> previous_routes_;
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
