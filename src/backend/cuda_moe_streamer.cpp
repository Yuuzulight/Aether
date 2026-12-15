#include "aether/backend/cuda_moe_streamer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "aether/backend/cuda_backend.hpp"

namespace aether {

namespace {

size_t align64(size_t n) { return (n + 63u) & ~size_t{63u}; }

void pack_expert_bytes(const TensorView& gate, const TensorView& up, const TensorView& down,
                       size_t off_gate, size_t off_up, size_t off_down, std::byte* dst) {
  std::memcpy(dst + off_gate, gate.data, gate.byte_size);
  std::memcpy(dst + off_up, up.data, up.byte_size);
  std::memcpy(dst + off_down, down.data, down.byte_size);
}

}  // namespace

Result<std::unique_ptr<CudaMoeStreamer>> CudaMoeStreamer::create(
    CudaBackend& backend, MoeConfig moe_cfg, int32_t hidden_size,
    std::vector<LayerExpertSources> layer_sources, uint64_t vram_budget_bytes,
    uint64_t ram_budget_bytes) {
  if (hidden_size <= 0 || moe_cfg.num_routed_experts <= 0 || layer_sources.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid CudaMoeStreamer configuration");
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend.context());

  auto streamer = std::unique_ptr<CudaMoeStreamer>(new CudaMoeStreamer());
  streamer->backend_ = &backend;
  streamer->moe_cfg_ = moe_cfg;
  streamer->hidden_size_ = hidden_size;
  streamer->num_layers_ = static_cast<int32_t>(layer_sources.size());

  auto s_res = drv.create_stream();
  if (!s_res) return s_res.status();
  streamer->transfer_stream_ = s_res.value();

  auto e_res = drv.create_event();
  if (!e_res) return e_res.status();
  streamer->transfer_done_ = e_res.value();

  const size_t total =
      static_cast<size_t>(streamer->num_layers_) * static_cast<size_t>(moe_cfg.num_routed_experts);
  streamer->entries_.resize(total);

  size_t max_b = 0;
  for (int32_t l = 0; l < streamer->num_layers_; ++l) {
    const auto& ls = layer_sources[static_cast<size_t>(l)];
    if (ls.experts.empty()) continue;
    if (static_cast<int32_t>(ls.experts.size()) != moe_cfg.num_routed_experts) {
      return Status::err(ErrorCode::BoundsError, "LayerExpertSources expert count mismatch");
    }
    for (int32_t e = 0; e < moe_cfg.num_routed_experts; ++e) {
      const auto& src = ls.experts[static_cast<size_t>(e)];
      ExpertEntry ent;
      ent.layer = l;
      ent.expert = e;
      ent.gate_view = src.gate_proj;
      ent.up_view = src.up_proj;
      ent.down_view = src.down_proj;
      ent.gate_dtype = src.gate_proj.dtype;
      ent.up_dtype = src.up_proj.dtype;
      ent.down_dtype = src.down_proj.dtype;
      ent.off_gate = 0;
      ent.off_up = align64(src.gate_proj.byte_size);
      ent.off_down = align64(ent.off_up + src.up_proj.byte_size);
      ent.packed_bytes = align64(ent.off_down + src.down_proj.byte_size);
      max_b = std::max(max_b, ent.packed_bytes);
      streamer->entries_[streamer->flat_id(l, e)] = std::move(ent);
    }
  }

  streamer->max_expert_bytes_ = max_b;
  const uint64_t total_model_expert_bytes = static_cast<uint64_t>(total) * max_b;
  streamer->vram_budget_bytes_ =
      (vram_budget_bytes > 0) ? std::max<uint64_t>(vram_budget_bytes, max_b)
                              : total_model_expert_bytes;
  streamer->ram_budget_bytes_ =
      (ram_budget_bytes > 0) ? ram_budget_bytes : total_model_expert_bytes;

  streamer->prefetch_worker_ =
      std::thread([raw = streamer.get()]() { raw->worker_loop(); });
  return streamer;
}

CudaMoeStreamer::~CudaMoeStreamer() {
  {
    std::lock_guard<std::mutex> plk(prefetch_mu_);
    stop_worker_ = true;
    prefetch_queue_.clear();
  }
  prefetch_cv_.notify_all();
  if (prefetch_worker_.joinable()) {
    prefetch_worker_.join();
  }

  std::lock_guard<std::mutex> lock(mu_);
  if (backend_) {
    auto& drv = CudaDriver::instance();
    drv.set_current_context(backend_->context());
    drv.stream_synchronize(backend_->stream());
    if (transfer_stream_) drv.stream_synchronize(transfer_stream_);
    for (auto& e : entries_) {
      free_vram_slot_locked(e);
      free_host_slot_locked(e);
    }
    if (transfer_done_) {
      drv.destroy_event(transfer_done_);
      transfer_done_ = nullptr;
    }
    if (transfer_stream_) {
      drv.destroy_stream(transfer_stream_);
      transfer_stream_ = nullptr;
    }
  }
}

void CudaMoeStreamer::free_host_slot_locked(ExpertEntry& e) {
  if (!e.host_ptr) return;
  if (e.host_pinned && backend_) {
    CudaDriver::instance().mem_free_host(e.host_ptr);
  } else {
    std::free(e.host_ptr);
  }
  e.host_ptr = nullptr;
  e.host_pinned = false;
  ram_used_ -= e.packed_bytes;
}

void CudaMoeStreamer::free_vram_slot_locked(ExpertEntry& e) {
  if (!e.vram_ptr) return;
  if (backend_) {
    CudaDriver::instance().mem_free(e.vram_ptr);
  }
  e.vram_ptr = 0;
  vram_used_ -= e.packed_bytes;
}

Status CudaMoeStreamer::evict_one_ram_locked() {
  for (auto it = ram_lru_.end(); it != ram_lru_.begin();) {
    --it;
    const uint64_t eid = *it;
    auto& e = entries_[eid];
    if (e.pin_count > 0) continue;
    ram_lru_.erase(it);
    e.in_lru = false;
    free_host_slot_locked(e);
    e.tier = MemoryTier::NvmeStorage;
    return Status::ok();
  }
  return Status::err(ErrorCode::OutOfMemory, "No unpinned MoE RAM experts to evict");
}

Status CudaMoeStreamer::evict_one_vram_locked() {
  auto victim_it = vram_lru_.end();
  uint64_t victim = 0;
  for (auto it = vram_lru_.end(); it != vram_lru_.begin();) {
    --it;
    if (entries_[*it].pin_count == 0) {
      victim_it = it;
      victim = *it;
      break;
    }
  }
  if (victim_it == vram_lru_.end()) {
    return Status::err(ErrorCode::OutOfMemory, "No unpinned MoE VRAM experts to evict");
  }
  vram_lru_.erase(victim_it);
  auto& e = entries_[victim];
  e.in_lru = false;

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  drv.stream_synchronize(backend_->stream());

  if (ram_budget_bytes_ >= e.packed_bytes) {
    while (ram_used_ + e.packed_bytes > ram_budget_bytes_) {
      if (!evict_one_ram_locked()) break;
    }
    if (ram_used_ + e.packed_bytes <= ram_budget_bytes_) {
      void* host_p = nullptr;
      bool pinned = false;
      auto hp = drv.mem_alloc_host(e.packed_bytes);
      if (hp) {
        host_p = hp.value();
        pinned = true;
      } else {
        host_p = std::malloc(e.packed_bytes);
      }
      if (host_p) {
        Status cp = drv.memcpy_dtoh(host_p, e.vram_ptr, e.packed_bytes);
        if (cp) {
          free_vram_slot_locked(e);
          e.host_ptr = host_p;
          e.host_pinned = pinned;
          e.tier = MemoryTier::SystemRam;
          ram_used_ += e.packed_bytes;
          ram_lru_.push_front(victim);
          e.lru_it = ram_lru_.begin();
          e.in_lru = true;
          ++d2h_evictions_;
          return Status::ok();
        }
        if (pinned) drv.mem_free_host(host_p);
        else std::free(host_p);
      }
    }
  }

  free_vram_slot_locked(e);
  e.tier = MemoryTier::NvmeStorage;
  return Status::ok();
}

Status CudaMoeStreamer::enforce_budgets_locked() {
  while (vram_used_ > vram_budget_bytes_ && !vram_lru_.empty()) {
    Status st = evict_one_vram_locked();
    if (!st) break;
  }
  while (ram_used_ > ram_budget_bytes_ && !ram_lru_.empty()) {
    Status st = evict_one_ram_locked();
    if (!st) break;
  }
  return Status::ok();
}

void CudaMoeStreamer::worker_loop() {
  auto& drv = CudaDriver::instance();
  if (backend_) drv.set_current_context(backend_->context());

  for (;;) {
    uint64_t eid = 0;
    {
      std::unique_lock<std::mutex> plk(prefetch_mu_);
      prefetch_cv_.wait(plk, [&]() { return stop_worker_ || !prefetch_queue_.empty(); });
      if (stop_worker_) return;
      eid = prefetch_queue_.front();
      prefetch_queue_.pop_front();
    }

    if (eid < entries_.size()) {
      MemoryTier cur = MemoryTier::NvmeStorage;
      TensorView g, u, d;
      size_t og = 0, ou = 0, od = 0, pb = 0;
      {
        std::lock_guard<std::mutex> lock(mu_);
        const auto& e = entries_[eid];
        cur = e.tier;
        g = e.gate_view;
        u = e.up_view;
        d = e.down_view;
        og = e.off_gate;
        ou = e.off_up;
        od = e.off_down;
        pb = e.packed_bytes;
      }

      if (cur != MemoryTier::GpuVram) {
        void* staged = nullptr;
        bool staged_pinned = false;
        if (cur == MemoryTier::NvmeStorage) {
          auto hp = drv.mem_alloc_host(pb);
          if (hp) {
            staged = hp.value();
            staged_pinned = true;
          } else {
            staged = std::malloc(pb);
          }
          if (staged) {
            pack_expert_bytes(g, u, d, og, ou, od, static_cast<std::byte*>(staged));
          }
        }

        std::lock_guard<std::mutex> lock(mu_);
        auto& e = entries_[eid];
        if (staged && e.tier == MemoryTier::NvmeStorage) {
          bytes_read_backing_ += pb;
        }
        if (e.tier != MemoryTier::GpuVram) {
          bool fit_vram = true;
          if (vram_budget_bytes_ < e.packed_bytes) {
            fit_vram = false;
          } else {
            while (vram_used_ + e.packed_bytes > vram_budget_bytes_) {
              if (!evict_one_vram_locked()) {
                fit_vram = false;
                break;
              }
            }
          }
          const void* h_src = (e.tier == MemoryTier::SystemRam && e.host_ptr) ? e.host_ptr : staged;
          if (fit_vram && h_src) {
            auto dv = drv.mem_alloc(e.packed_bytes);
            if (dv) {
              Status cp = drv.memcpy_htod_async(dv.value(), h_src, e.packed_bytes, transfer_stream_);
              if (cp) cp = drv.stream_synchronize(transfer_stream_);
              if (cp) {
                if (e.tier == MemoryTier::SystemRam) {
                  if (e.in_lru) {
                    ram_lru_.erase(e.lru_it);
                    e.in_lru = false;
                  }
                  free_host_slot_locked(e);
                }
                e.vram_ptr = dv.value();
                e.tier = MemoryTier::GpuVram;
                vram_used_ += e.packed_bytes;
                vram_lru_.push_front(eid);
                e.lru_it = vram_lru_.begin();
                e.in_lru = true;
                ++h2d_transfers_;
                bytes_h2d_ += e.packed_bytes;
              } else {
                drv.mem_free(dv.value());
              }
            }
          } else if (staged && e.tier == MemoryTier::NvmeStorage &&
                     ram_budget_bytes_ >= e.packed_bytes) {
            bool fit_ram = true;
            while (ram_used_ + e.packed_bytes > ram_budget_bytes_) {
              if (!evict_one_ram_locked()) {
                fit_ram = false;
                break;
              }
            }
            if (fit_ram) {
              e.host_ptr = staged;
              e.host_pinned = staged_pinned;
              e.tier = MemoryTier::SystemRam;
              ram_used_ += e.packed_bytes;
              ram_lru_.push_front(eid);
              e.lru_it = ram_lru_.begin();
              e.in_lru = true;
              staged = nullptr;
            }
          }
        }
        if (staged) {
          if (staged_pinned) drv.mem_free_host(staged);
          else std::free(staged);
        }
      }
    }

    {
      std::lock_guard<std::mutex> plk(prefetch_mu_);
      queued_or_inflight_.erase(eid);
      ++prefetch_completed_;
    }
    prefetch_cv_.notify_all();
  }
}

Status CudaMoeStreamer::prefetch_expert_async(int32_t layer_idx, int32_t expert_id) {
  if (layer_idx < 0 || layer_idx >= num_layers_ || expert_id < 0 ||
      expert_id >= moe_cfg_.num_routed_experts) {
    return Status::ok();
  }
  const uint64_t eid = flat_id(layer_idx, expert_id);
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (entries_[eid].tier == MemoryTier::GpuVram) return Status::ok();
  }
  {
    std::lock_guard<std::mutex> plk(prefetch_mu_);
    if (!queued_or_inflight_.insert(eid).second) return Status::ok();
    prefetch_queue_.push_back(eid);
    ++prefetch_requests_;
  }
  prefetch_cv_.notify_one();
  return Status::ok();
}

Status CudaMoeStreamer::synchronize_prefetch() {
  std::unique_lock<std::mutex> plk(prefetch_mu_);
  prefetch_cv_.wait(plk, [&]() {
    return stop_worker_ || (prefetch_queue_.empty() && queued_or_inflight_.empty());
  });
  return Status::ok();
}

Status CudaMoeStreamer::resize_budget(uint64_t new_vram_budget_bytes,
                                      uint64_t new_ram_budget_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t total_expert_bytes = static_cast<uint64_t>(entries_.size()) * max_expert_bytes_;
  vram_budget_bytes_ = (new_vram_budget_bytes > 0)
                           ? std::max<uint64_t>(new_vram_budget_bytes, max_expert_bytes_)
                           : total_expert_bytes;
  ram_budget_bytes_ = (new_ram_budget_bytes > 0) ? new_ram_budget_bytes : total_expert_bytes;
  return enforce_budgets_locked();
}

Status CudaMoeStreamer::pin_and_ensure_vram(uint64_t eid, PinnedExpertHandle& out) {
  {
    std::unique_lock<std::mutex> plk(prefetch_mu_);
    prefetch_cv_.wait(plk, [&]() {
      return stop_worker_ || queued_or_inflight_.find(eid) == queued_or_inflight_.end();
    });
  }

  std::lock_guard<std::mutex> lock(mu_);
  auto& e = entries_[eid];
  if (e.tier == MemoryTier::GpuVram && e.vram_ptr != 0) {
    ++vram_hits_;
    if (e.in_lru) vram_lru_.splice(vram_lru_.begin(), vram_lru_, e.lru_it);
    ++e.pin_count;
    out = {e.vram_ptr, e.off_gate, e.off_up, e.off_down, e.gate_dtype, e.up_dtype, e.down_dtype};
    return Status::ok();
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());

  while (vram_used_ + e.packed_bytes > vram_budget_bytes_) {
    Status st = evict_one_vram_locked();
    if (!st) return st;
  }

  auto dv = drv.mem_alloc(e.packed_bytes);
  if (!dv) return dv.status();
  const CuDevicePtr dev_ptr = dv.value();

  if (e.tier == MemoryTier::SystemRam && e.host_ptr != nullptr) {
    ++ram_hits_;
    Status cp = drv.memcpy_htod_async(dev_ptr, e.host_ptr, e.packed_bytes, transfer_stream_);
    if (cp) cp = drv.event_record(transfer_done_, transfer_stream_);
    if (cp) cp = drv.stream_synchronize(transfer_stream_);
    if (!cp) {
      drv.mem_free(dev_ptr);
      return cp;
    }
    if (e.in_lru) {
      ram_lru_.erase(e.lru_it);
      e.in_lru = false;
    }
    free_host_slot_locked(e);
  } else {
    ++nvme_misses_;
    void* host_p = nullptr;
    bool pinned = false;
    auto hp = drv.mem_alloc_host(e.packed_bytes);
    if (hp) {
      host_p = hp.value();
      pinned = true;
    } else {
      host_p = std::malloc(e.packed_bytes);
    }
    if (!host_p) {
      drv.mem_free(dev_ptr);
      return Status::err(ErrorCode::OutOfMemory, "MoE staging allocation failed");
    }
    pack_expert_bytes(e.gate_view, e.up_view, e.down_view, e.off_gate, e.off_up, e.off_down,
                      static_cast<std::byte*>(host_p));
    bytes_read_backing_ += e.packed_bytes;
    Status cp = drv.memcpy_htod_async(dev_ptr, host_p, e.packed_bytes, transfer_stream_);
    if (cp) cp = drv.stream_synchronize(transfer_stream_);
    if (pinned) drv.mem_free_host(host_p);
    else std::free(host_p);
    if (!cp) {
      drv.mem_free(dev_ptr);
      return cp;
    }
  }

  ++h2d_transfers_;
  bytes_h2d_ += e.packed_bytes;
  e.vram_ptr = dev_ptr;
  e.tier = MemoryTier::GpuVram;
  vram_used_ += e.packed_bytes;
  vram_lru_.push_front(eid);
  e.lru_it = vram_lru_.begin();
  e.in_lru = true;
  ++e.pin_count;
  out = {e.vram_ptr, e.off_gate, e.off_up, e.off_down, e.gate_dtype, e.up_dtype, e.down_dtype};
  return Status::ok();
}

void CudaMoeStreamer::unpin(uint64_t eid) {
  std::lock_guard<std::mutex> lock(mu_);
  if (eid < entries_.size() && entries_[eid].pin_count > 0) {
    --entries_[eid].pin_count;
  }
}

Status CudaMoeStreamer::forward_layer(int32_t layer_idx, CuDevicePtr d_router_gate,
                                      DType router_dtype, CuDevicePtr d_x, CuDevicePtr d_out,
                                      CuDevicePtr d_gate_buf, CuDevicePtr d_up_buf,
                                      CuDevicePtr d_swi_buf, CuDevicePtr d_exp_out_buf,
                                      CuDevicePtr d_router_logits_buf,
                                      const SharedExpertGpu* shared_expert,
                                      ExpertScheduler* scheduler) {
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());

  const uint32_t H = static_cast<uint32_t>(hidden_size_);
  const uint32_t E_tot = static_cast<uint32_t>(moe_cfg_.num_routed_experts);
  const uint32_t INTER = static_cast<uint32_t>(moe_cfg_.moe_intermediate_size);

  // 1. Router logits -> exact top-k softmax selection matching MoeRouter::route
  Status st = backend_->launch_matvec(d_router_logits_buf, d_router_gate, router_dtype, d_x, E_tot, H);
  if (!st) return st;
  std::vector<float> logits(E_tot);
  st = drv.stream_synchronize(backend_->stream());
  if (st) st = drv.memcpy_dtoh(logits.data(), d_router_logits_buf, logits.size() * sizeof(float));
  if (!st) return st;

  const float max_l = *std::max_element(logits.begin(), logits.end());
  double sum_exp = 0.0;
  std::vector<float> probs(E_tot);
  for (uint32_t i = 0; i < E_tot; ++i) {
    const float p = std::exp(logits[i] - max_l);
    probs[i] = p;
    sum_exp += static_cast<double>(p);
  }
  const float inv_sum = static_cast<float>(1.0 / sum_exp);
  for (float& p : probs) p *= inv_sum;

  const int32_t top_k = std::min(moe_cfg_.num_experts_per_tok, moe_cfg_.num_routed_experts);
  std::vector<int32_t> indices(E_tot);
  std::iota(indices.begin(), indices.end(), 0);
  std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                    [&](int32_t a, int32_t b) {
                      const float pa = probs[static_cast<size_t>(a)];
                      const float pb = probs[static_cast<size_t>(b)];
                      return pa != pb ? (pa > pb) : (a < b);
                    });

  std::vector<RoutedExpert> routed;
  routed.reserve(static_cast<size_t>(top_k));
  double top_sum = 0.0;
  for (int32_t i = 0; i < top_k; ++i) {
    const int32_t id = indices[static_cast<size_t>(i)];
    const float w = probs[static_cast<size_t>(id)];
    routed.push_back({id, w});
    top_sum += static_cast<double>(w);
  }
  if (moe_cfg_.norm_topk_prob && top_sum > 0.0) {
    const float inv_top = static_cast<float>(1.0 / top_sum);
    for (auto& r : routed) r.weight *= inv_top;
  }

  // 2. Enqueue routed experts & predictive next-layer candidates immediately on background worker
  for (const auto& r : routed) {
    (void)prefetch_expert_async(layer_idx, r.expert_id);
  }
  if (scheduler) {
    std::vector<ExpertAccessRecord> recs;
    recs.reserve(routed.size());
    for (const auto& r : routed) recs.push_back({layer_idx, r.expert_id, r.weight});
    st = scheduler->observe_routing(recs);
    if (!st) return st;
    if (layer_idx + 1 < num_layers_) {
      for (int32_t cand : scheduler->predict_next_layer(layer_idx, recs)) {
        (void)prefetch_expert_async(layer_idx + 1, cand);
      }
    }
  }

  // 3. Initialize output buffer (overlap shared_expert compute with routed H2D staging!)
  if (shared_expert && shared_expert->gate_ptr != 0) {
    const uint32_t SI = static_cast<uint32_t>(shared_expert->intermediate_size);
    st = backend_->launch_matvec(d_gate_buf, shared_expert->gate_ptr, shared_expert->gate_dtype, d_x,
                                 SI, H);
    if (st) {
      st = backend_->launch_matvec(d_up_buf, shared_expert->up_ptr, shared_expert->up_dtype, d_x, SI,
                                   H);
    }
    if (st) st = backend_->launch_swiglu(d_swi_buf, d_gate_buf, d_up_buf, SI);
    if (st) {
      st = backend_->launch_matvec(d_out, shared_expert->down_ptr, shared_expert->down_dtype,
                                   d_swi_buf, H, SI);
    }
    if (st && shared_expert->gate_scalar_ptr != 0) {
      st = backend_->launch_matvec(d_router_logits_buf, shared_expert->gate_scalar_ptr,
                                   shared_expert->gate_scalar_dtype, d_x, 1, H);
      float gval = 0.0f;
      if (st) st = drv.stream_synchronize(backend_->stream());
      if (st) st = drv.memcpy_dtoh(&gval, d_router_logits_buf, sizeof(float));
      if (st) {
        const float scale = 1.0f / (1.0f + std::exp(-gval));
        std::vector<float> tmp_shared(H);
        st = drv.memcpy_dtoh(tmp_shared.data(), d_out, H * sizeof(float));
        for (float& v : tmp_shared) v *= scale;
        if (st) st = drv.memcpy_htod(d_out, tmp_shared.data(), H * sizeof(float));
      }
    }
  } else {
    std::vector<float> zeros(H, 0.0f);
    st = drv.stream_synchronize(backend_->stream());
    if (st) st = drv.memcpy_htod(d_out, zeros.data(), zeros.size() * sizeof(float));
  }
  if (!st) return st;

  // 4. Execute routed experts, keeping active experts pinned while queued on compute stream
  const bool tight_single_slot =
      (vram_budget_bytes_ < static_cast<uint64_t>(top_k) * max_expert_bytes_);
  std::vector<uint64_t> pinned_eids;
  pinned_eids.reserve(routed.size());

  for (const auto& r : routed) {
    const uint64_t eid = flat_id(layer_idx, r.expert_id);
    PinnedExpertHandle pe{};
    st = pin_and_ensure_vram(eid, pe);
    if (!st) {
      drv.stream_synchronize(backend_->stream());
      for (uint64_t p : pinned_eids) unpin(p);
      return st;
    }

    const CuDevicePtr w_gate = pe.vram_ptr + pe.off_gate;
    const CuDevicePtr w_up = pe.vram_ptr + pe.off_up;
    const CuDevicePtr w_down = pe.vram_ptr + pe.off_down;
    st = backend_->launch_matvec(d_gate_buf, w_gate, pe.gate_dtype, d_x, INTER, H);
    if (st) st = backend_->launch_matvec(d_up_buf, w_up, pe.up_dtype, d_x, INTER, H);
    if (st) st = backend_->launch_swiglu(d_swi_buf, d_gate_buf, d_up_buf, INTER);
    if (st) st = backend_->launch_matvec(d_exp_out_buf, w_down, pe.down_dtype, d_swi_buf, H, INTER);
    if (st) st = backend_->launch_axpy(d_out, d_exp_out_buf, r.weight, H);

    if (tight_single_slot) {
      if (st) st = drv.stream_synchronize(backend_->stream());
      unpin(eid);
    } else {
      pinned_eids.push_back(eid);
    }
    if (!st) {
      drv.stream_synchronize(backend_->stream());
      for (uint64_t p : pinned_eids) unpin(p);
      return st;
    }
  }

  if (!pinned_eids.empty()) {
    st = drv.stream_synchronize(backend_->stream());
    for (uint64_t p : pinned_eids) unpin(p);
  }
  return st;
}

MoeStreamerStats CudaMoeStreamer::stats() const {
  MoeStreamerStats s;
  s.active = true;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& e : entries_) {
      if (e.tier == MemoryTier::GpuVram) ++s.vram_experts;
      else if (e.tier == MemoryTier::SystemRam) ++s.ram_experts;
      else ++s.nvme_experts;
    }
    s.vram_used_bytes = vram_used_;
    s.ram_used_bytes = ram_used_;
    s.duplicate_weight_bytes = 0;  // Strict zero cross-tier weight duplication invariant
    s.vram_hits = vram_hits_;
    s.ram_hits = ram_hits_;
    s.nvme_misses = nvme_misses_;
    s.h2d_transfers = h2d_transfers_;
    s.d2h_evictions = d2h_evictions_;
    s.bytes_h2d = bytes_h2d_;
    s.bytes_read_backing = bytes_read_backing_;
  }
  {
    std::lock_guard<std::mutex> plk(prefetch_mu_);
    s.prefetch_requests = prefetch_requests_;
    s.prefetch_completed = prefetch_completed_;
  }
  return s;
}

uint64_t CudaMoeStreamer::vram_used_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return vram_used_;
}

}  // namespace aether
