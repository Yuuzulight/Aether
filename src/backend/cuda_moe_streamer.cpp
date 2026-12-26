#include "aether/backend/projection_reads.hpp"
#include "aether/backend/cuda_moe_streamer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <span>

#include "aether/backend/cuda_backend.hpp"

namespace aether {

static_assert(ExpertTypes::aq2 == static_cast<uint32_t>(GgmlType::AQ2_0));

namespace {

size_t align64(size_t n) { return (n + 63u) & ~size_t{63u}; }

bool valid_projection(const TensorView& v, uint32_t type, int32_t rows, int32_t cols) {
  if (v.empty() || rows <= 0 || cols <= 0) return false;
  size_t row_bytes;
  if (!type) {
    if (v.dtype != DType::F32 && v.dtype != DType::F16 && v.dtype != DType::BF16) return false;
    row_bytes = dtype_size(v.dtype) * cols;
  } else {
    if (v.dtype != DType::U8) return false;
    if (type == ExpertTypes::aq2) {
      if (cols % 32) return false;
      row_bytes = size_t(cols / 32) * 12;
    } else switch (static_cast<GgmlType>(type)) {
      case GgmlType::MXFP4:
        if (cols % 32) return false;
        row_bytes = size_t(cols / 32) * 17;
        break;
      case GgmlType::Q4_0:
      case GgmlType::Q8_0:
        if (cols % 32) return false;
        row_bytes = size_t(cols / 32) * (type == uint32_t(GgmlType::Q4_0) ? 18 : 34);
        break;
      case GgmlType::Q4_K:
      case GgmlType::Q5_K:
      case GgmlType::Q6_K:
        if (cols % 256) return false;
        row_bytes = size_t(cols / 256) * (type == uint32_t(GgmlType::Q4_K) ? 144 :
                                          type == uint32_t(GgmlType::Q5_K) ? 176 : 210);
        break;
      default: return false;
    }
  }
  return v.byte_size % rows == 0 && v.byte_size / rows == row_bytes;
}

void pack_expert_bytes(const auto& gate, const auto& up, const auto& down,
                       size_t off_gate, size_t off_up, size_t off_down, std::byte* dst) {
  std::memcpy(dst + off_gate, gate.data, gate.byte_size);
  std::memcpy(dst + off_up, up.data, up.byte_size);
  std::memcpy(dst + off_down, down.data, down.byte_size);
}

}  // namespace

Result<std::unique_ptr<CudaMoeStreamer>> CudaMoeStreamer::create_from_gguf(
    CudaBackend& backend, MoeConfig cfg, int32_t h, int32_t layers,
    const GgufFile& gguf, uint64_t vram, uint64_t ram) {
  auto sources = load_gguf_experts(gguf, cfg, h, layers);
  if (!sources) return sources.status();
  auto result = create(backend, cfg, h, std::move(sources.value()), vram, ram);
  const char* stage = std::getenv("AETHER_MOE_PREAD");
  if (result && stage && std::strcmp(stage, "1") == 0)
    result.value()->mapped_source_ = gguf.positional_reader();
  const char* parallel = std::getenv("AETHER_MOE_PARALLEL_PREAD");
  if (result && result.value()->mapped_source_.available() && parallel &&
      std::strcmp(parallel, "1") == 0)
    result.value()->projection_reads_ = std::make_unique<ThreadPool>(3);
  if (result && result.value()->staging_only_ && !result.value()->projection_reads_)
    result.value()->down_reader_ = result.value()->mapped_source_.concurrent_reader();
  if (result && result.value()->down_reader_.available()) {
    auto& streamer = *result.value();
    streamer.up_reader_ = streamer.mapped_source_.concurrent_reader();
    if (streamer.up_reader_.available()) {
      try {
        streamer.decode_reads_ = std::make_unique<ThreadPool>(3);
      } catch (const std::system_error&) {
        // The prefetch worker can also perform all reads sequentially.
      }
    }
  }
  return result;
}

Result<std::vector<LayerExpertSources>> load_gguf_experts(
    const GgufFile& gguf, const MoeConfig& cfg, int32_t h, int32_t layers) {
  const int m = cfg.moe_intermediate_size, n = cfg.num_routed_experts;
  if (layers <= 0 || h <= 0 || m <= 0 || n <= 0 || size_t(layers) > gguf.tensor_count())
    return Status::err(ErrorCode::InvalidArgument, "Invalid GGUF MoE dimensions");
  std::vector<LayerExpertSources> sources(layers);
  for (int l = 0; l < layers; ++l) {
    const auto p = "blk." + std::to_string(l) + ".";
    const auto* router = gguf.find_tensor(p + "ffn_gate_inp.weight");
    if (!router) {
      if (gguf.find_tensor(p + "ffn_down_exps.weight") ||
          gguf.find_tensor(p + "ffn_gate_up_exps.weight") ||
          gguf.find_tensor(p + "ffn_gate_exps.weight") || gguf.find_tensor(p + "ffn_up_exps.weight"))
        return Status::err(ErrorCode::BoundsError, "GGUF expert slab without router");
      continue;
    }
    if (router->dims != std::vector<int64_t>{h, n})
      return Status::err(ErrorCode::BoundsError, "Invalid GGUF router shape");
    auto& experts = sources[l].experts;

    // GGML ne0 is contiguous. Each ne2 slice is one complete packed matrix.
    auto split = [&](const std::string& name, int rows, int cols,
                     TensorView ExpertSourceSpec::*view, uint32_t ExpertTypes::*format, int parts = 1, int part = 0) -> Status {
      const auto* info = gguf.find_tensor(p + name);
      if (!info || info->dims != std::vector<int64_t>{cols, int64_t(rows) * parts, n})
        return Status::err(ErrorCode::BoundsError, "Missing or invalid GGUF slab: " + p + name);
      auto raw = gguf.tensor_bytes(p + name);
      if (!raw) return raw.status();
      if (info->offset % gguf.alignment() || raw.value().size() % n || raw.value().size() / n % parts)
        return Status::err(ErrorCode::BoundsError, "Uneven GGUF expert slab");
      const size_t stride = raw.value().size() / n / parts;
      DType dtype = DType::U8;
      switch (static_cast<GgmlType>(info->type)) {
        case GgmlType::F32: dtype = DType::F32; break;
        case GgmlType::F16: dtype = DType::F16; break;
        case GgmlType::BF16: dtype = DType::BF16; break;
        default: break;  // Streamer validates packed type and row size.
      }
      TensorView first{raw.value().data(), stride, {rows, cols}, dtype};
      const uint32_t packed = dtype == DType::U8 ? info->type : 0;
      if (!valid_projection(first, packed, rows, cols))
        return Status::err(ErrorCode::InvalidArgument, "Unsupported GGUF expert layout: " + name);
      if (experts.empty()) experts.resize(n);
      for (size_t i = 0; i < experts.size(); ++i) {
        experts[i].*view = {raw.value().data() + (i * parts + part) * stride, stride, {rows, cols}, dtype};
        experts[i].types.*format = packed;
      }
      return Status::ok();
    };
    Status st;
    if (gguf.find_tensor(p + "ffn_gate_up_exps.weight")) {
      if (gguf.find_tensor(p + "ffn_gate_exps.weight") || gguf.find_tensor(p + "ffn_up_exps.weight"))
        return Status::err(ErrorCode::InvalidArgument, "Ambiguous GGUF gate/up layout");
      st = split("ffn_gate_up_exps.weight", m, h, &ExpertSourceSpec::gate_proj, &ExpertTypes::gate, 2, 0);
      if (st) st = split("ffn_gate_up_exps.weight", m, h, &ExpertSourceSpec::up_proj, &ExpertTypes::up, 2, 1);
    } else {
      st = split("ffn_gate_exps.weight", m, h, &ExpertSourceSpec::gate_proj, &ExpertTypes::gate);
      if (st) st = split("ffn_up_exps.weight", m, h, &ExpertSourceSpec::up_proj, &ExpertTypes::up);
    }
    if (st) st = split("ffn_down_exps.weight", h, m, &ExpertSourceSpec::down_proj, &ExpertTypes::down);
    if (!st) return st;
  }
  return sources;
}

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
  streamer->previous_routes_.resize(layer_sources.size());
  const char* staging = std::getenv("AETHER_MOE_STAGING_ONLY");
  streamer->staging_only_ = staging && std::strcmp(staging, "1") == 0;
  const char* reuse = std::getenv("AETHER_MOE_REUSE_RANK");
  streamer->reuse_cache_ = reuse && std::strcmp(reuse, "1") == 0;
  streamer->num_layers_ = static_cast<int32_t>(layer_sources.size());

  auto s_res = drv.create_stream();
  if (!s_res) return s_res.status();
  streamer->transfer_stream_ = s_res.value();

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
      const int32_t inter = moe_cfg.moe_intermediate_size;
      if (!valid_projection(src.gate_proj, src.types.gate, inter, hidden_size) ||
          !valid_projection(src.up_proj, src.types.up, inter, hidden_size) ||
          !valid_projection(src.down_proj, src.types.down, hidden_size, inter))
        return Status::err(ErrorCode::InvalidArgument, "Invalid MoE projection layout");
      const auto view = [](const TensorView& t) {
        return ExpertEntry::ProjectionView{t.data, t.byte_size, t.dtype};
      };
      ent.source = {view(src.gate_proj), view(src.up_proj), view(src.down_proj), src.types};
      ent.off_gate = 0;
      ent.off_up = align64(src.gate_proj.byte_size);
      ent.off_down = align64(ent.off_up + src.up_proj.byte_size);
      ent.packed_bytes = align64(ent.off_down + src.down_proj.byte_size);
      max_b = std::max(max_b, ent.packed_bytes);
      streamer->entries_[streamer->flat_id(l, e)] = std::move(ent);
    }
  }

  streamer->max_expert_bytes_ = max_b;
  if (!max_b) return Status::err(ErrorCode::InvalidArgument, "No MoE experts");
  auto logits = drv.mem_alloc_host(64ull * moe_cfg.num_routed_experts * sizeof(float));
  if (!logits) return logits.status();
  streamer->logits_ = static_cast<float*>(logits.value());
  auto router_done = drv.create_event();
  if (!router_done) return router_done.status();
  streamer->router_done_ = router_done.value();
  Status st = streamer->resize_budget(vram_budget_bytes, ram_budget_bytes);
  if (!st) return st;

  streamer->prefetch_worker_ =
      std::thread([raw = streamer.get()]() { raw->worker_loop(); });
  return streamer;
}

CudaMoeStreamer::~CudaMoeStreamer() {
  {
    std::lock_guard<std::mutex> plk(prefetch_mu_);
    stop_worker_ = true;
    ++generation_;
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
    resize_slots_locked(0, 0);
    if (logits_) drv.mem_free_host(logits_);
    if (router_done_) drv.destroy_event(router_done_);
    if (transfer_stream_) {
      drv.destroy_stream(transfer_stream_);
      transfer_stream_ = nullptr;
    }
  }
}

Status CudaMoeStreamer::resize_slots_locked(size_t devices, size_t hosts) {
  auto& drv = CudaDriver::instance();
  // A cut through a slab retires its remaining entries too. Rebuild the
  // short tail below after freeing the slab, never exceeding the budget.
  bool inside_slab = false;
  while (device_.size() > devices || inside_slab) {
    auto& slot = device_.back();
    if (slot.owner != empty) entries_[slot.owner].tier = MemoryTier::NvmeStorage;
    inside_slab = !slot.allocation_start;
    if (!inside_slab) drv.mem_free(slot.ptr);
    if (slot.predicted) ++counters_.prefetch_unused;
    if (!staging_only_) drv.destroy_event(slot.ready);
    drv.destroy_event(slot.consumed);
    device_.pop_back();
    vram_used_ = device_.size() * max_expert_bytes_;
  }
  // Keep a standalone minimum slot even if regrowth fails. Pack only
  // aligned staging-only slots to reduce per-allocation driver overhead.
  while (device_.size() < devices) {
    // Larger slabs reduce driver allocation overhead for large staging caches.
    constexpr size_t slab = 256;
    size_t count = 1;
    if (staging_only_ && !device_.empty() && max_expert_bytes_ % 256 == 0 &&
        max_expert_bytes_ <= (512u << 20) / slab)
      count = std::min<size_t>(slab, devices - device_.size());
    auto ptr = drv.mem_alloc(count * max_expert_bytes_);
    if (!ptr && count > 1) {
      count = 1;
      ptr = drv.mem_alloc(max_expert_bytes_);
    }
    if (!ptr) return ptr.status();
    // Publish only complete groups so an event failure cannot leave an
    // unaccounted tail in a partially populated allocation.
    DeviceSlot group[slab];
    for (size_t i = 0; i < count; ++i) {
      auto consumed = drv.create_event();
      if (consumed) {
        // A staging-only slot changes ownership in stream order. One
        // event alternates between upload and consumption. ready is a
        // non-owning alias until the first compute wait has been issued.
        if (staging_only_) {
          group[i] = {ptr.value() + i * max_expert_bytes_, consumed.value(), nullptr, i == 0};
          continue;
        }
        auto ready = drv.create_event();
        if (ready) {
          group[i] = {ptr.value() + i * max_expert_bytes_, consumed.value(), ready.value(), i == 0};
          continue;
        }
        drv.destroy_event(consumed.value());
        consumed = ready.status();
      }
      for (size_t j = 0; j < i; ++j) {
        drv.destroy_event(group[j].consumed);
        if (!staging_only_) drv.destroy_event(group[j].ready);
      }
      drv.mem_free(ptr.value());
      return consumed.status();
    }
    device_.insert(device_.end(), group, group + count);
    vram_used_ = device_.size() * max_expert_bytes_;
  }
  while (host_.size() < hosts) {
    auto event = drv.create_event();
    if (!event) return event.status();
    auto ptr = drv.mem_alloc_host(max_expert_bytes_);
    if (!ptr) {
      drv.destroy_event(event.value());
      return ptr.status();
    }
    host_.push_back({ptr.value(), event.value()});
  }
  while (host_.size() > hosts) {
    auto& slot = host_.back();
    if (slot.owner != empty) {
      auto& e = entries_[slot.owner];
      e.tier = MemoryTier::NvmeStorage;
      ram_used_ -= e.packed_bytes;
    }
    drv.mem_free_host(slot.ptr);
    drv.destroy_event(slot.dma_done);
    host_.pop_back();
  }
  next_host_ = 0;
  vram_used_ = devices * max_expert_bytes_;
  return Status::ok();
}

size_t CudaMoeStreamer::take_host_locked() {
  const size_t i = next_host_;
  next_host_ = (i + 1) % host_.size();
  auto& slot = host_[i];
  if (slot.owner != empty) {
    auto& old = entries_[slot.owner];
    old.tier = MemoryTier::NvmeStorage;
    ram_used_ -= old.packed_bytes;
    slot.owner = empty;
  }
  return i;
}

MoePrefillWindow CudaMoeStreamer::begin_prefill() const {
  if (!reuse_cache_) return {};
  std::lock_guard<std::mutex> lock(mu_);
  return {true, clock_};
}

bool CudaMoeStreamer::read_expert(const ExpertEntry& e, std::byte* dst, bool decode) {
  const ExpertEntry::ProjectionView* views[] = {
      &e.source.gate_proj, &e.source.up_proj, &e.source.down_proj};
  const size_t offsets[] = {e.off_gate, e.off_up, e.off_down};
  const MmapFile::Reader* readers[] = {&mapped_source_, &up_reader_, &down_reader_};
  auto* pool = decode ? decode_reads_.get() : projection_reads_.get();
  return mapped_source_.available() && read_projections(pool, [&](size_t i) {
    const auto& reader = decode && pool ? *readers[i] : mapped_source_;
    return reader.read(views[i]->data, {dst + offsets[i], views[i]->byte_size});
  });
}

Status CudaMoeStreamer::ensure_locked(uint64_t eid, bool speculative, size_t uses,
                                      MoePrefillWindow window, uint64_t protect, DemandRead* pending) {
  auto& e = entries_[eid];
  if (!e.packed_bytes) return Status::err(ErrorCode::InvalidArgument, "Missing expert");
  if (!speculative) {
    e.last_use = ++clock_;
    if (window.active) {
      if (window.decode)
        e.reuse_rank = clock_;
      else if (window.full)
        e.reuse_rank = window.start_tick + uses;
      else
        e.reuse_rank = moe_reuse_rank(clock_, uses, device_.size());
    }
  }
  if (e.tier == MemoryTier::GpuVram) return Status::ok();

  auto& drv = CudaDriver::instance();
  MoeVictimScan victim{device_.size()};
  for (size_t i = 0; i < device_.size(); ++i) {
    const auto id = device_[i].owner;
    if (id == empty) {
      victim.index = i;
      break;
    }
    if (id == protect) continue;
    if (speculative && (entries_[id].layer == active_layer_ ||
                        !drv.event_ready(device_[i].consumed) ||
                        (!staging_only_ && !drv.event_ready(device_[i].ready)))) continue;
    const auto& resident = entries_[id];
    victim.consider(i, window.victim_key(resident.last_use, resident.reuse_rank));
  }
  // Overlap victim selection with the read. A previous eviction may have
  // changed the first miss, so drain even a mismatched writer before reuse.
  const bool staged_ahead = pending && pending->finish(eid);
  const size_t index = victim.index;
  if (index == device_.size()) {
    if (speculative) return Status::ok();
    return Status::err(ErrorCode::BoundsError, "No available expert slot");
  }
  auto& slot = device_[index];
  // Same-stream DMA is ordered. Only CPU writes into the ring need a host fence.
  const bool cached = e.tier == MemoryTier::SystemRam;
  if (speculative && !cached) {
    // Never wait on a busy staging buffer for a prediction.
    size_t n = 0;
    while (n < host_.size() && !drv.event_ready(host_[next_host_].dma_done)) {
      next_host_ = (next_host_ + 1) % host_.size();
      ++n;
    }
    if (n == host_.size()) return Status::ok();
  }
  const size_t source = cached ? e.slot : take_host_locked();
  auto& host = host_[source];
  if (!cached) {
    // Read-ahead already verified the DMA fence under the same ring lock.
    Status st = (speculative || staged_ahead) ? Status::ok() : drv.event_synchronize(host.dma_done);
    if (!st) return st;
    auto* dst = static_cast<std::byte*>(host.ptr);
    const bool staged = staged_ahead || read_expert(e, dst);
    if (staged) {
      ++counters_.positional_stages;
    } else {
      pack_expert_bytes(e.source.gate_proj, e.source.up_proj, e.source.down_proj,
                        e.off_gate, e.off_up, e.off_down, dst);
    }
    bytes_read_backing_ += e.packed_bytes;
    ++nvme_misses_;
  } else {
    ++ram_hits_;
  }

  if (slot.owner != empty) {
    // Speculation already queried this fence under the same cache lock.
    Status st = speculative ? Status::ok() : drv.stream_wait_event(transfer_stream_, slot.consumed);
    if (!st) return st;
    auto& old = entries_[slot.owner];
    if (!staging_only_ && !speculative && !window.full && !window.decode &&
        host_.size() > 1 && ram_budget_bytes_ >= old.packed_bytes) {
      if (next_host_ == source) next_host_ = (source + 1) % host_.size();
      const size_t target = take_host_locked();
      auto& dst = host_[target];
      st = drv.memcpy_dtoh_async(dst.ptr, slot.ptr, old.packed_bytes, transfer_stream_);
      if (!st) return st;
      st = drv.event_record(dst.dma_done, transfer_stream_);
      if (!st) {
        drv.stream_synchronize(transfer_stream_);
        return st;
      }
      dst.owner = slot.owner;
      old.slot = target;
      old.tier = MemoryTier::SystemRam;
      ram_used_ += old.packed_bytes;
      ++d2h_evictions_;
    } else {
      old.tier = MemoryTier::NvmeStorage;
    }
    if (slot.predicted) ++counters_.prefetch_unused;
    slot.predicted = false;
    slot.owner = empty;
  }
  if (profile_start_) {
    Status timed = drv.event_record(profile_start_, transfer_stream_);
    if (!timed) return timed;
  }
  Status st = drv.memcpy_htod_async(slot.ptr, host.ptr, e.packed_bytes, transfer_stream_);
  if (!st) return st;
  if (profile_end_) st = drv.event_record(profile_end_, transfer_stream_);
  ++h2d_transfers_;
  bytes_h2d_ += e.packed_bytes;
  auto count = [&](uint32_t type, size_t bytes) {
    if (type == ExpertTypes::aq2) counters_.bytes_aq2 += bytes;
    else if (type == uint32_t(GgmlType::Q4_0)) counters_.bytes_aq4 += bytes;
    else counters_.bytes_other += bytes;
  };
  const auto& src = e.source;
  count(src.types.gate, src.gate_proj.byte_size);
  count(src.types.up, src.up_proj.byte_size);
  count(src.types.down, src.down_proj.byte_size);
  counters_.bytes_padding += e.packed_bytes - src.gate_proj.byte_size -
                             src.up_proj.byte_size - src.down_proj.byte_size;
  if (st) st = drv.event_record(host.dma_done, transfer_stream_);
  // A queued CUDA wait captures the prior record, even if this upload
  // re-records the same event before the consumer has completed.
  if (staging_only_) slot.ready = slot.consumed;
  if (st) st = drv.event_record(slot.ready, transfer_stream_);
  if (!st) {
    drv.stream_synchronize(transfer_stream_);
    return st;
  }
  if (cached) {
    host.owner = empty;
    ram_used_ -= e.packed_bytes;
  }
  slot.owner = eid;
  e.slot = index;
  e.tier = MemoryTier::GpuVram;
  slot.predicted = speculative;
  if (speculative) {
    e.last_use = ++clock_;
    e.reuse_rank = e.last_use;
    ++counters_.prefetch_submitted;
  }
  return Status::ok();
}

bool CudaMoeStreamer::DemandRead::finish(uint64_t expected) {
  if (id == empty) return false;
  std::unique_lock lock(owner.prefetch_mu_);
  owner.prefetch_cv_.wait(lock, [&] { return !owner.demand_; });
  const bool matched = ok && id == expected;
  id = empty;
  return matched;
}

void CudaMoeStreamer::worker_loop() {
  auto& drv = CudaDriver::instance();
  if (backend_) drv.set_current_context(backend_->context());

  for (;;) {
    uint64_t eid = 0, generation = 0;
    {
      std::unique_lock<std::mutex> plk(prefetch_mu_);
      prefetch_cv_.wait(plk, [&]() { return stop_worker_ || demand_ || !prefetch_queue_.empty(); });
      if (demand_) {
        auto* job = demand_;
        plk.unlock();
        job->ok = read_expert(entries_[job->id], job->dst, true);
        plk.lock();
        demand_ = nullptr;
        prefetch_cv_.notify_all();
        continue;
      }
      if (stop_worker_) return;
      generation = generation_;
      eid = prefetch_queue_.front();
      prefetch_queue_.pop_front();
    }

    {
      std::lock_guard<std::mutex> lock(mu_);
      const auto before = h2d_transfers_;
      if (generation == generation_) (void)ensure_locked(eid, true);
      if (before == h2d_transfers_) ++counters_.prefetch_skipped;
    }
    {
      std::lock_guard<std::mutex> plk(prefetch_mu_);
      queued_or_inflight_.erase(eid);
      ++prefetch_completed_;
    }
    prefetch_cv_.notify_all();
  }
}

void CudaMoeStreamer::cancel_prefetch() {
  std::lock_guard<std::mutex> lock(prefetch_mu_);
  ++generation_;
  prefetch_completed_ += prefetch_queue_.size();  // Retire canceled requests too.
  for (auto id : prefetch_queue_) queued_or_inflight_.erase(id);
  prefetch_queue_.clear();
  prefetch_cv_.notify_all();
}

Status CudaMoeStreamer::prefetch_experts(int32_t layer, std::span<const int32_t> ids) {
  if (layer < 0 || layer >= num_layers_ || ids.empty()) return Status::ok();
  // Enqueue atomically with respect to cancellation and duplicate suppression.
  // No cache lock, host staging, or CUDA calls on the requesting thread.
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    if (stop_worker_) return Status::ok();
    for (auto id : ids) {
      if (id < 0 || id >= moe_cfg_.num_routed_experts) continue;
      const auto eid = flat_id(layer, id);
      if (!entries_[eid].packed_bytes || !queued_or_inflight_.insert(eid).second) continue;
      prefetch_queue_.push_back(eid);
      ++prefetch_requests_;
    }
  }
  prefetch_cv_.notify_one();
  return Status::ok();
}

Status CudaMoeStreamer::prefetch_expert_async(int32_t layer_idx, int32_t expert_id) {
  return prefetch_experts(layer_idx, {&expert_id, 1});
}

Status CudaMoeStreamer::synchronize_prefetch() {
  std::unique_lock<std::mutex> plk(prefetch_mu_);
  prefetch_cv_.wait(plk, [&]() {
    return stop_worker_ || (prefetch_queue_.empty() && queued_or_inflight_.empty());
  });
  plk.unlock();
  std::lock_guard<std::mutex> lock(mu_);
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  return drv.stream_synchronize(transfer_stream_);
}

Status CudaMoeStreamer::resize_budget(uint64_t new_vram_budget_bytes,
                                      uint64_t new_ram_budget_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());
  const size_t count = std::count_if(entries_.begin(), entries_.end(),
                                     [](const auto& e) { return e.packed_bytes != 0; });
  auto capacity = [&](uint64_t budget) {
    return budget ? std::clamp<size_t>(budget / max_expert_bytes_, 1, count) : count;
  };
  const size_t devices = capacity(new_vram_budget_bytes);
  // Bound page-locked memory even for unlimited RAM. One scratch slot is mandatory.
  // Without a host cache, alternate two slots to overlap packing with DMA.
  const size_t hosts = std::min<size_t>(capacity(new_ram_budget_bytes), staging_only_ ? 2 : 8);
  const size_t old_devices = device_.size(), old_hosts = host_.size();
  if (devices < old_devices || hosts < old_hosts) {
    Status st = drv.stream_synchronize(backend_->stream());
    if (st) st = drv.stream_synchronize(transfer_stream_);
    if (!st) return st;
  }
  Status st = resize_slots_locked(devices, hosts);
  if (!st) {
    resize_slots_locked(old_devices, old_hosts);
    return st;
  }
  ram_budget_bytes_ = new_ram_budget_bytes ? new_ram_budget_bytes : hosts * max_expert_bytes_;
  return Status::ok();
}

Status CudaMoeStreamer::forward_layer(int32_t layer_idx, CuDevicePtr d_router_gate,
                                      DType router_dtype, CuDevicePtr d_x, CuDevicePtr d_out,
                                      CuDevicePtr d_gate_buf, CuDevicePtr d_up_buf,
                                      CuDevicePtr d_swi_buf, CuDevicePtr d_exp_out_buf,
                                      CuDevicePtr d_router_logits_buf,
                                      const SharedExpertGpu* shared_expert,
                                      ExpertScheduler* scheduler, uint32_t router_type, uint32_t batch,
                                      VerificationStats* verification, uint32_t cap,
                                      std::vector<int32_t>* predictions, bool replay_tiles,
                                      MoePrefillWindow window) {
  if (verification) replay_tiles = false;
  if (verification) window = {};
  if (!reuse_cache_) window.active = false;
  if (!batch || (batch > 64 && !(window.full && replay_tiles)))
    return Status::err(ErrorCode::InvalidArgument, "Invalid MoE batch");
  if (window.full && !moe_batch_fits(batch, size_t(hidden_size_) *
                                            std::max(1, moe_cfg_.num_experts_per_tok)))
    return Status::err(ErrorCode::BoundsError, "MoE result scratch exceeds index range");
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend_->context());

  if (layer_idx < 0 || layer_idx >= num_layers_)
    return Status::err(ErrorCode::BoundsError, "Invalid MoE layer");
  const uint32_t H = static_cast<uint32_t>(hidden_size_);
  const uint32_t E_tot = static_cast<uint32_t>(moe_cfg_.num_routed_experts);
  const uint32_t INTER = static_cast<uint32_t>(moe_cfg_.moe_intermediate_size);

  auto matvec = [&](CuDevicePtr dst, CuDevicePtr w, DType dtype, uint32_t type,
                    CuDevicePtr x, uint32_t rows, uint32_t cols) {
    return type ? backend_->launch_matvec_gguf(dst, w, type, x, rows, cols)
                : backend_->launch_matvec(dst, w, dtype, x, rows, cols);
  };
  const size_t stride = H * sizeof(float);
  Status st;
  cancel_prefetch();  // Demand takes precedence over stale queued predictions.
  std::vector<int32_t> routes;
  std::vector<double> mass(E_tot);
  std::vector<std::vector<MoeAssignment>> groups(E_tot);
  std::vector<int32_t> order;
  MoeTiles tiles(replay_tiles ? (batch + moe_tile_rows - 1) / moe_tile_rows : 0);
  size_t scratch = 0;
  std::vector<ExpertAccessRecord> recs;
  for (uint32_t row = 0; row < batch; ++row) {
    // Recycle the bounded pinned router buffer after each completed read.
    if (row % 64 == 0) {
      const auto end = row + std::min<uint32_t>(64, batch - row);
      for (uint32_t i = row; i < end; ++i) {
        st = matvec(d_router_logits_buf, d_router_gate, router_dtype, router_type,
                    d_x + i * stride, E_tot, H);
        if (st) st = drv.memcpy_dtoh_async(logits_ + size_t(i - row) * E_tot, d_router_logits_buf,
                                           E_tot * sizeof(float), backend_->stream());
        if (!st) break;
      }
      if (st) st = drv.event_record(router_done_, backend_->stream());
      if (st) st = drv.event_synchronize(router_done_);
      if (!st) {
        drv.stream_synchronize(backend_->stream());
        return st;
      }
    }
    std::span<float> logits(logits_ + size_t(row % 64) * E_tot, E_tot);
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

    if (!verification && row + 1 == batch)
      previous_routes_[layer_idx].assign(indices.begin(), indices.begin() + top_k);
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

    for (const auto& r : routed) {
      bucket_moe(groups, order, tiles, r.expert_id,
                 {row, r.weight, replay_tiles ? scratch++ : routes.size()});
      if (verification) {
        routes.push_back(r.expert_id);
        mass[r.expert_id] += r.weight;
      }
      if (scheduler) recs.push_back({layer_idx, r.expert_id, r.weight});
    }
  }

  if (replay_tiles) {
    // Prefer current hits. Prefetch may change residency before demand locks the slot.
    std::lock_guard<std::mutex> lock(mu_);
    std::stable_partition(order.begin(), order.end(), [&](int id) {
      return entries_[flat_id(layer_idx, id)].tier == MemoryTier::GpuVram;
    });
  }
  // Freeze residency through the last read. Consume hits before any miss can evict them.
  std::unique_lock<std::mutex> snapshot(mu_, std::defer_lock);
  if (verification) {
    snapshot.lock();
    auto resident = [&](int id) {
      return entries_[flat_id(layer_idx, id)].tier == MemoryTier::GpuVram;
    };
    auto misses = std::stable_partition(order.begin(), order.end(), resident);
    // Estimate serial demand with a layer-local LRU replay. Other layers and
    // predictive prefetch can change actual serial traffic.
    std::vector<uint64_t> ages(E_tot);
    size_t occupied = 0;
    for (int id : order) {
      if (resident(id)) {
        ages[id] = entries_[flat_id(layer_idx, id)].last_use;
        ++occupied;
      }
    }
    auto tick = clock_;
    for (int id : routes) {
      if (!ages[id]) {
        ++verification->serial_h2d_estimate;
        if (occupied == device_.size()) {
          auto victim = std::min_element(ages.begin(), ages.end(), [](auto a, auto b) {
            return a && (!b || a < b);
          });
          *victim = 0;
        } else ++occupied;
      }
      ages[id] = ++tick;
    }
    if (cap && static_cast<size_t>(order.end() - misses) > cap) {
      std::sort(misses, order.end(), [&](int a, int b) {
        return mass[a] == mass[b] ? a < b : mass[a] > mass[b];
      });
      verification->dropped_experts += order.end() - misses - cap;
      for (auto it = misses + cap; it != order.end(); ++it) groups[*it].clear();
      order.erase(misses + cap, order.end());
    }
  }

  // Keep the ring and residency stable while the CPU reads the next miss.
  // Drain the reader before unlocking, including on early return. No CUDA
  // calls run on the reader and no extra expert buffer is allocated.
  const bool overlap = batch == 1 && window.decode && !window.full &&
                       staging_only_ && mapped_source_.available() && !projection_reads_ &&
                       (!shared_expert || !shared_expert->adapt);
  std::unique_lock<std::mutex> decode_lock(mu_, std::defer_lock);
  DemandRead pending{*this};
  auto read_ahead = [&](size_t start) {
    if (!overlap || pending.id != empty) return;
    for (size_t i = start; i < order.size(); ++i) {
      const auto& entry = entries_[flat_id(layer_idx, order[i])];
      if (entry.tier == MemoryTier::GpuVram) continue;
      auto& host = host_[next_host_];
      if (entry.tier != MemoryTier::NvmeStorage || host.owner != empty ||
          !drv.event_ready(host.dma_done)) return;
      // An inflight speculative request can be blocked on mu_ held here.
      // Only borrow the worker when idle, otherwise stage synchronously.
      std::lock_guard plk(prefetch_mu_);
      if (!queued_or_inflight_.empty() || stop_worker_) return;
      pending.id = flat_id(layer_idx, order[i]);
      pending.dst = static_cast<std::byte*>(host.ptr);
      demand_ = &pending;
      prefetch_cv_.notify_all();
      return;
    }
  };

  // Submit the first transfer before shared compute, even under a one-slot budget.
  if (!overlap && !verification && batch == 1 && !order.empty()) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto first = flat_id(layer_idx, order.front());
    if (entries_[first].tier == MemoryTier::GpuVram) ++vram_hits_;
    st = ensure_locked(first, false, 1, window);
    if (!st) return st;
  }

  // Protect routed weights even before their first reader is submitted.
  // The consumption fences take over once the layer returns.
  struct ActiveLayer {
    std::atomic<int32_t>& id;
    ~ActiveLayer() { id = -1; }
  } active{active_layer_};
  active_layer_ = layer_idx;
  if (scheduler) {
    st = scheduler->observe_routing(recs);
    if (!st) return st;
    if (batch == 1 && !verification && layer_idx + 1 < num_layers_) {
      auto ids = scheduler->predict_next_layer(layer_idx, recs);
      // Direct streamer callers opt in by supplying a scheduler. The model
      // runner collects hints instead and owns its transfer policy.
      if (predictions) *predictions = std::move(ids);
      else if (auto queued = prefetch_experts(layer_idx + 1, ids); !queued) return queued;
    }
  }

  if (overlap) {
    decode_lock.lock();
    read_ahead(0);
  }

  // Shared compute is independent of expert readiness.
  for (uint32_t row = 0; row < batch; ++row) {
    const auto input = d_x + row * stride;
    const auto output = d_out + row * stride;
    if (shared_expert && shared_expert->gate_ptr != 0) {
      const uint32_t SI = static_cast<uint32_t>(shared_expert->intermediate_size);
      st = matvec(d_gate_buf, shared_expert->gate_ptr, shared_expert->gate_dtype,
                  shared_expert->types.gate, input, SI, H);
      if (st && shared_expert->adapt)
        st = shared_expert->adapt(Projection::SharedGate, input, d_gate_buf, H, SI);
      if (st) {
        st = matvec(d_up_buf, shared_expert->up_ptr, shared_expert->up_dtype,
                    shared_expert->types.up, input, SI, H);
        if (st && shared_expert->adapt)
          st = shared_expert->adapt(Projection::SharedUp, input, d_up_buf, H, SI);
      }
      if (st) st = backend_->launch_swiglu(d_swi_buf, d_gate_buf, d_up_buf, SI);
      if (st) {
        st = matvec(output, shared_expert->down_ptr, shared_expert->down_dtype,
                    shared_expert->types.down, d_swi_buf, H, SI);
        if (st && shared_expert->adapt)
          st = shared_expert->adapt(Projection::SharedDown, d_swi_buf, output, SI, H);
      }
      if (st && shared_expert->gate_scalar_ptr != 0) {
        st = matvec(d_router_logits_buf, shared_expert->gate_scalar_ptr,
                    shared_expert->gate_scalar_dtype, shared_expert->gate_scalar_type, input, 1, H);
        if (st && shared_expert->adapt)
          st = shared_expert->adapt(Projection::SharedScalar, input, d_router_logits_buf, H, 1);
        if (st) st = backend_->launch_shared_gate(output, d_router_logits_buf, H);
      }
    } else {
      st = backend_->launch_shared_gate(output, 0, H);
    }
    if (!st) return st;
  }

  auto stage = [&](int expert, int protect) {
    const uint64_t eid = flat_id(layer_idx, expert);
    auto& pe = entries_[eid];
    if ((overlap || verification || batch > 1 || expert != order.front()) && pe.tier == MemoryTier::GpuVram) ++vram_hits_;
    // The first decode expert was already submitted before shared compute.
    if (!overlap && window.decode && expert == order.front() && pe.tier == MemoryTier::GpuVram)
      return true;
    const auto before = h2d_transfers_;
    // Rank full-prompt residents by recent demand. Counting every row
    // saturates the reuse bonus for nearly every expert on long prompts.
    size_t uses = verification ? 1 : groups[expert].size();
    if (window.full && window.active) {
      const auto& group = groups[expert];
      const auto start = std::lower_bound(group.begin(), group.end(), batch > 64 ? batch - 64 : 0,
          [](const auto& item, uint32_t row) { return item.row < row; });
      const auto tail = std::lower_bound(start, group.end(), batch > 8 ? batch - 8 : 0,
          [](const auto& item, uint32_t row) { return item.row < row; });
      uses = moe_tail_score(group.end() - start, group.end() - tail);
    }
    st = ensure_locked(eid, false, uses, window,
                       protect < 0 ? empty : flat_id(layer_idx, protect), &pending);
    if (!st) return false;
    if (verification && before != h2d_transfers_) {
      ++verification->h2d;
      verification->bytes += pe.packed_bytes;
    }
    return true;
  };
  auto consume = [&](int expert) {
    auto& pe = entries_[flat_id(layer_idx, expert)];
    auto& slot = device_[pe.slot];
    if (slot.predicted) {
      ++counters_.prefetch_hits;
      slot.predicted = false;
    } else {
      ++counters_.prefetch_misses;
    }
    if (slot.ready) {
      st = drv.stream_wait_event(backend_->stream(), slot.ready);
      if (!st) return false;
      // Subsequent hits use the same compute stream. The cache lock
      // protects the transition until the consumed record below.
      if (staging_only_) slot.ready = nullptr;
    }
    const CuDevicePtr w_gate = slot.ptr + pe.off_gate;
    const CuDevicePtr w_up = slot.ptr + pe.off_up;
    const CuDevicePtr w_down = slot.ptr + pe.off_down;
    for (const auto& r : groups[expert]) {
      const auto input = d_x + r.row * stride;
      // Decode consumes the output row immediately. Before the down projection
      // it can hold both adjacent Q4_K projections with the same warp reduction.
      const bool joint = staging_only_ && window.decode && batch == 1 && !verification &&
                         !replay_tiles && INTER <= H / 2 && INTER <= 512 &&
                         pe.source.types.gate == uint32_t(GgmlType::Q4_K) &&
                         pe.source.types.up == pe.source.types.gate &&
                         w_up - w_gate == pe.source.gate_proj.byte_size;
      if (joint) {
        st = matvec(d_exp_out_buf, w_gate, pe.source.gate_proj.dtype, pe.source.types.gate,
                    input, 2 * INTER, H);
        if (st) st = backend_->launch_swiglu(d_swi_buf, d_exp_out_buf,
                                              d_exp_out_buf + INTER * sizeof(float), INTER);
      } else {
        st = matvec(d_gate_buf, w_gate, pe.source.gate_proj.dtype, pe.source.types.gate, input, INTER, H);
        if (st) st = matvec(d_up_buf, w_up, pe.source.up_proj.dtype, pe.source.types.up, input, INTER, H);
        if (st) st = backend_->launch_swiglu(d_swi_buf, d_gate_buf, d_up_buf, INTER);
      }
      const auto result = d_exp_out_buf + r.index * stride;
      if (st) st = matvec(result, w_down, pe.source.down_proj.dtype,
                          pe.source.types.down, d_swi_buf, H, INTER);
      if (st && !verification && !replay_tiles)
        st = backend_->launch_axpy(d_out + r.row * stride, d_exp_out_buf, r.weight, H);
      if (!st) break;
    }
    Status fence = drv.event_record(slot.consumed, backend_->stream());
    if (!fence) {
      drv.stream_synchronize(backend_->stream());
      st = fence;
      return false;
    }
    if (!st) return false;
    return true;
  };
  if (window.full) {
    // Hold residency through both submissions. Transfer waits on consumed,
    // compute waits on ready, and CPU packing waits on dma_done.
    std::lock_guard<std::mutex> lock(mu_);
    if (!pipeline_experts(order, host_.size(), device_.size(), stage, consume)) {
      drv.stream_synchronize(transfer_stream_);
      drv.stream_synchronize(backend_->stream());
      if (!st) return st;
      return Status::err(ErrorCode::BoundsError, "Missing MoE staging slots");
    }
  } else {
    for (size_t i = 0; i < order.size(); ++i) {
      const auto expert = order[i];
      std::unique_lock<std::mutex> lock(mu_, std::defer_lock);
      if (!verification && !overlap) lock.lock();
      if (!stage(expert, -1)) return st;
      read_ahead(i + 1);
      if (!consume(expert)) return st;
    }
  }
  if (replay_tiles) {
    replay_moe_tiles(groups, tiles, [&](const auto& r) {
      st = backend_->launch_axpy(d_out + r.row * stride, d_exp_out_buf + r.index * stride,
                                 r.weight, H);
      return static_cast<bool>(st);
    });
    if (!st) return st;
  }
  if (verification) {
    snapshot.unlock();
    // Restore serial top-k addition order independently of device slot reuse.
    std::vector<size_t> cursor(E_tot);
    for (int id : routes) {
      if (groups[id].empty()) continue;
      const auto& r = groups[id][cursor[id]++];
      st = backend_->launch_axpy(d_out + r.row * stride, d_exp_out_buf + r.index * stride,
                                 r.weight, H);
      if (!st) return st;
    }
  }
  return st;
}

MoeStreamerStats CudaMoeStreamer::stats() const {
  MoeStreamerStats s;
  {
    std::lock_guard<std::mutex> lock(mu_);
    s = counters_;
    s.active = true;
    for (const auto& e : entries_) {
      if (e.tier == MemoryTier::GpuVram) ++s.vram_experts;
      else if (e.tier == MemoryTier::SystemRam) ++s.ram_experts;
      else ++s.nvme_experts;
    }
    s.vram_used_bytes = vram_used_;
    s.ram_used_bytes = ram_used_;
    s.pinned_host_bytes = host_.size() * max_expert_bytes_ +
                          64ull * moe_cfg_.num_routed_experts * sizeof(float);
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
