#include "aether/memory/paged_table.hpp"

#include <cstdlib>
#include <cstring>

namespace aether {

Result<std::unique_ptr<ThreeTierPagedTable>> ThreeTierPagedTable::create(
    const std::filesystem::path& backing_file, ThreeTierConfig cfg, CudaBackend* cuda_backend) {
  if (cfg.page_count == 0 || cfg.page_bytes == 0) {
    return Status::err(ErrorCode::InvalidArgument, "ThreeTierPagedTable requires positive dimensions");
  }

  auto tbl = std::unique_ptr<ThreeTierPagedTable>(new ThreeTierPagedTable());
  tbl->cfg_ = cfg;
  tbl->cuda_ = cuda_backend;

  Status st = tbl->reader_.open(backing_file);
  if (!st) return st;

  const auto io_stats = tbl->reader_.stats();
  if (cfg.file_base_offset > io_stats.file_size_bytes ||
      cfg.page_count * cfg.page_bytes > io_stats.file_size_bytes - cfg.file_base_offset) {
    return Status::err(ErrorCode::BoundsError, "Backing file smaller than PagedTensorTable span");
  }

  if (tbl->cuda_) {
    auto& drv = CudaDriver::instance();
    drv.set_current_context(tbl->cuda_->context());
    auto s = drv.create_stream();
    if (!s) return s.status();
    tbl->transfer_stream_ = s.value();
  }

  tbl->pages_.resize(static_cast<size_t>(cfg.page_count));
  return tbl;
}

ThreeTierPagedTable::~ThreeTierPagedTable() {
  std::lock_guard<std::mutex> lock(mu_);
  if (cuda_) CudaDriver::instance().set_current_context(cuda_->context());
  for (auto& pe : pages_) {
    free_vram_slot(pe);
    free_host_slot(pe);
  }
  if (transfer_stream_) {
    CudaDriver::instance().destroy_stream(transfer_stream_);
    transfer_stream_ = nullptr;
  }
  reader_.close();
}

void ThreeTierPagedTable::free_host_slot(PageEntry& pe) {
  if (!pe.host_ptr) return;
  if (pe.host_pinned && cuda_) {
    CudaDriver::instance().mem_free_host(pe.host_ptr);
  } else {
    std::free(pe.host_ptr);
  }
  pe.host_ptr = nullptr;
  pe.host_pinned = false;
  ram_used_ -= cfg_.page_bytes;
}

void ThreeTierPagedTable::free_vram_slot(PageEntry& pe) {
  if (pe.vram_ptr == 0) return;
  if (cuda_) {
    CudaDriver::instance().mem_free(pe.vram_ptr);
  }
  pe.vram_ptr = 0;
  vram_used_ -= cfg_.page_bytes;
}

MemoryTier ThreeTierPagedTable::page_tier(uint64_t page_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (page_id >= pages_.size()) return MemoryTier::NvmeStorage;
  return pages_[static_cast<size_t>(page_id)].tier;
}

CuDevicePtr ThreeTierPagedTable::vram_ptr(uint64_t page_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (page_id >= pages_.size()) return 0;
  return pages_[static_cast<size_t>(page_id)].vram_ptr;
}

Status ThreeTierPagedTable::evict_one_from_ram_locked() {
  if (ram_lru_.empty()) {
    return Status::err(ErrorCode::OutOfMemory, "No RAM pages available to evict");
  }
  const uint64_t victim = ram_lru_.back();
  ram_lru_.pop_back();
  auto& pe = pages_[static_cast<size_t>(victim)];
  pe.in_lru = false;
  free_host_slot(pe);
  pe.tier = MemoryTier::NvmeStorage;
  return Status::ok();
}

Status ThreeTierPagedTable::evict_one_from_vram_locked() {
  if (vram_lru_.empty()) {
    return Status::err(ErrorCode::OutOfMemory, "No VRAM pages available to evict");
  }
  const uint64_t victim = vram_lru_.back();
  vram_lru_.pop_back();
  auto& pe = pages_[static_cast<size_t>(victim)];
  pe.in_lru = false;

  // Demote to System RAM if RAM budget allows, otherwise drop straight to NVMe (no duplication).
  if (cfg_.ram_budget_bytes >= cfg_.page_bytes) {
    while (ram_used_ + cfg_.page_bytes > cfg_.ram_budget_bytes) {
      Status st = evict_one_from_ram_locked();
      if (!st) break;
    }
    if (ram_used_ + cfg_.page_bytes <= cfg_.ram_budget_bytes && cuda_) {
      auto& drv = CudaDriver::instance();
      drv.set_current_context(cuda_->context());
      void* host_p = nullptr;
      bool pinned = false;
      auto h_res = drv.mem_alloc_host(static_cast<size_t>(cfg_.page_bytes));
      if (h_res) {
        host_p = h_res.value();
        pinned = true;
      } else {
        host_p = std::malloc(static_cast<size_t>(cfg_.page_bytes));
      }
      if (host_p) {
        Status cp = drv.memcpy_dtoh(host_p, pe.vram_ptr, static_cast<size_t>(cfg_.page_bytes));
        if (cp) {
          free_vram_slot(pe);
          pe.host_ptr = host_p;
          pe.host_pinned = pinned;
          pe.tier = MemoryTier::SystemRam;
          ram_used_ += cfg_.page_bytes;
          ram_lru_.push_front(victim);
          pe.lru_it = ram_lru_.begin();
          pe.in_lru = true;
          ++d2h_evictions_;
          return Status::ok();
        }
        if (pinned) drv.mem_free_host(host_p);
        else std::free(host_p);
      }
    }
  }

  free_vram_slot(pe);
  pe.tier = MemoryTier::NvmeStorage;
  return Status::ok();
}

Status ThreeTierPagedTable::enforce_budgets_locked() {
  while (vram_used_ > cfg_.vram_budget_bytes && !vram_lru_.empty()) {
    Status st = evict_one_from_vram_locked();
    if (!st) return st;
  }
  while (ram_used_ > cfg_.ram_budget_bytes && !ram_lru_.empty()) {
    Status st = evict_one_from_ram_locked();
    if (!st) return st;
  }
  return Status::ok();
}

Status ThreeTierPagedTable::ensure_resident(uint64_t page_id, MemoryTier target_tier) {
  if (page_id >= cfg_.page_count) {
    return Status::err(ErrorCode::BoundsError, "PagedTensorTable page_id out of range");
  }

  std::lock_guard<std::mutex> lock(mu_);
  auto& pe = pages_[static_cast<size_t>(page_id)];

  // On unified memory architectures (or CPU-only mode), GpuVram requests map to SystemRam zero-copy.
  if ((cfg_.unified_memory || !cuda_) && target_tier == MemoryTier::GpuVram) {
    target_tier = MemoryTier::SystemRam;
  }

  if (target_tier == MemoryTier::NvmeStorage) {
    return Status::ok();
  }

  if (pe.tier == target_tier) {
    if (pe.in_lru) {
      auto& lru = (target_tier == MemoryTier::GpuVram) ? vram_lru_ : ram_lru_;
      lru.splice(lru.begin(), lru, pe.lru_it);
    }
    return Status::ok();
  }

  const size_t bytes = static_cast<size_t>(cfg_.page_bytes);
  const uint64_t disk_off = cfg_.file_base_offset + page_id * cfg_.page_bytes;

  if (target_tier == MemoryTier::SystemRam) {
    if (cfg_.ram_budget_bytes < cfg_.page_bytes) {
      return Status::err(ErrorCode::OutOfMemory, "RAM budget smaller than single page");
    }
    if (pe.tier == MemoryTier::GpuVram) {
      // Demote directly from VRAM -> RAM (never duplicate)
      if (pe.in_lru) {
        vram_lru_.erase(pe.lru_it);
        pe.in_lru = false;
      }
      while (ram_used_ + cfg_.page_bytes > cfg_.ram_budget_bytes) {
        Status st = evict_one_from_ram_locked();
        if (!st) return st;
      }
      void* host_p = std::malloc(bytes);
      bool pinned = false;
      if (cuda_) {
        CudaDriver::instance().set_current_context(cuda_->context());
        auto hp = CudaDriver::instance().mem_alloc_host(bytes);
        if (hp) {
          std::free(host_p);
          host_p = hp.value();
          pinned = true;
        }
        Status cp = CudaDriver::instance().memcpy_dtoh(host_p, pe.vram_ptr, bytes);
        if (!cp) {
          if (pinned) CudaDriver::instance().mem_free_host(host_p);
          else std::free(host_p);
          return cp;
        }
        ++d2h_evictions_;
      }
      free_vram_slot(pe);
      pe.host_ptr = host_p;
      pe.host_pinned = pinned;
      pe.tier = MemoryTier::SystemRam;
      ram_used_ += cfg_.page_bytes;
      ram_lru_.push_front(page_id);
      pe.lru_it = ram_lru_.begin();
      pe.in_lru = true;
      return Status::ok();
    }

    while (ram_used_ + cfg_.page_bytes > cfg_.ram_budget_bytes) {
      Status st = evict_one_from_ram_locked();
      if (!st) return st;
    }
    void* host_p = nullptr;
    bool pinned = false;
    if (cuda_) {
      CudaDriver::instance().set_current_context(cuda_->context());
      auto hp = CudaDriver::instance().mem_alloc_host(bytes);
      if (hp) {
        host_p = hp.value();
        pinned = true;
      }
    }
    if (!host_p) host_p = std::malloc(bytes);
    if (!host_p) return Status::err(ErrorCode::OutOfMemory, "Host allocation failed");

    Status io = reader_.read_at(disk_off, std::span<std::byte>(static_cast<std::byte*>(host_p), bytes));
    if (!io) {
      if (pinned && cuda_) CudaDriver::instance().mem_free_host(host_p);
      else std::free(host_p);
      return io;
    }
    ++nvme_reads_;
    pe.host_ptr = host_p;
    pe.host_pinned = pinned;
    pe.tier = MemoryTier::SystemRam;
    ram_used_ += cfg_.page_bytes;
    ram_lru_.push_front(page_id);
    pe.lru_it = ram_lru_.begin();
    pe.in_lru = true;
    return Status::ok();
  }

  // target_tier == MemoryTier::GpuVram (cuda_ != nullptr)
  if (cfg_.vram_budget_bytes < cfg_.page_bytes) {
    return Status::err(ErrorCode::OutOfMemory, "VRAM budget smaller than single page");
  }
  while (vram_used_ + cfg_.page_bytes > cfg_.vram_budget_bytes) {
    Status st = evict_one_from_vram_locked();
    if (!st) return st;
  }

  auto& drv = CudaDriver::instance();
  drv.set_current_context(cuda_->context());
  auto dev_res = drv.mem_alloc(bytes);
  if (!dev_res) return dev_res.status();
  const CuDevicePtr dev_ptr = dev_res.value();

  if (pe.tier == MemoryTier::SystemRam && pe.host_ptr != nullptr) {
    Status cp = drv.memcpy_htod_async(dev_ptr, pe.host_ptr, bytes, transfer_stream_);
    if (cp) cp = drv.stream_synchronize(transfer_stream_);
    if (!cp) {
      drv.mem_free(dev_ptr);
      return cp;
    }
    if (pe.in_lru) {
      ram_lru_.erase(pe.lru_it);
      pe.in_lru = false;
    }
    free_host_slot(pe);
  } else {
    std::vector<std::byte> staging(bytes);
    Status io = reader_.read_at(disk_off, staging);
    if (!io) {
      drv.mem_free(dev_ptr);
      return io;
    }
    ++nvme_reads_;
    Status cp = drv.memcpy_htod_async(dev_ptr, staging.data(), bytes, transfer_stream_);
    if (cp) cp = drv.stream_synchronize(transfer_stream_);
    if (!cp) {
      drv.mem_free(dev_ptr);
      return cp;
    }
  }

  ++h2d_transfers_;
  pe.vram_ptr = dev_ptr;
  pe.tier = MemoryTier::GpuVram;
  vram_used_ += cfg_.page_bytes;
  vram_lru_.push_front(page_id);
  pe.lru_it = vram_lru_.begin();
  pe.in_lru = true;
  return Status::ok();
}

Status ThreeTierPagedTable::evict_to(uint64_t page_id, MemoryTier target_tier) {
  if (page_id >= cfg_.page_count) {
    return Status::err(ErrorCode::BoundsError, "page_id out of bounds");
  }
  if (target_tier == MemoryTier::NvmeStorage) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& pe = pages_[static_cast<size_t>(page_id)];
    if (pe.in_lru) {
      auto& lru = (pe.tier == MemoryTier::GpuVram) ? vram_lru_ : ram_lru_;
      lru.erase(pe.lru_it);
      pe.in_lru = false;
    }
    if (cuda_) CudaDriver::instance().set_current_context(cuda_->context());
    free_vram_slot(pe);
    free_host_slot(pe);
    pe.tier = MemoryTier::NvmeStorage;
    return Status::ok();
  }
  return ensure_resident(page_id, target_tier);
}

Status ThreeTierPagedTable::prefetch_async(uint64_t page_id, MemoryTier target_tier) {
  return ensure_resident(page_id, target_tier);
}

Status ThreeTierPagedTable::synchronize_prefetch() {
  if (!cuda_ || !transfer_stream_) return Status::ok();
  CudaDriver::instance().set_current_context(cuda_->context());
  return CudaDriver::instance().stream_synchronize(transfer_stream_);
}

Status ThreeTierPagedTable::resize_budget(uint64_t new_vram_budget_bytes,
                                          uint64_t new_ram_budget_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  cfg_.vram_budget_bytes = new_vram_budget_bytes;
  cfg_.ram_budget_bytes = new_ram_budget_bytes;
  return enforce_budgets_locked();
}

Status ThreeTierPagedTable::read_page_bytes(uint64_t page_id, std::span<std::byte> dst) {
  if (page_id >= cfg_.page_count || dst.size() != cfg_.page_bytes) {
    return Status::err(ErrorCode::BoundsError, "read_page_bytes invalid page_id or dst size");
  }
  std::lock_guard<std::mutex> lock(mu_);
  const auto& pe = pages_[static_cast<size_t>(page_id)];
  if (pe.tier == MemoryTier::GpuVram && pe.vram_ptr != 0 && cuda_) {
    CudaDriver::instance().set_current_context(cuda_->context());
    return CudaDriver::instance().memcpy_dtoh(dst.data(), pe.vram_ptr, dst.size());
  }
  if (pe.tier == MemoryTier::SystemRam && pe.host_ptr != nullptr) {
    std::memcpy(dst.data(), pe.host_ptr, dst.size());
    return Status::ok();
  }
  ++nvme_reads_;
  return reader_.read_at(cfg_.file_base_offset + page_id * cfg_.page_bytes, dst);
}

PagedTableStats ThreeTierPagedTable::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  PagedTableStats s{};
  for (const auto& pe : pages_) {
    if (pe.tier == MemoryTier::GpuVram) ++s.vram_pages;
    else if (pe.tier == MemoryTier::SystemRam) ++s.ram_pages;
    else ++s.nvme_pages;
  }
  s.vram_used_bytes = vram_used_;
  s.ram_used_bytes = ram_used_;
  s.nvme_reads = nvme_reads_;
  s.h2d_transfers = h2d_transfers_;
  s.d2h_evictions = d2h_evictions_;
  return s;
}

}  // namespace aether
