#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

#include "aether/memory/paged_table.hpp"
#include "test_utils.hpp"

namespace {

std::filesystem::path create_backing_file(uint64_t pages, uint64_t page_bytes) {
  auto p = std::filesystem::temp_directory_path() / "aether_paged_experts.bin";
  std::filesystem::remove(p);
  std::ofstream out(p, std::ios::binary);
  std::vector<uint8_t> buf(static_cast<size_t>(page_bytes));
  for (uint64_t pg = 0; pg < pages; ++pg) {
    for (size_t i = 0; i < buf.size(); ++i) {
      buf[i] = static_cast<uint8_t>((pg * 37 + i) & 0xFFu);
    }
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }
  return p;
}

TEST(MemoryTiersTest, ThreeTierPlacementEvictionLiveResizeAndNoDuplication) {
  const uint64_t pages = 6;
  const uint64_t page_bytes = 4096;
  const auto file = create_backing_file(pages, page_bytes);

  std::unique_ptr<aether::CudaBackend> cuda;
  if (!aether::testing::aether_skip_gpu_tests() && aether::CudaDriver::instance().available()) {
    auto c = aether::CudaBackend::create(0);
    if (c) cuda = std::move(c.value());
  }

  aether::ThreeTierConfig cfg;
  cfg.page_count = pages;
  cfg.page_bytes = page_bytes;
  cfg.vram_budget_bytes = cuda ? 2 * page_bytes : 0;
  cfg.ram_budget_bytes = 2 * page_bytes;

  {
    auto tbl_res = aether::ThreeTierPagedTable::create(file, cfg, cuda.get());
    ASSERT_TRUE(tbl_res.is_ok()) << tbl_res.status().to_string();
    auto& tbl = *tbl_res.value();

    // Promote 3 pages into RAM: page 0 must evict to NVMe when budget is 2 pages
    ASSERT_TRUE(tbl.ensure_resident(0, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.ensure_resident(1, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.ensure_resident(2, aether::MemoryTier::SystemRam).is_ok());
    EXPECT_EQ(tbl.page_tier(0), aether::MemoryTier::NvmeStorage);
    EXPECT_EQ(tbl.page_tier(1), aether::MemoryTier::SystemRam);
    EXPECT_EQ(tbl.page_tier(2), aether::MemoryTier::SystemRam);

    if (cuda) {
      // Promote page 1 & 2 into VRAM -> zero duplication (no longer in RAM!)
      ASSERT_TRUE(tbl.ensure_resident(1, aether::MemoryTier::GpuVram).is_ok());
      ASSERT_TRUE(tbl.ensure_resident(2, aether::MemoryTier::GpuVram).is_ok());
      auto st = tbl.stats();
      EXPECT_EQ(st.vram_pages, 2u);
      EXPECT_EQ(st.ram_pages, 0u);  // moved, not duplicated!

      // Live budget compaction (simulating Mana gaming swap): shrink VRAM to 1 page!
      ASSERT_TRUE(tbl.resize_budget(page_bytes, 2 * page_bytes).is_ok());
      st = tbl.stats();
      EXPECT_EQ(st.vram_pages, 1u);
      EXPECT_EQ(st.ram_pages, 1u);  // evicted page demoted cleanly to RAM
    }

    // Verify exact byte integrity regardless of tier
    std::vector<std::byte> read_buf(page_bytes);
    for (uint64_t pg = 0; pg < pages; ++pg) {
      ASSERT_TRUE(tbl.read_page_bytes(pg, read_buf).is_ok());
      for (size_t i = 0; i < page_bytes; ++i) {
        ASSERT_EQ(std::to_integer<uint8_t>(read_buf[i]),
                  static_cast<uint8_t>((pg * 37 + i) & 0xFFu));
      }
    }
  }

  std::filesystem::remove(file);
}

TEST(MemoryTiersTest, UnifiedMemoryCollapsesVramToZeroCopyHostTier) {
  const auto file = create_backing_file(2, 4096);
  aether::ThreeTierConfig cfg;
  cfg.page_count = 2;
  cfg.page_bytes = 4096;
  cfg.vram_budget_bytes = 4096;
  cfg.ram_budget_bytes = 8192;
  cfg.unified_memory = true;

  {
    auto tbl_res = aether::ThreeTierPagedTable::create(file, cfg, nullptr);
    ASSERT_TRUE(tbl_res.is_ok());
    ASSERT_TRUE(tbl_res.value()->ensure_resident(0, aether::MemoryTier::GpuVram).is_ok());
    EXPECT_EQ(tbl_res.value()->page_tier(0), aether::MemoryTier::SystemRam);
  }

  std::filesystem::remove(file);
}

TEST(MemoryTiersTest, AsyncPrefetchWorkerOverlapsAndDeduplicates) {
  const uint64_t pages = 6;
  const uint64_t page_bytes = 4096;
  const auto file = create_backing_file(pages, page_bytes);
  aether::ThreeTierConfig cfg;
  cfg.page_count = pages;
  cfg.page_bytes = page_bytes;
  cfg.ram_budget_bytes = 4 * page_bytes;

  {
    auto tbl_res = aether::ThreeTierPagedTable::create(file, cfg, nullptr);
    ASSERT_TRUE(tbl_res.is_ok()) << tbl_res.status().to_string();
    auto& tbl = *tbl_res.value();

    ASSERT_TRUE(tbl.prefetch_async(0, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.prefetch_async(0, aether::MemoryTier::SystemRam).is_ok());  // deduplicated
    ASSERT_TRUE(tbl.prefetch_async(2, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.prefetch_async(4, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.synchronize_prefetch().is_ok());

    const auto st = tbl.stats();
    EXPECT_GE(st.prefetch_requests, 3u);
    EXPECT_EQ(st.prefetch_completed, st.prefetch_requests);
    EXPECT_EQ(tbl.page_tier(0), aether::MemoryTier::SystemRam);
    EXPECT_EQ(tbl.page_tier(2), aether::MemoryTier::SystemRam);
    EXPECT_EQ(tbl.page_tier(4), aether::MemoryTier::SystemRam);
  }
  std::filesystem::remove(file);
}

TEST(MemoryTiersTest, PinnedPagesAreProtectedFromEviction) {
  const uint64_t pages = 4;
  const uint64_t page_bytes = 4096;
  const auto file = create_backing_file(pages, page_bytes);
  aether::ThreeTierConfig cfg;
  cfg.page_count = pages;
  cfg.page_bytes = page_bytes;
  cfg.ram_budget_bytes = 2 * page_bytes;

  {
    auto tbl_res = aether::ThreeTierPagedTable::create(file, cfg, nullptr);
    ASSERT_TRUE(tbl_res.is_ok());
    auto& tbl = *tbl_res.value();

    ASSERT_TRUE(tbl.ensure_resident(0, aether::MemoryTier::SystemRam).is_ok());
    ASSERT_TRUE(tbl.pin_page(0).is_ok());
    ASSERT_TRUE(tbl.ensure_resident(1, aether::MemoryTier::SystemRam).is_ok());
    // Loading page 2 must evict unpinned page 1, keeping pinned page 0 in RAM!
    ASSERT_TRUE(tbl.ensure_resident(2, aether::MemoryTier::SystemRam).is_ok());
    EXPECT_EQ(tbl.page_tier(0), aether::MemoryTier::SystemRam);
    EXPECT_EQ(tbl.page_tier(1), aether::MemoryTier::NvmeStorage);
    EXPECT_EQ(tbl.page_tier(2), aether::MemoryTier::SystemRam);
    EXPECT_EQ(tbl.stats().pinned_pages, 1u);

    tbl.unpin_page(0);
    EXPECT_EQ(tbl.stats().pinned_pages, 0u);
    // Now touching/loading page 3 evicts page 0
    ASSERT_TRUE(tbl.ensure_resident(3, aether::MemoryTier::SystemRam).is_ok());
    EXPECT_EQ(tbl.page_tier(0), aether::MemoryTier::NvmeStorage);
  }
  std::filesystem::remove(file);
}

TEST(MemoryTiersTest, ReadPageSliceMatchesFullPage) {
  const uint64_t pages = 3;
  const uint64_t page_bytes = 4096;
  const auto file = create_backing_file(pages, page_bytes);
  aether::ThreeTierConfig cfg;
  cfg.page_count = pages;
  cfg.page_bytes = page_bytes;
  cfg.ram_budget_bytes = page_bytes;

  {
    auto tbl_res = aether::ThreeTierPagedTable::create(file, cfg, nullptr);
    ASSERT_TRUE(tbl_res.is_ok());
    auto& tbl = *tbl_res.value();

    ASSERT_TRUE(tbl.ensure_resident(1, aether::MemoryTier::SystemRam).is_ok());
    std::vector<std::byte> slice(128);
    // Test both RAM-resident slice (page 1) and NVMe slice (page 2)
    for (uint64_t pg : {1ull, 2ull}) {
      ASSERT_TRUE(tbl.read_page_slice(pg, 512, slice).is_ok());
      for (size_t i = 0; i < slice.size(); ++i) {
        ASSERT_EQ(std::to_integer<uint8_t>(slice[i]),
                  static_cast<uint8_t>((pg * 37 + 512 + i) & 0xFFu));
      }
    }
  }
  std::filesystem::remove(file);
}

}  // namespace
