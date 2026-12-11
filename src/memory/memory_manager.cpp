#include "aether/memory/memory_manager.hpp"

namespace aether {

MemoryManager::MemoryManager(TierBudget budget) : budget_(budget) {}

void MemoryManager::record_mapped_model(uint64_t bytes) {
  stats_.mapped_model_bytes = bytes;
}

void MemoryManager::record_ram_state(uint64_t bytes) {
  stats_.ram_state_bytes = bytes;
}

void MemoryManager::record_vram_allocation(uint64_t bytes) {
  stats_.vram_allocated_bytes = bytes;
}

void MemoryManager::record_nvme_backed(uint64_t bytes) {
  stats_.nvme_backed_bytes = bytes;
}

}  // namespace aether
