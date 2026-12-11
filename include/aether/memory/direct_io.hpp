#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>

#include "aether/memory/memory_manager.hpp"

namespace aether {

struct DirectIoStats {
  uint64_t bytes_read = 0;
  uint64_t read_ops = 0;
  uint64_t file_size_bytes = 0;
};

// Cross-platform positional NVMe/disk reader avoiding OS file-pointer contention
// and mmap working-set bloat (Windows Overlapped I/O, POSIX pread).
class OsDirectIoReader final : public DirectIoReader {
 public:
  OsDirectIoReader() = default;
  ~OsDirectIoReader() override;

  OsDirectIoReader(const OsDirectIoReader&) = delete;
  OsDirectIoReader& operator=(const OsDirectIoReader&) = delete;

  Status open(const std::filesystem::path& path) override;
  Status read_at(uint64_t offset, std::span<std::byte> dst) override;
  void close() override;

  DirectIoStats stats() const;
  bool is_open() const;

 private:
  std::filesystem::path path_;
  uint64_t file_size_ = 0;
  std::atomic<uint64_t> bytes_read_{0};
  std::atomic<uint64_t> read_ops_{0};
#ifdef _WIN32
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
  mutable std::mutex close_mu_;
};

}  // namespace aether
