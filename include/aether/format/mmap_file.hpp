#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

#include "aether/core/status.hpp"

namespace aether {

// Read-only memory-mapped file with 64-bit size support and RAII cleanup.
class MmapFile {
 public:
  MmapFile() = default;
  ~MmapFile();

  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& other) noexcept;
  MmapFile& operator=(MmapFile&& other) noexcept;

  static Result<MmapFile> open(const std::filesystem::path& path);

  const std::byte* data() const { return data_; }
  // Borrows the same backing storage as span(). Moving the owning mapping
  // preserves this view. Closing it invalidates both views.
  class Reader {
   public:
    bool available() const {
#ifdef _WIN32
      return handle_ != nullptr;
#else
      return fd_ >= 0;
#endif
    }
    // Same borrowed mapping, independent file position for concurrent reads.
    Reader concurrent_reader() const;
    // On failure the caller must overwrite the entire destination.
    bool read(const std::byte* src, std::span<std::byte> dst) const;

   private:
    friend class MmapFile;
    const std::byte* data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    void* handle_ = nullptr;
    std::shared_ptr<void> independent_;
#else
    int fd_ = -1;
#endif
  };
  Reader positional_reader() const;
  size_t size() const { return size_; }
  std::span<const std::byte> span() const { return {data_, size_}; }
  const std::filesystem::path& path() const { return path_; }

 private:
  void close();

  std::filesystem::path path_;
  const std::byte* data_ = nullptr;
  size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* mapping_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace aether
