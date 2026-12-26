#include "aether/format/mmap_file.hpp"

#include <cerrno>
#include <cstdint>
#include <limits>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aether {

MmapFile::~MmapFile() { close(); }

MmapFile::MmapFile(MmapFile&& other) noexcept
    : path_(std::move(other.path_)),
      data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0))
#ifdef _WIN32
      ,
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr))
#else
      ,
      fd_(std::exchange(other.fd_, -1))
#endif
{
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
    file_handle_ = std::exchange(other.file_handle_, nullptr);
    mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#else
    fd_ = std::exchange(other.fd_, -1);
#endif
  }
  return *this;
}

void MmapFile::close() {
#ifdef _WIN32
  if (data_ != nullptr) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (mapping_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(mapping_handle_));
    mapping_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ != nullptr && size_ > 0) {
    munmap(const_cast<std::byte*>(data_), size_);
  }
  data_ = nullptr;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

Result<MmapFile> MmapFile::open(const std::filesystem::path& path) {
  MmapFile out;
  out.path_ = path;

#ifdef _WIN32
  HANDLE hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hFile == INVALID_HANDLE_VALUE) {
    return Status::err(ErrorCode::IoError, "Failed to open file for mmap: " + path.string());
  }
  LARGE_INTEGER file_size{};
  if (!GetFileSizeEx(hFile, &file_size)) {
    CloseHandle(hFile);
    return Status::err(ErrorCode::IoError, "GetFileSizeEx failed: " + path.string());
  }
  if (file_size.QuadPart < 0 ||
      static_cast<uint64_t>(file_size.QuadPart) > std::numeric_limits<size_t>::max()) {
    CloseHandle(hFile);
    return Status::err(ErrorCode::BoundsError, "File size exceeds host address space");
  }
  if (file_size.QuadPart == 0) {
    out.file_handle_ = hFile;
    out.size_ = 0;
    return out;
  }

  HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (hMap == nullptr) {
    CloseHandle(hFile);
    return Status::err(ErrorCode::IoError, "CreateFileMappingW failed: " + path.string());
  }
  void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    CloseHandle(hMap);
    CloseHandle(hFile);
    return Status::err(ErrorCode::IoError, "MapViewOfFile failed: " + path.string());
  }
  out.file_handle_ = hFile;
  out.mapping_handle_ = hMap;
  out.data_ = static_cast<const std::byte*>(view);
  out.size_ = static_cast<size_t>(file_size.QuadPart);
  return out;
#else
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::err(ErrorCode::IoError, "Failed to open file for mmap: " + path.string());
  }
  struct stat st{};
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    return Status::err(ErrorCode::IoError, "fstat failed: " + path.string());
  }
  if (st.st_size < 0 ||
      static_cast<uint64_t>(st.st_size) > std::numeric_limits<size_t>::max()) {
    ::close(fd);
    return Status::err(ErrorCode::BoundsError, "File size exceeds host address space");
  }
  if (st.st_size == 0) {
    out.fd_ = fd;
    out.size_ = 0;
    return out;
  }
  void* view = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (view == MAP_FAILED) {
    ::close(fd);
    return Status::err(ErrorCode::IoError, "mmap failed: " + path.string());
  }
  out.fd_ = fd;
  out.data_ = static_cast<const std::byte*>(view);
  out.size_ = static_cast<size_t>(st.st_size);
  return out;
#endif
}

MmapFile::Reader MmapFile::positional_reader() const {
  Reader reader;
#if defined(_WIN32)
  reader.handle_ = file_handle_;
#elif defined(__linux__)
  reader.fd_ = fd_;
#endif
  reader.data_ = data_;
  reader.size_ = size_;
  return reader;
}

MmapFile::Reader MmapFile::Reader::concurrent_reader() const {
#ifdef _WIN32
  if (!available()) return {};
  // DuplicateHandle would share the synchronous file object's I/O lock.
  HANDLE h = ReOpenFile(handle_, GENERIC_READ, FILE_SHARE_READ, 0);
  if (h == INVALID_HANDLE_VALUE) return {};
  Reader other = *this;
  other.independent_.reset(h, CloseHandle);
  other.handle_ = h;
  return other;
#else
  return *this;  // pread does not share a file position.
#endif
}

bool MmapFile::Reader::read(const std::byte* src, std::span<std::byte> dst) const {
#if defined(__linux__) || defined(_WIN32)
  const auto begin = reinterpret_cast<std::uintptr_t>(data_);
  const auto pos = reinterpret_cast<std::uintptr_t>(src);
  if (!available() || !data_ || pos < begin || pos - begin > size_) return false;
  size_t offset = pos - begin;
  if (dst.size() > size_ - offset) return false;
  while (!dst.empty()) {
#ifdef _WIN32
    // Use an explicit 64-bit offset on the existing synchronous file handle.
    // ReadFile completes before returning, even with an OVERLAPPED offset.
    OVERLAPPED at{};
    at.Offset = static_cast<DWORD>(offset);
    at.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(offset) >> 32);
    DWORD n = 0;
    const DWORD chunk = dst.size() > MAXDWORD ? MAXDWORD : static_cast<DWORD>(dst.size());
    if (!ReadFile(handle_, dst.data(), chunk, &n, &at) || !n) return false;
#else
    const auto n = ::pread(fd_, dst.data(), dst.size(), static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
#endif
    offset += static_cast<size_t>(n);
    dst = dst.subspan(static_cast<size_t>(n));
  }
  return true;
#else
  (void)src;
  (void)dst;
  return false;
#endif
}

}  // namespace aether
