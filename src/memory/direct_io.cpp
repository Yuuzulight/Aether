#include "aether/memory/direct_io.hpp"

#include <algorithm>
#include <limits>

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
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aether {

OsDirectIoReader::~OsDirectIoReader() { close(); }

bool OsDirectIoReader::is_open() const {
#ifdef _WIN32
  return handle_ != nullptr;
#else
  return fd_ >= 0;
#endif
}

DirectIoStats OsDirectIoReader::stats() const {
  return DirectIoStats{bytes_read_.load(std::memory_order_relaxed),
                       read_ops_.load(std::memory_order_relaxed), file_size_};
}

Status OsDirectIoReader::open(const std::filesystem::path& path) {
  close();
  std::lock_guard<std::mutex> lock(close_mu_);
  path_ = path;

#ifdef _WIN32
  HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                         nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    return Status::err(ErrorCode::IoError, "DirectIoReader failed to open: " + path.string());
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
    CloseHandle(h);
    return Status::err(ErrorCode::IoError, "GetFileSizeEx failed: " + path.string());
  }
  handle_ = h;
  file_size_ = static_cast<uint64_t>(sz.QuadPart);
  return Status::ok();
#else
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::err(ErrorCode::IoError, "DirectIoReader failed to open: " + path.string());
  }
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < 0) {
    ::close(fd);
    return Status::err(ErrorCode::IoError, "fstat failed: " + path.string());
  }
  fd_ = fd;
  file_size_ = static_cast<uint64_t>(st.st_size);
  return Status::ok();
#endif
}

void OsDirectIoReader::close() {
  std::lock_guard<std::mutex> lock(close_mu_);
#ifdef _WIN32
  if (handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
  }
#else
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  file_size_ = 0;
}

Status OsDirectIoReader::read_at(uint64_t offset, std::span<std::byte> dst) {
  if (!is_open()) {
    return Status::err(ErrorCode::IoError, "DirectIoReader is not open");
  }
  if (offset > file_size_ || dst.size() > file_size_ - offset) {
    return Status::err(ErrorCode::BoundsError, "DirectIoReader read_at out of file bounds");
  }
  if (dst.empty()) return Status::ok();

#ifdef _WIN32
  HANDLE h = static_cast<HANDLE>(handle_);
  size_t done = 0;
  while (done < dst.size()) {
    const uint64_t cur_off = offset + done;
    const DWORD chunk = static_cast<DWORD>(
        std::min<size_t>(dst.size() - done, static_cast<size_t>(std::numeric_limits<DWORD>::max())));
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>((cur_off >> 32) & 0xFFFFFFFFull);
    ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ov.hEvent) {
      return Status::err(ErrorCode::IoError, "CreateEventW failed during overlapped read");
    }

    DWORD read_bytes = 0;
    BOOL ok = ReadFile(h, dst.data() + done, chunk, &read_bytes, &ov);
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_IO_PENDING) {
        ok = GetOverlappedResult(h, &ov, &read_bytes, TRUE);
      }
    }
    CloseHandle(ov.hEvent);
    if (!ok || read_bytes == 0) {
      return Status::err(ErrorCode::IoError, "Overlapped ReadFile failed");
    }
    done += static_cast<size_t>(read_bytes);
  }
#else
  size_t done = 0;
  while (done < dst.size()) {
    const ssize_t got = ::pread(fd_, dst.data() + done, dst.size() - done,
                                static_cast<off_t>(offset + done));
    if (got <= 0) {
      return Status::err(ErrorCode::IoError, "pread failed");
    }
    done += static_cast<size_t>(got);
  }
#endif

  bytes_read_.fetch_add(dst.size(), std::memory_order_relaxed);
  read_ops_.fetch_add(1, std::memory_order_relaxed);
  return Status::ok();
}

}  // namespace aether
