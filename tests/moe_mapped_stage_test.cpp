#ifdef NDEBUG
#undef NDEBUG
#endif
#include "aether/format/mmap_file.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstring>
#include <fstream>
#include <thread>
#include <utility>

int main() {
  namespace fs = std::filesystem;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = fs::temp_directory_path() / ("aether-stage-" + std::to_string(stamp));
  assert(fs::create_directory(dir));
  const auto path = dir / "weights";
  std::array<std::byte, 8193> bytes{};
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = std::byte(i % 251);
  {
    std::ofstream file(path, std::ios::binary);
    assert(file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
  }
  {
    auto file = aether::MmapFile::open(path);
    assert(file);
    auto reader = file.value().positional_reader();
    auto moved = std::move(file.value());
    std::array<std::byte, 4097> out{};
    assert(!file.value().positional_reader().available());
    assert(!reader.read(moved.data() + 4097, out));
    assert(!reader.read(bytes.data(), out));
#if defined(__linux__) || defined(_WIN32)
    assert(reader.available());
    auto second = reader.concurrent_reader();
    assert(second.available());
    assert(!second.read(moved.data() + 4097, out));
    std::array<std::byte, 8193> packed{};
    std::thread worker([&] {
      assert(reader.read(moved.data(), std::span(packed).first(4096)));
    });
    assert(second.read(moved.data() + 4096, std::span(packed).subspan(4096)));
    worker.join();
    assert(packed == bytes);
    for (size_t offset : {4096u, 9u}) {
      assert(reader.read(moved.data() + offset, out));
      assert(!std::memcmp(out.data(), bytes.data() + offset, out.size()));
    }
#else
    assert(!reader.available());
    assert(!reader.read(moved.data(), out));
#endif
    assert(!std::memcmp(moved.data(), bytes.data(), bytes.size()));
  }
  assert(fs::remove(path));
  assert(fs::remove(dir));
}
