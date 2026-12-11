#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

#include "aether/core/status.hpp"

namespace aether {

// Independent FIPS 180-4 SHA-256 implementation for checkpoint integrity.
class Sha256 {
 public:
  Sha256();

  void update(std::span<const std::byte> data);
  void update(std::span<const uint8_t> data);
  std::array<uint8_t, 32> finalize();

  static std::array<uint8_t, 32> hash_bytes(std::span<const std::byte> data);
  static Result<std::string> hash_file_hex(const std::filesystem::path& path);
  static std::string to_hex(const std::array<uint8_t, 32>& digest);

 private:
  void transform_block(const uint8_t block[64]);

  uint32_t state_[8];
  uint64_t bit_len_ = 0;
  uint8_t buffer_[64]{};
  size_t buffer_len_ = 0;
};

}  // namespace aether
