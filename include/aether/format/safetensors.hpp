#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "aether/core/dtype.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/format/mmap_file.hpp"

namespace aether {

struct SafetensorsEntry {
  std::string name;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  uint64_t data_begin = 0;
  uint64_t data_end = 0;
};

class SafetensorsFile {
 public:
  static constexpr uint64_t kMaxHeaderBytes = 100ull * 1024ull * 1024ull;

  static Result<std::unique_ptr<SafetensorsFile>> open(const std::filesystem::path& path);

  bool contains(std::string_view name) const;
  Result<TensorView> tensor(std::string_view name) const;
  std::vector<std::string> tensor_names() const;
  const std::map<std::string, std::string>& metadata() const { return metadata_; }
  const std::filesystem::path& path() const { return mmap_.path(); }
  size_t file_size() const { return mmap_.size(); }
  size_t tensor_count() const { return entries_.size(); }

  Status verify_all() const;
  Result<std::string> sha256_hex() const;

 private:
  MmapFile mmap_;
  uint64_t data_base_ = 0;
  std::map<std::string, SafetensorsEntry, std::less<>> entries_;
  std::map<std::string, std::string> metadata_;
};

// Supports either a single .safetensors file or a sharded directory with model.safetensors.index.json.
class SafetensorsArchive {
 public:
  static Result<std::unique_ptr<SafetensorsArchive>> open(const std::filesystem::path& path);

  bool contains(std::string_view name) const;
  Result<TensorView> tensor(std::string_view name);
  std::vector<std::string> tensor_names() const;
  size_t tensor_count() const;
  size_t shard_count() const { return shard_paths_.size(); }
  const std::vector<std::filesystem::path>& shard_paths() const { return shard_paths_; }

  // Forces opening all shards, validates every tensor bounds entry, and returns per-shard SHA-256.
  Result<std::vector<std::pair<std::filesystem::path, std::string>>> verify_and_checksum();
  uint64_t total_mapped_bytes() const;

 private:
  Result<SafetensorsFile*> get_or_open_shard(size_t shard_idx);

  std::vector<std::filesystem::path> shard_paths_;
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
  std::unordered_map<std::string, size_t> weight_to_shard_;
  std::vector<std::string> ordered_names_;
  bool single_file_ = false;
};

}  // namespace aether
