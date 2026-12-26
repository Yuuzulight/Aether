#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/format/mmap_file.hpp"

namespace aether {

enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  AQ2_0 = 0x80000002u,  // Aether private extension, distinct from GGML Q2_K.
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
  MXFP4 = 39,
};

const char* ggml_type_name(uint32_t type_id);

struct GgufMetadataValue {
  uint32_t type = 0;
  std::variant<uint64_t, int64_t, double, bool, std::string> scalar;
  size_t array_len = 0;
  std::vector<std::string> str_array;
  std::vector<int64_t> int_array;
  std::vector<double> float_array;
};

struct GgufTensorInfo {
  std::string name;
  uint32_t n_dims = 0;
  std::vector<int64_t> dims;
  uint32_t type = 0;
  uint64_t offset = 0;       // relative to tensor data base
  uint64_t byte_size = 0;    // validated byte size when type layout is known
};

// Safe GGUF v2/v3 parser over read-only mmap.
// Validates header, KV metadata bounds, alignment, and tensor file offsets.
// Exposes TensorView directly for F32/F16/BF16 tensors; quantized blocks return Unimplemented until Phase 6.
class GgufFile {
 public:
  static constexpr uint32_t kMagic = 0x46554747u;  // "GGUF" little-endian
  static constexpr uint64_t kMaxCount = 1000000ull;

  static Result<std::unique_ptr<GgufFile>> open(const std::filesystem::path& path);

  uint32_t version() const { return version_; }
  uint32_t alignment() const { return alignment_; }
  uint64_t data_offset() const { return data_offset_; }
  MmapFile::Reader positional_reader() const { return mmap_.positional_reader(); }
  size_t file_size() const { return mmap_.size(); }
  size_t kv_count() const { return metadata_.size(); }
  size_t tensor_count() const { return tensors_.size(); }

  const std::map<std::string, GgufMetadataValue, std::less<>>& metadata() const { return metadata_; }
  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  const GgufTensorInfo* find_tensor(std::string_view name) const;

  const GgufMetadataValue* find_meta(std::string_view key) const;
  Result<std::string> get_string(std::string_view key) const;
  Result<int64_t> get_int(std::string_view key) const;
  Result<double> get_double(std::string_view key) const;
  Result<std::vector<std::string>> get_string_array(std::string_view key) const;
  Result<std::vector<int64_t>> get_int_array(std::string_view key) const;
  Result<std::vector<double>> get_float_array(std::string_view key) const;

  Result<TensorView> tensor_view(std::string_view name) const;
  Result<std::span<const std::byte>> tensor_bytes(std::string_view name) const;
  Status verify_bounds() const;
  Result<std::string> sha256_hex() const;

 private:
  friend class InferenceEngine;
  // Only the engine's private mapping can discard these after tokenizer import.
  void release_tokenizer_arrays() {
    metadata_.erase("tokenizer.ggml.tokens");
    metadata_.erase("tokenizer.ggml.token_type");
    metadata_.erase("tokenizer.ggml.merges");
  }

  MmapFile mmap_;
  std::filesystem::path path_;
  uint32_t version_ = 0;
  uint32_t alignment_ = 32;
  uint64_t data_offset_ = 0;
  std::map<std::string, GgufMetadataValue, std::less<>> metadata_;
  std::vector<GgufTensorInfo> tensors_;
  std::map<std::string, size_t, std::less<>> tensor_index_;
};

}  // namespace aether
