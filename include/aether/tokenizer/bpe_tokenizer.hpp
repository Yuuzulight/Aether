#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/format/gguf.hpp"

namespace aether {

struct AddedToken {
  std::string content;
  int32_t id = -1;
  bool special = false;
};

// Byte-level BPE tokenizer compatible with Hugging Face tokenizer.json (GPT-2 / Llama / Qwen).
class BpeTokenizer {
 public:
  static Result<BpeTokenizer> load_from_json_str(std::string_view json_text);
  static Result<BpeTokenizer> load_from_file(const std::filesystem::path& path);
  static Result<BpeTokenizer> load_from_gguf(const GgufFile& gguf);

  Result<std::vector<int32_t>> encode(std::string_view text) const;
  Result<std::string> decode(std::span<const int32_t> token_ids,
                             bool skip_special_tokens = false) const;

  size_t vocab_size() const { return pieces_.ends.size() + id_to_token_.size(); }
  int32_t unk_token_id() const { return unk_id_; }
  int32_t find_token_id(std::string_view token) const {
    return lookup_token(token).value_or(-1);
  }
  std::string_view token_string(int32_t id) const {
    if (!pieces_.ends.empty()) return pieces_.at(id);
    const auto it = id_to_token_.find(id);
    return it != id_to_token_.end() ? std::string_view(it->second) : std::string_view{};
  }
  bool is_special_token(int32_t id) const {
    const auto it = special_ids_.find(id);
    return it != special_ids_.end() && it->second;
  }

 private:
  // GGUF IDs and valid merge ranks are dense. Offsets keep copies and
  // moves independent of the original mapping and of string addresses.
  struct DenseStrings {
    std::string bytes;
    std::vector<size_t> ends;
    std::vector<int32_t> sorted;

    void build(const std::vector<std::string>& values, bool merges);
    std::string_view at(int32_t id) const;
    std::optional<int32_t> find(std::string_view key) const;
  };
  DenseStrings pieces_, merges_;
  std::optional<int32_t> lookup_token(std::string_view token) const;

  void init_byte_tables();
  std::vector<std::string> bpe_merge(std::string_view raw_bytes) const;

  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<int32_t, std::string> id_to_token_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<AddedToken> added_tokens_;
  std::unordered_map<int32_t, bool> special_ids_;
  int32_t unk_id_ = -1;

  std::string byte_to_utf8_[256];
  std::unordered_map<uint32_t, uint8_t> codepoint_to_byte_;
};

}  // namespace aether
