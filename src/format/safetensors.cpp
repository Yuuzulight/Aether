#include "aether/format/safetensors.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#include "aether/core/sha256.hpp"
#include "aether/format/json.hpp"

namespace aether {

namespace {

uint64_t read_le64(const std::byte* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(std::to_integer<uint8_t>(p[i])) << (i * 8);
  }
  return v;
}

Result<std::string> read_text_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    return Status::err(ErrorCode::IoError, "Failed to open file: " + p.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

Result<std::unique_ptr<SafetensorsFile>> SafetensorsFile::open(const std::filesystem::path& path) {
  auto mmap_res = MmapFile::open(path);
  if (!mmap_res) return mmap_res.status();

  auto file = std::make_unique<SafetensorsFile>();
  file->mmap_ = std::move(mmap_res.value());

  if (file->mmap_.size() < 8) {
    return Status::err(ErrorCode::ParseError, "Safetensors file smaller than 8-byte header length");
  }
  const uint64_t header_len = read_le64(file->mmap_.data());
  if (header_len == 0 || header_len > kMaxHeaderBytes) {
    return Status::err(ErrorCode::BoundsError, "Safetensors header_len out of allowed bounds");
  }
  if (header_len > static_cast<uint64_t>(file->mmap_.size()) - 8ull) {
    return Status::err(ErrorCode::BoundsError, "Safetensors header_len exceeds file size");
  }

  file->data_base_ = 8ull + header_len;
  const std::string_view header_json(
      reinterpret_cast<const char*>(file->mmap_.data() + 8),
      static_cast<size_t>(header_len));

  auto json_res = parse_json(header_json);
  if (!json_res) return json_res.status();
  if (!json_res.value().is_object()) {
    return Status::err(ErrorCode::ParseError, "Safetensors header root must be a JSON object");
  }

  const uint64_t payload_bytes = static_cast<uint64_t>(file->mmap_.size()) - file->data_base_;
  const auto& root = json_res.value().as_object();
  for (const auto& [key, val] : root) {
    if (key == "__metadata__") {
      if (val.is_object()) {
        for (const auto& [mk, mv] : val.as_object()) {
          if (mv.is_string()) {
            file->metadata_.emplace(mk, mv.as_string());
          }
        }
      }
      continue;
    }
    if (!val.is_object()) {
      return Status::err(ErrorCode::ParseError, "Tensor header entry is not an object: " + key);
    }
    const JsonValue* dt_v = val.get("dtype");
    const JsonValue* shape_v = val.get("shape");
    const JsonValue* offsets_v = val.get("data_offsets");
    if (!dt_v || !dt_v->is_string() || !shape_v || !shape_v->is_array() ||
        !offsets_v || !offsets_v->is_array() || offsets_v->as_array().size() != 2) {
      return Status::err(ErrorCode::ParseError, "Malformed safetensors entry for: " + key);
    }

    auto dt_res = parse_safetensors_dtype(dt_v->as_string());
    if (!dt_res) return dt_res.status();

    SafetensorsEntry entry;
    entry.name = key;
    entry.dtype = dt_res.value();
    for (const auto& dim_v : shape_v->as_array()) {
      if (!dim_v.is_int() || dim_v.as_int() < 0) {
        return Status::err(ErrorCode::BoundsError, "Invalid shape dimension in tensor: " + key);
      }
      entry.shape.push_back(dim_v.as_int());
    }

    const auto& offs = offsets_v->as_array();
    if (!offs[0].is_int() || !offs[1].is_int() || offs[0].as_int() < 0 || offs[1].as_int() < 0) {
      return Status::err(ErrorCode::BoundsError, "Negative or non-integer data_offsets in: " + key);
    }
    entry.data_begin = static_cast<uint64_t>(offs[0].as_int());
    entry.data_end = static_cast<uint64_t>(offs[1].as_int());
    if (entry.data_begin > entry.data_end || entry.data_end > payload_bytes) {
      return Status::err(ErrorCode::BoundsError, "Safetensors data_offsets out of file bounds: " + key);
    }

    auto expected_res = checked_byte_size(entry.shape, entry.dtype);
    if (!expected_res) return expected_res.status();
    if (entry.data_end - entry.data_begin != expected_res.value()) {
      return Status::err(ErrorCode::BoundsError, "Safetensors byte length mismatch for: " + key);
    }
    file->entries_.emplace(key, std::move(entry));
  }

  return file;
}

bool SafetensorsFile::contains(std::string_view name) const {
  return entries_.find(name) != entries_.end();
}

Result<TensorView> SafetensorsFile::tensor(std::string_view name) const {
  const auto it = entries_.find(name);
  if (it == entries_.end()) {
    return Status::err(ErrorCode::BoundsError, "Tensor not found in safetensors: " + std::string(name));
  }
  const SafetensorsEntry& e = it->second;
  const uint64_t abs_offset = data_base_ + e.data_begin;
  const uint64_t span_bytes = e.data_end - e.data_begin;
  if (abs_offset + span_bytes > mmap_.size()) {
    return Status::err(ErrorCode::BoundsError, "Tensor slice exceeds mapped file size");
  }
  TensorView view{
      mmap_.data() + abs_offset,
      static_cast<size_t>(span_bytes),
      e.shape,
      e.dtype,
  };
  Status st = view.validate();
  if (!st) return st;
  return view;
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(entries_.size());
  for (const auto& [k, _] : entries_) names.push_back(k);
  return names;
}

Status SafetensorsFile::verify_all() const {
  for (const auto& [name, _] : entries_) {
    auto tv = tensor(name);
    if (!tv) return tv.status();
  }
  return Status::ok();
}

Result<std::string> SafetensorsFile::sha256_hex() const {
  return Sha256::to_hex(Sha256::hash_bytes(mmap_.span()));
}

Result<std::unique_ptr<SafetensorsArchive>> SafetensorsArchive::open(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return Status::err(ErrorCode::IoError, "Model path does not exist: " + path.string());
  }

  auto archive = std::make_unique<SafetensorsArchive>();
  if (std::filesystem::is_regular_file(path, ec)) {
    archive->single_file_ = true;
    archive->shard_paths_.push_back(path);
    archive->shards_.resize(1);
    auto sf = SafetensorsFile::open(path);
    if (!sf) return sf.status();
    archive->shards_[0] = std::move(sf.value());
    archive->ordered_names_ = archive->shards_[0]->tensor_names();
    for (const auto& n : archive->ordered_names_) {
      archive->weight_to_shard_.emplace(n, 0);
    }
    return archive;
  }

  if (!std::filesystem::is_directory(path, ec)) {
    return Status::err(ErrorCode::InvalidArgument, "Expected regular file or directory: " + path.string());
  }

  const auto index_path = path / "model.safetensors.index.json";
  const auto single_path = path / "model.safetensors";
  if (std::filesystem::exists(single_path, ec) && !std::filesystem::exists(index_path, ec)) {
    return open(single_path);
  }
  if (!std::filesystem::exists(index_path, ec)) {
    return Status::err(ErrorCode::IoError,
                       "Neither model.safetensors nor model.safetensors.index.json found in: " +
                           path.string());
  }

  auto index_text = read_text_file(index_path);
  if (!index_text) return index_text.status();
  auto json_res = parse_json(index_text.value());
  if (!json_res) return json_res.status();
  const JsonValue* weight_map = json_res.value().get("weight_map");
  if (!weight_map || !weight_map->is_object()) {
    return Status::err(ErrorCode::ParseError, "Missing weight_map object in index json");
  }

  std::unordered_map<std::string, size_t> shard_name_to_idx;
  for (const auto& [tensor_name, shard_val] : weight_map->as_object()) {
    if (!shard_val.is_string()) {
      return Status::err(ErrorCode::ParseError, "Non-string shard filename in weight_map");
    }
    const std::string& shard_rel = shard_val.as_string();
    // Prevent directory traversal from untrusted index files.
    const std::filesystem::path rel_p(shard_rel);
    if (rel_p.is_absolute() || shard_rel.find("..") != std::string::npos) {
      return Status::err(ErrorCode::BoundsError, "Unsafe shard path in weight_map: " + shard_rel);
    }
    auto [it, inserted] = shard_name_to_idx.emplace(shard_rel, archive->shard_paths_.size());
    if (inserted) {
      archive->shard_paths_.push_back(path / rel_p);
    }
    archive->weight_to_shard_.emplace(tensor_name, it->second);
    archive->ordered_names_.push_back(tensor_name);
  }
  archive->shards_.resize(archive->shard_paths_.size());
  std::sort(archive->ordered_names_.begin(), archive->ordered_names_.end());
  return archive;
}

Result<SafetensorsFile*> SafetensorsArchive::get_or_open_shard(size_t shard_idx) {
  if (shard_idx >= shard_paths_.size()) {
    return Status::err(ErrorCode::BoundsError, "Shard index out of range");
  }
  if (!shards_[shard_idx]) {
    auto sf = SafetensorsFile::open(shard_paths_[shard_idx]);
    if (!sf) return sf.status();
    shards_[shard_idx] = std::move(sf.value());
  }
  return shards_[shard_idx].get();
}

bool SafetensorsArchive::contains(std::string_view name) const {
  return weight_to_shard_.find(std::string(name)) != weight_to_shard_.end();
}

Result<TensorView> SafetensorsArchive::tensor(std::string_view name) {
  const auto it = weight_to_shard_.find(std::string(name));
  if (it == weight_to_shard_.end()) {
    return Status::err(ErrorCode::BoundsError, "Tensor not found in archive: " + std::string(name));
  }
  auto shard_res = get_or_open_shard(it->second);
  if (!shard_res) return shard_res.status();
  return shard_res.value()->tensor(name);
}

std::vector<std::string> SafetensorsArchive::tensor_names() const { return ordered_names_; }

size_t SafetensorsArchive::tensor_count() const { return ordered_names_.size(); }

Result<std::vector<std::pair<std::filesystem::path, std::string>>>
SafetensorsArchive::verify_and_checksum() {
  std::vector<std::pair<std::filesystem::path, std::string>> results;
  results.reserve(shard_paths_.size());
  for (size_t i = 0; i < shard_paths_.size(); ++i) {
    auto shard_res = get_or_open_shard(i);
    if (!shard_res) return shard_res.status();
    Status st = shard_res.value()->verify_all();
    if (!st) return st;
    auto digest = shard_res.value()->sha256_hex();
    if (!digest) return digest.status();
    results.emplace_back(shard_paths_[i], std::move(digest.value()));
  }
  return results;
}

uint64_t SafetensorsArchive::total_mapped_bytes() const {
  uint64_t total = 0;
  for (const auto& s : shards_) {
    if (s) total += static_cast<uint64_t>(s->file_size());
  }
  return total;
}

}  // namespace aether
