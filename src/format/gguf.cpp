#include "aether/format/gguf.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "aether/core/sha256.hpp"

namespace aether {

namespace {

enum class GgufValType : uint32_t {
  Uint8 = 0,
  Int8 = 1,
  Uint16 = 2,
  Int16 = 3,
  Uint32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  Uint64 = 10,
  Int64 = 11,
  Float64 = 12,
};

struct ByteCursor {
  const std::byte* data = nullptr;
  size_t size = 0;
  size_t pos = 0;

  bool has(size_t n) const { return n <= size && pos <= size - n; }

  template <typename T>
  Result<T> read_le() {
    if (!has(sizeof(T))) {
      return Status::err(ErrorCode::BoundsError, "Unexpected EOF reading GGUF binary field");
    }
    T val{};
    std::memcpy(&val, data + pos, sizeof(T));
    pos += sizeof(T);
    return val;
  }

  Result<std::string> read_string() {
    auto len_res = read_le<uint64_t>();
    if (!len_res) return len_res.status();
    const uint64_t len = len_res.value();
    if (len > 16ull * 1024ull * 1024ull || !has(static_cast<size_t>(len))) {
      return Status::err(ErrorCode::BoundsError, "GGUF string length exceeds bounds");
    }
    std::string s(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
    pos += static_cast<size_t>(len);
    return s;
  }
};

Status skip_or_read_gguf_value(ByteCursor& cur, uint32_t type_id, GgufMetadataValue* out,
                               size_t depth) {
  if (depth > 8) {
    return Status::err(ErrorCode::ParseError, "GGUF array nesting depth exceeded limit");
  }
  switch (static_cast<GgufValType>(type_id)) {
    case GgufValType::Uint8: {
      auto v = cur.read_le<uint8_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<uint64_t>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Int8: {
      auto v = cur.read_le<int8_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<int64_t>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Uint16: {
      auto v = cur.read_le<uint16_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<uint64_t>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Int16: {
      auto v = cur.read_le<int16_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<int64_t>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Uint32: {
      auto v = cur.read_le<uint32_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<uint64_t>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Int32: {
      auto v = cur.read_le<int32_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<int64_t>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Float32: {
      auto v = cur.read_le<float>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = static_cast<double>(v.value()); }
      return Status::ok();
    }
    case GgufValType::Bool: {
      auto v = cur.read_le<uint8_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = (v.value() != 0); }
      return Status::ok();
    }
    case GgufValType::String: {
      auto s = cur.read_string();
      if (!s) return s.status();
      if (out) { out->type = type_id; out->scalar = std::move(s.value()); }
      return Status::ok();
    }
    case GgufValType::Uint64: {
      auto v = cur.read_le<uint64_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = v.value(); }
      return Status::ok();
    }
    case GgufValType::Int64: {
      auto v = cur.read_le<int64_t>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = v.value(); }
      return Status::ok();
    }
    case GgufValType::Float64: {
      auto v = cur.read_le<double>();
      if (!v) return v.status();
      if (out) { out->type = type_id; out->scalar = v.value(); }
      return Status::ok();
    }
    case GgufValType::Array: {
      auto elem_type = cur.read_le<uint32_t>();
      if (!elem_type) return elem_type.status();
      auto len_res = cur.read_le<uint64_t>();
      if (!len_res) return len_res.status();
      const uint64_t len = len_res.value();
      if (len > GgufFile::kMaxCount || len > cur.size - cur.pos) {
        return Status::err(ErrorCode::BoundsError, "GGUF array length exceeds file bounds");
      }
      for (uint64_t i = 0; i < len; ++i) {
        GgufMetadataValue elem;
        Status st = skip_or_read_gguf_value(cur, elem_type.value(), out ? &elem : nullptr, depth + 1);
        if (!st) return st;
        if (out && len <= 512000ull) {
          if (static_cast<GgufValType>(elem_type.value()) == GgufValType::String &&
              std::holds_alternative<std::string>(elem.scalar)) {
            out->str_array.push_back(std::move(std::get<std::string>(elem.scalar)));
          } else if (std::holds_alternative<int64_t>(elem.scalar)) {
            out->int_array.push_back(std::get<int64_t>(elem.scalar));
          } else if (std::holds_alternative<uint64_t>(elem.scalar)) {
            out->int_array.push_back(static_cast<int64_t>(std::get<uint64_t>(elem.scalar)));
          } else if (std::holds_alternative<double>(elem.scalar)) {
            out->float_array.push_back(std::get<double>(elem.scalar));
          }
        }
      }
      if (out) {
        out->type = type_id;
        out->array_len = static_cast<size_t>(len);
      }
      return Status::ok();
    }
    default:
      return Status::err(ErrorCode::ParseError,
                         "Unknown GGUF metadata type id: " + std::to_string(type_id));
  }
}

struct GgmlLayout {
  uint64_t block_size = 0;
  uint64_t type_bytes = 0;
};

GgmlLayout ggml_layout(uint32_t type_id) {
  switch (static_cast<GgmlType>(type_id)) {
    case GgmlType::F32: return {1, 4};
    case GgmlType::F16: return {1, 2};
    case GgmlType::BF16: return {1, 2};
    case GgmlType::I8: return {1, 1};
    case GgmlType::I16: return {1, 2};
    case GgmlType::I32: return {1, 4};
    case GgmlType::I64: return {1, 8};
    case GgmlType::F64: return {1, 8};
    case GgmlType::Q4_0: return {32, 18};
    case GgmlType::Q4_1: return {32, 20};
    case GgmlType::Q5_0: return {32, 22};
    case GgmlType::Q5_1: return {32, 24};
    case GgmlType::Q8_0: return {32, 34};
    case GgmlType::Q8_1: return {32, 36};
    case GgmlType::Q2_K: return {256, 84};
    case GgmlType::Q3_K: return {256, 110};
    case GgmlType::AQ2_0: return {32, 12};
    case GgmlType::Q4_K: return {256, 144};
    case GgmlType::MXFP4: return {32, 17};
    case GgmlType::Q5_K: return {256, 176};
    case GgmlType::Q6_K: return {256, 210};
    case GgmlType::Q8_K: return {256, 292};
    case GgmlType::IQ2_XXS: return {256, 66};
    case GgmlType::IQ2_XS: return {256, 74};
    case GgmlType::IQ3_XXS: return {256, 98};
    case GgmlType::IQ1_S: return {256, 50};
    case GgmlType::IQ4_NL: return {32, 18};
    case GgmlType::IQ3_S: return {256, 110};
    case GgmlType::IQ2_S: return {256, 82};
    case GgmlType::IQ4_XS: return {256, 136};
    case GgmlType::IQ1_M: return {256, 56};
    default: return {0, 0};
  }
}

}  // namespace

const char* ggml_type_name(uint32_t type_id) {
  switch (static_cast<GgmlType>(type_id)) {
    case GgmlType::F32: return "F32";
    case GgmlType::F16: return "F16";
    case GgmlType::Q4_0: return "Q4_0";
    case GgmlType::Q4_1: return "Q4_1";
    case GgmlType::Q5_0: return "Q5_0";
    case GgmlType::Q5_1: return "Q5_1";
    case GgmlType::Q8_0: return "Q8_0";
    case GgmlType::Q8_1: return "Q8_1";
    case GgmlType::Q2_K: return "Q2_K";
    case GgmlType::Q3_K: return "Q3_K";
    case GgmlType::AQ2_0: return "AQ2_0";
    case GgmlType::Q4_K: return "Q4_K";
    case GgmlType::MXFP4: return "MXFP4";
    case GgmlType::Q5_K: return "Q5_K";
    case GgmlType::Q6_K: return "Q6_K";
    case GgmlType::Q8_K: return "Q8_K";
    case GgmlType::IQ2_XXS: return "IQ2_XXS";
    case GgmlType::IQ2_XS: return "IQ2_XS";
    case GgmlType::IQ3_XXS: return "IQ3_XXS";
    case GgmlType::IQ1_S: return "IQ1_S";
    case GgmlType::IQ4_NL: return "IQ4_NL";
    case GgmlType::IQ3_S: return "IQ3_S";
    case GgmlType::IQ2_S: return "IQ2_S";
    case GgmlType::IQ4_XS: return "IQ4_XS";
    case GgmlType::I8: return "I8";
    case GgmlType::I16: return "I16";
    case GgmlType::I32: return "I32";
    case GgmlType::I64: return "I64";
    case GgmlType::F64: return "F64";
    case GgmlType::IQ1_M: return "IQ1_M";
    case GgmlType::BF16: return "BF16";
  }
  return "UNKNOWN";
}

Result<std::unique_ptr<GgufFile>> GgufFile::open(const std::filesystem::path& path) {
  auto mmap_res = MmapFile::open(path);
  if (!mmap_res) return mmap_res.status();

  auto gf = std::make_unique<GgufFile>();
  gf->mmap_ = std::move(mmap_res.value());
  gf->path_ = path;

  ByteCursor cur{gf->mmap_.data(), gf->mmap_.size(), 0};
  auto magic = cur.read_le<uint32_t>();
  if (!magic || magic.value() != kMagic) {
    return Status::err(ErrorCode::ParseError, "Invalid GGUF magic bytes");
  }
  auto version = cur.read_le<uint32_t>();
  if (!version || (version.value() != 2 && version.value() != 3)) {
    return Status::err(ErrorCode::ParseError, "Unsupported GGUF version (expected 2 or 3)");
  }
  gf->version_ = version.value();

  auto tensor_cnt = cur.read_le<uint64_t>();
  auto kv_cnt = cur.read_le<uint64_t>();
  if (!tensor_cnt || !kv_cnt) {
    return Status::err(ErrorCode::BoundsError, "Truncated GGUF header");
  }
  if (tensor_cnt.value() > kMaxCount || kv_cnt.value() > kMaxCount) {
    return Status::err(ErrorCode::BoundsError, "GGUF tensor/KV count exceeds safety cap");
  }

  for (uint64_t i = 0; i < kv_cnt.value(); ++i) {
    auto key = cur.read_string();
    if (!key) return key.status();
    auto val_type = cur.read_le<uint32_t>();
    if (!val_type) return val_type.status();
    GgufMetadataValue val;
    Status st = skip_or_read_gguf_value(cur, val_type.value(), &val, 0);
    if (!st) return st;
    if (key.value() == "general.alignment") {
      uint64_t align = 32;
      if (std::holds_alternative<uint64_t>(val.scalar)) align = std::get<uint64_t>(val.scalar);
      else if (std::holds_alternative<int64_t>(val.scalar)) {
        const auto s = std::get<int64_t>(val.scalar);
        if (s <= 0) return Status::err(ErrorCode::ParseError, "Non-positive general.alignment");
        align = static_cast<uint64_t>(s);
      }
      if (align == 0 || (align & (align - 1)) != 0 || align > (1ull << 20)) {
        return Status::err(ErrorCode::ParseError, "GGUF general.alignment must be a reasonable power of two");
      }
      gf->alignment_ = static_cast<uint32_t>(align);
    }
    gf->metadata_.insert_or_assign(std::move(key.value()), std::move(val));
  }

  gf->tensors_.reserve(static_cast<size_t>(tensor_cnt.value()));
  for (uint64_t i = 0; i < tensor_cnt.value(); ++i) {
    GgufTensorInfo info;
    auto name_res = cur.read_string();
    if (!name_res) return name_res.status();
    info.name = std::move(name_res.value());

    auto nd_res = cur.read_le<uint32_t>();
    if (!nd_res) return nd_res.status();
    if (nd_res.value() > 4) {
      return Status::err(ErrorCode::BoundsError, "GGUF tensor n_dims > 4 in: " + info.name);
    }
    info.n_dims = nd_res.value();
    info.dims.reserve(info.n_dims);
    for (uint32_t d = 0; d < info.n_dims; ++d) {
      auto dim_res = cur.read_le<uint64_t>();
      if (!dim_res) return dim_res.status();
      if (dim_res.value() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Status::err(ErrorCode::BoundsError, "GGUF tensor dimension overflow in: " + info.name);
      }
      info.dims.push_back(static_cast<int64_t>(dim_res.value()));
    }

    auto type_res = cur.read_le<uint32_t>();
    auto off_res = cur.read_le<uint64_t>();
    if (!type_res || !off_res) {
      return Status::err(ErrorCode::BoundsError, "Truncated GGUF tensor descriptor");
    }
    info.type = type_res.value();
    info.offset = off_res.value();

    const GgmlLayout layout = ggml_layout(info.type);
    if (info.type == static_cast<uint32_t>(GgmlType::MXFP4) &&
        (info.dims.empty() || info.dims[0] % 32 != 0)) {
      return Status::err(ErrorCode::BoundsError, "Incomplete MXFP4 row: " + info.name);
    }
    if (layout.block_size > 0) {
      auto numel_res = checked_numel(info.dims);
      if (!numel_res) return numel_res.status();
      const uint64_t n = numel_res.value();
      if (n % layout.block_size != 0) {
        return Status::err(ErrorCode::BoundsError, "GGUF tensor elements not divisible by block size: " + info.name);
      }
      const uint64_t blocks = n / layout.block_size;
      if (blocks > std::numeric_limits<uint64_t>::max() / layout.type_bytes) {
        return Status::err(ErrorCode::BoundsError, "GGUF tensor byte size overflow: " + info.name);
      }
      info.byte_size = blocks * layout.type_bytes;
    }

    if (!gf->tensor_index_.emplace(info.name, gf->tensors_.size()).second)
      return Status::err(ErrorCode::ParseError, "Duplicate GGUF tensor: " + info.name);
    gf->tensors_.push_back(std::move(info));
  }

  const uint64_t align = gf->alignment_;
  const uint64_t pos = static_cast<uint64_t>(cur.pos);
  gf->data_offset_ = ((pos + align - 1) / align) * align;
  if (gf->data_offset_ > gf->mmap_.size()) {
    return Status::err(ErrorCode::BoundsError, "GGUF tensor data section starts past EOF");
  }

  Status bounds = gf->verify_bounds();
  if (!bounds) return bounds;
  return gf;
}

const GgufTensorInfo* GgufFile::find_tensor(std::string_view name) const {
  const auto it = tensor_index_.find(name);
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

Status GgufFile::verify_bounds() const {
  const uint64_t fsize = static_cast<uint64_t>(mmap_.size());
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const auto& t : tensors_) {
    if (t.offset > fsize - data_offset_) {
      return Status::err(ErrorCode::BoundsError, "GGUF tensor offset exceeds file size: " + t.name);
    }
    if (t.byte_size > (fsize - data_offset_ - t.offset)) {
      return Status::err(ErrorCode::BoundsError, "GGUF tensor data exceeds file size: " + t.name);
    }
    if (t.byte_size) ranges.emplace_back(t.offset, t.offset + t.byte_size);
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second)
      return Status::err(ErrorCode::BoundsError, "Overlapping GGUF tensors");
  return Status::ok();
}

const GgufMetadataValue* GgufFile::find_meta(std::string_view key) const {
  const auto it = metadata_.find(key);
  return it == metadata_.end() ? nullptr : &it->second;
}

Result<std::string> GgufFile::get_string(std::string_view key) const {
  const auto* m = find_meta(key);
  if (!m || !std::holds_alternative<std::string>(m->scalar)) {
    return Status::err(ErrorCode::ParseError, "Missing string GGUF key: " + std::string(key));
  }
  return std::get<std::string>(m->scalar);
}

Result<int64_t> GgufFile::get_int(std::string_view key) const {
  const auto* m = find_meta(key);
  if (!m) return Status::err(ErrorCode::ParseError, "Missing int GGUF key: " + std::string(key));
  if (std::holds_alternative<int64_t>(m->scalar)) return std::get<int64_t>(m->scalar);
  if (std::holds_alternative<uint64_t>(m->scalar)) return static_cast<int64_t>(std::get<uint64_t>(m->scalar));
  return Status::err(ErrorCode::ParseError, "Non-integer GGUF key: " + std::string(key));
}

Result<double> GgufFile::get_double(std::string_view key) const {
  const auto* m = find_meta(key);
  if (!m) return Status::err(ErrorCode::ParseError, "Missing number GGUF key: " + std::string(key));
  if (std::holds_alternative<double>(m->scalar)) return std::get<double>(m->scalar);
  if (std::holds_alternative<int64_t>(m->scalar)) return static_cast<double>(std::get<int64_t>(m->scalar));
  if (std::holds_alternative<uint64_t>(m->scalar)) return static_cast<double>(std::get<uint64_t>(m->scalar));
  return Status::err(ErrorCode::ParseError, "Non-numeric GGUF key: " + std::string(key));
}

Result<std::vector<std::string>> GgufFile::get_string_array(std::string_view key) const {
  const auto* m = find_meta(key);
  if (!m) return Status::err(ErrorCode::ParseError, "Missing array GGUF key: " + std::string(key));
  return m->str_array;
}

Result<std::vector<int64_t>> GgufFile::get_int_array(std::string_view key) const {
  const auto* m = find_meta(key);
  if (!m) return Status::err(ErrorCode::ParseError, "Missing int array GGUF key: " + std::string(key));
  return m->int_array;
}

Result<std::vector<double>> GgufFile::get_float_array(std::string_view key) const {
  const auto* m = find_meta(key);
  if (!m) return Status::err(ErrorCode::ParseError, "Missing float array GGUF key: " + std::string(key));
  return m->float_array;
}

Result<std::span<const std::byte>> GgufFile::tensor_bytes(std::string_view name) const {
  const GgufTensorInfo* info = find_tensor(name);
  if (!info) {
    return Status::err(ErrorCode::BoundsError, "Tensor not found in GGUF: " + std::string(name));
  }
  const uint64_t abs_off = data_offset_ + info->offset;
  if (abs_off > mmap_.size() || info->byte_size > mmap_.size() - abs_off) {
    return Status::err(ErrorCode::BoundsError, "GGUF tensor byte span out of bounds: " + info->name);
  }
  return std::span<const std::byte>(mmap_.data() + abs_off, static_cast<size_t>(info->byte_size));
}

Result<TensorView> GgufFile::tensor_view(std::string_view name) const {
  const GgufTensorInfo* info = find_tensor(name);
  if (!info) {
    return Status::err(ErrorCode::BoundsError, "Tensor not found in GGUF: " + std::string(name));
  }
  DType dt = DType::F32;
  switch (static_cast<GgmlType>(info->type)) {
    case GgmlType::F32: dt = DType::F32; break;
    case GgmlType::F16: dt = DType::F16; break;
    case GgmlType::BF16: dt = DType::BF16; break;
    default:
      return Status::err(ErrorCode::Unimplemented,
                         std::string("Quantized GGUF tensor execution is planned for Phase 6 (type ") +
                             ggml_type_name(info->type) + ")");
  }
  // GGUF stores dims in ggml reverse order (ne0, ne1, ...); reverse to row-major [rows, cols].
  std::vector<int64_t> row_major_shape(info->dims.rbegin(), info->dims.rend());
  const uint64_t abs_off = data_offset_ + info->offset;
  TensorView tv{
      mmap_.data() + abs_off,
      static_cast<size_t>(info->byte_size),
      std::move(row_major_shape),
      dt,
  };
  Status st = tv.validate();
  if (!st) return st;
  return tv;
}

Result<std::string> GgufFile::sha256_hex() const {
  return Sha256::to_hex(Sha256::hash_bytes(mmap_.span()));
}

}  // namespace aether
