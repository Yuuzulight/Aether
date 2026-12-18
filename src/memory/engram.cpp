#include "aether/memory/engram.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_set>

#include "aether/format/json.hpp"

namespace aether {

namespace {

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

std::string normalize_token_for_engram(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  size_t i = 0;
  bool last_space = false;
  while (i < raw.size()) {
    const uint8_t c0 = static_cast<uint8_t>(raw[i]);
    // GPT-2 BPE byte markers: U+0120 ('Ä ' = C4 A0 -> space), U+010A ('ÄŠ' = C4 8A -> space),
    // U+0109 ('Ä‰' = C4 89 -> space)
    if (c0 == 0xC4u && i + 1 < raw.size()) {
      const uint8_t c1 = static_cast<uint8_t>(raw[i + 1]);
      if (c1 == 0xA0u || c1 == 0x8Au || c1 == 0x89u) {
        if (!last_space) {
          out.push_back(' ');
          last_space = true;
        }
        i += 2;
        continue;
      }
    }
    // Fold common Latin-1 supplement accented letters (U+00C0..U+00FF -> UTF-8 C3 80..BF)
    if (c0 == 0xC3u && i + 1 < raw.size()) {
      const uint8_t c1 = static_cast<uint8_t>(raw[i + 1]);
      char folded = 0;
      if ((c1 >= 0x80u && c1 <= 0x85u) || (c1 >= 0xA0u && c1 <= 0xA5u)) folded = 'a';
      else if (c1 == 0x87u || c1 == 0xA7u) folded = 'c';
      else if ((c1 >= 0x88u && c1 <= 0x8Bu) || (c1 >= 0xA8u && c1 <= 0xABu)) folded = 'e';
      else if ((c1 >= 0x8Cu && c1 <= 0x8Fu) || (c1 >= 0xACu && c1 <= 0xAFu)) folded = 'i';
      else if (c1 == 0x91u || c1 == 0xB1u) folded = 'n';
      else if ((c1 >= 0x92u && c1 <= 0x96u) || (c1 >= 0xB2u && c1 <= 0xB6u)) folded = 'o';
      else if ((c1 >= 0x99u && c1 <= 0x9Cu) || (c1 >= 0xB9u && c1 <= 0xBCu)) folded = 'u';
      else if (c1 == 0x9Du || c1 == 0xBDu || c1 == 0xBFu) folded = 'y';
      if (folded != 0) {
        out.push_back(folded);
        last_space = false;
        i += 2;
        continue;
      }
    }
    if (c0 == ' ' || c0 == '\t' || c0 == '\n' || c0 == '\r') {
      if (!last_space) {
        out.push_back(' ');
        last_space = true;
      }
      ++i;
      continue;
    }
    if (c0 >= 'A' && c0 <= 'Z') {
      out.push_back(static_cast<char>(c0 - 'A' + 'a'));
    } else {
      out.push_back(static_cast<char>(c0));
    }
    last_space = false;
    ++i;
  }
  while (out.size() > 1 && out.front() == ' ') out.erase(out.begin());
  while (out.size() > 1 && out.back() == ' ') out.pop_back();
  return out;
}

std::vector<float> tensor_view_to_f32_vec(const TensorView& tv) {
  auto nr = tv.numel();
  if (!nr) return {};
  std::vector<float> out(static_cast<size_t>(nr.value()));
  if (tv.dtype == DType::F32) {
    std::memcpy(out.data(), tv.data, out.size() * sizeof(float));
  } else if (tv.dtype == DType::F16) {
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(src[i]);
  } else if (tv.dtype == DType::BF16) {
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(src[i]);
  }
  return out;
}

Status decode_row_to_f32(DType dt, std::span<const std::byte> src, std::span<float> dst) {
  if (dt == DType::F32) {
    if (src.size() != dst.size() * sizeof(float)) {
      return Status::err(ErrorCode::BoundsError, "Engram F32 row size mismatch");
    }
    std::memcpy(dst.data(), src.data(), src.size());
    return Status::ok();
  }
  if (dt == DType::F16) {
    if (src.size() != dst.size() * sizeof(uint16_t)) {
      return Status::err(ErrorCode::BoundsError, "Engram F16 row size mismatch");
    }
    const auto* p = reinterpret_cast<const uint16_t*>(src.data());
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = f16_to_f32(p[i]);
    return Status::ok();
  }
  if (dt == DType::BF16) {
    if (src.size() != dst.size() * sizeof(uint16_t)) {
      return Status::err(ErrorCode::BoundsError, "Engram BF16 row size mismatch");
    }
    const auto* p = reinterpret_cast<const uint16_t*>(src.data());
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = bf16_to_f32(p[i]);
    return Status::ok();
  }
  return Status::err(ErrorCode::InvalidArgument, "Unsupported Engram table dtype");
}

void encode_f32_slice(DType dt, std::span<const float> src, std::vector<std::byte>& dst_bytes) {
  const size_t elem_b = dtype_size(dt);
  const size_t old = dst_bytes.size();
  dst_bytes.resize(old + src.size() * elem_b);
  std::byte* out = dst_bytes.data() + old;
  if (dt == DType::F32) {
    std::memcpy(out, src.data(), src.size() * sizeof(float));
  } else if (dt == DType::F16) {
    auto* p = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_f16(src[i]);
  } else if (dt == DType::BF16) {
    auto* p = reinterpret_cast<uint16_t*>(out);
    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_bf16(src[i]);
  }
}

Status write_safetensors_file(const std::filesystem::path& path,
                              std::span<const std::pair<std::string, Tensor>> tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t cur_off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& [name, tensor] = tensors[i];
    if (i > 0) hdr << ",";
    const uint64_t bytes = tensor.raw_bytes().size();
    hdr << json_escape(name) << ":{\"dtype\":" << json_escape(dtype_name(tensor.dtype()))
        << ",\"shape\":[";
    for (size_t s = 0; s < tensor.shape().size(); ++s) {
      if (s > 0) hdr << ",";
      hdr << tensor.shape()[s];
    }
    hdr << "],\"data_offsets\":[" << cur_off << "," << (cur_off + bytes) << "]}";
    cur_off += bytes;
  }
  hdr << "}";
  const std::string hdr_str = hdr.str();
  const uint64_t hdr_len = hdr_str.size();

  std::ofstream out(path, std::ios::binary);
  if (!out) return Status::err(ErrorCode::IoError, "Cannot open safetensors output: " + path.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& [name, tensor] : tensors) {
    (void)name;
    out.write(reinterpret_cast<const char*>(tensor.raw_bytes().data()),
              static_cast<std::streamsize>(tensor.raw_bytes().size()));
  }
  if (!out) return Status::err(ErrorCode::IoError, "Failed writing safetensors: " + path.string());
  return Status::ok();
}

}  // namespace

Status EngramConfig::validate() const {
  if (hidden_size <= 0 || min_ngram_size <= 0 || max_ngram_size < min_ngram_size ||
      num_heads_per_order <= 0 || head_dim <= 0 || conv_kernel_size <= 0 || page_rows <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "EngramConfig has non-positive dimensions");
  }
  if (layer_ids.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "EngramConfig requires at least one layer_id");
  }
  if (table_dtype != DType::F32 && table_dtype != DType::F16 && table_dtype != DType::BF16) {
    return Status::err(ErrorCode::InvalidArgument, "EngramConfig table_dtype must be F32, F16, or BF16");
  }
  const size_t expected_tables =
      layer_ids.size() * static_cast<size_t>(num_orders()) * static_cast<size_t>(num_heads_per_order);
  if (table_sizes.size() != expected_tables) {
    return Status::err(ErrorCode::InvalidArgument,
                       "EngramConfig table_sizes length mismatch with layers * orders * heads");
  }
  for (uint64_t ts : table_sizes) {
    if (ts == 0) return Status::err(ErrorCode::InvalidArgument, "Engram table_size must be > 0");
  }
  if (!multipliers.empty()) {
    size_t expected_mult = 0;
    for (int32_t n = min_ngram_size; n <= max_ngram_size; ++n) {
      expected_mult += layer_ids.size() * static_cast<size_t>(num_heads_per_order) * static_cast<size_t>(n);
    }
    if (multipliers.size() != expected_mult) {
      return Status::err(ErrorCode::InvalidArgument, "EngramConfig multipliers length mismatch");
    }
  }
  return Status::ok();
}

Result<EngramConfig> EngramConfig::load_from_json_str(std::string_view json) {
  auto jres = parse_json(json);
  if (!jres || !jres.value().is_object()) {
    return Status::err(ErrorCode::InvalidArgument, "Engram config must be a JSON object");
  }
  const JsonValue& j = jres.value();
  EngramConfig cfg;
  if (const auto* v = j.get("hidden_size"); v && v->is_number()) cfg.hidden_size = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("min_ngram_size"); v && v->is_number()) cfg.min_ngram_size = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("max_ngram_size"); v && v->is_number()) cfg.max_ngram_size = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("num_heads_per_order"); v && v->is_number()) cfg.num_heads_per_order = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("head_dim"); v && v->is_number()) cfg.head_dim = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("conv_kernel_size"); v && v->is_number()) cfg.conv_kernel_size = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("pad_token_id"); v && v->is_number()) cfg.pad_token_id = static_cast<int32_t>(v->as_int());
  if (const auto* v = j.get("rms_norm_eps"); v && v->is_number()) cfg.rms_norm_eps = v->as_double(1e-6);
  if (const auto* v = j.get("use_sqrt_gate"); v && v->is_bool()) cfg.use_sqrt_gate = v->as_bool(false);
  if (const auto* v = j.get("auto_compress_tokenizer"); v && v->is_bool()) cfg.auto_compress_tokenizer = v->as_bool(false);
  if (const auto* v = j.get("page_rows"); v && v->is_number()) cfg.page_rows = static_cast<int32_t>(v->as_int());

  if (const auto* v = j.get("hash_mode"); v && v->is_string()) {
    if (v->as_string() == "polynomial_mod") cfg.hash_mode = EngramHashMode::PolynomialMod;
    else cfg.hash_mode = EngramHashMode::XorMultiplyMod;
  }
  if (const auto* v = j.get("table_dtype"); v && v->is_string()) {
    const std::string& dt = v->as_string();
    if (dt == "f16" || dt == "F16") cfg.table_dtype = DType::F16;
    else if (dt == "bf16" || dt == "BF16") cfg.table_dtype = DType::BF16;
    else cfg.table_dtype = DType::F32;
  }
  if (const auto* v = j.get("layer_ids"); v && v->is_array()) {
    for (const auto& item : v->as_array()) {
      cfg.layer_ids.push_back(static_cast<int32_t>(item.as_int()));
    }
  }
  if (const auto* v = j.get("table_sizes"); v && v->is_array()) {
    for (const auto& item : v->as_array()) {
      cfg.table_sizes.push_back(static_cast<uint64_t>(std::max<int64_t>(0, item.as_int())));
    }
  }
  if (const auto* v = j.get("multipliers"); v && v->is_array()) {
    for (const auto& item : v->as_array()) {
      cfg.multipliers.push_back(static_cast<uint64_t>(item.as_int()));
    }
  }
  if (const auto* v = j.get("compressed_vocab_map"); v && v->is_array()) {
    for (const auto& item : v->as_array()) {
      cfg.compressed_vocab_map.push_back(static_cast<int32_t>(item.as_int()));
    }
  }

  Status st = cfg.validate();
  if (!st) return st;
  return cfg;
}

Result<EngramConfig> EngramConfig::load_from_file(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    return Status::err(ErrorCode::IoError, "Cannot open Engram config: " + path.string());
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  return load_from_json_str(ss.str());
}

CompressedTokenizer CompressedTokenizer::identity(int32_t vocab_size) {
  CompressedTokenizer ct;
  const int32_t n = std::max<int32_t>(0, vocab_size);
  ct.id_map_.resize(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) ct.id_map_[static_cast<size_t>(i)] = i;
  ct.compressed_vocab_size_ = n;
  return ct;
}

CompressedTokenizer CompressedTokenizer::from_map(std::vector<int32_t> id_map) {
  CompressedTokenizer ct;
  int32_t max_id = -1;
  for (int32_t v : id_map) {
    if (v > max_id) max_id = v;
  }
  ct.id_map_ = std::move(id_map);
  ct.compressed_vocab_size_ = max_id + 1;
  return ct;
}

CompressedTokenizer CompressedTokenizer::build_from_tokenizer(const BpeTokenizer& tok) {
  const int32_t vocab_n = static_cast<int32_t>(tok.vocab_size());
  CompressedTokenizer ct;
  ct.id_map_.resize(static_cast<size_t>(vocab_n), 0);
  std::unordered_map<std::string, int32_t> canonical_to_id;
  canonical_to_id.reserve(static_cast<size_t>(vocab_n));

  int32_t next_id = 0;
  for (int32_t tid = 0; tid < vocab_n; ++tid) {
    std::string key;
    const std::string_view raw = tok.token_string(tid);
    if (tok.is_special_token(tid)) {
      key = "\x01S";
      key.append(raw);
    } else if (raw.empty()) {
      key = "\x01E" + std::to_string(tid);
    } else {
      key = normalize_token_for_engram(raw);
      if (key.empty()) key = " ";
    }
    auto [it, inserted] = canonical_to_id.emplace(std::move(key), next_id);
    if (inserted) ++next_id;
    ct.id_map_[static_cast<size_t>(tid)] = it->second;
  }
  ct.compressed_vocab_size_ = next_id;
  return ct;
}

int32_t CompressedTokenizer::compress(int32_t token_id) const {
  if (token_id < 0) return 0;
  if (id_map_.empty()) return token_id;
  if (static_cast<size_t>(token_id) < id_map_.size()) {
    return id_map_[static_cast<size_t>(token_id)];
  }
  return token_id;
}

Result<NgramHashMapping> NgramHashMapping::create(const EngramConfig& cfg,
                                                  CompressedTokenizer tokenizer) {
  Status st = cfg.validate();
  if (!st) return st;

  NgramHashMapping m;
  m.cfg_ = cfg;
  m.tokenizer_ = std::move(tokenizer);

  const int32_t L = static_cast<int32_t>(cfg.layer_ids.size());
  const int32_t O = cfg.num_orders();
  const int32_t H = cfg.num_heads_per_order;
  const size_t total_heads = static_cast<size_t>(L) * static_cast<size_t>(O) * static_cast<size_t>(H);

  m.head_row_offsets_.resize(total_heads, 0);
  uint64_t row_acc = 0;
  for (size_t i = 0; i < total_heads; ++i) {
    m.head_row_offsets_[i] = row_acc;
    row_acc += cfg.table_sizes[i];
  }
  m.total_rows_ = row_acc;
  m.row_bytes_ = static_cast<uint64_t>(cfg.head_dim) * dtype_size(cfg.table_dtype);
  m.page_bytes_ = static_cast<uint64_t>(cfg.page_rows) * m.row_bytes_;
  m.total_pages_ = (m.total_rows_ + static_cast<uint64_t>(cfg.page_rows) - 1) /
                   static_cast<uint64_t>(cfg.page_rows);

  m.mult_offsets_.resize(total_heads, 0);
  if (!cfg.multipliers.empty()) {
    m.effective_multipliers_ = cfg.multipliers;
    size_t off = 0;
    for (int32_t s = 0; s < L; ++s) {
      for (int32_t o = 0; o < O; ++o) {
        const int32_t n = cfg.min_ngram_size + o;
        for (int32_t h = 0; h < H; ++h) {
          const size_t flat = (static_cast<size_t>(s) * O + o) * H + h;
          m.mult_offsets_[flat] = off;
          off += static_cast<size_t>(n);
        }
      }
    }
  } else {
    size_t off = 0;
    for (int32_t s = 0; s < L; ++s) {
      for (int32_t o = 0; o < O; ++o) {
        const int32_t n = cfg.min_ngram_size + o;
        for (int32_t h = 0; h < H; ++h) {
          const size_t flat = (static_cast<size_t>(s) * O + o) * H + h;
          m.mult_offsets_[flat] = off;
          for (int32_t k = 0; k < n; ++k) {
            const uint64_t seed =
                (((static_cast<uint64_t>(s) * 1315423911ULL + static_cast<uint64_t>(o) * 2654435761ULL +
                   static_cast<uint64_t>(h) * 2246822519ULL) ^
                  static_cast<uint64_t>(k + 1) * 3266489917ULL) +
                 1ULL);
            uint64_t mult = splitmix64(seed) | 1ULL;
            m.effective_multipliers_.push_back(mult);
          }
          off += static_cast<size_t>(n);
        }
      }
    }
  }

  return m;
}

uint64_t NgramHashMapping::hash_slot(int32_t layer_slot, int32_t order_idx, int32_t head_idx,
                                     std::span<const int32_t> token_history) const {
  const int32_t O = cfg_.num_orders();
  const int32_t H = cfg_.num_heads_per_order;
  const int32_t n = cfg_.min_ngram_size + order_idx;
  const size_t flat = (static_cast<size_t>(layer_slot) * O + order_idx) * H + head_idx;
  const uint64_t table_mod = cfg_.table_sizes[flat];
  const size_t mult_off = mult_offsets_[flat];

  const int32_t pad_c = tokenizer_.compress(cfg_.pad_token_id);
  const size_t hist_len = token_history.size();

  if (cfg_.hash_mode == EngramHashMode::PolynomialMod) {
    uint64_t acc = 0;
    for (int32_t k = 0; k < n; ++k) {
      const int32_t back_idx = n - 1 - k;
      const int32_t tok = (static_cast<size_t>(back_idx) < hist_len)
                              ? tokenizer_.compress(token_history[hist_len - 1 - back_idx])
                              : pad_c;
      const uint64_t m = effective_multipliers_[mult_off + static_cast<size_t>(k)];
      acc = acc * m + static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 1ULL;
    }
    return acc % table_mod;
  }

  uint64_t acc = 0;
  for (int32_t k = 0; k < n; ++k) {
    const int32_t back_idx = n - 1 - k;
    const int32_t tok = (static_cast<size_t>(back_idx) < hist_len)
                            ? tokenizer_.compress(token_history[hist_len - 1 - back_idx])
                            : pad_c;
    const uint64_t m = effective_multipliers_[mult_off + static_cast<size_t>(k)];
    acc ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) * m;
  }
  return acc % table_mod;
}

uint64_t NgramHashMapping::global_row(int32_t layer_slot, int32_t order_idx, int32_t head_idx,
                                      std::span<const int32_t> token_history) const {
  const int32_t O = cfg_.num_orders();
  const int32_t H = cfg_.num_heads_per_order;
  const size_t flat = (static_cast<size_t>(layer_slot) * O + order_idx) * H + head_idx;
  return head_row_offsets_[flat] + hash_slot(layer_slot, order_idx, head_idx, token_history);
}

void NgramHashMapping::collect_step_page_ids(std::span<const int32_t> token_history,
                                             std::vector<uint64_t>& out_unique_pages) const {
  out_unique_pages.clear();
  const int32_t L = static_cast<int32_t>(cfg_.layer_ids.size());
  const int32_t O = cfg_.num_orders();
  const int32_t H = cfg_.num_heads_per_order;
  out_unique_pages.reserve(static_cast<size_t>(L) * O * H);
  for (int32_t s = 0; s < L; ++s) {
    for (int32_t o = 0; o < O; ++o) {
      for (int32_t h = 0; h < H; ++h) {
        const uint64_t grow = global_row(s, o, h, token_history);
        out_unique_pages.push_back(grow / static_cast<uint64_t>(cfg_.page_rows));
      }
    }
  }
  std::sort(out_unique_pages.begin(), out_unique_pages.end());
  out_unique_pages.erase(std::unique(out_unique_pages.begin(), out_unique_pages.end()),
                         out_unique_pages.end());
}

Status StandaloneEngramRuntime::write_standalone_package(
    const std::filesystem::path& out_dir, const EngramConfig& cfg,
    std::span<const float> flat_tables_f32,
    std::span<const std::pair<std::string, Tensor>> weight_tensors) {
  Status st = cfg.validate();
  if (!st) return st;

  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    return Status::err(ErrorCode::IoError, "Cannot create Engram output dir: " + out_dir.string());
  }

  auto map_res = NgramHashMapping::create(cfg, CompressedTokenizer::identity(0));
  if (!map_res) return map_res.status();
  const auto& mapping = map_res.value();

  if (flat_tables_f32.size() != static_cast<size_t>(mapping.total_rows() * cfg.head_dim)) {
    return Status::err(ErrorCode::BoundsError, "flat_tables_f32 size mismatch with EngramConfig");
  }

  // Write engram_config.json
  {
    std::ostringstream js;
    js << "{\n";
    js << "  \"hidden_size\": " << cfg.hidden_size << ",\n";
    js << "  \"min_ngram_size\": " << cfg.min_ngram_size << ",\n";
    js << "  \"max_ngram_size\": " << cfg.max_ngram_size << ",\n";
    js << "  \"num_heads_per_order\": " << cfg.num_heads_per_order << ",\n";
    js << "  \"head_dim\": " << cfg.head_dim << ",\n";
    js << "  \"conv_kernel_size\": " << cfg.conv_kernel_size << ",\n";
    js << "  \"pad_token_id\": " << cfg.pad_token_id << ",\n";
    js << "  \"rms_norm_eps\": " << cfg.rms_norm_eps << ",\n";
    js << "  \"use_sqrt_gate\": " << (cfg.use_sqrt_gate ? "true" : "false") << ",\n";
    js << "  \"auto_compress_tokenizer\": " << (cfg.auto_compress_tokenizer ? "true" : "false") << ",\n";
    js << "  \"hash_mode\": "
       << json_escape(cfg.hash_mode == EngramHashMode::PolynomialMod ? "polynomial_mod"
                                                                     : "xor_mul_mod")
       << ",\n";
    js << "  \"table_dtype\": " << json_escape(dtype_name(cfg.table_dtype)) << ",\n";
    js << "  \"page_rows\": " << cfg.page_rows << ",\n";
    js << "  \"layer_ids\": [";
    for (size_t i = 0; i < cfg.layer_ids.size(); ++i) {
      if (i > 0) js << ", ";
      js << cfg.layer_ids[i];
    }
    js << "],\n  \"table_sizes\": [";
    for (size_t i = 0; i < cfg.table_sizes.size(); ++i) {
      if (i > 0) js << ", ";
      js << cfg.table_sizes[i];
    }
    js << "]";
    if (!cfg.multipliers.empty()) {
      js << ",\n  \"multipliers\": [";
      for (size_t i = 0; i < cfg.multipliers.size(); ++i) {
        if (i > 0) js << ", ";
        js << cfg.multipliers[i];
      }
      js << "]";
    }
    if (!cfg.compressed_vocab_map.empty()) {
      js << ",\n  \"compressed_vocab_map\": [";
      for (size_t i = 0; i < cfg.compressed_vocab_map.size(); ++i) {
        if (i > 0) js << ", ";
        js << cfg.compressed_vocab_map[i];
      }
      js << "]";
    }
    js << "\n}\n";

    std::ofstream cf(out_dir / "engram_config.json", std::ios::binary);
    if (!cf) return Status::err(ErrorCode::IoError, "Cannot write engram_config.json");
    cf << js.str();
  }

  // Write engram_weights.safetensors
  st = write_safetensors_file(out_dir / "engram_weights.safetensors", weight_tensors);
  if (!st) return st;

  // Write page-aligned engram_tables.bin
  std::vector<std::byte> table_bytes;
  table_bytes.reserve(static_cast<size_t>(mapping.total_pages() * mapping.page_bytes()));
  encode_f32_slice(cfg.table_dtype, flat_tables_f32, table_bytes);
  table_bytes.resize(static_cast<size_t>(mapping.total_pages() * mapping.page_bytes()), std::byte{0});

  std::ofstream tf(out_dir / "engram_tables.bin", std::ios::binary);
  if (!tf) return Status::err(ErrorCode::IoError, "Cannot write engram_tables.bin");
  tf.write(reinterpret_cast<const char*>(table_bytes.data()),
           static_cast<std::streamsize>(table_bytes.size()));
  if (!tf) return Status::err(ErrorCode::IoError, "Failed writing engram_tables.bin");
  return Status::ok();
}

Result<std::unique_ptr<StandaloneEngramRuntime>> StandaloneEngramRuntime::load(
    const std::filesystem::path& engram_dir, uint64_t ram_budget_bytes, uint64_t vram_budget_bytes,
    CudaBackend* cuda_backend, const BpeTokenizer* tokenizer) {
  std::error_code ec;
  if (!std::filesystem::is_directory(engram_dir, ec)) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Standalone Engram path must be a directory: " + engram_dir.string());
  }

  auto cfg_res = EngramConfig::load_from_file(engram_dir / "engram_config.json");
  if (!cfg_res) return cfg_res.status();
  const EngramConfig& cfg = cfg_res.value();

  CompressedTokenizer ct = !cfg.compressed_vocab_map.empty()
                               ? CompressedTokenizer::from_map(cfg.compressed_vocab_map)
                               : (cfg.auto_compress_tokenizer && tokenizer != nullptr)
                                     ? CompressedTokenizer::build_from_tokenizer(*tokenizer)
                                     : CompressedTokenizer::identity(0);

  auto map_res = NgramHashMapping::create(cfg, std::move(ct));
  if (!map_res) return map_res.status();

  auto arch_res = SafetensorsArchive::open(engram_dir / "engram_weights.safetensors");
  if (!arch_res) return arch_res.status();

  auto rt = std::unique_ptr<StandaloneEngramRuntime>(new StandaloneEngramRuntime());
  rt->dir_path_ = engram_dir;
  rt->cfg_ = cfg;
  rt->mapping_ = std::move(map_res.value());
  rt->weights_archive_ = std::move(arch_res.value());
  rt->total_table_bytes_ = rt->mapping_.total_pages() * rt->mapping_.page_bytes();

  // Default RAM budget allows full RAM caching unless explicitly capped below table size for NVMe streaming.
  const uint64_t eff_ram_budget =
      (ram_budget_bytes > 0) ? ram_budget_bytes : rt->total_table_bytes_;

  ThreeTierConfig tc;
  tc.page_count = rt->mapping_.total_pages();
  tc.page_bytes = rt->mapping_.page_bytes();
  tc.vram_budget_bytes = vram_budget_bytes;
  tc.ram_budget_bytes = eff_ram_budget;
  auto pt_res = ThreeTierPagedTable::create(engram_dir / "engram_tables.bin", tc, cuda_backend);
  if (!pt_res) return pt_res.status();
  rt->paged_table_ = std::move(pt_res.value());

  const int32_t H = cfg.hidden_size;
  const int32_t E = cfg.engram_dim();
  const int32_t K = cfg.conv_kernel_size;

  rt->slots_.reserve(cfg.layer_ids.size());
  for (size_t s = 0; s < cfg.layer_ids.size(); ++s) {
    const int32_t lid = cfg.layer_ids[s];
    const std::string p = "engram.layers." + std::to_string(lid) + ".";
    auto wk = rt->weights_archive_->tensor(p + "w_k.weight");
    auto wv = rt->weights_archive_->tensor(p + "w_v.weight");
    auto nh = rt->weights_archive_->tensor(p + "norm_h.weight");
    auto nk = rt->weights_archive_->tensor(p + "norm_k.weight");
    auto cw = rt->weights_archive_->tensor(p + "conv.weight");
    if (!wk) return wk.status();
    if (!wv) return wv.status();
    if (!nh) return nh.status();
    if (!nk) return nk.status();
    if (!cw) return cw.status();

    if (wk.value().shape != std::vector<int64_t>{H, E} ||
        wv.value().shape != std::vector<int64_t>{H, E} ||
        nh.value().shape != std::vector<int64_t>{H} ||
        nk.value().shape != std::vector<int64_t>{H} ||
        cw.value().shape != std::vector<int64_t>{H, K}) {
      return Status::err(ErrorCode::BoundsError,
                         "Engram weight shape mismatch at layer " + std::to_string(lid));
    }

    LayerSlot slot;
    slot.layer_id = lid;
    slot.weights.w_k = wk.value();
    slot.weights.w_v = wv.value();
    slot.weights.norm_h = nh.value();
    slot.weights.norm_k = nk.value();
    slot.weights.conv_w = cw.value();
    if (rt->weights_archive_->contains(p + "conv_norm.weight")) {
      auto cn = rt->weights_archive_->tensor(p + "conv_norm.weight");
      if (!cn) return cn.status();
      if (cn.value().shape != std::vector<int64_t>{H}) {
        return Status::err(ErrorCode::BoundsError, "Engram conv_norm shape mismatch");
      }
      slot.weights.conv_norm = cn.value();
    }
    if (K > 1) {
      slot.conv_state.assign(static_cast<size_t>(H) * static_cast<size_t>(K - 1), 0.0f);
    }
    rt->layer_to_slot_[lid] = static_cast<int32_t>(s);
    rt->slots_.push_back(std::move(slot));
  }

  rt->cpu_e_.assign(static_cast<size_t>(E), 0.0f);
  rt->cpu_k_.assign(static_cast<size_t>(H), 0.0f);
  rt->cpu_v_.assign(static_cast<size_t>(H), 0.0f);
  rt->cpu_h_norm_.assign(static_cast<size_t>(H), 0.0f);
  rt->cpu_k_norm_.assign(static_cast<size_t>(H), 0.0f);
  rt->cpu_gated_.assign(static_cast<size_t>(H), 0.0f);
  rt->cpu_conv_in_.assign(static_cast<size_t>(H), 0.0f);
  rt->row_scratch_.assign(static_cast<size_t>(rt->mapping_.row_bytes()), std::byte{0});

  if (cuda_backend) {
    Status st = rt->attach_cuda(cuda_backend);
    if (!st) return st;
  }
  return rt;
}

StandaloneEngramRuntime::~StandaloneEngramRuntime() {
  release_cuda_resources();
  paged_table_.reset();
}

void StandaloneEngramRuntime::release_cuda_resources() {
  if (!cuda_) return;
  CudaDriver::instance().set_current_context(cuda_->context());
  for (auto& sl : slots_) {
    for (CuDevicePtr* p : {&sl.d_w_k, &sl.d_w_v, &sl.d_norm_h, &sl.d_norm_k,
                           &sl.d_conv_norm, &sl.d_conv_w, &sl.d_conv_state}) {
      if (*p) {
        cuda_->free_device(*p);
        *p = 0;
      }
    }
  }
  for (CuDevicePtr* p : {&d_e_, &d_k_, &d_v_, &d_h_norm_, &d_k_norm_,
                         &d_alpha_, &d_gated_, &d_conv_in_}) {
    if (*p) {
      cuda_->free_device(*p);
      *p = 0;
    }
  }
  cuda_ = nullptr;
}

Status StandaloneEngramRuntime::allocate_cuda_layer_and_scratch() {
  if (!cuda_) return Status::ok();
  auto& drv = CudaDriver::instance();
  drv.set_current_context(cuda_->context());

  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const size_t E = static_cast<size_t>(cfg_.engram_dim());
  const size_t K = static_cast<size_t>(cfg_.conv_kernel_size);

  auto alloc_buf = [&](CuDevicePtr& dst, size_t bytes) -> Status {
    auto r = drv.mem_alloc(bytes);
    if (!r) return r.status();
    dst = r.value();
    return Status::ok();
  };
  auto upload_tv = [&](CuDevicePtr& dst, const TensorView& tv) -> Status {
    auto r = cuda_->upload_bytes(tv.data, tv.byte_size);
    if (!r) return r.status();
    dst = r.value();
    return Status::ok();
  };

  // Maximum supported CUDA prompt chunk.
  Status st = alloc_buf(d_e_, 64 * E * sizeof(float));
  if (st) st = alloc_buf(d_k_, 64 * H * sizeof(float));
  if (st) st = alloc_buf(d_v_, 64 * H * sizeof(float));
  if (st) st = alloc_buf(d_h_norm_, 64 * H * sizeof(float));
  if (st) st = alloc_buf(d_k_norm_, 64 * H * sizeof(float));
  if (st) st = alloc_buf(d_alpha_, sizeof(float));
  if (st) st = alloc_buf(d_gated_, 64 * H * sizeof(float));
  if (st) st = alloc_buf(d_conv_in_, 64 * H * sizeof(float));
  if (!st) return st;

  for (auto& sl : slots_) {
    st = upload_tv(sl.d_w_k, sl.weights.w_k);
    if (st) st = upload_tv(sl.d_w_v, sl.weights.w_v);
    if (st) st = upload_tv(sl.d_norm_h, sl.weights.norm_h);
    if (st) st = upload_tv(sl.d_norm_k, sl.weights.norm_k);
    if (st && sl.weights.conv_norm) st = upload_tv(sl.d_conv_norm, *sl.weights.conv_norm);
    if (st) {
      std::vector<float> cw_f32 = tensor_view_to_f32_vec(sl.weights.conv_w);
      auto r = cuda_->upload_bytes(cw_f32.data(), cw_f32.size() * sizeof(float));
      if (!r) st = r.status();
      else sl.d_conv_w = r.value();
    }
    if (st && K > 1) {
      std::vector<float> zeros(H * (K - 1), 0.0f);
      auto r = cuda_->upload_bytes(zeros.data(), zeros.size() * sizeof(float));
      if (!r) st = r.status();
      else sl.d_conv_state = r.value();
    }
    if (!st) return st;
  }
  return Status::ok();
}

Status StandaloneEngramRuntime::attach_cuda(CudaBackend* cuda_backend) {
  std::lock_guard<std::mutex> lock(mu_);
  release_cuda_resources();
  cuda_ = cuda_backend;
  if (!cuda_) return Status::ok();
  Status st = allocate_cuda_layer_and_scratch();
  if (!st) release_cuda_resources();
  return st;
}

void StandaloneEngramRuntime::detach_cuda() {
  std::lock_guard<std::mutex> lock(mu_);
  release_cuda_resources();
}

int32_t StandaloneEngramRuntime::find_slot(int32_t layer_idx) const {
  const auto it = layer_to_slot_.find(layer_idx);
  return it != layer_to_slot_.end() ? it->second : -1;
}

bool StandaloneEngramRuntime::has_layer(int32_t layer_idx) const {
  return find_slot(layer_idx) >= 0;
}

void StandaloneEngramRuntime::reset_state() {
  std::lock_guard<std::mutex> lock(mu_);
  for (auto& sl : slots_) {
    std::fill(sl.conv_state.begin(), sl.conv_state.end(), 0.0f);
    if (cuda_ && sl.d_conv_state && !sl.conv_state.empty()) {
      CudaDriver::instance().set_current_context(cuda_->context());
      CudaDriver::instance().memcpy_htod(sl.d_conv_state, sl.conv_state.data(),
                                         sl.conv_state.size() * sizeof(float));
    }
  }
}

Status StandaloneEngramRuntime::resize_budget(uint64_t vram_budget_bytes,
                                              uint64_t ram_budget_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  return paged_table_->resize_budget(vram_budget_bytes, ram_budget_bytes);
}

Status StandaloneEngramRuntime::begin_step_prefetch(std::span<const int32_t> token_history) {
  if (!paged_table_) return Status::ok();
  std::vector<uint64_t> pages;
  mapping_.collect_step_page_ids(token_history, pages);
  const auto pstats = paged_table_->stats();
  const MemoryTier pref_tier =
      (cuda_ && paged_table_->page_bytes() > 0 && pstats.vram_used_bytes > 0)
          ? MemoryTier::GpuVram
          : MemoryTier::SystemRam;
  std::lock_guard<std::mutex> lock(mu_);
  for (uint64_t pg : pages) {
    Status st = paged_table_->prefetch_async(pg, pref_tier);
    if (!st) return st;
    ++prefetches_issued_;
  }
  return Status::ok();
}

Status StandaloneEngramRuntime::gather_engram_vector(int32_t slot_idx,
                                                     std::span<const int32_t> token_history,
                                                     std::span<float> e_out) {
  const int32_t O = cfg_.num_orders();
  const int32_t H_heads = cfg_.num_heads_per_order;
  const int32_t hd = cfg_.head_dim;
  const uint64_t row_bytes = mapping_.row_bytes();

  // Promote cold NVMe pages to RAM when RAM budget accommodates a page (LRU), preserving 3-tier reuse.
  for (int32_t o = 0; o < O; ++o) {
    for (int32_t h = 0; h < H_heads; ++h) {
      const uint64_t grow = mapping_.global_row(slot_idx, o, h, token_history);
      const uint64_t pg = grow / static_cast<uint64_t>(cfg_.page_rows);
      const uint64_t row_in_pg = grow % static_cast<uint64_t>(cfg_.page_rows);
      const uint64_t off = row_in_pg * row_bytes;

      MemoryTier tier = paged_table_->page_tier(pg);
      if (tier == MemoryTier::GpuVram) {
        ++vram_hits_;
      } else if (tier == MemoryTier::SystemRam) {
        ++ram_hits_;
      } else {
        // Attempt promoting to SystemRam (honoring RAM budget cleanly); ignore OOM if RAM cap < 1 page.
        (void)paged_table_->ensure_resident(pg, MemoryTier::SystemRam);
      }

      const size_t dst_off = static_cast<size_t>((o * H_heads + h) * hd);
      Status st = paged_table_->read_page_slice(
          pg, off, std::span<std::byte>(row_scratch_.data(), row_scratch_.size()));
      if (!st) return st;
      st = decode_row_to_f32(cfg_.table_dtype, row_scratch_, e_out.subspan(dst_off, hd));
      if (!st) return st;
      ++lookups_;
    }
  }
  return Status::ok();
}

Status StandaloneEngramRuntime::apply_layer_cpu(Backend& backend, int32_t layer_idx,
                                                std::span<const int32_t> token_history,
                                                std::span<float> x_inout) {
  const int32_t slot_idx = find_slot(layer_idx);
  if (slot_idx < 0) return Status::ok();

  std::lock_guard<std::mutex> lock(mu_);
  LayerSlot& sl = slots_[static_cast<size_t>(slot_idx)];
  const int32_t H = cfg_.hidden_size;
  const int32_t K = cfg_.conv_kernel_size;
  if (static_cast<int32_t>(x_inout.size()) != H) {
    return Status::err(ErrorCode::BoundsError, "Engram apply_layer_cpu hidden_size mismatch");
  }

  Status st = gather_engram_vector(slot_idx, token_history, cpu_e_);
  if (st) st = backend.matvec(cpu_k_, sl.weights.w_k, cpu_e_);
  if (st) st = backend.matvec(cpu_v_, sl.weights.w_v, cpu_e_);
  if (st) st = backend.rms_norm(cpu_h_norm_, x_inout, sl.weights.norm_h, cfg_.rms_norm_eps);
  if (st) st = backend.rms_norm(cpu_k_norm_, cpu_k_, sl.weights.norm_k, cfg_.rms_norm_eps);
  if (!st) return st;

  double dot = 0.0;
  for (int32_t i = 0; i < H; ++i) {
    dot += static_cast<double>(cpu_h_norm_[static_cast<size_t>(i)]) *
           static_cast<double>(cpu_k_norm_[static_cast<size_t>(i)]);
  }
  float score = static_cast<float>(dot / std::sqrt(static_cast<double>(H)));
  if (cfg_.use_sqrt_gate) {
    score = std::copysign(std::sqrt(std::abs(score)), score);
  }
  const float alpha = 1.0f / (1.0f + std::exp(-score));
  last_gate_alpha_ = alpha;

  for (int32_t i = 0; i < H; ++i) {
    cpu_gated_[static_cast<size_t>(i)] = alpha * cpu_v_[static_cast<size_t>(i)];
  }

  if (sl.weights.conv_norm) {
    st = backend.rms_norm(cpu_conv_in_, cpu_gated_, *sl.weights.conv_norm, cfg_.rms_norm_eps);
    if (!st) return st;
  } else {
    std::copy(cpu_gated_.begin(), cpu_gated_.end(), cpu_conv_in_.begin());
  }

  const float* cw = sl.weights.conv_w.dtype == DType::F32
                        ? reinterpret_cast<const float*>(sl.weights.conv_w.data)
                        : nullptr;
  std::vector<float> cw_tmp;
  if (!cw) {
    cw_tmp = tensor_view_to_f32_vec(sl.weights.conv_w);
    cw = cw_tmp.data();
  }

  const int32_t hist_len = K - 1;
  for (int32_t d = 0; d < H; ++d) {
    const size_t ds = static_cast<size_t>(d);
    const float cur = cpu_conv_in_[ds];
    const float* w_row = cw + ds * static_cast<size_t>(K);
    float acc = cur * w_row[hist_len];
    if (hist_len > 0) {
      float* hs = sl.conv_state.data() + ds * static_cast<size_t>(hist_len);
      for (int32_t j = 0; j < hist_len; ++j) acc += hs[j] * w_row[j];
      for (int32_t j = 0; j + 1 < hist_len; ++j) hs[j] = hs[j + 1];
      hs[hist_len - 1] = cur;
    }
    const float silu = acc / (1.0f + std::exp(-acc));
    x_inout[ds] += cpu_gated_[ds] + silu;
  }

  return Status::ok();
}

Status StandaloneEngramRuntime::apply_layer_cuda(CudaBackend& backend, int32_t layer_idx,
                                                 std::span<const int32_t> token_history,
                                                 CuDevicePtr d_x_inout, uint32_t batch) {
  const int32_t slot_idx = find_slot(layer_idx);
  if (slot_idx < 0) return Status::ok();

  std::lock_guard<std::mutex> lock(mu_);
  if (!cuda_ || cuda_ != &backend) {
    return Status::err(ErrorCode::InvalidArgument, "Engram runtime not attached to active CudaBackend");
  }
  LayerSlot& sl = slots_[static_cast<size_t>(slot_idx)];
  const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
  const uint32_t E = static_cast<uint32_t>(cfg_.engram_dim());
  const uint32_t K = static_cast<uint32_t>(cfg_.conv_kernel_size);

  if (!batch || batch > 64 || token_history.size() < batch)
    return Status::err(ErrorCode::InvalidArgument, "Invalid Engram batch");
  std::vector<float> rows;
  std::span<float> features(cpu_e_);
  if (batch > 1) {
    rows.resize(size_t(batch) * E);
    features = rows;
  }
  Status st;
  for (uint32_t i = 0; i < batch; ++i) {
    auto prefix = token_history.first(token_history.size() - batch + i + 1);
    st = gather_engram_vector(slot_idx, prefix, features.subspan(size_t(i) * E, E));
    if (!st) return st;
  }
  auto& drv = CudaDriver::instance();
  drv.set_current_context(backend.context());
  st = drv.stream_synchronize(backend.stream());
  if (st) st = drv.memcpy_htod(d_e_, features.data(), features.size_bytes());
  // Pageable uploads can return after staging. The nonblocking projection
  // stream needs the completed feature rows, including for single-token steps.
  if (st) st = drv.stream_synchronize(nullptr);
  auto project = [&](CuDevicePtr out, CuDevicePtr w, DType dtype) {
    if (batch == 1) return backend.launch_matvec(out, w, dtype, d_e_, H, E);
    return backend.launch_projection(out, w, dtype, QuantFormat::None, 0, false, d_e_, batch, H, E);
  };
  if (st) st = project(d_k_, sl.d_w_k, sl.weights.w_k.dtype);
  if (st) st = project(d_v_, sl.d_w_v, sl.weights.w_v.dtype);
  if (st) st = backend.launch_rms_norm(d_h_norm_, d_x_inout, sl.d_norm_h, sl.weights.norm_h.dtype,
                                       batch, H, cfg_.rms_norm_eps);
  if (st) st = backend.launch_rms_norm(d_k_norm_, d_k_, sl.d_norm_k, sl.weights.norm_k.dtype,
                                       batch, H, cfg_.rms_norm_eps);
  for (uint32_t i = 0; st && i < batch; ++i) {
    const auto off = size_t(i) * H * sizeof(float);
    st = backend.launch_engram_gate_dot(
        d_alpha_, d_h_norm_ + off, d_k_norm_ + off, H, 1.0f / std::sqrt(static_cast<float>(H)),
        cfg_.use_sqrt_gate ? 1u : 0u);
    if (st) st = backend.launch_engram_scale_ptr(d_gated_ + off, d_v_ + off, d_alpha_, H);
  }

  CuDevicePtr conv_in_ptr = d_gated_;
  if (st && sl.d_conv_norm) {
    st = backend.launch_rms_norm(d_conv_in_, d_gated_, sl.d_conv_norm, sl.weights.conv_norm->dtype,
                                 batch, H, cfg_.rms_norm_eps);
    conv_in_ptr = d_conv_in_;
  }
  if (st) {
    st = backend.launch_engram_shortconv_silu_add(
        d_x_inout, d_gated_, conv_in_ptr, sl.d_conv_state, sl.d_conv_w, H, K, batch);
  }
  return st;
}

EngramStats StandaloneEngramRuntime::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  EngramStats s;
  s.loaded = true;
  s.lookups = lookups_;
  s.prefetches_issued = prefetches_issued_;
  s.ram_hits = ram_hits_;
  s.vram_hits = vram_hits_;
  s.last_gate_alpha = last_gate_alpha_;
  if (paged_table_) {
    const auto pt = paged_table_->stats();
    s.prefetch_completed = pt.prefetch_completed;
    s.nvme_reads = pt.nvme_reads;
    s.table_ram_bytes = pt.ram_used_bytes;
    s.table_vram_bytes = pt.vram_used_bytes;
    s.table_nvme_bytes = pt.nvme_pages * paged_table_->page_bytes();
  }
  return s;
}

}  // namespace aether
