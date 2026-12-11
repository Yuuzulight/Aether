#include "aether/quant/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "aether/core/thread_pool.hpp"
#include "aether/format/json.hpp"
#include "aether/format/safetensors.hpp"

namespace aether {

namespace {

void push_le64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

bool is_linear_quantizable(const std::string& name, const TensorView& tv) {
  if (tv.shape.size() != 2) return false;
  if (tv.dtype != DType::F32 && tv.dtype != DType::BF16 && tv.dtype != DType::F16) return false;
  if ((tv.shape[1] % kQuantGroupSize) != 0) return false;
  if (name.find("norm") != std::string::npos) return false;
  return true;
}

double tensor_sensitivity_score(const std::string& name, const TensorView& tv) {
  double base = 1.0;
  if (name.find("embed_tokens") != std::string::npos || name.find("lm_head") != std::string::npos) {
    base = 100.0;
  } else if (name.find("self_attn.v_proj") != std::string::npos ||
             name.find("self_attn.o_proj") != std::string::npos) {
    base = 10.0;
  } else if (name.find("self_attn.q_proj") != std::string::npos ||
             name.find("self_attn.k_proj") != std::string::npos) {
    base = 6.0;
  }
  // Sample up to 4096 weights to combine architectural priority with weight dynamic range.
  const size_t elem_sz = dtype_size(tv.dtype);
  const size_t total = tv.byte_size / elem_sz;
  const size_t step = std::max<size_t>(1, total / 4096);
  double sum_sq = 0.0;
  size_t cnt = 0;
  for (size_t i = 0; i < total; i += step) {
    const float v = tv.at_f32(i).value();
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
    ++cnt;
  }
  const double rms = cnt > 0 ? std::sqrt(sum_sq / static_cast<double>(cnt)) : 1.0;
  return base * (0.5 + rms);
}

}  // namespace

Result<QuantManifest> QuantManifest::load(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status::err(ErrorCode::IoError, "Failed to open aether_quant.json: " + path.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  auto j_res = parse_json(ss.str());
  if (!j_res) return j_res.status();
  if (!j_res.value().is_object()) {
    return Status::err(ErrorCode::ParseError, "aether_quant.json root must be object");
  }

  QuantManifest m;
  if (const auto* v = j_res.value().get("version"); v && v->is_int()) {
    m.version = static_cast<int32_t>(v->as_int());
  }
  const auto* tensors_v = j_res.value().get("tensors");
  if (!tensors_v || !tensors_v->is_object()) {
    return Status::err(ErrorCode::ParseError, "aether_quant.json missing 'tensors'");
  }
  for (const auto& [name, spec_v] : tensors_v->as_object()) {
    if (!spec_v.is_object()) continue;
    const auto* fmt_v = spec_v.get("format");
    const auto* r_v = spec_v.get("rows");
    const auto* c_v = spec_v.get("cols");
    if (!fmt_v || !fmt_v->is_string() || !r_v || !r_v->is_int() || !c_v || !c_v->is_int()) {
      continue;
    }
    auto fmt_res = parse_quant_format(fmt_v->as_string());
    if (!fmt_res) return fmt_res.status();
    m.tensors.emplace(name, QuantTensorSpec{name, fmt_res.value(), r_v->as_int(), c_v->as_int()});
  }
  return m;
}

Status QuantManifest::save(const std::filesystem::path& path) const {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    return Status::err(ErrorCode::IoError, "Failed to write aether_quant.json: " + path.string());
  }
  out << "{\n  \"version\": " << version << ",\n  \"tensors\": {\n";
  size_t idx = 0;
  for (const auto& [name, spec] : tensors) {
    if (idx++ > 0) out << ",\n";
    out << "    " << json_escape(name) << ": {\"format\": "
        << json_escape(quant_format_name(spec.format)) << ", \"rows\": " << spec.rows
        << ", \"cols\": " << spec.cols << "}";
  }
  out << "\n  }\n}\n";
  return Status::ok();
}

Result<QuantCompileReport> QuantizationCompiler::compile(
    const std::filesystem::path& src_model_dir, const std::filesystem::path& dst_model_dir,
    const QuantCompileOptions& opts) {
  std::error_code ec;
  std::filesystem::create_directories(dst_model_dir, ec);
  if (ec) return Status::err(ErrorCode::IoError, "Failed to create output directory");

  for (const char* aux : {"config.json", "tokenizer.json", "tokenizer_config.json",
                          "generation_config.json", "vocab.json", "merges.txt"}) {
    if (std::filesystem::exists(src_model_dir / aux, ec)) {
      std::filesystem::copy_file(src_model_dir / aux, dst_model_dir / aux,
                                 std::filesystem::copy_options::overwrite_existing, ec);
    }
  }

  auto arch_res = SafetensorsArchive::open(src_model_dir);
  if (!arch_res) return arch_res.status();
  auto& archive = *arch_res.value();

  struct PlanItem {
    std::string name;
    TensorView tv;
    bool quantizable = false;
    double sensitivity = 0.0;
    QuantFormat fmt = QuantFormat::None;
  };

  std::vector<PlanItem> items;
  QuantCompileReport report;
  uint64_t total_weights = 0;

  for (const auto& name : archive.tensor_names()) {
    auto tv_res = archive.tensor(name);
    if (!tv_res) return tv_res.status();
    const auto tv = tv_res.value();
    report.original_bytes += tv.byte_size;
    total_weights += tv.numel().value();

    PlanItem pi;
    pi.name = name;
    pi.tv = tv;
    pi.quantizable = is_linear_quantizable(name, tv);
    if (pi.quantizable) {
      pi.sensitivity = tensor_sensitivity_score(name, tv);
      if (opts.mixed_precision &&
          (name.find("embed_tokens") != std::string::npos ||
           name.find("lm_head") != std::string::npos)) {
        pi.fmt = QuantFormat::AQ8_0;
      } else {
        pi.fmt = opts.default_format;
      }
    }
    items.push_back(std::move(pi));
  }

  // Mixed-precision budget solver: greedily step down least-sensitive quantizable layers until <= target.
  if (opts.mixed_precision && opts.target_budget_bytes > 0) {
    auto current_bytes = [&]() -> uint64_t {
      uint64_t b = 0;
      for (const auto& pi : items) {
        if (pi.fmt == QuantFormat::None) b += pi.tv.byte_size;
        else b += static_cast<uint64_t>(pi.tv.shape[0]) *
                  quant_row_bytes(pi.fmt, pi.tv.shape[1]).value();
      }
      return b;
    };

    // Start high (AQ8_0) for top sensitive tensors, default_format for rest, step down as needed.
    const QuantFormat ladder[] = {QuantFormat::AQ8_0, QuantFormat::AQ6_0, QuantFormat::AQ5_0,
                                  QuantFormat::AQ4_0, QuantFormat::AQ3_0, QuantFormat::AQ2_0};
    std::vector<size_t> order;
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].quantizable) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return items[a].sensitivity < items[b].sensitivity;
    });

    for (size_t step_idx = 0; step_idx < 5 && current_bytes() > opts.target_budget_bytes; ++step_idx) {
      const QuantFormat next_fmt = ladder[step_idx + 1];
      for (size_t idx : order) {
        if (current_bytes() <= opts.target_budget_bytes) break;
        if (items[idx].fmt == ladder[step_idx]) {
          items[idx].fmt = next_fmt;
        }
      }
    }
  }

  // Pack all tensors into a single safetensors file + aether_quant.json manifest.
  struct PackedTensor {
    std::string name;
    std::string dtype_str;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
    const std::byte* raw_ptr = nullptr;
    size_t raw_size = 0;
  };

  std::vector<PackedTensor> packed;
  packed.reserve(items.size());
  QuantManifest manifest;

  for (const auto& pi : items) {
    PackedTensor pt;
    pt.name = pi.name;
    if (pi.fmt == QuantFormat::None) {
      pt.dtype_str = dtype_name(pi.tv.dtype);
      pt.shape = pi.tv.shape;
      pt.raw_ptr = pi.tv.data;
      pt.raw_size = pi.tv.byte_size;
      report.quantized_bytes += pt.raw_size;
      ++report.unquantized_tensor_count;
    } else {
      auto q_res = quantize_matrix(pi.fmt, pi.tv, nullptr, opts.outlier_sigma);
      if (!q_res) return q_res.status();
      pt.bytes = std::move(q_res.value());
      pt.dtype_str = "U8";
      pt.shape = {static_cast<int64_t>(pt.bytes.size())};
      pt.raw_ptr = pt.bytes.data();
      pt.raw_size = pt.bytes.size();
      report.quantized_bytes += pt.raw_size;
      ++report.quantized_tensor_count;
      manifest.tensors.emplace(
          pi.name, QuantTensorSpec{pi.name, pi.fmt, pi.tv.shape[0], pi.tv.shape[1]});
    }
    packed.push_back(std::move(pt));
  }

  std::ostringstream hdr;
  hdr << "{";
  uint64_t offset = 0;
  for (size_t i = 0; i < packed.size(); ++i) {
    if (i > 0) hdr << ",";
    hdr << json_escape(packed[i].name) << ":{\"dtype\":" << json_escape(packed[i].dtype_str)
        << ",\"shape\":[";
    for (size_t d = 0; d < packed[i].shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << packed[i].shape[d];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << (offset + packed[i].raw_size) << "]}";
    offset += packed[i].raw_size;
  }
  hdr << "}";
  const std::string hdr_str = hdr.str();

  std::ofstream st_out(dst_model_dir / "model.safetensors", std::ios::binary);
  if (!st_out) return Status::err(ErrorCode::IoError, "Failed to create quantized model.safetensors");
  std::vector<uint8_t> len_buf;
  push_le64(len_buf, hdr_str.size());
  st_out.write(reinterpret_cast<const char*>(len_buf.data()), 8);
  st_out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& pt : packed) {
    if (pt.raw_size > 0) {
      st_out.write(reinterpret_cast<const char*>(pt.raw_ptr),
                   static_cast<std::streamsize>(pt.raw_size));
    }
  }
  st_out.close();

  Status mst = manifest.save(dst_model_dir / "aether_quant.json");
  if (!mst) return mst;

  report.avg_bits_per_weight =
      total_weights > 0
          ? (static_cast<double>(report.quantized_bytes) * 8.0 / static_cast<double>(total_weights))
          : 0.0;
  return report;
}

}  // namespace aether
