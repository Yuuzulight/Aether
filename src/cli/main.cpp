#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "aether/backend/factory.hpp"
#include "aether/core/dtype.hpp"
#include "aether/core/sha256.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/json.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/memory/engram.hpp"
#include "aether/model/config.hpp"
#include "aether/model/rope.hpp"
#include "aether/quant/compiler.hpp"
#include "aether/runtime/engine.hpp"
#include "aether/scheduler/schedulers.hpp"
#include "aether/server/chat_template.hpp"
#include "aether/server/http_server.hpp"
#include "aether/vision/vision_encoder.hpp"

#include <charconv>

namespace {

bool parse_expert_cap(const std::string& text, uint32_t& cap) {
  const auto end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, cap);
  if (result.ec == std::errc{} && result.ptr == end) return true;
  std::cerr << "--speculative-expert-cap requires a nonnegative integer\n";
  return false;
}


std::atomic<bool> g_serve_stop{false};
void on_serve_signal(int) { g_serve_stop.store(true, std::memory_order_release); }

std::vector<int32_t> parse_csv_tokens(const std::string& csv) {
  std::vector<int32_t> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

bool is_gguf_path(const std::filesystem::path& p) {
  return p.extension() == ".gguf" || p.extension() == ".GGUF";
}

aether::QuantFormat parse_kv_quant_flag(const std::string& val) {
  if (val == "aq8_0" || val == "q8_0" || val == "q8") return aether::QuantFormat::AQ8_0;
  if (val == "aq4_0" || val == "q4_0" || val == "q4") return aether::QuantFormat::AQ4_0;
  if (val == "none" || val.empty()) return aether::QuantFormat::None;
  std::cerr << "Unknown --kv-quant value (use none|aq8_0|aq4_0): " << val << "\n";
  std::exit(1);
}

void print_usage() {
  std::cout << "Aether CLI (Mashiron Labs) — v1.1 Inference Engine\n"
            << "Usage:\n"
            << "  aether-cli inspect <model_dir_or_file> [--json]\n"
            << "  aether-cli engram-inspect <engram_dir> [--json]\n"
            << "  aether-cli verify <model_dir_or_file> [--json]\n"
            << "  aether-cli devices [--json]\n"
            << "  aether-cli eval-schedulers [--json]\n"
            << "  aether-cli quantize --model <dir> --out <dir> [--format aq8_0|aq6_0|aq5_0|aq4_0|aq4_1|aq3_0|aq2_0|mixed] [--budget-mb 0] [--outliers 0.0] [--json]\n"
            << "  aether-cli serve [--prefetch-experts] [--lora <adapter.gguf>] [--model <dir>] [--vision-model <path>] [--engram <dir>] [--engram-ram-mb 0] [--engram-vram-mb 0] [--models-dir <dir>] [--host 127.0.0.1] [--port 8080] [--api-key <key>] [--device auto|cpu|cuda|metal|hip|vulkan] [--ctx 2048] [--threads 0] [--vram-budget-mb 0] [--ram-budget-mb 0] [--nvme-budget-mb 0] [--scheduler predictive|lru|lfu|cost_aware|static] [--kv-quant none|aq8_0|aq4_0] [--speculative] [--speculative-draft 4] [--speculative-expert-cap B (approximate)] [--speculative-exact] [--no-prefix-cache]\n"
            << "  aether-cli forward --model <dir> --tokens <csv> [--engram <dir>] [--engram-ram-mb 0] [--engram-vram-mb 0] [--logits-out <file.f32>] "
               "[--dump-layer-stats] [--top-k 5] [--ctx 512] [--threads 0] [--device auto|cpu|cuda|metal|hip|vulkan] [--kv-quant none|aq8_0|aq4_0] [--json]\n"
            << "  aether-cli generate --model <dir> [--prompt <text> | --tokens <csv>] "
               "[--max-tokens 32] [--temp 0.0] [--top-k 40] [--top-p 0.9] [--min-p 0.0] "
               "[--repeat-penalty 1.0] [--seed 42] [--ctx 512] [--threads 0] "
               "[--device auto|cpu|cuda|metal|hip|vulkan] [--vram-budget-mb 0] [--ram-budget-mb 0] [--nvme-budget-mb 0] [--scheduler predictive|lru|lfu|cost_aware|static] [--kv-quant none|aq8_0|aq4_0] [--vision-model <path>] [--image <path>] [--engram <dir>] [--engram-ram-mb 0] [--engram-vram-mb 0] [--speculative] [--speculative-draft 4] [--speculative-expert-cap B (approximate)] [--speculative-exact] [--prefetch-experts] [--no-prefix-cache] [--json]\n";
}

int cmd_inspect(const std::filesystem::path& path, bool as_json) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    std::cerr << "Path does not exist: " << path.string() << "\n";
    return 1;
  }

  if (std::filesystem::is_regular_file(path, ec) && is_gguf_path(path)) {
    auto gf_res = aether::GgufFile::open(path);
    if (!gf_res) {
      std::cerr << gf_res.status().to_string() << "\n";
      return 1;
    }
    const auto& gf = *gf_res.value();
    if (as_json) {
      const auto arch = gf.get_string("general.architecture");
      const auto type = gf.get_int("general.file_type");
      std::cout << "{"
                << "\"format\":\"gguf\","
                << "\"architecture\":" << (arch ? aether::json_escape(arch.value()) : "null") << ","
                << "\"file_type\":" << (type ? std::to_string(type.value()) : "null") << ","
                << "\"version\":" << gf.version() << ","
                << "\"alignment\":" << gf.alignment() << ","
                << "\"data_offset\":" << gf.data_offset() << ","
                << "\"file_size\":" << gf.file_size() << ","
                << "\"kv_count\":" << gf.kv_count() << ","
                << "\"tensor_count\":" << gf.tensor_count()
                << "}\n";
    } else {
      std::cout << "Format: GGUF v" << gf.version() << "\n"
                << "File size: " << gf.file_size() << " bytes\n"
                << "Alignment: " << gf.alignment() << " | Data offset: " << gf.data_offset() << "\n"
                << "KV entries: " << gf.kv_count() << " | Tensors: " << gf.tensor_count() << "\n";
    }
    return 0;
  }

  auto arch_res = aether::SafetensorsArchive::open(path);
  if (!arch_res) {
    std::cerr << arch_res.status().to_string() << "\n";
    return 1;
  }
  const auto& arch = *arch_res.value();

  std::string model_type = "unknown";
  int32_t layers = 0, hidden = 0, vocab = 0;
  if (std::filesystem::is_directory(path, ec) && std::filesystem::exists(path / "config.json", ec)) {
    auto cfg_res = aether::ModelConfig::load_from_file(path / "config.json");
    if (cfg_res) {
      model_type = cfg_res.value().model_type;
      layers = cfg_res.value().num_hidden_layers;
      hidden = cfg_res.value().hidden_size;
      vocab = cfg_res.value().vocab_size;
    }
  }

  if (as_json) {
    std::cout << "{"
              << "\"format\":\"safetensors\","
              << "\"shards\":" << arch.shard_count() << ","
              << "\"tensor_count\":" << arch.tensor_count() << ","
              << "\"model_type\":" << aether::json_escape(model_type) << ","
              << "\"num_hidden_layers\":" << layers << ","
              << "\"hidden_size\":" << hidden << ","
              << "\"vocab_size\":" << vocab
              << "}\n";
  } else {
    std::cout << "Format: Safetensors (" << arch.shard_count() << " shard(s))\n"
              << "Tensors: " << arch.tensor_count() << "\n"
              << "Model type: " << model_type << " (layers=" << layers << ", hidden=" << hidden
              << ", vocab=" << vocab << ")\n";
  }
  return 0;
}

int cmd_verify(const std::filesystem::path& path, bool as_json) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec) && is_gguf_path(path)) {
    auto gf_res = aether::GgufFile::open(path);
    if (!gf_res) {
      std::cerr << gf_res.status().to_string() << "\n";
      return 1;
    }
    auto sha = gf_res.value()->sha256_hex();
    if (!sha) {
      std::cerr << sha.status().to_string() << "\n";
      return 1;
    }
    if (as_json) {
      std::cout << "{\"ok\":true,\"format\":\"gguf\",\"tensors\":" << gf_res.value()->tensor_count()
                << ",\"sha256\":" << aether::json_escape(sha.value()) << "}\n";
    } else {
      std::cout << "Verified GGUF (" << gf_res.value()->tensor_count() << " tensors)\n"
                << "SHA-256: " << sha.value() << "\n";
    }
    return 0;
  }

  auto arch_res = aether::SafetensorsArchive::open(path);
  if (!arch_res) {
    std::cerr << arch_res.status().to_string() << "\n";
    return 1;
  }
  auto res = arch_res.value()->verify_and_checksum();
  if (!res) {
    std::cerr << res.status().to_string() << "\n";
    return 1;
  }
  if (as_json) {
    std::cout << "{\"ok\":true,\"format\":\"safetensors\",\"shards\":[";
    for (size_t i = 0; i < res.value().size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << "{\"file\":" << aether::json_escape(res.value()[i].first.filename().string())
                << ",\"sha256\":" << aether::json_escape(res.value()[i].second) << "}";
    }
    std::cout << "]}\n";
  } else {
    for (const auto& [shard_p, digest] : res.value()) {
      std::cout << "OK " << shard_p.filename().string() << "  sha256=" << digest << "\n";
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }

  const std::string cmd = argv[1];
  bool as_json = false;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--json") as_json = true;
  }

  if (cmd == "inspect") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    return cmd_inspect(std::filesystem::path(argv[2]), as_json);
  }
  if (cmd == "engram-inspect") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    const std::filesystem::path dir(argv[2]);
    auto cfg_res = aether::EngramConfig::load_from_file(dir / "engram_config.json");
    if (!cfg_res) {
      std::cerr << cfg_res.status().to_string() << "\n";
      return 1;
    }
    const auto& ec = cfg_res.value();
    auto map_res = aether::NgramHashMapping::create(
        ec, aether::CompressedTokenizer::identity(0));
    if (!map_res) {
      std::cerr << map_res.status().to_string() << "\n";
      return 1;
    }
    const uint64_t tbl_bytes = map_res.value().total_pages() * map_res.value().page_bytes();
    if (as_json) {
      std::cout << "{\"hidden_size\":" << ec.hidden_size
                << ",\"min_ngram_size\":" << ec.min_ngram_size
                << ",\"max_ngram_size\":" << ec.max_ngram_size
                << ",\"num_heads_per_order\":" << ec.num_heads_per_order
                << ",\"head_dim\":" << ec.head_dim
                << ",\"engram_dim\":" << ec.engram_dim()
                << ",\"conv_kernel_size\":" << ec.conv_kernel_size
                << ",\"table_dtype\":" << aether::json_escape(aether::dtype_name(ec.table_dtype))
                << ",\"layers\":" << ec.layer_ids.size()
                << ",\"total_rows\":" << map_res.value().total_rows()
                << ",\"total_pages\":" << map_res.value().total_pages()
                << ",\"table_bytes\":" << tbl_bytes << "}\n";
    } else {
      std::cout << "Engram package: " << dir.string() << "\n"
                << "Hidden=" << ec.hidden_size << ", N-gram=[" << ec.min_ngram_size << ".."
                << ec.max_ngram_size << "], heads/order=" << ec.num_heads_per_order
                << ", head_dim=" << ec.head_dim << ", engram_dim=" << ec.engram_dim() << "\n"
                << "Layers=" << ec.layer_ids.size() << ", rows=" << map_res.value().total_rows()
                << ", pages=" << map_res.value().total_pages()
                << ", backing_bytes=" << tbl_bytes << " (" << aether::dtype_name(ec.table_dtype)
                << ")\n";
    }
    return 0;
  }
  if (cmd == "verify") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    return cmd_verify(std::filesystem::path(argv[2]), as_json);
  }
  if (cmd == "rope-inv-freq") {
    std::string cfg_path;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--config" && i + 1 < argc) {
        cfg_path = argv[++i];
      } else if (a != "--json" && a.rfind("--", 0) != 0 && cfg_path.empty()) {
        cfg_path = a;
      }
    }
    if (cfg_path.empty()) {
      std::cerr << "Error: --config <config.json> is required\n";
      return 1;
    }
    std::ifstream f(cfg_path, std::ios::binary);
    if (!f) {
      std::cerr << "Error: cannot open " << cfg_path << "\n";
      return 1;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string txt = ss.str();
    auto cfg_res = aether::ModelConfig::load_from_json_str(txt);
    if (!cfg_res) {
      std::cerr << "Error: " << cfg_res.status().message << "\n";
      return 1;
    }
    const auto inv = aether::compute_rope_inv_freq(cfg_res.value());
    const double ms = aether::rope_mscale(cfg_res.value());
    std::cout << std::setprecision(15) << "{\"rope_scaling_type\":"
              << aether::json_escape(cfg_res.value().rope_scaling_type) << ",\"mscale\":" << ms
              << ",\"inv_freq\":[";
    for (size_t i = 0; i < inv.size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << inv[i];
    }
    std::cout << "]}\n";
    return 0;
  }
  if (cmd == "dequant-tensor") {
    std::string gguf_path;
    std::string tensor_name;
    int64_t row_idx = 0;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
      else if (a == "--tensor" && i + 1 < argc) tensor_name = argv[++i];
      else if (a == "--row" && i + 1 < argc) row_idx = std::stoll(argv[++i]);
    }
    if (gguf_path.empty() || tensor_name.empty()) {
      std::cerr << "Error: --gguf and --tensor are required\n";
      return 1;
    }
    auto gf_res = aether::GgufFile::open(gguf_path);
    if (!gf_res) {
      std::cerr << "Error: " << gf_res.status().message << "\n";
      return 1;
    }
    const auto* info = gf_res.value()->find_tensor(tensor_name);
    if (!info) {
      std::cerr << "Error: tensor not found: " << tensor_name << "\n";
      return 1;
    }
    const int64_t cols = info->dims.empty() ? 0 : static_cast<int64_t>(info->dims[0]);
    const int64_t rows = info->dims.size() >= 2 ? static_cast<int64_t>(info->dims[1]) : 1;
    if (cols <= 0 || row_idx < 0 || row_idx >= rows) {
      std::cerr << "Error: invalid row or cols\n";
      return 1;
    }
    std::vector<float> vals(static_cast<size_t>(cols), 0.0f);
    if (info->type == static_cast<uint32_t>(aether::GgmlType::F32) ||
        info->type == static_cast<uint32_t>(aether::GgmlType::F16) ||
        info->type == static_cast<uint32_t>(aether::GgmlType::BF16)) {
      auto tv_res = gf_res.value()->tensor_view(tensor_name);
      if (!tv_res) {
        std::cerr << "Error: " << tv_res.status().message << "\n";
        return 1;
      }
      const size_t base = static_cast<size_t>(row_idx) * static_cast<size_t>(cols);
      for (int64_t c = 0; c < cols; ++c) {
        auto v_res = tv_res.value().at_f32(base + static_cast<size_t>(c));
        if (!v_res) {
          std::cerr << "Error: " << v_res.status().message << "\n";
          return 1;
        }
        vals[static_cast<size_t>(c)] = v_res.value();
      }
    } else {
      auto bytes_res = gf_res.value()->tensor_bytes(tensor_name);
      if (!bytes_res) {
        std::cerr << "Error: " << bytes_res.status().message << "\n";
        return 1;
      }
      const auto raw = bytes_res.value();
      const size_t row_bytes = raw.size() / static_cast<size_t>(rows);
      auto st = aether::gguf_dequantize_row(
          info->type,
          std::span<const std::byte>(raw.data() + static_cast<size_t>(row_idx) * row_bytes, row_bytes),
          vals);
      if (!st) {
        std::cerr << "Error: " << st.message << "\n";
        return 1;
      }
    }
    std::cout << std::setprecision(8) << "{\"ggml_type\":" << info->type
              << ",\"type_name\":" << aether::json_escape(aether::ggml_type_name(info->type))
              << ",\"cols\":" << cols << ",\"values\":[";
    for (size_t i = 0; i < vals.size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << vals[i];
    }
    std::cout << "]}\n";
    return 0;
  }
  if (cmd == "devices") {
    const auto devs = aether::enumerate_devices();
    if (as_json) {
      std::cout << "[";
      for (size_t i = 0; i < devs.size(); ++i) {
        if (i > 0) std::cout << ",";
        const auto& d = devs[i];
        std::cout << "{\"backend\":" << aether::json_escape(d.backend_name)
                  << ",\"index\":" << d.device_index
                  << ",\"name\":" << aether::json_escape(d.info.name)
                  << ",\"vendor\":" << aether::json_escape(d.info.vendor)
                  << ",\"total_memory_bytes\":" << d.info.total_memory_bytes
                  << ",\"free_memory_bytes\":" << d.info.free_memory_bytes
                  << ",\"unified_memory\":" << (d.info.unified_memory ? "true" : "false")
                  << ",\"available\":" << (d.available ? "true" : "false")
                  << ",\"note\":" << aether::json_escape(d.status_note) << "}";
      }
      std::cout << "]\n";
    } else {
      for (const auto& d : devs) {
        std::cout << "[" << d.backend_name << ":" << d.device_index << "] " << d.info.name
                  << " (" << d.info.vendor << ", "
                  << (d.info.total_memory_bytes / (1024ull * 1024ull)) << " MiB"
                  << (d.info.unified_memory ? ", unified" : "") << ") - " << d.status_note << "\n";
      }
    }
    return 0;
  }
  if (cmd == "eval-schedulers") {
    aether::SchedulerConfig scfg;
    scfg.num_layers = 16;
    scfg.experts_per_layer = 64;
    scfg.vram_expert_capacity = 64;
    scfg.ram_expert_capacity = 192;
    const auto res = aether::run_scheduler_trace_suite(scfg);
    if (as_json) {
      std::cout << "[";
      for (size_t i = 0; i < res.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << "{\"name\":" << aether::json_escape(res[i].name)
                  << ",\"total_accesses\":" << res[i].total_accesses
                  << ",\"vram_hit_rate\":" << res[i].vram_hit_rate
                  << ",\"combined_hit_rate\":" << res[i].combined_hit_rate
                  << ",\"vram_hits\":" << res[i].telemetry.vram_hits
                  << ",\"ram_hits\":" << res[i].telemetry.ram_hits
                  << ",\"nvme_misses\":" << res[i].telemetry.nvme_misses
                  << ",\"bytes_h2d\":" << res[i].telemetry.bytes_transferred_h2d
                  << ",\"bytes_nvme\":" << res[i].telemetry.bytes_read_nvme << "}";
      }
      std::cout << "]\n";
    } else {
      for (const auto& r : res) {
        std::cout << r.name << ": vram_hit=" << (r.vram_hit_rate * 100.0)
                  << "% combined_hit=" << (r.combined_hit_rate * 100.0)
                  << "% nvme_misses=" << r.telemetry.nvme_misses << "\n";
      }
    }
    return 0;
  }

  if (cmd == "quantize") {
    std::filesystem::path src_dir, dst_dir;
    std::string fmt_str = "aq4_0";
    uint64_t budget_mb = 0;
    float outlier_sigma = 0.0f;
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      auto nv = [&](const char* f) -> std::string {
        if (i + 1 >= argc) { std::cerr << "Missing value for " << f << "\n"; std::exit(1); }
        return argv[++i];
      };
      if (arg == "--model") src_dir = nv("--model");
      else if (arg == "--out") dst_dir = nv("--out");
      else if (arg == "--format") fmt_str = nv("--format");
      else if (arg == "--budget-mb") budget_mb = std::stoull(nv("--budget-mb"));
      else if (arg == "--outliers") outlier_sigma = std::stof(nv("--outliers"));
      else if (arg == "--json") as_json = true;
    }
    if (src_dir.empty() || dst_dir.empty()) {
      std::cerr << "--model and --out are required for quantize\n";
      return 1;
    }
    aether::QuantCompileOptions qopts;
    if (fmt_str == "mixed") {
      qopts.mixed_precision = true;
      qopts.default_format = aether::QuantFormat::AQ4_0;
    } else {
      auto fr = aether::parse_quant_format(fmt_str);
      if (!fr) { std::cerr << fr.status().to_string() << "\n"; return 1; }
      qopts.default_format = fr.value();
    }
    qopts.target_budget_bytes = budget_mb * 1024ull * 1024ull;
    qopts.outlier_sigma = outlier_sigma;
    auto res = aether::QuantizationCompiler::compile(src_dir, dst_dir, qopts);
    if (!res) { std::cerr << res.status().to_string() << "\n"; return 1; }
    const auto& rep = res.value();
    if (as_json) {
      std::cout << "{\"original_bytes\":" << rep.original_bytes
                << ",\"quantized_bytes\":" << rep.quantized_bytes
                << ",\"avg_bits_per_weight\":" << rep.avg_bits_per_weight
                << ",\"quantized_tensors\":" << rep.quantized_tensor_count
                << ",\"unquantized_tensors\":" << rep.unquantized_tensor_count << "}\n";
    } else {
      std::cout << "Quantized " << rep.quantized_tensor_count << " tensors ("
                << rep.original_bytes << " -> " << rep.quantized_bytes << " bytes, "
                << rep.avg_bits_per_weight << " bpw)\n";
    }
    return 0;
  }

  if (cmd == "serve") {
    aether::ServerConfig scfg;
#ifdef _WIN32
    char* env_buf = nullptr;
    size_t env_len = 0;
    if (_dupenv_s(&env_buf, &env_len, "AETHER_API_KEY") == 0 && env_buf) {
      scfg.api_key = env_buf;
      std::free(env_buf);
    }
#else
    if (const char* env_key = std::getenv("AETHER_API_KEY")) scfg.api_key = env_key;
#endif
    for (int i = 2; i < argc; ++i) {
      const std::string arg = argv[i];
      auto nv = [&](const char* f) -> std::string {
        if (i + 1 >= argc) { std::cerr << "Missing value for " << f << "\n"; std::exit(1); }
        return argv[++i];
      };
      if (arg == "--model") scfg.model_path = nv("--model");
      else if (arg == "--vision-model") scfg.vision_model_path = nv("--vision-model");
      else if (arg == "--engram") scfg.engine_options.engram_path = nv("--engram");
      else if (arg == "--engram-ram-mb") {
        scfg.engine_options.engram_ram_budget_bytes =
            std::stoull(nv("--engram-ram-mb")) * 1024ull * 1024ull;
      } else if (arg == "--engram-vram-mb") {
        scfg.engine_options.engram_vram_budget_bytes =
            std::stoull(nv("--engram-vram-mb")) * 1024ull * 1024ull;
      }
      else if (arg == "--models-dir") scfg.models_dir = nv("--models-dir");
      else if (arg == "--host") scfg.host = nv("--host");
      else if (arg == "--port") scfg.port = static_cast<uint16_t>(std::stoi(nv("--port")));
      else if (arg == "--api-key") scfg.api_key = nv("--api-key");
      else if (arg == "--model-id") scfg.model_id = nv("--model-id");
      else if (arg == "--ctx") scfg.engine_options.context_limit = std::stoi(nv("--ctx"));
      else if (arg == "--threads") scfg.engine_options.num_threads = std::stoull(nv("--threads"));
      else if (arg == "--vram-budget-mb") {
        scfg.engine_options.vram_budget_bytes = std::stoull(nv("--vram-budget-mb")) * 1024ull * 1024ull;
      } else if (arg == "--ram-budget-mb") {
        scfg.engine_options.ram_budget_bytes = std::stoull(nv("--ram-budget-mb")) * 1024ull * 1024ull;
      } else if (arg == "--nvme-budget-mb") {
        scfg.engine_options.nvme_budget_bytes = std::stoull(nv("--nvme-budget-mb")) * 1024ull * 1024ull;
      } else if (arg == "--scheduler") {
        scfg.engine_options.scheduler_policy = nv("--scheduler");
      } else if (arg == "--kv-quant") {
        scfg.engine_options.kv_quant = parse_kv_quant_flag(nv("--kv-quant"));
      } else if (arg == "--speculative") {
        scfg.engine_options.enable_speculative = true;
      } else if (arg == "--speculative-exact") {
        scfg.engine_options.speculative_exact = true;
      } else if (arg == "--speculative-expert-cap") {
        if (!parse_expert_cap(nv("--speculative-expert-cap"), scfg.engine_options.speculative_expert_cap))
          return 1;
      } else if (arg == "--speculative-draft") {
        scfg.engine_options.speculative_draft_tokens = std::stoi(nv("--speculative-draft"));
      } else if (arg == "--prefetch-experts") {
        scfg.engine_options.prefetch_experts = true;
      } else if (arg == "--lora") {
        scfg.lora_paths.emplace_back(nv("--lora"));
      } else if (arg == "--no-prefix-cache") {
        scfg.engine_options.enable_prefix_cache = false;
      } else if (arg == "--device") {
        const std::string d = nv("--device");
        if (d == "cpu") scfg.engine_options.device = aether::DeviceSelection::Cpu;
        else if (d == "cuda") scfg.engine_options.device = aether::DeviceSelection::Cuda;
        else if (d == "metal") scfg.engine_options.device = aether::DeviceSelection::Metal;
        else if (d == "hip") scfg.engine_options.device = aether::DeviceSelection::Hip;
        else if (d == "vulkan") scfg.engine_options.device = aether::DeviceSelection::Vulkan;
        else scfg.engine_options.device = aether::DeviceSelection::Auto;
      }
    }
    aether::HttpServer srv(std::move(scfg));
    auto st = srv.start();
    if (!st) {
      std::cerr << st.to_string() << "\n";
      return 1;
    }
    g_serve_stop.store(false, std::memory_order_release);
    std::signal(SIGINT, on_serve_signal);
    std::signal(SIGTERM, on_serve_signal);
    std::cout << "{\"status\":\"listening\",\"host\":" << aether::json_escape(srv.config().host)
              << ",\"port\":" << srv.bound_port() << "}" << std::endl;
    while (!g_serve_stop.load(std::memory_order_acquire) && srv.is_running()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    srv.stop();
    return 0;
  }

  std::filesystem::path model_dir;
  std::string prompt;
  std::string tokens_csv;
  std::filesystem::path logits_out;
  bool dump_layer_stats = false;
  int32_t max_tokens = 32;
  int32_t top_k = (cmd == "forward") ? 5 : 40;
  float temp = 0.0f;
  float top_p = 0.9f;
  float min_p = 0.0f;
  float repeat_penalty = 1.0f;
  uint64_t seed = 42;
  int32_t ctx = 512;
  size_t threads = 0;
  std::string device_str = "auto";
  uint64_t vram_budget_mb = 0;
  uint64_t ram_budget_mb = 0;
  uint64_t nvme_budget_mb = 0;
  std::string scheduler_policy = "predictive";
  std::string kv_quant_str = "none";
  bool enable_speculative = false;
  bool speculative_exact = false;
  uint32_t expert_cap = 0;
  int32_t speculative_draft_tokens = 4;
  bool prefetch_experts = false;
  bool enable_prefix_cache = true;
  std::filesystem::path vision_model_path;
  std::filesystem::path image_path;
  std::filesystem::path engram_path;
  uint64_t engram_ram_mb = 0;
  uint64_t engram_vram_mb = 0;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--model") model_dir = next_val("--model");
    else if (arg == "--prompt") prompt = next_val("--prompt");
    else if (arg == "--tokens") tokens_csv = next_val("--tokens");
    else if (arg == "--logits-out") logits_out = next_val("--logits-out");
    else if (arg == "--dump-layer-stats") dump_layer_stats = true;
    else if (arg == "--max-tokens") max_tokens = std::stoi(next_val("--max-tokens"));
    else if (arg == "--top-k") top_k = std::stoi(next_val("--top-k"));
    else if (arg == "--temp") temp = std::stof(next_val("--temp"));
    else if (arg == "--top-p") top_p = std::stof(next_val("--top-p"));
    else if (arg == "--min-p") min_p = std::stof(next_val("--min-p"));
    else if (arg == "--repeat-penalty") repeat_penalty = std::stof(next_val("--repeat-penalty"));
    else if (arg == "--seed") seed = std::stoull(next_val("--seed"));
    else if (arg == "--ctx") ctx = std::stoi(next_val("--ctx"));
    else if (arg == "--threads") threads = static_cast<size_t>(std::stoul(next_val("--threads")));
    else if (arg == "--device") device_str = next_val("--device");
    else if (arg == "--vram-budget-mb") vram_budget_mb = std::stoull(next_val("--vram-budget-mb"));
    else if (arg == "--ram-budget-mb") ram_budget_mb = std::stoull(next_val("--ram-budget-mb"));
    else if (arg == "--nvme-budget-mb") nvme_budget_mb = std::stoull(next_val("--nvme-budget-mb"));
    else if (arg == "--scheduler") scheduler_policy = next_val("--scheduler");
    else if (arg == "--kv-quant") kv_quant_str = next_val("--kv-quant");
    else if (arg == "--vision-model") vision_model_path = next_val("--vision-model");
    else if (arg == "--image") image_path = next_val("--image");
    else if (arg == "--engram") engram_path = next_val("--engram");
    else if (arg == "--engram-ram-mb") engram_ram_mb = std::stoull(next_val("--engram-ram-mb"));
    else if (arg == "--engram-vram-mb") engram_vram_mb = std::stoull(next_val("--engram-vram-mb"));
    else if (arg == "--speculative") enable_speculative = true;
    else if (arg == "--speculative-exact") speculative_exact = true;
    else if (arg == "--speculative-expert-cap") {
      if (!parse_expert_cap(next_val("--speculative-expert-cap"), expert_cap)) return 1;
    }
    else if (arg == "--speculative-draft") speculative_draft_tokens = std::stoi(next_val("--speculative-draft"));
    else if (arg == "--prefetch-experts") prefetch_experts = true;
    else if (arg == "--no-prefix-cache") enable_prefix_cache = false;
    else if (arg == "--json") as_json = true;
    else {
      std::cerr << "Unknown option: " << arg << "\n";
      return 1;
    }
  }

  if (model_dir.empty()) {
    std::cerr << "--model is required\n";
    return 1;
  }

  aether::EngineOptions opts;
  opts.context_limit = ctx;
  opts.num_threads = threads;
  opts.vram_budget_bytes = vram_budget_mb * 1024ull * 1024ull;
  opts.ram_budget_bytes = ram_budget_mb * 1024ull * 1024ull;
  opts.nvme_budget_bytes = nvme_budget_mb * 1024ull * 1024ull;
  opts.scheduler_policy = scheduler_policy;
  opts.kv_quant = parse_kv_quant_flag(kv_quant_str);
  opts.enable_speculative = enable_speculative;
  opts.speculative_exact = speculative_exact;
  opts.speculative_expert_cap = expert_cap;
  opts.speculative_draft_tokens = std::max(1, speculative_draft_tokens);
  opts.prefetch_experts = prefetch_experts;
  opts.enable_prefix_cache = enable_prefix_cache;
  opts.engram_path = engram_path;
  opts.engram_ram_budget_bytes = engram_ram_mb * 1024ull * 1024ull;
  opts.engram_vram_budget_bytes = engram_vram_mb * 1024ull * 1024ull;
  if (device_str == "cpu") opts.device = aether::DeviceSelection::Cpu;
  else if (device_str == "cuda") opts.device = aether::DeviceSelection::Cuda;
  else if (device_str == "metal") opts.device = aether::DeviceSelection::Metal;
  else if (device_str == "hip") opts.device = aether::DeviceSelection::Hip;
  else if (device_str == "vulkan") opts.device = aether::DeviceSelection::Vulkan;
  else if (device_str == "auto") opts.device = aether::DeviceSelection::Auto;
  else {
    std::cerr << "Unknown --device value: " << device_str << "\n";
    return 1;
  }
  auto eng_res = aether::InferenceEngine::load(model_dir, opts);
  if (!eng_res) {
    std::cerr << eng_res.status().to_string() << "\n";
    return 1;
  }
  auto& engine = *eng_res.value();

  std::vector<int32_t> input_tokens;
  if (!tokens_csv.empty()) {
    input_tokens = parse_csv_tokens(tokens_csv);
  } else if (!prompt.empty()) {
    if (!engine.has_tokenizer()) {
      std::cerr << "Model directory lacks tokenizer.json; pass --tokens instead\n";
      return 1;
    }
    auto enc = engine.tokenizer().encode(prompt);
    if (!enc) {
      std::cerr << enc.status().to_string() << "\n";
      return 1;
    }
    input_tokens = std::move(enc.value());
  } else {
    std::cerr << "Either --prompt or --tokens must be provided\n";
    return 1;
  }

  std::optional<aether::VisionEncoder> cli_vision;
  std::optional<aether::MultimodalInput> cli_mm_input;
  if (!vision_model_path.empty() || !image_path.empty()) {
    if (vision_model_path.empty() || image_path.empty()) {
      std::cerr << "Both --vision-model and --image are required for multimodal generation\n";
      return 1;
    }
    auto vres = aether::VisionEncoder::load(vision_model_path);
    if (!vres) {
      std::cerr << vres.status().to_string() << "\n";
      return 1;
    }
    cli_vision = std::move(vres.value());
    std::ifstream imf(image_path, std::ios::binary | std::ios::ate);
    if (!imf) {
      std::cerr << "Failed to open image: " << image_path.string() << "\n";
      return 1;
    }
    const auto sz = imf.tellg();
    imf.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw_img(static_cast<size_t>(sz));
    if (sz > 0 && !imf.read(reinterpret_cast<char*>(raw_img.data()), sz)) {
      std::cerr << "Failed to read image bytes\n";
      return 1;
    }
    auto dec_res = aether::decode_image_bytes(raw_img);
    if (!dec_res) {
      std::cerr << dec_res.status().to_string() << "\n";
      return 1;
    }
    auto feat_res = cli_vision->encode_image(dec_res.value());
    if (!feat_res) {
      std::cerr << feat_res.status().to_string() << "\n";
      return 1;
    }
    auto& vf = feat_res.value();
    const int32_t pad_id = engine.has_tokenizer() ? engine.tokenizer().find_token_id("<|image_pad|>") : -1;
    if (engine.has_tokenizer() && cli_vision->is_full_vit() &&
        cli_vision->projection_dim() == engine.config().hidden_size && pad_id >= 0) {
      std::string user_text = "<|vision_start|>";
      for (int32_t p = 0; p < vf.num_patches; ++p) user_text += "<|image_pad|>";
      user_text += "<|vision_end|>";
      user_text += prompt;
      const auto family = aether::detect_chat_template(
          engine.chat_template_raw(), engine.config().model_type);
      const std::string formatted = aether::format_chat_prompt(
          family, {aether::ChatMessage{"user", user_text}}, true);
      auto enc = engine.tokenizer().encode(formatted);
      if (!enc) {
        std::cerr << enc.status().to_string() << "\n";
        return 1;
      }
      input_tokens = std::move(enc.value());
      auto it = std::find(input_tokens.begin(), input_tokens.end(), pad_id);
      if (it == input_tokens.end() ||
          std::distance(it, input_tokens.end()) < vf.num_patches) {
        std::cerr << "Failed to locate image_pad token span in formatted prompt\n";
        return 1;
      }
      aether::MultimodalInput mmi;
      mmi.tokens = input_tokens;
      mmi.images.push_back(aether::MultimodalImageSpan{
          static_cast<size_t>(std::distance(input_tokens.begin(), it)),
          vf.num_patches, vf.merged_h, vf.merged_w, std::move(vf.patch_embeddings)});
      cli_mm_input = std::move(mmi);
    }
  }

  if (cmd == "forward") {
    std::vector<aether::LayerStats> stats;
    auto logits_res = engine.forward(input_tokens, dump_layer_stats ? &stats : nullptr);
    if (!logits_res) {
      std::cerr << logits_res.status().to_string() << "\n";
      return 1;
    }
    const auto& logits = logits_res.value();
    if (!logits_out.empty()) {
      std::ofstream out(logits_out, std::ios::binary);
      if (!out) {
        std::cerr << "Failed to write logits to: " << logits_out.string() << "\n";
        return 1;
      }
      out.write(reinterpret_cast<const char*>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }

    std::vector<int32_t> indices(logits.size());
    std::iota(indices.begin(), indices.end(), 0);
    const size_t k = std::min(static_cast<size_t>(std::max(1, top_k)), indices.size());
    std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(k),
                      indices.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    if (as_json) {
      std::cout << "{\"vocab_size\":" << logits.size() << ",\"top_k\":[";
      for (size_t i = 0; i < k; ++i) {
        if (i > 0) std::cout << ",";
        std::cout << "{\"id\":" << indices[i] << ",\"logit\":" << std::setprecision(7)
                  << logits[indices[i]] << "}";
      }
      std::cout << "]";
      if (dump_layer_stats) {
        std::cout << ",\"layer_stats\":[";
        for (size_t i = 0; i < stats.size(); ++i) {
          if (i > 0) std::cout << ",";
          std::cout << "{\"layer\":" << stats[i].layer_index
                    << ",\"l2\":" << stats[i].l2_norm
                    << ",\"min\":" << stats[i].min_val
                    << ",\"max\":" << stats[i].max_val
                    << ",\"mean\":" << stats[i].mean_val << "}";
        }
        std::cout << "]";
      }
      std::cout << "}\n";
    } else {
      for (size_t i = 0; i < k; ++i) {
        std::cout << "top[" << i << "] id=" << indices[i] << " logit=" << logits[indices[i]] << "\n";
      }
      if (dump_layer_stats) {
        for (const auto& ls : stats) {
          std::cout << "layer=" << ls.layer_index << " l2=" << ls.l2_norm
                    << " min=" << ls.min_val << " max=" << ls.max_val
                    << " mean=" << ls.mean_val << "\n";
        }
      }
    }
    return 0;
  }

  if (cmd == "generate") {
    aether::SamplingParams sp;
    sp.temperature = temp;
    sp.top_k = top_k;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.repeat_penalty = repeat_penalty;
    sp.seed = seed;

    auto on_tok_cb = as_json ? nullptr
                             : std::function<void(int32_t, std::string_view)>(
                                   [](int32_t id, std::string_view piece) {
                                     if (!piece.empty()) std::cout << piece << std::flush;
                                     else std::cout << "[" << id << "]" << std::flush;
                                   });
    auto gen_res =
        cli_mm_input
            ? engine.generate_multimodal(*cli_mm_input, max_tokens, sp, on_tok_cb)
            : engine.generate(input_tokens, max_tokens, sp, on_tok_cb);
    if (!gen_res) {
      std::cerr << gen_res.status().to_string() << "\n";
      return 1;
    }
    const auto& r = gen_res.value();
    const auto launches = engine.cuda_projection_stats();
    if (as_json) {
      std::cout << "{"
                << "\"prompt_tokens\":[";
      for (size_t i = 0; i < r.prompt_tokens.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << r.prompt_tokens[i];
      }
      std::cout << "],\"generated_tokens\":[";
      for (size_t i = 0; i < r.generated_tokens.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << r.generated_tokens[i];
      }
      std::cout << "],\"generated_text\":" << aether::json_escape(r.generated_text)
                << ",\"device\":" << aether::json_escape(r.device_name)
                << ",\"prefill_ms\":" << r.prefill_ms
                << ",\"decode_ms\":" << r.decode_ms
                << ",\"ttft_ms\":" << r.ttft_ms
                << ",\"prefill_tok_per_sec\":" << r.prefill_tok_per_sec
                << ",\"decode_tok_per_sec\":" << r.decode_tok_per_sec
                << ",\"mapped_model_bytes\":" << r.memory_stats.mapped_model_bytes
                << ",\"ram_state_bytes\":" << r.memory_stats.ram_state_bytes
                << ",\"cuda_projection_launches\":{\"b8\":" << launches.b8
                << ",\"b32\":" << launches.b32 << ",\"b64\":" << launches.b64
                << ",\"dp4a\":" << launches.dp4a << "}"
                << ",\"vram_allocated_bytes\":" << r.memory_stats.vram_allocated_bytes
                << ",\"nvme_backed_bytes\":" << r.memory_stats.nvme_backed_bytes
                << ",\"speculative_drafted\":" << r.speculative_drafted
                << ",\"speculative_accepted\":" << r.speculative_accepted
                << ",\"verification_batches\":" << r.verification.batches
                << ",\"verification_expert_cap\":" << (speculative_exact ? 0 : expert_cap)
                << ",\"verification_dropped_experts\":" << r.verification.dropped_experts
                << ",\"verification_h2d\":" << r.verification.h2d
                << ",\"verification_bytes_h2d\":" << r.verification.bytes
                << ",\"verification_serial_h2d_estimate\":" << r.verification.serial_h2d_estimate
                << ",\"verification_h2d_saved_estimate\":"
                << (int64_t(r.verification.serial_h2d_estimate) - int64_t(r.verification.h2d))
                << ",\"prefix_cache_hit_tokens\":" << r.prefix_cache_hit_tokens
                << ",\"engram_loaded\":" << (r.engram_stats.loaded ? "true" : "false")
                << ",\"engram_lookups\":" << r.engram_stats.lookups
                << ",\"engram_ram_bytes\":" << r.engram_stats.table_ram_bytes
                << ",\"moe_streamer_active\":" << (r.moe_streamer_stats.active ? "true" : "false")
                << ",\"moe_h2d_transfers\":" << r.moe_streamer_stats.h2d_transfers
                << "}\n";
    } else {
      std::cout << "\n---\n"
                << "device: " << r.device_name << "\n"
                << "prefill: " << r.prompt_tokens.size() << " tok in " << r.prefill_ms << " ms ("
                << r.prefill_tok_per_sec << " tok/s)\n"
                << "decode: " << r.generated_tokens.size() << " tok in " << r.decode_ms << " ms ("
                << r.decode_tok_per_sec << " tok/s), ttft=" << r.ttft_ms << " ms\n";
    }
    return 0;
  }

  print_usage();
  return 1;
}
