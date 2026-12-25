#pragma once

#include <iostream>
#include "options.hpp"

namespace cli {
inline void print_usage(std::ostream& out = std::cout) {
  out << "Aether CLI " AETHER_VERSION "\nUsage:\n"
            << "  aether-cli --help | -h | --version\n"
            << "  aether-cli rope-inv-freq --config <config.json> [--json]\n"
            << "  aether-cli dequant-tensor --gguf <file> --tensor <name> [--row N] [--json]\n"
            << "  serve defaults to loopback. Use --port 0 for a free port and AETHER_API_KEY for remote access.\n"
            << "  aether-cli inspect <model_dir_or_file> [--json]\n"
            << "  aether-cli engram-inspect <engram_dir> [--json]\n"
            << "  aether-cli verify <model_dir_or_file> [--json]\n"
            << "  aether-cli devices [--json]\n"
            << "  aether-cli eval-schedulers [--json]\n"
            << "  aether-cli quantize --model <dir> --out <dir> [--format aq8_0|aq6_0|aq5_0|aq4_0|aq4_1|aq3_0|aq2_0|mixed] [--budget-mb 0] [--outliers 0.0] [--json]\n"
            << "  aether-cli serve [--prefetch-experts] [--lora <adapter.gguf>] [--model <dir>] [--vision-model <path>] [--engram <dir>] [--engram-ram-mb 0] [--engram-vram-mb 0] [--model-id <id>] [--models-dir <dir>] [--host 127.0.0.1] [--port 8080] [--api-key <key>] [--device auto|cpu|cuda|metal|hip|vulkan] [--ctx 2048] [--threads 0] [--vram-budget-mb 0] [--ram-budget-mb 0] [--nvme-budget-mb 0] [--scheduler predictive|lru|lfu|cost_aware|static] [--kv-quant none|aq8_0|aq4_0] [--speculative] [--speculative-draft 4] [--speculative-expert-cap B (approximate)] [--speculative-exact] [--no-prefix-cache]\n"
            << "  aether-cli forward --model <dir> --tokens <csv> [--engram <dir>] [--engram-ram-mb 0] [--engram-vram-mb 0] [--logits-out <file.f32>] "
               "[--dump-layer-stats] [--top-k 5] [--ctx 512] [--threads 0] [--device auto|cpu|cuda|metal|hip|vulkan] [--kv-quant none|aq8_0|aq4_0] [--json]\n"
            << "  aether-cli generate --model <dir> [--prompt <text> | --tokens <csv>] "
               "[--max-tokens 32] [--temp 0.0] [--top-k 40] [--top-p 0.9] [--min-p 0.0] "
               "[--repeat-penalty 1.0] [--seed 42] [--ctx 512] [--threads 0] "
               "[--device auto|cpu|cuda|metal|hip|vulkan] [--vram-budget-mb 0] [--ram-budget-mb 0] [--nvme-budget-mb 0] [--scheduler predictive|lru|lfu|cost_aware|static] [--kv-quant none|aq8_0|aq4_0] [--vision-model <path>] [--image <path>] [--engram <dir>] [--engram-ram-mb 0] [--engram-vram-mb 0] [--speculative] [--speculative-draft 4] [--speculative-expert-cap B (approximate)] [--speculative-exact] [--prefetch-experts] [--no-prefix-cache] [--json]\n";
}

inline bool print_info(std::string_view cmd, int argc, std::ostream& out) {
  if (argc == 2 && cmd == "--version") {
    out << "aether-cli " AETHER_VERSION "\n";
    return true;
  }
  if (argc == 2 && among(cmd, {"-h", "--help", "help"})) {
    print_usage(out);
    return true;
  }
  return false;
}
}  // namespace cli
