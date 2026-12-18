#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "aether/backend/cuda_backend.hpp"
#include "aether/backend/device.hpp"
#include "aether/core/dtype.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/memory/paged_table.hpp"
#include "aether/tokenizer/bpe_tokenizer.hpp"

namespace aether {

// Clean-room implementation of DeepSeek Engram Conditional Memory (arXiv:2601.07372):
// Canonicalized token compression, multi-head O(1) N-gram hashing across tiered memory
// (System RAM / NVMe / optional VRAM), RMSNorm context-aware gating, and causal ShortConv.

enum class EngramHashMode {
  XorMultiplyMod = 0,
  PolynomialMod = 1,
};

struct EngramConfig {
  int32_t hidden_size = 0;
  int32_t min_ngram_size = 2;
  int32_t max_ngram_size = 3;
  int32_t num_heads_per_order = 4;
  int32_t head_dim = 16;
  int32_t conv_kernel_size = 4;
  int32_t pad_token_id = 0;
  double rms_norm_eps = 1e-6;
  bool use_sqrt_gate = false;
  bool auto_compress_tokenizer = false;
  EngramHashMode hash_mode = EngramHashMode::XorMultiplyMod;
  DType table_dtype = DType::F32;
  int32_t page_rows = 256;
  std::vector<int32_t> layer_ids;
  std::vector<uint64_t> table_sizes;    // [layer_slots * num_orders * num_heads_per_order]
  std::vector<uint64_t> multipliers;    // optional explicit odd multipliers per (slot, order, head, pos)
  std::vector<int32_t> compressed_vocab_map;

  int32_t num_orders() const {
    return (max_ngram_size >= min_ngram_size) ? (max_ngram_size - min_ngram_size + 1) : 0;
  }
  int32_t engram_dim() const {
    return num_orders() * num_heads_per_order * head_dim;
  }

  Status validate() const;
  static Result<EngramConfig> load_from_json_str(std::string_view json);
  static Result<EngramConfig> load_from_file(const std::filesystem::path& path);
};

class CompressedTokenizer {
 public:
  static CompressedTokenizer identity(int32_t vocab_size);
  static CompressedTokenizer from_map(std::vector<int32_t> id_map);
  static CompressedTokenizer build_from_tokenizer(const BpeTokenizer& tok);

  int32_t compress(int32_t token_id) const;
  int32_t vocab_size() const { return static_cast<int32_t>(id_map_.size()); }
  int32_t compressed_vocab_size() const { return compressed_vocab_size_; }

 private:
  std::vector<int32_t> id_map_;
  int32_t compressed_vocab_size_ = 0;
};

class NgramHashMapping {
 public:
  NgramHashMapping() = default;
  static Result<NgramHashMapping> create(const EngramConfig& cfg, CompressedTokenizer tokenizer);

  uint64_t hash_slot(int32_t layer_slot, int32_t order_idx, int32_t head_idx,
                     std::span<const int32_t> token_history) const;
  uint64_t global_row(int32_t layer_slot, int32_t order_idx, int32_t head_idx,
                      std::span<const int32_t> token_history) const;

  void collect_step_page_ids(std::span<const int32_t> token_history,
                             std::vector<uint64_t>& out_unique_pages) const;

  uint64_t total_rows() const { return total_rows_; }
  uint64_t total_pages() const { return total_pages_; }
  uint64_t page_bytes() const { return page_bytes_; }
  uint64_t row_bytes() const { return row_bytes_; }
  size_t heads_per_layer() const {
    return static_cast<size_t>(cfg_.num_orders()) * static_cast<size_t>(cfg_.num_heads_per_order);
  }
  const EngramConfig& config() const { return cfg_; }
  const CompressedTokenizer& tokenizer() const { return tokenizer_; }

 private:
  EngramConfig cfg_{};
  CompressedTokenizer tokenizer_;
  std::vector<uint64_t> effective_multipliers_;
  std::vector<size_t> mult_offsets_;     // indexed by (layer_slot * num_orders + order_idx) * H + head
  std::vector<uint64_t> head_row_offsets_;
  uint64_t total_rows_ = 0;
  uint64_t row_bytes_ = 0;
  uint64_t page_bytes_ = 0;
  uint64_t total_pages_ = 0;
};

struct EngramLayerWeights {
  TensorView w_k;        // [hidden_size, engram_dim]
  TensorView w_v;        // [hidden_size, engram_dim]
  TensorView norm_h;     // [hidden_size]
  TensorView norm_k;     // [hidden_size]
  std::optional<TensorView> conv_norm;  // optional [hidden_size]
  TensorView conv_w;     // [hidden_size, conv_kernel_size]
};

struct EngramStats {
  bool loaded = false;
  uint64_t lookups = 0;
  uint64_t prefetches_issued = 0;
  uint64_t prefetch_completed = 0;
  uint64_t ram_hits = 0;
  uint64_t vram_hits = 0;
  uint64_t nvme_reads = 0;
  uint64_t table_ram_bytes = 0;
  uint64_t table_vram_bytes = 0;
  uint64_t table_nvme_bytes = 0;
  double last_gate_alpha = 0.0;
};

class StandaloneEngramRuntime {
 public:
  static Result<std::unique_ptr<StandaloneEngramRuntime>> load(
      const std::filesystem::path& engram_dir,
      uint64_t ram_budget_bytes = 0,
      uint64_t vram_budget_bytes = 0,
      CudaBackend* cuda_backend = nullptr,
      const BpeTokenizer* tokenizer = nullptr);

  // Writes a complete standalone Engram directory (`engram_config.json`, `engram_weights.safetensors`,
  // `engram_tables.bin`) for tooling and reproducible verification.
  static Status write_standalone_package(
      const std::filesystem::path& out_dir,
      const EngramConfig& cfg,
      std::span<const float> flat_tables_f32,
      std::span<const std::pair<std::string, Tensor>> weight_tensors);

  ~StandaloneEngramRuntime();
  StandaloneEngramRuntime(const StandaloneEngramRuntime&) = delete;
  StandaloneEngramRuntime& operator=(const StandaloneEngramRuntime&) = delete;

  Status attach_cuda(CudaBackend* cuda_backend);
  void detach_cuda();

  bool has_layer(int32_t layer_idx) const;
  void reset_state();
  Status resize_budget(uint64_t vram_budget_bytes, uint64_t ram_budget_bytes);

  // Deterministic O(1) prefetch before Layer 0 executes: depends only on token IDs, never activations.
  Status begin_step_prefetch(std::span<const int32_t> token_history);

  Status apply_layer_cpu(Backend& backend, int32_t layer_idx,
                         std::span<const int32_t> token_history, std::span<float> x_inout);
  Status apply_layer_cuda(CudaBackend& backend, int32_t layer_idx,
                          std::span<const int32_t> token_history, CuDevicePtr d_x_inout, uint32_t batch = 1);

  const EngramConfig& config() const { return cfg_; }
  const NgramHashMapping& mapping() const { return mapping_; }
  const std::filesystem::path& path() const { return dir_path_; }
  uint64_t total_table_bytes() const { return total_table_bytes_; }
  EngramStats stats() const;

 private:
  struct LayerSlot {
    int32_t layer_id = -1;
    EngramLayerWeights weights;
    std::vector<float> conv_state;  // [hidden_size * (conv_kernel_size - 1)]

    // Tiny CUDA-resident projection/norm/conv buffers (massive tables stay on RAM/NVMe!).
    CuDevicePtr d_w_k = 0;
    CuDevicePtr d_w_v = 0;
    CuDevicePtr d_norm_h = 0;
    CuDevicePtr d_norm_k = 0;
    CuDevicePtr d_conv_norm = 0;
    CuDevicePtr d_conv_w = 0;
    CuDevicePtr d_conv_state = 0;
  };

  StandaloneEngramRuntime() = default;
  int32_t find_slot(int32_t layer_idx) const;
  Status gather_engram_vector(int32_t slot_idx, std::span<const int32_t> token_history,
                              std::span<float> e_out);
  Status allocate_cuda_layer_and_scratch();
  void release_cuda_resources();

  std::filesystem::path dir_path_;
  EngramConfig cfg_{};
  NgramHashMapping mapping_;
  std::unique_ptr<SafetensorsArchive> weights_archive_;
  std::unique_ptr<ThreeTierPagedTable> paged_table_;
  std::vector<LayerSlot> slots_;
  std::unordered_map<int32_t, int32_t> layer_to_slot_;

  uint64_t total_table_bytes_ = 0;
  uint64_t lookups_ = 0;
  uint64_t prefetches_issued_ = 0;
  uint64_t ram_hits_ = 0;
  uint64_t vram_hits_ = 0;
  double last_gate_alpha_ = 0.0;

  // Shared CPU scratch
  std::vector<float> cpu_e_, cpu_k_, cpu_v_, cpu_h_norm_, cpu_k_norm_, cpu_gated_, cpu_conv_in_;
  std::vector<std::byte> row_scratch_;

  // Shared CUDA scratch (tiny per-token workspace only; never full tables)
  CudaBackend* cuda_ = nullptr;
  CuDevicePtr d_e_ = 0;
  CuDevicePtr d_k_ = 0;
  CuDevicePtr d_v_ = 0;
  CuDevicePtr d_h_norm_ = 0;
  CuDevicePtr d_k_norm_ = 0;
  CuDevicePtr d_alpha_ = 0;
  CuDevicePtr d_gated_ = 0;
  CuDevicePtr d_conv_in_ = 0;

  mutable std::mutex mu_;
};

}  // namespace aether
