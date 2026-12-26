#pragma once

#include "aether/model/output_lora.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "aether/backend/cuda_driver.hpp"
#include "aether/backend/cuda_moe_streamer.hpp"
#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"
#include "aether/format/gguf.hpp"
#include "aether/format/safetensors.hpp"
#include "aether/model/config.hpp"
#include "aether/model/transformer.hpp"
#include "aether/quant/compiler.hpp"
#include "aether/scheduler/expert_scheduler.hpp"

namespace aether {

enum class CudaKV { F32, AQ8, AQ4, F16 };
constexpr uint64_t kv_head_bytes(CudaKV mode, uint32_t dim) {
  if (mode == CudaKV::F32) return 4ull * dim;
  return ((dim + 31ull) / 32) * (mode == CudaKV::AQ4 ? 18 : mode == CudaKV::AQ8 ? 34 : 64);
}

class StandaloneEngramRuntime;

// Logical tensor shape and actual device capacities. Required for two-bit
// projection dispatch. A default view fails closed for these formats.
struct TwoBitBuffers {
  int64_t rows = 0, cols = 0;
  size_t weights = 0, output = 0, input = 0;
};

struct CudaProjectionStats {
  uint64_t b8, b32, b64, dp4a;
};

// Real CUDA Backend using the CUDA Driver API + PTX JIT (runs without nvcc/cudart).
class CudaBackend final : public Backend {
 public:
  static Result<std::unique_ptr<CudaBackend>> create(int device_ordinal = 0);
  ~CudaBackend() override;

  CudaBackend(const CudaBackend&) = delete;
  CudaBackend& operator=(const CudaBackend&) = delete;

  DeviceType device_type() const override { return DeviceType::Cuda; }
  DeviceInfo device_info() const override;

  Status rms_norm(std::span<float> out, std::span<const float> x,
                  const TensorView& weight, double eps) override;

  Status rope_inplace(std::span<float> vec, int32_t num_heads, int32_t head_dim,
                      int32_t pos, double rope_theta) override;

  Status matvec(std::span<float> out, const TensorView& weight,
                std::span<const float> x) override;

  Status add_inplace(std::span<float> dst, std::span<const float> src) override;
  Status add_bias_inplace(std::span<float> dst, const TensorView& bias) override;

  Status swiglu(std::span<float> out, std::span<const float> gate,
                std::span<const float> up) override;

  Status gqa_attention(std::span<float> out, std::span<const float> q,
                       std::span<const float> k_cache, std::span<const float> v_cache,
                       int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
                       int32_t seq_len) override;

  Status embed_lookup(std::span<float> out, const TensorView& embed_weight,
                      int32_t token_id) override;

  Status synchronize() override;

  // Low-level GPU helpers used by CudaModelRunner & Phase 4 PagedTensorTable.
  CuContext context() const { return ctx_; }
  CuStream stream() const { return stream_; }
  Result<CuDevicePtr> upload_bytes(const void* data, size_t bytes);
  Status free_device(CuDevicePtr ptr);

  Status launch_rms_norm(CuDevicePtr d_out, CuDevicePtr d_x, CuDevicePtr d_w, DType w_dtype,
                         uint32_t num_vecs, uint32_t n, double eps);
  Status launch_rope_inplace(CuDevicePtr d_vec, CuDevicePtr d_cs_row,
                             uint32_t num_heads, uint32_t head_dim);
  Status launch_matvec(CuDevicePtr d_out, CuDevicePtr d_w, DType w_dtype,
                       CuDevicePtr d_x, uint32_t out_dim, uint32_t in_dim);
  Status launch_matvec_quant(CuDevicePtr d_out, CuDevicePtr d_w, bool is_aq4,
                             CuDevicePtr d_x, uint32_t out_dim, uint32_t in_dim);
  // Private projection dispatch tag, never a GGUF file type.
  static constexpr uint32_t kFwht256 = 0x80000100u;
  enum class TwoBit { AQ2_0, FWHT256 };
  static Status validate_two_bit_weights(TwoBit format, int64_t rows, int64_t cols,
                                         TwoBitBuffers buffers);
  // Row-major, each row padded to whole blocks. Capacities are bytes.
  // Pass x=0 and x_bytes=0 for FP32 dequantization, otherwise FP32 GEMV.
  // Device buffers must be disjoint and live through stream completion.
  Status launch_two_bit(TwoBit format, uint32_t rows, uint32_t cols,
                        CuDevicePtr weights, size_t weight_bytes,
                        CuDevicePtr out, size_t out_bytes,
                        CuDevicePtr x = 0, size_t x_bytes = 0);

  Status launch_matvec_gguf(CuDevicePtr d_out, CuDevicePtr d_w, uint32_t ggml_type,
                            CuDevicePtr d_x, uint32_t out_dim, uint32_t in_dim,
                           TwoBitBuffers buffers = {});
  // DP4A quantizes activations. Enable only when approximate decode is acceptable.
  CudaProjectionStats projection_stats() const {
    return {b8_launches_, b32_launches_, b64_launches_, dp4a_launches_};
  }
  void enable_dp4a(bool enabled) { dp4a_ = enabled; }
  Status launch_projection(CuDevicePtr out, CuDevicePtr w, DType dtype, QuantFormat fmt,
                           uint32_t type, bool gguf, CuDevicePtr x,
                           uint32_t batch, uint32_t rows, uint32_t cols,
                           TwoBitBuffers buffers = {});
  Status launch_gemm_b8(CuDevicePtr d_out, CuDevicePtr d_w, DType w_dtype, QuantFormat qfmt,
                        uint32_t ggml_type, bool is_gguf_quant, CuDevicePtr d_x,
                        uint32_t batch, uint32_t out_dim, uint32_t in_dim,
                           TwoBitBuffers buffers = {});
  Status launch_rope_batch(CuDevicePtr d_vec, CuDevicePtr d_cs_table, uint32_t base_pos,
                           uint32_t batch, uint32_t num_heads, uint32_t head_dim);
  Status launch_add_bias_batch(CuDevicePtr d_dst, CuDevicePtr d_bias, DType b_dtype,
                               uint32_t batch, uint32_t dim);
  Status launch_kv_store_batch(CuDevicePtr d_cache, CuDevicePtr d_src, uint32_t base_pos,
                               uint32_t batch, uint32_t kv_dim, CudaKV mode, CuDevicePtr pos = 0, uint32_t hd = 0);
  Status launch_gqa_prefill(CuDevicePtr d_out, CuDevicePtr d_q, CuDevicePtr d_k, CuDevicePtr d_v,
                            CuDevicePtr d_scores, uint32_t scores_stride, uint32_t base_pos,
                            uint32_t batch, uint32_t num_q_heads, uint32_t num_kv_heads,
                            uint32_t head_dim, float scale, CudaKV mode);
  Status launch_add_inplace(CuDevicePtr d_dst, CuDevicePtr d_src, uint32_t n);
  Status launch_add_bias_inplace(CuDevicePtr d_dst, CuDevicePtr d_bias, DType b_dtype, uint32_t n);
  Status launch_swiglu(CuDevicePtr d_out, CuDevicePtr d_gate, CuDevicePtr d_up, uint32_t n);
  Status launch_embed_lookup(CuDevicePtr d_out, CuDevicePtr d_tbl, DType t_dtype,
                             uint32_t row, uint32_t n);
  Status launch_gqa_attention(CuDevicePtr d_out, CuDevicePtr d_q, CuDevicePtr d_k, CuDevicePtr d_v,
                              CuDevicePtr d_scores, uint32_t scores_stride,
                              uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
                              uint32_t seq_len, float scale, CuDevicePtr pos = 0);

  Status launch_rope_partial(CuDevicePtr d_vec, CuDevicePtr d_cs_row, uint32_t num_heads,
                             uint32_t head_dim, uint32_t rotary_dim, CuDevicePtr pos = 0);
  Status launch_split_q_gate(CuDevicePtr d_q, CuDevicePtr d_gate, CuDevicePtr d_q_gate,
                             uint32_t num_heads, uint32_t head_dim);
  Status launch_mul_sigmoid_inplace(CuDevicePtr d_dst, CuDevicePtr d_gate, uint32_t n);
  Status launch_conv1d_silu_step(CuDevicePtr d_qkv, CuDevicePtr d_state, CuDevicePtr d_w,
                                 uint32_t conv_dim, uint32_t conv_kernel);
  Status launch_gated_delta_step(CuDevicePtr d_out, CuDevicePtr d_s, CuDevicePtr d_qkv,
                                 CuDevicePtr d_alpha, CuDevicePtr d_beta, CuDevicePtr d_ssma,
                                 CuDevicePtr d_dt, uint32_t kh, uint32_t vh, uint32_t hd, uint32_t grouped = 0);
  Status launch_rmsnorm_silu_gate(CuDevicePtr d_out, CuDevicePtr d_z, CuDevicePtr d_w,
                                  uint32_t num_heads, uint32_t head_dim, double eps);

  Status launch_shared_gate(CuDevicePtr dst, CuDevicePtr scalar, uint32_t n);
  Status launch_axpy(CuDevicePtr d_dst, CuDevicePtr d_src, float scale, uint32_t n);
  Status launch_engram_gate_dot(CuDevicePtr d_alpha_out, CuDevicePtr d_h_norm, CuDevicePtr d_k_norm,
                                uint32_t n, float inv_sqrt_d, uint32_t use_sqrt_gate);
  Status launch_engram_scale_ptr(CuDevicePtr d_out, CuDevicePtr d_v, CuDevicePtr d_alpha_ptr,
                                 uint32_t n);
  Status launch_engram_shortconv_silu_add(CuDevicePtr d_x, CuDevicePtr d_gated, CuDevicePtr d_conv_in,
                                          CuDevicePtr d_conv_state, CuDevicePtr d_conv_w,
                                          uint32_t dim, uint32_t kernel, uint32_t batch = 1);

 private:
  friend class CudaModelRunner;
  CuFunction fn_group_q4k_ = nullptr, fn_group_q4k_scalar_ = nullptr;
  CuFunction fn_mv_q4k_scalar_ = nullptr;
  CudaBackend() = default;

  int ordinal_ = 0;
  CudaDeviceProps props_{};
  CuContext ctx_ = nullptr;
  CuStream stream_ = nullptr;
  CuModule mod_ = nullptr;
  Status launch_dp4a(CuDevicePtr out, CuDevicePtr w, uint32_t type, CuDevicePtr x,
                     uint32_t rows, uint32_t cols);
  Status load_projections();
  std::mutex projection_mutex_;
  std::atomic<uint64_t> b8_launches_{0}, b32_launches_{0}, b64_launches_{0}, dp4a_launches_{0};
  bool dp4a_ = false;
  CuDevicePtr packed_x_ = 0;
  size_t packed_bytes_ = 0;
  CuModule projection_mod_ = nullptr;
  CuFunction pack_ = nullptr;
  CuFunction projections_[3][3]{};  // AQ4, Q4_K, Q6_K by decode, b32, b64
  CuModule batch_mod_ = nullptr;
  CuModule hybrid_mod_ = nullptr;
  CuModule engram_mod_ = nullptr;

  CuFunction fn_rms_f32_ = nullptr, fn_rms_bf16_ = nullptr, fn_rms_f16_ = nullptr;
  CuFunction fn_rope_f32_ = nullptr;
  CuFunction fn_mv_f32_ = nullptr, fn_mv_bf16_ = nullptr, fn_mv_f16_ = nullptr;
  Status launch_two_bit_batch(TwoBit format, uint32_t batch, uint32_t rows, uint32_t cols,
                              CuDevicePtr w, CuDevicePtr y, CuDevicePtr x, TwoBitBuffers buffers);
  CuFunction two_bit_ = nullptr;
  CuFunction fn_mv_aq8_ = nullptr, fn_mv_aq4_ = nullptr, fn_mv_aq2_ = nullptr;
  CuFunction fn_mv_q4k_unrolled_ = nullptr;
  CuFunction fn_mv_q4k_ = nullptr, fn_mv_q5k_ = nullptr, fn_mv_mxfp4_ = nullptr, fn_mv_q6k_ = nullptr;
  CuFunction fn_add_f32_ = nullptr, fn_bias_bf16_ = nullptr, fn_bias_f16_ = nullptr;
  CuFunction fn_swiglu_f32_ = nullptr;
  CuFunction fn_emb_f32_ = nullptr, fn_emb_bf16_ = nullptr, fn_emb_f16_ = nullptr;
  CuFunction fn_gqa_f32_ = nullptr;
  CuFunction fn_rope_batch_ = nullptr;
  CuFunction fn_bias_batch_f32_ = nullptr, fn_bias_batch_bf16_ = nullptr, fn_bias_batch_f16_ = nullptr;
  CuFunction fn_store_rotated_ = nullptr, fn_gqa_rotated_ = nullptr;
  CuFunction fn_gqa_rotated_aq4_256_ = nullptr;
  CuFunction fn_kv_store_batch_f32_ = nullptr, fn_kv_store_q8_batch_ = nullptr;
  CuFunction fn_gqa_q8_ = nullptr, fn_gqa_prefill_f32_ = nullptr;
  CuFunction fn_gemm_f32_ = nullptr, fn_gemm_bf16_ = nullptr, fn_gemm_f16_ = nullptr;
  CuFunction fn_gemm_aq8_ = nullptr, fn_gemm_aq4_ = nullptr;
  CuFunction fn_gemm_q4k_ = nullptr, fn_gemm_q6k_ = nullptr;
  CuFunction fn_rope_partial_ = nullptr, fn_split_q_gate_ = nullptr, fn_mul_sigmoid_ = nullptr;
  CuFunction fn_conv1d_silu_ = nullptr, fn_gated_delta_ = nullptr, fn_rmsnorm_silu_ = nullptr;
  CuFunction fn_shared_gate_ = nullptr;
  CuFunction fn_axpy_f32_ = nullptr, fn_engram_gate_dot_ = nullptr;
  CuFunction fn_engram_scale_ptr_ = nullptr, fn_engram_shortconv_silu_add_ = nullptr;
};

// GPU-resident transformer execution runner keeping weights, KV cache, RoPE table, and scratch
// buffers in VRAM across decode steps (zero intermediate host copies).
class CudaModelRunner {
  friend class InferenceEngine;
  struct DevicePair {
    int layer;
    Projection target;
    uint32_t rank;
    CuDevicePtr a, b;
  };
  struct DeviceLora {
    CudaBackend* backend;
    std::vector<DevicePair> pairs;
    CuDevicePtr low = 0, delta = 0;
    uint64_t bytes = 0;
    bool uploads_pending = false;
    ~DeviceLora();
  };
  std::unique_ptr<DeviceLora> lora_;
  Status select_loras(std::span<const OutputLora> adapters, std::span<const float> scales);
  Status apply_lora(int layer, Projection target, CuDevicePtr x, CuDevicePtr out,
                    uint32_t in, uint32_t rows, uint32_t batch);

 public:
  static Result<std::unique_ptr<CudaModelRunner>> create(
      CudaBackend& backend, const ModelConfig& cfg, SafetensorsArchive& archive,
      int32_t max_seq_len, uint64_t vram_budget_bytes = 0,
      const QuantManifest* quant_manifest = nullptr, bool kv_quant_q8 = false,
      uint64_t ram_budget_bytes = 0, CudaKV storage = CudaKV::F32);
  static Result<std::unique_ptr<CudaModelRunner>> create_from_gguf(
      CudaBackend& backend, const ModelConfig& cfg, const GgufFile& gguf,
      int32_t max_seq_len, uint64_t vram_budget_bytes = 0, bool kv_quant_q8 = false,
      uint64_t ram_budget_bytes = 0, CudaKV storage = CudaKV::F32);
  ~CudaModelRunner();

  struct DecodeStats {
    uint64_t captures = 0, launches = 0;
    uint64_t qkv = 0, gate_up = 0;  // Grouped nodes recorded during capture.
    double capture_ms = 0;
    uint64_t delta_captures = 0, delta_launches = 0;
    double delta_capture_ms = 0;
  };
  DecodeStats decode_stats() const { return decode_stats_; }
  void enable_decode_graph(bool enabled);

  CudaModelRunner(const CudaModelRunner&) = delete;
  CudaModelRunner& operator=(const CudaModelRunner&) = delete;

  void reset_kv();
  uint32_t verification_capacity() const { return full_prefill_ ? 8 : prefill_batch_; }
  // Append one next-token distribution per draft token. Caller owns rollback.
  Status verify_draft(std::span<const int32_t> draft, std::vector<std::vector<float>>& logits,
                      VerificationStats& stats, uint32_t cap = 0,
                      const std::atomic<bool>* cancel = nullptr);

  void rollback_kv(int32_t new_seq_len) {
    if (new_seq_len >= 0 && new_seq_len <= seq_len_) {
      seq_len_ = new_seq_len;
      if (engram_token_history_.size() > static_cast<size_t>(new_seq_len)) {
        engram_token_history_.resize(static_cast<size_t>(new_seq_len));
      }
    }
  }
  uint64_t prefill_batches() const { return prefill_batches_; }
  int32_t seq_len() const { return seq_len_; }
  int32_t max_seq_len() const { return max_seq_len_; }
  uint64_t allocated_vram_bytes() const {
    return total_vram_bytes_ + (lora_ ? lora_->bytes : 0) + (moe_streamer_ ? moe_streamer_->vram_used_bytes() : 0);
  }
  uint64_t kv_bytes() const { return kv_bytes_; }
  bool kv_quant_q8() const { return kv_mode_ == CudaKV::AQ8; }

  void set_engram_runtime(StandaloneEngramRuntime* engram) { engram_ = engram; }
  void set_expert_scheduler(ExpertScheduler* scheduler) { expert_scheduler_ = scheduler; }
  Status resize_moe_budget(uint64_t vram_budget_bytes, uint64_t ram_budget_bytes);
  void enable_expert_prefetch(bool enabled) { expert_prefetch_ = enabled; }
  MoeStreamerStats moe_streamer_stats() const {
    return moe_streamer_ ? moe_streamer_->stats() : MoeStreamerStats{};
  }

  Status forward_token(int32_t token_id, int32_t pos, std::span<float> logits_out,
                       const std::atomic<bool>* cancel_flag = nullptr);
  Status forward_token_pos(int32_t token_id, int32_t kv_pos, int32_t pos_t, int32_t pos_h,
                           int32_t pos_w, std::span<float> logits_out, bool compute_logits = true,
                           const std::atomic<bool>* cancel_flag = nullptr);
  Status forward_embedding(std::span<const float> embedding, int32_t kv_pos, int32_t pos_t,
                           int32_t pos_h, int32_t pos_w, std::span<float> logits_out,
                           bool compute_logits = true,
                           const std::atomic<bool>* cancel_flag = nullptr);
  Status forward_sequence(std::span<const int32_t> tokens, std::span<float> final_logits_out,
                          const std::atomic<bool>* cancel_flag = nullptr);

 private:
  friend class InferenceEngine;
  Status copy_delta_checkpoint(bool restore);
  CuDevicePtr delta_checkpoint_ = 0;
  uint64_t checkpoint_reserve_ = 0;
  bool checkpoint_valid_ = false;
  uint64_t vram_budget_ = 0;
  uint32_t prefill_batch_ = 8;
  bool full_prefill_ = false;
  MoePrefillWindow decode_window_{};
  uint64_t expert_ram_budget_ = 0;
  Status forward_wide_moe(std::span<const int32_t>, std::span<float>,
                          const std::atomic<bool>*, MoePrefillWindow);
  CudaModelRunner() = default;
  struct GpuTensor {
    CuDevicePtr ptr = 0;
    DType dtype = DType::F32;
    QuantFormat qfmt = QuantFormat::None;
    int64_t rows = 0;
    int64_t cols = 0;
    size_t bytes = 0;
    uint32_t ggml_type = 0;
    bool is_gguf_quant = false;
  };
  std::unordered_map<CuDevicePtr, size_t> runtime_bytes_;
  TwoBitBuffers projection_buffers(const GpuTensor& w, CuDevicePtr out, CuDevicePtr x) const;
  struct GpuLayer {
    bool is_delta_net = false;
    bool is_gated_attn = false;
    bool is_moe = false;
    bool has_shared_expert = false;
    GpuTensor in_ln, q_proj, k_proj, v_proj, o_proj;
    GpuTensor q_bias, k_bias, v_bias, o_bias;
    GpuTensor q_norm, k_norm;
    bool grouped = false;
    GpuTensor qkv_proj, z_proj, alpha_proj, beta_proj, ssm_out;
    GpuTensor conv1d_w, ssm_a, dt_bias, ssm_norm;
    GpuTensor post_ln, gate_proj, up_proj, down_proj;
    GpuTensor router_gate, shared_gate, shared_up, shared_down, shared_gate_scalar;
    int32_t shared_inter_size = 0;
    CuDevicePtr k_cache = 0;
    CuDevicePtr v_cache = 0;
    void* delta_graph = nullptr;
    bool delta_attempted = false;
    CuDevicePtr delta_s = 0;
    size_t delta_s_bytes = 0;
    CuDevicePtr conv_state = 0;
    size_t conv_state_bytes = 0;
  };

  Result<GpuTensor> upload_tensor(SafetensorsArchive& archive, const std::string& name, bool required,
                                  const QuantManifest* quant_manifest = nullptr);
  Result<GpuTensor> upload_gguf_tensor(const GgufFile& gguf, const std::string& name, bool required,
                                        std::span<const std::byte> half = {});
  Result<GpuTensor> upload_gguf_tensor_f32(const GgufFile& gguf, const std::string& name, bool required);
  Status init_streamer(std::vector<LayerExpertSources> sources, uint64_t vram, uint64_t ram, const GgufFile* gguf = nullptr);
  Status allocate_runtime_buffers(CudaBackend& backend, const ModelConfig& cfg, int32_t max_seq_len,
                                  uint64_t vram_budget_bytes);
  void* decode_graph_ = nullptr;
  CuDevicePtr d_decode_pos_ = 0;
  bool graph_enabled_ = true;
  DecodeStats decode_stats_;
  Status decode(int32_t pos, std::span<float> logits, const std::atomic<bool>* cancel);
  Status forward_x_device(int32_t kv_pos, int32_t pos_t, int32_t pos_h, int32_t pos_w,
                          std::span<float> logits_out, bool compute_logits,
                          const std::atomic<bool>* cancel_flag, CuDevicePtr pos = 0);
  Status forward_token_impl(int32_t token_id, int32_t pos, std::span<float> logits_out,
                            bool compute_logits, const std::atomic<bool>* cancel_flag);
  Status upload_embeddings(std::span<const float> rows);
  Status forward_token_pos_impl(int32_t token_id, int32_t kv_pos, int32_t pos_t, int32_t pos_h,
                                int32_t pos_w, std::span<float> logits_out, bool compute_logits,
                                const std::atomic<bool>* cancel_flag);
  Status forward_prefill_batch(std::span<const int32_t> tokens, int32_t base_pos,
                               std::span<float> logits_out, bool compute_logits,
                               const std::atomic<bool>* cancel_flag,
                               std::vector<std::vector<float>>* rows = nullptr,
                               VerificationStats* verification = nullptr, uint32_t cap = 0,
                               MoePrefillWindow window = {});
  void release_all();

  CudaBackend* backend_ = nullptr;
  ModelConfig cfg_{};
  bool is_qwen35_hybrid_ = false;
  bool is_moe_ = false;
  int32_t delta_kh_ = 0;
  int32_t delta_vh_ = 0;
  int32_t delta_hd_ = 0;
  int32_t delta_conv_k_ = 0;
  int32_t delta_conv_dim_ = 0;
  std::vector<double> rope_inv_freq_;
  const QuantManifest* quant_manifest_ = nullptr;
  TensorView host_embed_view_{};
  QuantFormat host_embed_qfmt_ = QuantFormat::None;
  uint32_t host_embed_ggml_type_ = 0;
  bool host_embed_is_gguf_quant_ = false;
  int32_t max_seq_len_ = 0;
  int32_t seq_len_ = 0;
  CudaKV kv_mode_ = CudaKV::F32;
  uint64_t total_vram_bytes_ = 0;
  uint64_t kv_bytes_ = 0;

  GpuTensor embed_tokens_, final_norm_, lm_head_;
  bool tied_lm_head_ = false;
  uint64_t prefill_batches_ = 0;
  Status run_moe(int32_t l, const GpuLayer& gl, uint32_t batch,
                 VerificationStats* verification = nullptr, uint32_t cap = 0,
                 MoePrefillWindow window = {});
  std::vector<GpuLayer> layers_;

  CuDevicePtr d_rope_cs_ = 0, d_mrope_cs_ = 0;
  CuDevicePtr d_x_ = 0, d_xb_ = 0, d_q_ = 0, d_k_ = 0, d_v_ = 0;
  CuDevicePtr d_attn_out_ = 0, d_proj_out_ = 0, d_gate_ = 0, d_up_ = 0, d_swi_ = 0;
  CuDevicePtr d_qkv_ = 0, d_z_ = 0, d_alpha_ = 0, d_beta_ = 0, d_q_gate_ = 0, d_attn_gate_ = 0;
  CuDevicePtr d_logits_ = 0, d_scores_ = 0;
  CuDevicePtr d_router_logits_ = 0, d_exp_out_ = 0;
  std::vector<CuDevicePtr> owned_allocs_;
  Status read_logits(std::span<float> logits);
  bool expert_prefetch_ = false;
  std::unique_ptr<CudaMoeStreamer> moe_streamer_;
  StandaloneEngramRuntime* engram_ = nullptr;
  ExpertScheduler* expert_scheduler_ = nullptr;
  std::vector<int32_t> engram_token_history_;
};

}  // namespace aether
