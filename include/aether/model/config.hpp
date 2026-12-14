#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/format/gguf.hpp"

namespace aether {

struct ModelConfig {
  std::string model_type;
  std::vector<std::string> architectures;
  int32_t vocab_size = 0;
  int32_t hidden_size = 0;
  int32_t intermediate_size = 0;
  int32_t num_hidden_layers = 0;
  int32_t num_attention_heads = 0;
  int32_t num_key_value_heads = 0;
  int32_t head_dim = 0;
  double rms_norm_eps = 1e-6;
  double rope_theta = 10000.0;
  int32_t max_position_embeddings = 2048;

  // RoPE scaling configuration (HF rope_scaling/rope_parameters & GGUF .rope.scaling.*)
  std::string rope_scaling_type;
  double rope_scaling_factor = 1.0;
  int32_t rope_original_max_pos = 0;
  double yarn_beta_fast = 32.0;
  double yarn_beta_slow = 1.0;
  double rope_attention_factor = 0.0;
  double yarn_mscale = 0.0;
  double yarn_mscale_all_dim = 0.0;
  bool yarn_truncate = true;
  double llama3_low_freq_factor = 1.0;
  double llama3_high_freq_factor = 4.0;
  std::vector<double> rope_freq_factors;
  bool tie_word_embeddings = false;
  bool attention_bias = false;
  int32_t bos_token_id = -1;
  std::vector<int32_t> eos_token_ids;
  int32_t num_local_experts = 0;
  int32_t num_experts_per_tok = 0;
  int32_t moe_intermediate_size = 0;

  // Hybrid / partial-RoPE / M-RoPE / Gated DeltaNet metadata (e.g. qwen35)
  int32_t rope_dim = 0;  // 0 = full head_dim
  std::vector<int32_t> mrope_section;
  int32_t full_attention_interval = 0;
  int32_t ssm_conv_kernel = 0;
  int32_t ssm_state_size = 0;
  int32_t ssm_group_count = 0;
  int32_t ssm_time_step_rank = 0;
  int32_t ssm_inner_size = 0;

  bool is_moe() const { return num_local_experts > 1; }
  bool is_qwen35_hybrid() const {
    return model_type == "qwen35" || (ssm_state_size > 0 && full_attention_interval > 0);
  }
  Status validate() const;
  bool is_eos(int32_t token_id) const;

  static Result<ModelConfig> load_from_json_str(std::string_view json_text);
  static Result<ModelConfig> load_from_file(const std::filesystem::path& path);
  static Result<ModelConfig> load_from_gguf(const GgufFile& gguf);
};

}  // namespace aether
