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
  bool tie_word_embeddings = false;
  bool attention_bias = false;
  int32_t bos_token_id = -1;
  std::vector<int32_t> eos_token_ids;
  int32_t num_local_experts = 0;
  int32_t num_experts_per_tok = 0;
  int32_t moe_intermediate_size = 0;

  bool is_moe() const { return num_local_experts > 1; }
  Status validate() const;
  bool is_eos(int32_t token_id) const;

  static Result<ModelConfig> load_from_json_str(std::string_view json_text);
  static Result<ModelConfig> load_from_file(const std::filesystem::path& path);
  static Result<ModelConfig> load_from_gguf(const GgufFile& gguf);
};

}  // namespace aether
