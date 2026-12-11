#include "aether/model/config.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

#include "aether/format/json.hpp"

namespace aether {

Status ModelConfig::validate() const {
  if (vocab_size <= 0 || hidden_size <= 0 || intermediate_size <= 0 ||
      num_hidden_layers <= 0 || num_attention_heads <= 0 || num_key_value_heads <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "ModelConfig dimensions must be positive");
  }
  if (num_attention_heads % num_key_value_heads != 0) {
    return Status::err(ErrorCode::InvalidArgument,
                       "num_attention_heads must be divisible by num_key_value_heads");
  }
  if (head_dim <= 0 || (head_dim % 2) != 0) {
    return Status::err(ErrorCode::InvalidArgument, "head_dim must be positive and even");
  }
  if (rms_norm_eps <= 0.0 || rope_theta <= 0.0) {
    return Status::err(ErrorCode::InvalidArgument, "rms_norm_eps and rope_theta must be positive");
  }
  return Status::ok();
}

bool ModelConfig::is_eos(int32_t token_id) const {
  return std::find(eos_token_ids.begin(), eos_token_ids.end(), token_id) != eos_token_ids.end();
}

Result<ModelConfig> ModelConfig::load_from_json_str(std::string_view json_text) {
  auto parsed = parse_json(json_text);
  if (!parsed) return parsed.status();
  if (!parsed.value().is_object()) {
    return Status::err(ErrorCode::ParseError, "config.json root must be an object");
  }
  const JsonValue& root = parsed.value();
  ModelConfig cfg;

  if (const auto* v = root.get("model_type"); v && v->is_string()) {
    cfg.model_type = v->as_string();
  }
  if (const auto* v = root.get("architectures"); v && v->is_array()) {
    for (const auto& item : v->as_array()) {
      if (item.is_string()) cfg.architectures.push_back(item.as_string());
    }
  }
  if (const auto* v = root.get("vocab_size"); v && v->is_int()) {
    cfg.vocab_size = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("hidden_size"); v && v->is_int()) {
    cfg.hidden_size = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("intermediate_size"); v && v->is_int()) {
    cfg.intermediate_size = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("num_hidden_layers"); v && v->is_int()) {
    cfg.num_hidden_layers = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("num_attention_heads"); v && v->is_int()) {
    cfg.num_attention_heads = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("num_key_value_heads"); v && v->is_int()) {
    cfg.num_key_value_heads = static_cast<int32_t>(v->as_int());
  } else {
    cfg.num_key_value_heads = cfg.num_attention_heads;
  }
  if (const auto* v = root.get("head_dim"); v && v->is_int()) {
    cfg.head_dim = static_cast<int32_t>(v->as_int());
  } else if (cfg.num_attention_heads > 0) {
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  }
  if (const auto* v = root.get("rms_norm_eps"); v && v->is_number()) {
    cfg.rms_norm_eps = v->as_double();
  }
  if (const auto* v = root.get("rope_theta"); v && v->is_number()) {
    cfg.rope_theta = v->as_double();
  } else if (const auto* rs = root.get("rope_parameters"); rs && rs->is_object()) {
    if (const auto* rt = rs->get("rope_theta"); rt && rt->is_number()) {
      cfg.rope_theta = rt->as_double();
    }
  }
  if (const auto* v = root.get("max_position_embeddings"); v && v->is_int()) {
    cfg.max_position_embeddings = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("tie_word_embeddings"); v && v->is_bool()) {
    cfg.tie_word_embeddings = v->as_bool();
  }
  if (const auto* v = root.get("attention_bias"); v && v->is_bool()) {
    cfg.attention_bias = v->as_bool();
  }
  if (const auto* v = root.get("bos_token_id"); v && v->is_int()) {
    cfg.bos_token_id = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("eos_token_id")) {
    if (v->is_int()) {
      cfg.eos_token_ids.push_back(static_cast<int32_t>(v->as_int()));
    } else if (v->is_array()) {
      for (const auto& item : v->as_array()) {
        if (item.is_int()) cfg.eos_token_ids.push_back(static_cast<int32_t>(item.as_int()));
      }
    }
  }

  Status st = cfg.validate();
  if (!st) return st;
  return cfg;
}

Result<ModelConfig> ModelConfig::load_from_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status::err(ErrorCode::IoError, "Failed to open config.json: " + path.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return load_from_json_str(ss.str());
}

}  // namespace aether
