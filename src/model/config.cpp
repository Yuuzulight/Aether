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

  if (const auto* v = root.get("num_local_experts"); v && v->is_int()) {
    cfg.num_local_experts = static_cast<int32_t>(v->as_int());
  } else if (const auto* v2 = root.get("num_experts"); v2 && v2->is_int()) {
    cfg.num_local_experts = static_cast<int32_t>(v2->as_int());
  }
  if (const auto* v = root.get("num_experts_per_tok"); v && v->is_int()) {
    cfg.num_experts_per_tok = static_cast<int32_t>(v->as_int());
  }
  if (const auto* v = root.get("moe_intermediate_size"); v && v->is_int()) {
    cfg.moe_intermediate_size = static_cast<int32_t>(v->as_int());
  }
  if (cfg.intermediate_size <= 0 && cfg.moe_intermediate_size > 0) {
    cfg.intermediate_size = cfg.moe_intermediate_size;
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

Result<ModelConfig> ModelConfig::load_from_gguf(const GgufFile& gguf) {
  auto arch_res = gguf.get_string("general.architecture");
  if (!arch_res) return arch_res.status();
  const std::string& arch = arch_res.value();

  ModelConfig cfg;
  cfg.model_type = arch;
  cfg.architectures.push_back(arch);

  auto req_i = [&](const std::string& suffix, int32_t& dst) -> Status {
    auto r = gguf.get_int(arch + "." + suffix);
    if (!r) return r.status();
    dst = static_cast<int32_t>(r.value());
    return Status::ok();
  };
  Status st = req_i("block_count", cfg.num_hidden_layers);
  if (st) st = req_i("embedding_length", cfg.hidden_size);
  if (st) st = req_i("feed_forward_length", cfg.intermediate_size);
  if (st) st = req_i("attention.head_count", cfg.num_attention_heads);
  if (!st) return st;

  if (auto kvh = gguf.get_int(arch + ".attention.head_count_kv"); kvh) {
    cfg.num_key_value_heads = static_cast<int32_t>(kvh.value());
  } else {
    cfg.num_key_value_heads = cfg.num_attention_heads;
  }
  if (auto hd = gguf.get_int(arch + ".attention.key_length"); hd) {
    cfg.head_dim = static_cast<int32_t>(hd.value());
  } else if (cfg.num_attention_heads > 0) {
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  }
  if (auto eps = gguf.get_double(arch + ".attention.layer_norm_rms_epsilon"); eps) {
    cfg.rms_norm_eps = eps.value();
  }
  if (auto rt = gguf.get_double(arch + ".rope.freq_base"); rt) {
    cfg.rope_theta = rt.value();
  }
  if (auto ctx = gguf.get_int(arch + ".context_length"); ctx) {
    cfg.max_position_embeddings = static_cast<int32_t>(ctx.value());
  }
  if (auto vc = gguf.get_int(arch + ".vocab_size"); vc) {
    cfg.vocab_size = static_cast<int32_t>(vc.value());
  } else if (auto toks = gguf.get_string_array("tokenizer.ggml.tokens");
             toks && !toks.value().empty()) {
    cfg.vocab_size = static_cast<int32_t>(toks.value().size());
  } else if (const auto* emb = gguf.find_tensor("token_embd.weight"); emb && emb->dims.size() == 2) {
    cfg.vocab_size = static_cast<int32_t>(emb->dims[1]);
  }
  if (auto bos = gguf.get_int("tokenizer.ggml.bos_token_id"); bos) {
    cfg.bos_token_id = static_cast<int32_t>(bos.value());
  }
  if (auto eos = gguf.get_int("tokenizer.ggml.eos_token_id"); eos) {
    cfg.eos_token_ids.push_back(static_cast<int32_t>(eos.value()));
  }
  if (auto eot = gguf.get_int("tokenizer.ggml.eot_token_id"); eot) {
    cfg.eos_token_ids.push_back(static_cast<int32_t>(eot.value()));
  }
  cfg.tie_word_embeddings = (gguf.find_tensor("output.weight") == nullptr);
  cfg.attention_bias = (gguf.find_tensor("blk.0.attn_q.bias") != nullptr);

  st = cfg.validate();
  if (!st) return st;
  return cfg;
}

}  // namespace aether
