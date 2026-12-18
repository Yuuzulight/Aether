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
  if (rope_dim < 0 || (rope_dim > 0 && (rope_dim > head_dim || (rope_dim % 2) != 0))) {
    return Status::err(ErrorCode::InvalidArgument, "rope_dim must be 0 or even <= head_dim");
  }
  if (rms_norm_eps <= 0.0 || rope_theta <= 0.0 || rope_scaling_factor <= 0.0) {
    return Status::err(ErrorCode::InvalidArgument,
                       "rms_norm_eps, rope_theta, and rope_scaling_factor must be positive");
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
  } else if (const auto* rp = root.get("rope_parameters"); rp && rp->is_object()) {
    if (const auto* rt = rp->get("rope_theta"); rt && rt->is_number()) {
      cfg.rope_theta = rt->as_double();
    }
  }
  const JsonValue* rs = root.get("rope_scaling");
  if (!rs || !rs->is_object()) {
    rs = root.get("rope_parameters");
  }
  if (rs && rs->is_object()) {
    if (const auto* t = rs->get("rope_type"); t && t->is_string()) {
      cfg.rope_scaling_type = t->as_string();
    } else if (const auto* t2 = rs->get("type"); t2 && t2->is_string()) {
      cfg.rope_scaling_type = t2->as_string();
    }
    if (const auto* f = rs->get("factor"); f && f->is_number()) {
      cfg.rope_scaling_factor = f->as_double();
    }
    if (const auto* o = rs->get("original_max_position_embeddings"); o && o->is_number()) {
      cfg.rope_original_max_pos = static_cast<int32_t>(o->as_int());
    }
    if (const auto* bf = rs->get("beta_fast"); bf && bf->is_number()) {
      cfg.yarn_beta_fast = bf->as_double();
    }
    if (const auto* bs = rs->get("beta_slow"); bs && bs->is_number()) {
      cfg.yarn_beta_slow = bs->as_double();
    }
    if (const auto* af = rs->get("attention_factor"); af && af->is_number()) {
      cfg.rope_attention_factor = af->as_double();
    }
    if (const auto* ms = rs->get("mscale"); ms && ms->is_number()) {
      cfg.yarn_mscale = ms->as_double();
    }
    if (const auto* mad = rs->get("mscale_all_dim"); mad && mad->is_number()) {
      cfg.yarn_mscale_all_dim = mad->as_double();
    }
    if (const auto* tr = rs->get("truncate"); tr && tr->is_bool()) {
      cfg.yarn_truncate = tr->as_bool();
    }
    if (const auto* lff = rs->get("low_freq_factor"); lff && lff->is_number()) {
      cfg.llama3_low_freq_factor = lff->as_double();
    }
    if (const auto* hff = rs->get("high_freq_factor"); hff && hff->is_number()) {
      cfg.llama3_high_freq_factor = hff->as_double();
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
    if (r.value() <= 0 || r.value() > INT32_MAX)
      return Status::err(ErrorCode::BoundsError, "Invalid GGUF dimension: " + suffix);
    dst = static_cast<int32_t>(r.value());
    return Status::ok();
  };
  Status st = req_i("block_count", cfg.num_hidden_layers);
  if (st) st = req_i("embedding_length", cfg.hidden_size);
  if (auto count = gguf.get_int(arch + ".expert_count"); count && count.value() > 1) {
    if (count.value() > INT32_MAX)
      return Status::err(ErrorCode::BoundsError, "GGUF expert count overflow");
    cfg.num_local_experts = static_cast<int32_t>(count.value());
    if (st) st = req_i("expert_used_count", cfg.num_experts_per_tok);
    if (st && gguf.find_meta(arch + ".expert_feed_forward_length"))
      st = req_i("expert_feed_forward_length", cfg.moe_intermediate_size);
    if (cfg.num_experts_per_tok <= 0 || cfg.num_experts_per_tok > cfg.num_local_experts)
      return Status::err(ErrorCode::InvalidArgument, "Invalid GGUF expert count");
  }
  if (cfg.moe_intermediate_size > 0 && !gguf.get_int(arch + ".feed_forward_length"))
    cfg.intermediate_size = cfg.moe_intermediate_size;
  else if (st) st = req_i("feed_forward_length", cfg.intermediate_size);
  if (st) st = req_i("attention.head_count", cfg.num_attention_heads);
  if (!st) return st;

  if (size_t(cfg.num_hidden_layers) > gguf.tensor_count())
    return Status::err(ErrorCode::BoundsError, "GGUF layer count exceeds tensor count");
  if (auto nextn = gguf.get_int(arch + ".nextn_predict_layers");
      nextn && nextn.value() > 0 && nextn.value() < cfg.num_hidden_layers) {
    cfg.num_hidden_layers -= static_cast<int32_t>(nextn.value());
  }
  while (cfg.num_hidden_layers > 1 &&
         gguf.find_tensor("blk." + std::to_string(cfg.num_hidden_layers - 1) + ".attn_norm.weight") ==
             nullptr) {
    --cfg.num_hidden_layers;
  }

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
  if (auto rst = gguf.get_string(arch + ".rope.scaling.type"); rst) {
    cfg.rope_scaling_type = rst.value();
  }
  if (auto rsf = gguf.get_double(arch + ".rope.scaling.factor"); rsf) {
    cfg.rope_scaling_factor = rsf.value();
  }
  if (auto rso = gguf.get_int(arch + ".rope.scaling.original_context_length"); rso) {
    cfg.rope_original_max_pos = static_cast<int32_t>(rso.value());
  }
  if (auto rsa = gguf.get_double(arch + ".rope.scaling.attn_factor"); rsa) {
    cfg.rope_attention_factor = rsa.value();
  }
  if (auto rbf = gguf.get_double(arch + ".rope.scaling.yarn_beta_fast"); rbf) {
    cfg.yarn_beta_fast = rbf.value();
  } else if (auto rbf2 = gguf.get_double(arch + ".rope.scaling.beta_fast"); rbf2) {
    cfg.yarn_beta_fast = rbf2.value();
  }
  if (auto rbs = gguf.get_double(arch + ".rope.scaling.yarn_beta_slow"); rbs) {
    cfg.yarn_beta_slow = rbs.value();
  } else if (auto rbs2 = gguf.get_double(arch + ".rope.scaling.beta_slow"); rbs2) {
    cfg.yarn_beta_slow = rbs2.value();
  }
  if (gguf.find_tensor("rope_freqs.weight") != nullptr) {
    auto rf_res = gguf.tensor_view("rope_freqs.weight");
    if (!rf_res) return rf_res.status();
    auto n_res = rf_res.value().numel();
    if (!n_res) return n_res.status();
    cfg.rope_freq_factors.resize(static_cast<size_t>(n_res.value()));
    for (uint64_t i = 0; i < n_res.value(); ++i) {
      auto v_res = rf_res.value().at_f32(static_cast<size_t>(i));
      if (!v_res) return v_res.status();
      cfg.rope_freq_factors[static_cast<size_t>(i)] = static_cast<double>(v_res.value());
    }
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

  if (auto rd = gguf.get_int(arch + ".rope.dimension_count"); rd && rd.value() > 0) {
    cfg.rope_dim = static_cast<int32_t>(rd.value());
  }
  if (auto secs = gguf.get_int_array(arch + ".rope.dimension_sections"); secs && !secs.value().empty()) {
    for (size_t i = 0; i < std::min<size_t>(3, secs.value().size()); ++i) {
      cfg.mrope_section.push_back(static_cast<int32_t>(secs.value()[i]));
    }
  }
  if (auto fai = gguf.get_int(arch + ".full_attention_interval"); fai && fai.value() > 0) {
    cfg.full_attention_interval = static_cast<int32_t>(fai.value());
  }
  if (auto ck = gguf.get_int(arch + ".ssm.conv_kernel"); ck && ck.value() > 0) {
    cfg.ssm_conv_kernel = static_cast<int32_t>(ck.value());
  }
  if (auto ss = gguf.get_int(arch + ".ssm.state_size"); ss && ss.value() > 0) {
    cfg.ssm_state_size = static_cast<int32_t>(ss.value());
  }
  if (auto gc = gguf.get_int(arch + ".ssm.group_count"); gc && gc.value() > 0) {
    cfg.ssm_group_count = static_cast<int32_t>(gc.value());
  }
  if (auto tr = gguf.get_int(arch + ".ssm.time_step_rank"); tr && tr.value() > 0) {
    cfg.ssm_time_step_rank = static_cast<int32_t>(tr.value());
  }
  if (auto isz = gguf.get_int(arch + ".ssm.inner_size"); isz && isz.value() > 0) {
    cfg.ssm_inner_size = static_cast<int32_t>(isz.value());
  }

  st = cfg.validate();
  if (!st) return st;
  return cfg;
}

}  // namespace aether
