#include "aether/model/output_lora.hpp"

#include <cmath>
#include <cstring>
#include <numeric>

#include "aether/format/gguf.hpp"

namespace aether {

Status OutputLora::load(const std::filesystem::path& path, const ModelConfig& cfg) {
  auto file = GgufFile::open(path);
  if (!file) return file.status();
  const auto& gguf = *file.value();
  auto type = gguf.get_string("adapter.type");
  if (!type || type.value() != "lora" || !gguf.tensor_count())
    return Status::err(ErrorCode::InvalidArgument, "Expected a GGUF LoRA");
  double alpha_value = 0;
  if (gguf.find_meta("adapter.lora.alpha")) {
    auto alpha = gguf.get_double("adapter.lora.alpha");
    if (!alpha || !std::isfinite(alpha.value()) || alpha.value() < 0 || alpha.value() > 1e9)
      return Status::err(ErrorCode::InvalidArgument, "Invalid LoRA alpha");
    alpha_value = alpha.value();
  }
  auto read = [&](const GgufTensorInfo& info, std::vector<float>& dst) {
    auto view = gguf.tensor_view(info.name);
    if (!view) return view.status();
    const auto& v = view.value();
    dst.resize(v.byte_size / dtype_size(v.dtype));
    if (v.dtype == DType::F32) {
      std::memcpy(dst.data(), v.data, v.byte_size);
    } else {
      for (size_t i = 0; i < dst.size(); ++i) {
        uint16_t bits;
        std::memcpy(&bits, v.data + 2 * i, 2);
        dst[i] = v.dtype == DType::F16 ? f16_to_f32(bits) : bf16_to_f32(bits);
      }
    }
    for (float x : dst)
      if (!std::isfinite(x)) return Status::err(ErrorCode::InvalidArgument, "Nonfinite LoRA weight");
    return Status::ok();
  };
  std::vector<LoraPair> pairs;
  auto add = [&](std::string name, int layer, Projection target, int64_t in, int64_t out) {
    const auto* a = gguf.find_tensor(name + ".weight.lora_a");
    const auto* b = gguf.find_tensor(name + ".weight.lora_b");
    if (!a || !b) return Status::ok();  // Unmatched tensors fail the count check below.
    if (a->dims.size() != 2 || a->dims[0] != in || a->dims[1] <= 0 ||
        a->dims[1] > UINT32_MAX || b->dims != std::vector<int64_t>{a->dims[1], out})
      return Status::err(ErrorCode::InvalidArgument, "Invalid LoRA shape for " + name);
    auto rank = static_cast<uint32_t>(a->dims[1]);
    auto& pair = pairs.emplace_back(LoraPair{layer, target, rank,
        alpha_value ? static_cast<float>(alpha_value / rank) : 1.f, {}, {}});
    auto st = read(*a, pair.a);
    return st ? read(*b, pair.b) : st;
  };
  const int64_t h = cfg.hidden_size, f = cfg.intermediate_size;
  const int64_t q = int64_t(cfg.num_attention_heads) * cfg.head_dim;
  const int64_t kv = int64_t(cfg.num_key_value_heads) * cfg.head_dim;
  auto st = add("output", -1, Projection::Output, h, cfg.vocab_size);
  for (int l = 0; st && l < cfg.num_hidden_layers; ++l) {
    auto p = "blk." + std::to_string(l) + ".";
    st = add(p + "attn_q", l, Projection::Q, h, cfg.is_qwen35_hybrid() ? 2*q : q);
    if (st) st = add(p + "attn_k", l, Projection::K, h, kv);
    if (st) st = add(p + "attn_v", l, Projection::V, h, kv);
    if (st) st = add(p + "attn_output", l, Projection::O, q, h);
    if (st) st = add(p + "ffn_gate", l, Projection::Gate, h, f);
    if (st) st = add(p + "ffn_up", l, Projection::Up, h, f);
    if (st) st = add(p + "ffn_down", l, Projection::Down, f, h);
    if (cfg.is_qwen35_hybrid()) {
      const int64_t kh = cfg.ssm_group_count > 0 ? cfg.ssm_group_count : cfg.num_attention_heads;
      const int64_t vh = cfg.ssm_time_step_rank > 0 ? cfg.ssm_time_step_rank : kh;
      const int64_t dk = cfg.ssm_state_size > 0 ? cfg.ssm_state_size : 128;
      const int64_t inner = cfg.ssm_inner_size > 0 ? cfg.ssm_inner_size : vh * dk;
      if (st) st = add(p + "attn_qkv", l, Projection::Qkv, h, 2 * kh * dk + inner);
      if (st) st = add(p + "attn_gate", l, Projection::Z, h, inner);
      if (st) st = add(p + "ssm_alpha", l, Projection::Alpha, h, vh);
      if (st) st = add(p + "ssm_beta", l, Projection::Beta, h, vh);
      if (st) st = add(p + "ssm_out", l, Projection::SsmOut, inner, h);
    }
    if (cfg.is_moe()) {
      // Shared width is layer-specific. Registration checks it against the base tensor.
      auto shared = [&](std::string name, Projection target, bool down) {
        const auto* t = gguf.find_tensor(p + name + (down ? ".weight.lora_a" : ".weight.lora_b"));
        if (!t || t->dims.size() != 2) return Status::ok();
        return add(p + name, l, target, down ? t->dims[0] : h, down ? h : t->dims[1]);
      };
      if (st) st = shared("ffn_gate_shexp", Projection::SharedGate, false);
      if (st) st = shared("ffn_up_shexp", Projection::SharedUp, false);
      if (st) st = shared("ffn_down_shexp", Projection::SharedDown, true);
      if (st) st = add(p + "ffn_gate_inp_shexp", l, Projection::SharedScalar, h, 1);
    }
  }
  if (!st) return st;
  if (pairs.size() * 2 != gguf.tensor_count())
    return Status::err(ErrorCode::InvalidArgument, "Unknown or incomplete LoRA target");
  pairs_ = std::move(pairs);
  return Status::ok();
}

void OutputLora::apply(std::span<const float> x, std::span<float> out,
                       int layer, Projection target) const {
  if (!scale) return;
  for (const auto& p : pairs_) {
    if (p.layer != layer || p.target != target) continue;
    std::vector<float> low(p.rank);
    for (size_t i = 0; i < p.rank; ++i)
      low[i] = std::inner_product(x.begin(), x.end(), p.a.data() + i * x.size(), 0.f);
    for (size_t i = 0; i < out.size(); ++i)
      out[i] += scale * p.multiplier *
          std::inner_product(low.begin(), low.end(), p.b.data() + i * p.rank, 0.f);
  }
}

}  // namespace aether
