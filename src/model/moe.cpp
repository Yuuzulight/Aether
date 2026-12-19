#include "aether/model/moe.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace aether {

Result<std::vector<RoutedExpert>> MoeRouter::route(Backend& backend, const TensorView& router_gate,
                                                   std::span<const float> x, int32_t top_k,
                                                   bool norm_topk_prob) {
  if (router_gate.shape.size() != 2 || top_k <= 0) {
    return Status::err(ErrorCode::InvalidArgument, "Invalid MoeRouter gate or top_k");
  }
  const int32_t num_experts = static_cast<int32_t>(router_gate.shape[0]);
  if (top_k > num_experts) {
    return Status::err(ErrorCode::InvalidArgument, "top_k exceeds num_routed_experts");
  }

  std::vector<float> logits(static_cast<size_t>(num_experts), 0.0f);
  Status st = backend.matvec(logits, router_gate, x);
  if (!st) return st;

  const float max_l = *std::max_element(logits.begin(), logits.end());
  double sum_exp = 0.0;
  std::vector<float> probs(static_cast<size_t>(num_experts));
  for (int32_t i = 0; i < num_experts; ++i) {
    const float p = std::exp(logits[static_cast<size_t>(i)] - max_l);
    probs[static_cast<size_t>(i)] = p;
    sum_exp += static_cast<double>(p);
  }
  const float inv_sum = static_cast<float>(1.0 / sum_exp);
  for (float& p : probs) p *= inv_sum;

  std::vector<int32_t> indices(static_cast<size_t>(num_experts));
  std::iota(indices.begin(), indices.end(), 0);
  std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                    [&](int32_t a, int32_t b) {
                      const float pa = probs[static_cast<size_t>(a)];
                      const float pb = probs[static_cast<size_t>(b)];
                      return pa != pb ? (pa > pb) : (a < b);
                    });

  std::vector<RoutedExpert> chosen;
  chosen.reserve(static_cast<size_t>(top_k));
  double top_sum = 0.0;
  for (int32_t i = 0; i < top_k; ++i) {
    const int32_t id = indices[static_cast<size_t>(i)];
    const float w = probs[static_cast<size_t>(id)];
    chosen.push_back({id, w});
    top_sum += static_cast<double>(w);
  }

  if (norm_topk_prob && top_sum > 0.0) {
    const float inv_top = static_cast<float>(1.0 / top_sum);
    for (auto& e : chosen) e.weight *= inv_top;
  }

  return chosen;
}

Status MoeLayer::forward(Backend& backend, int32_t layer_index, const MoeConfig& cfg,
                         const MoeLayerWeights& weights, std::span<const float> x,
                         std::span<float> out, ExpertScheduler* scheduler,
                         std::span<const OutputLora> adapters) {
  if (out.size() != x.size()) {
    return Status::err(ErrorCode::BoundsError, "MoeLayer input/output hidden_size mismatch");
  }
  auto routed_res = MoeRouter::route(backend, weights.router_gate, x,
                                     cfg.num_experts_per_tok, cfg.norm_topk_prob);
  if (!routed_res) return routed_res.status();
  const auto& routed = routed_res.value();

  if (scheduler) {
    std::vector<ExpertAccessRecord> recs;
    recs.reserve(routed.size());
    for (const auto& r : routed) {
      recs.push_back({layer_index, r.expert_id, r.weight});
    }
    Status obs = scheduler->observe_routing(recs);
    if (!obs) return obs;
  }

  std::fill(out.begin(), out.end(), 0.0f);
  std::vector<float> gate(static_cast<size_t>(cfg.moe_intermediate_size));
  std::vector<float> up(static_cast<size_t>(cfg.moe_intermediate_size));
  std::vector<float> swi(static_cast<size_t>(cfg.moe_intermediate_size));
  std::vector<float> exp_out(out.size());

  for (const auto& r : routed) {
    if (r.expert_id < 0 || static_cast<size_t>(r.expert_id) >= weights.experts.size()) {
      return Status::err(ErrorCode::BoundsError, "Routed expert_id out of bounds");
    }
    const auto& ew = weights.experts[static_cast<size_t>(r.expert_id)];
    Status st = backend.matvec(gate, ew.gate_proj, x);
    if (st) st = backend.matvec(up, ew.up_proj, x);
    if (st) st = backend.swiglu(swi, gate, up);
    if (st) st = backend.matvec(exp_out, ew.down_proj, swi);
    if (!st) return st;

    for (size_t i = 0; i < out.size(); ++i) {
      out[i] += r.weight * exp_out[i];
    }
  }

  if (weights.has_shared_expert) {
    const size_t s_inter = static_cast<size_t>(weights.shared_expert.gate_proj.shape[0]);
    std::vector<float> sg(s_inter), su(s_inter), ss(s_inter), so(out.size());
    Status st = backend.matvec(sg, weights.shared_expert.gate_proj, x);
    if (st) for (const auto& a : adapters) a.apply(x, sg, layer_index, Projection::SharedGate);
    if (st) st = backend.matvec(su, weights.shared_expert.up_proj, x);
    if (st) for (const auto& a : adapters) a.apply(x, su, layer_index, Projection::SharedUp);
    if (st) st = backend.swiglu(ss, sg, su);
    if (st) st = backend.matvec(so, weights.shared_expert.down_proj, ss);
    if (st) for (const auto& a : adapters) a.apply(ss, so, layer_index, Projection::SharedDown);
    if (!st) return st;

    float scale = 1.0f;
    if (weights.has_shared_expert_gate) {
      float gate_val[1] = {0.0f};
      st = backend.matvec(gate_val, weights.shared_expert_gate, x);
      if (st) for (const auto& a : adapters) a.apply(x, gate_val, layer_index, Projection::SharedScalar);
      if (!st) return st;
      scale = 1.0f / (1.0f + std::exp(-gate_val[0]));
    }
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] += scale * so[i];
    }
  }

  return Status::ok();
}

}  // namespace aether
