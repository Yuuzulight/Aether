#pragma once
#include "aether/model/output_lora.hpp"

#include <cstdint>
#include <span>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"
#include "aether/core/tensor.hpp"
#include "aether/scheduler/expert_scheduler.hpp"

namespace aether {

struct MoeConfig {
  int32_t num_routed_experts = 0;
  int32_t num_experts_per_tok = 8;
  int32_t moe_intermediate_size = 512;
  bool has_shared_expert = false;
  int32_t shared_intermediate_size = 512;
  bool norm_topk_prob = true;
};

struct RoutedExpert {
  int32_t expert_id = 0;
  float weight = 0.0f;
};

struct ExpertWeights {
  TensorView gate_proj;
  TensorView up_proj;
  TensorView down_proj;
};

struct MoeLayerWeights {
  TensorView router_gate;  // [num_routed_experts, hidden_size]
  std::vector<ExpertWeights> experts;
  // Optional shared expert (always active) + optional gate scalar projection [1, hidden_size]
  ExpertWeights shared_expert;
  bool has_shared_expert = false;
  TensorView shared_expert_gate;
  bool has_shared_expert_gate = false;
};

class MoeRouter {
 public:
  static Result<std::vector<RoutedExpert>> route(Backend& backend, const TensorView& router_gate,
                                                 std::span<const float> x, int32_t top_k,
                                                 bool norm_topk_prob);
};

class MoeLayer {
 public:
  static Status forward(Backend& backend, int32_t layer_index, const MoeConfig& cfg,
                        const MoeLayerWeights& weights, std::span<const float> x,
                        std::span<float> out, ExpertScheduler* scheduler = nullptr,
                        std::span<const OutputLora> adapters = {});
};

}  // namespace aether
