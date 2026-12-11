#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/model/hybrid_model.hpp"
#include "aether/model/speculative.hpp"

namespace {

aether::Tensor make_tensor(std::vector<int64_t> shape, float scale, float offset = 0.01f) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  std::vector<float> vals(static_cast<size_t>(n));
  for (size_t i = 0; i < vals.size(); ++i) {
    vals[i] = scale * std::sin(static_cast<float>(i + 1) * 0.37f) + offset;
  }
  return aether::Tensor::from_f32(std::move(shape), vals).value();
}

TEST(MoeHybridTest, Qwen4SpecMatchesVerified3To1Pattern) {
  const auto spec = aether::HybridModelConfig::qwen4_35b_a3b_spec();
  EXPECT_EQ(spec.base.num_hidden_layers, 40);
  EXPECT_EQ(spec.moe.num_routed_experts, 256);
  EXPECT_EQ(spec.moe.num_experts_per_tok, 8);
  int delta_cnt = 0, qsa_cnt = 0;
  for (const auto& l : spec.layers) {
    if (l.attn_kind == aether::LayerAttentionKind::GatedDeltaNet) ++delta_cnt;
    else if (l.attn_kind == aether::LayerAttentionKind::QwenSparseAttention) ++qsa_cnt;
  }
  EXPECT_EQ(delta_cnt, 30);
  EXPECT_EQ(qsa_cnt, 10);
}

TEST(MoeHybridTest, MiniQwen4Hybrid3To1WithMoeAndPleRunsCleanly) {
  aether::CpuBackend cpu(2);
  aether::HybridModelConfig cfg;
  cfg.base.vocab_size = 16;
  cfg.base.hidden_size = 8;
  cfg.base.intermediate_size = 16;
  cfg.base.num_hidden_layers = 4;
  cfg.base.num_attention_heads = 2;
  cfg.base.num_key_value_heads = 1;
  cfg.base.head_dim = 4;
  cfg.moe.num_routed_experts = 4;
  cfg.moe.num_experts_per_tok = 2;
  cfg.moe.moe_intermediate_size = 8;
  cfg.moe.has_shared_expert = true;
  cfg.moe.shared_intermediate_size = 8;
  cfg.delta_num_heads = 2;
  cfg.delta_key_dim = 4;
  cfg.delta_val_dim = 4;
  cfg.qsa_index_dim = 4;
  cfg.qsa_top_k_tokens = 2;
  cfg.qsa_local_window = 2;
  cfg.ple_dim = 4;

  // Keep owning Tensors alive for the model's TensorViews
  std::vector<aether::Tensor> owned;
  auto keep = [&](aether::Tensor t) -> aether::TensorView {
    owned.push_back(std::move(t));
    return owned.back().as_view();
  };

  auto emb = keep(make_tensor({16, 8}, 0.4f));
  auto fnorm = keep(make_tensor({8}, 0.0f, 1.0f));
  auto head = keep(make_tensor({16, 8}, 0.2f));

  std::vector<aether::HybridLayerWeights> layers(4);
  for (int l = 0; l < 4; ++l) {
    const bool is_qsa = (l == 3);
    cfg.layers.push_back({
        is_qsa ? aether::LayerAttentionKind::QwenSparseAttention : aether::LayerAttentionKind::GatedDeltaNet,
        aether::LayerFfnKind::RoutedMoe,
        true,
    });
    auto& lw = layers[static_cast<size_t>(l)];
    lw.input_layernorm = keep(make_tensor({8}, 0.0f, 1.0f));
    lw.post_attention_layernorm = keep(make_tensor({8}, 0.0f, 1.0f));
    lw.attn_kind = cfg.layers.back().attn_kind;
    lw.ffn_kind = aether::LayerFfnKind::RoutedMoe;

    if (is_qsa) {
      lw.qsa.q_proj = keep(make_tensor({8, 8}, 0.2f));
      lw.qsa.k_proj = keep(make_tensor({4, 8}, 0.2f));
      lw.qsa.v_proj = keep(make_tensor({4, 8}, 0.2f));
      lw.qsa.o_proj = keep(make_tensor({8, 8}, 0.2f));
      lw.qsa.idx_q_proj = keep(make_tensor({4, 8}, 0.2f));
      lw.qsa.idx_k_proj = keep(make_tensor({4, 8}, 0.2f));
    } else {
      lw.delta_net.q_proj = keep(make_tensor({8, 8}, 0.2f));
      lw.delta_net.k_proj = keep(make_tensor({8, 8}, 0.2f));
      lw.delta_net.v_proj = keep(make_tensor({8, 8}, 0.2f));
      lw.delta_net.a_proj = keep(make_tensor({2, 8}, 0.2f));
      lw.delta_net.b_proj = keep(make_tensor({2, 8}, 0.2f));
      lw.delta_net.g_proj = keep(make_tensor({8, 8}, 0.2f));
      lw.delta_net.out_norm = keep(make_tensor({4}, 0.0f, 1.0f));
      lw.delta_net.o_proj = keep(make_tensor({8, 8}, 0.2f));
    }

    lw.moe_ffn.router_gate = keep(make_tensor({4, 8}, 0.3f));
    for (int e = 0; e < 4; ++e) {
      lw.moe_ffn.experts.push_back({
          keep(make_tensor({8, 8}, 0.15f)),
          keep(make_tensor({8, 8}, 0.15f)),
          keep(make_tensor({8, 8}, 0.15f)),
      });
    }
    lw.moe_ffn.has_shared_expert = true;
    lw.moe_ffn.shared_expert = {
        keep(make_tensor({8, 8}, 0.1f)),
        keep(make_tensor({8, 8}, 0.1f)),
        keep(make_tensor({8, 8}, 0.1f)),
    };
    lw.ple = aether::PerLayerEmbeddingWeights{
        keep(make_tensor({16, 4}, 0.1f)),
        keep(make_tensor({8, 4}, 0.1f)),
    };
  }

  aether::HybridTransformerModel model(cfg, emb, fnorm, head, std::move(layers));
  auto state_res = model.create_state(16);
  ASSERT_TRUE(state_res.is_ok());
  auto state = std::move(state_res.value());

  std::vector<float> logits(16, 0.0f);
  for (int pos = 0; pos < 6; ++pos) {
    ASSERT_TRUE(model.forward_token(cpu, (pos * 3 + 1) % 16, pos, state, logits).is_ok());
    for (float v : logits) EXPECT_TRUE(std::isfinite(v));
  }
  EXPECT_EQ(state.seq_len(), 6);
}

TEST(MoeHybridTest, SpeculativeGreedyIsLossless) {
  aether::NgramDrafter drafter(2, 3, 2);
  const std::vector<int32_t> history = {1, 2, 3, 4, 5, 2, 3};
  const auto draft = drafter.draft(history);
  ASSERT_EQ(draft, (std::vector<int32_t>{4, 5}));

  // Draft hits token 0 (id=4), misses token 1 (target wants 9 instead of 5)
  std::vector<std::vector<float>> target_logits = {
      {0, 0, 0, 0, 10.0f, 0, 0, 0, 0, 0},  // argmax = 4 (hit)
      {0, 0, 0, 0, 0, 1.0f, 0, 0, 0, 9.0f}, // argmax = 9 (miss)
      {1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0},
  };
  auto ver = aether::SpeculativeVerifier::verify_greedy(draft, target_logits);
  EXPECT_EQ(ver.draft_hits, 1u);
  EXPECT_EQ(ver.accepted_tokens, (std::vector<int32_t>{4, 9}));
}

}  // namespace
