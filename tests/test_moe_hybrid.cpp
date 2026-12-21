#include "lora_cache.hpp"
#include <iostream>
#include <cstdlib>
#include "test_utils.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/backend/cuda_backend.hpp"
#include "aether/core/dtype.hpp"
#include "aether/format/gguf.hpp"
#include "aether/model/hybrid_model.hpp"
#include "aether/model/rope.hpp"
#include "aether/model/speculative.hpp"
#include "aether/runtime/engine.hpp"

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

TEST(Qwen35HybridTest, MRopeAndPartialRopeMath) {
  aether::ModelConfig cfg;
  cfg.model_type = "qwen35";
  cfg.hidden_size = 16;
  cfg.intermediate_size = 32;
  cfg.vocab_size = 16;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 16;
  cfg.rope_dim = 8;
  cfg.mrope_section = {2, 1, 1};
  cfg.rope_theta = 10000.0;
  ASSERT_TRUE(cfg.validate().is_ok());

  EXPECT_EQ(aether::effective_rope_dim(cfg), 8);
  const auto inv = aether::compute_rope_inv_freq(cfg);
  ASSERT_EQ(inv.size(), 4u);

  const auto tbl = aether::build_rope_cos_sin_table(cfg, 6);
  std::vector<float> row(8);
  aether::build_mrope_cos_sin_row(cfg, inv, 3, 3, 3, row);
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(row[i], tbl[3 * 8 + i], 1e-6f);
  }

  std::vector<float> row_hw(8);
  aether::build_mrope_cos_sin_row(cfg, inv, 1, 4, 2, row_hw);
  EXPECT_NEAR(row_hw[0], std::cos(1.0 * inv[0]), 1e-6f);  // T (idx 0)
  EXPECT_NEAR(row_hw[2], std::cos(4.0 * inv[1]), 1e-6f);  // H (idx 1)
  EXPECT_NEAR(row_hw[4], std::cos(2.0 * inv[2]), 1e-6f);  // W (idx 2)

  std::vector<float> vec(16, 1.0f);
  for (size_t i = 8; i < 16; ++i) vec[i] = 3.5f;
  ASSERT_TRUE(aether::apply_partial_rope_inplace_cs(vec, 1, 16, 8, row).is_ok());
  for (size_t i = 8; i < 16; ++i) {
    EXPECT_FLOAT_EQ(vec[i], 3.5f);  // Non-rotary tail untouched
  }
}

enum class BadProjection { None, Alpha, Beta };

void check_hybrid_gguf(bool fused, BadProjection bad = BadProjection::None) {
  AdapterTemp tmp;
  const auto path = tmp.dir / "qwen35.gguf";

  auto push_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  auto push_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  auto push_f32 = [&](std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
  };
  auto push_str = [&](std::vector<uint8_t>& b, std::string_view s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  };
  auto push_kv_str = [&](std::vector<uint8_t>& b, std::string_view k, std::string_view v) {
    push_str(b, k);
    push_u32(b, 8);
    push_str(b, v);
  };
  auto push_kv_u32 = [&](std::vector<uint8_t>& b, std::string_view k, uint32_t v) {
    push_str(b, k);
    push_u32(b, 4);
    push_u32(b, v);
  };
  auto push_kv_f32 = [&](std::vector<uint8_t>& b, std::string_view k, float v) {
    push_str(b, k);
    push_u32(b, 6);
    push_f32(b, v);
  };

  constexpr int64_t V = 16, H = 16, INTER = 32;
  constexpr int64_t QH = 2, KVH = 1, HD = 8, RDIM = 4;
  constexpr int64_t KH = 2, VH = 4, DK = 8, DV = 8, CONV_K = 4;
  constexpr int64_t INNER = VH * DV;  // 32
  constexpr int64_t CONV_DIM = 2 * KH * DK + INNER;  // 64

  struct Spec {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<uint8_t> bytes;
    uint32_t type = 0;
  };
  std::vector<Spec> specs;
  auto add_f32 = [&](const std::string& name, std::vector<uint64_t> dims, float base, float step) {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    std::vector<uint8_t> d;
    d.reserve(static_cast<size_t>(n) * 4);
    for (uint64_t i = 0; i < n; ++i) {
      push_f32(d, base + step * static_cast<float>(static_cast<int64_t>(i % 13) - 6));
    }
    specs.push_back({name, std::move(dims), std::move(d)});
  };

  // Tied embeddings (no output.weight)
  add_f32("token_embd.weight", {H, V}, 0.05f, 0.01f);
  add_f32("output_norm.weight", {H}, 1.0f, 0.0f);

  // blk.0: Gated DeltaNet (kh=2, vh=4 -> GQA DeltaNet tiling)
  add_f32("blk.0.attn_norm.weight", {H}, 1.0f, 0.0f);
  add_f32("blk.0.post_attention_norm.weight", {H}, 1.0f, 0.0f);
  add_f32("blk.0.attn_qkv.weight", {H, CONV_DIM}, 0.02f, 0.005f);
  add_f32("blk.0.attn_gate.weight", {H, INNER}, 0.02f, 0.004f);
  if (fused) {
    add_f32("blk.0.ssm_ba.weight", {H, 2 * VH}, 0.01f, 0.002f);
  } else {
    add_f32("blk.0.ssm_alpha.weight", {H, VH}, 0.01f, 0.003f);
    if (bad == BadProjection::Alpha) specs.back().dims.push_back(1);  // correct numel, wrong rank
    if (bad == BadProjection::Beta) {
      // A valid MXFP4 block, but only 32 of the required 64 elements.
      specs.push_back({"blk.0.ssm_beta.weight", {32, 1}, std::vector<uint8_t>(17), 39});
    } else {
      add_f32("blk.0.ssm_beta.weight", {H, VH}, 0.01f, 0.002f);
    }
  }
  add_f32("blk.0.ssm_out.weight", {INNER, H}, 0.02f, 0.004f);
  add_f32("blk.0.ssm_conv1d.weight", {CONV_K, CONV_DIM}, 0.1f, 0.02f);
  add_f32("blk.0.ssm_a", {VH}, -0.2f, 0.01f);
  add_f32("blk.0.ssm_dt.bias", {VH}, 0.1f, 0.05f);
  add_f32("blk.0.ssm_norm.weight", {DV}, 1.0f, 0.0f);
  add_f32("blk.0.ffn_gate.weight", {H, INTER}, 0.02f, 0.003f);
  add_f32("blk.0.ffn_up.weight", {H, INTER}, 0.02f, 0.002f);
  add_f32("blk.0.ffn_down.weight", {INTER, H}, 0.02f, 0.003f);

  // blk.1: Gated Full Attention + Q/K norm + partial RoPE
  add_f32("blk.1.attn_norm.weight", {H}, 1.0f, 0.0f);
  add_f32("blk.1.post_attention_norm.weight", {H}, 1.0f, 0.0f);
  add_f32("blk.1.attn_q.weight", {H, QH * HD * 2}, 0.02f, 0.004f);
  add_f32("blk.1.attn_k.weight", {H, KVH * HD}, 0.02f, 0.004f);
  add_f32("blk.1.attn_v.weight", {H, KVH * HD}, 0.02f, 0.004f);
  add_f32("blk.1.attn_output.weight", {QH * HD, H}, 0.02f, 0.004f);
  add_f32("blk.1.attn_q_norm.weight", {HD}, 1.0f, 0.0f);
  add_f32("blk.1.attn_k_norm.weight", {HD}, 1.0f, 0.0f);
  add_f32("blk.1.ffn_gate.weight", {H, INTER}, 0.02f, 0.003f);
  add_f32("blk.1.ffn_up.weight", {H, INTER}, 0.02f, 0.002f);
  add_f32("blk.1.ffn_down.weight", {INTER, H}, 0.02f, 0.003f);

  // blk.2: MTP prediction layer (must be skipped gracefully)
  add_f32("blk.2.nextn.enorm.weight", {H}, 1.0f, 0.0f);

  std::vector<uint8_t> buf;
  push_u32(buf, aether::GgufFile::kMagic);
  push_u32(buf, 3);
  push_u64(buf, specs.size());
  push_u64(buf, 17);

  push_kv_str(buf, "general.architecture", "qwen35");
  push_kv_u32(buf, "qwen35.block_count", 3);
  push_kv_u32(buf, "qwen35.nextn_predict_layers", 1);
  push_kv_u32(buf, "qwen35.embedding_length", H);
  push_kv_u32(buf, "qwen35.feed_forward_length", INTER);
  push_kv_u32(buf, "qwen35.attention.head_count", QH);
  push_kv_u32(buf, "qwen35.attention.head_count_kv", KVH);
  push_kv_u32(buf, "qwen35.attention.key_length", HD);
  push_kv_f32(buf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
  push_kv_f32(buf, "qwen35.rope.freq_base", 1000000.0f);
  push_kv_u32(buf, "qwen35.rope.dimension_count", RDIM);
  push_kv_u32(buf, "qwen35.full_attention_interval", 2);
  push_kv_u32(buf, "qwen35.ssm.conv_kernel", CONV_K);
  push_kv_u32(buf, "qwen35.ssm.state_size", DK);
  push_kv_u32(buf, "qwen35.ssm.group_count", KH);
  push_kv_u32(buf, "qwen35.ssm.time_step_rank", VH);
  push_kv_u32(buf, "qwen35.ssm.inner_size", INNER);

  uint64_t data_off = 0;
  for (const auto& sp : specs) {
    push_str(buf, sp.name);
    push_u32(buf, static_cast<uint32_t>(sp.dims.size()));
    for (uint64_t d : sp.dims) push_u64(buf, d);
    push_u32(buf, sp.type);
    push_u64(buf, data_off);
    data_off += sp.bytes.size();
  }
  while ((buf.size() % 32) != 0) buf.push_back(0);
  for (const auto& sp : specs) buf.insert(buf.end(), sp.bytes.begin(), sp.bytes.end());

  {
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out.good());
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }

  if (bad != BadProjection::None) {
    if (aether::testing::aether_skip_gpu_tests() || !aether::CudaDriver::instance().available())
      GTEST_SKIP();
    auto file = aether::GgufFile::open(path);
    ASSERT_TRUE(file.is_ok()) << file.status().message;
    auto cfg = aether::ModelConfig::load_from_gguf(*file.value());
    ASSERT_TRUE(cfg.is_ok()) << cfg.status().message;
    auto gpu = aether::CudaBackend::create(0);
    ASSERT_TRUE(gpu.is_ok()) << gpu.status().message;
    auto runner = aether::CudaModelRunner::create_from_gguf(*gpu.value(), cfg.value(), *file.value(), 32);
    ASSERT_FALSE(runner.is_ok());
    EXPECT_EQ(runner.status().code, aether::ErrorCode::BoundsError);
    const char* name = bad == BadProjection::Alpha ? "blk.0.ssm_alpha.weight" : "blk.0.ssm_beta.weight";
    EXPECT_NE(runner.status().message.find(name), std::string::npos) << runner.status().message;
    return;
  }

  {
    if (fused) {
      auto file = aether::GgufFile::open(path);
      ASSERT_TRUE(file.is_ok());
      auto split = aether::split_ssm_ba(*file.value(), "blk.0.ssm_ba.weight", 2, 4, H);
      ASSERT_TRUE(split.is_ok());
      auto raw = file.value()->tensor_bytes("blk.0.ssm_ba.weight");
      ASSERT_TRUE(raw.is_ok());
      constexpr int order[] = {0, 1, 4, 5, 2, 3, 6, 7};
      for (int i = 0; i < 8; ++i)
        EXPECT_EQ(0, std::memcmp(split.value().data() + i * H * 4,
                                 raw.value().data() + order[i] * H * 4, H * 4));
      EXPECT_FALSE(aether::split_ssm_ba(*file.value(), "blk.0.ssm_ba.weight", 3, 4, H));
    }
    aether::EngineOptions cpu_opts;
    cpu_opts.context_limit = 32;
    cpu_opts.device = aether::DeviceSelection::Cpu;
    auto cpu_eng = aether::InferenceEngine::load(path, cpu_opts);
    ASSERT_TRUE(cpu_eng.is_ok()) << cpu_eng.status().message;
    EXPECT_EQ(cpu_eng.value()->config().num_hidden_layers, 2);

    const std::vector<int32_t> prompt = {1, 2, 3};
    auto cpu_logits = cpu_eng.value()->forward(prompt);
    ASSERT_TRUE(cpu_logits.is_ok()) << cpu_logits.status().message;
    ASSERT_EQ(cpu_logits.value().size(), static_cast<size_t>(V));
    for (float lv : cpu_logits.value()) EXPECT_TRUE(std::isfinite(lv));

    aether::SamplingParams sp;
    sp.temperature = 0.0f;
    auto cpu_gen = cpu_eng.value()->generate(prompt, 4, sp);
    ASSERT_TRUE(cpu_gen.is_ok()) << cpu_gen.status().message;
    EXPECT_EQ(cpu_gen.value().generated_tokens.size(), 4u);

    check_hybrid_cache(*cpu_eng.value());
    auto disabled = cpu_opts;
    disabled.enable_prefix_cache = false;
    disabled.num_threads = 2;
    auto uncached = aether::InferenceEngine::load(path, disabled);
    ASSERT_TRUE(uncached);
    for (int i = 0; i < 2; ++i) {
      auto gen = uncached.value()->generate(prompt, 4, sp);
      ASSERT_TRUE(gen);
      EXPECT_EQ(gen.value().prefix_cache_hit_tokens, 0);
      EXPECT_EQ(gen.value().generated_tokens, cpu_gen.value().generated_tokens);
    }
    auto cb = aether::CudaBackend::create(0);
    verify_adapters(path, tmp.dir, {
        {"blk.0.attn_qkv", H, CONV_DIM}, {"blk.0.attn_gate", H, INNER},
        {"blk.0.ssm_alpha", H, VH}, {"blk.0.ssm_beta", H, VH}, {"blk.0.ssm_out", INNER, H},
        {"blk.0.ffn_gate", H, INTER}, {"blk.0.ffn_up", H, INTER}, {"blk.0.ffn_down", INTER, H},
        {"blk.1.attn_q", H, 2 * QH * HD}, {"blk.1.attn_k", H, KVH * HD},
        {"blk.1.attn_v", H, KVH * HD}, {"blk.1.attn_output", QH * HD, H},
        {"output", H, V}}, true, cb.is_ok());
    if (cb.is_ok()) {
      aether::EngineOptions cuda_opts = cpu_opts;
      cuda_opts.device = aether::DeviceSelection::Cuda;
      auto gpu_eng = aether::InferenceEngine::load(path, cuda_opts);
      ASSERT_TRUE(gpu_eng.is_ok()) << gpu_eng.status().message;
      auto gpu_logits = gpu_eng.value()->forward(prompt);
      ASSERT_TRUE(gpu_logits.is_ok()) << gpu_logits.status().message;
      float max_diff = 0.0f;
      for (size_t i = 0; i < cpu_logits.value().size(); ++i) {
        ASSERT_TRUE(std::isfinite(gpu_logits.value()[i]));
        max_diff = std::max(max_diff, std::fabs(cpu_logits.value()[i] - gpu_logits.value()[i]));
      }
      EXPECT_LT(max_diff, 1e-3f);
      auto gpu_gen = gpu_eng.value()->generate(prompt, 4, sp);
      ASSERT_TRUE(gpu_gen.is_ok()) << gpu_gen.status().message;
      EXPECT_EQ(gpu_gen.value().generated_tokens, cpu_gen.value().generated_tokens);
      check_hybrid_cache(*gpu_eng.value());
    }
  }
  std::filesystem::remove(path);
}

TEST(Qwen35HybridTest, SyntheticQwen35GgufExecutesAndIgnoresNextnLayer) { check_hybrid_gguf(false); }
TEST(Qwen35HybridTest, RejectsMalformedAlphaWithValidBeta) {
  check_hybrid_gguf(false, BadProjection::Alpha);
}
TEST(Qwen35HybridTest, RejectsMalformedBetaWithValidAlpha) {
  check_hybrid_gguf(false, BadProjection::Beta);
}
TEST(Qwen35HybridTest, GroupedFusedBetaAlpha) { check_hybrid_gguf(true); }

}  // namespace
