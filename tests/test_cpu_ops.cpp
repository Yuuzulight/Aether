#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "aether/backend/cpu_backend.hpp"
#include "aether/core/dtype.hpp"

namespace {

TEST(CpuOpsTest, RmsNormPrecision) {
  aether::CpuBackend cpu(2);
  std::vector<float> x = {1.0f, -2.0f, 3.0f, -4.0f};
  auto w_res = aether::Tensor::from_f32({4}, std::vector<float>{1.0f, 0.5f, 2.0f, 1.0f});
  ASSERT_TRUE(w_res.is_ok());
  std::vector<float> out(4, 0.0f);
  ASSERT_TRUE(cpu.rms_norm(out, x, w_res.value().as_view(), 1e-6).is_ok());

  const float rms = std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-6f);
  EXPECT_NEAR(out[0], (1.0f / rms) * 1.0f, 1e-5f);
  EXPECT_NEAR(out[1], (-2.0f / rms) * 0.5f, 1e-5f);
  EXPECT_NEAR(out[2], (3.0f / rms) * 2.0f, 1e-5f);
  EXPECT_NEAR(out[3], (-4.0f / rms) * 1.0f, 1e-5f);
}

TEST(CpuOpsTest, SplitHalfRopeMatchesFormula) {
  aether::CpuBackend cpu(1);
  std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_TRUE(cpu.rope_inplace(v, 1, 4, 3, 10000.0).is_ok());

  const double angle0 = 3.0 / std::pow(10000.0, 0.0);
  const double angle1 = 3.0 / std::pow(10000.0, 0.5);
  EXPECT_NEAR(v[0], 1.0 * std::cos(angle0) - 3.0 * std::sin(angle0), 1e-5);
  EXPECT_NEAR(v[2], 3.0 * std::cos(angle0) + 1.0 * std::sin(angle0), 1e-5);
  EXPECT_NEAR(v[1], 2.0 * std::cos(angle1) - 4.0 * std::sin(angle1), 1e-5);
  EXPECT_NEAR(v[3], 4.0 * std::cos(angle1) + 2.0 * std::sin(angle1), 1e-5);
}

TEST(CpuOpsTest, MatvecF32F16Bf16Parity) {
  aether::CpuBackend cpu(2);
  const std::vector<float> w_f32 = {1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 4.0f};
  const std::vector<float> x = {2.0f, -1.0f, 0.5f};

  auto wf32 = aether::Tensor::from_f32({2, 3}, w_f32);
  ASSERT_TRUE(wf32.is_ok());

  auto wf16 = aether::Tensor::zeros({2, 3}, aether::DType::F16);
  auto wbf16 = aether::Tensor::zeros({2, 3}, aether::DType::BF16);
  ASSERT_TRUE(wf16.is_ok());
  ASSERT_TRUE(wbf16.is_ok());
  auto* p16 = reinterpret_cast<uint16_t*>(wf16.value().raw_bytes().data());
  auto* pbf = reinterpret_cast<uint16_t*>(wbf16.value().raw_bytes().data());
  for (size_t i = 0; i < w_f32.size(); ++i) {
    p16[i] = aether::f32_to_f16(w_f32[i]);
    pbf[i] = aether::f32_to_bf16(w_f32[i]);
  }

  std::vector<float> out_f32(2), out_f16(2), out_bf16(2);
  ASSERT_TRUE(cpu.matvec(out_f32, wf32.value().as_view(), x).is_ok());
  ASSERT_TRUE(cpu.matvec(out_f16, wf16.value().as_view(), x).is_ok());
  ASSERT_TRUE(cpu.matvec(out_bf16, wbf16.value().as_view(), x).is_ok());

  EXPECT_NEAR(out_f32[0], 1.5f, 1e-6f);
  EXPECT_NEAR(out_f32[1], -0.5f, 1e-6f);
  EXPECT_NEAR(out_f16[0], 1.5f, 1e-3f);
  EXPECT_NEAR(out_f16[1], -0.5f, 1e-3f);
  EXPECT_NEAR(out_bf16[0], 1.5f, 1e-2f);
  EXPECT_NEAR(out_bf16[1], -0.5f, 1e-2f);
}

TEST(CpuOpsTest, GqaAttentionMultiStep) {
  aether::CpuBackend cpu(2);
  // 2 query heads, 1 kv head, head_dim = 2, seq_len = 2
  std::vector<float> q = {1.0f, 0.0f, 0.0f, 1.0f};
  std::vector<float> k = {1.0f, 0.0f, 0.0f, 2.0f};
  std::vector<float> v = {10.0f, 20.0f, 30.0f, 40.0f};
  std::vector<float> out(4, 0.0f);

  ASSERT_TRUE(cpu.gqa_attention(out, q, k, v, 2, 1, 2, 2).is_ok());
  // For head 0: dot(q0, k0)/sqrt(2) = 1/sqrt(2), dot(q0, k1)/sqrt(2) = 0
  const float s0 = 1.0f / std::sqrt(2.0f);
  const float w0 = std::exp(s0) / (std::exp(s0) + 1.0f);
  const float w1 = 1.0f - w0;
  EXPECT_NEAR(out[0], w0 * 10.0f + w1 * 30.0f, 1e-4f);
  EXPECT_NEAR(out[1], w0 * 20.0f + w1 * 40.0f, 1e-4f);
}

}  // namespace
