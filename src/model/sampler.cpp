#include "aether/model/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace aether {

Sampler::Sampler(SamplingParams params) : params_(params), rng_(params.seed) {}

Result<int32_t> Sampler::sample(std::span<const float> logits,
                                std::span<const int32_t> recent_tokens) {
  if (logits.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "Cannot sample from empty logits");
  }

  std::vector<float> work(logits.begin(), logits.end());

  if (params_.repeat_penalty > 1.0f && !recent_tokens.empty()) {
    std::unordered_set<int32_t> seen(recent_tokens.begin(), recent_tokens.end());
    for (int32_t tok : seen) {
      if (tok >= 0 && static_cast<size_t>(tok) < work.size()) {
        float& val = work[static_cast<size_t>(tok)];
        val = (val < 0.0f) ? (val * params_.repeat_penalty) : (val / params_.repeat_penalty);
      }
    }
  }

  if (params_.temperature <= 0.0f) {
    const auto it = std::max_element(work.begin(), work.end());
    return static_cast<int32_t>(std::distance(work.begin(), it));
  }

  struct Candidate {
    int32_t id;
    float logit;
    float prob;
  };

  std::vector<Candidate> cands;
  cands.reserve(work.size());
  const float inv_temp = 1.0f / params_.temperature;
  for (size_t i = 0; i < work.size(); ++i) {
    cands.push_back({static_cast<int32_t>(i), work[i] * inv_temp, 0.0f});
  }

  const size_t k = (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < cands.size())
                       ? static_cast<size_t>(params_.top_k)
                       : cands.size();
  std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                    [](const Candidate& a, const Candidate& b) { return a.logit > b.logit; });
  cands.resize(k);

  const float max_logit = cands.front().logit;
  double sum_exp = 0.0;
  for (auto& c : cands) {
    c.prob = std::exp(c.logit - max_logit);
    sum_exp += static_cast<double>(c.prob);
  }
  const float inv_sum = static_cast<float>(1.0 / sum_exp);
  for (auto& c : cands) {
    c.prob *= inv_sum;
  }

  if (params_.min_p > 0.0f && params_.min_p < 1.0f) {
    const float threshold = cands.front().prob * params_.min_p;
    size_t keep = 1;
    while (keep < cands.size() && cands[keep].prob >= threshold) {
      ++keep;
    }
    cands.resize(keep);
  }

  if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
    float cum = 0.0f;
    size_t keep = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
      cum += cands[i].prob;
      ++keep;
      if (cum >= params_.top_p) break;
    }
    cands.resize(std::max<size_t>(1, keep));
  }

  double final_sum = 0.0;
  for (const auto& c : cands) final_sum += static_cast<double>(c.prob);
  std::uniform_real_distribution<double> dist(0.0, final_sum);
  const double target = dist(rng_);
  double acc = 0.0;
  for (const auto& c : cands) {
    acc += static_cast<double>(c.prob);
    if (acc >= target) return c.id;
  }
  return cands.back().id;
}

}  // namespace aether
