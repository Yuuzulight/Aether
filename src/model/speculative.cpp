#include "aether/model/speculative.hpp"

#include <algorithm>
#include <cmath>

namespace aether {

NgramDrafter::NgramDrafter(int32_t min_n, int32_t max_n, int32_t max_draft)
    : min_n_(min_n), max_n_(max_n), max_draft_(max_draft) {}

std::vector<int32_t> NgramDrafter::draft(std::span<const int32_t> history) const {
  std::vector<int32_t> out;
  if (history.size() < static_cast<size_t>(min_n_) || max_draft_ <= 0) return out;

  const int32_t max_try = std::min(max_n_, static_cast<int32_t>(history.size()) - 1);
  for (int32_t n = max_try; n >= min_n_; --n) {
    const size_t suffix_start = history.size() - static_cast<size_t>(n);
    // Search backwards for the most recent matching n-gram prefix
    for (size_t i = suffix_start; i-- > 0;) {
      if (i + static_cast<size_t>(n) > suffix_start) continue;
      bool match = true;
      for (int32_t k = 0; k < n; ++k) {
        if (history[i + static_cast<size_t>(k)] != history[suffix_start + static_cast<size_t>(k)]) {
          match = false;
          break;
        }
      }
      if (match) {
        const size_t avail = std::min(static_cast<size_t>(max_draft_),
                                      history.size() - (i + static_cast<size_t>(n)));
        for (size_t d = 0; d < avail; ++d) {
          out.push_back(history[i + static_cast<size_t>(n) + d]);
        }
        return out;
      }
    }
  }
  return out;
}

SpeculativeVerifier::Result SpeculativeVerifier::verify_greedy(
    std::span<const int32_t> draft_tokens,
    std::span<const std::vector<float>> target_logits) {
  Result res;
  const size_t m = draft_tokens.size();
  for (size_t i = 0; i < m; ++i) {
    const auto& lg = target_logits[i];
    const int32_t target_tok =
        static_cast<int32_t>(std::distance(lg.begin(), std::max_element(lg.begin(), lg.end())));
    res.accepted_tokens.push_back(target_tok);
    if (target_tok == draft_tokens[i]) {
      ++res.draft_hits;
    } else {
      return res;
    }
  }
  if (target_logits.size() > m) {
    const auto& lg = target_logits[m];
    const int32_t bonus_tok =
        static_cast<int32_t>(std::distance(lg.begin(), std::max_element(lg.begin(), lg.end())));
    res.accepted_tokens.push_back(bonus_tok);
  }
  return res;
}

SpeculativeVerifier::Result SpeculativeVerifier::verify_stochastic(
    std::span<const int32_t> draft_tokens,
    std::span<const std::vector<float>> target_logits,
    std::span<const std::vector<float>> draft_probs,
    float temperature, std::mt19937_64& rng) {
  if (temperature <= 0.0f) {
    return verify_greedy(draft_tokens, target_logits);
  }

  auto softmax_t = [temperature](const std::vector<float>& logits) {
    std::vector<float> p(logits.size());
    const float inv_t = 1.0f / temperature;
    float max_l = -1e30f;
    for (float l : logits) max_l = std::max(max_l, l * inv_t);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
      p[i] = std::exp(logits[i] * inv_t - max_l);
      sum += p[i];
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (float& v : p) v *= inv;
    return p;
  };

  auto sample_dist = [&rng](const std::vector<float>& probs) -> int32_t {
    double sum = 0.0;
    for (float v : probs) sum += v;
    std::uniform_real_distribution<double> u(0.0, sum);
    const double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
      acc += probs[i];
      if (acc >= r) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(probs.size() - 1);
  };

  Result res;
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const size_t m = draft_tokens.size();
  for (size_t i = 0; i < m; ++i) {
    const auto p_tgt = softmax_t(target_logits[i]);
    const int32_t x = draft_tokens[i];
    const float pt = p_tgt[static_cast<size_t>(x)];
    const float pq = std::max(1e-12f, draft_probs[i][static_cast<size_t>(x)]);
    if (u01(rng) <= std::min(1.0, static_cast<double>(pt) / static_cast<double>(pq))) {
      res.accepted_tokens.push_back(x);
      ++res.draft_hits;
    } else {
      std::vector<float> residual(p_tgt.size());
      for (size_t v = 0; v < p_tgt.size(); ++v) {
        residual[v] = std::max(0.0f, p_tgt[v] - draft_probs[i][v]);
      }
      res.accepted_tokens.push_back(sample_dist(residual));
      return res;
    }
  }
  if (target_logits.size() > m) {
    res.accepted_tokens.push_back(sample_dist(softmax_t(target_logits[m])));
  }
  return res;
}

}  // namespace aether
