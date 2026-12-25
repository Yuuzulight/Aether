#include "aether/runtime/prefix_cache.hpp"
#include "aether/model/sequence_state.hpp"

#include <stdexcept>

namespace {
using namespace aether;
void check(bool ok) {
  if (!ok) throw std::runtime_error("prefix regression");
}

void exercise(QuantFormat format) {
  ModelConfig cfg;
  cfg.num_hidden_layers = cfg.num_key_value_heads = 1;
  cfg.head_dim = 128;
  auto result = SequenceState::create_kv(cfg, 8, format);
  check(result.is_ok());
  auto& state = result.value();
  auto* quant = state.quantized_kv_layer(0);
  auto* dense = state.kv_layer(0);
  check(format == QuantFormat::None ? dense != nullptr : quant != nullptr);
  std::vector<int32_t> cached;
  PrefixScope scope;
  auto turn = [&](std::vector<int32_t> prompt, int expected, bool enabled = true) {
    int pos = reusable_prefix(cached, prompt, state.seq_len(), cached.size(), false,
                              enabled, scope, scope);
    check(pos == expected);
    state.set_seq_len(pos);
    int writes = 0;
    for (auto id : std::span(prompt).subspan(pos)) {
      std::vector<float> row(128, static_cast<float>(id));
      if (quant) check(quant->write_kv(pos, row, row).is_ok());
      else {
        std::copy(row.begin(), row.end(), dense->k_at(pos));
        std::copy(row.begin(), row.end(), dense->v_at(pos));
      }
      ++writes;
      state.set_seq_len(++pos);
    }
    check(writes == static_cast<int>(prompt.size()) - expected);
    std::vector<float> k, v;
    if (quant) check(quant->read_kv_range(pos, k, v).is_ok());
    else {
      k.assign(dense->k_span(pos).begin(), dense->k_span(pos).end());
      v.assign(dense->v_span(pos).begin(), dense->v_span(pos).end());
    }
    check(k.size() == prompt.size() * 128 && v == k);
    for (int i = 0; i < pos; ++i) {
      if (quant) {
        QuantizedKvCacheLayerState reference(1, 1, 128, format);
        std::vector<float> row(128, static_cast<float>(prompt[i])), rk, rv;
        check(reference.write_kv(0, row, row).is_ok());
        check(reference.read_kv_range(1, rk, rv).is_ok());
        check(std::equal(rk.begin(), rk.end(), k.begin() + 128 * i));
      } else check(k[128 * i] == prompt[i]);
    }
    cached = enabled ? prompt : std::vector<int32_t>{};
  };
  turn({1,2,3}, 0);
  turn({1,2,3}, 3);
  turn({1,2,3,4,5}, 3);
  turn({1,2,6,7}, 2);
  turn({9,8,7}, 0);
  turn({9,8,7,6}, 0, false);
  turn({9,8,7,6}, 0);
}
}  // namespace

int main() {
  exercise(QuantFormat::None);
  exercise(QuantFormat::AQ4_0);
  const std::vector<int32_t> ids{1,2,3,4}, branch{1,2,5}, shorter{1,2};
  PrefixScope base{"a", {"system"}, 42};
  for (auto changed : {PrefixScope{"b", {"system"}, 42}, PrefixScope{"a", {"other"}, 42},
                       PrefixScope{"a", {"system"}, 43}})
    check(reusable_prefix(ids, ids, 4, 4, false, true, base, changed) == 0);
  check(reusable_prefix(ids, ids, 2, 4, false, true, base, base) == 2);
  check(reusable_prefix(ids, shorter, 4, 4, false, true, base, base) == 1);
  check(reusable_prefix(ids, branch, 4, 4, true, true, base, base) == 0);
  check(reusable_prefix(shorter, ids, 4, 2, true, true, base, base) == 2);
}
