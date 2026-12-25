#ifdef NDEBUG
#undef NDEBUG
#endif
#include "aether/backend/moe_tiles.hpp"
#include <cassert>
#include <numeric>
#include <random>
using namespace aether;
struct Route { unsigned row; size_t index; };
int main() {
  static_assert(expert_budget(10, 6, 5) == 4);
  static_assert(expert_budget(10, 6, 3) == 1);
  static_assert(resized_expert_budget(0, 5, 2, false, 2) == 0);
  static_assert(resized_expert_budget(12, 5, 2, false, 2) == 3);
  static_assert(resized_expert_budget(12, 7, 2, true, 2) == 3);
  static_assert(resized_expert_budget(9, 5, 2, false, 2) == 2);
  static_assert(resized_expert_budget(7, 5, 2, false, 2) == 1);
  static_assert(resized_expert_budget(UINT64_MAX, UINT64_MAX - 1, 3, false, 2) == 1);
  static_assert(lora_headroom(12, 10) == 2);
  static_assert(lora_headroom(12, 12) == 0);
  static_assert(lora_headroom(12, 13) == 0);
  static_assert(lora_headroom(0, 10) == UINT64_MAX - 10);
  static_assert(expert_budget(0, 5, 2) == 0);
  static_assert(expert_budget(10, 10, 2) == 1);
  static_assert(expert_budget(10, 6, 4) == 4);
  static_assert(expert_budget(10, 6, 2) == 2);
  static_assert(expert_budget(10, 8, 0) == 2);
  static_assert(moe_reuse_rank(3, 0, 100) == 3);
  static_assert(moe_reuse_rank(3, 1, 100) == 3);
  static_assert(moe_reuse_rank(3, 2, 100) > moe_reuse_rank(102, 1, 100));
  static_assert(moe_reuse_rank(3, 64, 100) < moe_reuse_rank(304, 1, 100));
  static_assert(moe_reuse_rank(3, 4, 100) == moe_reuse_rank(3, 32, 100));
  assert(moe_prefill_rows(nullptr)==8 && moe_prefill_rows("65")==8 && moe_prefill_rows("64")==64);
  assert(moe_prefill_rows("16")==16 && moe_prefill_rows("32")==32);
  std::mt19937 rng(76);
  for(unsigned n=1;n<=64;++n) {
    std::vector<std::vector<Route>> groups(64);
    MoeTiles tiles((n+7)/8);
    std::vector<std::vector<int>> choices(n);
    std::vector<size_t> actual, expected;
    for(unsigned row=0;row<n;++row) {
      auto& ids=choices[row];
      ids.resize(64);
      std::iota(ids.begin(),ids.end(),0);
      std::shuffle(ids.begin(),ids.end(),rng);
      ids.resize(8);
      for(unsigned k=0;k<8;++k) {
        auto& g=groups[ids[k]];
        record_moe_tile(tiles, g, row, ids[k]);
        g.push_back({row,8*row+k});
      }
    }
    for(unsigned start=0;start<n;start+=8) {
      std::vector<int> order;
      for(unsigned row=start;row<std::min(start+8,n);++row)
        for(int e:choices[row])
          if(std::find(order.begin(),order.end(),e)==order.end()) order.push_back(e);
      for(int e:order) for(unsigned row=start;row<std::min(start+8,n);++row)
        for(unsigned k=0;k<8;++k) if(choices[row][k]==e) expected.push_back(row*8+k);
    }
    assert(replay_moe_tiles(groups,tiles,[&](auto r){actual.push_back(r.index);return true;}));
    assert(actual==expected && actual.size()==8*n);
    assert(!replay_moe_tiles(groups,tiles,[](auto){return false;}));
  }
}
