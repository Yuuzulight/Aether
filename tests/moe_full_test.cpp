#ifdef NDEBUG
#undef NDEBUG
#endif
#include "aether/backend/moe_tiles.hpp"
#include <array>
#include <cassert>
#include <bit>
using namespace aether;

int main() {
  static_assert(moe_tail_score(0, 0) == 0);
  static_assert(moe_tail_score(8, 2) == 16);
  static_assert(moe_tail_score(64, 100) == 96);
  size_t total = 0;
  assert(append_moe_scratch(1, total) && total == 256);
  assert(append_moe_scratch(256, total) && total == 512);
  assert(!append_moe_scratch(SIZE_MAX, total) && total == 512);
  assert(!append_moe_scratch(SIZE_MAX - 255, total) && total == 512);
  assert(full_prefill_requested("full"));
  assert(!full_prefill_requested(nullptr) && !full_prefill_requested("64"));
  static_assert(!moe_batch_fits(0, 1) && !moe_batch_fits(1, 0));
  static_assert(moe_batch_fits(INT32_MAX, 1) && !moe_batch_fits(INT32_MAX, 2));
  static_assert(!moe_batch_fits(SIZE_MAX, SIZE_MAX));
  for (uint32_t n : {1, 8, 63, 64, 65, 129, 2049}) {
    std::vector<std::vector<MoeAssignment>> groups(5);
    MoeTiles tiles((n + 7) / 8);
    std::vector<int32_t> order;
    std::array<float, 4> value{1e20f, -1e20f, 1.f, 2.f};
    std::vector<float> expected(n), actual(n), scratch(n * 4);
    for (uint32_t row = 0; row < n; ++row) {
      for (unsigned k = 0; k < 4; ++k) {
        int id = (row + row / 8 + k) % 4;
        bucket_moe(groups, order, tiles, id, {row, 1.f, row * 4 + k});
        // First visits in each independent default tile set addition order.
        expected[row] += value[(row / 8 + k) % 4];
      }
    }
    std::array<int, 5> fetches{};
    std::vector<int> live;
    assert(pipeline_experts(order, 2, 2, [&](int id, int protect) {
      assert(live.size() < 2 && (live.empty() ? protect == -1 : protect == live.front()));
      live.push_back(id);
      return ++fetches[id] == 1;
    }, [&](int id) {
      assert(live.front() == id);
      live.erase(live.begin());
      for (auto r : groups[id]) scratch.at(r.index) = value[id];
      return true;
    }));
    assert(live.empty() && (fetches == std::array<int, 5>{1,1,1,1,0}));
    assert(replay_moe_tiles(groups, tiles, [&](auto r) {
      actual.at(r.row) += scratch.at(r.index);
      return true;
    }));
    for (size_t i = 0; i < n; ++i)
      assert(std::bit_cast<uint32_t>(expected[i]) == std::bit_cast<uint32_t>(actual[i]));
  }

  const std::vector<int32_t> ids{1,2,3};
  std::vector<int> trace;
  auto stage = [&](int id, int) { trace.push_back(id); return true; };
  auto consume = [&](int id) { trace.push_back(-id); return true; };
  assert(!pipeline_experts(ids, 0, 2, stage, consume) && trace.empty());
  assert(pipeline_experts(ids, 2, 1, stage, consume));
  assert((trace == std::vector<int>{1,-1,2,-2,3,-3}));
  trace.clear();
  assert(pipeline_experts(ids, 2, 2, stage, consume));
  assert((trace == std::vector<int>{1,2,-1,3,-2,-3}));
  trace.clear();
  assert(!pipeline_experts(ids, 2, 2, stage, [](int) { return false; }));
  assert((trace == std::vector<int>{1,2}));
  trace.clear();
  assert(!pipeline_experts(ids, 2, 2, [](int id, int) { return id != 2; }, consume));
  assert(trace.empty());
}
