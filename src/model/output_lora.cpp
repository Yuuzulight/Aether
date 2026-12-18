#include "aether/model/output_lora.hpp"

#include <cmath>
#include <cstring>
#include <numeric>

#include "aether/format/gguf.hpp"

namespace aether {

Status OutputLora::load(const std::filesystem::path& path, int hidden, int vocab) {
  auto file = GgufFile::open(path);
  if (!file) return file.status();
  const auto& gguf = *file.value();
  const auto* a = gguf.find_tensor("output.weight.lora_a");
  const auto* b = gguf.find_tensor("output.weight.lora_b");
  auto type = gguf.get_string("adapter.type");
  if (!type || type.value() != "lora" || gguf.tensor_count() != 2 || !a || !b ||
      a->dims.size() != 2 || a->dims[0] != hidden || a->dims[1] <= 0 ||
      b->dims != std::vector<int64_t>{a->dims[1], vocab})
    return Status::err(ErrorCode::InvalidArgument, "Expected a compatible output-only GGUF LoRA");
  rank_ = static_cast<size_t>(a->dims[1]);
  if (gguf.find_meta("adapter.lora.alpha")) {
    auto alpha = gguf.get_double("adapter.lora.alpha");
    if (!alpha || !std::isfinite(alpha.value()) || alpha.value() < 0 || alpha.value() > 1e9)
      return Status::err(ErrorCode::InvalidArgument, "Invalid LoRA alpha");
    if (alpha.value()) multiplier_ = static_cast<float>(alpha.value() / rank_);
  }
  auto read = [&](const GgufTensorInfo& info, std::vector<float>& dst) {
    auto view = gguf.tensor_view(info.name);
    if (!view) return view.status();
    const auto& v = view.value();
    dst.resize(v.byte_size / dtype_size(v.dtype));
    if (v.dtype == DType::F32) {
      std::memcpy(dst.data(), v.data, v.byte_size);
    } else {
      for (size_t i = 0; i < dst.size(); ++i) {
        uint16_t bits;
        std::memcpy(&bits, v.data + 2 * i, 2);
        dst[i] = v.dtype == DType::F16 ? f16_to_f32(bits) : bf16_to_f32(bits);
      }
    }
    for (float x : dst)
      if (!std::isfinite(x)) return Status::err(ErrorCode::InvalidArgument, "Nonfinite LoRA weight");
    return Status::ok();
  };
  auto st = read(*a, a_);
  return st ? read(*b, b_) : st;
}

void OutputLora::apply(std::span<const float> hidden, std::span<float> logits) const {
  if (!scale) return;
  std::vector<float> low(rank_);
  for (size_t i = 0; i < rank_; ++i)
    low[i] = std::inner_product(hidden.begin(), hidden.end(), a_.data() + i * hidden.size(), 0.f);
  for (size_t i = 0; i < logits.size(); ++i)
    logits[i] += scale * multiplier_ *
        std::inner_product(low.begin(), low.end(), b_.data() + i * rank_, 0.f);
}

}  // namespace aether
