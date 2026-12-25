#pragma once

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aether {

// Stop offsets refer to unfiltered token bytes. Keep special-token ranges so
// removing them cannot move a match or expose part of a stop sequence.
class NonStreamingOutput {
 public:
  bool append(std::string_view piece, bool special, std::span<const std::string> stops) {
    const size_t start = raw_.size();
    raw_.append(piece);
    if (special) specials_.emplace_back(start, raw_.size());
    for (const auto& stop : stops) {
      cut_ = std::min(cut_, raw_.find(stop, start > stop.size() ? start - stop.size() : 0));
    }
    return cut_ != std::string::npos;
  }

  std::string finish(std::string_view decoded) const {
    if (cut_ == std::string::npos) return std::string(decoded);
    std::string out;
    size_t cursor = 0;
    for (auto [begin, end] : specials_) {
      if (begin >= cut_) break;
      out.append(raw_, cursor, begin - cursor);
      cursor = std::min(end, cut_);
    }
    out.append(raw_, cursor, cut_ - cursor);
    return out;
  }

 private:
  std::string raw_;
  std::vector<std::pair<size_t, size_t>> specials_;
  size_t cut_ = std::string::npos;
};

}  // namespace aether
