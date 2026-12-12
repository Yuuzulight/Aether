#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aether/core/status.hpp"

namespace aether {

struct DecodedImage {
  int32_t width = 0;
  int32_t height = 0;
  int32_t channels = 3;          // Always normalized to 3-channel RGB float [0, 1]
  std::vector<float> rgb_hwc;    // width * height * 3
};

struct VisionConfig {
  int32_t image_size = 14;
  int32_t patch_size = 7;
  int32_t projection_dim = 16;
  size_t max_payload_bytes = 16u * 1024u * 1024u;
};

struct VisionFeatures {
  int32_t orig_width = 0;
  int32_t orig_height = 0;
  int32_t num_patches = 0;
  int32_t embed_dim = 0;
  bool has_loaded_projector = false;
  std::vector<float> patch_embeddings;
  std::vector<float> pooled_embedding;
  std::string prompt_tag;
};

Result<std::vector<uint8_t>> decode_base64(std::string_view encoded,
                                           size_t max_bytes = 16u * 1024u * 1024u);
Result<DecodedImage> decode_image_bytes(std::span<const uint8_t> raw, int32_t max_dim = 8192);
Result<DecodedImage> decode_image_data_uri(std::string_view url,
                                           size_t max_bytes = 16u * 1024u * 1024u);

class VisionEncoder {
 public:
  static VisionEncoder create_default(VisionConfig cfg = {});
  static Result<VisionEncoder> load(const std::filesystem::path& path, VisionConfig cfg = {});

  const VisionConfig& config() const { return cfg_; }
  const std::filesystem::path& source_path() const { return source_path_; }
  bool has_projector_weights() const { return !proj_weight_.empty(); }

  Result<VisionFeatures> encode_image(const DecodedImage& img) const;
  Result<VisionFeatures> encode_image_url(std::string_view image_url) const;

 private:
  VisionConfig cfg_{};
  std::filesystem::path source_path_;
  int32_t proj_in_dim_ = 0;
  int32_t proj_out_dim_ = 0;
  std::vector<float> proj_weight_;  // [proj_out_dim_, proj_in_dim_]
  std::vector<float> proj_bias_;    // [proj_out_dim_]
};

}  // namespace aether
