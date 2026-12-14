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
  int32_t max_pixels = 512 * 512;
  size_t max_payload_bytes = 16u * 1024u * 1024u;
};

struct VisionFeatures {
  int32_t orig_width = 0;
  int32_t orig_height = 0;
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t merged_h = 0;
  int32_t merged_w = 0;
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
  bool has_projector_weights() const { return !proj_weight_.empty() || vit_.loaded; }
  bool is_full_vit() const { return vit_.loaded; }
  int32_t projection_dim() const {
    return vit_.loaded ? vit_.projection_dim : (proj_out_dim_ > 0 ? proj_out_dim_ : cfg_.projection_dim);
  }

  Result<VisionFeatures> encode_image(const DecodedImage& img) const;
  Result<VisionFeatures> encode_image_url(std::string_view image_url) const;

 private:
  struct VitBlockWeights {
    std::vector<float> ln1_w, ln1_b;
    std::vector<float> ln2_w, ln2_b;
    std::vector<float> qkv_w, qkv_b;
    std::vector<float> out_w, out_b;
    std::vector<float> ffn_up_w, ffn_up_b;
    std::vector<float> ffn_down_w, ffn_down_b;
  };
  struct VitModel {
    bool loaded = false;
    bool use_gelu_tanh = false;
    int32_t embed_dim = 0;
    int32_t ffn_dim = 0;
    int32_t num_heads = 0;
    int32_t head_dim = 0;
    int32_t num_blocks = 0;
    int32_t patch_size = 16;
    int32_t spatial_merge = 2;
    int32_t projection_dim = 0;
    int32_t pos_grid_side = 0;
    double ln_eps = 1e-6;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    std::vector<float> patch_w;   // [embed_dim, 3 * patch_size * patch_size] (w0 + w1 summed)
    std::vector<float> patch_b;   // [embed_dim]
    std::vector<float> pos_embd;  // [pos_grid_side * pos_grid_side, embed_dim]
    std::vector<VitBlockWeights> blocks;
    std::vector<float> post_ln_w, post_ln_b;
    std::vector<float> mm0_w, mm0_b;  // [merged_dim, merged_dim]
    std::vector<float> mm2_w, mm2_b;  // [projection_dim, merged_dim]
  };

  Result<VisionFeatures> encode_image_vit(const DecodedImage& img) const;

  VisionConfig cfg_{};
  std::filesystem::path source_path_;
  int32_t proj_in_dim_ = 0;
  int32_t proj_out_dim_ = 0;
  std::vector<float> proj_weight_;  // [proj_out_dim_, proj_in_dim_]
  std::vector<float> proj_bias_;    // [proj_out_dim_]
  VitModel vit_;
};

}  // namespace aether
