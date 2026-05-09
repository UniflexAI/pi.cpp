#pragma once

namespace pi_cpp::backends::pi05 {

struct SiglipConfig {
  int cameras = 3;
  int image_height = 224;
  int image_width = 224;
  int patch_size = 14;
  int hidden_dim = 2048;

  [[nodiscard]] int TokensPerImage() const { return (image_height / patch_size) * (image_width / patch_size); }
};

}  // namespace pi_cpp::backends::pi05
