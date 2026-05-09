#pragma once

namespace pi_cpp::backends::fastwam {

struct VideoVaeConfig {
  int latent_channels = 48;
  int latent_height = 24;
  int latent_width = 20;
};

}  // namespace pi_cpp::backends::fastwam
