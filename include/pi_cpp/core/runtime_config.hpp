#pragma once

#include <filesystem>

namespace pi_cpp {

struct RuntimeConfig {
  std::filesystem::path asset_dir = "assets/pi05_aloha";
  int batch_size = 1;
  int denoise_steps = 10;
};

}  // namespace pi_cpp
