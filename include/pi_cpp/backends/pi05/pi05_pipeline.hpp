#pragma once

#include <filesystem>
#include <string_view>

#include "pi_cpp/core/runtime_config.hpp"
#include "pi_cpp/pipeline/engine_registry.hpp"
#include "pi_cpp/pipeline/pipeline.hpp"

namespace pi_cpp::backends::pi05 {

struct Pi05Shapes {
  int cameras = 3;
  int image_tokens_per_camera = 256;
  int text_tokens = 200;
  int state_tokens = 0;
  int action_tokens = 50;
  int prefix_hidden = 2048;
  int suffix_hidden = 1024;

  [[nodiscard]] int PrefixTokens() const { return cameras * image_tokens_per_camera + text_tokens; }
  [[nodiscard]] int SuffixTokens() const { return state_tokens + action_tokens; }
};

class Pi05Pipeline final : public Pipeline {
 public:
  explicit Pi05Pipeline(RuntimeConfig config) : config_(std::move(config)) {
    const auto root = config_.asset_dir;
    registry_.Add("siglip", root / "siglip.engine");
    registry_.Add("prefix_lm", root / "prefix_lm.engine");
    registry_.Add("suffix_denoise", root / "suffix_denoise.engine");
  }

  [[nodiscard]] std::string_view name() const override { return "pi05"; }
  [[nodiscard]] const Pi05Shapes& shapes() const { return shapes_; }

  Status Load() override { return registry_.LoadAll(); }

  Status RunOnce() override {
    return Status::Unimplemented(
        "Pi05Pipeline::RunOnce skeleton: wire SigLIP, prefix LM, suffix denoise, and action postprocess");
  }

 private:
  RuntimeConfig config_;
  EngineRegistry registry_;
  Pi05Shapes shapes_;
};

}  // namespace pi_cpp::backends::pi05
