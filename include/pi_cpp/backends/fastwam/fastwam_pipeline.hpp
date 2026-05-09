#pragma once

#include <string_view>

#include "pi_cpp/core/runtime_config.hpp"
#include "pi_cpp/core/status.hpp"
#include "pi_cpp/pipeline/pipeline.hpp"

namespace pi_cpp::backends::fastwam {

struct FastWamShapes {
  int z0_video_tokens = 120;
  int full_video_tokens = 1080;
  int action_tokens = 32;
  int video_hidden = 3072;
  int action_hidden = 1024;
};

class FastWamPipeline final : public Pipeline {
 public:
  explicit FastWamPipeline(RuntimeConfig config) : config_(std::move(config)) {}

  [[nodiscard]] std::string_view name() const override { return "fastwam"; }
  [[nodiscard]] const FastWamShapes& shapes() const { return shapes_; }

  Status Load() override { return Status::Unimplemented("FastWAM backend is reserved for a follow-up PR"); }
  Status RunOnce() override { return Status::Unimplemented("FastWAM backend is reserved for a follow-up PR"); }

 private:
  RuntimeConfig config_;
  FastWamShapes shapes_;
};

}  // namespace pi_cpp::backends::fastwam
