#pragma once

#include "pi_cpp/core/status.hpp"
#include "pi_cpp/pipeline/pipeline.hpp"

namespace pi_cpp {

inline Status RunPipeline(Pipeline& pipeline) {
  Status status = pipeline.Load();
  if (!status.ok()) return status;
  return pipeline.RunOnce();
}

}  // namespace pi_cpp
