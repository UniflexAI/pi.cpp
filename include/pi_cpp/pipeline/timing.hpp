#pragma once

#include <chrono>

#include "pi_cpp/core/status.hpp"
#include "pi_cpp/pipeline/pipeline.hpp"

namespace pi_cpp {

struct TimedStatus {
  Status status;
  double elapsed_ms = 0.0;
};

inline TimedStatus RunOnceTimed(Pipeline& pipeline) {
  const auto start = std::chrono::steady_clock::now();
  Status status = pipeline.RunOnce();
  const auto end = std::chrono::steady_clock::now();
  const auto elapsed = std::chrono::duration<double, std::milli>(end - start).count();
  return {std::move(status), elapsed};
}

}  // namespace pi_cpp
