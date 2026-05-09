#pragma once

#include <chrono>
#include <string>
#include <utility>

#include "pi_cpp/backends/pi05/pi05_pipeline.hpp"
#include "pi_cpp/core/runtime_config.hpp"
#include "pi_cpp/core/status.hpp"
#include "pi_cpp/pipeline/timing.hpp"

namespace pi_cpp {

struct Pi05RunResult {
  bool ok = false;
  std::string stage;
  double load_ms = 0.0;
  double run_once_ms = 0.0;
  int status_code = 0;
  std::string message;
};

inline Pi05RunResult RunPi05Once(RuntimeConfig config) {
  backends::pi05::Pi05Pipeline pipeline(std::move(config));

  const auto load_start = std::chrono::steady_clock::now();
  Status load_status = pipeline.Load();
  const auto load_end = std::chrono::steady_clock::now();

  Pi05RunResult result;
  result.load_ms = std::chrono::duration<double, std::milli>(load_end - load_start).count();

  if (!load_status.ok()) {
    result.ok = false;
    result.stage = "load";
    result.status_code = static_cast<int>(load_status.code());
    result.message = load_status.message();
    return result;
  }

  TimedStatus timed = RunOnceTimed(pipeline);
  result.ok = timed.status.ok();
  result.stage = "run_once";
  result.run_once_ms = timed.elapsed_ms;
  result.status_code = static_cast<int>(timed.status.code());
  result.message = timed.status.message();
  return result;
}

}  // namespace pi_cpp
