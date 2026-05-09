#include <iostream>
#include <string>

#include "pi_cpp/backends/pi05/pi05_pipeline.hpp"
#include "pi_cpp/pipeline/timing.hpp"

int main(int argc, char** argv) {
  pi_cpp::RuntimeConfig config;
  bool json = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--json") {
      json = true;
    } else if (arg == "--asset-dir") {
      if (i + 1 >= argc) {
        std::cerr << "--asset-dir requires a value\n";
        return static_cast<int>(pi_cpp::StatusCode::kInvalidArgument);
      }
      config.asset_dir = argv[++i];
    } else if (arg == "--denoise-steps") {
      if (i + 1 >= argc) {
        std::cerr << "--denoise-steps requires a value\n";
        return static_cast<int>(pi_cpp::StatusCode::kInvalidArgument);
      }
      config.denoise_steps = std::stoi(argv[++i]);
    } else {
      // Backward-compatible shorthand: first positional arg is asset_dir.
      config.asset_dir = arg;
    }
  }

  pi_cpp::backends::pi05::Pi05Pipeline pipeline(config);
  pi_cpp::Status load_status = pipeline.Load();
  if (!load_status.ok()) {
    if (json) {
      std::cout << "{\"ok\":false,\"stage\":\"load\",\"run_once_ms\":0.0,\"message\":\""
                << load_status.message() << "\"}\n";
    } else {
      std::cerr << load_status.message() << "\n";
    }
    return static_cast<int>(load_status.code());
  }

  pi_cpp::TimedStatus timed = pi_cpp::RunOnceTimed(pipeline);
  if (json) {
    std::cout << "{\"ok\":" << (timed.status.ok() ? "true" : "false")
              << ",\"stage\":\"run_once\",\"run_once_ms\":" << timed.elapsed_ms
              << ",\"message\":\"" << timed.status.message() << "\"}\n";
  } else {
    std::cout << "run_once_ms=" << timed.elapsed_ms << "\n";
    if (!timed.status.ok()) std::cerr << timed.status.message() << "\n";
  }
  return static_cast<int>(timed.status.code());
}
