#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "pi_cpp/core/status.hpp"
#include "pi_cpp/core/tensor.hpp"

namespace pi_cpp {

class TrtEngine {
 public:
  TrtEngine() = default;
  explicit TrtEngine(std::filesystem::path path) : path_(std::move(path)) {}

  [[nodiscard]] const std::filesystem::path& path() const { return path_; }
  [[nodiscard]] const std::vector<TensorSpec>& inputs() const { return inputs_; }
  [[nodiscard]] const std::vector<TensorSpec>& outputs() const { return outputs_; }

  Status Load() {
    if (path_.empty()) return Status::InvalidArgument("TensorRT engine path is empty");
    if (!std::filesystem::exists(path_)) {
      return Status::NotFound("TensorRT engine not found: " + path_.string());
    }
    return Status::Ok();
  }

  Status Enqueue(std::span<const TensorView> inputs, std::span<TensorView> outputs) {
    (void)inputs;
    (void)outputs;
    return Status::Unimplemented("TrtEngine::Enqueue is a skeleton placeholder");
  }

 private:
  std::filesystem::path path_;
  std::vector<TensorSpec> inputs_;
  std::vector<TensorSpec> outputs_;
};

}  // namespace pi_cpp
