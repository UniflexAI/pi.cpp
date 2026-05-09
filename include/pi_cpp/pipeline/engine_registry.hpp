#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>

#include "pi_cpp/core/trt_engine.hpp"

namespace pi_cpp {

class EngineRegistry {
 public:
  Status Add(std::string name, std::filesystem::path path) {
    engines_.emplace(std::move(name), TrtEngine(std::move(path)));
    return Status::Ok();
  }

  [[nodiscard]] TrtEngine* Find(const std::string& name) {
    auto it = engines_.find(name);
    if (it == engines_.end()) return nullptr;
    return &it->second;
  }

  Status LoadAll() {
    for (auto& [name, engine] : engines_) {
      Status status = engine.Load();
      if (!status.ok()) return status;
    }
    return Status::Ok();
  }

 private:
  std::unordered_map<std::string, TrtEngine> engines_;
};

}  // namespace pi_cpp
