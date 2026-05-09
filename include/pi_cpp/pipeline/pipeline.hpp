#pragma once

#include <string_view>

#include "pi_cpp/core/status.hpp"

namespace pi_cpp {

class Pipeline {
 public:
  virtual ~Pipeline() = default;
  [[nodiscard]] virtual std::string_view name() const = 0;
  virtual Status Load() = 0;
  virtual Status RunOnce() = 0;
};

}  // namespace pi_cpp
