#pragma once

#include <string>
#include <vector>

namespace pi_cpp::backends::pi05 {

class Tokenizer {
 public:
  std::vector<int> EncodePadded(const std::string& prompt, int max_tokens) const {
    (void)prompt;
    return std::vector<int>(static_cast<std::size_t>(max_tokens), 0);
  }
};

}  // namespace pi_cpp::backends::pi05
