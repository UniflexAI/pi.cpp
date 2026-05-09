#pragma once

namespace pi_cpp::backends::fastwam {

struct ActionDenoiseConfig {
  int layers = 30;
  int action_tokens = 32;
  int action_dim = 14;
  int hidden_dim = 1024;
  int attention_dim = 3072;
  int heads = 24;
  int head_dim = 128;
};

}  // namespace pi_cpp::backends::fastwam
