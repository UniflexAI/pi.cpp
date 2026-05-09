#pragma once

namespace pi_cpp::backends::pi05 {

struct SuffixDenoiseConfig {
  int layers = 18;
  int hidden_dim = 1024;
  int mlp_dim = 4096;
  int heads = 8;
  int kv_heads = 1;
  int head_dim = 256;
  int state_tokens = 0;
  int action_tokens = 50;
};

}  // namespace pi_cpp::backends::pi05
