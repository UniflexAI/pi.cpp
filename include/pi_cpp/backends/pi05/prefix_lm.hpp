#pragma once

namespace pi_cpp::backends::pi05 {

struct PrefixLmConfig {
  int layers = 18;
  int hidden_dim = 2048;
  int mlp_dim = 16384;
  int heads = 8;
  int kv_heads = 1;
  int head_dim = 256;
  int prefix_tokens = 968;
};

}  // namespace pi_cpp::backends::pi05
