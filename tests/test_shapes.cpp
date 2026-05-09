#include "pi_cpp/backends/fastwam/fastwam_pipeline.hpp"
#include "pi_cpp/backends/pi05/pi05_pipeline.hpp"

int main() {
  pi_cpp::backends::pi05::Pi05Shapes pi;
  if (pi.PrefixTokens() != 968) return 1;
  if (pi.SuffixTokens() != 50) return 2;

  pi_cpp::backends::fastwam::FastWamShapes fastwam;
  if (fastwam.z0_video_tokens != 120) return 3;
  if (fastwam.action_tokens != 32) return 4;
  return 0;
}
