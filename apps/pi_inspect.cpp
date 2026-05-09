#include <iostream>

#include "pi_cpp/backends/fastwam/fastwam_pipeline.hpp"
#include "pi_cpp/backends/pi05/pi05_pipeline.hpp"

int main() {
  pi_cpp::backends::pi05::Pi05Shapes pi;
  pi_cpp::backends::fastwam::FastWamShapes fastwam;

  std::cout << "pi05 prefix tokens: " << pi.PrefixTokens() << "\n";
  std::cout << "pi05 suffix tokens: " << pi.SuffixTokens() << "\n";
  std::cout << "fastwam z0 video tokens: " << fastwam.z0_video_tokens << "\n";
  std::cout << "fastwam action tokens: " << fastwam.action_tokens << "\n";
  return 0;
}
