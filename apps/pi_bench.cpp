#include <iostream>

#include "pi_cpp/backends/pi05/pi05_pipeline.hpp"

int main() {
  pi_cpp::backends::pi05::Pi05Shapes shapes;
  std::cout << "pi.cpp pi05 benchmark skeleton\n";
  std::cout << "pi05_prefix_tokens=" << shapes.PrefixTokens() << " suffix_tokens=" << shapes.SuffixTokens()
            << "\n";
  return 0;
}
