cmake_minimum_required(VERSION 3.22)
project(pi_cpp LANGUAGES CXX)

option(PI_CPP_BUILD_APPS "Build command-line apps" ON)
option(PI_CPP_BUILD_TESTS "Build lightweight tests" ON)
option(PI_CPP_BUILD_PYTHON "Build Python bindings" OFF)

add_library(pi_cpp_headers INTERFACE)
add_library(pi_cpp::headers ALIAS pi_cpp_headers)
target_compile_features(pi_cpp_headers INTERFACE cxx_std_20)
target_include_directories(pi_cpp_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_compile_options(pi_cpp_headers INTERFACE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Werror>
)

if(PI_CPP_BUILD_APPS)
  add_executable(pi-inspect apps/pi_inspect.cpp)
  target_link_libraries(pi-inspect PRIVATE pi_cpp::headers)

  add_executable(pi-run apps/pi_run.cpp)
  target_link_libraries(pi-run PRIVATE pi_cpp::headers)

  add_executable(pi-bench apps/pi_bench.cpp)
  target_link_libraries(pi-bench PRIVATE pi_cpp::headers)
endif()

if(PI_CPP_BUILD_TESTS)
  enable_testing()
  add_executable(test-shapes tests/test_shapes.cpp)
  target_link_libraries(test-shapes PRIVATE pi_cpp::headers)
  add_test(NAME shapes COMMAND test-shapes)
endif()

if(PI_CPP_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_native src/python/bindings.cpp)
  target_link_libraries(_native PRIVATE pi_cpp::headers)
  install(TARGETS _native LIBRARY DESTINATION pi_cpp)
endif()
