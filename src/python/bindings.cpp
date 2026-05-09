#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

#include "pi_cpp/pipeline/pi05_api.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_native, m) {
  py::class_<pi_cpp::Pi05RunResult>(m, "Pi05Result")
      .def_readonly("ok", &pi_cpp::Pi05RunResult::ok)
      .def_readonly("stage", &pi_cpp::Pi05RunResult::stage)
      .def_readonly("load_ms", &pi_cpp::Pi05RunResult::load_ms)
      .def_readonly("run_once_ms", &pi_cpp::Pi05RunResult::run_once_ms)
      .def_readonly("status_code", &pi_cpp::Pi05RunResult::status_code)
      .def_readonly("message", &pi_cpp::Pi05RunResult::message)
      .def("to_dict", [](const pi_cpp::Pi05RunResult& result) {
        py::dict out;
        out["ok"] = result.ok;
        out["stage"] = result.stage;
        out["load_ms"] = result.load_ms;
        out["run_once_ms"] = result.run_once_ms;
        out["status_code"] = result.status_code;
        out["message"] = result.message;
        return out;
      });

  m.def(
      "run_pi05_once",
      [](const std::filesystem::path& asset_dir, int denoise_steps) {
        pi_cpp::RuntimeConfig config;
        config.asset_dir = asset_dir;
        config.denoise_steps = denoise_steps;
        return pi_cpp::RunPi05Once(std::move(config));
      },
      py::arg("asset_dir") = std::filesystem::path("assets/pi05_aloha"), py::arg("denoise_steps") = 10);
}
