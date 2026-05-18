#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pi_cpp/runtime/fastwam_offline.hpp"
#include "pi_cpp/runtime/pi05_offline.hpp"
#include "pi_cpp/runtime/smolvla_offline.hpp"

namespace py = pybind11;

namespace {

bool IsCContiguous(const py::buffer_info& info) {
  py::ssize_t expected_stride = static_cast<py::ssize_t>(info.itemsize);
  for (py::ssize_t index = static_cast<py::ssize_t>(info.ndim) - 1; index >= 0; --index) {
    if (info.shape[static_cast<std::size_t>(index)] == 0) return true;
    if (info.strides[static_cast<std::size_t>(index)] != expected_stride) return false;
    expected_stride *= info.shape[static_cast<std::size_t>(index)];
  }
  return true;
}

pi_cpp::DType DTypeFromBuffer(const py::buffer_info& info) {
  if (info.format == py::format_descriptor<float>::format()) return pi_cpp::DType::kFloat32;
  if (info.format == py::format_descriptor<std::int32_t>::format()) return pi_cpp::DType::kInt32;
  if (info.format == py::format_descriptor<std::int64_t>::format()) return pi_cpp::DType::kInt64;
  if (info.format == py::format_descriptor<bool>::format()) return pi_cpp::DType::kBool;
  if (info.itemsize == 4 && (info.format == "i" || info.format == "l")) return pi_cpp::DType::kInt32;
  if (info.itemsize == 8 && (info.format == "q" || info.format == "l")) return pi_cpp::DType::kInt64;
  if (info.itemsize == 2) return pi_cpp::DType::kFloat16;
  throw std::invalid_argument("unsupported numpy dtype format for pi.cpp tensor: " + info.format);
}

pi_cpp::HostTensor HostTensorFromArray(const std::string& name, const py::array& array) {
  py::buffer_info info = array.request();
  if (!IsCContiguous(info)) throw std::invalid_argument("numpy array is not C-contiguous: " + name);

  pi_cpp::HostTensor tensor;
  tensor.name = name;
  tensor.dtype = DTypeFromBuffer(info);
  tensor.shape.dims.reserve(static_cast<std::size_t>(info.ndim));
  std::size_t bytes = static_cast<std::size_t>(info.itemsize);
  for (py::ssize_t dim : info.shape) {
    tensor.shape.dims.push_back(dim);
    bytes *= static_cast<std::size_t>(dim);
  }
  tensor.data.resize(bytes);
  std::memcpy(tensor.data.data(), info.ptr, bytes);
  return tensor;
}

py::array DictArray(const py::dict& tensors, const char* name) {
  if (!tensors.contains(name)) throw std::invalid_argument(std::string("missing tensor: ") + name);
  return py::cast<py::array>(tensors[py::str(name)]);
}

std::vector<float> FloatVectorFromArray(const py::array_t<float, py::array::c_style | py::array::forcecast>& array) {
  py::buffer_info info = array.request();
  const auto count = static_cast<std::size_t>(info.size);
  std::vector<float> values(count);
  std::memcpy(values.data(), info.ptr, count * sizeof(float));
  return values;
}

py::dict ResultToDict(const pi_cpp::Pi05RunResult& result) {
  py::dict out;
  out["load_ms"] = result.load_ms;
  out["infer_ms"] = result.infer_ms;
  out["prefix_embed_ms"] = result.prefix_embed_ms;
  out["prefix_lm_ms"] = result.prefix_lm_ms;
  out["suffix_loop_ms"] = result.suffix_loop_ms;
  out["action_shape"] = result.action_shape;
  out["action_size"] = result.action.size();
  return out;
}

py::dict ResultToDict(const pi_cpp::FastWamRunResult& result) {
  py::dict out;
  out["load_ms"] = result.load_ms;
  out["infer_ms"] = result.infer_ms;
  out["vae_image_encoder_ms"] = result.vae_image_encoder_ms;
  out["video_prefill_ms"] = result.video_prefill_ms;
  out["action_loop_ms"] = result.action_loop_ms;
  out["action_decode_ms"] = result.action_decode_ms;
  out["kv_direct"] = result.kv_direct;
  out["kv_cast"] = result.kv_cast;
  out["action_shape"] = result.action_shape;
  out["action_size"] = result.action.size();
  return out;
}

py::dict ResultToDict(const pi_cpp::SmolVlaRunResult& result) {
  py::dict out;
  out["load_ms"] = result.load_ms;
  out["infer_ms"] = result.infer_ms;
  out["prefix_embed_ms"] = result.prefix_embed_ms;
  out["prefix_lm_ms"] = result.prefix_lm_ms;
  out["suffix_loop_ms"] = result.suffix_loop_ms;
  out["action_shape"] = result.action_shape;
  out["action_size"] = result.action.size();
  return out;
}

void ThrowIfError(const pi_cpp::Status& status) {
  if (!status.ok()) throw std::runtime_error(status.message());
}

pi_cpp::SmolVlaOfflineRequest SmolVlaRequestFromPy(
    const py::dict& tensors,
    const py::array_t<float, py::array::c_style | py::array::forcecast>& action_mean,
    const py::array_t<float, py::array::c_style | py::array::forcecast>& action_std,
    int steps,
    int action_dim) {
  pi_cpp::SmolVlaOfflineRequest request;
  request.camera1 = HostTensorFromArray("camera1", DictArray(tensors, "camera1"));
  request.camera2 = HostTensorFromArray("camera2", DictArray(tensors, "camera2"));
  request.camera3 = HostTensorFromArray("camera3", DictArray(tensors, "camera3"));
  request.camera1_mask = HostTensorFromArray("camera1_mask", DictArray(tensors, "camera1_mask"));
  request.camera2_mask = HostTensorFromArray("camera2_mask", DictArray(tensors, "camera2_mask"));
  request.camera3_mask = HostTensorFromArray("camera3_mask", DictArray(tensors, "camera3_mask"));
  request.language_tokens = HostTensorFromArray("language_tokens", DictArray(tensors, "language_tokens"));
  request.language_masks = HostTensorFromArray("language_masks", DictArray(tensors, "language_masks"));
  request.state = HostTensorFromArray("state", DictArray(tensors, "state"));
  request.x_t = HostTensorFromArray("x_t", DictArray(tensors, "x_t"));
  request.action_mean = FloatVectorFromArray(action_mean);
  request.action_std = FloatVectorFromArray(action_std);
  request.steps = steps;
  request.action_dim = action_dim;
  return request;
}

}  // namespace

PYBIND11_MODULE(_native, m) {
  py::class_<pi_cpp::Pi05RunResult>(m, "Pi05Result")
      .def_readonly("load_ms", &pi_cpp::Pi05RunResult::load_ms)
      .def_readonly("infer_ms", &pi_cpp::Pi05RunResult::infer_ms)
      .def_readonly("prefix_embed_ms", &pi_cpp::Pi05RunResult::prefix_embed_ms)
      .def_readonly("prefix_lm_ms", &pi_cpp::Pi05RunResult::prefix_lm_ms)
      .def_readonly("suffix_loop_ms", &pi_cpp::Pi05RunResult::suffix_loop_ms)
      .def_readonly("action_shape", &pi_cpp::Pi05RunResult::action_shape)
      .def_readonly("action", &pi_cpp::Pi05RunResult::action)
      .def("to_dict", py::overload_cast<const pi_cpp::Pi05RunResult&>(&ResultToDict));

  py::class_<pi_cpp::Pi05OfflineRunner>(m, "Pi05OfflineRunner")
      .def(py::init<std::filesystem::path>())
      .def("load", [](pi_cpp::Pi05OfflineRunner& runner) {
        ThrowIfError(runner.Load());
        return runner.load_ms();
      })
      .def("run_once", [](pi_cpp::Pi05OfflineRunner& runner, const py::dict& tensors,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& action_min,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& action_max, int steps,
                          int action_dim) {
        pi_cpp::Pi05OfflineRequest request;
        request.image = HostTensorFromArray("image", DictArray(tensors, "image"));
        request.tokens = HostTensorFromArray("tokens", DictArray(tensors, "tokens"));
        request.attention_mask = HostTensorFromArray("attention_mask", DictArray(tensors, "attention_mask"));
        request.x_t = HostTensorFromArray("x_t", DictArray(tensors, "x_t"));
        request.action_min = FloatVectorFromArray(action_min);
        request.action_max = FloatVectorFromArray(action_max);
        request.steps = steps;
        request.action_dim = action_dim;
        request.dt = -1.0F / static_cast<float>(steps);
        pi_cpp::Pi05RunResult result;
        ThrowIfError(runner.RunOnce(request, &result));
        return result;
      });

  m.def(
      "run_pi05_once",
      [](const std::filesystem::path& engine_dir, const py::dict& tensors,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& action_min,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& action_max, int steps,
         int action_dim) {
        pi_cpp::Pi05OfflineRequest request;
        request.image = HostTensorFromArray("image", DictArray(tensors, "image"));
        request.tokens = HostTensorFromArray("tokens", DictArray(tensors, "tokens"));
        request.attention_mask = HostTensorFromArray("attention_mask", DictArray(tensors, "attention_mask"));
        request.x_t = HostTensorFromArray("x_t", DictArray(tensors, "x_t"));
        request.action_min = FloatVectorFromArray(action_min);
        request.action_max = FloatVectorFromArray(action_max);
        request.steps = steps;
        request.action_dim = action_dim;
        request.dt = -1.0F / static_cast<float>(steps);
        pi_cpp::Pi05RunResult result;
        ThrowIfError(pi_cpp::RunPi05Once(engine_dir, request, &result));
        return result;
      },
      py::arg("engine_dir") = std::filesystem::path("assets/pi05_aloha/engines"), py::arg("tensors"),
      py::arg("action_min"), py::arg("action_max"), py::arg("steps") = 10, py::arg("action_dim") = 14);

  py::class_<pi_cpp::FastWamRunResult>(m, "FastWamResult")
      .def_readonly("load_ms", &pi_cpp::FastWamRunResult::load_ms)
      .def_readonly("infer_ms", &pi_cpp::FastWamRunResult::infer_ms)
      .def_readonly("vae_image_encoder_ms", &pi_cpp::FastWamRunResult::vae_image_encoder_ms)
      .def_readonly("video_prefill_ms", &pi_cpp::FastWamRunResult::video_prefill_ms)
      .def_readonly("action_loop_ms", &pi_cpp::FastWamRunResult::action_loop_ms)
      .def_readonly("action_decode_ms", &pi_cpp::FastWamRunResult::action_decode_ms)
      .def_readonly("kv_direct", &pi_cpp::FastWamRunResult::kv_direct)
      .def_readonly("kv_cast", &pi_cpp::FastWamRunResult::kv_cast)
      .def_readonly("action_shape", &pi_cpp::FastWamRunResult::action_shape)
      .def_readonly("action", &pi_cpp::FastWamRunResult::action)
      .def("to_dict", py::overload_cast<const pi_cpp::FastWamRunResult&>(&ResultToDict));

  py::class_<pi_cpp::FastWamOfflineRunner>(m, "FastWamOfflineRunner")
      .def(py::init<std::filesystem::path>())
      .def("load", [](pi_cpp::FastWamOfflineRunner& runner) {
        ThrowIfError(runner.Load());
        return runner.load_ms();
      })
      .def("run_once", [](pi_cpp::FastWamOfflineRunner& runner, const py::dict& tensors,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& scheduler_deltas,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& action_mean,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& action_std, int steps,
                          int action_dim) {
        pi_cpp::FastWamOfflineRequest request;
        request.input_image = HostTensorFromArray("input_image", DictArray(tensors, "input_image"));
        request.context = HostTensorFromArray("context", DictArray(tensors, "context"));
        request.context_mask = HostTensorFromArray("context_mask", DictArray(tensors, "context_mask"));
        request.latents_action = HostTensorFromArray("latents_action", DictArray(tensors, "latents_action"));
        request.timestep_action = HostTensorFromArray("timestep_action", DictArray(tensors, "timestep_action"));
        request.scheduler_deltas = FloatVectorFromArray(scheduler_deltas);
        request.action_mean = FloatVectorFromArray(action_mean);
        request.action_std = FloatVectorFromArray(action_std);
        request.steps = steps;
        request.action_dim = action_dim;
        pi_cpp::FastWamRunResult result;
        ThrowIfError(runner.RunOnce(request, &result));
        return result;
      });

  m.def(
      "run_fastwam_once",
      [](const std::filesystem::path& engine_dir, const py::dict& tensors,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& scheduler_deltas,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& action_mean,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& action_std, int steps,
         int action_dim) {
        pi_cpp::FastWamOfflineRequest request;
        request.input_image = HostTensorFromArray("input_image", DictArray(tensors, "input_image"));
        request.context = HostTensorFromArray("context", DictArray(tensors, "context"));
        request.context_mask = HostTensorFromArray("context_mask", DictArray(tensors, "context_mask"));
        request.latents_action = HostTensorFromArray("latents_action", DictArray(tensors, "latents_action"));
        request.timestep_action = HostTensorFromArray("timestep_action", DictArray(tensors, "timestep_action"));
        request.scheduler_deltas = FloatVectorFromArray(scheduler_deltas);
        request.action_mean = FloatVectorFromArray(action_mean);
        request.action_std = FloatVectorFromArray(action_std);
        request.steps = steps;
        request.action_dim = action_dim;
        pi_cpp::FastWamRunResult result;
        ThrowIfError(pi_cpp::RunFastWamOnce(engine_dir, request, &result));
        return result;
      },
      py::arg("engine_dir") = std::filesystem::path("assets/fastwam_robotwin/engines"), py::arg("tensors"),
      py::arg("scheduler_deltas"), py::arg("action_mean"), py::arg("action_std"), py::arg("steps") = 10,
      py::arg("action_dim") = 14);

  py::class_<pi_cpp::SmolVlaRunResult>(m, "SmolVlaResult")
      .def_readonly("load_ms", &pi_cpp::SmolVlaRunResult::load_ms)
      .def_readonly("infer_ms", &pi_cpp::SmolVlaRunResult::infer_ms)
      .def_readonly("prefix_embed_ms", &pi_cpp::SmolVlaRunResult::prefix_embed_ms)
      .def_readonly("prefix_lm_ms", &pi_cpp::SmolVlaRunResult::prefix_lm_ms)
      .def_readonly("suffix_loop_ms", &pi_cpp::SmolVlaRunResult::suffix_loop_ms)
      .def_readonly("action_shape", &pi_cpp::SmolVlaRunResult::action_shape)
      .def_readonly("action", &pi_cpp::SmolVlaRunResult::action)
      .def("to_dict", py::overload_cast<const pi_cpp::SmolVlaRunResult&>(&ResultToDict));

  py::class_<pi_cpp::SmolVlaOfflineRunner>(m, "SmolVlaOfflineRunner")
      .def(py::init<std::filesystem::path>())
      .def("load", [](pi_cpp::SmolVlaOfflineRunner& runner) {
        ThrowIfError(runner.Load());
        return runner.load_ms();
      })
      .def("run_once", [](pi_cpp::SmolVlaOfflineRunner& runner, const py::dict& tensors,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& action_mean,
                          const py::array_t<float, py::array::c_style | py::array::forcecast>& action_std, int steps,
                          int action_dim) {
        pi_cpp::SmolVlaRunResult result;
        ThrowIfError(runner.RunOnce(SmolVlaRequestFromPy(tensors, action_mean, action_std, steps, action_dim), &result));
        return result;
      });

  m.def(
      "run_smolvla_once",
      [](const std::filesystem::path& engine_dir, const py::dict& tensors,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& action_mean,
         const py::array_t<float, py::array::c_style | py::array::forcecast>& action_std, int steps,
         int action_dim) {
        pi_cpp::SmolVlaRunResult result;
        ThrowIfError(pi_cpp::RunSmolVlaOnce(
            engine_dir, SmolVlaRequestFromPy(tensors, action_mean, action_std, steps, action_dim), &result));
        return result;
      },
      py::arg("engine_dir") = std::filesystem::path("assets/smolvla_base/engines"), py::arg("tensors"),
      py::arg("action_mean"), py::arg("action_std"), py::arg("steps") = 10, py::arg("action_dim") = 6);
}
