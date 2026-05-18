#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "pi_cpp/core/host_tensor.hpp"
#include "pi_cpp/core/status.hpp"
#include "pi_cpp/core/trt_engine.hpp"
#include "pi_cpp/runtime/smolvla_contract.hpp"
#include "pi_cpp/runtime/utils/tensorrt_runtime.hpp"

namespace pi_cpp {

struct SmolVlaStageTimers {
  runtime::CudaEventTimer prefix_embed;
  runtime::CudaEventTimer prefix_lm;
  runtime::CudaEventTimer suffix_loop;

  Status Init();
};

struct SmolVlaOfflineRequest {
  HostTensor camera1;
  HostTensor camera2;
  HostTensor camera3;
  HostTensor camera1_mask;
  HostTensor camera2_mask;
  HostTensor camera3_mask;
  HostTensor language_tokens;
  HostTensor language_masks;
  HostTensor state;
  HostTensor x_t;
  std::vector<float> action_mean;
  std::vector<float> action_std;
  int action_dim = smolvla::kDefaultActionDim;
  int steps = smolvla::kDefaultDenoiseSteps;
};

struct SmolVlaRunResult {
  double load_ms = 0.0;
  double infer_ms = 0.0;
  double prefix_embed_ms = 0.0;
  double prefix_lm_ms = 0.0;
  double suffix_loop_ms = 0.0;
  std::vector<int64_t> action_shape;
  std::vector<float> action;
};

class SmolVlaOfflineRunner {
 public:
  explicit SmolVlaOfflineRunner(std::filesystem::path engine_dir);
  ~SmolVlaOfflineRunner();

  SmolVlaOfflineRunner(SmolVlaOfflineRunner&&) = delete;
  SmolVlaOfflineRunner& operator=(SmolVlaOfflineRunner&&) = delete;
  SmolVlaOfflineRunner(const SmolVlaOfflineRunner&) = delete;
  SmolVlaOfflineRunner& operator=(const SmolVlaOfflineRunner&) = delete;

  Status Load();
  Status RunOnce(const SmolVlaOfflineRequest& request, SmolVlaRunResult* result);

  [[nodiscard]] double load_ms() const;

 private:
  std::filesystem::path engine_dir_;
  double load_ms_ = 0.0;
  TrtEngine prefix_embed_;
  TrtEngine prefix_lm_;
  TrtEngine suffix_step_;
  runtime::StageWorkspace prefix_embed_workspace_;
  runtime::StageWorkspace prefix_lm_workspace_;
  runtime::StageWorkspace suffix_step_workspace_;
  runtime::StagePlan prefix_embed_plan_;
  runtime::StagePlan prefix_lm_plan_;
  runtime::StagePlan suffix_step_plan_;
  SmolVlaStageTimers timers_;
  runtime::CudaStream stream_;
  runtime::DeviceTensor camera1_;
  runtime::DeviceTensor camera2_;
  runtime::DeviceTensor camera3_;
  runtime::DeviceTensor camera1_mask_;
  runtime::DeviceTensor camera2_mask_;
  runtime::DeviceTensor camera3_mask_;
  runtime::DeviceTensor language_tokens_;
  runtime::DeviceTensor language_masks_;
  runtime::DeviceTensor state_;
  std::array<runtime::DeviceTensor, 2> x_t_buffers_;
  runtime::DeviceTensor timestep_;
  std::size_t suffix_x_t_input_index_ = 0;
  std::size_t suffix_x_t_next_output_index_ = 0;
};

Status RunSmolVlaOnce(const std::filesystem::path& engine_dir,
                      const SmolVlaOfflineRequest& request,
                      SmolVlaRunResult* result);

}  // namespace pi_cpp
