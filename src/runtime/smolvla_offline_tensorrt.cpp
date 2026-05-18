#include "pi_cpp/runtime/smolvla_offline.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "pi_cpp/core/status.hpp"
#include "pi_cpp/core/tensor.hpp"
#include "pi_cpp/core/trt_engine.hpp"
#include "pi_cpp/runtime/smolvla_contract.hpp"
#include "pi_cpp/runtime/utils/tensorrt_runtime.hpp"

namespace pi_cpp {

namespace {

using runtime::DeviceTensor;
using runtime::StagePlan;
using runtime::StageWorkspace;

Status ValidateSmolVlaRequest(const SmolVlaOfflineRequest& request) {
  if (request.steps <= 0) return Status::InvalidArgument("SmolVLA steps must be positive");
  if (request.action_dim <= 0) return Status::InvalidArgument("SmolVLA action_dim must be positive");
  if (request.camera1.data.empty()) return Status::InvalidArgument("SmolVLA request is missing camera1 tensor data");
  if (request.camera2.data.empty()) return Status::InvalidArgument("SmolVLA request is missing camera2 tensor data");
  if (request.camera3.data.empty()) return Status::InvalidArgument("SmolVLA request is missing camera3 tensor data");
  if (request.camera1_mask.data.empty()) {
    return Status::InvalidArgument("SmolVLA request is missing camera1_mask tensor data");
  }
  if (request.camera2_mask.data.empty()) {
    return Status::InvalidArgument("SmolVLA request is missing camera2_mask tensor data");
  }
  if (request.camera3_mask.data.empty()) {
    return Status::InvalidArgument("SmolVLA request is missing camera3_mask tensor data");
  }
  if (request.language_tokens.data.empty()) {
    return Status::InvalidArgument("SmolVLA request is missing language_tokens tensor data");
  }
  if (request.language_masks.data.empty()) {
    return Status::InvalidArgument("SmolVLA request is missing language_masks tensor data");
  }
  if (request.state.data.empty()) return Status::InvalidArgument("SmolVLA request is missing state tensor data");
  if (request.x_t.data.empty()) return Status::InvalidArgument("SmolVLA request is missing x_t tensor data");
  if (request.action_mean.size() < static_cast<std::size_t>(request.action_dim)) {
    return Status::InvalidArgument("SmolVLA action_mean is smaller than action_dim");
  }
  if (request.action_std.size() < static_cast<std::size_t>(request.action_dim)) {
    return Status::InvalidArgument("SmolVLA action_std is smaller than action_dim");
  }
  return Status::Ok();
}

float HalfBitsToFloat(std::uint16_t half) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(half & 0x8000U)) << 16;
  std::uint32_t exponent = (half >> 10) & 0x1FU;
  std::uint32_t mantissa = half & 0x03FFU;

  std::uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      exponent = 1;
      while ((mantissa & 0x0400U) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x03FFU;
      const std::uint32_t float_exponent = exponent + (127 - 15);
      bits = sign | (float_exponent << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000U | (mantissa << 13);
  } else {
    const std::uint32_t float_exponent = exponent + (127 - 15);
    bits = sign | (float_exponent << 23) | (mantissa << 13);
  }

  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Status CopyDeviceTensorToFloatVector(const DeviceTensor& tensor, cudaStream_t stream, std::vector<float>* values) {
  const auto elements = static_cast<std::size_t>(tensor.spec.shape.NumElements());
  values->assign(elements, 0.0F);
  if (tensor.spec.dtype == DType::kFloat32) {
    RETURN_IF_ERROR(runtime::CopyDeviceToHost(tensor, values->data(), tensor.spec.NumBytes(), stream));
    return runtime::CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize failed for " + tensor.spec.name);
  }
  if (tensor.spec.dtype == DType::kFloat16) {
    std::vector<std::uint16_t> half_values(elements);
    RETURN_IF_ERROR(runtime::CopyDeviceToHost(tensor, half_values.data(), tensor.spec.NumBytes(), stream));
    RETURN_IF_ERROR(runtime::CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize failed for " + tensor.spec.name));
    for (std::size_t index = 0; index < elements; ++index) (*values)[index] = HalfBitsToFloat(half_values[index]);
    return Status::Ok();
  }
  return Status::InvalidArgument("unsupported tensor dtype for float decode: " + tensor.spec.name);
}

Status DecodeAction(const DeviceTensor& x_t,
                    const SmolVlaOfflineRequest& request,
                    cudaStream_t stream,
                    std::vector<float>* action) {
  if (x_t.spec.shape.dims.size() != 3) return Status::InvalidArgument("SmolVLA final x_t must have rank 3");
  const int64_t batch = x_t.spec.shape.dims[0];
  const int64_t horizon = x_t.spec.shape.dims[1];
  const int64_t latent_dim = x_t.spec.shape.dims[2];
  if (request.action_dim > latent_dim) return Status::InvalidArgument("SmolVLA action_dim exceeds x_t latent dim");

  std::vector<float> normalized;
  RETURN_IF_ERROR(CopyDeviceTensorToFloatVector(x_t, stream, &normalized));

  action->assign(static_cast<std::size_t>(batch * horizon * request.action_dim), 0.0F);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < horizon; ++t) {
      for (int d = 0; d < request.action_dim; ++d) {
        const auto raw_index = static_cast<std::size_t>((b * horizon + t) * latent_dim + d);
        const auto out_index = static_cast<std::size_t>((b * horizon + t) * request.action_dim + d);
        (*action)[out_index] =
            normalized[raw_index] * request.action_std[static_cast<std::size_t>(d)] +
            request.action_mean[static_cast<std::size_t>(d)];
      }
    }
  }
  return Status::Ok();
}

Status RunSmolVlaStages(TrtEngine& prefix_embed,
                        TrtEngine& prefix_lm,
                        TrtEngine& suffix_step,
                        std::array<DeviceTensor, 2>* x_t_buffers,
                        DeviceTensor* timestep,
                        StagePlan* prefix_embed_plan,
                        StagePlan* prefix_lm_plan,
                        StagePlan* suffix_step_plan,
                        StageWorkspace* prefix_embed_workspace,
                        StageWorkspace* prefix_lm_workspace,
                        StageWorkspace* suffix_step_workspace,
                        SmolVlaStageTimers* timers,
                        std::size_t suffix_x_t_input_index,
                        std::size_t suffix_x_t_next_output_index,
                        cudaStream_t stream,
                        const SmolVlaOfflineRequest& request,
                        SmolVlaRunResult* result) {
  RETURN_IF_ERROR(timers->prefix_embed.Start(stream));
  RETURN_IF_ERROR(runtime::RunStage(prefix_embed, prefix_embed_plan, prefix_embed_workspace, stream));
  RETURN_IF_ERROR(timers->prefix_embed.Stop(stream));

  RETURN_IF_ERROR(timers->prefix_lm.Start(stream));
  RETURN_IF_ERROR(runtime::RunStage(prefix_lm, prefix_lm_plan, prefix_lm_workspace, stream));
  RETURN_IF_ERROR(timers->prefix_lm.Stop(stream));

  DeviceTensor* current_x_t = &(*x_t_buffers)[0];
  DeviceTensor* next_x_t = &(*x_t_buffers)[1];

  RETURN_IF_ERROR(timers->suffix_loop.Start(stream));
  for (int step = 0; step < request.steps; ++step) {
    const float time = 1.0F - static_cast<float>(step) / static_cast<float>(request.steps);
    RETURN_IF_ERROR(runtime::SetFloat32Scalar(timestep, time, stream));

    suffix_step_plan->input_views[suffix_x_t_input_index] = current_x_t->view();
    suffix_step_workspace->output_views[suffix_x_t_next_output_index] = next_x_t->view();

    RETURN_IF_ERROR(runtime::RunStage(suffix_step, suffix_step_plan, suffix_step_workspace, stream));
    std::swap(current_x_t, next_x_t);
  }
  RETURN_IF_ERROR(timers->suffix_loop.Stop(stream));

  RETURN_IF_ERROR(DecodeAction(*current_x_t, request, stream, &result->action));
  RETURN_IF_ERROR(timers->prefix_embed.ElapsedMs(&result->prefix_embed_ms));
  RETURN_IF_ERROR(timers->prefix_lm.ElapsedMs(&result->prefix_lm_ms));
  RETURN_IF_ERROR(timers->suffix_loop.ElapsedMs(&result->suffix_loop_ms));
  result->action_shape = {current_x_t->spec.shape.dims[0], current_x_t->spec.shape.dims[1], request.action_dim};
  return Status::Ok();
}

}  // namespace

Status SmolVlaStageTimers::Init() {
  RETURN_IF_ERROR(prefix_embed.Init(std::string(smolvla::kPrefixEmbedStage)));
  RETURN_IF_ERROR(prefix_lm.Init(std::string(smolvla::kPrefixLmStage)));
  return suffix_loop.Init(std::string(smolvla::kSuffixLoopStage));
}

SmolVlaOfflineRunner::SmolVlaOfflineRunner(std::filesystem::path engine_dir)
    : engine_dir_(std::move(engine_dir)),
      prefix_embed_(engine_dir_ / std::string(smolvla::kPrefixEmbedEngine)),
      prefix_lm_(engine_dir_ / std::string(smolvla::kPrefixLmEngine)),
      suffix_step_(engine_dir_ / std::string(smolvla::kSuffixStepEngine)) {}

SmolVlaOfflineRunner::~SmolVlaOfflineRunner() = default;

Status SmolVlaOfflineRunner::Load() {
  auto start = std::chrono::steady_clock::now();
  RETURN_IF_ERROR(runtime::LoadEngine(&prefix_embed_));
  RETURN_IF_ERROR(runtime::LoadEngine(&prefix_lm_));
  RETURN_IF_ERROR(runtime::LoadEngine(&suffix_step_));

  RETURN_IF_ERROR(runtime::PrepareStageWorkspace(prefix_embed_, &prefix_embed_workspace_));
  RETURN_IF_ERROR(runtime::PrepareStageWorkspace(prefix_lm_, &prefix_lm_workspace_));
  RETURN_IF_ERROR(runtime::PrepareStageWorkspace(suffix_step_, &suffix_step_workspace_));
  RETURN_IF_ERROR(timers_.Init());
  RETURN_IF_ERROR(stream_.Init());

  const auto* camera1_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kCamera1);
  const auto* camera2_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kCamera2);
  const auto* camera3_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kCamera3);
  const auto* camera1_mask_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kCamera1Mask);
  const auto* camera2_mask_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kCamera2Mask);
  const auto* camera3_mask_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kCamera3Mask);
  const auto* language_tokens_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kLanguageTokens);
  const auto* language_masks_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kLanguageMasks);
  const auto* state_spec = FindTensorSpec(prefix_embed_.inputs(), smolvla::kState);
  const auto* x_t_spec = FindTensorSpec(suffix_step_.inputs(), smolvla::kSuffixStepInputXT);
  const auto* timestep_spec = FindTensorSpec(suffix_step_.inputs(), smolvla::kSuffixStepInputTimestep);
  if (camera1_spec == nullptr || camera2_spec == nullptr || camera3_spec == nullptr ||
      camera1_mask_spec == nullptr || camera2_mask_spec == nullptr || camera3_mask_spec == nullptr ||
      language_tokens_spec == nullptr || language_masks_spec == nullptr || state_spec == nullptr ||
      x_t_spec == nullptr || timestep_spec == nullptr) {
    return Status::InvalidArgument("SmolVLA engine tensor contract is missing a required input tensor");
  }
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*camera1_spec, &camera1_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*camera2_spec, &camera2_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*camera3_spec, &camera3_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*camera1_mask_spec, &camera1_mask_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*camera2_mask_spec, &camera2_mask_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*camera3_mask_spec, &camera3_mask_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*language_tokens_spec, &language_tokens_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*language_masks_spec, &language_masks_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*state_spec, &state_));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*x_t_spec, &x_t_buffers_[0]));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*x_t_spec, &x_t_buffers_[1]));
  RETURN_IF_ERROR(runtime::AllocateDeviceTensor(*timestep_spec, &timestep_));

  RETURN_IF_ERROR(runtime::PrepareStagePlan(prefix_embed_, &prefix_embed_plan_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kCamera1, camera1_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kCamera2, camera2_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kCamera3, camera3_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kCamera1Mask, camera1_mask_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kCamera2Mask, camera2_mask_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kCamera3Mask, camera3_mask_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kLanguageTokens, language_tokens_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kLanguageMasks, language_masks_));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_embed_plan_, smolvla::kState, state_));

  RETURN_IF_ERROR(runtime::PrepareStagePlan(prefix_lm_, &prefix_lm_plan_));
  auto prefix_embs = prefix_embed_workspace_.named_outputs.find(std::string(smolvla::kPrefixEmbs));
  auto prefix_pad_masks = prefix_embed_workspace_.named_outputs.find(std::string(smolvla::kPrefixPadMasks));
  auto prefix_att_masks = prefix_embed_workspace_.named_outputs.find(std::string(smolvla::kPrefixAttMasks));
  if (prefix_embs == prefix_embed_workspace_.named_outputs.end() ||
      prefix_pad_masks == prefix_embed_workspace_.named_outputs.end() ||
      prefix_att_masks == prefix_embed_workspace_.named_outputs.end()) {
    return Status::InvalidArgument("prefix_embed is missing a required SmolVLA output tensor");
  }
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_lm_plan_, smolvla::kPrefixEmbs, *prefix_embs->second));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_lm_plan_, smolvla::kPrefixPadMasks, *prefix_pad_masks->second));
  RETURN_IF_ERROR(runtime::BindStageInput(&prefix_lm_plan_, smolvla::kPrefixAttMasks, *prefix_att_masks->second));

  RETURN_IF_ERROR(runtime::PrepareStagePlan(suffix_step_, &suffix_step_plan_));
  RETURN_IF_ERROR(runtime::BindStageInput(&suffix_step_plan_, smolvla::kSuffixStepInputXT, x_t_buffers_[0]));
  RETURN_IF_ERROR(runtime::BindStageInput(&suffix_step_plan_, smolvla::kSuffixStepInputTimestep, timestep_));
  RETURN_IF_ERROR(runtime::BindStageInput(&suffix_step_plan_, smolvla::kPrefixPadMasks, *prefix_pad_masks->second));
  RETURN_IF_ERROR(runtime::FindStageInputIndex(suffix_step_plan_, smolvla::kSuffixStepInputXT, &suffix_x_t_input_index_));
  suffix_x_t_next_output_index_ = suffix_step_.outputs().size();
  for (std::size_t index = 0; index < suffix_step_.outputs().size(); ++index) {
    if (suffix_step_.outputs()[index].name == smolvla::kSuffixStepOutputXTNext) {
      suffix_x_t_next_output_index_ = index;
      break;
    }
  }
  if (suffix_x_t_next_output_index_ == suffix_step_.outputs().size()) {
    return Status::InvalidArgument("suffix_step output contract is missing " +
                                   std::string(smolvla::kSuffixStepOutputXTNext));
  }
  for (const auto& spec : suffix_step_.inputs()) {
    if (spec.name == smolvla::kSuffixStepInputXT || spec.name == smolvla::kSuffixStepInputTimestep ||
        spec.name == smolvla::kPrefixPadMasks) {
      continue;
    }
    auto cache_it = prefix_lm_workspace_.named_outputs.find(spec.name);
    if (cache_it == prefix_lm_workspace_.named_outputs.end()) {
      return Status::InvalidArgument("missing suffix input: " + spec.name);
    }
    RETURN_IF_ERROR(runtime::BindStageInput(&suffix_step_plan_, spec.name, *cache_it->second));
  }

  load_ms_ = runtime::ElapsedMs(start);
  return Status::Ok();
}

Status SmolVlaOfflineRunner::RunOnce(const SmolVlaOfflineRequest& request, SmolVlaRunResult* result) {
  if (result == nullptr) return Status::InvalidArgument("SmolVLA result is null");
  *result = SmolVlaRunResult{};
  result->load_ms = load_ms_;

  RETURN_IF_ERROR(ValidateSmolVlaRequest(request));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.camera1, &camera1_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.camera2, &camera2_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.camera3, &camera3_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.camera1_mask, &camera1_mask_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.camera2_mask, &camera2_mask_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.camera3_mask, &camera3_mask_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.language_tokens, &language_tokens_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.language_masks, &language_masks_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.state, &state_, stream_.get()));
  RETURN_IF_ERROR(runtime::CopyHostToDevice(request.x_t, &x_t_buffers_[0], stream_.get()));

  auto start = std::chrono::steady_clock::now();
  Status status = RunSmolVlaStages(prefix_embed_, prefix_lm_, suffix_step_, &x_t_buffers_, &timestep_,
                                   &prefix_embed_plan_, &prefix_lm_plan_, &suffix_step_plan_, &prefix_embed_workspace_,
                                   &prefix_lm_workspace_, &suffix_step_workspace_, &timers_, suffix_x_t_input_index_,
                                   suffix_x_t_next_output_index_, stream_.get(), request, result);
  if (status.ok()) status = stream_.Synchronize();
  result->infer_ms = runtime::ElapsedMs(start);
  return status;
}

double SmolVlaOfflineRunner::load_ms() const { return load_ms_; }

Status RunSmolVlaOnce(const std::filesystem::path& engine_dir,
                      const SmolVlaOfflineRequest& request,
                      SmolVlaRunResult* result) {
  SmolVlaOfflineRunner runner(engine_dir);
  RETURN_IF_ERROR(runner.Load());
  return runner.RunOnce(request, result);
}

}  // namespace pi_cpp
