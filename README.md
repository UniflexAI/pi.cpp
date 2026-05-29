# pi.cpp

C++/TensorRT runtime for robot policies.

## Runtime Interface

`picpp latency` reports PI0.5 and FastWAM wrapper latency on mock data. `picpp eval`
iterates over a LeRobot dataset and reports aggregate deploy-vs-GT action
metrics through the Python wrapper -> pybind -> C++ TensorRT runtime path.

```bash
uv run picpp latency --model pi05
uv run picpp latency --model fastwam

uv run picpp eval --model pi05 --dataset lerobot/aloha_static_candy --model-dir assets/pi05
```

## PI0.5 Latency Path

The current PI0.5 latency path is:

```text
uv run picpp latency --model pi05
  -> python/pi_cpp/cli.py
  -> python/pi_cpp/commands/latency.py
  -> python/pi_cpp/runner_wrapper.py
  -> pybind Pi05OfflineRunner.run_once(tensors)
  -> C++ Pi05OfflineRunner::RunOnce
  -> TensorRT prefix_embed / prefix_lm / suffix_step
```

`picpp latency --model pi05` is a smoke latency command for the OpenPI PI0.5
wrapper. It creates mock images from the loaded engine profile, uses zero robot
state and the default prompt, then runs 10 warmup iterations and averages 10
measured iterations.

The model package is convention-based:

```text
assets/pi05/
  engines/
    prefix_embed.engine
    prefix_lm.engine
    suffix_step.engine
  tokenizer.model
  norm_stats.json
```

`tokenizer.model` and `norm_stats.json` are read by the Python wrapper. The C++
runtime receives only tensors and returns the normalized action chunk; action
unnormalization and ALOHA postprocessing stay in Python.

## FastWAM Latency Path

The current FastWAM latency path is:

```text
uv run picpp latency --model fastwam
  -> python/pi_cpp/cli.py
  -> python/pi_cpp/commands/latency.py
  -> python/pi_cpp/runner_wrapper.py
  -> pybind FastWamOfflineRunner.run_once(tensors)
  -> C++ FastWamOfflineRunner::RunOnce
  -> TensorRT vae_image_encoder / video_prefill / action_step_dynamic_kv
```

The model package is convention-based:

```text
assets/fastwam_libero/
  export_manifest.json
  dataset_stats.json
  proprio_encoder.pt
  io/
  engines/
    vae_image_encoder.engine
    video_prefill.engine
    action_step_dynamic_kv.engine
  onnx/
    vae_image_encoder.onnx
    video_prefill.onnx
    action_step_dynamic_kv.onnx
```

## Use PI

1. Convert the PyTorch checkpoint to split ONNX files using DiscoverRobotics/openpi:

```bash
make onnx_pi05 \
  OPENPI_DIR=/path/to/openpi \
  PI_CHECKPOINT=/path/to/pi05_checkpoint
```

Expected ONNX files:

```text
work/exports/pi05/onnx/prefix_embed.onnx
work/exports/pi05/onnx/prefix_lm.onnx
work/exports/pi05/onnx/suffix_step.onnx
```

2. Compile ONNX to TensorRT engines:

```bash
make engines_pi05 \
  OPENPI_DIR=/path/to/openpi \
  PI_CHECKPOINT=/path/to/pi05_checkpoint
```

This writes:

```text
assets/pi05/engines/prefix_embed.engine
assets/pi05/engines/prefix_lm.engine
assets/pi05/engines/suffix_step.engine
```

The PI0.5 stage and tensor contract lives in `include/pi_cpp/runtime/pi05_contract.hpp`.

## Use FastWAM

1. Convert the FastWAM checkpoint to split ONNX files using DiscoverRobotics/FastWAM:

```bash
make onnx_fastwam \
  FASTWAM_DIR=/path/to/FastWAM \
  FASTWAM_CHECKPOINT=/path/to/fastwam_checkpoint.pt \
  FASTWAM_DATASET_STATS=/path/to/dataset_stats.json
```

Expected ONNX files:

```text
assets/fastwam_libero/onnx/vae_image_encoder.onnx
assets/fastwam_libero/onnx/video_prefill.onnx
assets/fastwam_libero/onnx/action_step_dynamic_kv.onnx
```

2. Compile ONNX to TensorRT engines:

```bash
make engines_fastwam \
  FASTWAM_DIR=/path/to/FastWAM \
  FASTWAM_CHECKPOINT=/path/to/fastwam_checkpoint.pt \
  FASTWAM_DATASET_STATS=/path/to/dataset_stats.json
```

This writes:

```text
assets/fastwam_libero/engines/vae_image_encoder.engine
assets/fastwam_libero/engines/video_prefill.engine
assets/fastwam_libero/engines/action_step_dynamic_kv.engine
```

3. Run one LeRobot dataset sample through the C++ runtime:

```bash
uv run pi-fastwam-offline-run \
  --dataset <lerobot_repo_id> \
  --engine-dir assets/fastwam_libero/engines \
  --dataset-stats /path/to/dataset_stats.json \
  --text-cache-dir /path/to/text_embeds_cache/libero \
  --warmup 3 \
  --iters 10
```

The FastWAM LeRobot adapter reads `observation.images.cam_high`,
`observation.images.cam_left_wrist`, `observation.images.cam_right_wrist`, and
`observation.state` by default. Use `--head-camera-key`, `--left-camera-key`,
`--right-camera-key`, and `--state-key` when a dataset uses different feature
names.

## Use SmolVLA

1. Run one LeRobot dataset sample through the C++ runtime:

```bash
uv run pi-smolvla-offline-run \
  --dataset lerobot/libero \
  --engine-dir assets/smolvla_base/engines \
  --model-ref lerobot/smolvla_base \
  --warmup 3 \
  --iters 10
```

The SmolVLA adapter follows the same Python wrapper -> pybind -> C++ runtime
shape as PI0.5. It reads the LeRobot dataset id `lerobot/libero` and uses the
`prefix_embed / prefix_lm / suffix_loop` stage order.

## Development

Open this repo in the devcontainer, then run:

```bash
make pi05_offline_run
```

The current runtime is TensorRT-specific. Configure and build on a system with
CUDA and TensorRT available; the repo does not build a non-TensorRT stub
runtime.
