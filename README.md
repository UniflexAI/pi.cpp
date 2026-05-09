# pi.cpp

Header-first C++ runtime for robot policy inference with split ONNX → TensorRT engines.

The initial target is π0.5 / OpenPI. The architecture intentionally keeps model backends separate so FastWAM can be added without rewriting the runtime core.

## Goals

- C++ orchestration for policy inference on NVIDIA Jetson / AGX.
- Split model execution into independently built TensorRT engines.
- Prefer `.hpp` implementation files for a compact, inspectable runtime.
- Hardcode the initial PI/FastWAM runtime constants instead of introducing YAML parsing.
- Keep heavy model artifacts out of git.
- Require a devcontainer for reproducible development.

## Initial π0.5 backend plan

π0.5 inference is decomposed into TensorRT engines and small C++ glue:

- `siglip.engine`: image encoder, producing image tokens.
- `prefix_lm.engine`: Gemma prefix prefill for image/text/discrete state tokens, producing KV cache.
- `suffix_denoise.engine`: action/timestep denoise step.
- C++ postprocess: action projection, denormalization, output formatting.

No TensorRT-LLM graph path is assumed in the initial implementation. Engines are expected to come from ONNX export + TensorRT build scripts.

## Future FastWAM backend plan

FastWAM support should reuse the same core runtime:

- `video_vae.engine` / latent preparation.
- `video_prefill.engine` for cached first-frame video tokens.
- `action_denoise.engine` for action-only denoising.
- Shared TensorRT engine registry, CUDA buffer utilities, and benchmark CLI.

## Build

Use the top-level `Makefile` as the main entrypoint:

```bash
make pi_run
make pi_bench
make pi_inspect
make py_sync
make pi05_offline_run
```

The Makefile delegates C++ builds to CMake/Ninja. Runtime constants and default engine paths are hardcoded in headers for now; avoid YAML/config parsing until there is a concrete need.

## Offline LeRobot runner

`scripts/offline/pi0.5_offline_run.py` is the Python entrypoint for offline dataset testing. The importable module is `pi_cpp.offline.pi0_5_offline_run` and it calls the C++ runtime in-process through a pybind11 extension instead of shelling out to a binary. It reads a LeRobot sample boundary, invokes the C++ pipeline binding, and prints structured JSON including the C++ `runOnce` latency:

```bash
python3 scripts/offline/pi0.5_offline_run.py   --dataset lerobot/aloha_sim_transfer_cube_human   --episode-index 0   --frame-index 0   --pi-run build/pi-run   --asset-dir assets/pi05_aloha
```

For pipeline-only smoke tests before dataset dependencies are installed:

```bash
python3 scripts/offline/pi0.5_offline_run.py   --skip-dataset-load   --dataset lerobot/aloha_sim_transfer_cube_human   --pi-run build/pi-run
```

The Python binding returns the same timing fields as `pi-run --json`: `load_ms`, `run_once_ms`, `stage`, `ok`, and `message`.

## Project stages

1. **ONNX export + offline run**
   - export split π0.5 ONNX files into this repo's expected layout
   - compile them with `make trt_compile`
   - complete LeRobot offline sample loading and in-process C++ pipeline execution

2. **Accuracy comparison**
   - compare TensorRT outputs against the OpenPI reference path
   - report action-level errors and intermediate tensor diffs for prefix KV / suffix denoise

3. **Closed-loop simulator validation**
   - run the C++/Python pipeline in the simulator loop
   - measure latency, control frequency, and task success rate

## TensorRT engine compilation

Convert split PI ONNX exports into TensorRT engines with:

```bash
make trt_compile \
  PI_ONNX_DIR=onnx/pi05_aloha \
  PI_ENGINE_DIR=assets/pi05_aloha
```

Expected ONNX inputs:

```text
$(PI_ONNX_DIR)/siglip.onnx
$(PI_ONNX_DIR)/prefix_lm.onnx
$(PI_ONNX_DIR)/suffix_denoise.onnx
```

Expected engine outputs:

```text
$(PI_ENGINE_DIR)/siglip.engine
$(PI_ENGINE_DIR)/prefix_lm.engine
$(PI_ENGINE_DIR)/suffix_denoise.engine
```

## Devcontainer

This repo requires `.devcontainer/`. Open it with VS Code Dev Containers or compatible tooling.

The devcontainer installs CMake/Ninja/C++ tooling. TensorRT and CUDA are expected from the base image or host NVIDIA runtime depending on target platform.
