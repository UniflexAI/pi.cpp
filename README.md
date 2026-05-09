# pi.cpp

C++/TensorRT runtime for robot policies.

## Use PI

1. Convert the PyTorch checkpoint to split ONNX files using DiscoverRobotics/openpi:

```bash
# see export scripts in:
# https://github.com/DiscoverRobotics/openpi
```

Expected ONNX files:

```text
onnx/pi05_aloha/siglip.onnx
onnx/pi05_aloha/prefix_lm.onnx
onnx/pi05_aloha/suffix_denoise.onnx
```

2. Compile ONNX to TensorRT engines:

```bash
make trt_compile
```

This writes:

```text
assets/pi05_aloha/siglip.engine
assets/pi05_aloha/prefix_lm.engine
assets/pi05_aloha/suffix_denoise.engine
```

3. Run LeRobot offline inference:

```bash
uv run pi_offline_run --dataset lerobot/aloha_sim_transfer_cube_human
```

## Use FastWAM

1. Convert the FastWAM checkpoint to split ONNX files using DiscoverRobotics/FastWAM:

```bash
# see export scripts in:
# https://github.com/DiscoverRobotics/FastWAM
```

Expected ONNX files:

```text
onnx/fastwam_robotwin/video_vae.onnx
onnx/fastwam_robotwin/video_prefill.onnx
onnx/fastwam_robotwin/action_denoise.onnx
```

2. Compile ONNX to TensorRT engines:

```bash
make trt_compile FASTWAM=1
```

This writes:

```text
assets/fastwam_robotwin/video_vae.engine
assets/fastwam_robotwin/video_prefill.engine
assets/fastwam_robotwin/action_denoise.engine
```

3. Run LeRobot offline inference:

```bash
uv run fastwam_offline_run --dataset lerobotxxx
```

## Development

Open this repo in the devcontainer, then run:

```bash
make pi_run
make pi_bench
make pi_inspect
```
