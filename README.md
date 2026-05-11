# pi.cpp

C++/TensorRT runtime for robot policies.

## Use PI

1. Convert the PyTorch checkpoint to split ONNX files using DiscoverRobotics/openpi:

```bash
make onnx_pi05 \
  OPENPI_DIR=/path/to/openpi \
  PI_CHECKPOINT=/path/to/pi05_checkpoint
```

Expected ONNX files:

```text
work/exports/pi05_aloha/onnx/prefix_embed.onnx
work/exports/pi05_aloha/onnx/prefix_lm.onnx
work/exports/pi05_aloha/onnx/suffix_step.onnx
```

2. Compile ONNX to TensorRT engines:

```bash
make engines_pi05 \
  OPENPI_DIR=/path/to/openpi \
  PI_CHECKPOINT=/path/to/pi05_checkpoint
```

This writes:

```text
assets/pi05_aloha/engines/prefix_embed.engine
assets/pi05_aloha/engines/prefix_lm.engine
assets/pi05_aloha/engines/suffix_step.engine
```

## Use FastWAM

1. Convert the FastWAM checkpoint to split ONNX files using DiscoverRobotics/FastWAM:

```bash
make export_fastwam \
  FASTWAM_DIR=/path/to/FastWAM \
  FASTWAM_CHECKPOINT=/path/to/fastwam_checkpoint.pt \
  FASTWAM_DATASET_STATS=/path/to/dataset_stats.json
```

Expected ONNX files:

```text
work/exports/fastwam_robotwin/onnx/vae_image_encoder.onnx
work/exports/fastwam_robotwin/onnx/video_prefill.onnx
work/exports/fastwam_robotwin/onnx/action_step_dynamic_kv.onnx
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
assets/fastwam_robotwin/engines/vae_image_encoder.engine
assets/fastwam_robotwin/engines/video_prefill.engine
assets/fastwam_robotwin/engines/action_step_dynamic_kv.engine
```

## Development

Open this repo in the devcontainer, then run:

```bash
make pi_run
make pi_bench
make pi_inspect
```
