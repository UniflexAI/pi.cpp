# pi.cpp

C++/TensorRT runtime for robot policies.

## Runtime Interface

`picpp latency` reports wrapper latency on mock data. `picpp eval` iterates over
a LeRobot dataset and reports aggregate deploy-vs-GT action metrics through the
Python wrapper -> pybind -> C++ TensorRT runtime path.

```bash
uv run picpp latency --model pi05
uv run picpp latency --model fastwam
uv run picpp latency --model qwenvla --model-dir assets/qwenvla_libero
uv run picpp latency --model smolvla --model-dir assets/smolvla_libero

uv run picpp eval --model pi05 --dataset lerobot/libero --model-dir assets/pi05
uv run picpp eval --model qwenvla --dataset lerobot/libero --model-dir assets/qwenvla_libero
uv run picpp eval --model smolvla --dataset lerobot/libero --model-dir assets/smolvla_libero
```

## WebSocket Serving

Start a policy server on the GPU machine:

```bash
uv run picpp server --model pi05 --model-dir assets/pi05 --host 0.0.0.0 --port 8000

uv run picpp server --model fastwam --model-dir assets/fastwam_libero --host 0.0.0.0 --port 8000

uv run picpp server --model qwenvla --model-dir assets/qwenvla_libero --host 0.0.0.0 --port 8000

uv run picpp server --model smolvla --model-dir assets/smolvla_libero --host 0.0.0.0 --port 8000
```

Run the minimal client example from another machine:

```bash
uv run python examples/websocket_client.py --host <server-ip> --port 8000
```

Run the LeRobot LIBERO closed-loop benchmark client from another machine:

```bash
uv run picpp client --host <server-ip> --port 8000
```

Docker uses the devcontainer image for the GPU server runtime:

```bash
docker build -f .devcontainer/Dockerfile -t picpp .

docker run --rm --runtime=nvidia -p 8000:8000 \
  -v /path/to/assets/pi05:/workspaces/pi.cpp/assets/pi05 \
  picpp \
  picpp server --model pi05 --model-dir assets/pi05 --host 0.0.0.0 --port 8000

docker run --rm --runtime=nvidia -p 8000:8000 \
  -v /path/to/assets/fastwam_libero:/workspaces/pi.cpp/assets/fastwam_libero \
  picpp \
  picpp server --model fastwam --model-dir assets/fastwam_libero --host 0.0.0.0 --port 8000

docker run --rm --runtime=nvidia -p 8000:8000 \
  -v /path/to/assets/qwenvla_libero:/workspaces/pi.cpp/assets/qwenvla_libero \
  picpp \
  picpp server --model qwenvla --model-dir assets/qwenvla_libero --host 0.0.0.0 --port 8000

docker run --rm --runtime=nvidia -p 8000:8000 \
  -v /path/to/assets/smolvla_libero:/workspaces/pi.cpp/assets/smolvla_libero \
  picpp \
  picpp server --model smolvla --model-dir assets/smolvla_libero --host 0.0.0.0 --port 8000
```

LIBERO closed-loop client dependencies are declared as the optional `libero`
extra in `pyproject.toml`. Install them with `uv sync --extra libero` in the
client environment when running `picpp client`; the server image above does not
install those optional LIBERO rollout dependencies.

## Repro Notes

- LIBERO Python dependencies are declared in the optional `libero` extra.
- `picpp client` evaluates `libero_spatial`, `libero_object`, `libero_goal`,
  and `libero_10` with 10 trials per task, matching the LeRobot LIBERO
  evaluation protocol for 400 closed-loop episodes. This pipeline intentionally
  does not include `libero_90`. PI0.5 uses the OpenPI LIBERO rollout
  parameters; FastWAM uses the FastWAM LIBERO rollout parameters; QwenVLA uses
  the SemanticVLA LIBERO rollout parameters; SmolVLA uses the LeRobot SmolVLA
  LIBERO rollout parameters.
- FastWAM export uses the current LIBERO prompt cache hash in
  `make onnx_fastwam` from an active FastWAM export environment. If the full
  no-noops object/goal dataset tree is not present, generate the needed caches
  with `+override_instruction="<task>"`.
- PI0.5 client uses a prompt-hash-derived `x_t` seed so the Docker
  server/client run is deterministic; leaving `x_t` unseeded made the client
  result drift between runs.
- On AGX, use `--runtime nvidia`; `--gpus` was not supported in this setup.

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
unnormalization and LIBERO action slicing stay in Python.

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
  text_embeds_cache/libero/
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

1. Convert the PI0.5 LIBERO PyTorch checkpoint to split ONNX files using DiscoverRobotics/openpi:

Download the LeRobot PI0.5 LIBERO PyTorch checkpoint package first. The
reproducible LIBERO server/client path uses `lerobot/pi05-libero`:

```bash
huggingface-cli download lerobot/pi05-libero --local-dir checkpoints/pi05-libero
```

The checkpoint package must contain the model weights, LeRobot config, and
processor state used by the exporter:

```text
checkpoints/pi05-libero/
  model.safetensors
  config.json
  policy_preprocessor_step_2_normalizer_processor.safetensors
  policy_postprocessor_step_0_unnormalizer_processor.safetensors
```

`norm_stats.json` and `tokenizer.model` are generated by the OpenPI exporter;
do not copy fixed PI0.5 assets from this repo across checkpoints.

Run the OpenPI exporter from the OpenPI repo and write the package to
`assets/pi05` in this repo.

Expected ONNX files and runtime metadata:

```text
assets/pi05/export_manifest.json
assets/pi05/norm_stats.json
assets/pi05/tokenizer.model
assets/pi05/io/prefix_embed_io.json
assets/pi05/io/prefix_lm_io.json
assets/pi05/io/suffix_step_io.json
assets/pi05/onnx/prefix_embed.onnx
assets/pi05/onnx/prefix_lm.onnx
assets/pi05/onnx/suffix_step.onnx
```

The PI0.5 export profile is fixed to `pi05_libero`, 2 cameras, 64 prompt tokens,
and fp16.

2. Compile ONNX to TensorRT engines:

```bash
make engines_pi05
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

FastWAM LIBERO export uses the release checkpoint and dataset stats from
`yuanty/fastwam`, and the preprocessed LIBERO dataset from
`yuanty/LIBERO-fastwam`. The dataset must be present under
`FastWAM/data/libero_mujoco3.3.2/` before precomputing text embeddings.

```bash
cd /path/to/FastWAM
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4

python -m fastwam.export.trt_onnx \
  --task libero_uncond_2cam224_1e-4 \
  --checkpoint /path/to/libero_uncond_2cam224.pt \
  --dataset-stats /path/to/libero_uncond_2cam224_dataset_stats.json \
  --output-dir /path/to/pi.cpp/assets/fastwam_libero \
  --text-context-cache data/text_embeds_cache/libero/4659b13576ca907ddfe4dde5e7d25a8a54a9cd4fb86f5188989dfef12345cee7.t5_len128.wan22ti2v5b.pt \
  --device cpu \
  --mixed-precision fp16 \
  --opset 20 \
  --num-inference-steps 10
```

Expected ONNX files:

```text
assets/fastwam_libero/export_manifest.json
assets/fastwam_libero/dataset_stats.json
assets/fastwam_libero/proprio_encoder.pt
assets/fastwam_libero/text_embeds_cache/libero/
assets/fastwam_libero/onnx/vae_image_encoder.onnx
assets/fastwam_libero/onnx/video_prefill.onnx
assets/fastwam_libero/onnx/action_step_dynamic_kv.onnx
```

The FastWAM exporter packages `dataset_stats.json`, `text_embeds_cache/libero`,
and `proprio_encoder.pt` into the export directory.
The LeRobot LIBERO client uses 40 task prompts across `libero_spatial`,
`libero_object`, `libero_goal`, and `libero_10`, then runs 10 trials per task
for 400 closed-loop episodes. The text cache directory must contain one
`.t5_len128.wan22ti2v5b.pt` file per task prompt; episode count does not change
the exported FastWAM assets.

2. Compile ONNX to TensorRT engines:

```bash
make engines_fastwam
```

This writes:

```text
assets/fastwam_libero/engines/vae_image_encoder.engine
assets/fastwam_libero/engines/video_prefill.engine
assets/fastwam_libero/engines/action_step_dynamic_kv.engine
```

3. Run one LeRobot dataset sample through the C++ runtime:

```bash
uv run picpp latency --model fastwam --model-dir assets/fastwam_libero
```

4. Run LIBERO closed-loop through the websocket server/client path:

```bash
uv run picpp server --model fastwam --model-dir assets/fastwam_libero --host 0.0.0.0 --port 8000
uv run picpp client --host <server-ip> --port 8000
```

The FastWAM LIBERO package uses two cameras, LIBERO, 128 cached T5 text
tokens, `dataset_stats.json` min/max normalization, and the `proprio_encoder.pt`
asset recorded in `export_manifest.json`.

## Use QwenVLA

1. Convert the SemanticVLA-LIBERO checkpoint to split ONNX files using
DiscoverRobotics/SemanticVLA:

The QwenVLA runtime path is fixed to the SemanticVLA LIBERO checkpoint package,
the Qwen3-VL-4B-Instruct base VLM, and the local LIBERO BDDL files for
`libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`.

```bash
cd /path/to/SemanticVLA_Offcial
python -m semanticvla.export.qwenvla_onnx \
  --checkpoint /path/to/SemanticVLA-LIBERO/checkpoint \
  --base-vlm /path/to/Qwen3-VL-4B-Instruct \
  --libero-bddl-root /path/to/LIBERO/libero/libero/bddl_files \
  --output-dir /path/to/pi.cpp/assets/qwenvla_libero \
  --dtype float16 \
  --export-backbone
```

Expected ONNX files and runtime metadata:

```text
assets/qwenvla_libero/export_manifest.json
assets/qwenvla_libero/dataset_statistics.json
assets/qwenvla_libero/initial_actions.npz
assets/qwenvla_libero/prompt_cache_index.json
assets/qwenvla_libero/prompt_cache/libero/
assets/qwenvla_libero/qwen/
assets/qwenvla_libero/onnx/backbone.onnx
assets/qwenvla_libero/onnx/action_step.onnx
```

The QwenVLA exporter writes one prompt cache per LIBERO task. The pi.cpp runtime
does not load PyTorch or the original checkpoint; it consumes only the packaged
metadata, prompt cache, TensorRT engines, and dataset action statistics.
The action denoising loop is fixed to 10 steps in the exported package.

2. Compile ONNX to TensorRT engines:

```bash
make engines_qwenvla
```

This writes:

```text
assets/qwenvla_libero/engines/backbone.engine
assets/qwenvla_libero/engines/action_step.engine
```

The QwenVLA backbone engine is intentionally built without `--fp16`; TensorRT
fp16 on the Qwen backbone did not preserve the PyTorch/ONNX numeric contract.
The action-step engine still uses the shared fp16 TensorRT flags.

3. Run a latency smoke:

```bash
uv run picpp latency --model qwenvla --model-dir assets/qwenvla_libero
```

4. Run an offline LeRobot eval smoke:

```bash
uv run picpp eval --model qwenvla --dataset lerobot/libero --model-dir assets/qwenvla_libero
```

This reports deploy-vs-GT action metrics. The QwenVLA eval path uses the
exported LIBERO prompt cache contract; closed-loop success must still be
validated through the websocket server/client path.

5. Run LIBERO closed-loop through the websocket server/client path:

```bash
uv run picpp server --model qwenvla --model-dir assets/qwenvla_libero --host 0.0.0.0 --port 8000
uv run picpp client --host <server-ip> --port 8000
```

## Use SmolVLA

1. Export the portable LeRobot SmolVLA LIBERO package from the LeRobot repo:

```bash
uv run python -m lerobot.policies.smolvla.export_onnx \
  --model lerobot/smolvla_libero \
  --dataset lerobot/libero \
  --output-dir /path/to/pi.cpp/assets/smolvla_libero
```

The exporter writes `export_manifest.json`, `dataset_stats.json`,
`prompt_cache_index.json`, `prompt_cache/libero`, and the split ONNX files under
`onnx/`. It does not write TensorRT engines.

2. Build TensorRT engines inside pi.cpp:

```bash
make engines_smolvla
```

3. Run latency, eval, or server:

```bash
uv run picpp latency --model smolvla --model-dir assets/smolvla_libero
uv run picpp eval --model smolvla --dataset lerobot/libero --model-dir assets/smolvla_libero
uv run picpp server --model smolvla --model-dir assets/smolvla_libero --host 0.0.0.0 --port 8000
```

The SmolVLA runtime uses `prefix_embed / prefix_lm / suffix_loop` and the
exported LIBERO prompt cache. The suffix loop is exported as one 10-step ONNX
stage and built as one TensorRT engine. Engines are generated in pi.cpp from the
ONNX assets; `prefix_lm` and `suffix_loop` are kept FP32 because FP16 did not
preserve the PyTorch action contract.

## Development

Open this repo in the devcontainer, then run:

```bash
make pi05_offline_run
```

The current runtime is TensorRT-specific. Configure and build on a system with
CUDA and TensorRT available; the repo does not build a non-TensorRT stub
runtime.
