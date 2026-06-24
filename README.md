# pi.cpp

High-performance Robot Foundation Model inference in pure C/C++.

Inspired by llama.cpp, pi.cpp brings optimized deployment of robot foundation
models to edge devices, workstations, and embedded platforms.

## Why pi.cpp

- **Fast** - TensorRT runtimes for robot policies, with model-specific fixed
  contracts instead of generic serving layers.
- **Portable** - the same exported ONNX assets are downloaded once and engines
  are built locally for each GPU platform.
- **Measurable** - latency, offline action metrics, and closed-loop LIBERO
  evaluation are available from both the CLI and the TUI.
- **Hackable** - compact C++/Python runtime glue that keeps preprocessing,
  prompt caches, engine loading, and policy serving easy to inspect.

## Model Zoo

**Models**

- ![PI0.5](https://img.shields.io/badge/model-PI0.5-4f8cff) [PI0.5](https://huggingface.co/lerobot/pi05-libero) - PaliGemma-based flow-matching policy for LIBERO deployment.
- ![FastWAM](https://img.shields.io/badge/model-FastWAM-18a999) [FastWAM](https://github.com/yuantianyuan01/FastWAM) - video-world-model policy with cached language context and action decoding.
- ![SmolVLA](https://img.shields.io/badge/model-SmolVLA-f59e0b) [SmolVLA](https://huggingface.co/blog/smolvla) - compact LeRobot VLA based on SmolVLM.
- ![QwenVLA](https://img.shields.io/badge/model-QwenVLA-a855f7) [QwenVLA / SemanticVLA](https://github.com/iLearn-Lab/AAAI26-SemanticVLA) - SemanticVLA-derived LIBERO runtime using a Qwen VLM backbone.
- ![DiT4DiT](https://img.shields.io/badge/model-DiT4DiT-ef4444) [DiT4DiT](https://dit4dit.github.io/) - video Diffusion Transformer features paired with an action diffusion head.
- ![GR00T N1.6](https://img.shields.io/badge/model-GR00T%20N1.6-22c55e) [GR00T N1.6](https://github.com/NVIDIA/Isaac-GR00T) - NVIDIA GR00T policy with TensorRT backbone and action-loop runtime.

**Platforms**

- ![AGX Orin](https://img.shields.io/badge/platform-AGX%20Orin-76b900) NVIDIA Jetson AGX Orin - edge deployment target and compatibility gate.
- ![H200](https://img.shields.io/badge/platform-H200-64748b) NVIDIA H200 - export, build, and large-memory debugging environment.

On the way:

- ![LingBot](https://img.shields.io/badge/branch-LingBot--VLA-94a3b8) [LingBot-VLA](https://github.com/Robbyant/lingbot-vla) - integration is kept on a separate branch while TensorRT parity and portable assets are repaired.

## Benchmarks

The primary comparison is closed-loop LIBERO 400 episodes. Each point is one
model; the x-axis is `picpp latency` `infer_ms` and the y-axis is success rate.
Lower and higher is better: move left for faster policies, move up for stronger
task completion.

pi.cpp tracks two deployment modes:

| Mode | Goal | Validation |
| --- | --- | --- |
| Accuracy-aligned deployment | Keep TensorRT deployment close to the official or float policy. | Closed-loop LIBERO, parity checks, stable model contracts, and the default engine build path. |
| AGX INT8 deployment | Minimize runtime latency on NVIDIA Jetson AGX Orin using INT8-oriented artifacts. | `picpp latency`, valid output shape, and finite outputs. Task success and float parity may regress. |

### LIBERO 400 Scale

AGX Orin:

![AGX Orin LIBERO 400 scale plot](docs/benchmarks/libero400-agx-scale.png)

H200:

![H200 LIBERO 400 scale plot](docs/benchmarks/libero400-h200-scale.png)

### Models

Latency values come from `picpp latency` on locally built engines, with the
matching model assets and prompt cache used for closed-loop evaluation. Success
rates are closed-loop LIBERO 400 episode results.

| Model | Runtime stages | AGX Orin infer_ms | H200 infer_ms | LIBERO 400 success |
| --- | --- | ---: | ---: | ---: |
| PI0.5 | prefix_embed + prefix_lm + suffix_step | 305.51 ms | 29.44 ms | 93.75% |
| FastWAM | vae_image_encoder + video_prefill + action_step_dynamic_kv | 297.16 ms | 43.52 ms | 97.50% |
| SmolVLA | prefix_embed + prefix_lm + suffix_loop | 137.60 ms | 17.50 ms | 79.75% |
| QwenVLA / SemanticVLA | backbone + action_step | 222.70 ms | 21.69 ms | 67.25% |
| DiT4DiT | cosmos_vae_encode + cosmos_feature + action_loop official4 | 377.04 ms | 47.24 ms | 96.50% |
| GR00T N1.6 | backbone + action_loop | 117.07 ms | 17.74 ms | 80.50% |

### AGX Orin INT8 Results

The table below reports the fastest measured AGX Orin runtime variants for
models where we also ran an INT8 optimization pass. These variants keep
the same pi.cpp runtime contracts and can be selected with `--model-dir`, but
they are not the default accuracy-aligned deployment path.

Platform: NVIDIA Jetson AGX Orin, TensorRT 10.3.0, CUDA 12.6 driver stack.
Metric: `picpp latency` `infer_ms`, warmup 10 iterations, measured 10
iterations.

| Model | Accuracy-aligned AGX infer_ms | INT8 AGX infer_ms | Reduction | INT8 engine dtype / graph route |
| --- | ---: | ---: | ---: | --- |
| PI0.5 | 305.51 ms | 125.99 ms | 58.8% | `prefix_embed`, `prefix_lm`, and `suffix_step` fixed-weight Linear/Gemm QDQ INT8; suffix broadcast-KV; attention/LN/Softmax stay TensorRT native mixed precision. |
| FastWAM | 297.16 ms | 219.25 ms | 26.2% | VAE FP16; `video_prefill` and `action_step_dynamic_kv` fixed-weight Linear/Gemm QDQ INT8; direct KV handoff; attention/LN/Softmax stay TensorRT native mixed precision. |
| DiT4DiT | 377.04 ms | 250.78 ms | 33.5% | `cosmos_vae_encode` FP16, `cosmos_feature` FP16 O3 rebuild, `action_loop` official4 strongly typed. |

## Getting Started

### TUI

The easiest way to get started is to launch the pi.cpp TUI using Docker:

```bash
docker run --rm --gpus all -it -v ~/.local/share:/root/.local/share uniflexai/picpp:latest
```

For NVIDIA Jetson devices such as AGX Orin:

```bash
docker run --rm --runtime nvidia -it -v ~/.local/share:/root/.local/share uniflexai/picpp:latest
```

Inside the TUI:

```text
d Download  -> fetch model assets and prepare managed LIBERO runtime data
b Build     -> build TensorRT engines for the selected model
l Latency   -> run picpp latency and write latency.json
e Eval      -> run closed-loop LIBERO evaluation through picpp server/client
s Stop      -> stop the current process
q Quit      -> exit
```

![PICPP TUI](docs/picpp-tui.jpg)

### CLI

pi.cpp also provides direct commands for scripted validation.

#### picpp latency

Measure end-to-end runtime latency and save `<model_dir>/latency.json`:

```bash
picpp latency --model fastwam --model-dir assets/fastwam_libero
```

FastWAM-INT8 uses the same FastWAM runtime with a different model directory:

```bash
picpp latency --model fastwam --model-dir ~/.local/share/picpp/models/fastwam_libero_int8
```

PI0.5-INT8 uses the same PI0.5 runtime with a different model directory:

```bash
picpp latency --model pi05 --model-dir ~/.local/share/picpp/models/pi05_libero_int8
```

DiT4DiT-INT8 uses the same DiT4DiT runtime with a different model directory:

```bash
picpp latency --model dit4dit --model-dir ~/.local/share/picpp/models/dit4dit_libero_int8
```

#### picpp eval

Evaluate optimized models against LeRobot action traces:

```bash
picpp eval --model fastwam --dataset lerobot/libero --model-dir assets/fastwam_libero
```

Estimate full LIBERO eval wall time inside the Docker image:

```bash
python scripts/estimate_libero_eval_time.py fastwam
```

PI0.5-INT8, FastWAM-INT8, and DiT4DiT-INT8 are INT8 artifact variants, not new runners.
PI0.5-INT8 applies explicit Q/DQ INT8 to fixed-weight Linear/Gemm operators in
`prefix_embed`, `prefix_lm`, and `suffix_step`, plus the suffix broadcast-KV
rewrite. FastWAM-INT8 keeps the VAE image encoder in FP16 and applies explicit
Q/DQ INT8 to fixed-weight Linear/Gemm operators in the FastWAM video and action
engines. DiT4DiT-INT8 keeps the ONNX split unchanged and uses the fastest
measured AGX engine route: VAE FP16, feature FP16 O3, and action-loop strongly
typed.

The script reads the latest `picpp latency` profile, samples LIBERO render
timing, and prints a coarse closed-loop eval wall-time estimate.

#### picpp server

Run a websocket inference server:

```bash
picpp server --model fastwam --model-dir assets/fastwam_libero --host 0.0.0.0 --port 8000
```

#### picpp client

Run closed-loop LIBERO evaluation against a running pi.cpp server:

```bash
picpp client --host 127.0.0.1 --port 8000
```

## Runtime Flow

```text
portable ONNX assets
        |
        v
local TensorRT engines
        |
        v
runner wrapper -> picpp latency
        |
        +-> picpp server <- picpp client <- LIBERO closed-loop simulator
        |
        +-> picpp eval   <- LeRobot offline action traces
```

The runtime keeps model-specific contracts explicit: image layouts, state
normalization, prompt caches, scheduler constants, action denormalization, and
server policy behavior live next to the model runner that needs them.

## License

MIT License
