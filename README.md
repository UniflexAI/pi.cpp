# pi.cpp

High-performance Robot Foundation Model inference in pure C/C++.

Inspired by llama.cpp, pi.cpp brings optimized deployment of robot foundation models to edge devices, workstations, and embedded platforms.

## Goals

- **Fast** — 2×–5× faster inference than the original PyTorch implementations.
- **Portable** — run on desktops, workstations, edge devices, and embedded platforms.
- **Measurable** — out-of-the-box benchmarking for latency, throughput, and task performance.
- **Hackable** — fewer than 5,000 lines of clean and readable code.

## Model Zoo

Currently supported models:

1. PI — https://github.com/Physical-Intelligence/openpi
2. FastWAM — https://github.com/yuantianyuan01/FastWAM
3. SmolVLA — https://huggingface.co/blog/smolvla
4. Qwen-VLA — https://huggingface.co/papers/2605.30280
5. More coming soon

## Getting Started

### TUI

The easiest way to get started is to launch the pi.cpp TUI using Docker:

```bash
docker run --rm --gpus all -it -v ~/.local/share:/root/.local/share uniflexai/picpp:latest
```

For NVIDIA Jetson devices (AGX Orin, Thor, etc.):

```bash
docker run --rm --runtime nvidia -it -v ~/.local/share:/root/.local/share uniflexai/picpp:latest
```

![PICPP TUI](docs/picpp-tui.png)

### CLI

pi.cpp also provides a command-line interface for advanced usage.

#### picpp latency

Measure end-to-end model latency:

```bash
picpp latency --model fastwam
```

Example output:

```json
{
  "model": "fastwam",
  "model_dir": "assets/fastwam_libero",
  "engine_dir": "assets/fastwam_libero/engines",
  "steps": 10,
  "action_dim": 7,
  "preprocess_ms": 3.72,
  "postprocess_ms": 0.01,
  "load_ms": 33724.82,
  "infer_ms": 60.31,
  "vae_image_encoder_ms": 3.77,
  "video_prefill_ms": 13.63,
  "action_loop_ms": 42.83,
  "wrapper_ms": 64.20
}
```

#### picpp eval

Evaluate optimized models using closed-loop evaluation on the LIBERO benchmark:

```bash
picpp eval --model fastwam
```

#### picpp server

Run a remote inference server:

```bash
picpp server --model fastwam
```

#### picpp client

Connect to a remote pi.cpp server:

```bash
picpp client --host 192.168.1.100 --model fastwam
```

### Server / Client Architecture

pi.cpp supports a server/client architecture for remote inference and distributed deployment.

Typical use cases include:

- Running inference on a dedicated GPU server
- Deploying robot applications on resource-constrained edge devices
- Sharing a single inference server across multiple robots
- Evaluating models remotely without local GPU installation

## License

MIT License
