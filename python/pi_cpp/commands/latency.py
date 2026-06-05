"""Latency command implementation for the pi.cpp CLI."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pi_cpp as picpp
from rich.console import Console

console = Console()

WARMUP_ITERS = 10
MEASURE_ITERS = 10
SEED = 1234


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def _run_pi05_latency(*, model_dir: Path | None, prompt: str) -> dict:
    rng = np.random.default_rng(SEED)
    runner = picpp.build_pi05_runner(model_dir=model_dir)
    height, width = runner.image_size
    images = [rng.random((3, height, width), dtype=np.float32) for _ in range(runner.num_cameras)]
    state = np.zeros(runner.state_dim, dtype=np.float32)

    for _ in range(WARMUP_ITERS):
        runner.run_once(images=images, prompt=prompt, state=state)

    actions = None
    wrapper_ms = []
    stage_ms: dict[str, list[float]] = {
        "preprocess_ms": [],
        "infer_ms": [],
        "prefix_embed_ms": [],
        "prefix_lm_ms": [],
        "suffix_loop_ms": [],
        "postprocess_ms": [],
    }
    for _ in range(MEASURE_ITERS):
        start = perf_counter()
        actions = runner.run_once(images=images, prompt=prompt, state=state)
        wrapper_ms.append((perf_counter() - start) * 1000.0)
        for key in stage_ms:
            stage_ms[key].append(float(runner.metadata[key]))

    if actions is None:
        raise RuntimeError("latency measurement did not run")

    metadata = dict(runner.metadata)
    metadata["output_shape"] = list(actions.shape)
    metadata["wrapper_ms"] = _mean(wrapper_ms)
    for key, values in stage_ms.items():
        metadata[key] = _mean(values)
    return metadata


def _run_fastwam_latency(*, model_dir: Path | None, prompt: str) -> dict:
    rng = np.random.default_rng(SEED)
    runner = picpp.build_fastwam_runner(model_dir=model_dir)
    height, width = runner.image_size
    images = [rng.random((3, height, width), dtype=np.float32) for _ in range(runner.num_cameras)]
    state = np.zeros(runner.state_dim, dtype=np.float32)

    for _ in range(WARMUP_ITERS):
        runner.run_once(images=images, prompt=prompt, state=state)

    actions = None
    wrapper_ms = []
    stage_ms: dict[str, list[float]] = {
        "preprocess_ms": [],
        "infer_ms": [],
        "vae_image_encoder_ms": [],
        "video_prefill_ms": [],
        "action_loop_ms": [],
        "action_decode_ms": [],
        "postprocess_ms": [],
    }
    for _ in range(MEASURE_ITERS):
        start = perf_counter()
        actions = runner.run_once(images=images, prompt=prompt, state=state)
        wrapper_ms.append((perf_counter() - start) * 1000.0)
        for key in stage_ms:
            stage_ms[key].append(float(runner.metadata[key]))

    if actions is None:
        raise RuntimeError("latency measurement did not run")

    metadata = dict(runner.metadata)
    metadata["output_shape"] = list(actions.shape)
    metadata["wrapper_ms"] = _mean(wrapper_ms)
    for key, values in stage_ms.items():
        metadata[key] = _mean(values)
    return metadata


def _run_qwenvla_latency(*, model_dir: Path | None) -> dict:
    rng = np.random.default_rng(SEED)
    runner = picpp.build_qwenvla_runner(model_dir=model_dir)
    height, width = runner.image_size
    images = [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for _ in range(runner.num_cameras)]
    state = np.zeros(runner.state_dim, dtype=np.float32)

    for _ in range(WARMUP_ITERS):
        runner.run_once(images=images, state=state)

    actions = None
    wrapper_ms = []
    stage_ms: dict[str, list[float]] = {
        "preprocess_ms": [],
        "infer_ms": [],
        "backbone_ms": [],
        "action_loop_ms": [],
        "postprocess_ms": [],
    }
    for _ in range(MEASURE_ITERS):
        start = perf_counter()
        actions = runner.run_once(images=images, state=state)
        wrapper_ms.append((perf_counter() - start) * 1000.0)
        for key in stage_ms:
            stage_ms[key].append(float(runner.metadata[key]))

    if actions is None:
        raise RuntimeError("latency measurement did not run")

    metadata = dict(runner.metadata)
    metadata["output_shape"] = list(actions.shape)
    metadata["wrapper_ms"] = _mean(wrapper_ms)
    for key, values in stage_ms.items():
        metadata[key] = _mean(values)
    return metadata


def _run_smolvla_latency(*, model_dir: Path | None) -> dict:
    rng = np.random.default_rng(SEED)
    runner = picpp.build_smolvla_runner(model_dir=model_dir)
    height, width = runner.image_size
    images = [rng.random((3, height, width), dtype=np.float32) for _ in range(runner.num_cameras)]
    state = np.zeros(runner.state_dim, dtype=np.float32)

    for _ in range(WARMUP_ITERS):
        runner.run_once(images=images, state=state)

    actions = None
    wrapper_ms = []
    stage_ms: dict[str, list[float]] = {
        "preprocess_ms": [],
        "infer_ms": [],
        "prefix_embed_ms": [],
        "prefix_lm_ms": [],
        "suffix_loop_ms": [],
        "postprocess_ms": [],
    }
    for _ in range(MEASURE_ITERS):
        start = perf_counter()
        actions = runner.run_once(images=images, state=state)
        wrapper_ms.append((perf_counter() - start) * 1000.0)
        for key in stage_ms:
            stage_ms[key].append(float(runner.metadata[key]))

    if actions is None:
        raise RuntimeError("latency measurement did not run")

    metadata = dict(runner.metadata)
    metadata["output_shape"] = list(actions.shape)
    metadata["wrapper_ms"] = _mean(wrapper_ms)
    for key, values in stage_ms.items():
        metadata[key] = _mean(values)
    return metadata


def run_latency(*, model: str, model_dir: Path | None, prompt: str) -> int:
    if model == "pi05":
        metadata = _run_pi05_latency(model_dir=model_dir, prompt=prompt)
    elif model == "fastwam":
        metadata = _run_fastwam_latency(model_dir=model_dir, prompt=prompt)
    elif model == "qwenvla":
        metadata = _run_qwenvla_latency(model_dir=model_dir)
    elif model == "smolvla":
        metadata = _run_smolvla_latency(model_dir=model_dir)
    else:
        raise ValueError(f"unsupported latency model: {model}")

    metadata["command"] = "latency"
    metadata["model"] = model
    metadata["warmup"] = WARMUP_ITERS
    metadata["iters"] = MEASURE_ITERS

    console.print_json(data=metadata)
    return 0
