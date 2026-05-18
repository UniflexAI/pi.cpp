"""Reusable offline runtime calls for pi.cpp subcommands."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from pi_cpp import FastWamOfflineRunner, Pi05OfflineRunner, SmolVlaOfflineRunner
from pi_cpp.offline.common import action_from_result, mean, percentile
from pi_cpp.offline.fastwam_inputs import prepare_fastwam_request
from pi_cpp.offline.pi05_inputs import prepare_dataset_request
from pi_cpp.offline.smolvla_inputs import prepare_smolvla_request


@dataclass
class OfflineRun:
    action: np.ndarray
    metadata: dict[str, Any]
    status_code: int


@dataclass(frozen=True)
class RuntimeSpec:
    infer_keys: tuple[str, ...]


RUNTIME_SPECS = {
    "pi05": RuntimeSpec(
        infer_keys=("infer_ms", "prefix_embed_ms", "prefix_lm_ms", "suffix_loop_ms")
    ),
    "fastwam": RuntimeSpec(
        infer_keys=(
            "infer_ms",
            "vae_image_encoder_ms",
            "video_prefill_ms",
            "action_loop_ms",
            "action_decode_ms",
        )
    ),
    "smolvla": RuntimeSpec(
        infer_keys=("infer_ms", "prefix_embed_ms", "prefix_lm_ms", "suffix_loop_ms")
    ),
}


def _finalize_result(
    *,
    model: str,
    result: Any,
    metadata: dict[str, Any],
    load_ms: float,
    wrapper_ms: float,
    timing: dict[str, list[float]],
) -> OfflineRun:
    result_metadata = result.to_dict()
    result_metadata["load_ms"] = load_ms
    result_metadata["warmup"] = metadata["warmup"]
    result_metadata["iters"] = metadata["iters"]
    for name, values in timing.items():
        result_metadata[name] = mean(values)
    result_metadata["infer_p50_ms"] = percentile(timing["infer_ms"], 0.50)
    result_metadata["infer_p95_ms"] = percentile(timing["infer_ms"], 0.95)
    result_metadata["run_once_ms"] = result_metadata["infer_ms"]

    merged = dict(metadata)
    merged.update(result_metadata)
    action, finite = action_from_result(result, merged)
    merged["offline_wrapper_ms"] = wrapper_ms
    merged["finite"] = finite
    merged["output_semantics"] = "postprocessed_robot_action_chunk"
    if not finite:
        raise RuntimeError(f"{model} produced non-finite or empty action output")
    return OfflineRun(action=action, metadata=merged, status_code=0)


def _run_iterations(
    *,
    model: str,
    result_fn: Any,
    warmup: int,
    iters: int,
) -> tuple[Any, dict[str, list[float]]]:
    timing = {key: [] for key in RUNTIME_SPECS[model].infer_keys}
    result = None
    for index in range(warmup + iters):
        iteration = result_fn()
        if index < warmup:
            continue
        result = iteration
        for key in timing:
            timing[key].append(float(getattr(iteration, key)))

    if result is None:
        raise ValueError("iters must be positive")
    return result, timing


def run_pi05_once(args: argparse.Namespace, runner: Pi05OfflineRunner | None = None) -> OfflineRun:
    tensors, action_min, action_max, metadata = prepare_dataset_request(args)
    wrapper_start = time.perf_counter()
    active_runner = runner or Pi05OfflineRunner(args.engine_dir)
    load_ms = 0.0 if runner else active_runner.load()

    result, timing = _run_iterations(
        model="pi05",
        result_fn=lambda: active_runner.run_once(
            tensors, action_min, action_max, args.steps, metadata["action_dim"]
        ),
        warmup=args.warmup,
        iters=args.iters,
    )
    wrapper_ms = (time.perf_counter() - wrapper_start) * 1000.0
    return _finalize_result(
        model="pi05",
        result=result,
        metadata=metadata,
        load_ms=load_ms,
        wrapper_ms=wrapper_ms,
        timing=timing,
    )


def run_fastwam_once(args: argparse.Namespace, runner: FastWamOfflineRunner | None = None) -> OfflineRun:
    tensors, scheduler_deltas, action_mean, action_std, metadata = prepare_fastwam_request(args)
    wrapper_start = time.perf_counter()
    active_runner = runner or FastWamOfflineRunner(args.engine_dir)
    load_ms = 0.0 if runner else active_runner.load()

    result, timing = _run_iterations(
        model="fastwam",
        result_fn=lambda: active_runner.run_once(
            tensors,
            scheduler_deltas,
            action_mean,
            action_std,
            args.steps,
            args.action_dim,
        ),
        warmup=args.warmup,
        iters=args.iters,
    )
    wrapper_ms = (time.perf_counter() - wrapper_start) * 1000.0
    return _finalize_result(
        model="fastwam",
        result=result,
        metadata=metadata,
        load_ms=load_ms,
        wrapper_ms=wrapper_ms,
        timing=timing,
    )


def run_smolvla_once(args: argparse.Namespace, runner: SmolVlaOfflineRunner | None = None) -> OfflineRun:
    tensors, action_mean, action_std, metadata = prepare_smolvla_request(args)
    wrapper_start = time.perf_counter()
    active_runner = runner or SmolVlaOfflineRunner(args.engine_dir)
    load_ms = 0.0 if runner else active_runner.load()

    result, timing = _run_iterations(
        model="smolvla",
        result_fn=lambda: active_runner.run_once(
            tensors, action_mean, action_std, args.steps, args.action_dim
        ),
        warmup=args.warmup,
        iters=args.iters,
    )
    wrapper_ms = (time.perf_counter() - wrapper_start) * 1000.0
    return _finalize_result(
        model="smolvla",
        result=result,
        metadata=metadata,
        load_ms=load_ms,
        wrapper_ms=wrapper_ms,
        timing=timing,
    )
