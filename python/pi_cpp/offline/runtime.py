"""Reusable offline runtime calls for pi.cpp subcommands."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pi_cpp import FastWamOfflineRunner, Pi05OfflineRunner, SmolVlaOfflineRunner
from pi_cpp.offline.common import action_from_result, mean, percentile
from pi_cpp.offline.fastwam_inputs import prepare_fastwam_request
from pi_cpp.offline.pi05_inputs import prepare_dataset_request
from pi_cpp.offline.smolvla_inputs import prepare_smolvla_request

PI05_ACTION_SHAPE = (1, 50, 14)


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
    if model == "pi05":
        action = np.asarray(result.action, dtype=np.float32).reshape(PI05_ACTION_SHAPE)
        finite = bool(action.size > 0 and np.isfinite(action).all())
    else:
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


def _decode_minmax_action(result: Any, action_min: np.ndarray, action_max: np.ndarray) -> None:
    normalized = np.asarray(result.action, dtype=np.float32).reshape(PI05_ACTION_SHAPE)
    action_dim = normalized.shape[-1]
    mins = np.asarray(action_min, dtype=np.float32)[:action_dim]
    maxs = np.asarray(action_max, dtype=np.float32)[:action_dim]
    decoded = (normalized + 1.0) * 0.5 * (maxs - mins) + mins
    result.action[:] = decoded.reshape(-1).astype(np.float32).tolist()


def run_pi05_once(
    *,
    dataset: str,
    episode_index: int,
    frame_index: int,
    engine_dir: Path,
    model_ref: str | None,
    revision: str,
) -> OfflineRun:
    steps = 10
    warmup = 0
    iters = 1
    tensors, action_min, action_max, metadata = prepare_dataset_request(
        dataset=dataset,
        episode_index=episode_index,
        frame_index=frame_index,
        engine_dir=engine_dir,
        model_ref=model_ref,
        default_model_ref="lerobot/pi05_base",
        tokenizer="t5-small",
        revision=revision,
        device="cuda",
        steps=steps,
        warmup=warmup,
        iters=iters,
        seed=1234,
    )
    wrapper_start = time.perf_counter()
    active_runner = Pi05OfflineRunner(engine_dir)
    active_runner.load()
    load_ms = active_runner.load_ms

    result, timing = _run_iterations(
        model="pi05",
        result_fn=lambda: active_runner.run_once(tensors),
        warmup=warmup,
        iters=iters,
    )
    _decode_minmax_action(result, action_min, action_max)
    wrapper_ms = (time.perf_counter() - wrapper_start) * 1000.0
    return _finalize_result(
        model="pi05",
        result=result,
        metadata=metadata,
        load_ms=load_ms,
        wrapper_ms=wrapper_ms,
        timing=timing,
    )


def run_fastwam_once(
    *,
    checkpoint: Path,
    dataset_stats: Path,
    text_cache_dir: Path,
    dataset: str | None,
    sample: Path | None,
    episode_index: int,
    frame_index: int,
    revision: str,
    engine_dir: Path,
    instruction: str | None,
) -> OfflineRun:
    action_dim = 14
    steps = 10
    warmup = 0
    iters = 1
    tensors, scheduler_deltas, action_mean, action_std, metadata = prepare_fastwam_request(
        checkpoint=checkpoint,
        dataset_stats=dataset_stats,
        text_cache_dir=text_cache_dir,
        dataset=dataset,
        sample=sample,
        episode_index=episode_index,
        frame_index=frame_index,
        revision=revision,
        video_backend="pyav",
        head_camera_key=None,
        left_camera_key=None,
        right_camera_key=None,
        state_key=None,
        instruction_key=None,
        engine_dir=engine_dir,
        proprio_encoder_cache=Path("artifacts/fastwam/proprio_encoder.pt"),
        instruction=instruction,
        text_cache_encoder_id="wan22ti2v5b",
        text_context_len=128,
        steps=steps,
        action_horizon=32,
        action_dim=action_dim,
        scheduler_shift=5.0,
        num_train_timesteps=1000,
        warmup=warmup,
        iters=iters,
        seed=1234,
    )
    wrapper_start = time.perf_counter()
    active_runner = FastWamOfflineRunner(engine_dir)
    active_runner.load()
    load_ms = active_runner.load_ms

    result, timing = _run_iterations(
        model="fastwam",
        result_fn=lambda: active_runner.run_once(
            tensors,
            scheduler_deltas,
            action_mean,
            action_std,
            steps,
            action_dim,
        ),
        warmup=warmup,
        iters=iters,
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


def run_smolvla_once(
    *,
    dataset: str,
    episode_index: int,
    frame_index: int,
    revision: str,
    engine_dir: Path,
    model_ref: str,
    instruction: str | None,
) -> OfflineRun:
    action_dim = 6
    steps = 10
    warmup = 0
    iters = 1
    tensors, action_mean, action_std, metadata = prepare_smolvla_request(
        dataset=dataset,
        episode_index=episode_index,
        frame_index=frame_index,
        revision=revision,
        video_backend="pyav",
        engine_dir=engine_dir,
        model_ref=model_ref,
        model_cache_dir=None,
        camera1_key=None,
        camera2_key=None,
        camera3_key=None,
        state_key=None,
        instruction_key=None,
        instruction=instruction,
        state_stats_key="observation.state",
        action_stats_key="action",
        image_size=512,
        steps=steps,
        action_horizon=50,
        action_dim=action_dim,
        max_action_dim=32,
        max_state_dim=32,
        warmup=warmup,
        iters=iters,
        seed=1234,
    )
    wrapper_start = time.perf_counter()
    active_runner = SmolVlaOfflineRunner(engine_dir)
    active_runner.load()
    load_ms = active_runner.load_ms

    result, timing = _run_iterations(
        model="smolvla",
        result_fn=lambda: active_runner.run_once(
            tensors, action_mean, action_std, steps, action_dim
        ),
        warmup=warmup,
        iters=iters,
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
