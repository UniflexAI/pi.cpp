"""Evaluation command implementation for the pi.cpp CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from pi_cpp.offline.common import mean, percentile

console = Console()


def _float_action_path(root: Path, *, episode: int, frame: int, sample_index: int) -> Path | None:
    candidates = (
        root / f"ep{episode}_frame{frame}.npy",
        root / f"episode_{episode}_frame_{frame}.npy",
        root / f"sample_{sample_index:03d}.npy",
    )
    for path in candidates:
        if path.exists():
            return path
    return None


def _sample_report(
    *,
    args: Any,
    sample_index: int,
    frame_index: int,
    inference: Any,
    gt_action: Any,
) -> dict[str, Any]:
    from pi_cpp.eval.metrics import action_metrics, as_action_chunk

    deploy_action = as_action_chunk(inference.action)
    report: dict[str, Any] = {
        "sample_index": sample_index,
        "episode_index": int(args.episode_index),
        "frame_index": int(frame_index),
        "action_shape": list(deploy_action.shape),
        "deploy_vs_gt": action_metrics(deploy_action, gt_action),
        "metadata": inference.metadata,
    }

    if args.float_action_dir is not None:
        path = _float_action_path(
            args.float_action_dir.expanduser(),
            episode=int(args.episode_index),
            frame=int(frame_index),
            sample_index=sample_index,
        )
        if path is None and args.require_float:
            raise FileNotFoundError(
                f"missing float action for episode={args.episode_index}, frame={frame_index}"
            )
        if path is not None:
            import numpy as np

            float_action = np.load(path)
            report["float_action_path"] = str(path)
            report["float_vs_gt"] = action_metrics(float_action, gt_action)
            report["deploy_vs_float"] = action_metrics(deploy_action, float_action)
    return report


def _summary(model: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    prepare_ms = [float(sample["metadata"].get("prepare_ms", 0.0)) for sample in samples]
    infer_ms = [float(sample["metadata"]["infer_ms"]) for sample in samples]
    out: dict[str, Any] = {
        "model": model,
        "num_samples": len(samples),
        "prepare_ms": mean(prepare_ms),
        "infer_ms": mean(infer_ms),
        "infer_p50_ms": percentile(infer_ms, 0.50),
        "infer_p95_ms": percentile(infer_ms, 0.95),
        "prepare_plus_infer_ms": mean(
            [prepare + infer for prepare, infer in zip(prepare_ms, infer_ms)]
        ),
        "deploy_vs_gt_mse": mean([float(sample["deploy_vs_gt"]["mse"]) for sample in samples]),
        "deploy_vs_gt_mae": mean([float(sample["deploy_vs_gt"]["mae"]) for sample in samples]),
        "deploy_vs_gt_max_abs": max(float(sample["deploy_vs_gt"]["max_abs"]) for sample in samples),
    }

    float_samples = [sample for sample in samples if "float_vs_gt" in sample]
    if float_samples:
        out["float_num_samples"] = len(float_samples)
        out["float_vs_gt_mse"] = mean(
            [float(sample["float_vs_gt"]["mse"]) for sample in float_samples]
        )
        out["deploy_vs_float_mse"] = mean(
            [float(sample["deploy_vs_float"]["mse"]) for sample in float_samples]
        )
    return out


def run_eval(args: Any) -> int:
    from pi_cpp.eval.gt import action_chunk_from_dataset, load_lerobot_dataset, sample_frame_indices
    from pi_cpp.eval.metrics import as_action_chunk

    if args.num_samples <= 0:
        raise ValueError("num-samples must be positive")
    dataset = load_lerobot_dataset(
        repo_id=args.dataset,
        episode_index=args.episode_index,
        revision=args.revision,
        video_backend="pyav",
    )
    horizon = getattr(args, "action_horizon", 50)
    frames = sample_frame_indices(
        dataset_length=len(dataset),
        horizon=horizon,
        count=args.num_samples,
        start=args.start_frame_index,
        stride=args.frame_stride,
    )

    from pi_cpp.offline.runtime import run_fastwam_once, run_pi05_once, run_smolvla_once

    if args.model == "pi05":
        def run_once(frame_index: int) -> Any:
            return run_pi05_once(
                dataset=args.dataset,
                episode_index=args.episode_index,
                frame_index=frame_index,
                engine_dir=args.engine_dir,
                model_ref=args.model_ref,
                revision=args.revision,
            )
    elif args.model == "fastwam":
        def run_once(frame_index: int) -> Any:
            return run_fastwam_once(
                checkpoint=args.checkpoint,
                dataset_stats=args.dataset_stats,
                text_cache_dir=args.text_cache_dir,
                dataset=args.dataset,
                sample=None,
                episode_index=args.episode_index,
                frame_index=frame_index,
                revision=args.revision,
                engine_dir=args.engine_dir,
                instruction=args.instruction,
            )
    elif args.model == "smolvla":
        def run_once(frame_index: int) -> Any:
            return run_smolvla_once(
                dataset=args.dataset,
                episode_index=args.episode_index,
                frame_index=frame_index,
                revision=args.revision,
                engine_dir=args.engine_dir,
                model_ref=args.model_ref,
                instruction=args.instruction,
            )
    else:
        raise ValueError(f"unsupported model: {args.model}")

    samples: list[dict[str, Any]] = []
    for sample_index, frame_index in enumerate(frames):
        inference = run_once(frame_index)
        deploy_action = as_action_chunk(inference.action)
        gt_action = action_chunk_from_dataset(
            dataset,
            frame_index=frame_index,
            horizon=deploy_action.shape[0],
            action_dim=deploy_action.shape[1],
            action_key="action",
        )
        samples.append(
            _sample_report(
                args=args,
                sample_index=sample_index,
                frame_index=frame_index,
                inference=inference,
                gt_action=gt_action,
            )
        )

    metadata = {
        "command": "eval",
        "runtime_mode": "python_wrapper_pybind_cpp_runtime",
        "model": args.model,
        "dataset": args.dataset,
        "episode_index": args.episode_index,
        "frame_indices": frames,
        "frame_stride": args.frame_stride,
        "engine_dir": str(args.engine_dir),
        "summary": _summary(args.model, samples),
        "samples": samples,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    console.print_json(data=metadata)
    return 0
