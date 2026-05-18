"""Unified pi.cpp command-line entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

from pi_cpp.offline.common import mean, percentile, write_outputs
from pi_cpp.offline.fastwam_offline_run import add_fastwam_offline_args
from pi_cpp.offline.pi05_offline_run import add_pi05_offline_args
from pi_cpp.offline.smolvla_offline_run import add_smolvla_offline_args

MODELS = ("pi05", "fastwam", "smolvla")


def _add_model_args(parser: argparse.ArgumentParser, *, model: str, command: str) -> None:
    if model == "pi05":
        add_pi05_offline_args(parser, include_model=False, include_outputs=False)
    elif model == "fastwam":
        add_fastwam_offline_args(
            parser,
            include_model=False,
            include_outputs=False,
            dataset_only=(command == "eval"),
        )
    elif model == "smolvla":
        add_smolvla_offline_args(parser, include_model=False, include_outputs=False)
    else:
        raise ValueError(f"unsupported model: {model}")


def _runner_class(model: str) -> Any:
    from pi_cpp import FastWamOfflineRunner, Pi05OfflineRunner, SmolVlaOfflineRunner

    if model == "pi05":
        return Pi05OfflineRunner
    if model == "fastwam":
        return FastWamOfflineRunner
    if model == "smolvla":
        return SmolVlaOfflineRunner
    raise ValueError(f"unsupported model: {model}")


def _run_once_fn(model: str) -> Callable[..., Any]:
    from pi_cpp.offline.runtime import run_fastwam_once, run_pi05_once, run_smolvla_once

    if model == "pi05":
        return run_pi05_once
    if model == "fastwam":
        return run_fastwam_once
    if model == "smolvla":
        return run_smolvla_once
    raise ValueError(f"unsupported model: {model}")


def _default_horizon(model: str, args: argparse.Namespace) -> int:
    if hasattr(args, "action_horizon"):
        return int(args.action_horizon)
    if model == "pi05":
        return 50
    raise ValueError(f"missing action horizon for model: {model}")


def _stage_keys(model: str) -> tuple[str, ...]:
    if model == "fastwam":
        return ("vae_image_encoder_ms", "video_prefill_ms", "action_loop_ms", "action_decode_ms")
    return ("prefix_embed_ms", "prefix_lm_ms", "suffix_loop_ms")


def _extract_model(command: str, argv: list[str]) -> str:
    selector = argparse.ArgumentParser(prog=f"picpp {command}", add_help=False)
    selector.add_argument("--model", choices=MODELS, required=True)
    parsed, _ = selector.parse_known_args(argv)
    return str(parsed.model)


def _build_command_parser(command: str, model: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"picpp {command}",
        description=f"Run pi.cpp {command} for {model}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", choices=MODELS, required=True)
    _add_model_args(parser, model=model, command=command)
    if command == "eval":
        parser.add_argument("--num-samples", type=int, default=10)
        parser.add_argument("--start-frame-index", type=int, default=0)
        parser.add_argument("--frame-stride", type=int, default=0)
        parser.add_argument("--gt-action-key", default="action")
        parser.add_argument("--float-action-dir", type=Path)
        parser.add_argument("--require-float", action="store_true")
        parser.add_argument("--output-json", type=Path)
    else:
        from pi_cpp.offline.common import add_output_args

        add_output_args(parser)
    return parser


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
    args: argparse.Namespace,
    sample_index: int,
    frame_index: int,
    run: Any,
    gt_action: Any,
) -> dict[str, Any]:
    from pi_cpp.eval.metrics import action_metrics, as_action_chunk

    deploy_action = as_action_chunk(run.action)
    prepare_ms = float(run.metadata.get("prepare_ms", 0.0))
    infer_ms = float(run.metadata["infer_ms"])
    report: dict[str, Any] = {
        "sample_index": sample_index,
        "episode_index": int(args.episode_index),
        "frame_index": int(frame_index),
        "action_shape": list(deploy_action.shape),
        "deploy_vs_gt": action_metrics(deploy_action, gt_action),
        "latency": {
            "prepare_ms": prepare_ms,
            "infer_ms": infer_ms,
            "prepare_plus_infer_ms": prepare_ms + infer_ms,
        },
    }
    for key in _stage_keys(args.model):
        if key in run.metadata:
            report["latency"][key] = float(run.metadata[key])

    float_action_dir = getattr(args, "float_action_dir", None)
    if float_action_dir is not None:
        path = _float_action_path(
            float_action_dir.expanduser(),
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
    prepare_ms = [float(sample["latency"]["prepare_ms"]) for sample in samples]
    infer_ms = [float(sample["latency"]["infer_ms"]) for sample in samples]
    prepare_plus_infer_ms = [
        float(sample["latency"]["prepare_plus_infer_ms"]) for sample in samples
    ]
    out: dict[str, Any] = {
        "model": model,
        "num_samples": len(samples),
        "prepare_ms": mean(prepare_ms),
        "infer_ms": mean(infer_ms),
        "infer_p50_ms": percentile(infer_ms, 0.50),
        "infer_p95_ms": percentile(infer_ms, 0.95),
        "prepare_plus_infer_ms": mean(prepare_plus_infer_ms),
        "deploy_vs_gt_mse": mean([float(sample["deploy_vs_gt"]["mse"]) for sample in samples]),
        "deploy_vs_gt_mae": mean([float(sample["deploy_vs_gt"]["mae"]) for sample in samples]),
        "deploy_vs_gt_max_abs": max(float(sample["deploy_vs_gt"]["max_abs"]) for sample in samples),
    }
    for key in _stage_keys(model):
        values = [float(sample["latency"][key]) for sample in samples if key in sample["latency"]]
        if values:
            out[key] = mean(values)

    float_samples = [sample for sample in samples if "float_vs_gt" in sample]
    if float_samples:
        out["float_num_samples"] = len(float_samples)
        out["float_vs_gt_mse"] = mean([float(sample["float_vs_gt"]["mse"]) for sample in float_samples])
        out["deploy_vs_float_mse"] = mean(
            [float(sample["deploy_vs_float"]["mse"]) for sample in float_samples]
        )
    return out


def run_eval(args: argparse.Namespace) -> int:
    from pi_cpp.eval.gt import action_chunk_from_dataset, load_lerobot_dataset, sample_frame_indices
    from pi_cpp.eval.metrics import as_action_chunk

    if args.num_samples <= 0:
        raise ValueError("num-samples must be positive")
    dataset = load_lerobot_dataset(
        repo_id=args.dataset,
        episode_index=args.episode_index,
        revision=args.revision,
        video_backend=getattr(args, "video_backend", "pyav"),
    )
    horizon = _default_horizon(args.model, args)
    frames = sample_frame_indices(
        dataset_length=len(dataset),
        horizon=horizon,
        count=args.num_samples,
        start=args.start_frame_index,
        stride=args.frame_stride,
    )

    runner = _runner_class(args.model)(args.engine_dir)
    runner_load_ms = runner.load()
    run_once = _run_once_fn(args.model)
    samples: list[dict[str, Any]] = []
    for sample_index, frame_index in enumerate(frames):
        args.frame_index = frame_index
        run = run_once(args, runner=runner)
        deploy_action = as_action_chunk(run.action)
        gt_action = action_chunk_from_dataset(
            dataset,
            frame_index=frame_index,
            horizon=deploy_action.shape[0],
            action_dim=deploy_action.shape[1],
            action_key=args.gt_action_key,
        )
        samples.append(
            _sample_report(
                args=args,
                sample_index=sample_index,
                frame_index=frame_index,
                run=run,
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
        "steps": args.steps,
        "warmup": args.warmup,
        "iters": args.iters,
        "gt_action_key": args.gt_action_key,
        "runner_load_ms": runner_load_ms,
        "summary": _summary(args.model, samples),
        "samples": samples,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


def run_latency(args: argparse.Namespace) -> int:
    run = _run_once_fn(args.model)(args)
    metadata = dict(run.metadata)
    metadata["command"] = "latency"
    write_outputs(args, run.action, metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return run.status_code


def _run_dynamic(command: str, argv: list[str]) -> int:
    if "--help" in argv or "-h" in argv:
        model = None
        for index, token in enumerate(argv):
            if token == "--model" and index + 1 < len(argv):
                model = argv[index + 1]
        if model is None:
            parser = argparse.ArgumentParser(
                prog=f"picpp {command}",
                description=f"Run pi.cpp {command}; pass --model for model-specific help.",
            )
            parser.add_argument("--model", choices=MODELS, required=True)
            parser.print_help()
            return 0

    model = _extract_model(command, argv)
    parser = _build_command_parser(command, model)
    args = parser.parse_args(argv)
    return run_eval(args) if command == "eval" else run_latency(args)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="picpp", description="pi.cpp runtime tools")
    parser.add_argument("command", choices=("eval", "latency"))
    if not argv or argv[0] in {"-h", "--help"}:
        parser.parse_args(argv)
        return 0
    command = argv[0]
    parser.parse_args([command])
    return _run_dynamic(command, argv[1:])


if __name__ == "__main__":
    sys.exit(main())
