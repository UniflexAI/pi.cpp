"""Unified pi.cpp command-line entrypoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Annotated, Literal, Union

from rich.traceback import install as install_rich_traceback
import tyro

from pi_cpp.runner_wrapper import DEFAULT_PI05_MODEL_DIR

Model = Literal["pi05", "fastwam", "smolvla"]
LatencyModel = Literal["pi05"]

@dataclass(kw_only=True)
class EvalConfig:
    model: Model
    dataset: str
    episode_index: int = 0
    engine_dir: Path | None = None
    revision: str = "main"
    num_samples: int = 10
    start_frame_index: int = 0
    frame_stride: int = 0
    model_ref: str | None = None
    checkpoint: Path | None = None
    dataset_stats: Path | None = None
    text_cache_dir: Path | None = None
    instruction: str | None = None
    float_action_dir: Path | None = None
    require_float: bool = False
    output_json: Path | None = None


@dataclass(kw_only=True)
class LatencyConfig:
    model: LatencyModel
    model_dir: Path | None = None
    prompt: str = "pick up the red block"


Command = Union[
    Annotated[EvalConfig, tyro.conf.subcommand(name="eval")],
    Annotated[LatencyConfig, tyro.conf.subcommand(name="latency")],
]


def _default_engine_dir(model: Model) -> Path:
    if model == "pi05":
        return DEFAULT_PI05_MODEL_DIR / "engines"
    if model == "fastwam":
        from pi_cpp.offline.fastwam_offline_run import DEFAULT_FASTWAM_ENGINE_DIR

        return DEFAULT_FASTWAM_ENGINE_DIR
    if model == "smolvla":
        from pi_cpp.offline.smolvla_offline_run import DEFAULT_SMOLVLA_ENGINE_DIR

        return DEFAULT_SMOLVLA_ENGINE_DIR
    raise ValueError(f"unsupported model: {model}")


def _normalize_common(args: EvalConfig | LatencyConfig) -> None:
    if isinstance(args, LatencyConfig):
        if args.model_dir is None:
            args.model_dir = DEFAULT_PI05_MODEL_DIR
        return

    if args.engine_dir is None:
        args.engine_dir = _default_engine_dir(args.model)
    if args.model == "smolvla" and args.model_ref is None:
        args.model_ref = "lerobot/smolvla_base"


def _validate_required(value: object, name: str, model: Model) -> None:
    if value is None:
        raise ValueError(f"{model} requires --{name.replace('_', '-')}")


def _validate_eval(args: EvalConfig) -> None:
    if args.model == "fastwam":
        _validate_required(args.checkpoint, "checkpoint", args.model)
        _validate_required(args.dataset_stats, "dataset_stats", args.model)
        _validate_required(args.text_cache_dir, "text_cache_dir", args.model)


def _validate_latency(args: LatencyConfig) -> None:
    if not args.prompt:
        raise ValueError("pi05 latency requires a non-empty prompt")


def main(argv: list[str] | None = None) -> int:
    install_rich_traceback(show_locals=False)
    args = tyro.cli(Command, args=list(sys.argv[1:] if argv is None else argv), prog="picpp")
    _normalize_common(args)

    if isinstance(args, EvalConfig):
        from pi_cpp.commands.eval import run_eval

        _validate_eval(args)
        return run_eval(args)

    if isinstance(args, LatencyConfig):
        from pi_cpp.commands.latency import run_latency

        _validate_latency(args)
        return run_latency(model_dir=args.model_dir, prompt=args.prompt)

    raise ValueError(f"unsupported command config: {type(args).__name__}")


if __name__ == "__main__":
    sys.exit(main())
