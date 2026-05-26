"""Unified pi.cpp command-line entrypoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Annotated, Literal, Union

from rich.traceback import install as install_rich_traceback
import tyro

from pi_cpp.runner_wrapper import DEFAULT_PI05_MODEL_DIR

Model = Literal["pi05"]


@dataclass(kw_only=True)
class EvalConfig:
    model: Model
    dataset: str
    model_dir: Path = DEFAULT_PI05_MODEL_DIR


@dataclass(kw_only=True)
class LatencyConfig:
    model: Model
    model_dir: Path = DEFAULT_PI05_MODEL_DIR
    prompt: str = "pick up the red block"


Command = Union[
    Annotated[EvalConfig, tyro.conf.subcommand(name="eval")],
    Annotated[LatencyConfig, tyro.conf.subcommand(name="latency")],
]


def main(argv: list[str] | None = None) -> int:
    install_rich_traceback(show_locals=False)
    command = tyro.cli(Command, args=list(sys.argv[1:] if argv is None else argv), prog="picpp")

    if isinstance(command, EvalConfig):
        from pi_cpp.commands.eval import run_eval

        return run_eval(model=command.model, dataset=command.dataset, model_dir=command.model_dir)

    if isinstance(command, LatencyConfig):
        from pi_cpp.commands.latency import run_latency

        return run_latency(model_dir=command.model_dir, prompt=command.prompt)


if __name__ == "__main__":
    sys.exit(main())
