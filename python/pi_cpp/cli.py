"""Unified pi.cpp command-line entrypoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Annotated, Literal, Union

from rich.traceback import install as install_rich_traceback
import tyro

EvalModel = Literal["pi05", "fastwam"]
LatencyModel = Literal["pi05", "fastwam"]


@dataclass(kw_only=True)
class EvalConfig:
    model: EvalModel
    dataset: str
    model_dir: Path | None = None


@dataclass(kw_only=True)
class LatencyConfig:
    model: LatencyModel
    model_dir: Path | None = None
    prompt: str = "put the bowl on the plate"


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

        return run_latency(model=command.model, model_dir=command.model_dir, prompt=command.prompt)


if __name__ == "__main__":
    sys.exit(main())
