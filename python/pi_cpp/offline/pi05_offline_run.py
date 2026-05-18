#!/usr/bin/env python3
"""Offline PI0.5 dataset wrapper around the pi.cpp C++ runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pi_cpp.offline.common import add_output_args, write_outputs

DEFAULT_PI05_ENGINE_DIR = Path("assets/pi05_aloha/engines")


def add_pi05_offline_args(
    parser: argparse.ArgumentParser,
    *,
    include_model: bool = True,
    include_outputs: bool = True,
) -> argparse.ArgumentParser:
    if include_model:
        parser.add_argument("--model", choices=["pi05"], default="pi05")
    parser.add_argument("--dataset", required=True, help="LeRobot dataset id")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--engine-dir", type=Path, default=DEFAULT_PI05_ENGINE_DIR)
    parser.add_argument("--model-ref")
    parser.add_argument("--default-model-ref", default="lerobot/pi05_base")
    parser.add_argument("--tokenizer", default="t5-small")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", "--denoise-steps", dest="steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    if include_outputs:
        add_output_args(parser)
    return parser


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an offline sample through the pi.cpp C++ runtime")
    add_pi05_offline_args(parser)
    args = parser.parse_args()

    from pi_cpp.offline.runtime import run_pi05_once

    run = run_pi05_once(args)
    write_outputs(args, run.action, run.metadata)
    print(json.dumps(run.metadata, indent=2, sort_keys=True))
    return run.status_code


if __name__ == "__main__":
    sys.exit(main())
