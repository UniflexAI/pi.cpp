#!/usr/bin/env python3
"""Offline SmolVLA dataset wrapper around the pi.cpp C++ runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pi_cpp.offline.common import add_output_args, write_outputs

DEFAULT_SMOLVLA_ENGINE_DIR = Path("assets/smolvla_base/engines")


def add_smolvla_offline_args(
    parser: argparse.ArgumentParser,
    *,
    include_model: bool = True,
    include_outputs: bool = True,
) -> argparse.ArgumentParser:
    if include_model:
        parser.add_argument("--model", choices=["smolvla"], default="smolvla")
    parser.add_argument("--dataset", required=True, help="LeRobot dataset id")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--engine-dir", type=Path, default=DEFAULT_SMOLVLA_ENGINE_DIR)
    parser.add_argument("--model-ref", default="lerobot/smolvla_base")
    parser.add_argument("--model-cache-dir", type=Path)
    parser.add_argument("--camera1-key")
    parser.add_argument("--camera2-key")
    parser.add_argument("--camera3-key")
    parser.add_argument("--state-key")
    parser.add_argument("--instruction-key")
    parser.add_argument("--instruction")
    parser.add_argument("--state-stats-key", default="observation.state")
    parser.add_argument("--action-stats-key", default="action")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--steps", "--denoise-steps", dest="steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--max-action-dim", type=int, default=32)
    parser.add_argument("--max-state-dim", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    if include_outputs:
        add_output_args(parser)
    return parser


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an offline SmolVLA sample through the pi.cpp C++ runtime")
    add_smolvla_offline_args(parser)
    args = parser.parse_args()

    from pi_cpp.offline.runtime import run_smolvla_once

    run = run_smolvla_once(
        dataset=args.dataset,
        episode_index=args.episode_index,
        frame_index=args.frame_index,
        revision=args.revision,
        engine_dir=args.engine_dir,
        model_ref=args.model_ref,
        instruction=args.instruction,
    )
    write_outputs(args, run.action, run.metadata)
    print(json.dumps(run.metadata, indent=2, sort_keys=True))
    return run.status_code


if __name__ == "__main__":
    sys.exit(main())
