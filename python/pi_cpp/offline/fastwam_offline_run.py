#!/usr/bin/env python3
"""Offline FastWAM sample wrapper around the pi.cpp C++ runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pi_cpp.offline.common import add_output_args, write_outputs

DEFAULT_FASTWAM_ENGINE_DIR = Path("assets/fastwam_robotwin/engines")


def add_fastwam_offline_args(
    parser: argparse.ArgumentParser,
    *,
    include_model: bool = True,
    include_outputs: bool = True,
    dataset_only: bool = False,
) -> argparse.ArgumentParser:
    if include_model:
        parser.add_argument("--model", choices=["fastwam"], default="fastwam")
    if dataset_only:
        parser.add_argument("--dataset", required=True, help="LeRobot dataset id")
    else:
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--dataset", help="LeRobot dataset id")
        source.add_argument("--sample", type=Path, help="Legacy prepared .npz sample")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--head-camera-key")
    parser.add_argument("--left-camera-key")
    parser.add_argument("--right-camera-key")
    parser.add_argument("--state-key")
    parser.add_argument("--instruction-key")
    parser.add_argument("--engine-dir", type=Path, default=DEFAULT_FASTWAM_ENGINE_DIR)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--proprio-encoder-cache", type=Path, default=Path("artifacts/fastwam/proprio_encoder.pt"))
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--instruction")
    parser.add_argument("--text-cache-dir", type=Path, required=True)
    parser.add_argument("--text-cache-encoder-id", default="wan22ti2v5b")
    parser.add_argument("--text-context-len", type=int, default=128)
    parser.add_argument("--steps", "--num-inference-steps", dest="steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--scheduler-shift", type=float, default=5.0)
    parser.add_argument("--num-train-timesteps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    if include_outputs:
        add_output_args(parser)
    return parser


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an offline FastWAM sample through the pi.cpp C++ runtime")
    add_fastwam_offline_args(parser)
    args = parser.parse_args()

    from pi_cpp.offline.runtime import run_fastwam_once

    run = run_fastwam_once(
        checkpoint=args.checkpoint,
        dataset_stats=args.dataset_stats,
        text_cache_dir=args.text_cache_dir,
        dataset=args.dataset,
        sample=args.sample,
        episode_index=args.episode_index,
        frame_index=args.frame_index,
        revision=args.revision,
        engine_dir=args.engine_dir,
        instruction=args.instruction,
    )
    write_outputs(args, run.action, run.metadata)
    print(json.dumps(run.metadata, indent=2, sort_keys=True))
    return run.status_code


if __name__ == "__main__":
    sys.exit(main())
