#!/usr/bin/env python3
"""Offline FastWAM sample wrapper around the pi.cpp C++ runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pi_cpp as picpp

from pi_cpp.offline.common import add_output_args, write_outputs
from pi_cpp.offline.fastwam_inputs import _load_lerobot_sample, _load_npz_sample
from pi_cpp.runner_wrapper import DEFAULT_FASTWAM_MODEL_DIR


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
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_FASTWAM_MODEL_DIR)
    parser.add_argument("--instruction")
    if include_outputs:
        add_output_args(parser)
    return parser


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an offline FastWAM sample through the pi.cpp C++ runtime")
    add_fastwam_offline_args(parser)
    args = parser.parse_args()

    if args.dataset is not None:
        source_sample, sample_instruction, source_metadata = _load_lerobot_sample(
            dataset=args.dataset,
            episode_index=args.episode_index,
            frame_index=args.frame_index,
            revision=args.revision,
            video_backend="pyav",
            head_camera_key=args.head_camera_key,
            left_camera_key=args.left_camera_key,
            right_camera_key=args.right_camera_key,
            state_key=args.state_key,
            instruction_key=args.instruction_key,
            instruction=args.instruction,
        )
    else:
        source_sample, sample_instruction, source_metadata = _load_npz_sample(args.sample)

    resolved_instruction = args.instruction or sample_instruction
    runner = picpp.build_fastwam_runner(model_dir=args.model_dir)
    action = runner.run_once(
        images=[source_sample["head_rgb"], source_sample["left_rgb"], source_sample["right_rgb"]],
        prompt=resolved_instruction,
        state=source_sample["state"],
    )
    metadata = dict(runner.metadata)
    metadata.update(source_metadata)
    metadata["instruction"] = resolved_instruction
    write_outputs(args, action, metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
