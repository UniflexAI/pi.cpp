#!/usr/bin/env python3
"""Run one PI0.5 offline sample through the in-process C++ pipeline binding."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pi_cpp import run_pi05_once


def _load_lerobot_sample(dataset: str, episode_index: int, frame_index: int) -> dict[str, Any]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Python package `datasets` is required to read LeRobot datasets. "
            "Run `uv sync` inside the devcontainer."
        ) from exc

    ds = load_dataset(dataset, split="train")
    required_columns = {"episode_index", "frame_index"}
    missing = required_columns.difference(ds.column_names)
    if missing:
        raise RuntimeError(f"Dataset is missing LeRobot columns: {sorted(missing)}")

    matches = ds.filter(
        lambda row: row["episode_index"] == episode_index and row["frame_index"] == frame_index,
        desc="selecting LeRobot frame",
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one sample for episode_index={episode_index}, "
            f"frame_index={frame_index}; got {len(matches)}"
        )
    return dict(matches[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one PI0.5 LeRobot sample through C++ bindings")
    parser.add_argument("--dataset", required=True, help="LeRobot dataset path or Hugging Face dataset id")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--asset-dir", type=Path, default=Path("assets/pi05_aloha"))
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--skip-dataset-load", action="store_true")
    args = parser.parse_args()

    sample_keys: list[str] = []
    if not args.skip_dataset_load:
        sample = _load_lerobot_sample(args.dataset, args.episode_index, args.frame_index)
        sample_keys = sorted(sample.keys())

    start = time.perf_counter()
    result = run_pi05_once(args.asset_dir, args.denoise_steps).to_dict()
    wrapper_ms = (time.perf_counter() - start) * 1000.0

    result.update(
        {
            "offline_wrapper_ms": wrapper_ms,
            "dataset": args.dataset,
            "episode_index": args.episode_index,
            "frame_index": args.frame_index,
            "sample_keys": sample_keys,
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else int(result["status_code"])


if __name__ == "__main__":
    sys.exit(main())
