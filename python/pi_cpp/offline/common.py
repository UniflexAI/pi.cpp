"""Shared helpers for pi.cpp offline Python wrappers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = int(math.ceil(percentile_value * len(ordered)))
    index = min(len(ordered) - 1, max(1, rank) - 1)
    return float(ordered[index])


def action_from_result(result: Any, metadata: dict[str, Any]) -> tuple[Any, bool]:
    import numpy as np

    action_shape = list(metadata.get("action_shape", []))
    action = np.asarray(result.action, dtype=np.float32)
    action = action.reshape(action_shape)
    finite = bool(action.size > 0 and np.isfinite(action).all())
    return action, finite


def write_outputs(args: argparse.Namespace, action: Any, metadata: dict[str, Any]) -> None:
    import numpy as np

    output_action_bin = getattr(args, "output_action_bin", None)
    if output_action_bin is not None:
        output_action_bin.parent.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(action.astype(np.float32)).tofile(output_action_bin)
        metadata["output_action_bin"] = str(output_action_bin)

    output_json = getattr(args, "output_json", None)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-action-bin", type=Path)
