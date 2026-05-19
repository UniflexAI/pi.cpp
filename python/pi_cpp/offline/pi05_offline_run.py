#!/usr/bin/env python3
"""Small PI0.5 offline runner over the public pi_cpp wrapper."""

from __future__ import annotations

import numpy as np

from pi_cpp.runner_wrapper import DEFAULT_PI05_MODEL_DIR


def main() -> int:
    import pi_cpp as picpp

    images = [np.random.rand(3, 224, 224).astype(np.float32) for _ in range(3)]
    state = np.zeros(14, dtype=np.float32)

    runner = picpp.build_pi05_runner(
        model_dir=DEFAULT_PI05_MODEL_DIR,
    )
    actions = runner.run_once(
        images=images,
        prompt="pick up the red block",
        state=state,
    )
    print(actions)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
