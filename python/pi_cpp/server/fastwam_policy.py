"""FastWAM policy adapter for websocket serving."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from policy_websocket import BasePolicy
import pi_cpp as picpp


@dataclass
class FastWamPolicy(BasePolicy):
    model_dir: Path

    def __post_init__(self) -> None:
        self._runner = picpp.build_fastwam_runner(model_dir=self.model_dir)
        self.action_horizon = self._runner.action_horizon
        self.action_dim = self._runner.action_dim
        self.image_size = self._runner.image_size
        self.num_cameras = self._runner.num_cameras
        self.state_dim = self._runner.state_dim

    def infer(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        actions = np.asarray(
            self._runner.run_once(
                images=obs["images"],
                prompt=str(obs["task"]),
                state=obs["state"],
            ),
            dtype=np.float32,
        )
        actions[:, -1] = 1.0 - 2.0 * actions[:, -1]
        actions[:, -1] = np.sign(actions[:, -1])
        return {"actions": actions}
