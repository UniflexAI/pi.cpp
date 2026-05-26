"""Eval command."""

from __future__ import annotations

from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from rich.console import Console
from rich.progress import track

import pi_cpp as picpp
from pi_cpp.eval.gt import default_dataset_root
from pi_cpp.eval.metrics import action_metrics

console = Console()

IMAGE_PREFIX = "observation.images."
STATE_KEY = "observation.state"
TASK_INDEX_KEY = "task_index"
ACTION_KEY = "action"


def run_eval(*, model: str, dataset: str, model_dir: Path) -> int:
    lerobot_dataset = LeRobotDataset(
        dataset,
        root=default_dataset_root(dataset),
        download_videos=True,
        video_backend="pyav",
    )
    runner = picpp.build_pi05_runner(model_dir=model_dir)
    image_keys = [key for key in lerobot_dataset.features if key.startswith(IMAGE_PREFIX)]
    action_horizon = int(runner.metadata["input_shapes"]["x_t"][1])
    episode_starts = lerobot_dataset.episode_data_index["from"].tolist()
    episode_ends = lerobot_dataset.episode_data_index["to"].tolist()
    totals = {"mse": 0.0, "l1": 0.0}
    samples = 0

    for episode_index, (episode_start, episode_end) in enumerate(
        track(list(zip(episode_starts, episode_ends, strict=True)), description="eval episodes")
    ):
        first_frame = int(episode_start)
        last_frame = int(episode_end) - action_horizon
        if last_frame < first_frame:
            continue

        for index in range(first_frame, last_frame + 1):
            chunk_items = [
                lerobot_dataset.hf_dataset[index + offset] for offset in range(action_horizon)
            ]
            item = lerobot_dataset[index]
            images = [item[key] for key in image_keys]
            state = np.ascontiguousarray(np.asarray(item[STATE_KEY]), dtype=np.float32)
            prompt = str(lerobot_dataset.meta.tasks[int(item[TASK_INDEX_KEY])]).strip()

            deploy_action = runner.run_once(images=images, prompt=prompt, state=state)
            gt_action = [
                np.asarray(item[ACTION_KEY], dtype=np.float32).reshape(-1)
                for item in chunk_items[: deploy_action.shape[0]]
            ]
            gt_action = np.asarray(gt_action, dtype=np.float32)
            metrics = action_metrics(deploy_action[:, : gt_action.shape[1]], gt_action)
            totals["mse"] += float(metrics["mse"])
            totals["l1"] += float(metrics["mae"])
            samples += 1

    console.print_json(
        data={
            "model": model,
            "dataset": lerobot_dataset.repo_id,
            "samples": samples,
            "mse": totals["mse"] / samples,
            "l1": totals["l1"] / samples,
        }
    )
    return 0
