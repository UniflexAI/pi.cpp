"""Eval command."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import track

import pi_cpp as picpp
from pi_cpp.eval.gt import default_dataset_root
from pi_cpp.eval.metrics import action_metrics

IMAGE_PREFIX = "observation.images."
STATE_KEY = "observation.state"
TASK_INDEX_KEY = "task_index"
ACTION_KEY = "action"
PI05_LIBERO_IMAGE_KEYS = (
    "observation.images.image",
    "observation.images.wrist_image",
)
PI05_LIBERO_IMAGE2_KEYS = (
    "observation.images.image",
    "observation.images.image2",
)
FASTWAM_LIBERO_IMAGE_KEYS = (
    "observation.images.image",
    "observation.images.wrist_image",
)
FASTWAM_ROBOTWIN_IMAGE_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
QWENVLA_LIBERO_IMAGE_KEYS = (
    "observation.images.image",
    "observation.images.wrist_image",
)
QWENVLA_LIBERO_IMAGE2_KEYS = (
    "observation.images.image",
    "observation.images.image2",
)
SMOLVLA_LIBERO_IMAGE_KEYS = (
    "observation.images.image",
    "observation.images.wrist_image",
)
SMOLVLA_LIBERO_IMAGE2_KEYS = (
    "observation.images.image",
    "observation.images.image2",
)

console = Console()


def _load_dataset(dataset: str):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        dataset,
        root=default_dataset_root(dataset),
        download_videos=True,
        video_backend="pyav",
    )


def _episode_ranges(lerobot_dataset) -> tuple[list[int], list[int]]:
    if hasattr(lerobot_dataset, "episode_data_index"):
        return (
            lerobot_dataset.episode_data_index["from"].tolist(),
            lerobot_dataset.episode_data_index["to"].tolist(),
        )

    starts = []
    ends = []
    path = default_dataset_root(lerobot_dataset.repo_id) / "meta" / "episodes.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        starts.append(int(row["dataset_from_index"]))
        ends.append(int(row["dataset_to_index"]))
    return starts, ends


def _task_text(lerobot_dataset, item: dict) -> str:
    if "task" in item:
        return str(item["task"]).strip()

    task_index = int(item[TASK_INDEX_KEY])
    tasks = lerobot_dataset.meta.tasks
    if hasattr(tasks, "index") and hasattr(tasks, "columns") and "task_index" in tasks.columns:
        return str(tasks.index[tasks["task_index"] == task_index][0]).strip()
    return str(tasks[task_index]).strip()


def _normalized_task_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _run_pi05_eval(*, dataset: str, model_dir: Path | None) -> int:
    lerobot_dataset = _load_dataset(dataset)
    runner = picpp.build_pi05_runner(model_dir=model_dir)
    image_keys = (
        PI05_LIBERO_IMAGE_KEYS
        if PI05_LIBERO_IMAGE_KEYS[1] in lerobot_dataset.features
        else PI05_LIBERO_IMAGE2_KEYS
    )
    action_steps = runner.spec.action_steps
    episode_starts, episode_ends = _episode_ranges(lerobot_dataset)
    totals = {"mse": 0.0, "l1": 0.0}
    samples = 0

    for episode_index, (episode_start, episode_end) in enumerate(
        track(list(zip(episode_starts, episode_ends, strict=True)), description="eval episodes")
    ):
        first_frame = int(episode_start)
        last_frame = int(episode_end) - action_steps
        if last_frame < first_frame:
            continue

        for index in range(first_frame, last_frame + 1):
            chunk_items = [
                lerobot_dataset.hf_dataset[index + offset] for offset in range(action_steps)
            ]
            item = lerobot_dataset[index]
            images = [item[key] for key in image_keys]
            state = np.ascontiguousarray(np.asarray(item[STATE_KEY]), dtype=np.float32)
            prompt = _task_text(lerobot_dataset, item)
            deploy_action = runner.run_once(images=images, prompt=prompt, state=state)[:action_steps]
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
            "model": "pi05",
            "dataset": lerobot_dataset.repo_id,
            "action_horizon": runner.spec.action_horizon,
            "action_steps": action_steps,
            "samples": samples,
            "mse": totals["mse"] / samples,
            "l1": totals["l1"] / samples,
        }
    )
    return 0


def _run_fastwam_eval(*, dataset: str, model_dir: Path | None) -> int:
    lerobot_dataset = _load_dataset(dataset)
    runner = picpp.build_fastwam_runner(model_dir=model_dir)
    image_keys = FASTWAM_LIBERO_IMAGE_KEYS if runner.num_cameras == 2 else FASTWAM_ROBOTWIN_IMAGE_KEYS
    action_horizon = runner.action_horizon
    episode_starts, episode_ends = _episode_ranges(lerobot_dataset)
    totals = {"mse": 0.0, "l1": 0.0}
    samples = 0

    for episode_start, episode_end in track(
        zip(episode_starts, episode_ends, strict=True),
        total=len(episode_starts),
        description="eval episodes",
    ):
        first_frame = int(episode_start)
        last_frame = int(episode_end) - action_horizon
        if last_frame < first_frame:
            continue

        for index in range(first_frame, last_frame + 1):
            chunk_items = [lerobot_dataset[index + offset] for offset in range(action_horizon)]
            item = chunk_items[0]
            images = [item[key] for key in image_keys]
            state = np.ascontiguousarray(np.asarray(item[STATE_KEY]), dtype=np.float32)
            prompt = _task_text(lerobot_dataset, item)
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
            "model": "fastwam",
            "dataset": lerobot_dataset.repo_id,
            "samples": samples,
            "mse": totals["mse"] / samples,
            "l1": totals["l1"] / samples,
        }
    )
    return 0


def _run_qwenvla_eval(*, dataset: str, model_dir: Path | None) -> int:
    lerobot_dataset = _load_dataset(dataset)
    runner = picpp.build_qwenvla_runner(model_dir=model_dir)
    image_keys = (
        QWENVLA_LIBERO_IMAGE_KEYS
        if QWENVLA_LIBERO_IMAGE_KEYS[1] in lerobot_dataset.features
        else QWENVLA_LIBERO_IMAGE2_KEYS
    )
    prompt_by_task = {
        _normalized_task_text(str(row["task"])): str(row["task"])
        for row in runner.prompt_cache_index
    }
    action_min = np.asarray(lerobot_dataset.meta.stats[ACTION_KEY]["min"], dtype=np.float32).reshape(-1)
    gt_gripper_is_signed = bool(action_min[-1] < 0.0)
    action_horizon = runner.action_horizon
    episode_starts, episode_ends = _episode_ranges(lerobot_dataset)
    totals = {"mse": 0.0, "l1": 0.0}
    samples = 0

    for episode_start, episode_end in track(
        zip(episode_starts, episode_ends, strict=True),
        total=len(episode_starts),
        description="eval episodes",
    ):
        first_frame = int(episode_start)
        last_frame = int(episode_end) - action_horizon
        if last_frame < first_frame:
            continue

        for index in range(first_frame, last_frame + 1):
            chunk_items = [lerobot_dataset[index + offset] for offset in range(action_horizon)]
            item = chunk_items[0]
            images = [item[key] for key in image_keys]
            task = _task_text(lerobot_dataset, item)
            prompt = prompt_by_task[_normalized_task_text(task)]
            deploy_action = runner.run_once(images=images, prompt=prompt, state=None)
            gt_action = [
                np.asarray(item[ACTION_KEY], dtype=np.float32).reshape(-1)
                for item in chunk_items[: deploy_action.shape[0]]
            ]
            gt_action = np.asarray(gt_action, dtype=np.float32)
            if gt_gripper_is_signed:
                deploy_action = deploy_action.copy()
                deploy_action[:, -1] = 1.0 - 2.0 * (deploy_action[:, -1] > 0.5)
            metrics = action_metrics(deploy_action[:, : gt_action.shape[1]], gt_action)
            totals["mse"] += float(metrics["mse"])
            totals["l1"] += float(metrics["mae"])
            samples += 1

    console.print_json(
        data={
            "model": "qwenvla",
            "dataset": lerobot_dataset.repo_id,
            "samples": samples,
            "mse": totals["mse"] / samples,
            "l1": totals["l1"] / samples,
        }
    )
    return 0


def _run_smolvla_eval(*, dataset: str, model_dir: Path | None) -> int:
    lerobot_dataset = _load_dataset(dataset)
    runner = picpp.build_smolvla_runner(model_dir=model_dir)
    image_keys = (
        SMOLVLA_LIBERO_IMAGE_KEYS
        if SMOLVLA_LIBERO_IMAGE_KEYS[1] in lerobot_dataset.features
        else SMOLVLA_LIBERO_IMAGE2_KEYS
    )
    prompt_by_task = {
        _normalized_task_text(str(row["task"])): str(row["task"])
        for row in runner.prompt_cache_index
    }
    action_horizon = runner.action_horizon
    episode_starts, episode_ends = _episode_ranges(lerobot_dataset)
    totals = {"mse": 0.0, "l1": 0.0}
    samples = 0

    for episode_start, episode_end in track(
        zip(episode_starts, episode_ends, strict=True),
        total=len(episode_starts),
        description="eval episodes",
    ):
        first_frame = int(episode_start)
        last_frame = int(episode_end) - action_horizon
        if last_frame < first_frame:
            continue

        for index in range(first_frame, last_frame + 1):
            chunk_items = [lerobot_dataset[index + offset] for offset in range(action_horizon)]
            item = chunk_items[0]
            images = [item[key] for key in image_keys]
            state = np.ascontiguousarray(np.asarray(item[STATE_KEY]), dtype=np.float32)
            task = _task_text(lerobot_dataset, item)
            prompt = prompt_by_task[_normalized_task_text(task)]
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
            "model": "smolvla",
            "dataset": lerobot_dataset.repo_id,
            "samples": samples,
            "mse": totals["mse"] / samples,
            "l1": totals["l1"] / samples,
        }
    )
    return 0


def run_eval(*, model: str, dataset: str, model_dir: Path | None) -> int:
    if model == "pi05":
        return _run_pi05_eval(dataset=dataset, model_dir=model_dir)
    if model == "fastwam":
        return _run_fastwam_eval(dataset=dataset, model_dir=model_dir)
    if model == "qwenvla":
        return _run_qwenvla_eval(dataset=dataset, model_dir=model_dir)
    if model == "smolvla":
        return _run_smolvla_eval(dataset=dataset, model_dir=model_dir)
    raise ValueError(f"unsupported eval model: {model}")
