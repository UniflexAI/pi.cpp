"""Closed-loop LIBERO client command."""

from __future__ import annotations
from collections import deque
from functools import partial
import pickle
from pathlib import Path
from time import perf_counter
from typing import Any
import zipfile
import numpy as np
from policy_websocket import WebsocketClientPolicy
import policy_websocket.websocket_client as websocket_client_module
from rich.console import Console
from rich.progress import track

console = Console()

TASK_SUITE_NAMES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
LIBERO_RESOLUTION = 256
ACTION_DIM = 7
TRIALS_PER_TASK = 10
DEFAULT_SEED = 7
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

PI05_NUM_STEPS_WAIT = 10
PI05_REPLAN_STEPS = 5
PI05_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

FASTWAM_NUM_STEPS_WAIT = 30
FASTWAM_REPLAN_STEPS = 10
FASTWAM_MAX_STEPS = {
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
}

QWENVLA_NUM_STEPS_WAIT = 10
QWENVLA_REPLAN_STEPS = 8
QWENVLA_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

SMOLVLA_NUM_STEPS_WAIT = 10
SMOLVLA_REPLAN_STEPS = 10
SMOLVLA_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
websocket_client_module.websockets.sync.client.connect = partial(
    websocket_client_module.websockets.sync.client.connect,
    ping_interval=None,
    ping_timeout=None,
)


def _quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    denom = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(denom, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / denom


def _model_eval_config(model: str, task_suite_name: str) -> tuple[int, int, int]:
    if model == "pi05":
        return PI05_MAX_STEPS[task_suite_name], PI05_NUM_STEPS_WAIT, PI05_REPLAN_STEPS
    if model == "fastwam":
        return FASTWAM_MAX_STEPS[task_suite_name], FASTWAM_NUM_STEPS_WAIT, FASTWAM_REPLAN_STEPS
    if model == "qwenvla":
        return QWENVLA_MAX_STEPS[task_suite_name], QWENVLA_NUM_STEPS_WAIT, QWENVLA_REPLAN_STEPS
    if model == "smolvla":
        return SMOLVLA_MAX_STEPS[task_suite_name], SMOLVLA_NUM_STEPS_WAIT, SMOLVLA_REPLAN_STEPS
    raise ValueError(f"unsupported client model: {model}")


def _task_language(path: Path, model: str) -> str:
    if model == "qwenvla":
        name = path.name
        if name[0].isupper():
            offset = 8 if "SCENE10" in name else 7
            name = name[name.find("SCENE") + offset :]
        return name.removesuffix(".bddl").replace("_", " ")

    for line in path.read_text().splitlines():
        text = line.strip()
        if text.startswith("(:language "):
            return text.removeprefix("(:language ").removesuffix(")")
    raise ValueError(f"LIBERO task language not found in {path}")


def _make_env(env_cls: Any, task_bddl_file: Path, model: str) -> tuple[Any, str]:
    env = env_cls(
        bddl_file_name=str(task_bddl_file),
        camera_heights=LIBERO_RESOLUTION,
        camera_widths=LIBERO_RESOLUTION,
    )
    return env, _task_language(task_bddl_file, model)


def _run_episode(
    *,
    client: WebsocketClientPolicy,
    env: Any,
    initial_state: np.ndarray,
    task_description: str,
    max_steps: int,
    num_steps_wait: int,
    replan_steps: int,
) -> dict[str, object]:
    episode_start = perf_counter()
    env.reset()
    obs = env.set_init_state(initial_state)

    action_plan: deque[np.ndarray] = deque()
    episode_reward = 0.0
    episode_len = 0
    episode_roundtrip_ms: list[float] = []
    server_infer_ms: list[float] = []
    success = False
    step_count = 0

    for _ in range(max_steps + num_steps_wait):
        if step_count < num_steps_wait:
            obs, reward, done, _ = env.step(LIBERO_DUMMY_ACTION)
            episode_reward += float(reward)
            episode_len += 1
            step_count += 1
            if done:
                success = True
                break
            continue

        if not action_plan:
            roundtrip_start = perf_counter()
            state = np.concatenate(
                (
                    np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1),
                    _quat_to_axis_angle(obs["robot0_eef_quat"]),
                    np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
                ),
            )
            result = client.infer(
                {
                    "images": [
                        np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                        np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
                    ],
                    "state": np.ascontiguousarray(state),
                    "task": task_description,
                }
            )
            episode_roundtrip_ms.append((perf_counter() - roundtrip_start) * 1000.0)
            server_infer_ms.append(float(result["server_timing"]["infer_ms"]))
            action_chunk = np.asarray(result["actions"], dtype=np.float32)
            action_plan.extend(action_chunk[:replan_steps])

        action = np.asarray(action_plan.popleft(), dtype=np.float32)[:ACTION_DIM]
        obs, reward, done, _ = env.step(action.tolist())
        episode_reward += float(reward)
        episode_len += 1
        step_count += 1
        if done:
            success = True
            break

    return {
        "success": success,
        "reward": episode_reward,
        "episode_len": episode_len,
        "wall_time_s": perf_counter() - episode_start,
        "mean_client_roundtrip_ms": float(np.mean(episode_roundtrip_ms)) if episode_roundtrip_ms else 0.0,
        "mean_server_infer_ms": float(np.mean(server_infer_ms)) if server_infer_ms else 0.0,
        "client_roundtrip_ms": episode_roundtrip_ms,
        "server_infer_ms": server_infer_ms,
    }


def run_client(*, host: str, port: int) -> int:
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    client_start = perf_counter()
    client = WebsocketClientPolicy(host=host, port=port)
    metadata = client.get_server_metadata()
    model = str(metadata["model"])

    suite_results: list[dict[str, object]] = []
    all_episode_results: list[dict[str, object]] = []
    all_client_roundtrip_ms: list[float] = []
    all_server_infer_ms: list[float] = []
    total_successes = 0
    total_episodes = 0

    for task_suite_name in track(TASK_SUITE_NAMES, description="libero suites"):
        bddl_dir = Path(get_libero_path("bddl_files")) / task_suite_name
        init_states_dir = Path(get_libero_path("init_states")) / task_suite_name
        task_bddl_files = sorted(bddl_dir.glob("*.bddl"))
        max_steps, num_steps_wait, replan_steps = _model_eval_config(model, task_suite_name)
        suite_successes = 0
        suite_episodes = 0
        task_results: list[dict[str, object]] = []

        for task_id, task_bddl_file in track(enumerate(task_bddl_files), total=len(task_bddl_files), description=task_suite_name):
            with zipfile.ZipFile(init_states_dir / f"{task_bddl_file.stem}.pruned_init") as archive:
                initial_states = pickle.loads(archive.read("archive/data.pkl"))
            env, task_description = _make_env(OffScreenRenderEnv, task_bddl_file, model)
            env.seed(DEFAULT_SEED)

            task_successes = 0
            task_episode_results: list[dict[str, object]] = []
            for init_state_id in range(TRIALS_PER_TASK):
                episode_result = _run_episode(
                    client=client,
                    env=env,
                    initial_state=initial_states[init_state_id],
                    task_description=task_description,
                    max_steps=max_steps,
                    num_steps_wait=num_steps_wait,
                    replan_steps=replan_steps,
                )
                task_successes += int(episode_result["success"])
                suite_successes += int(episode_result["success"])
                total_successes += int(episode_result["success"])
                suite_episodes += 1
                total_episodes += 1
                all_client_roundtrip_ms.extend(episode_result["client_roundtrip_ms"])
                all_server_infer_ms.extend(episode_result["server_infer_ms"])

                detail = {
                    "suite": task_suite_name,
                    "task_id": task_id,
                    "init_state_id": init_state_id,
                    "task": task_description,
                    "success": episode_result["success"],
                    "reward": episode_result["reward"],
                    "episode_len": episode_result["episode_len"],
                    "wall_time_s": episode_result["wall_time_s"],
                    "mean_client_roundtrip_ms": episode_result["mean_client_roundtrip_ms"],
                    "mean_server_infer_ms": episode_result["mean_server_infer_ms"],
                }
                task_episode_results.append(detail)
                all_episode_results.append(detail)
                console.print_json(data={"event": "episode_result", "episode": detail})

            env.close()
            task_results.append(
                {
                    "task_id": task_id,
                    "task": task_description,
                    "episodes": TRIALS_PER_TASK,
                    "successes": task_successes,
                    "success_rate": float(task_successes) / float(TRIALS_PER_TASK),
                    "episodes_detail": task_episode_results,
                }
            )

        suite_results.append(
            {
                "suite": task_suite_name,
                "episodes": suite_episodes,
                "successes": suite_successes,
                "success_rate": float(suite_successes) / float(suite_episodes),
                "tasks": task_results,
            }
        )
        console.print_json(data={"event": "suite_result", "suite": suite_results[-1]})

    episode_wall_time_s = [float(detail["wall_time_s"]) for detail in all_episode_results]
    client_overhead_ms = [
        roundtrip_ms - infer_ms
        for roundtrip_ms, infer_ms in zip(
            all_client_roundtrip_ms,
            all_server_infer_ms,
            strict=True,
        )
    ]
    summary = {
        "model": model,
        "task_suites": TASK_SUITE_NAMES,
        "trials_per_task": TRIALS_PER_TASK,
        "episodes": total_episodes,
        "successes": total_successes,
        "success_rate": float(total_successes) / float(total_episodes),
        "total_wall_time_s": perf_counter() - client_start,
        "mean_episode_wall_time_s": float(np.mean(episode_wall_time_s)) if episode_wall_time_s else 0.0,
        "mean_client_roundtrip_ms": float(np.mean(all_client_roundtrip_ms)) if all_client_roundtrip_ms else 0.0,
        "mean_server_infer_ms": float(np.mean(all_server_infer_ms)) if all_server_infer_ms else 0.0,
        "mean_client_overhead_ms": float(np.mean(client_overhead_ms)) if client_overhead_ms else 0.0,
        "metadata": metadata,
        "suites": suite_results,
        "episodes_detail": all_episode_results,
    }
    console.print_json(data=summary)
    client.close()
    return 0
