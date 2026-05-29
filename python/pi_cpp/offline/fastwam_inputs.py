"""Prepare FastWAM runtime inputs for the C++ pybind entrypoint."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import zipfile
import time
from typing import Any

import numpy as np

PreparedFastWamRequest = tuple[
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]

DEFAULT_INSTRUCTION = "Pick up the object and place it at the target."
DEFAULT_PROMPT = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)
HEAD_CAMERA_ALIASES = (
    "observation.images.cam_high",
    "observation.images.head",
    "observation.images.head_rgb",
    "observation.images.front",
    "head_rgb",
    "head_camera",
    "cam_high",
)
LEFT_CAMERA_ALIASES = (
    "observation.images.cam_left_wrist",
    "observation.images.left_wrist",
    "observation.images.left",
    "left_rgb",
    "left_camera",
    "cam_left_wrist",
)
RIGHT_CAMERA_ALIASES = (
    "observation.images.cam_right_wrist",
    "observation.images.right_wrist",
    "observation.images.right",
    "right_rgb",
    "right_camera",
    "cam_right_wrist",
)
STATE_ALIASES = (
    "observation.state",
    "observation.state.default",
    "state",
    "joint_state",
)
INSTRUCTION_ALIASES = (
    "task",
    "instruction",
    "language_instruction",
    "annotation.human.task_description",
)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _as_rgb_uint8(array: Any, *, name: str) -> np.ndarray:
    image = _to_numpy(array)
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"{name} must be [H,W,3] or [T,H,W,3], got {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if image.shape[-1] != 3:
        raise ValueError(f"{name} must have 3 RGB channels, got {image.shape}")
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.max(initial=0.0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def _first_sample_key(sample: Any, aliases: tuple[str, ...], *, path: Path) -> np.ndarray:
    keys = set(sample.files)
    for key in aliases:
        if key in keys:
            return sample[key]
    raise KeyError(f"Missing FastWAM sample key in {path}. Tried aliases: {aliases}")


def _repo_slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _default_lerobot_root(repo_id: str) -> Path:
    data_dir = Path(os.environ.get("PI_CPP_DATA_DIR", Path.cwd() / "data")).expanduser()
    return data_dir / "raw" / _repo_slug(repo_id)


def _item_value(
    item: dict[str, Any],
    explicit_key: str | None,
    aliases: tuple[str, ...],
    *,
    name: str,
) -> Any:
    if explicit_key is not None:
        return item[explicit_key]
    for key in aliases:
        if key in item:
            return item[key]
    raise KeyError(f"Missing FastWAM LeRobot key for {name}. Tried aliases: {aliases}")


def _optional_item_text(item: dict[str, Any], explicit_key: str | None) -> str | None:
    keys = (explicit_key,) if explicit_key is not None else INSTRUCTION_ALIASES
    for key in keys:
        if key in item:
            value = item[key]
            if isinstance(value, bytes):
                return value.decode("utf-8")
            if isinstance(value, str):
                return value
            if hasattr(value, "item"):
                return str(value.item())
            return str(value)
    return None


def _task_from_index(item: dict[str, Any], dataset: Any) -> str | None:
    if "task_index" not in item:
        return None
    task_index = item["task_index"]
    if hasattr(task_index, "item"):
        task_index = task_index.item()
    tasks = getattr(getattr(dataset, "meta", None), "tasks", None)
    if tasks is None:
        return None
    return str(tasks[int(task_index)])


def _load_npz_sample(path: Path) -> tuple[dict[str, np.ndarray], str, dict[str, Any]]:
    with np.load(path.expanduser(), allow_pickle=False) as sample:
        head = _first_sample_key(
            sample,
            HEAD_CAMERA_ALIASES,
            path=path,
        )
        left = _first_sample_key(
            sample,
            LEFT_CAMERA_ALIASES,
            path=path,
        )
        right = _first_sample_key(
            sample,
            RIGHT_CAMERA_ALIASES,
            path=path,
        )
        state = _first_sample_key(
            sample,
            STATE_ALIASES,
            path=path,
        )
        instruction = (
            str(sample["instruction"].item()) if "instruction" in set(sample.files) else DEFAULT_INSTRUCTION
        )
        return (
            {
                "head_rgb": _as_rgb_uint8(head, name="head_rgb"),
                "left_rgb": _as_rgb_uint8(left, name="left_rgb"),
                "right_rgb": _as_rgb_uint8(right, name="right_rgb"),
                "state": np.ascontiguousarray(_to_numpy(state).astype(np.float32).reshape(-1)),
            },
            instruction,
            {
                "input_source": "npz_sample",
                "sample": str(path.expanduser().resolve()),
            },
        )


def _load_lerobot_sample(
    *,
    dataset: str,
    episode_index: int,
    frame_index: int,
    revision: str,
    video_backend: str,
    head_camera_key: str | None,
    left_camera_key: str | None,
    right_camera_key: str | None,
    state_key: str | None,
    instruction_key: str | None,
    instruction: str | None,
) -> tuple[dict[str, np.ndarray], str, dict[str, Any]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = _default_lerobot_root(dataset)
    lerobot_dataset = LeRobotDataset(
        dataset,
        root=root,
        episodes=[episode_index],
        revision=revision,
        download_videos=True,
        video_backend=video_backend,
    )
    item = lerobot_dataset[frame_index]
    head = _item_value(item, head_camera_key, HEAD_CAMERA_ALIASES, name="head camera")
    left = _item_value(item, left_camera_key, LEFT_CAMERA_ALIASES, name="left camera")
    right = _item_value(item, right_camera_key, RIGHT_CAMERA_ALIASES, name="right camera")
    state = _item_value(item, state_key, STATE_ALIASES, name="state")
    resolved_instruction = (
        instruction
        or _optional_item_text(item, instruction_key)
        or _task_from_index(item, lerobot_dataset)
        or DEFAULT_INSTRUCTION
    )
    return (
        {
            "head_rgb": _as_rgb_uint8(head, name=head_camera_key or "head_rgb"),
            "left_rgb": _as_rgb_uint8(left, name=left_camera_key or "left_rgb"),
            "right_rgb": _as_rgb_uint8(right, name=right_camera_key or "right_rgb"),
            "state": np.ascontiguousarray(_to_numpy(state).astype(np.float32).reshape(-1)),
        },
        resolved_instruction,
        {
            "input_source": "lerobot_dataset",
            "dataset": dataset,
            "episode_index": episode_index,
            "frame_index": frame_index,
            "camera_keys": {
                "head": head_camera_key or "auto",
                "left": left_camera_key or "auto",
                "right": right_camera_key or "auto",
            },
            "state_key": state_key or "auto",
            "instruction_key": instruction_key or "auto",
        },
    )


def _build_input_image(sample: dict[str, np.ndarray]) -> np.ndarray:
    head = _resize_rgb(sample["head_rgb"], (320, 256))
    left = _resize_rgb(sample["left_rgb"], (160, 128))
    right = _resize_rgb(sample["right_rgb"], (160, 128))
    bottom = np.concatenate([left, right], axis=1)
    image = np.concatenate([head, bottom], axis=0)
    image = image.transpose(2, 0, 1)[None].astype(np.float32)
    return np.ascontiguousarray((image * (2.0 / 255.0) - 1.0).astype(np.float16))


def _format_prompt(instruction: str) -> str:
    text = str(instruction).strip()
    if not text:
        raise ValueError("FastWAM instruction cannot be empty")
    if text.startswith("A video recorded from a robot's point of view"):
        return text
    return DEFAULT_PROMPT.format(task=text)


def _resolve_text_cache_path(
    *,
    text_cache_dir: Path,
    text_cache_encoder_id: str,
    text_context_len: int,
    instruction: str,
) -> tuple[Path, str]:
    prompt = _format_prompt(instruction)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    filename = f"{digest}.t5_len{int(text_context_len)}.{text_cache_encoder_id}.pt"
    return text_cache_dir.expanduser().resolve() / filename, prompt


def _read_text_cache_tensor(archive: zipfile.ZipFile, name: str, *, expected_values: int) -> np.ndarray:
    data = archive.read(name)
    if len(data) == expected_values * 2:
        dtype = "<f2"
    elif len(data) == expected_values * 4:
        dtype = "<f4"
    else:
        raise ValueError(
            f"FastWAM text context cache tensor {name} has {len(data)} bytes, "
            f"expected {expected_values * 2} or {expected_values * 4}"
        )
    return np.frombuffer(data, dtype=np.dtype(dtype)).astype(np.float32)


def _load_text_context(
    *,
    text_cache_dir: Path,
    text_cache_encoder_id: str,
    text_context_len: int,
    context_dim: int,
    instruction: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    cache_path, prompt = _resolve_text_cache_path(
        text_cache_dir=text_cache_dir,
        text_cache_encoder_id=text_cache_encoder_id,
        text_context_len=text_context_len,
        instruction=instruction,
    )
    context_values = text_context_len * context_dim
    with zipfile.ZipFile(cache_path) as archive:
        names = archive.namelist()
        root = names[0].split("/", 1)[0]
        context = _read_text_cache_tensor(archive, f"{root}/data/0", expected_values=context_values)
        mask_bytes = archive.read(f"{root}/data/1")
        if len(mask_bytes) == text_context_len:
            context_mask = np.frombuffer(mask_bytes, dtype=np.bool_)
        elif len(mask_bytes) == text_context_len * 2:
            context_mask = np.frombuffer(mask_bytes, dtype=np.dtype("<i2")).astype(np.bool_)
        elif len(mask_bytes) == text_context_len * 4:
            context_mask = np.frombuffer(mask_bytes, dtype=np.dtype("<i4")).astype(np.bool_)
        else:
            raise ValueError(
                f"FastWAM text context cache {cache_path} has {len(mask_bytes)} mask bytes, "
                f"expected {text_context_len}, {text_context_len * 2}, or {text_context_len * 4}"
            )
    context = np.ascontiguousarray(context.reshape(1, text_context_len, context_dim).astype(np.float16))
    context_mask = np.ascontiguousarray(context_mask.reshape(1, text_context_len).astype(np.bool_))
    context[:, ~context_mask[0], :] = 0.0
    context_mask = np.ones_like(context_mask, dtype=np.bool_)
    metadata = {
        "text_context": "precomputed_t5_cache",
        "text_cache_path": str(cache_path),
        "prompt": prompt,
    }
    return (
        context,
        context_mask,
        metadata,
    )


def _load_dataset_stats(path: Path) -> dict[str, Any]:
    return json.loads(path.expanduser().read_text())


def _normalize_state(state: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    state_stats = stats["state"]["default"]
    mean = np.asarray(state_stats["global_mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(state_stats["global_std"], dtype=np.float32).reshape(1, -1)
    return np.ascontiguousarray(np.clip((state.reshape(1, -1) - mean) / (std + 1e-8), -5.0, 5.0))


def _read_torch_storage_tensor(archive: zipfile.ZipFile, name: str, *, expected_values: int) -> np.ndarray:
    data = archive.read(name)
    if len(data) == expected_values * 2:
        dtype = "<f2"
    elif len(data) == expected_values * 4:
        dtype = "<f4"
    else:
        raise ValueError(
            f"FastWAM proprio encoder tensor {name} has {len(data)} bytes, "
            f"expected {expected_values * 2} or {expected_values * 4}"
        )
    return np.frombuffer(data, dtype=np.dtype(dtype)).astype(np.float32)


def _load_proprio_encoder(
    *,
    proprio_encoder_cache: Path,
    state_dim: int,
    context_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    cache_path = proprio_encoder_cache.expanduser()
    weight_values = context_dim * state_dim
    bias_values = context_dim
    with zipfile.ZipFile(cache_path) as archive:
        root = archive.namelist()[0].split("/", 1)[0]
        weight = _read_torch_storage_tensor(
            archive,
            f"{root}/data/0",
            expected_values=weight_values,
        ).reshape(context_dim, state_dim)
        bias = _read_torch_storage_tensor(
            archive,
            f"{root}/data/1",
            expected_values=bias_values,
        ).reshape(context_dim)
    return np.ascontiguousarray(weight), np.ascontiguousarray(bias)


def _append_proprio(
    *,
    weight: np.ndarray,
    bias: np.ndarray,
    context: np.ndarray,
    context_mask: np.ndarray,
    proprio: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    proprio_token = (proprio.astype(np.float32) @ weight.T + bias).astype(np.float16)[:, None, :]
    proprio_mask = np.ones((context_mask.shape[0], 1), dtype=np.bool_)
    return (
        np.ascontiguousarray(np.concatenate([context, proprio_token], axis=1)),
        np.ascontiguousarray(np.concatenate([context_mask, proprio_mask], axis=1)),
    )


def _load_action_denorm(stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    action_stats = stats["action"]["default"]
    mean = np.asarray(action_stats["global_mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(action_stats["global_std"], dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(mean), np.ascontiguousarray(std)


def _build_schedule(
    *,
    steps: int,
    scheduler_shift: float,
    num_train_timesteps: int,
) -> tuple[np.ndarray, np.ndarray]:
    u_steps = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
    sigma_steps = scheduler_shift * u_steps / (1.0 + (scheduler_shift - 1.0) * u_steps)
    timesteps = (sigma_steps[:-1] * float(num_train_timesteps)).astype(np.float16)
    deltas = (sigma_steps[1:] - sigma_steps[:-1]).astype(np.float32)
    return np.ascontiguousarray(timesteps.reshape(steps, 1)), np.ascontiguousarray(deltas)


def prepare_fastwam_request(
    *,
    dataset_stats: Path,
    text_cache_dir: Path,
    dataset: str | None,
    sample: Path | None,
    episode_index: int,
    frame_index: int,
    revision: str,
    video_backend: str,
    head_camera_key: str | None,
    left_camera_key: str | None,
    right_camera_key: str | None,
    state_key: str | None,
    instruction_key: str | None,
    engine_dir: Path,
    proprio_encoder_cache: Path,
    context_dim: int,
    instruction: str | None,
    text_cache_encoder_id: str,
    text_context_len: int,
    steps: int,
    action_horizon: int,
    action_dim: int,
    scheduler_shift: float,
    num_train_timesteps: int,
    warmup: int,
    iters: int,
    seed: int,
) -> PreparedFastWamRequest:
    start = time.perf_counter()
    if dataset is not None:
        source_sample, sample_instruction, source_metadata = _load_lerobot_sample(
            dataset=dataset,
            episode_index=episode_index,
            frame_index=frame_index,
            revision=revision,
            video_backend=video_backend,
            head_camera_key=head_camera_key,
            left_camera_key=left_camera_key,
            right_camera_key=right_camera_key,
            state_key=state_key,
            instruction_key=instruction_key,
            instruction=instruction,
        )
    else:
        source_sample, sample_instruction, source_metadata = _load_npz_sample(sample)

    resolved_instruction = instruction or sample_instruction
    stats = _load_dataset_stats(dataset_stats)
    input_image = _build_input_image(source_sample)
    context, context_mask, text_metadata = _load_text_context(
        text_cache_dir=text_cache_dir,
        text_cache_encoder_id=text_cache_encoder_id,
        text_context_len=text_context_len,
        context_dim=context_dim,
        instruction=resolved_instruction,
    )
    proprio = _normalize_state(source_sample["state"], stats)
    weight, bias = _load_proprio_encoder(
        proprio_encoder_cache=proprio_encoder_cache,
        state_dim=proprio.shape[1],
        context_dim=context.shape[2],
    )
    context, context_mask = _append_proprio(
        weight=weight,
        bias=bias,
        context=context,
        context_mask=context_mask,
        proprio=proprio,
    )

    rng = np.random.default_rng(seed)
    latents_action = np.ascontiguousarray(
        rng.standard_normal(
            (1, action_horizon, action_dim),
            dtype=np.float32,
        ).astype(np.float16)
    )
    timestep_action, scheduler_deltas = _build_schedule(
        steps=steps,
        scheduler_shift=scheduler_shift,
        num_train_timesteps=num_train_timesteps,
    )
    action_mean, action_std = _load_action_denorm(stats)
    prepare_ms = (time.perf_counter() - start) * 1000.0

    tensors = {
        "input_image": input_image,
        "context": context,
        "context_mask": context_mask,
        "latents_action": latents_action,
        "timestep_action": timestep_action,
    }
    metadata = {
        "model": "fastwam",
        "runtime_mode": "python_wrapper_pybind_cpp_runtime",
        "instruction": resolved_instruction,
        "engine_dir": str(engine_dir),
        "dataset_stats": str(dataset_stats.expanduser().resolve()),
        "steps": steps,
        "warmup": warmup,
        "iters": iters,
        "action_horizon": action_horizon,
        "action_dim": action_dim,
        "seed": seed,
        "prepare_ms": prepare_ms,
        "input_shapes": {name: list(array.shape) for name, array in tensors.items()},
        "scheduler": {
            "num_train_timesteps": num_train_timesteps,
            "shift": scheduler_shift,
            "deltas": scheduler_deltas.tolist(),
        },
    }
    metadata.update(source_metadata)
    metadata.update(text_metadata)
    return tensors, scheduler_deltas, action_mean, action_std, metadata
