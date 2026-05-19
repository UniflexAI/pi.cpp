"""Prepare SmolVLA runtime inputs for the C++ pybind entrypoint."""

from __future__ import annotations

import os
from pathlib import Path
import time
import typing
from typing import Any

import numpy as np

PreparedSmolVlaRequest = tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]

CAMERA1_ALIASES = (
    "observation.images.camera1",
    "observation.images.image",
    "observation.images.head",
    "observation.images.front",
)
CAMERA2_ALIASES = (
    "observation.images.camera2",
    "observation.images.image2",
    "observation.images.wrist",
    "observation.images.right",
)
CAMERA3_ALIASES = (
    "observation.images.camera3",
    "observation.images.image3",
    "observation.images.left",
)
STATE_ALIASES = ("observation.state", "state")
INSTRUCTION_ALIASES = ("task", "instruction", "language_instruction")


def _patch_typing_unpack() -> None:
    from typing_extensions import Unpack

    if not hasattr(typing, "Unpack"):
        typing.Unpack = Unpack


def _repo_slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _default_lerobot_root(repo_id: str) -> Path:
    data_dir = Path(os.environ.get("PI_CPP_DATA_DIR", Path.cwd() / "data")).expanduser()
    return data_dir / "raw" / _repo_slug(repo_id)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _item_value(item: dict[str, Any], explicit_key: str | None, aliases: tuple[str, ...], *, name: str) -> Any:
    if explicit_key is not None:
        return item[explicit_key]
    for key in aliases:
        if key in item:
            return item[key]
    raise KeyError(f"Missing SmolVLA LeRobot key for {name}. Tried aliases: {aliases}")


def _optional_item_value(item: dict[str, Any], explicit_key: str | None, aliases: tuple[str, ...]) -> Any | None:
    if explicit_key is not None:
        return item[explicit_key]
    for key in aliases:
        if key in item:
            return item[key]
    return None


def _optional_item_text(item: dict[str, Any], explicit_key: str | None) -> str | None:
    value = _optional_item_value(item, explicit_key, INSTRUCTION_ALIASES)
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    if hasattr(value, "item"):
        return str(value.item())
    return str(value)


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


def _load_lerobot_sample(
    *,
    dataset: str,
    episode_index: int,
    frame_index: int,
    revision: str,
    video_backend: str,
    instruction: str | None,
    instruction_key: str | None,
) -> tuple[dict[str, Any], str, Any, Path]:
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
    resolved_instruction = (
        instruction
        or _optional_item_text(item, instruction_key)
        or _task_from_index(item, lerobot_dataset)
        or ""
    )
    return item, resolved_instruction, lerobot_dataset, root


def _resize_with_pad_chw(image: np.ndarray, width: int, height: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    img = _to_numpy(image)
    if img.ndim == 4:
        img = img[0]
    if img.ndim != 3:
        raise ValueError(f"SmolVLA camera image must have rank 3 or 4, got {img.shape}")
    if img.shape[-1] == 3 and img.shape[0] != 3:
        img = np.transpose(img, (2, 0, 1))
    if img.shape[0] != 3:
        raise ValueError(f"SmolVLA camera image must be CHW RGB, got {img.shape}")

    chw = img.astype(np.float32)
    if np.issubdtype(img.dtype, np.integer):
        chw = chw / 255.0

    tensor = torch.from_numpy(chw).unsqueeze(0)
    cur_height, cur_width = tensor.shape[2:]
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized = F.interpolate(
        tensor,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )
    pad_height = max(0, int(height - resized_height))
    pad_width = max(0, int(width - resized_width))
    padded = F.pad(resized, (pad_width, 0, pad_height, 0), value=0.0).numpy()[0]
    return np.ascontiguousarray((padded * 2.0 - 1.0)[None].astype(np.float16))


def _padding_camera(width: int, height: int) -> np.ndarray:
    return np.ascontiguousarray(np.full((1, 3, height, width), -1.0, dtype=np.float16))


def _bool_mask(value: bool) -> np.ndarray:
    return np.ascontiguousarray(np.asarray([value], dtype=np.bool_))


def _pad_vector(vector: np.ndarray, dim: int, dtype: np.dtype) -> np.ndarray:
    values = _to_numpy(vector).astype(np.float32).reshape(1, -1)
    out = np.zeros((1, dim), dtype=np.float32)
    out[:, : min(values.shape[1], dim)] = values[:, :dim]
    return np.ascontiguousarray(out.astype(dtype))


def _normalize_vector(vector: np.ndarray, stats: dict[str, Any], key: str, dim: int) -> np.ndarray:
    values = _to_numpy(vector).astype(np.float32).reshape(1, -1)
    mean = np.asarray(stats[key]["mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(stats[key]["std"], dtype=np.float32).reshape(1, -1)
    normalized = (values - mean) / (std + 1e-8)
    return _pad_vector(normalized, dim, np.float16)


def _action_denorm(stats: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    action_stats = stats[key]
    mean = np.asarray(action_stats["mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(action_stats["std"], dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(mean), np.ascontiguousarray(std)


def _tokenize_instruction(model_ref: str, cache_dir: Path | None, revision: str, text: str) -> tuple[np.ndarray, np.ndarray]:
    _patch_typing_unpack()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from transformers import AutoTokenizer

    del SmolVLAConfig
    config = PreTrainedConfig.from_pretrained(model_ref, cache_dir=cache_dir, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(config.vlm_model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = tokenizer(
        text,
        max_length=config.tokenizer_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    tokens = np.ascontiguousarray(encoded["input_ids"].astype(np.int64))
    masks = np.ascontiguousarray(encoded["attention_mask"].astype(np.bool_))
    return tokens, masks


def prepare_smolvla_request(
    *,
    dataset: str,
    episode_index: int,
    frame_index: int,
    revision: str,
    video_backend: str,
    engine_dir: Path,
    model_ref: str,
    model_cache_dir: Path | None,
    camera1_key: str | None,
    camera2_key: str | None,
    camera3_key: str | None,
    state_key: str | None,
    instruction_key: str | None,
    instruction: str | None,
    state_stats_key: str,
    action_stats_key: str,
    image_size: int,
    steps: int,
    action_horizon: int,
    action_dim: int,
    max_action_dim: int,
    max_state_dim: int,
    warmup: int,
    iters: int,
    seed: int,
) -> PreparedSmolVlaRequest:
    import torch

    start = time.perf_counter()
    item, resolved_instruction, lerobot_dataset, _root = _load_lerobot_sample(
        dataset=dataset,
        episode_index=episode_index,
        frame_index=frame_index,
        revision=revision,
        video_backend=video_backend,
        instruction=instruction,
        instruction_key=instruction_key,
    )
    image_size = int(image_size)
    camera1 = _resize_with_pad_chw(
        _item_value(item, camera1_key, CAMERA1_ALIASES, name="camera1"),
        image_size,
        image_size,
    )
    camera2_value = _optional_item_value(item, camera2_key, CAMERA2_ALIASES)
    camera3_value = _optional_item_value(item, camera3_key, CAMERA3_ALIASES)
    camera2 = (
        _resize_with_pad_chw(camera2_value, image_size, image_size)
        if camera2_value is not None
        else _padding_camera(image_size, image_size)
    )
    camera3 = (
        _resize_with_pad_chw(camera3_value, image_size, image_size)
        if camera3_value is not None
        else _padding_camera(image_size, image_size)
    )
    state_raw = _item_value(item, state_key, STATE_ALIASES, name="state")
    state = _normalize_vector(state_raw, lerobot_dataset.meta.stats, state_stats_key, max_state_dim)
    action_mean, action_std = _action_denorm(lerobot_dataset.meta.stats, action_stats_key)
    cache_dir = model_cache_dir.expanduser().resolve() if model_cache_dir else None
    language_tokens, language_masks = _tokenize_instruction(
        model_ref,
        cache_dir,
        revision,
        resolved_instruction,
    )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_t = torch.randn(
        (1, action_horizon, max_action_dim),
        generator=generator,
        dtype=torch.float32,
    )
    tensors = {
        "camera1": camera1,
        "camera2": camera2,
        "camera3": camera3,
        "camera1_mask": _bool_mask(True),
        "camera2_mask": _bool_mask(camera2_value is not None),
        "camera3_mask": _bool_mask(camera3_value is not None),
        "language_tokens": language_tokens,
        "language_masks": language_masks,
        "state": state,
        "x_t": np.ascontiguousarray(x_t.numpy().astype(np.float16)),
    }
    prepare_ms = (time.perf_counter() - start) * 1000.0
    metadata = {
        "model": "smolvla",
        "runtime_mode": "python_wrapper_pybind_cpp_runtime",
        "dataset": dataset,
        "episode_index": episode_index,
        "frame_index": frame_index,
        "instruction": resolved_instruction,
        "model_ref": model_ref,
        "engine_dir": str(engine_dir),
        "steps": steps,
        "warmup": warmup,
        "iters": iters,
        "action_horizon": action_horizon,
        "action_dim": action_dim,
        "max_action_dim": max_action_dim,
        "max_state_dim": max_state_dim,
        "seed": seed,
        "prepare_ms": prepare_ms,
        "input_shapes": {name: list(array.shape) for name, array in tensors.items()},
        "camera_keys": {
            "camera1": camera1_key or "auto",
            "camera2": camera2_key or "auto",
            "camera3": camera3_key or "auto",
        },
        "camera_present": {
            "camera1": True,
            "camera2": camera2_value is not None,
            "camera3": camera3_value is not None,
        },
        "state_key": state_key or "auto",
        "instruction_key": instruction_key or "auto",
        "state_stats_key": state_stats_key,
        "action_stats_key": action_stats_key,
    }
    return tensors, action_mean, action_std, metadata
