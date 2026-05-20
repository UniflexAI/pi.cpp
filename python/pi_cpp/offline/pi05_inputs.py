"""Prepare PI0.5 runtime inputs for the C++ pybind entrypoint."""

from __future__ import annotations

from itertools import islice
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

PreparedPi05Request = tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]


def _tensor_to_numpy(tensor: Any) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().numpy())


def _value_to_float32(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value, dtype=np.float32))


def _resolve_model_ref(default_ref: str, explicit_ref: str | None) -> str:
    if explicit_ref is not None:
        return explicit_ref

    from pi_cpp.models.pi05 import model_dir

    local_dir = model_dir(default_ref)
    if local_dir.exists():
        return str(local_dir)
    return default_ref


def _select_batch(dataset: Any, frame_index: int) -> Any:
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    return next(islice(loader, frame_index, None))


def prepare_dataset_request(
    *,
    dataset: str,
    episode_index: int,
    frame_index: int,
    engine_dir: Path,
    model_ref: str | None,
    default_model_ref: str,
    tokenizer: str,
    revision: str,
    device: str,
    steps: int,
    warmup: int,
    iters: int,
    seed: int,
) -> PreparedPi05Request:
    import torch
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from pi_cpp.models.pi05 import (
        adapt_config_to_dataset,
        dataset_root,
        load_pi05_config,
        load_pi05_processors,
        make_pi05_dataset,
        override_inference_steps,
    )

    resolved_model_ref = _resolve_model_ref(default_model_ref, model_ref)
    os.environ["PI05_TOKENIZER_NAME"] = tokenizer
    root = dataset_root(dataset)
    raw_config = load_pi05_config(resolved_model_ref, revision=revision)
    raw_config.repo_id = dataset

    ds_meta = LeRobotDatasetMetadata(dataset, root=root, revision=revision)
    config = adapt_config_to_dataset(
        raw_config,
        ds_meta=ds_meta,
        device=device,
        model_ref=resolved_model_ref,
        compile_model=False,
    )
    config = override_inference_steps(config, steps)
    dataset = make_pi05_dataset(
        config=config,
        root=root,
        episodes=[episode_index],
        revision=revision,
    )
    preprocessor, _ = load_pi05_processors(config=config, dataset_stats=dataset.meta.stats)
    raw_batch = _select_batch(dataset, frame_index)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    start = time.perf_counter()
    with torch.no_grad():
        batch = preprocessor(raw_batch)
        image_key = next(iter(config.image_features))
        image = batch[image_key].to(torch.float32).contiguous()
        if image.ndim != 5:
            raise ValueError(f"PI0.5 image must be [B,N,3,H,W], got {tuple(image.shape)}")
        image_mask = torch.ones((image.shape[0], image.shape[1]), dtype=torch.bool, device=image.device).contiguous()
        tokenized_prompt = batch[OBS_LANGUAGE_TOKENS].contiguous()
        tokenized_prompt_mask = batch[OBS_LANGUAGE_ATTENTION_MASK].contiguous()
        x_t = torch.normal(
            mean=0.0,
            std=1.0,
            size=(tokenized_prompt.shape[0], config.chunk_size, config.max_action_dim),
            dtype=torch.float32,
            device=tokenized_prompt.device,
        ).contiguous()
    prepare_ms = (time.perf_counter() - start) * 1000.0

    action_stats = dataset.meta.stats[ACTION]
    action_min = _value_to_float32(action_stats["min"])
    action_max = _value_to_float32(action_stats["max"])
    action_dim = int(config.output_features[ACTION].shape[0])

    tensors = {
        "image": _tensor_to_numpy(image),
        "image_mask": _tensor_to_numpy(image_mask),
        "tokenized_prompt": _tensor_to_numpy(tokenized_prompt),
        "tokenized_prompt_mask": _tensor_to_numpy(tokenized_prompt_mask),
        "x_t": _tensor_to_numpy(x_t),
    }
    metadata = {
        "model": "pi05",
        "runtime_mode": "python_wrapper_pybind_cpp_runtime",
        "dataset": raw_config.repo_id,
        "episode_index": episode_index,
        "frame_index": frame_index,
        "model_ref": resolved_model_ref,
        "tokenizer": tokenizer,
        "engine_dir": str(engine_dir),
        "device": device,
        "steps": steps,
        "warmup": warmup,
        "iters": iters,
        "action_dim": action_dim,
        "seed": seed,
        "prepare_ms": prepare_ms,
        "input_shapes": {name: list(array.shape) for name, array in tensors.items()},
    }
    return tensors, action_min, action_max, metadata
