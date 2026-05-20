"""Small Python runner wrappers over the native pi.cpp runners."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

DEFAULT_PI05_MODEL_DIR = Path("assets/pi05_aloha")
PI05_ENGINE_DIR = "engines"
PI05_TOKENIZER_PATH = "tokenizer.model"
PI05_NORM_STATS_PATH = "norm_stats.json"
PI05_STATE_STATS_KEY = "state"
PI05_ACTION_STATS_KEY = "actions"
PI05_CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
PI05_IMAGE_SIZE = (224, 224)
PI05_STATE_DIM = 14
PI05_TOKEN_LENGTH = 200
PI05_ACTION_HORIZON = 50
PI05_ACTION_DIM = 14
PI05_MAX_ACTION_DIM = 32


@dataclass
class Pi05RunnerWrapper:
    model_dir: Path = DEFAULT_PI05_MODEL_DIR

    def __post_init__(self) -> None:
        from pi_cpp import Pi05OfflineRunner

        self.model_dir = Path(self.model_dir)
        self.engine_dir = self.model_dir / PI05_ENGINE_DIR
        self.tokenizer_path = self.model_dir / PI05_TOKENIZER_PATH
        self.norm_stats_path = self.model_dir / PI05_NORM_STATS_PATH
        self._norm_stats = self._load_norm_stats()
        self._tokenizer = None
        self._runner = Pi05OfflineRunner(self.engine_dir)
        self._runner.load()
        self.metadata: dict[str, Any] = {}

    def _load_norm_stats(self) -> dict[str, dict[str, Any]]:
        data = json.loads(self.norm_stats_path.read_text())["norm_stats"]
        for key in (PI05_STATE_STATS_KEY, PI05_ACTION_STATS_KEY):
            stats = data[key]
            for name in ("q01", "q99"):
                if name not in stats:
                    raise ValueError(f"pi05 norm stats missing {key}.{name}")
        return data

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            import sentencepiece

            tokenizer = sentencepiece.SentencePieceProcessor()
            tokenizer.Load(str(self.tokenizer_path))
            self._tokenizer = tokenizer
        return self._tokenizer

    def _prepare_images(self, images: list[Any] | tuple[Any, ...]) -> np.ndarray:
        if len(images) != len(PI05_CAMERA_KEYS):
            raise ValueError(f"pi05 requires {len(PI05_CAMERA_KEYS)} images, got {len(images)}")

        height, width = PI05_IMAGE_SIZE
        prepared = []
        for camera_key, image in zip(PI05_CAMERA_KEYS, images, strict=True):
            array = np.asarray(image)
            expected_shape = (3, height, width)
            if array.shape != expected_shape:
                raise ValueError(f"{camera_key} image must have shape {expected_shape}, got {array.shape}")

            if array.dtype == np.uint8:
                array = array.astype(np.float32) * (2.0 / 255.0) - 1.0
            else:
                array = array.astype(np.float32)
                image_min = float(array.min())
                image_max = float(array.max())
                if image_min >= 0.0 and image_max <= 1.0:
                    array = array * 2.0 - 1.0
                elif image_min < -1.0 or image_max > 1.0:
                    raise ValueError(f"{camera_key} float image values must be in [0, 1] or [-1, 1]")

            prepared.append(array)

        return np.ascontiguousarray(np.stack(prepared, axis=0)[None], dtype=np.float32)

    def _prepare_image_mask(self) -> np.ndarray:
        return np.ones((1, len(PI05_CAMERA_KEYS)), dtype=np.bool_)

    def _joint_flip_mask(self) -> np.ndarray:
        return np.asarray([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1], dtype=np.float32)

    def _gripper_to_angular(self, value: np.ndarray) -> np.ndarray:
        linear_position = value * (0.05800 - 0.01844) + 0.01844
        angular = np.arcsin(
            np.clip((0.022**2 + linear_position**2 - 0.036**2) / (2 * 0.022 * linear_position), -1.0, 1.0)
        )
        return (angular - 0.5476) / (1.6296 - 0.5476)

    def _gripper_from_angular(self, value: np.ndarray) -> np.ndarray:
        return (value + 0.5476 + 0.6213) / (1.4910 + 0.6213)

    def _prepare_state(self, state: Any) -> np.ndarray:
        state_array = np.asarray(state, dtype=np.float32).reshape(-1)
        if state_array.shape != (PI05_STATE_DIM,):
            raise ValueError(f"pi05 state must have shape ({PI05_STATE_DIM},), got {state_array.shape}")
        state_array = self._joint_flip_mask() * state_array
        state_array[[6, 13]] = self._gripper_to_angular(state_array[[6, 13]])
        return np.ascontiguousarray(state_array)

    def _normalize_quantile(self, value: np.ndarray, stats_key: str) -> np.ndarray:
        stats = self._norm_stats[stats_key]
        q01 = np.asarray(stats["q01"], dtype=np.float32)[: value.shape[-1]]
        q99 = np.asarray(stats["q99"], dtype=np.float32)[: value.shape[-1]]
        return (value - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    def _prepare_tokenized_prompt(self, prompt: str, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not prompt:
            raise ValueError("pi05 prompt must be non-empty")
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        normalized_state = self._normalize_quantile(state, PI05_STATE_STATS_KEY)
        discretized_state = np.digitize(normalized_state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        state_text = " ".join(map(str, discretized_state))
        full_prompt = f"Task: {cleaned_text}, State: {state_text};\nAction: "

        tokens = list(self._load_tokenizer().EncodeAsIds(full_prompt))
        tokens = [self._load_tokenizer().bos_id(), *tokens]
        tokens_len = len(tokens)
        if tokens_len < PI05_TOKEN_LENGTH:
            mask = [True] * tokens_len + [False] * (PI05_TOKEN_LENGTH - tokens_len)
            tokens = tokens + [0] * (PI05_TOKEN_LENGTH - tokens_len)
        else:
            tokens = tokens[:PI05_TOKEN_LENGTH]
            mask = [True] * PI05_TOKEN_LENGTH

        return (
            np.ascontiguousarray(np.asarray(tokens, dtype=np.int64)[None]),
            np.ascontiguousarray(np.asarray(mask, dtype=np.bool_)[None]),
        )

    def _unnormalize_actions(self, actions: np.ndarray) -> np.ndarray:
        stats = self._norm_stats[PI05_ACTION_STATS_KEY]
        action_min = np.asarray(stats["q01"], dtype=np.float32)[:PI05_ACTION_DIM]
        action_max = np.asarray(stats["q99"], dtype=np.float32)[:PI05_ACTION_DIM]
        if action_min.shape != (PI05_ACTION_DIM,) or action_max.shape != (PI05_ACTION_DIM,):
            raise ValueError("pi05 action norm stats do not match action_dim")
        return (actions + 1.0) * 0.5 * (action_max - action_min) + action_min

    def _postprocess_actions(self, action: Any, state: np.ndarray) -> np.ndarray:
        actions = np.asarray(action, dtype=np.float32).reshape(
            PI05_ACTION_HORIZON,
            PI05_ACTION_DIM,
        )
        actions = self._unnormalize_actions(actions)
        actions[:, :6] += state[:6]
        actions[:, 7:13] += state[7:13]
        actions = self._joint_flip_mask() * actions
        actions[:, [6, 13]] = self._gripper_from_angular(actions[:, [6, 13]])
        return np.ascontiguousarray(actions)

    def run_once(
        self,
        *,
        images: list[Any] | tuple[Any, ...] | None = None,
        prompt: str | None = None,
        state: Any | None = None,
    ):
        if images is None or prompt is None:
            raise ValueError("pi05 run_once requires images and prompt")
        if state is None:
            raise ValueError("pi05 run_once requires state")

        preprocess_start = perf_counter()
        images_array = self._prepare_images(images)
        image_mask = self._prepare_image_mask()
        state_array = self._prepare_state(state)
        tokenized_prompt, tokenized_prompt_mask = self._prepare_tokenized_prompt(prompt, state_array)

        x_t = np.random.normal(
            size=(1, PI05_ACTION_HORIZON, PI05_MAX_ACTION_DIM)
        ).astype(np.float32)
        tensors = {
            "image": images_array,
            "image_mask": image_mask,
            "tokenized_prompt": tokenized_prompt,
            "tokenized_prompt_mask": tokenized_prompt_mask,
            "x_t": np.ascontiguousarray(x_t),
        }
        preprocess_ms = (perf_counter() - preprocess_start) * 1000.0
        result = self._runner.run_once(tensors)
        postprocess_start = perf_counter()
        actions = self._postprocess_actions(result.action, state_array)
        postprocess_ms = (perf_counter() - postprocess_start) * 1000.0
        self.metadata = {
            "model": "pi05",
            "model_dir": str(self.model_dir),
            "engine_dir": str(self.engine_dir),
            "input_shapes": {name: list(array.shape) for name, array in tensors.items()},
            "preprocess_ms": preprocess_ms,
            "postprocess_ms": postprocess_ms,
            **result.to_dict(),
        }
        return actions


def build_pi05_runner(
    *,
    model_dir: str | Path | None = None,
) -> Pi05RunnerWrapper:
    return Pi05RunnerWrapper(
        model_dir=DEFAULT_PI05_MODEL_DIR if model_dir is None else Path(model_dir),
    )
