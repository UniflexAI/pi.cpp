"""Small Python runner wrappers over the native pi.cpp runners."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pi_cpp as picpp
from PIL import Image
import sentencepiece

DEFAULT_PI05_MODEL_DIR = Path("assets/pi05")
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
PI05_MANIFEST_PATH = "export_manifest.json"
PI05_SUFFIX_IO_PATH = "io/suffix_step_io.json"


@dataclass(frozen=True)
class Pi05ModelSpec:
    camera_keys: tuple[str, ...] = PI05_CAMERA_KEYS
    image_size: tuple[int, int] = PI05_IMAGE_SIZE
    state_dim: int = PI05_STATE_DIM
    token_length: int = PI05_TOKEN_LENGTH
    action_horizon: int = PI05_ACTION_HORIZON
    action_dim: int = PI05_ACTION_DIM
    action_latent_dim: int = PI05_MAX_ACTION_DIM
    include_state_in_prompt: bool = True


@dataclass
class Pi05RunnerWrapper:
    model_dir: Path = DEFAULT_PI05_MODEL_DIR

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir)
        self.engine_dir = self.model_dir / PI05_ENGINE_DIR
        self.tokenizer_path = self.model_dir / PI05_TOKENIZER_PATH
        self.norm_stats_path = self.model_dir / PI05_NORM_STATS_PATH
        self._norm_stats = self._load_norm_stats()
        self.spec = self._load_spec()
        self._tokenizer = None
        self._runner = picpp.Pi05OfflineRunner(self.engine_dir)
        self._runner.load()
        self._input_shapes = self._runner.input_shapes()
        self.camera_count = len(self.spec.camera_keys)
        self.metadata: dict[str, Any] = {"input_shapes": self._input_shapes}

    @property
    def num_cameras(self) -> int:
        return len(self.spec.camera_keys)

    @property
    def image_size(self) -> tuple[int, int]:
        return self.spec.image_size

    @property
    def state_dim(self) -> int:
        return self.spec.state_dim

    def _load_norm_stats(self) -> dict[str, dict[str, Any]]:
        data = json.loads(self.norm_stats_path.read_text())["norm_stats"]
        for key in (PI05_STATE_STATS_KEY, PI05_ACTION_STATS_KEY):
            stats = data[key]
            for name in ("q01", "q99"):
                if name not in stats:
                    raise ValueError(f"pi05 norm stats missing {key}.{name}")
        return data

    def _load_spec(self) -> Pi05ModelSpec:
        manifest_path = self.model_dir / PI05_MANIFEST_PATH
        if not manifest_path.exists():
            return Pi05ModelSpec()

        manifest = json.loads(manifest_path.read_text())
        metadata = manifest.get("metadata", {})
        action = manifest.get("action", {})
        image_size = tuple(int(value) for value in metadata["image_size"])
        if len(image_size) != 2:
            raise ValueError("pi05 manifest metadata.image_size must have two values")

        suffix_io = json.loads((self.model_dir / PI05_SUFFIX_IO_PATH).read_text())
        x_t_shape = suffix_io["inputs"]["x_t"]["shape"]
        if len(x_t_shape) != 3:
            raise ValueError("pi05 suffix x_t must be rank 3")

        num_cameras = int(metadata["num_cameras"])
        config_name = str(metadata.get("config_name", ""))
        return Pi05ModelSpec(
            camera_keys=tuple(f"camera_{index}" for index in range(num_cameras)),
            image_size=(image_size[0], image_size[1]),
            state_dim=len(self._norm_stats[PI05_STATE_STATS_KEY]["q01"]),
            token_length=int(metadata["max_token_len"]),
            action_horizon=int(action.get("horizon", x_t_shape[1])),
            action_dim=int(action.get("dim", x_t_shape[2])),
            action_latent_dim=int(x_t_shape[2]),
            include_state_in_prompt=config_name != "pi05_libero",
        )

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            tokenizer = sentencepiece.SentencePieceProcessor()
            tokenizer.Load(str(self.tokenizer_path))
            self._tokenizer = tokenizer
        return self._tokenizer

    def _prepare_images(self, images: list[Any] | tuple[Any, ...]) -> np.ndarray:
        if len(images) > len(self.spec.camera_keys):
            raise ValueError(f"pi05 accepts at most {len(self.spec.camera_keys)} images, got {len(images)}")

        height, width = self.spec.image_size
        prepared = []
        for camera_key, image in zip(self.spec.camera_keys, images, strict=False):
            array = np.asarray(image)
            expected_shape = (3, height, width)
            if array.shape != expected_shape:
                encoded = np.moveaxis(array, 0, -1)
                if encoded.dtype != np.uint8:
                    encoded = np.clip(encoded.astype(np.float32, copy=False) * 255.0, 0.0, 255.0).astype(np.uint8)
                resized = Image.fromarray(encoded).resize((width, height), Image.Resampling.BILINEAR)
                array = np.moveaxis(np.asarray(resized, dtype=np.float32) / 255.0, -1, 0)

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

        if prepared:
            pad_image = np.zeros_like(prepared[0])
        else:
            pad_image = np.zeros((3, height, width), dtype=np.float32)
        while len(prepared) < len(self.spec.camera_keys):
            prepared.append(pad_image.copy())

        return np.ascontiguousarray(np.stack(prepared, axis=0)[None], dtype=np.float32)

    def _prepare_image_mask(self, real_image_count: int) -> np.ndarray:
        if real_image_count > len(self.spec.camera_keys):
            raise ValueError(f"pi05 accepts at most {len(self.spec.camera_keys)} images, got {real_image_count}")
        mask = np.zeros((1, len(self.spec.camera_keys)), dtype=np.bool_)
        mask[:, :real_image_count] = True
        return mask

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
        if state_array.shape != (self.spec.state_dim,):
            raise ValueError(f"pi05 state must have shape ({self.spec.state_dim},), got {state_array.shape}")
        if not self.spec.include_state_in_prompt:
            return np.ascontiguousarray(state_array)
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
        if self.spec.include_state_in_prompt:
            normalized_state = self._normalize_quantile(state, PI05_STATE_STATS_KEY)
            discretized_state = np.digitize(normalized_state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            state_text = " ".join(map(str, discretized_state))
            full_prompt = f"Task: {cleaned_text}, State: {state_text};\nAction: "
        else:
            full_prompt = cleaned_text

        tokens = list(self._load_tokenizer().EncodeAsIds(full_prompt))
        tokens = [self._load_tokenizer().bos_id(), *tokens]
        tokens_len = len(tokens)
        if tokens_len < self.spec.token_length:
            mask = [True] * tokens_len + [False] * (self.spec.token_length - tokens_len)
            tokens = tokens + [0] * (self.spec.token_length - tokens_len)
        else:
            tokens = tokens[: self.spec.token_length]
            mask = [True] * self.spec.token_length

        return (
            np.ascontiguousarray(np.asarray(tokens, dtype=np.int64)[None]),
            np.ascontiguousarray(np.asarray(mask, dtype=np.bool_)[None]),
        )

    def _unnormalize_actions(self, actions: np.ndarray) -> np.ndarray:
        stats = self._norm_stats[PI05_ACTION_STATS_KEY]
        action_min = np.asarray(stats["q01"], dtype=np.float32)
        action_max = np.asarray(stats["q99"], dtype=np.float32)
        # OpenPI LIBERO predicts the full PI0.5 action vector (32 dims), but the
        # dataset normalization stats only cover the environment action prefix
        # (7 dims). Match OpenPI's Unnormalize transform: unnormalize the stats
        # prefix and leave the remaining model action dimensions unchanged.
        norm_dim = action_min.shape[-1]
        if norm_dim > self.spec.action_dim or action_max.shape[-1] != norm_dim:
            raise ValueError("pi05 action norm stats do not match action_dim")
        normalized = (actions[:, :norm_dim] + 1.0) * 0.5 * (action_max - action_min + 1e-6) + action_min
        if norm_dim == actions.shape[-1]:
            return normalized
        return np.concatenate([normalized, actions[:, norm_dim:]], axis=-1)

    def _postprocess_actions(self, action: Any, state: np.ndarray) -> np.ndarray:
        actions = np.asarray(action, dtype=np.float32).reshape(
            self.spec.action_horizon,
            self.spec.action_latent_dim,
        )[:, : self.spec.action_dim]
        actions = self._unnormalize_actions(actions)
        if not self.spec.include_state_in_prompt:
            return np.ascontiguousarray(actions)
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
        if state is None and self.spec.include_state_in_prompt:
            raise ValueError("pi05 run_once requires state")
        if state is None:
            state = np.zeros(self.spec.state_dim, dtype=np.float32)

        preprocess_start = perf_counter()
        images_array = self._prepare_images(images)
        image_mask = self._prepare_image_mask(len(images))
        state_array = self._prepare_state(state)
        tokenized_prompt, tokenized_prompt_mask = self._prepare_tokenized_prompt(prompt, state_array)

        x_t = np.random.normal(size=(1, self.spec.action_horizon, self.spec.action_latent_dim)).astype(np.float32)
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
            "num_cameras": len(self.spec.camera_keys),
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
