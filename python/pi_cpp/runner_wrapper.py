"""Small Python runner wrappers over the native pi.cpp runners."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pi_cpp as picpp
from PIL import Image
import sentencepiece

DEFAULT_FASTWAM_MODEL_DIR = Path("assets/fastwam_libero")
DEFAULT_PI05_MODEL_DIR = Path("assets/pi05")
FASTWAM_ENGINE_DIR = "engines"
FASTWAM_MANIFEST_PATH = "export_manifest.json"
FASTWAM_INFERENCE_STEPS = 10
FASTWAM_DATASET_STATS = "dataset_stats.json"
FASTWAM_PROPRIO_ENCODER = "proprio_encoder.pt"
FASTWAM_TEXT_CACHE_DIR = "text_embeds_cache/libero"
FASTWAM_TEXT_CACHE_ENCODER_ID = "wan22ti2v5b"
FASTWAM_DEFAULT_PROMPT = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)
FASTWAM_SCHEDULER_SHIFT = 5.0
FASTWAM_NUM_TRAIN_TIMESTEPS = 1000
FASTWAM_SEED = 1234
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


@dataclass
class FastWamRunnerWrapper:
    model_dir: Path = DEFAULT_FASTWAM_MODEL_DIR

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir)
        self.engine_dir = self.model_dir / FASTWAM_ENGINE_DIR
        self.manifest = json.loads((self.model_dir / FASTWAM_MANIFEST_PATH).read_text())
        self._stats: dict[str, Any] | None = None
        self.proprio_encoder_path = self.model_dir / FASTWAM_PROPRIO_ENCODER
        self._runner = picpp.FastWamOfflineRunner(self.engine_dir)
        self._runner.load()
        self._input_shapes = self._runner.input_shapes()
        input_image_shape = self._input_shapes["input_image"]
        latents_shape = self._input_shapes["latents_action"]
        context_shape = self._input_shapes["context"]
        self.context_dim = int(context_shape[2])
        self.image_height = int(input_image_shape[2])
        self.image_width = int(input_image_shape[3])
        if self.image_width == self.image_height * 2:
            self.image_layout = "horizontal_2cam"
            self.camera_count = 2
        else:
            self.image_layout = "robotwin_3cam_mosaic"
            self.camera_count = 3
        self.context_len = int(context_shape[1]) - 1
        self.text_context_mode = str(self.manifest["metadata"].get("text_context", ""))
        self.text_cache_dir = self.model_dir / FASTWAM_TEXT_CACHE_DIR
        self.proprio_encoder_weight, self.proprio_encoder_bias = self._load_proprio_encoder()
        self.inference_steps = int(self.manifest["loop"]["steps"])
        self.scheduler_shift = float(self.manifest["metadata"]["scheduler"]["action"]["infer_shift"])
        self.num_train_timesteps = int(self.manifest["metadata"]["scheduler"]["action"]["num_train_timesteps"])
        self._action_horizon = int(latents_shape[1])
        self._action_dim = int(latents_shape[2])
        self.metadata: dict[str, Any] = {"input_shapes": self._input_shapes}

    @property
    def input_shapes(self) -> dict[str, list[int]]:
        return self._input_shapes

    @property
    def num_cameras(self) -> int:
        return self.camera_count

    @property
    def image_size(self) -> tuple[int, int]:
        return self.image_height, self.image_width

    @property
    def state_dim(self) -> int:
        return len(self._stats_data()["state"]["default"]["global_mean"])

    @property
    def action_horizon(self) -> int:
        return self._action_horizon

    @property
    def action_dim(self) -> int:
        return self._action_dim

    def _stats_data(self) -> dict[str, Any]:
        if self._stats is None:
            self._stats = json.loads((self.model_dir / FASTWAM_DATASET_STATS).read_text())
        return self._stats

    def _prepare_images(self, images: list[Any] | tuple[Any, ...]) -> np.ndarray:
        assert len(images) == self.camera_count, (self.camera_count, len(images))

        if self.image_layout == "horizontal_2cam":
            left = self._resize_rgb_to(images[0], width=self.image_width // 2, height=self.image_height)
            right = self._resize_rgb_to(
                images[1],
                width=self.image_width - self.image_width // 2,
                height=self.image_height,
            )
            image = np.concatenate([left, right], axis=2)
            return np.ascontiguousarray((image[None] * 2.0 - 1.0).astype(np.float16))

        head_height = self.image_height * 2 // 3
        wrist_height = self.image_height - head_height
        wrist_width = self.image_width // 2
        head = self._resize_rgb_to(images[0], width=self.image_width, height=head_height)
        left = self._resize_rgb_to(images[1], width=wrist_width, height=wrist_height)
        right = self._resize_rgb_to(images[2], width=self.image_width - wrist_width, height=wrist_height)
        bottom = np.concatenate([left, right], axis=2)
        mosaic = np.concatenate([head, bottom], axis=1)
        return np.ascontiguousarray((mosaic[None] * 2.0 - 1.0).astype(np.float16))

    def _resize_rgb_to(self, value: Any, *, width: int, height: int) -> np.ndarray:
        image = np.asarray(value)
        if image.ndim == 4:
            image = image[0]
        if image.shape[-1] == 3 and image.shape[0] != 3:
            image = np.moveaxis(image, -1, 0)
        image = image.astype(np.float32)
        if image.max(initial=0.0) > 1.0:
            image = image / 255.0
        encoded = np.moveaxis(np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8), 0, -1)
        resized = Image.fromarray(encoded, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
        return np.moveaxis(np.asarray(resized, dtype=np.float32) / 255.0, -1, 0)

    def _format_prompt(self, prompt: str | None) -> str:
        if prompt is None:
            raise ValueError("FastWAM prompt is required for precomputed text context cache lookup")
        text = str(prompt).strip()
        if not text:
            raise ValueError("FastWAM prompt cannot be empty")
        if text.startswith("A video recorded from a robot's point of view"):
            return text
        return FASTWAM_DEFAULT_PROMPT.format(task=text)

    def _text_cache_path(self, prompt: str | None) -> tuple[Path, str]:
        formatted_prompt = self._format_prompt(prompt)
        digest = hashlib.sha256(formatted_prompt.encode("utf-8")).hexdigest()
        filename = f"{digest}.t5_len{self.context_len}.{FASTWAM_TEXT_CACHE_ENCODER_ID}.pt"
        return self.text_cache_dir / filename, formatted_prompt

    def _read_text_cache_pt(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        context_values = self.context_len * self.context_dim
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            root = names[0].split("/", 1)[0]
            context_bytes = archive.read(f"{root}/data/0")
            if len(context_bytes) == context_values * 2:
                context_dtype = "<f2"
            elif len(context_bytes) == context_values * 4:
                context_dtype = "<f4"
            else:
                raise ValueError(
                    f"FastWAM text context cache {path} has {len(context_bytes)} context bytes, "
                    f"expected {context_values * 2} or {context_values * 4}"
                )
            context = np.frombuffer(context_bytes, dtype=np.dtype(context_dtype))
            mask_bytes = archive.read(f"{root}/data/1")
            if len(mask_bytes) == self.context_len:
                mask = np.frombuffer(mask_bytes, dtype=np.bool_)
            elif len(mask_bytes) == self.context_len * 2:
                mask = np.frombuffer(mask_bytes, dtype=np.dtype("<i2")).astype(np.bool_)
            elif len(mask_bytes) == self.context_len * 4:
                mask = np.frombuffer(mask_bytes, dtype=np.dtype("<i4")).astype(np.bool_)
            else:
                raise ValueError(
                    f"FastWAM text context cache {path} has {len(mask_bytes)} mask bytes, "
                    f"expected {self.context_len}, {self.context_len * 2}, or {self.context_len * 4}"
                )
        assert context.size == context_values, (context.size, context_values, path)
        assert mask.size == self.context_len, (mask.size, self.context_len, path)
        context = context.reshape(1, self.context_len, self.context_dim).astype(np.float16)
        mask = mask.reshape(1, self.context_len).astype(np.bool_)
        context[:, ~mask[0], :] = 0.0
        return np.ascontiguousarray(context), np.ascontiguousarray(np.ones_like(mask, dtype=np.bool_))

    def _load_context(self, prompt: str | None) -> tuple[np.ndarray, np.ndarray]:
        cache_path, formatted_prompt = self._text_cache_path(prompt)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing FastWAM text context cache for prompt {formatted_prompt!r}: {cache_path}"
            )
        context, context_mask = self._read_text_cache_pt(cache_path)
        self.metadata.update(
            {
                "text_context": "precomputed_t5_cache",
                "text_cache_path": str(cache_path),
                "prompt": formatted_prompt,
            }
        )
        return context, context_mask

    def _normalize_state(self, state: Any) -> np.ndarray:
        stats = self._stats_data()["state"]["default"]
        mean = np.asarray(stats["global_mean"], dtype=np.float32).reshape(1, -1)
        std = np.asarray(stats["global_std"], dtype=np.float32).reshape(1, -1)
        state_array = np.asarray(state, dtype=np.float32).reshape(1, -1)
        return np.ascontiguousarray(np.clip((state_array - mean) / (std + 1e-8), -5.0, 5.0))

    def _append_proprio(self, context: np.ndarray, context_mask: np.ndarray, state: Any) -> tuple[np.ndarray, np.ndarray]:
        proprio = self._normalize_state(state)
        proprio_token = (
            proprio.astype(np.float32) @ self.proprio_encoder_weight.T + self.proprio_encoder_bias
        ).astype(np.float16)[:, None, :]
        proprio_mask = np.ones((1, 1), dtype=np.bool_)
        return (
            np.ascontiguousarray(np.concatenate([context, proprio_token], axis=1)),
            np.ascontiguousarray(np.concatenate([context_mask, proprio_mask], axis=1)),
        )

    @staticmethod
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

    def _load_proprio_encoder(self) -> tuple[np.ndarray, np.ndarray]:
        state_dim = self.state_dim
        weight_values = self.context_dim * state_dim
        bias_values = self.context_dim
        with zipfile.ZipFile(self.proprio_encoder_path.expanduser()) as archive:
            root = archive.namelist()[0].split("/", 1)[0]
            weight = self._read_torch_storage_tensor(
                archive,
                f"{root}/data/0",
                expected_values=weight_values,
            ).reshape(self.context_dim, state_dim)
            bias = self._read_torch_storage_tensor(
                archive,
                f"{root}/data/1",
                expected_values=bias_values,
            ).reshape(self.context_dim)
        assert weight.shape == (self.context_dim, state_dim), (weight.shape, self.context_dim, state_dim)
        assert bias.shape == (self.context_dim,), (bias.shape, self.context_dim)
        return (
            np.ascontiguousarray(weight),
            np.ascontiguousarray(bias),
        )

    def _action_denorm(self) -> tuple[np.ndarray, np.ndarray]:
        stats = self._stats_data()["action"]["default"]
        mean = np.asarray(stats["global_mean"], dtype=np.float32).reshape(-1)
        std = np.asarray(stats["global_std"], dtype=np.float32).reshape(-1)
        return np.ascontiguousarray(mean), np.ascontiguousarray(std)

    def _scheduler_deltas(self) -> np.ndarray:
        u_steps = np.linspace(1.0, 0.0, self.inference_steps + 1, dtype=np.float32)
        sigma_steps = self.scheduler_shift * u_steps / (
            1.0 + (self.scheduler_shift - 1.0) * u_steps
        )
        return np.ascontiguousarray((sigma_steps[1:] - sigma_steps[:-1]).astype(np.float32))

    def _timestep_action(self) -> np.ndarray:
        u_steps = np.linspace(1.0, 0.0, self.inference_steps + 1, dtype=np.float32)
        sigma_steps = self.scheduler_shift * u_steps / (
            1.0 + (self.scheduler_shift - 1.0) * u_steps
        )
        timesteps = (sigma_steps[:-1] * float(self.num_train_timesteps)).astype(np.float16)
        return np.ascontiguousarray(timesteps.reshape(self.inference_steps, 1))

    def run_once(
        self,
        *,
        images: list[Any] | tuple[Any, ...] | None = None,
        prompt: str | None = None,
        state: Any | None = None,
    ):
        preprocess_start = perf_counter()
        context, context_mask = self._load_context(prompt)
        context, context_mask = self._append_proprio(context, context_mask, state)
        rng = np.random.default_rng(FASTWAM_SEED)
        latents_action = np.ascontiguousarray(
            rng.standard_normal(
                (1, self.action_horizon, self.action_dim),
                dtype=np.float32,
            ).astype(np.float16)
        )
        tensors = {
            "input_image": self._prepare_images(images),
            "context": context,
            "context_mask": context_mask,
            "latents_action": latents_action,
            "timestep_action": self._timestep_action(),
        }
        scheduler_deltas = self._scheduler_deltas()
        action_mean, action_std = self._action_denorm()
        preprocess_ms = (perf_counter() - preprocess_start) * 1000.0

        result = self._runner.run_once(
            tensors,
            scheduler_deltas,
            action_mean,
            action_std,
            self.inference_steps,
            self.action_dim,
        )
        postprocess_start = perf_counter()
        actions = np.asarray(result.action, dtype=np.float32).reshape(result.action_shape)
        postprocess_ms = (perf_counter() - postprocess_start) * 1000.0
        self.metadata = {
            "model": "fastwam",
            "model_dir": str(self.model_dir),
            "engine_dir": str(self.engine_dir),
            "steps": self.inference_steps,
            "action_dim": self.action_dim,
            "text_context": self.metadata.get("text_context", self.text_context_mode),
            "text_cache_path": self.metadata.get("text_cache_path"),
            "prompt": self.metadata.get("prompt"),
            "input_shapes": {name: list(array.shape) for name, array in tensors.items()},
            "preprocess_ms": preprocess_ms,
            "postprocess_ms": postprocess_ms,
            **result.to_dict(),
        }
        return actions[0]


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


def build_fastwam_runner(
    *,
    model_dir: str | Path | None = None,
) -> FastWamRunnerWrapper:
    return FastWamRunnerWrapper(
        model_dir=DEFAULT_FASTWAM_MODEL_DIR if model_dir is None else Path(model_dir),
    )
