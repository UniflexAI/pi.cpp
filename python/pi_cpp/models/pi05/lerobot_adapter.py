"""PI0.5 LeRobot dataset and preprocessing adapter.

This module keeps LeRobot dataset/config/tokenization glue in Python while the
actual PI0.5 TensorRT inference path stays in the C++ runtime.
"""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import (
    Pi05PrepareStateTokenizerProcessorStep,
    make_pi05_pre_post_processors,
)
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import (
    ACTION,
    OBS_PREFIX,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
    REWARD,
)

LOGGER = logging.getLogger(__name__)


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    return Path(value).expanduser()


def _repo_slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


PI_CPP_HOME = _env_path("PI_CPP_HOME", Path.cwd())
DATA_DIR = _env_path("PI_CPP_DATA_DIR", PI_CPP_HOME / "data")
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = _env_path("PI_CPP_ARTIFACTS_DIR", PI_CPP_HOME / "artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"


def dataset_root(repo_id: str) -> Path:
    return RAW_DIR / _repo_slug(repo_id)


def model_dir(repo_id: str) -> Path:
    return MODELS_DIR / _repo_slug(repo_id)


def load_pi05_config(model_ref: str | Path, *, revision: str = "main") -> PI05Config:
    config = PreTrainedConfig.from_pretrained(str(model_ref), revision=revision)
    if not isinstance(config, PI05Config):
        raise TypeError(f"Expected PI05Config, got {type(config).__name__}")
    return config


def load_tokenizer_fallback(tokenizer_name: str) -> Any:
    from transformers import AutoTokenizer

    LOGGER.info("Using tokenizer '%s' for PI0.5 preprocessing.", tokenizer_name)
    return AutoTokenizer.from_pretrained(tokenizer_name)


def make_pi05_pre_post_processors_with_tokenizer(
    *,
    config: PI05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None,
    tokenizer: Any,
) -> tuple[Any, Any]:
    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=getattr(config, "relative_exclude_joints", []),
        action_names=getattr(config, "action_feature_names", None),
    )

    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        relative_step,
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        Pi05PrepareStateTokenizerProcessorStep(max_state_dim=config.max_state_dim),
        TokenizerProcessorStep(
            tokenizer=tokenizer,
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        DeviceProcessorStep(device=config.device),
    ]

    output_steps = [
        UnnormalizerProcessorStep(
            features=config.output_features,
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        DeviceProcessorStep(device="cpu"),
    ]

    return (
        PolicyProcessorPipeline(
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline(
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )


def load_pi05_processors(
    *,
    config: PI05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None,
) -> tuple[Any, Any]:
    explicit_tokenizer = os.environ.get("PI05_TOKENIZER_NAME")
    if explicit_tokenizer:
        tokenizer = load_tokenizer_fallback(explicit_tokenizer)
        return make_pi05_pre_post_processors_with_tokenizer(
            config=config,
            dataset_stats=dataset_stats,
            tokenizer=tokenizer,
        )

    return make_pi05_pre_post_processors(config=config, dataset_stats=dataset_stats)


def adapt_normalization_mapping(
    config: PI05Config,
    *,
    ds_meta: LeRobotDatasetMetadata,
) -> dict[str, NormalizationMode]:
    mapping = dict(config.normalization_mapping)
    quantile_keys = {"q01", "q99"}
    feature_type_to_stats_key = {
        "STATE": "observation.state",
        "ACTION": "action",
    }

    for feature_type_name, stats_key in feature_type_to_stats_key.items():
        mode = mapping.get(feature_type_name)
        feature_stats = ds_meta.stats.get(stats_key, {}) if ds_meta.stats is not None else {}
        if mode is NormalizationMode.QUANTILES and not quantile_keys.issubset(feature_stats):
            LOGGER.warning(
                "Dataset stats for '%s' are missing %s. Falling back from QUANTILES to MIN_MAX normalization.",
                stats_key,
                sorted(quantile_keys),
            )
            mapping[feature_type_name] = NormalizationMode.MIN_MAX

    return mapping


def adapt_config_to_dataset(
    config: PI05Config,
    *,
    ds_meta: LeRobotDatasetMetadata,
    device: str,
    model_ref: str | Path,
    compile_model: bool = False,
) -> PI05Config:
    cfg = copy.deepcopy(config)
    cfg.device = device
    cfg.pretrained_path = str(model_ref)
    cfg.normalization_mapping = adapt_normalization_mapping(cfg, ds_meta=ds_meta)

    features = dataset_to_policy_features(ds_meta.features)
    cfg.output_features = {
        key: feature
        for key, feature in features.items()
        if key == "action" or key.startswith("action")
    }
    cfg.input_features = {key: feature for key, feature in features.items() if key not in cfg.output_features}

    action_names = ds_meta.features.get("action", {}).get("names")
    if action_names is not None:
        cfg.action_feature_names = list(action_names)

    cfg.compile_model = compile_model

    return cfg


def override_inference_steps(config: PI05Config, num_inference_steps: int | None) -> PI05Config:
    if num_inference_steps is None:
        return config
    cfg = copy.deepcopy(config)
    cfg.num_inference_steps = num_inference_steps
    return cfg


def resolve_delta_timestamps(
    config: PI05Config,
    ds_meta: LeRobotDatasetMetadata,
) -> dict[str, list[float]] | None:
    delta_timestamps: dict[str, list[float]] = {}
    for key, feature in ds_meta.features.items():
        feature_type = feature.get("type")
        if key == REWARD and config.reward_delta_indices is not None:
            delta_timestamps[key] = [index / ds_meta.fps for index in config.reward_delta_indices]
        elif key == ACTION and config.action_delta_indices is not None:
            delta_timestamps[key] = [index / ds_meta.fps for index in config.action_delta_indices]
        elif (
            isinstance(feature_type, str)
            and key.startswith(OBS_PREFIX)
            and config.observation_delta_indices is not None
        ):
            delta_timestamps[key] = [index / ds_meta.fps for index in config.observation_delta_indices]
        elif feature_type is FeatureType.ACTION and config.action_delta_indices is not None:
            delta_timestamps[key] = [index / ds_meta.fps for index in config.action_delta_indices]
    return delta_timestamps or None


def has_episode_videos(
    ds_meta: LeRobotDatasetMetadata,
    *,
    episodes: list[int] | None,
) -> bool:
    if not ds_meta.video_keys:
        return True

    selected_episodes = episodes if episodes is not None else [0]
    for episode_index in selected_episodes:
        for video_key in ds_meta.video_keys:
            video_path = ds_meta.root / ds_meta.get_video_file_path(episode_index, video_key)
            if not video_path.exists():
                return False
    return True


def make_pi05_dataset(
    *,
    config: PI05Config,
    root: Path | None = None,
    episodes: list[int] | None = None,
    revision: str = "main",
    video_backend: str = "pyav",
) -> LeRobotDataset:
    repo_id = config.repo_id
    root = root or dataset_root(repo_id)
    meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
    delta_timestamps = resolve_delta_timestamps(config, meta)
    force_cache_sync = not has_episode_videos(meta, episodes=episodes)
    return LeRobotDataset(
        repo_id,
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        revision=revision,
        force_cache_sync=force_cache_sync,
        download_videos=True,
        video_backend=video_backend,
    )
