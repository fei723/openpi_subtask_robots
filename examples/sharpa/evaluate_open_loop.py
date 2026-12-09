"""Evaluate a Sharpa PI0.5 checkpoint on recorded LeRobot episodes.

The evaluator performs chunk-wise teacher-forced open-loop evaluation.  At
frames 0, H, 2H, ... of an episode it gives the policy the recorded
observation, predicts one H-step action chunk, and compares every valid step
against the recorded absolute action.  Episode-tail padding is excluded.

Outputs:
    metrics.json: aggregate and per-episode metrics.
    predictions.npz: aligned ground-truth and predicted 32D action sequences.
    open_loop_timeseries.png: complete episodes concatenated on one interpretable action plot.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime
import hashlib
import json
import logging
import pathlib
import time
from typing import Any
import warnings

import jax
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
import matplotlib as mpl
import numpy as np
import tqdm
import tyro

from openpi import transforms
from openpi.models import model as model_lib
from openpi.policies import policy_config
from openpi.policies import sharpa_policy
from openpi.shared import normalize
from openpi.training import config as training_config

mpl.use("Agg")
warnings.filterwarnings(
    "ignore",
    message="The video decoding and encoding capabilities of torchvision are deprecated.*",
    category=UserWarning,
)


_GROUP_SLICES = {
    "xyz": slice(0, 3),
    "rotation_6d": slice(3, 9),
    "hand": slice(9, 31),
    "skill": slice(31, 32),
}
_DISPLAY_GROUP_AXIS_LABELS = {
    "xyz": "EE position (m)",
    "rotation_rpy": "EE orientation (deg)",
    "hand": "hand joint",
    "skill": "skill score",
}
_GROUP_REQUIRED_LIMITS = {
    "rotation_6d": (-1.0, 1.0),
    "skill": (0.0, 1.0),
}
_RPY_AXIS_NAMES = ("roll_x", "pitch_y", "yaw_z")
_RPY_CONVENTION = "R = Rz(yaw) @ Ry(pitch) @ Rx(roll); output order [roll_x, pitch_y, yaw_z]"
_EULER_SINGULARITY_WARNING = (
    "RPY is coordinate-dependent and singular at |pitch|=90 deg; use SO(3) geodesic error as the primary "
    "rotation-accuracy metric."
)


@dataclasses.dataclass(frozen=True)
class Args:
    """Command-line arguments for Sharpa open-loop evaluation."""

    checkpoint_dir: pathlib.Path
    """Checkpoint step root containing params/, or the pi05_base root."""

    dataset_dir: pathlib.Path
    """Local root of the repaired Sharpa LeRobot dataset."""

    action_horizon: int
    """Action horizon used to train this checkpoint; required because checkpoints do not record it."""

    config_name: str = "pi05_sharpa_single_arm"
    """OpenPI training config used to construct the model and transforms."""

    output_dir: pathlib.Path | None = None
    """Output directory. Defaults to a timestamped directory under open_loop_eval/."""

    norm_stats_dir: pathlib.Path | None = None
    """Optional directory (or JSON file) containing norm_stats.json."""

    episode_indices: tuple[int, ...] = ()
    """Episodes to evaluate. Defaults to the first two episodes."""

    prompt: str | None = None
    """Optional prompt override. Defaults to each sample's LeRobot task."""

    all_episodes: bool = False
    """Evaluate every episode in the dataset."""

    max_chunks: int | None = None
    """Optional global chunk limit for a quick interface smoke test."""

    max_plot_episodes: int = 2
    """Maximum complete episodes concatenated into the single time-series figure."""

    num_inference_steps: int = 10
    """Number of flow-integration steps used by PI0.5 sampling."""

    seed: int = 0
    """Seed for deterministic per-anchor flow noise."""

    skill_threshold: float = 0.5
    """Threshold used only for reporting skill classification metrics."""

    video_backend: str = "pyav"
    """LeRobot video decoder backend."""


@dataclasses.dataclass(frozen=True)
class EvaluationRecords:
    ground_truth: np.ndarray
    prediction: np.ndarray
    normalized_local_ground_truth: np.ndarray
    normalized_local_prediction: np.ndarray
    episode_index: np.ndarray
    frame_index: np.ndarray
    global_frame_index: np.ndarray
    timestamp: np.ndarray
    chunk_anchor: np.ndarray
    chunk_offset: np.ndarray
    chunk_inference_wall_ms: np.ndarray
    inference_episode_index: np.ndarray
    inference_chunk_anchor: np.ndarray


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _chunk_anchors(episode_length: int, action_horizon: int) -> tuple[int, ...]:
    if episode_length <= 0:
        raise ValueError(f"episode_length must be positive, got {episode_length}.")
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}.")
    return tuple(range(0, episode_length, action_horizon))


def _deterministic_noise(seed: int, episode_index: int, anchor: int, horizon: int, action_dim: int) -> np.ndarray:
    """Generate checkpoint-independent noise for a particular episode anchor."""

    if min(seed, episode_index, anchor) < 0:
        raise ValueError("Noise seed, episode index, and chunk anchor must be non-negative.")
    seed_sequence = np.random.SeedSequence([seed, episode_index, anchor])
    return np.random.default_rng(seed_sequence).standard_normal((horizon, action_dim), dtype=np.float32)


def _resolve_output_dir(args: Args) -> pathlib.Path:
    if args.output_dir is not None:
        return args.output_dir.expanduser().resolve()

    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    # Numeric step names such as "59999" are ambiguous by themselves, so keep
    # the experiment name in the generated directory for direct indexing.
    checkpoint_label = checkpoint_dir.name
    if checkpoint_label.isdigit():
        checkpoint_label = f"{checkpoint_dir.parent.name}_{checkpoint_label}"

    timestamp = datetime.datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_root = pathlib.Path("open_loop_eval").resolve()
    output_dir = output_root / f"{timestamp}_{checkpoint_label}"
    collision_index = 2
    while output_dir.exists():
        output_dir = output_root / f"{timestamp}_{checkpoint_label}_{collision_index:02d}"
        collision_index += 1
    return output_dir


def _load_evaluation_config(
    config_name: str, dataset_dir: pathlib.Path, action_horizon: int
) -> tuple[training_config.TrainConfig, training_config.DataConfig]:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    train_config = training_config.get_config(config_name)
    train_config = dataclasses.replace(
        train_config,
        model=dataclasses.replace(train_config.model, action_horizon=action_horizon),
        data=dataclasses.replace(train_config.data, repo_id=str(dataset_dir)),
        assets_base_dir=str(repo_root / "assets"),
    )
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    return train_config, data_config


def _load_norm_stats(
    checkpoint_dir: pathlib.Path,
    train_config: training_config.TrainConfig,
    data_config: training_config.DataConfig,
    explicit_path: pathlib.Path | None,
) -> tuple[dict[str, transforms.NormStats], pathlib.Path]:
    if data_config.asset_id is None:
        raise ValueError("The selected data config has no asset_id, so its normalization stats cannot be located.")

    if explicit_path is not None:
        path = explicit_path.expanduser().resolve()
        if path.name == "norm_stats.json":
            path = path.parent
        return normalize.load(path), path

    checkpoint_stats_dir = checkpoint_dir / "assets" / data_config.asset_id
    if (checkpoint_stats_dir / "norm_stats.json").is_file():
        return normalize.load(checkpoint_stats_dir), checkpoint_stats_dir

    config_stats_dir = train_config.assets_dirs / data_config.asset_id
    if checkpoint_dir.name != "pi05_base":
        raise FileNotFoundError(
            f"Checkpoint {checkpoint_dir} does not contain required normalization stats at "
            f"{checkpoint_stats_dir / 'norm_stats.json'}. The checkpoint may be incomplete or still syncing. "
            "Automatic config-asset fallback is allowed only for a checkpoint root named 'pi05_base'. Use "
            "--norm-stats-dir only if you have independently verified the exact stats used for this run."
        )
    if (config_stats_dir / "norm_stats.json").is_file():
        logging.warning(
            "Checkpoint %s has no embedded Sharpa assets; treating it as a base checkpoint and using %s.",
            checkpoint_dir,
            config_stats_dir,
        )
        return normalize.load(config_stats_dir), config_stats_dir

    if data_config.norm_stats is not None:
        return data_config.norm_stats, config_stats_dir

    raise FileNotFoundError(
        "Could not find Sharpa normalization stats. Looked in "
        f"{checkpoint_stats_dir} and {config_stats_dir}. Use --norm-stats-dir to provide them explicitly."
    )


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_episodes(args: Args, total_episodes: int) -> tuple[int, ...]:
    if args.all_episodes:
        selected = tuple(range(total_episodes))
    elif args.episode_indices:
        selected = tuple(dict.fromkeys(args.episode_indices))
    else:
        selected = tuple(range(min(2, total_episodes)))
    if not selected:
        raise ValueError("At least one episode must be selected.")
    invalid = [index for index in selected if index < 0 or index >= total_episodes]
    if invalid:
        raise ValueError(f"Episode indices out of range [0, {total_episodes}): {invalid}.")
    return selected


def _extract_prediction(output: dict[str, Any], action_horizon: int) -> np.ndarray:
    actions = np.asarray(output["actions"], dtype=np.float32)
    expected_shape = (action_horizon, sharpa_policy.ACTION_DIM)
    if actions.shape != expected_shape:
        raise ValueError(f"Expected policy actions shape {expected_shape}, got {actions.shape}.")
    return actions


def _normalize_local_actions(
    state: np.ndarray,
    absolute_actions: np.ndarray,
    norm_stats: dict[str, transforms.NormStats],
    *,
    use_quantiles: bool,
) -> np.ndarray:
    local_actions = sharpa_policy.absolute_actions_to_local(state, absolute_actions)
    normalized = transforms.Normalize(norm_stats, use_quantiles=use_quantiles)({"actions": local_actions})
    return np.asarray(normalized["actions"], dtype=np.float32)


def _rotation_geodesic_degrees(ground_truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    ground_truth_rotation = sharpa_policy.rotation_6d_to_matrix(ground_truth[..., 3:9])
    prediction_rotation = sharpa_policy.rotation_6d_to_matrix(prediction[..., 3:9])
    relative_rotation = np.einsum("...ji,...jk->...ik", ground_truth_rotation, prediction_rotation)
    cosine = np.clip((np.trace(relative_rotation, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.rad2deg(np.arccos(cosine))


def _rotation_matrix_to_rpy_degrees(rotation: np.ndarray) -> np.ndarray:
    """Decode rotation matrices as fixed-axis XYZ roll/pitch/yaw angles.

    The convention is ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``. At the Euler
    singularity this function chooses yaw=0, leaving roll to represent the
    remaining observable degree of freedom.
    """

    rotation = np.asarray(rotation)
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices with shape (..., 3, 3), got {rotation.shape}.")
    if not np.issubdtype(rotation.dtype, np.number):
        raise TypeError(f"Expected numeric rotation matrices, got {rotation.dtype}.")
    if not np.all(np.isfinite(rotation)):
        raise ValueError("Rotation matrix contains NaN or Inf.")

    cosine_pitch = np.hypot(rotation[..., 0, 0], rotation[..., 1, 0])
    singular = cosine_pitch < 1e-7
    roll = np.where(
        singular,
        np.arctan2(-rotation[..., 1, 2], rotation[..., 1, 1]),
        np.arctan2(rotation[..., 2, 1], rotation[..., 2, 2]),
    )
    pitch = np.arctan2(-rotation[..., 2, 0], cosine_pitch)
    yaw = np.where(singular, 0.0, np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0]))
    return np.rad2deg(np.stack((roll, pitch, yaw), axis=-1))


def _rotation_6d_to_rpy_degrees(rotation_6d: np.ndarray) -> np.ndarray:
    """Project T-Rex column-pair Rot6D to SO(3), then decode it as RPY."""

    return _rotation_matrix_to_rpy_degrees(sharpa_policy.rotation_6d_to_matrix(rotation_6d))


def _wrapped_angle_difference_degrees(reference: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Return ``estimate-reference`` on the shortest signed angular branch."""

    reference = np.asarray(reference)
    estimate = np.asarray(estimate)
    if reference.shape != estimate.shape:
        raise ValueError(f"Angle arrays must have identical shapes, got {reference.shape} and {estimate.shape}.")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(estimate)):
        raise ValueError("Angle arrays contain NaN or Inf.")
    difference_radians = np.deg2rad(estimate - reference)
    return np.rad2deg(np.arctan2(np.sin(difference_radians), np.cos(difference_radians)))


def _rotation_rpy_metrics(ground_truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    ground_truth_rpy = _rotation_6d_to_rpy_degrees(ground_truth[..., 3:9])
    prediction_rpy = _rotation_6d_to_rpy_degrees(prediction[..., 3:9])
    wrapped_error = _wrapped_angle_difference_degrees(ground_truth_rpy, prediction_rpy)
    absolute_error = np.abs(wrapped_error)
    axes = {}
    for index, name in enumerate(_RPY_AXIS_NAMES):
        axis_error = wrapped_error[..., index]
        axes[name] = {
            "mae": float(np.mean(absolute_error[..., index])),
            "rmse": float(np.sqrt(np.mean(np.square(axis_error)))),
            "max_abs": float(np.max(absolute_error[..., index])),
        }

    return {
        "convention": _RPY_CONVENTION,
        "units": "degrees",
        "error_definition": "shortest signed per-axis angular difference in [-180, 180] degrees",
        "warning": _EULER_SINGULARITY_WARNING,
        "ground_truth_min_gimbal_margin_degrees": float(np.min(90.0 - np.abs(ground_truth_rpy[..., 1]))),
        "prediction_min_gimbal_margin_degrees": float(np.min(90.0 - np.abs(prediction_rpy[..., 1]))),
        "axes": axes,
    }


def _group_mse(ground_truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    squared_error = np.square(prediction.astype(np.float64) - ground_truth.astype(np.float64))
    result = {"overall_32d": float(np.mean(squared_error))}
    result.update({name: float(np.mean(squared_error[..., indices])) for name, indices in _GROUP_SLICES.items()})
    return result


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def compute_metrics(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    normalized_local_ground_truth: np.ndarray,
    normalized_local_prediction: np.ndarray,
    action_names: Sequence[str],
    *,
    skill_threshold: float,
) -> dict[str, Any]:
    """Compute deployment-space and normalized-local open-loop metrics."""

    expected_shape = (ground_truth.shape[0], sharpa_policy.ACTION_DIM)
    arrays = (prediction, normalized_local_ground_truth, normalized_local_prediction)
    if (
        ground_truth.ndim != 2
        or ground_truth.shape != expected_shape
        or any(array.shape != expected_shape for array in arrays)
    ):
        raise ValueError(f"All metric arrays must have shape (N, {sharpa_policy.ACTION_DIM}).")
    if not 0.0 <= skill_threshold <= 1.0:
        raise ValueError(f"skill_threshold must be in [0, 1], got {skill_threshold}.")
    if len(action_names) != sharpa_policy.ACTION_DIM:
        raise ValueError(f"Expected {sharpa_policy.ACTION_DIM} action names, got {len(action_names)}.")
    if ground_truth.shape[0] == 0:
        raise ValueError("Cannot compute metrics for an empty evaluation.")
    if any(not np.all(np.isfinite(array)) for array in (ground_truth, *arrays)):
        raise ValueError("Metric inputs contain NaN or Inf.")

    squared_error = np.square(prediction.astype(np.float64) - ground_truth.astype(np.float64))
    position_error_cm = np.linalg.norm(prediction[:, :3] - ground_truth[:, :3], axis=-1) * 100.0
    rotation_error_deg = _rotation_geodesic_degrees(ground_truth, prediction)

    true_skill = ground_truth[:, sharpa_policy.SKILL_INDEX] >= skill_threshold
    predicted_skill = prediction[:, sharpa_policy.SKILL_INDEX] >= skill_threshold
    true_positive = int(np.count_nonzero(true_skill & predicted_skill))
    false_positive = int(np.count_nonzero(~true_skill & predicted_skill))
    true_negative = int(np.count_nonzero(~true_skill & ~predicted_skill))
    false_negative = int(np.count_nonzero(true_skill & ~predicted_skill))

    return {
        "num_frames": int(ground_truth.shape[0]),
        "raw_absolute_mse": _group_mse(ground_truth, prediction),
        "postprocessed_normalized_local_mse": _group_mse(normalized_local_ground_truth, normalized_local_prediction),
        "per_dimension_raw_mse": {
            name: float(value) for name, value in zip(action_names, np.mean(squared_error, axis=0), strict=True)
        },
        "position_error_cm": {
            "mean": float(np.mean(position_error_cm)),
            "rmse": float(np.sqrt(np.mean(np.square(position_error_cm)))),
            "max": float(np.max(position_error_cm)),
        },
        "rotation_geodesic_degrees": {
            "mean": float(np.mean(rotation_error_deg)),
            "rmse": float(np.sqrt(np.mean(np.square(rotation_error_deg)))),
            "max": float(np.max(rotation_error_deg)),
        },
        "rotation_rpy_wrapped_error_degrees": _rotation_rpy_metrics(ground_truth, prediction),
        "skill": {
            "threshold": skill_threshold,
            "brier_mse": float(np.mean(squared_error[:, sharpa_policy.SKILL_INDEX])),
            "accuracy": float(np.mean(true_skill == predicted_skill)),
            "precision": _safe_ratio(true_positive, true_positive + false_positive),
            "recall": _safe_ratio(true_positive, true_positive + false_negative),
            "false_positive_rate": _safe_ratio(false_positive, false_positive + true_negative),
            "ground_truth_positive_rate": float(np.mean(true_skill)),
            "predicted_positive_rate": float(np.mean(predicted_skill)),
            "confusion_counts": {
                "true_positive": true_positive,
                "false_positive": false_positive,
                "true_negative": true_negative,
                "false_negative": false_negative,
            },
        },
    }


def _action_names(metadata: LeRobotDatasetMetadata) -> tuple[str, ...]:
    names = metadata.features.get("action", {}).get("names")
    if names is None or len(names) != sharpa_policy.ACTION_DIM:
        return (
            "ee_target_x",
            "ee_target_y",
            "ee_target_z",
            *(f"ee_target_rot6d_{index}" for index in range(6)),
            *(f"hand_target_q_{index}" for index in range(22)),
            "skill_target",
        )
    return tuple(str(name) for name in names)


def _evaluate(
    args: Args,
    dataset: LeRobotDataset,
    selected_episodes: Sequence[int],
    policy: Any,
    norm_stats: dict[str, transforms.NormStats],
    *,
    action_horizon: int,
    action_dim: int,
    use_quantiles: bool,
) -> EvaluationRecords:
    ground_truth_chunks: list[np.ndarray] = []
    prediction_chunks: list[np.ndarray] = []
    normalized_ground_truth_chunks: list[np.ndarray] = []
    normalized_prediction_chunks: list[np.ndarray] = []
    episode_indices: list[np.ndarray] = []
    frame_indices: list[np.ndarray] = []
    global_frame_indices: list[np.ndarray] = []
    timestamps: list[np.ndarray] = []
    chunk_anchors: list[np.ndarray] = []
    chunk_offsets: list[np.ndarray] = []
    inference_times: list[float] = []
    inference_episode_indices: list[int] = []
    inference_chunk_anchors: list[int] = []

    episode_starts = _to_numpy(dataset.episode_data_index["from"]).astype(np.int64)
    episode_ends = _to_numpy(dataset.episode_data_index["to"]).astype(np.int64)
    planned_chunks = sum(
        len(_chunk_anchors(int(episode_ends[index] - episode_starts[index]), action_horizon))
        for index in selected_episodes
    )
    if args.max_chunks is not None:
        if args.max_chunks <= 0:
            raise ValueError(f"max_chunks must be positive, got {args.max_chunks}.")
        planned_chunks = min(planned_chunks, args.max_chunks)

    progress = tqdm.tqdm(total=planned_chunks, desc="Open-loop chunks", unit="chunk")
    processed_chunks = 0
    try:
        for episode_index in selected_episodes:
            episode_start = int(episode_starts[episode_index])
            episode_length = int(episode_ends[episode_index] - episode_start)
            for anchor in _chunk_anchors(episode_length, action_horizon):
                if args.max_chunks is not None and processed_chunks >= args.max_chunks:
                    break

                sample = dataset[episode_start + anchor]
                sample_episode_index = int(_to_numpy(sample["episode_index"]).item())
                sample_frame_index = int(_to_numpy(sample["frame_index"]).item())
                sample_global_index = int(_to_numpy(sample["index"]).item())
                sample_timestamp = float(_to_numpy(sample["timestamp"]).item())
                expected_global_index = episode_start + anchor
                if (
                    sample_episode_index != episode_index
                    or sample_frame_index != anchor
                    or sample_global_index != expected_global_index
                ):
                    raise ValueError(
                        f"Dataset index misalignment at global index {expected_global_index}: got "
                        f"episode={sample_episode_index}, frame={sample_frame_index}, index={sample_global_index}; "
                        f"expected episode={episode_index}, frame={anchor}, index={expected_global_index}."
                    )
                expected_timestamp = anchor / dataset.fps
                if not np.isclose(sample_timestamp, expected_timestamp, rtol=0.0, atol=1e-4):
                    raise ValueError(
                        f"Episode {episode_index}, anchor {anchor}: timestamp {sample_timestamp} does not match "
                        f"frame/fps={expected_timestamp}."
                    )

                state = _to_numpy(sample["observation.state"]).astype(np.float32, copy=False)
                ground_truth = _to_numpy(sample["action"]).astype(np.float32, copy=False)
                is_pad = _to_numpy(sample["action_is_pad"]).astype(bool, copy=False)
                if ground_truth.shape != (action_horizon, action_dim):
                    raise ValueError(
                        f"Episode {episode_index}, anchor {anchor}: expected action shape "
                        f"({action_horizon}, {action_dim}), got {ground_truth.shape}."
                    )
                if is_pad.shape != (action_horizon,):
                    raise ValueError(
                        f"Episode {episode_index}, anchor {anchor}: expected action_is_pad shape "
                        f"({action_horizon},), got {is_pad.shape}."
                    )
                expected_valid_count = min(action_horizon, episode_length - anchor)
                expected_is_pad = np.arange(action_horizon) >= expected_valid_count
                if not np.array_equal(is_pad, expected_is_pad):
                    raise ValueError(
                        f"Episode {episode_index}, anchor {anchor}: action_is_pad is not the expected "
                        f"{expected_valid_count}-valid-step prefix."
                    )
                valid = ~is_pad
                if not np.any(valid):
                    raise ValueError(f"Episode {episode_index}, anchor {anchor}: chunk contains no valid actions.")

                prompt = args.prompt if args.prompt is not None else sample["task"]
                observation = {
                    "observation/state": state,
                    "observation/image": _to_numpy(sample["observation.images.head"]),
                    "observation/wrist_image": _to_numpy(sample["observation.images.right_hand"]),
                    "prompt": prompt,
                }
                noise = _deterministic_noise(args.seed, episode_index, anchor, action_horizon, action_dim)
                inference_start = time.perf_counter()
                output = policy.infer(observation, noise=noise)
                inference_wall_ms = (time.perf_counter() - inference_start) * 1000.0
                prediction = _extract_prediction(output, action_horizon)

                normalized_ground_truth = _normalize_local_actions(
                    state, ground_truth, norm_stats, use_quantiles=use_quantiles
                )
                normalized_prediction = _normalize_local_actions(
                    state, prediction, norm_stats, use_quantiles=use_quantiles
                )

                valid_offsets = np.flatnonzero(valid).astype(np.int64)
                valid_count = valid_offsets.size
                ground_truth_chunks.append(ground_truth[valid])
                prediction_chunks.append(prediction[valid])
                normalized_ground_truth_chunks.append(normalized_ground_truth[valid])
                normalized_prediction_chunks.append(normalized_prediction[valid])
                episode_indices.append(np.full(valid_count, episode_index, dtype=np.int64))
                frame_indices.append(anchor + valid_offsets)
                global_frame_indices.append(episode_start + anchor + valid_offsets)
                timestamps.append(sample_timestamp + valid_offsets.astype(np.float64) / dataset.fps)
                chunk_anchors.append(np.full(valid_count, anchor, dtype=np.int64))
                chunk_offsets.append(valid_offsets)
                inference_times.append(inference_wall_ms)
                inference_episode_indices.append(episode_index)
                inference_chunk_anchors.append(anchor)

                processed_chunks += 1
                progress.update()
            if args.max_chunks is not None and processed_chunks >= args.max_chunks:
                break
    finally:
        progress.close()

    if not ground_truth_chunks:
        raise ValueError("The requested selection produced no evaluation chunks.")
    return EvaluationRecords(
        ground_truth=np.concatenate(ground_truth_chunks),
        prediction=np.concatenate(prediction_chunks),
        normalized_local_ground_truth=np.concatenate(normalized_ground_truth_chunks),
        normalized_local_prediction=np.concatenate(normalized_prediction_chunks),
        episode_index=np.concatenate(episode_indices),
        frame_index=np.concatenate(frame_indices),
        global_frame_index=np.concatenate(global_frame_indices),
        timestamp=np.concatenate(timestamps),
        chunk_anchor=np.concatenate(chunk_anchors),
        chunk_offset=np.concatenate(chunk_offsets),
        chunk_inference_wall_ms=np.asarray(inference_times, dtype=np.float64),
        inference_episode_index=np.asarray(inference_episode_indices, dtype=np.int64),
        inference_chunk_anchor=np.asarray(inference_chunk_anchors, dtype=np.int64),
    )


def _plot_group_limits(ground_truth: np.ndarray, prediction: np.ndarray) -> dict[str, tuple[float, float]]:
    """Return non-clipping, group-shared y-axis limits for a 32D action plot."""

    values = np.concatenate((ground_truth, prediction), axis=0)
    if values.ndim != 2 or values.shape[1] != sharpa_policy.ACTION_DIM or not np.all(np.isfinite(values)):
        raise ValueError(f"Plot inputs must be finite arrays with shape (N, {sharpa_policy.ACTION_DIM}).")

    limits = {}
    for name, indices in _GROUP_SLICES.items():
        group_values = values[:, indices]
        lower = float(np.min(group_values))
        upper = float(np.max(group_values))
        if required := _GROUP_REQUIRED_LIMITS.get(name):
            if lower >= required[0] and upper <= required[1]:
                limits[name] = required
                continue
            lower = min(lower, required[0])
            upper = max(upper, required[1])

        span = upper - lower
        margin = span * 0.05 if span > 1e-8 else max(abs(lower), abs(upper), 1.0) * 0.05
        limits[name] = (lower - margin, upper + margin)
    return limits


def _partition_evaluated_episodes(
    records: EvaluationRecords, episode_starts: np.ndarray, episode_ends: np.ndarray
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Separate fully covered episodes from episodes truncated by max_chunks."""

    complete: list[int] = []
    partial: list[int] = []
    for episode_index in (int(value) for value in np.unique(records.episode_index)):
        episode_length = int(episode_ends[episode_index] - episode_starts[episode_index])
        actual_frames = records.frame_index[records.episode_index == episode_index]
        if np.array_equal(actual_frames, np.arange(episode_length)):
            complete.append(episode_index)
        else:
            partial.append(episode_index)
    return tuple(complete), tuple(partial)


def _rpy_values_for_plot(ground_truth: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create continuous GT RPY curves and align predictions to their nearest 360-degree branch."""

    ground_truth_rpy = _rotation_6d_to_rpy_degrees(ground_truth[..., 3:9])
    prediction_rpy = _rotation_6d_to_rpy_degrees(prediction[..., 3:9])
    ground_truth_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(ground_truth_rpy), axis=0))
    prediction_aligned = ground_truth_unwrapped + _wrapped_angle_difference_degrees(ground_truth_rpy, prediction_rpy)
    return ground_truth_unwrapped, prediction_aligned


def _break_large_angle_plot_jumps(values: np.ndarray, *, threshold_degrees: float = 180.0) -> np.ndarray:
    """Insert NaNs after Euler-branch jumps so plots do not draw false vertical rotations."""

    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1:] != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected finite RPY values with shape (N, 3), got {values.shape}.")
    if threshold_degrees <= 0.0:
        raise ValueError(f"threshold_degrees must be positive, got {threshold_degrees}.")
    result = values.astype(np.result_type(values.dtype, np.float32), copy=True)
    jump_rows, jump_axes = np.nonzero(np.abs(np.diff(values, axis=0)) > threshold_degrees)
    result[jump_rows + 1, jump_axes] = np.nan
    return result


def _padded_limits(*values: np.ndarray, required: tuple[float, float] | None = None) -> tuple[float, float]:
    combined = np.concatenate([np.asarray(value).reshape(-1) for value in values])
    if combined.size == 0 or not np.all(np.isfinite(combined)):
        raise ValueError("Axis-limit inputs must contain finite values.")
    lower = float(np.min(combined))
    upper = float(np.max(combined))
    if required is not None:
        if lower >= required[0] and upper <= required[1]:
            return required
        lower = min(lower, required[0])
        upper = max(upper, required[1])
    span = upper - lower
    margin = span * 0.05 if span > 1e-8 else max(abs(lower), abs(upper), 1.0) * 0.05
    return lower - margin, upper + margin


def _continuous_episode_time(
    timestamp: np.ndarray, episode_index: np.ndarray, episodes: Sequence[int]
) -> tuple[np.ndarray, dict[int, float]]:
    """Concatenate episode-local timestamps without drawing a fake inter-episode transition."""

    timestamp = np.asarray(timestamp, dtype=np.float64)
    episode_index = np.asarray(episode_index)
    if timestamp.ndim != 1 or episode_index.shape != timestamp.shape or not np.all(np.isfinite(timestamp)):
        raise ValueError("timestamp and episode_index must be aligned finite 1D arrays.")
    episodes = tuple(int(value) for value in episodes)
    if not episodes or len(set(episodes)) != len(episodes):
        raise ValueError("episodes must contain at least one unique episode index.")

    positive_steps: list[np.ndarray] = []
    for current_episode in episodes:
        current_timestamp = timestamp[episode_index == current_episode]
        if current_timestamp.size == 0:
            raise ValueError(f"Episode {current_episode} has no samples in the plot arrays.")
        steps = np.diff(current_timestamp)
        if np.any(steps <= 0.0):
            raise ValueError(f"Episode {current_episode} timestamps must be strictly increasing.")
        if steps.size:
            positive_steps.append(steps)
    frame_period = float(np.median(np.concatenate(positive_steps))) if positive_steps else 1.0

    continuous_time = np.empty_like(timestamp)
    episode_start_times: dict[int, float] = {}
    cursor = 0.0
    for current_episode in episodes:
        mask = episode_index == current_episode
        local_timestamp = timestamp[mask] - timestamp[mask][0]
        episode_start_times[current_episode] = cursor
        continuous_time[mask] = cursor + local_timestamp
        cursor = float(continuous_time[mask][-1] + frame_period)
    return continuous_time, episode_start_times


def plot_combined_timeseries(
    output_path: pathlib.Path,
    episode_index: np.ndarray,
    frame_index: np.ndarray,
    timestamp: np.ndarray,
    chunk_anchor: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    action_names: Sequence[str],
    metrics: dict[str, Any],
    *,
    episodes: Sequence[int],
) -> None:
    """Draw XYZ, decoded RPY, hand joints, and skill for concatenated episodes."""

    from matplotlib import pyplot as plt
    from matplotlib import ticker as mticker

    episodes = tuple(int(value) for value in episodes)
    expected_shape = (ground_truth.shape[0], sharpa_policy.ACTION_DIM)
    if ground_truth.ndim != 2 or ground_truth.shape != expected_shape or prediction.shape != expected_shape:
        raise ValueError(f"Plot actions must have shape (N, {sharpa_policy.ACTION_DIM}).")
    one_dimensional = (episode_index, frame_index, timestamp, chunk_anchor)
    if any(np.asarray(value).shape != (ground_truth.shape[0],) for value in one_dimensional):
        raise ValueError("Plot indices and timestamps must be aligned with the action arrays.")
    if len(action_names) != sharpa_policy.ACTION_DIM:
        raise ValueError(f"Expected {sharpa_policy.ACTION_DIM} action names, got {len(action_names)}.")

    continuous_time, episode_start_times = _continuous_episode_time(timestamp, episode_index, episodes)
    ground_truth_rpy = np.empty((ground_truth.shape[0], 3), dtype=np.float32)
    ground_truth_rpy_lines = np.empty_like(ground_truth_rpy)
    prediction_rpy = np.empty_like(ground_truth_rpy)
    prediction_rpy_lines = np.empty_like(ground_truth_rpy)
    for current_episode in episodes:
        mask = episode_index == current_episode
        current_ground_truth_rpy, current_prediction_rpy = _rpy_values_for_plot(ground_truth[mask], prediction[mask])
        ground_truth_rpy[mask] = current_ground_truth_rpy
        ground_truth_rpy_lines[mask] = _break_large_angle_plot_jumps(current_ground_truth_rpy)
        prediction_rpy[mask] = current_prediction_rpy
        prediction_rpy_lines[mask] = _break_large_angle_plot_jumps(current_prediction_rpy)

    ground_truth_display = np.concatenate((ground_truth[:, :3], ground_truth_rpy_lines, ground_truth[:, 9:]), axis=-1)
    prediction_display_lines = np.concatenate((prediction[:, :3], prediction_rpy_lines, prediction[:, 9:]), axis=-1)
    display_names = (
        "arm x",
        "arm y",
        "arm z",
        "arm roll",
        "arm pitch",
        "arm yaw",
        *(f"hand q_{index}" for index in range(22)),
        "skill",
    )
    display_groups = ("xyz",) * 3 + ("rotation_rpy",) * 3 + ("hand",) * 22 + ("skill",)
    raw_group_limits = _plot_group_limits(ground_truth, prediction)
    group_limits = {
        "xyz": raw_group_limits["xyz"],
        "rotation_rpy": _padded_limits(ground_truth_rpy, prediction_rpy),
        "hand": raw_group_limits["hand"],
        "skill": raw_group_limits["skill"],
    }
    group_ticks = {}
    for group_name, limits in group_limits.items():
        ticks = mticker.MaxNLocator(nbins=5).tick_values(*limits)
        group_ticks[group_name] = ticks[(ticks >= limits[0]) & (ticks <= limits[1])]

    figure, axes = plt.subplots(len(display_names), 1, figsize=(18, 58), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    per_dimension_mse = metrics["per_dimension_raw_mse"]
    rpy_metrics = metrics["rotation_rpy_wrapped_error_degrees"]["axes"]
    metric_labels = [
        *(f"MSE={per_dimension_mse[action_names[index]]:.3e}" for index in range(3)),
        *(f"wrapped RMSE={rpy_metrics[name]['rmse']:.2f} deg" for name in _RPY_AXIS_NAMES),
        *(f"MSE={per_dimension_mse[action_names[index]]:.3e}" for index in range(9, 32)),
    ]

    chunk_boundaries = continuous_time[(chunk_anchor == frame_index) & (frame_index != 0)]
    for dimension, (axis, name, group_name, metric_label) in enumerate(
        zip(axes[: len(display_names)], display_names, display_groups, metric_labels, strict=True)
    ):
        for segment_index, current_episode in enumerate(episodes):
            mask = episode_index == current_episode
            label_ground_truth = "ground truth" if segment_index == 0 else None
            label_prediction = "prediction" if segment_index == 0 else None
            axis.plot(
                continuous_time[mask],
                ground_truth_display[mask, dimension],
                color="tab:blue",
                linewidth=1.2,
                label=label_ground_truth,
            )
            axis.plot(
                continuous_time[mask],
                prediction_display_lines[mask, dimension],
                color="tab:orange",
                linewidth=1.0,
                label=label_prediction,
            )
        for boundary in chunk_boundaries:
            axis.axvline(boundary, color="0.8", linewidth=0.45, alpha=0.55)
        for current_episode in episodes[1:]:
            axis.axvline(episode_start_times[current_episode], color="0.25", linewidth=1.0, linestyle="--")
        axis.set_ylim(group_limits[group_name])
        axis.set_yticks(group_ticks[group_name])
        axis.set_ylabel(_DISPLAY_GROUP_AXIS_LABELS[group_name], fontsize=7)
        axis.set_title(f"[{dimension:02d}] {name}\n{metric_label}", fontsize=9)
        axis.grid(alpha=0.2)

    axes[0].legend(loc="best", fontsize=8)
    for current_episode in episodes:
        axes[0].text(
            episode_start_times[current_episode],
            0.97,
            f"episode {current_episode}",
            transform=axes[0].get_xaxis_transform(),
            fontsize=8,
            ha="left",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "0.7", "alpha": 0.8, "pad": 1.5},
        )

    raw_mse = metrics["raw_absolute_mse"]["overall_32d"]
    normalized_mse = metrics["postprocessed_normalized_local_mse"]["overall_32d"]
    position_error = metrics["position_error_cm"]["mean"]
    rotation_error = metrics["rotation_geodesic_degrees"]["mean"]
    figure.suptitle(
        f"Sharpa PI0.5 chunk-wise open-loop — concatenated episodes {list(episodes)}\n"
        f"raw 32D MSE={raw_mse:.6e} | normalized-local MSE={normalized_mse:.6e} | "
        f"position mean={position_error:.2f} cm | SO(3) mean={rotation_error:.2f} deg\n"
        f"Display order: arm XYZ, decoded RPY, 22 hand joints, skill. {_RPY_CONVENTION}.\n"
        "Solid curves stop at episode boundaries; dashed lines mark the next episode. "
        "Large Euler-branch jumps are shown as gaps; use SO(3) error as the primary rotation metric.",
        fontsize=14,
    )
    figure.supxlabel("concatenated episode time (s)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _save_predictions(output_path: pathlib.Path, records: EvaluationRecords) -> None:
    ground_truth_rpy = _rotation_6d_to_rpy_degrees(records.ground_truth[..., 3:9])
    prediction_rpy = _rotation_6d_to_rpy_degrees(records.prediction[..., 3:9])
    np.savez_compressed(
        output_path,
        ground_truth=records.ground_truth,
        prediction=records.prediction,
        postprocessed_normalized_local_ground_truth=records.normalized_local_ground_truth,
        postprocessed_normalized_local_prediction=records.normalized_local_prediction,
        episode_index=records.episode_index,
        frame_index=records.frame_index,
        global_frame_index=records.global_frame_index,
        timestamp=records.timestamp,
        chunk_anchor=records.chunk_anchor,
        chunk_offset=records.chunk_offset,
        chunk_inference_wall_ms=records.chunk_inference_wall_ms,
        inference_episode_index=records.inference_episode_index,
        inference_chunk_anchor=records.inference_chunk_anchor,
        ground_truth_rpy_degrees=ground_truth_rpy,
        prediction_rpy_degrees=prediction_rpy,
        rpy_wrapped_error_degrees=_wrapped_angle_difference_degrees(ground_truth_rpy, prediction_rpy),
    )


def _inference_timing_metrics(wall_times_ms: np.ndarray) -> dict[str, float | int | None]:
    if wall_times_ms.ndim != 1 or wall_times_ms.size == 0 or not np.all(np.isfinite(wall_times_ms)):
        raise ValueError("Inference wall times must be a non-empty finite 1D array.")
    steady_state = wall_times_ms[1:]
    return {
        "num_calls": int(wall_times_ms.size),
        "first_call_compile_and_inference_ms": float(wall_times_ms[0]),
        "steady_state_num_calls": int(steady_state.size),
        "steady_state_mean_ms": None if steady_state.size == 0 else float(np.mean(steady_state)),
        "steady_state_median_ms": None if steady_state.size == 0 else float(np.median(steady_state)),
        "steady_state_p95_ms": None if steady_state.size == 0 else float(np.percentile(steady_state, 95)),
    }


def _episode_macro_mse(episode_metrics: dict[str, dict[str, Any]], metric_name: str) -> dict[str, float]:
    group_names = (*_GROUP_SLICES, "overall_32d")
    return {
        group_name: float(np.mean([metrics[metric_name][group_name] for metrics in episode_metrics.values()]))
        for group_name in group_names
    }


def _chunk_offset_mse(records: EvaluationRecords) -> dict[str, dict[str, Any]]:
    result = {}
    for offset in np.unique(records.chunk_offset):
        mask = records.chunk_offset == offset
        result[str(int(offset))] = {
            "num_frames": int(np.count_nonzero(mask)),
            "raw_absolute_mse": _group_mse(records.ground_truth[mask], records.prediction[mask]),
            "postprocessed_normalized_local_mse": _group_mse(
                records.normalized_local_ground_truth[mask], records.normalized_local_prediction[mask]
            ),
        }
    return result


def main(args: Args) -> None:
    if args.action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {args.action_horizon}.")
    if args.num_inference_steps <= 0:
        raise ValueError(f"num_inference_steps must be positive, got {args.num_inference_steps}.")
    if args.max_plot_episodes < 0:
        raise ValueError(f"max_plot_episodes must be non-negative, got {args.max_plot_episodes}.")
    if args.seed < 0:
        raise ValueError(f"seed must be non-negative, got {args.seed}.")
    if not 0.0 <= args.skill_threshold <= 1.0:
        raise ValueError(f"skill_threshold must be in [0, 1], got {args.skill_threshold}.")

    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not (checkpoint_dir / "params").is_dir():
        raise FileNotFoundError(
            f"Checkpoint must be the step/base root containing params/: {checkpoint_dir}. "
            "Do not pass the params/ directory itself."
        )
    if not (dataset_dir / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a local LeRobot dataset root: {dataset_dir}.")

    output_dir = _resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_config, data_config = _load_evaluation_config(args.config_name, dataset_dir, args.action_horizon)
    if (
        train_config.model.model_type is not model_lib.ModelType.PI05
        or not isinstance(train_config.data, training_config.LeRobotSharpaDataConfig)
        or train_config.model.action_dim != sharpa_policy.ACTION_DIM
    ):
        raise ValueError(
            "Sharpa evaluator requires a LeRobotSharpaDataConfig with a PI0.5 model and "
            f"action_dim={sharpa_policy.ACTION_DIM}; got config {args.config_name!r}."
        )
    norm_stats, norm_stats_dir = _load_norm_stats(checkpoint_dir, train_config, data_config, args.norm_stats_dir)

    metadata = LeRobotDatasetMetadata(str(dataset_dir), root=dataset_dir)
    selected_episodes = _select_episodes(args, metadata.total_episodes)
    action_horizon = train_config.model.action_horizon
    dataset = LeRobotDataset(
        str(dataset_dir),
        root=dataset_dir,
        delta_timestamps={"action": [index / metadata.fps for index in range(action_horizon)]},
        download_videos=False,
        video_backend=args.video_backend,
    )
    action_names = _action_names(metadata)

    if jax.device_count() != 1:
        logging.warning(
            "Evaluation sees %d JAX devices. PI0.5 inference replicates the model; set CUDA_VISIBLE_DEVICES to "
            "one idle GPU to avoid unnecessary memory use.",
            jax.device_count(),
        )
    logging.info("Loading policy from %s", checkpoint_dir)
    policy = policy_config.create_trained_policy(
        train_config,
        checkpoint_dir,
        norm_stats=norm_stats,
        sample_kwargs={"num_steps": args.num_inference_steps},
    )
    start_time = time.monotonic()
    records = _evaluate(
        args,
        dataset,
        selected_episodes,
        policy,
        norm_stats,
        action_horizon=action_horizon,
        action_dim=train_config.model.action_dim,
        use_quantiles=data_config.use_quantile_norm,
    )
    elapsed_seconds = time.monotonic() - start_time

    overall_metrics = compute_metrics(
        records.ground_truth,
        records.prediction,
        records.normalized_local_ground_truth,
        records.normalized_local_prediction,
        action_names,
        skill_threshold=args.skill_threshold,
    )
    episode_metrics: dict[str, dict[str, Any]] = {}
    evaluated_episodes = tuple(int(value) for value in np.unique(records.episode_index))
    for episode_index in evaluated_episodes:
        mask = records.episode_index == episode_index
        episode_metrics[str(episode_index)] = compute_metrics(
            records.ground_truth[mask],
            records.prediction[mask],
            records.normalized_local_ground_truth[mask],
            records.normalized_local_prediction[mask],
            action_names,
            skill_threshold=args.skill_threshold,
        )
    episode_starts = _to_numpy(dataset.episode_data_index["from"]).astype(np.int64)
    episode_ends = _to_numpy(dataset.episode_data_index["to"]).astype(np.int64)
    complete_episodes, partial_episodes = _partition_evaluated_episodes(records, episode_starts, episode_ends)
    not_evaluated_episodes = tuple(index for index in selected_episodes if index not in evaluated_episodes)
    plotted_episodes = complete_episodes[: args.max_plot_episodes]
    plotted_mask = np.isin(records.episode_index, plotted_episodes)
    plotted_metrics = None
    if plotted_episodes:
        plotted_metrics = compute_metrics(
            records.ground_truth[plotted_mask],
            records.prediction[plotted_mask],
            records.normalized_local_ground_truth[plotted_mask],
            records.normalized_local_prediction[plotted_mask],
            action_names,
            skill_threshold=args.skill_threshold,
        )
    episode_macro_mean = {
        "raw_absolute_mse": _episode_macro_mse(episode_metrics, "raw_absolute_mse"),
        "postprocessed_normalized_local_mse": _episode_macro_mse(episode_metrics, "postprocessed_normalized_local_mse"),
    }

    metrics = {
        "evaluation": {
            "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
            "checkpoint_dir": str(checkpoint_dir),
            "dataset_dir": str(dataset_dir),
            "norm_stats_dir": str(norm_stats_dir),
            "norm_stats_sha256": _sha256(norm_stats_dir / "norm_stats.json"),
            "config_name": args.config_name,
            "selected_episodes": list(selected_episodes),
            "evaluated_episodes": list(evaluated_episodes),
            "fully_evaluated_episodes": list(complete_episodes),
            "partially_evaluated_episodes": list(partial_episodes),
            "not_evaluated_episodes": list(not_evaluated_episodes),
            "plotted_episodes": list(plotted_episodes),
            "plot_file": "open_loop_timeseries.png" if plotted_episodes else None,
            "action_horizon": action_horizon,
            "chunk_stride": action_horizon,
            "num_chunks": int(records.chunk_inference_wall_ms.size),
            "num_inference_steps": args.num_inference_steps,
            "noise_seed": args.seed,
            "max_chunks": args.max_chunks,
            "elapsed_seconds": elapsed_seconds,
            "inference_wall_time": _inference_timing_metrics(records.chunk_inference_wall_ms),
            "overall_aggregation": "frame_weighted_micro_average_over_all_valid_action_scalars",
            "semantics": (
                "Teacher-forced chunk-wise open-loop: recorded observation at frames 0,H,2H,...; "
                "H predicted actions compared with action[t:t+H]; episode-tail padding excluded."
            ),
            "data_split_warning": (
                "This is train-set open-loop fit MSE if these episodes participated in fine-tuning; "
                "use held-out episodes for validation/generalization MSE."
            ),
            "raw_mse_warning": (
                "Raw absolute 32D MSE mixes position, Rot6D, hand-joint, and skill units. "
                "Use grouped metrics and postprocessed_normalized_local_mse for interpretation."
            ),
            "normalized_mse_warning": (
                "The normalized-local metric is computed after policy output postprocessing, including Rot6D "
                "projection and skill clipping. It is not the model's raw flow-matching training loss."
            ),
        },
        "overall": overall_metrics,
        "plotted_subset": plotted_metrics,
        "episode_macro_mean": episode_macro_mean,
        "mse_by_chunk_offset": _chunk_offset_mse(records),
        "episodes": episode_metrics,
    }

    for stale_pattern in (
        "episode_*_timeseries.png",
        "episode_*_rotation_rpy.png",
        "combined_timeseries.png",
        "open_loop_timeseries.png",
    ):
        for stale_plot in output_dir.glob(stale_pattern):
            stale_plot.unlink()
    _save_predictions(output_dir / "predictions.npz", records)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    if plotted_episodes:
        plot_combined_timeseries(
            output_dir / "open_loop_timeseries.png",
            records.episode_index[plotted_mask],
            records.frame_index[plotted_mask],
            records.timestamp[plotted_mask],
            records.chunk_anchor[plotted_mask],
            records.ground_truth[plotted_mask],
            records.prediction[plotted_mask],
            action_names,
            plotted_metrics,
            episodes=plotted_episodes,
        )
    if args.max_plot_episodes and not plotted_episodes:
        logging.info(
            "No complete episode was evaluated, so no time-series plot was generated. "
            "Remove --max-chunks or increase it to cover a full episode."
        )

    print(f"Evaluation artifacts: {output_dir}")
    print(f"Fully evaluated episodes: {list(complete_episodes)}; plotted episodes: {list(plotted_episodes)}")
    print(f"Raw absolute 32D MSE: {overall_metrics['raw_absolute_mse']['overall_32d']:.6e}")
    print(
        "Postprocessed normalized-local 32D MSE: "
        f"{overall_metrics['postprocessed_normalized_local_mse']['overall_32d']:.6e}"
    )
    print(f"Position mean error: {overall_metrics['position_error_cm']['mean']:.3f} cm")
    print(f"Rotation mean geodesic error: {overall_metrics['rotation_geodesic_degrees']['mean']:.3f} deg")
    rpy_axes = overall_metrics["rotation_rpy_wrapped_error_degrees"]["axes"]
    print(
        "Rotation wrapped RPY RMSE: "
        + ", ".join(f"{name}={rpy_axes[name]['rmse']:.3f} deg" for name in _RPY_AXIS_NAMES)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
