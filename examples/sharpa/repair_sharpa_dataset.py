"""将 Sharpa 的 LeRobot 导出数据修复为可供 OpenPI 训练的数据集。

原始导出把 Rot6D 保存成旋转矩阵的前两行。Sharpa policy 使用前两列。原始数据还
包含遥操作开始时的对齐区间。这个区间内机械臂观测不动。原始目标位姿会在回到 home
位姿前发生变化。

本工具不会原地修改源数据。它先在临时目录构建并完整校验新数据集。全部通过后才将
临时目录原子重命名为指定输出目录。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import datetime
import json
from pathlib import Path
import subprocess
from typing import Any
import uuid

import av
import datasets
import imageio_ffmpeg
from lerobot.common.datasets.compute_stats import get_feature_stats
from lerobot.common.datasets.compute_stats import sample_indices
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.datasets.utils import get_hf_features_from_features
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro

from openpi.policies import sharpa_policy

STATE_KEY = "observation.state"
ACTION_KEY = "action"
VIDEO_KEYS = ("observation.images.head", "observation.images.right_hand")
EXPECTED_DIM = 32
ROTATION_SLICE = slice(3, 9)
SKILL_INDEX = 31
_ROTATION_TOLERANCE = 1e-5
EXPECTED_SOURCE_EPISODES = 120
EXPECTED_SOURCE_FRAMES = 63_265
EXPECTED_SOURCE_VIDEOS = 480
EXPECTED_REMOVED_FRAMES = 5_060
EXPECTED_OUTPUT_FRAMES = 58_205
EXPECTED_EP0_START_FRAME = 98
EXPECTED_EP0_FIRST_RETAINED_ROTATION = np.array(
    [0.031528361, 0.008151060, -0.99946964, 0.99950260, -0.000972644, 0.031521469],
    dtype=np.float32,
)


def _validate_source_paths(source: Path, output: Path) -> None:
    """Fail before any API can create or download files inside the source tree."""

    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {source}")
    required = (
        source / "meta/info.json",
        source / "meta/episodes.jsonl",
        source / "meta/tasks.jsonl",
        source / "meta/episodes_stats.jsonl",
        source / "data",
        source / "videos",
    )
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Source dataset is incomplete; missing: {missing}")
    if (source / "meta/repair_manifest.json").exists():
        raise ValueError("Source already has a repair manifest; refusing to repair an already repaired dataset.")
    if output.is_relative_to(source):
        raise ValueError("Output must not be located inside the source dataset directory.")


def _validate_source_identity(source: Path, metadata: LeRobotDatasetMetadata) -> None:
    """Confirm that this source-specific repair is being run on the audited export."""

    expected_counts = {
        "episodes": (metadata.total_episodes, EXPECTED_SOURCE_EPISODES),
        "frames": (metadata.total_frames, EXPECTED_SOURCE_FRAMES),
        "videos": (metadata.info.get("total_videos"), EXPECTED_SOURCE_VIDEOS),
    }
    mismatches = {name: values for name, values in expected_counts.items() if values[0] != values[1]}
    if mismatches:
        raise ValueError(f"Source dataset identity check failed: {mismatches}")

    first_path = source / metadata.get_data_file_path(0)
    first_table = pq.read_table(first_path, columns=[STATE_KEY])
    first_state = _read_vector_column(first_table, STATE_KEY)
    start_frame = initial_alignment_end(first_state)
    if start_frame != EXPECTED_EP0_START_FRAME:
        raise ValueError(f"Unexpected episode-0 crop point: {start_frame} != {EXPECTED_EP0_START_FRAME}.")
    np.testing.assert_allclose(
        first_state[start_frame, ROTATION_SLICE],
        EXPECTED_EP0_FIRST_RETAINED_ROTATION,
        rtol=0.0,
        atol=2e-7,
    )


@dataclasses.dataclass(frozen=True)
class EpisodeRepair:
    episode_index: int
    source_length: int
    start_frame: int
    output_length: int


def initial_alignment_end(state: np.ndarray) -> int:
    """Return the first frame whose arm pose differs from frame zero.

    The returned frame is retained.  Every earlier frame is removed.
    """

    state = np.asarray(state)
    if state.ndim != 2 or state.shape[1] != EXPECTED_DIM:
        raise ValueError(f"Expected state shape (N, {EXPECTED_DIM}), got {state.shape}.")
    changed = np.any(state[:, :9] != state[0, :9], axis=1)
    changed_indices = np.flatnonzero(changed)
    if changed_indices.size == 0:
        raise ValueError("The arm state never changes during the episode.")
    return int(changed_indices[0])


def row_pair_to_column_pair(rotation_6d: np.ndarray) -> np.ndarray:
    """Convert first-two-rows Rot6D to the policy's first-two-columns convention."""

    rotation_6d = np.asarray(rotation_6d)
    if rotation_6d.shape[-1:] != (6,):
        raise ValueError(f"Expected Rot6D with last dimension 6, got {rotation_6d.shape}.")
    if not np.all(np.isfinite(rotation_6d)):
        raise ValueError("Rot6D contains NaN or Inf.")

    work = rotation_6d.astype(np.float64, copy=False)
    first_row = work[..., :3]
    second_row = work[..., 3:]
    first_norm = np.linalg.norm(first_row, axis=-1)
    second_norm = np.linalg.norm(second_row, axis=-1)
    row_dot = np.sum(first_row * second_row, axis=-1)
    if np.max(np.abs(first_norm - 1.0)) > _ROTATION_TOLERANCE:
        raise ValueError("The first stored rotation row is not unit length.")
    if np.max(np.abs(second_norm - 1.0)) > _ROTATION_TOLERANCE:
        raise ValueError("The second stored rotation row is not unit length.")
    if np.max(np.abs(row_dot)) > _ROTATION_TOLERANCE:
        raise ValueError("The stored rotation rows are not orthogonal.")

    third_row = np.cross(first_row, second_row)
    if np.any(np.linalg.norm(third_row, axis=-1) <= 1e-6):
        raise ValueError("The stored rotation rows are degenerate.")
    matrix = np.stack((first_row, second_row, third_row), axis=-2)
    if np.any(np.linalg.det(matrix) <= 0.0):
        raise ValueError("The reconstructed rotation has a non-positive determinant.")

    converted = sharpa_policy.matrix_to_rotation_6d(matrix).astype(np.float32)
    reconstructed = sharpa_policy.rotation_6d_to_matrix(converted)
    np.testing.assert_allclose(reconstructed, matrix, rtol=0.0, atol=2e-6)
    return converted


def repair_vector_sequence(values: np.ndarray) -> np.ndarray:
    """Repair one state or action sequence without changing non-rotation fields."""

    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != EXPECTED_DIM:
        raise ValueError(f"Expected vector sequence shape (N, {EXPECTED_DIM}), got {values.shape}.")
    if values.dtype != np.float32:
        raise TypeError(f"Expected float32 vectors, got {values.dtype}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Vector sequence contains NaN or Inf.")
    skills = values[:, SKILL_INDEX]
    if not np.all((skills == 0.0) | (skills == 1.0)):
        raise ValueError("Skill labels must be binary 0/1.")

    repaired = values.copy()
    repaired[:, ROTATION_SLICE] = row_pair_to_column_pair(values[:, ROTATION_SLICE])
    np.testing.assert_array_equal(repaired[:, :3], values[:, :3])
    np.testing.assert_array_equal(repaired[:, 9:], values[:, 9:])
    return repaired


def _read_vector_column(table: Any, key: str) -> np.ndarray:
    values = np.asarray(table[key].to_pylist(), dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected a two-dimensional column for {key}, got {values.shape}.")
    return values


def _write_episode_parquet(
    source_path: Path,
    output_path: Path,
    *,
    episode_index: int,
    global_offset: int,
    fps: int,
) -> tuple[EpisodeRepair, dict[str, np.ndarray]]:
    table = pq.read_table(source_path)
    state = _read_vector_column(table, STATE_KEY)
    action = _read_vector_column(table, ACTION_KEY)
    if state.shape != action.shape:
        raise ValueError(f"State/action shape mismatch in episode {episode_index}: {state.shape} != {action.shape}.")

    start_frame = initial_alignment_end(state)
    source_length = len(state)
    state = repair_vector_sequence(state[start_frame:])
    action = repair_vector_sequence(action[start_frame:])
    output_length = len(state)
    frame_index = np.arange(output_length, dtype=np.int64)
    episode_data = {
        STATE_KEY: state,
        ACTION_KEY: action,
        "timestamp": (frame_index.astype(np.float64) / fps).astype(np.float32),
        "frame_index": frame_index,
        "episode_index": np.full(output_length, episode_index, dtype=np.int64),
        "index": np.arange(global_offset, global_offset + output_length, dtype=np.int64),
        "task_index": np.zeros(output_length, dtype=np.int64),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features = get_hf_features_from_features(_target_features_without_defaults())
    features.update(get_hf_features_from_features(_default_features()))
    hf_dataset = datasets.Dataset.from_dict(episode_data, features=features, split="train")
    hf_dataset.to_parquet(output_path)
    return EpisodeRepair(episode_index, source_length, start_frame, output_length), episode_data


def _target_features_without_defaults() -> dict[str, dict[str, Any]]:
    state_names = [
        "right_arm_ee_pos_x",
        "right_arm_ee_pos_y",
        "right_arm_ee_pos_z",
        *(f"right_arm_ee_rot6d_{index}" for index in range(6)),
        *(f"right_hand_q_{index}" for index in range(22)),
        "skill_active",
    ]
    action_names = [
        "right_arm_ee_target_pos_x",
        "right_arm_ee_target_pos_y",
        "right_arm_ee_target_pos_z",
        *(f"right_arm_ee_target_rot6d_{index}" for index in range(6)),
        *(f"right_hand_target_q_{index}" for index in range(22)),
        "skill_target",
    ]
    return {
        STATE_KEY: {"dtype": "float32", "shape": (EXPECTED_DIM,), "names": state_names},
        ACTION_KEY: {"dtype": "float32", "shape": (EXPECTED_DIM,), "names": action_names},
    }


def _default_features() -> dict[str, dict[str, Any]]:
    return {
        "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
        "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
        "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
        "index": {"dtype": "int64", "shape": (1,), "names": None},
        "task_index": {"dtype": "int64", "shape": (1,), "names": None},
    }


def _target_features(source_meta: LeRobotDatasetMetadata) -> dict[str, dict[str, Any]]:
    features = _target_features_without_defaults()
    for key in VIDEO_KEYS:
        if key not in source_meta.features:
            raise KeyError(f"Missing required video feature {key}.")
        source_feature = source_meta.features[key]
        features[key] = {
            "dtype": "video",
            "shape": tuple(source_feature["shape"]),
            "names": list(source_feature["names"]),
            "info": dict(source_feature["info"]),
        }
    return features


def _trim_video(
    ffmpeg_path: str,
    source_path: Path,
    output_path: Path,
    *,
    start_frame: int,
    output_length: int,
    fps: int,
    preset: str,
    crf: int,
) -> None:
    if start_frame < 0:
        raise ValueError(f"Video start frame must be non-negative, got {start_frame}.")
    if output_length <= 0:
        raise ValueError(f"Video output length must be positive, got {output_length}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    end_frame = start_frame + output_length
    command = [
        ffmpeg_path,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=N/({fps}*TB)",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-fps_mode",
        "cfr",
        "-video_track_timescale",
        str(fps * 512),
        "-movflags",
        "+faststart",
        "-threads",
        "1",
        str(output_path),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed for {source_path}: {result.stderr.strip()}")


def _video_stats_and_validate(path: Path, *, expected_frames: int, fps: int, shape: tuple[int, int, int]) -> dict:
    sampled = set(sample_indices(expected_frames))
    selected_count = len(sampled)
    channel_min = np.full(3, np.inf, dtype=np.float64)
    channel_max = np.full(3, -np.inf, dtype=np.float64)
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sum_squares = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    pts: list[int] = []

    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 0:
            raise ValueError(f"Expected one video stream and no audio in {path}.")
        stream = container.streams.video[0]
        expected_height, expected_width, _ = shape
        if (stream.height, stream.width) != (expected_height, expected_width):
            raise ValueError(
                f"Unexpected video shape for {path}: {(stream.height, stream.width)} != "
                f"{(expected_height, expected_width)}."
            )
        if stream.codec_context.name != "h264":
            raise ValueError(f"Expected H.264 video in {path}, got {stream.codec_context.name}.")
        if stream.codec_context.format.name != "yuv420p":
            raise ValueError(f"Expected yuv420p video in {path}, got {stream.codec_context.format.name}.")
        if float(stream.average_rate) != float(fps):
            raise ValueError(f"Expected {fps} FPS in {path}, got {stream.average_rate}.")

        decoded_frames = 0
        for frame_index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError(f"Missing PTS in {path} at frame {frame_index}.")
            pts.append(int(frame.pts))
            if frame_index in sampled:
                image = frame.to_ndarray(format="rgb24").astype(np.float64) / 255.0
                flattened = image.reshape(-1, 3)
                channel_min = np.minimum(channel_min, np.min(flattened, axis=0))
                channel_max = np.maximum(channel_max, np.max(flattened, axis=0))
                channel_sum += np.sum(flattened, axis=0)
                channel_sum_squares += np.sum(flattened**2, axis=0)
                pixel_count += len(flattened)
            decoded_frames += 1

    if decoded_frames != expected_frames:
        raise ValueError(f"Video frame mismatch for {path}: {decoded_frames} != {expected_frames}.")
    if not pts or pts[0] != 0:
        raise ValueError(f"Video PTS must start at zero for {path}.")
    expected_step = 512
    if len(pts) > 1 and not np.all(np.diff(pts) == expected_step):
        raise ValueError(f"Video PTS is not uniformly spaced in {path}.")
    if pts[-1] != (expected_frames - 1) * expected_step:
        raise ValueError(f"Unexpected final PTS in {path}: {pts[-1]}.")
    if pixel_count == 0:
        raise ValueError(f"No video samples were collected from {path}.")

    mean = channel_sum / pixel_count
    variance = np.maximum(channel_sum_squares / pixel_count - mean**2, 0.0)

    def image_stat(values: np.ndarray) -> np.ndarray:
        return values.reshape(3, 1, 1)

    return {
        "min": image_stat(channel_min),
        "max": image_stat(channel_max),
        "mean": image_stat(mean),
        "std": image_stat(np.sqrt(variance)),
        "count": np.array([selected_count]),
    }


def _numeric_episode_stats(episode_data: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    stats = {}
    for key, values in episode_data.items():
        stats[key] = get_feature_stats(values, axis=0, keepdims=values.ndim == 1)
    return stats


def _validate_reloaded_metadata(
    metadata: LeRobotDatasetMetadata,
    *,
    expected_frames: int,
    expected_videos: int,
) -> None:
    """Validate the metadata that will be published with the repaired dataset."""

    if metadata.total_frames != expected_frames:
        raise ValueError(f"Reloaded frame count mismatch: {metadata.total_frames} != {expected_frames}.")
    actual_videos = metadata.info.get("total_videos")
    if actual_videos != expected_videos:
        raise ValueError(f"Reloaded video count mismatch: {actual_videos} != {expected_videos}.")
    if any("tactile" in key for key in metadata.features):
        raise ValueError("Tactile features unexpectedly remain in the output dataset.")


def _rotation_step_angles(rotation_6d: np.ndarray) -> np.ndarray:
    matrices = sharpa_policy.rotation_6d_to_matrix(np.asarray(rotation_6d, dtype=np.float32)).astype(np.float64)
    relative = np.einsum("...ji,...jk->...ik", matrices[:-1], matrices[1:])
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(cosine)


def _terminal_static_suffix_length(state: np.ndarray) -> int:
    unchanged = np.all(state[1:, :9] == state[:-1, :9], axis=1)
    trailing_intervals = 0
    for value in unchanged[::-1]:
        if not value:
            break
        trailing_intervals += 1
    return 1 + trailing_intervals


def _validate_repaired_parquets(
    source: Path,
    staging: Path,
    source_meta: LeRobotDatasetMetadata,
    target_meta: LeRobotDatasetMetadata,
    repairs: list[EpisodeRepair],
) -> None:
    """Re-read every serialized episode and enforce the audited numeric contract."""

    expected_columns = {
        STATE_KEY,
        ACTION_KEY,
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    parquet_paths = list(staging.glob("data/**/*.parquet"))
    if len(parquet_paths) != len(repairs):
        raise ValueError(f"Unexpected Parquet file count: {len(parquet_paths)} != {len(repairs)}.")

    global_offset = 0
    xyz_events: list[tuple[int, int, float]] = []
    rotation_events: list[tuple[int, int, float]] = []
    terminal_suffix_lengths: list[int] = []
    for repair in repairs:
        output_path = staging / target_meta.get_data_file_path(repair.episode_index)
        table = pq.read_table(output_path)
        if set(table.column_names) != expected_columns:
            raise ValueError(f"Unexpected columns in episode {repair.episode_index}: {table.column_names}")
        if any(table[key].null_count for key in table.column_names):
            raise ValueError(f"Null value found in episode {repair.episode_index}.")
        for key in (STATE_KEY, ACTION_KEY):
            arrow_type = table.schema.field(key).type
            if (
                not pa.types.is_fixed_size_list(arrow_type)
                or arrow_type.list_size != EXPECTED_DIM
                or arrow_type.value_type != pa.float32()
            ):
                raise TypeError(f"Unexpected Arrow type for {key}: {arrow_type}.")
        expected_scalar_types = {
            "timestamp": pa.float32(),
            "frame_index": pa.int64(),
            "episode_index": pa.int64(),
            "index": pa.int64(),
            "task_index": pa.int64(),
        }
        for key, expected_type in expected_scalar_types.items():
            actual_type = table.schema.field(key).type
            if actual_type != expected_type:
                raise TypeError(f"Unexpected Arrow type for {key}: {actual_type} != {expected_type}.")

        state = _read_vector_column(table, STATE_KEY)
        action = _read_vector_column(table, ACTION_KEY)
        if state.shape != (repair.output_length, EXPECTED_DIM) or action.shape != state.shape:
            raise ValueError(f"Serialized vector shape mismatch in episode {repair.episode_index}.")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(action)):
            raise ValueError(f"NaN or Inf found in episode {repair.episode_index}.")
        if np.any(state[:, SKILL_INDEX] != 0.0) or np.any(action[:, SKILL_INDEX] != 0.0):
            raise ValueError(
                f"This audited dataset must contain only always-off skill labels (episode {repair.episode_index})."
            )

        source_path = source / source_meta.get_data_file_path(repair.episode_index)
        source_table = pq.read_table(source_path, columns=[STATE_KEY, ACTION_KEY])
        for key, repaired_values in ((STATE_KEY, state), (ACTION_KEY, action)):
            source_values = _read_vector_column(source_table, key)[repair.start_frame :]
            np.testing.assert_array_equal(repaired_values[:, :3], source_values[:, :3])
            np.testing.assert_array_equal(repaired_values[:, 9:], source_values[:, 9:])

            source_rows = source_values[:, ROTATION_SLICE].astype(np.float64)
            source_matrices = np.stack(
                (source_rows[:, :3], source_rows[:, 3:], np.cross(source_rows[:, :3], source_rows[:, 3:])),
                axis=-2,
            )
            repaired_matrices = sharpa_policy.rotation_6d_to_matrix(repaired_values[:, ROTATION_SLICE]).astype(
                np.float64
            )
            np.testing.assert_allclose(repaired_matrices, source_matrices, rtol=0.0, atol=2e-6)

            first_column = repaired_values[:, 3:6].astype(np.float64)
            second_column = repaired_values[:, 6:9].astype(np.float64)
            np.testing.assert_allclose(np.linalg.norm(first_column, axis=-1), 1.0, rtol=0.0, atol=2e-6)
            np.testing.assert_allclose(np.linalg.norm(second_column, axis=-1), 1.0, rtol=0.0, atol=2e-6)
            np.testing.assert_allclose(np.sum(first_column * second_column, axis=-1), 0.0, rtol=0.0, atol=2e-6)

        frame_index = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        episode_index = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        index = np.asarray(table["index"].to_pylist(), dtype=np.int64)
        task_index = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
        timestamp = np.asarray(table["timestamp"].to_pylist(), dtype=np.float32)
        np.testing.assert_array_equal(frame_index, np.arange(repair.output_length, dtype=np.int64))
        np.testing.assert_array_equal(
            episode_index,
            np.full(repair.output_length, repair.episode_index, dtype=np.int64),
        )
        np.testing.assert_array_equal(
            index,
            np.arange(global_offset, global_offset + repair.output_length, dtype=np.int64),
        )
        np.testing.assert_array_equal(task_index, np.zeros(repair.output_length, dtype=np.int64))
        np.testing.assert_array_equal(
            timestamp,
            (np.arange(repair.output_length, dtype=np.float64) / source_meta.fps).astype(np.float32),
        )

        xyz_steps = np.linalg.norm(np.diff(action[:, :3], axis=0), axis=1)
        xyz_events.extend(
            (repair.episode_index, int(frame + 1), float(xyz_steps[frame]))
            for frame in np.flatnonzero(xyz_steps > 0.05)
        )
        rotation_steps = _rotation_step_angles(action[:, ROTATION_SLICE])
        rotation_events.extend(
            (repair.episode_index, int(frame + 1), float(rotation_steps[frame]))
            for frame in np.flatnonzero(rotation_steps > np.deg2rad(10.0))
        )
        terminal_suffix_lengths.append(_terminal_static_suffix_length(state))
        global_offset += repair.output_length

    if global_offset != EXPECTED_OUTPUT_FRAMES:
        raise ValueError(f"Validated output frame count mismatch: {global_offset} != {EXPECTED_OUTPUT_FRAMES}.")
    if sum(repair.start_frame for repair in repairs) != EXPECTED_REMOVED_FRAMES:
        raise ValueError("Validated crop count does not match the audited dataset.")
    if len(xyz_events) != 1 or xyz_events[0][:2] != (94, 332):
        raise ValueError(f"Unexpected >5 cm action events: {xyz_events}")
    np.testing.assert_allclose(xyz_events[0][2], 0.054030646, rtol=0.0, atol=1e-8)
    if rotation_events:
        raise ValueError(f"Unexpected >10 degree action rotation events: {rotation_events}")
    if max(terminal_suffix_lengths) != 2 or sum(length - 1 for length in terminal_suffix_lengths) != 30:
        raise ValueError(f"Unexpected terminal static suffixes: {terminal_suffix_lengths}")


def _validate_lerobot_dataset(
    staging: Path,
    repo_id: str,
    repairs: list[EpisodeRepair],
    task: str,
) -> None:
    """Load the finished tree through LeRobot and decode representative RGB samples."""

    parquet_count = len(list(staging.glob("data/**/*.parquet")))
    video_count = len(list(staging.glob("videos/**/*.mp4")))
    if parquet_count != EXPECTED_SOURCE_EPISODES:
        raise ValueError(f"Unexpected published Parquet count: {parquet_count}.")
    if video_count != EXPECTED_SOURCE_EPISODES * len(VIDEO_KEYS):
        raise ValueError(f"Unexpected published video count: {video_count}.")

    dataset = LeRobotDataset(
        repo_id,
        root=staging,
        download_videos=False,
        video_backend="pyav",
    )
    if len(dataset) != EXPECTED_OUTPUT_FRAMES:
        raise ValueError(f"LeRobot loaded {len(dataset)} frames, expected {EXPECTED_OUTPUT_FRAMES}.")
    if sorted(dataset.meta.episodes_stats) != list(range(EXPECTED_SOURCE_EPISODES)):
        raise ValueError("LeRobot episode statistics indices are incomplete.")
    expected_stats_keys = set(dataset.meta.features)
    for episode_index, stats in dataset.meta.episodes_stats.items():
        if set(stats) != expected_stats_keys:
            raise ValueError(f"Episode {episode_index} statistics keys do not match metadata features.")

    offsets = np.cumsum([0, *(repair.output_length for repair in repairs)])
    representative_episodes = (0, len(repairs) // 2, len(repairs) - 1)
    for episode_index in representative_episodes:
        repair = repairs[episode_index]
        local_indices = (0, repair.output_length // 2, repair.output_length - 1)
        for local_index in local_indices:
            item = dataset[int(offsets[episode_index] + local_index)]
            if item["task"] != task:
                raise ValueError(f"Unexpected task string in episode {episode_index}.")
            if tuple(item[STATE_KEY].shape) != (EXPECTED_DIM,) or tuple(item[ACTION_KEY].shape) != (EXPECTED_DIM,):
                raise ValueError(f"Unexpected vector shape from LeRobot in episode {episode_index}.")
            for video_key in VIDEO_KEYS:
                height, width, channels = dataset.meta.features[video_key]["shape"]
                if tuple(item[video_key].shape) != (channels, height, width):
                    raise ValueError(f"Unexpected decoded shape for {video_key}: {tuple(item[video_key].shape)}.")


def _write_manifest(
    path: Path,
    *,
    source: Path,
    output: Path,
    task: str,
    repairs: list[EpisodeRepair],
) -> None:
    manifest = {
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "source": str(source),
        "output": str(output),
        "source_rot6d_convention": "first_two_rows",
        "target_rot6d_convention": "first_two_columns",
        "crop_rule": "drop frames before the first change in observation.state[:9]",
        "removed_features": [
            "observation.tactile_force",
            "observation.images.tactile_deform",
            "observation.images.tactile_raw",
        ],
        "skill_policy": "preserved source binary labels; this dataset contains only the always-off value 0",
        "task": task,
        "kept_reviewed_event": {
            "episode_index": 94,
            "source_frame": 363,
            "output_frame": 332,
            "position_step_m": 0.054030646,
            "reason": "target persists and measured state reaches it; not treated as an alignment reset",
        },
        "source_total_frames": sum(item.source_length for item in repairs),
        "removed_initial_frames": sum(item.start_frame for item in repairs),
        "output_total_frames": sum(item.output_length for item in repairs),
        "episodes": [dataclasses.asdict(item) for item in repairs],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main(
    source: Path,
    output: Path,
    task: str = "pick up the apple and place it in the bowl",
    *,
    allow_all_zero_skill: bool = False,
    expected_output_frames: int = EXPECTED_OUTPUT_FRAMES,
    video_workers: int = 4,
    stats_workers: int = 4,
    video_preset: str = "medium",
    video_crf: int = 18,
    ffmpeg_path: str | None = None,
) -> None:
    """Create and fully validate a repaired dataset at ``output``."""

    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    _validate_source_paths(source, output)
    if source == output:
        raise ValueError("Source and output directories must differ.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if video_workers <= 0 or stats_workers <= 0:
        raise ValueError("Worker counts must be positive.")

    staging = output.with_name(f".{output.name}.building-{uuid.uuid4().hex[:8]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    source_meta = LeRobotDatasetMetadata(str(source), root=source)
    _validate_source_identity(source, source_meta)
    if source_meta.info["codebase_version"] != CODEBASE_VERSION:
        raise ValueError(
            f"Expected source codebase version {CODEBASE_VERSION}, got {source_meta.info['codebase_version']}."
        )
    if sorted(source_meta.episodes) != list(range(source_meta.total_episodes)):
        raise ValueError("Source episode indices must be contiguous from zero.")

    skills = []
    for episode_index in range(source_meta.total_episodes):
        source_parquet = source / source_meta.get_data_file_path(episode_index)
        table = pq.read_table(source_parquet, columns=[STATE_KEY, ACTION_KEY])
        skills.append(_read_vector_column(table, STATE_KEY)[:, SKILL_INDEX])
        skills.append(_read_vector_column(table, ACTION_KEY)[:, SKILL_INDEX])
    all_skills = np.concatenate(skills)
    if not np.all((all_skills == 0.0) | (all_skills == 1.0)):
        raise ValueError("Source skill labels are not binary.")
    if np.all(all_skills == 0.0) and not allow_all_zero_skill:
        raise ValueError("All skill labels are zero; pass --allow-all-zero-skill to confirm always-off training.")

    target_meta = LeRobotDatasetMetadata.create(
        repo_id=output.name,
        root=staging,
        fps=source_meta.fps,
        robot_type=source_meta.robot_type,
        features=_target_features(source_meta),
        use_videos=True,
    )
    target_meta.add_task(task)
    datasets.disable_progress_bars()

    repairs: list[EpisodeRepair] = []
    episode_data_by_index: dict[int, dict[str, np.ndarray]] = {}
    global_offset = 0
    for episode_index in range(source_meta.total_episodes):
        source_parquet = source / source_meta.get_data_file_path(episode_index)
        output_parquet = staging / target_meta.get_data_file_path(episode_index)
        repair, episode_data = _write_episode_parquet(
            source_parquet,
            output_parquet,
            episode_index=episode_index,
            global_offset=global_offset,
            fps=source_meta.fps,
        )
        repairs.append(repair)
        episode_data_by_index[episode_index] = episode_data
        global_offset += repair.output_length

    if global_offset != expected_output_frames:
        raise ValueError(f"Unexpected output frame count: {global_offset} != {expected_output_frames}.")
    if sum(item.start_frame for item in repairs) != EXPECTED_REMOVED_FRAMES:
        raise ValueError("Unexpected number of cropped initial-alignment frames.")

    _validate_repaired_parquets(source, staging, source_meta, target_meta, repairs)

    ffmpeg_path = ffmpeg_path or imageio_ffmpeg.get_ffmpeg_exe()
    video_jobs = []
    for repair in repairs:
        for video_key in VIDEO_KEYS:
            source_video = source / source_meta.get_video_file_path(repair.episode_index, video_key)
            output_video = staging / target_meta.get_video_file_path(repair.episode_index, video_key)
            video_jobs.append(
                (
                    ffmpeg_path,
                    source_video,
                    output_video,
                    repair.start_frame,
                    repair.output_length,
                )
            )

    def run_video_job(job: tuple[str, Path, Path, int, int]) -> None:
        executable, source_video, output_video, start_frame, output_length = job
        _trim_video(
            executable,
            source_video,
            output_video,
            start_frame=start_frame,
            output_length=output_length,
            fps=source_meta.fps,
            preset=video_preset,
            crf=video_crf,
        )

    with ThreadPoolExecutor(max_workers=video_workers) as executor:
        list(executor.map(run_video_job, video_jobs))

    stats_jobs = []
    for repair in repairs:
        for video_key in VIDEO_KEYS:
            path = staging / target_meta.get_video_file_path(repair.episode_index, video_key)
            stats_jobs.append((repair.episode_index, video_key, path, repair.output_length))

    def run_stats_job(job: tuple[int, str, Path, int]) -> tuple[tuple[int, str], dict]:
        episode_index, video_key, path, output_length = job
        stats = _video_stats_and_validate(
            path,
            expected_frames=output_length,
            fps=source_meta.fps,
            shape=tuple(target_meta.features[video_key]["shape"]),
        )
        return (episode_index, video_key), stats

    with ThreadPoolExecutor(max_workers=stats_workers) as executor:
        video_stats = dict(executor.map(run_stats_job, stats_jobs))

    for repair in repairs:
        episode_stats = _numeric_episode_stats(episode_data_by_index[repair.episode_index])
        for video_key in VIDEO_KEYS:
            episode_stats[video_key] = video_stats[(repair.episode_index, video_key)]
        target_meta.save_episode(repair.episode_index, repair.output_length, [task], episode_stats)

    _write_manifest(staging / "meta/repair_manifest.json", source=source, output=output, task=task, repairs=repairs)
    reloaded_meta = LeRobotDatasetMetadata(output.name, root=staging)
    _validate_reloaded_metadata(
        reloaded_meta,
        expected_frames=global_offset,
        expected_videos=len(repairs) * len(VIDEO_KEYS),
    )
    _validate_lerobot_dataset(staging, output.name, repairs, task)

    staging.rename(output)
    print(f"Repaired dataset written to: {output}")
    print(f"Episodes: {len(repairs)}")
    print(f"Frames: {global_offset} (removed {sum(item.start_frame for item in repairs)})")


if __name__ == "__main__":
    tyro.cli(main)
