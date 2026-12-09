"""Tianji LeRobot v3: measured state, teleoperation targets and original video shards.

This module has no model dependencies. Numeric data are shared by date, videos
are decoded lazily, and temporal quality masks never modify the source export.
"""

from collections import OrderedDict
import json
import os
from pathlib import Path
import struct

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_ID = "tianji_sharpa_lerobot_wrist_v1"
ACTION_SEMANTICS = "absolute_world_teleop_wrist_pose_absolute_teleop_hand_joints"
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
RGB_KEYS = {
    "head": "observation.images.head_color",
    "left_wrist": "observation.images.left_wrist_color",
    "right_wrist": "observation.images.right_wrist_color",
}
DEFORM_KEYS = tuple(f"observation.images.tactile_{s}_{f}_deform" for s in SIDES for f in FINGERS)
F6_KEYS = tuple(f"observation.state.tactile_{s}_{f}_force6d" for s in SIDES for f in FINGERS)
STATE_KEYS = tuple(
    k for s in SIDES for k in (f"observation.state.{s}_arm_ee_pose", f"observation.state.{s}_hand_joint_pos")
)
ARM_KEYS = tuple(f"observation.state.{s}_arm_joint_pos" for s in SIDES)
ACTION_KEYS = tuple(k for s in SIDES for k in (f"action.{s}_wrist_pose", f"action.{s}_hand_joint_pos"))
QUALITY_KEYS = (*STATE_KEYS, *ARM_KEYS, *ACTION_KEYS, *RGB_KEYS.values(), *F6_KEYS, *DEFORM_KEYS)
_VIDEOS = OrderedDict()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def pose9(poses):
    poses = np.asarray(poses, dtype=np.float64)
    q = poses[:, 3:7].copy()
    norm = np.linalg.norm(q, axis=1)
    valid = np.isfinite(poses).all(axis=1) & (norm > 1e-8)
    q[~valid] = [0, 0, 0, 1]
    q /= np.linalg.norm(q, axis=1)[:, None]
    x, y, z, w = q.T
    rotation = np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y + z * w),
            2 * (x * z - y * w),
            2 * (x * y - z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z + x * w),
        ),
        axis=1,
    )
    return np.concatenate((poses[:, :3], rotation), axis=1).astype(np.float32), valid


def valid_windows(valid, horizon):
    if horizon < 1:
        raise ValueError("Action horizon must be positive")
    prefix = np.r_[0, np.cumsum(~np.asarray(valid, dtype=bool))]
    return np.flatnonzero(prefix[horizon:] - prefix[:-horizon] == 0)


def ranges(mask):
    padded = np.r_[False, mask, False].astype(np.int8)
    return np.flatnonzero(np.diff(padded)).reshape(-1, 2).tolist()


def conversion_reports(root):
    reports = {}
    for path in sorted((Path(root) / "_conversion/reports").glob("*.json")):
        for entry in read_json(path)["episodes"]:
            reports[int(entry["episode_index"])] = entry
    return reports


def collection_entries(collection):
    path = Path(collection)
    if path.is_dir():
        path /= "dataset.json"
    config = read_json(path)
    if config.get("format") != "lerobot_v3" or "datasets" not in config:
        raise ValueError("Expected a Tianji LeRobot task dataset.json, not an MCAP manifest")
    return [((path.parent / item["path"]).resolve(), item) for item in config["datasets"]]


def collection_batches(collection):
    return [root for root, _ in collection_entries(collection)]


def _is_washed_batch(root):
    root = Path(root)
    success_path = root / "_SUCCESS.json"
    if not success_path.is_file():
        return False
    return "cleaning_version" in read_json(success_path) and not (root / "conversion_report.json").is_file()


def collection_identity(collection):
    """Reuse the producer's release metadata and the exact training/temporal selection."""
    items = []
    for root, item in collection_entries(collection):
        episodes = item.get("episodes")
        if _is_washed_batch(root):
            entry = {
                "root": str(root),
                "source_success": read_json(root / "_SUCCESS.json"),
                "washed": True,
            }
            if episodes is not None:
                entry["episodes"] = list(episodes)
            if item.get("frame_ranges") is not None:
                entry["frame_ranges"] = item["frame_ranges"]
            items.append(entry)
        else:
            items.append(
                {
                    "root": str(root),
                    "source_success": read_json(root / "_SUCCESS.json"),
                    "episode_indices": read_json(root / "train_episodes.json")["training_episode_indices"],
                    "temporal_quality": read_json(root / "temporal_quality.json"),
                }
            )
    return items


def raw_source_times(root, episode_index, report, topic):
    """Read only RXN1 metadata/CDR headers; image and tactile pixel arrays are skipped."""
    metadata = read_json(Path(root) / f"_conversion/source_metadata/{episode_index:06d}.json")
    source = Path("/mnt/data1") / report["source"].removeprefix("oss://ai-dev-data-system1/")
    # Older reports include a revision subdirectory; RAW recordings are now flattened.
    if not (source / "episode_meta.json").is_file():
        source = source.parent
    current = read_json(source / "episode_meta.json")
    if current["start_unix_ns"] != metadata["episode_meta.json"]["start_unix_ns"]:
        raise ValueError(f"RAW source is a different recording: {source}")
    stem = read_json(source / "native_streams/manifest.json")[topic]["id"]
    index = np.frombuffer((source / f"native_streams/{stem}.idx").read_bytes(), dtype="<u8").reshape(-1, 3)
    times = []
    with (source / f"native_streams/{stem}.bin").open("rb") as stream:
        for callback_ns, offset, _ in index:
            stream.seek(int(offset))
            magic, length = struct.unpack("<4sI", stream.read(8))
            if magic != b"RXN1":
                raise ValueError("Expected the recorded RXN1 packet format")
            packet = json.loads(stream.read(length))
            if packet.get("__ros_cdr__"):
                stream.seek(int(offset) + 8 + length + packet["cdr"]["offset"])
                header = stream.read(12)
                sec, nano = struct.unpack(("<" if header[1] & 1 else ">") + "iI", header[4:12])
                stamp = sec * 1_000_000_000 + nano
                times.append(stamp if stamp > 0 else int(callback_ns))
            else:
                # The export uses SDK frame time for tactile pixels; host time is the callback.
                frame_time = packet.get("data", {}).get("frame", {}).get("ts", 0)
                times.append(int(frame_time * 1e9) if frame_time > 1e9 else int(packet["host_unix_ns"]))
    return np.sort(np.asarray(times, dtype=np.int64))


def prepare_quality(collection):
    """Recover exact invalid frame ranges only for streams whose export diagnostics flag gaps."""
    results = []
    for root in collection_batches(collection):
        success = read_json(root / "_SUCCESS.json")
        selection = read_json(root / "train_episodes.json")
        report = read_json(root / "conversion_report.json")
        if report["config"]["max_age_ms"] != 100 or report["config"]["alignment"] != "nearest":
            raise ValueError("This profile expects the source's 30Hz nearest/100ms export")
        reports = conversion_reports(root)
        episodes = {}
        for index in selection["training_episode_indices"]:
            entry = reports[index]
            grid = entry["source_grid_start_ns"] + np.rint(np.arange(entry["length"]) * 1e9 / 30).astype(np.int64)
            invalid = {}
            for key in QUALITY_KEYS:
                diagnostic = entry["diagnostics"][key]
                if not diagnostic["stale_frames"]:
                    continue
                topic = report["feature_mapping"][key][0]
                times = raw_source_times(root, index, entry, topic)
                j = np.searchsorted(times, grid)
                before, after = np.clip(j - 1, 0, len(times) - 1), np.clip(j, 0, len(times) - 1)
                age = np.minimum(np.abs(times[before] - grid), np.abs(times[after] - grid))
                bad = age > 100_000_000
                if int(bad.sum()) != diagnostic["stale_frames"]:
                    raise ValueError(f"Source clocks do not reproduce export diagnostics: {root}/{index}/{key}")
                invalid[key] = ranges(bad)
            episodes[str(index)] = {"frames": entry["length"], "invalid_by_feature": invalid}
        quality = {
            "schema_id": SCHEMA_ID,
            "source_success": success,
            "max_alignment_error_ms": 100,
            "episodes": episodes,
            "policy": "invalidate nearest-sample distance >100ms; retain original frame indices",
        }
        write_json(root / "temporal_quality.json", quality)
        results.append(
            {
                "root": str(root),
                "episodes": len(episodes),
                "flagged": sum(bool(e["invalid_by_feature"]) for e in episodes.values()),
            }
        )
    return results


def video_frame(path, seconds):
    path = str(path)
    key = (os.getpid(), path)
    if key not in _VIDEOS:
        capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not capture.isOpened():
            raise ValueError(f"Cannot open LeRobot video: {path}")
        _VIDEOS[key] = capture
        if len(_VIDEOS) > 64:
            _, old = _VIDEOS.popitem(last=False)
            old.release()
    capture = _VIDEOS[key]
    _VIDEOS.move_to_end(key)
    target = round(seconds * 30)
    if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != target:
        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"No video frame at {seconds:.6f}s in {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class LeRobotBatch:
    def __init__(self, root, *, selected_episodes=None, frame_ranges=None):
        self.root = Path(root)
        self.frame_ranges = frame_ranges or {}
        self.info = read_json(self.root / "meta/info.json")
        if self.info["codebase_version"] != "v3.0" or self.info["fps"] != 30:
            raise ValueError("Expected the Tianji 30Hz LeRobot v3 export")
        self.is_washed = _is_washed_batch(self.root)
        if self.is_washed:
            self.quality = None
            self.reports = {}
            self.mapping = {}
            tasks_path = self.root / "meta/tasks.parquet"
            self.default_tasks = (
                pq.read_table(tasks_path)["task"].to_pylist() if tasks_path.is_file() else []
            )
        else:
            quality_path = self.root / "temporal_quality.json"
            if not quality_path.is_file():
                raise ValueError(f"Prepare temporal quality masks before training: {self.root}")
            self.quality = read_json(quality_path)
            if self.quality.get("schema_id") != SCHEMA_ID:
                raise ValueError(f"Prepare wrist-target temporal quality masks before training: {self.root}")
            if self.quality["source_success"] != read_json(self.root / "_SUCCESS.json"):
                raise ValueError(f"Temporal quality masks need refreshing: {self.root}")
            selection = read_json(self.root / "train_episodes.json")
            self.selected = selection["training_episode_indices"]
            self.reports = conversion_reports(self.root)
            self.mapping = read_json(self.root / "conversion_report.json")["feature_mapping"]
            self.default_tasks = []
        columns = [*STATE_KEYS, *ARM_KEYS, *ACTION_KEYS, *F6_KEYS]
        table = pa.concat_tables(
            [pq.read_table(p, columns=columns) for p in sorted((self.root / "data").rglob("*.parquet"))]
        )
        values = {
            k: table[k]
            .combine_chunks()
            .values.to_numpy(zero_copy_only=False)
            .reshape(-1, self.info["features"][k]["shape"][0])
            for k in columns
        }
        states, actions, joints, state_valid, action_valid = [], [], [], [], []
        for side in SIDES:
            state, valid = pose9(values[f"observation.state.{side}_arm_ee_pose"])
            action, target_valid = pose9(values[f"action.{side}_wrist_pose"])
            states.extend((state, values[f"observation.state.{side}_hand_joint_pos"]))
            actions.extend((action, values[f"action.{side}_hand_joint_pos"]))
            joints.extend(
                (values[f"observation.state.{side}_arm_joint_pos"], values[f"observation.state.{side}_hand_joint_pos"])
            )
            state_valid.append(valid)
            action_valid.append(target_valid)
        self.states = np.concatenate(states, axis=1).astype(np.float32)
        self.actions = np.concatenate(actions, axis=1).astype(np.float32)
        self.joints = np.concatenate(joints, axis=1).astype(np.float32)
        self.force = np.stack([values[k] for k in F6_KEYS], axis=1).astype(np.float32)
        self.state_valid = np.logical_and.reduce(state_valid) & np.isfinite(self.states).all(axis=1)
        self.action_valid = np.logical_and.reduce(action_valid) & np.isfinite(self.actions).all(axis=1)
        video_columns = [
            f"videos/{k}/{suffix}"
            for k, v in self.info["features"].items()
            if v["dtype"] == "video"
            for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        ]
        extra_columns = ["tasks"] if self.is_washed else []
        columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index", *extra_columns, *video_columns]
        metadata = pa.concat_tables(
            [pq.read_table(p, columns=columns) for p in sorted((self.root / "meta/episodes").rglob("*.parquet"))]
        )
        self.rows = {r["episode_index"]: r for r in metadata.to_pylist()}
        unknown = [k for k in self.frame_ranges if int(k) not in self.rows]
        if unknown:
            raise ValueError(f"frame_ranges reference unknown episodes in {self.root}: {unknown[:5]}")
        if self.is_washed:
            if selected_episodes is not None:
                missing = [i for i in selected_episodes if i not in self.rows]
                if missing:
                    raise ValueError(f"Selected episodes missing from {self.root}: {missing[:5]}")
                self.selected = sorted(int(i) for i in selected_episodes)
            else:
                self.selected = sorted(self.rows)

    def episodes(self):
        return [LeRobotEpisode(self, i) for i in self.selected]


class LeRobotEpisode:
    def __init__(self, batch, index):
        self.batch, self.index = batch, index
        self.row = batch.rows[index]
        start, end = self.row["dataset_from_index"], self.row["dataset_to_index"]
        self.states, self.actions = batch.states[start:end], batch.actions[start:end]
        self.joints, self.force = batch.joints[start:end], batch.force[start:end]
        self.state_valid, self.action_valid = batch.state_valid[start:end], batch.action_valid[start:end]
        self.frame_mask = None
        ranges = batch.frame_ranges.get(str(index))
        if ranges is not None:
            self.frame_mask = np.zeros(len(self.states), dtype=bool)
            for lo, hi in ranges:
                self.frame_mask[max(0, int(lo)) : min(len(self.states), int(hi) + 1)] = True
        if batch.is_washed:
            self.report = None
            tasks = self.row.get("tasks") or batch.default_tasks
            self.task = tasks[0] if isinstance(tasks, list) and tasks else str(tasks or "")
            self.times = np.rint(np.arange(len(self.states)) * 1e9 / 30).astype(np.int64)
        else:
            self.report = batch.reports[index]
            self.task = self.report["task"]
            self.times = self.report["source_grid_start_ns"] + np.rint(np.arange(len(self.states)) * 1e9 / 30).astype(
                np.int64
            )
        self.episode_id = f"{batch.root.name}/episode_{index:06d}"
        self.split = "train"

    def valid(self, features):
        valid = np.ones(len(self.states), dtype=bool)
        if self.frame_mask is not None:
            valid &= self.frame_mask
        if not self.batch.is_washed:
            invalid = self.batch.quality["episodes"][str(self.index)]["invalid_by_feature"]
            for feature in features:
                for start, end in invalid.get(feature, []):
                    valid[start:end] = False
        if any(k in STATE_KEYS for k in features):
            valid &= self.state_valid
        if any(k in ACTION_KEYS for k in features):
            valid &= self.action_valid
        return valid

    def image(self, key, index):
        row, info = self.row, self.batch.info
        path = self.batch.root / info["video_path"].format(
            video_key=key, chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"]
        )
        return video_frame(path, row[f"videos/{key}/from_timestamp"] + index / 30)

    def rgb(self, view, index):
        return self.image(RGB_KEYS[view], index)

    def deform(self, index):
        return np.stack([self.image(key, index)[..., 0] for key in DEFORM_KEYS])


def load_episodes(collection):
    episodes = []
    for root, item in collection_entries(collection):
        batch = LeRobotBatch(
            root, selected_episodes=item.get("episodes"), frame_ranges=item.get("frame_ranges")
        )
        for episode in batch.episodes():
            if item.get("task"):
                episode.task = item["task"]
            episodes.append(episode)
    return episodes
