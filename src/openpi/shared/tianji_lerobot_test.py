import json
import struct
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi.models.pi0_config import Pi0Config
from openpi.shared import tianji_lerobot as lr
from openpi.training.config import DataConfig
from openpi.training.data_loader import create_torch_dataset
from openpi.training.tianji_lerobot_dataset import TianjiLeRobotDataset


@pytest.fixture
def collection(tmp_path):
    root = tmp_path / "handover_pipette"
    date = root / "20261022"
    lr.write_json(root / "dataset.json", {"format": "lerobot_v3", "datasets": [{"path": "20261022"}]})
    success = {"signature": "fixture", "episodes": 2, "frames": 12}
    lr.write_json(date / "_SUCCESS.json", success)
    lr.write_json(date / "train_episodes.json", {"training_episode_indices": [1]})
    features, columns = {}, {}
    for side_index, side in enumerate(lr.SIDES):
        for key, value in [
            (f"observation.state.{side}_arm_ee_pose", [1 + side_index, 2, 3, 0, 0, 2**-0.5, 2**-0.5]),
            (f"action.{side}_wrist_pose", [10 + side_index, 20, 30, 0, 0, 0, 1]),
            (f"action.{side}_arm_pose", [90 + side_index, 80, 70, 0, 0, 0, 1]),
            (f"observation.state.{side}_hand_joint_pos", (np.arange(22) / 100 + side_index).tolist()),
            (f"action.{side}_hand_joint_pos", (np.arange(22) / 100 + side_index + 0.5).tolist()),
            (f"observation.state.{side}_arm_joint_pos", [0.1 + side_index] * 7),
        ]:
            features[key] = {"dtype": "float32", "shape": [len(value)]}
            columns[key] = pa.array([value] * 12, type=pa.list_(pa.float32(), len(value)))
    for i, key in enumerate(lr.F6_KEYS):
        features[key] = {"dtype": "float32", "shape": [6]}
        columns[key] = pa.array([[i] * 6] * 12, type=pa.list_(pa.float32(), 6))
    videos = (*lr.RGB_KEYS.values(), *lr.DEFORM_KEYS)
    rows = []
    for index in range(2):
        row = {
            "episode_index": index,
            "length": 6,
            "dataset_from_index": index * 6,
            "dataset_to_index": (index + 1) * 6,
        }
        for key in videos:
            for suffix, value in {
                "chunk_index": 0,
                "file_index": 0,
                "from_timestamp": index * 6 / 30,
                "to_timestamp": (index + 1) * 6 / 30,
            }.items():
                row[f"videos/{key}/{suffix}"] = value
        rows.append(row)
    (date / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), date / "data/chunk-000/file-000.parquet")
    (date / "meta/episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), date / "meta/episodes/chunk-000/file-000.parquet")
    for i, key in enumerate(videos):
        features[key] = {"dtype": "video", "shape": [16, 16, 3]}
        path = date / "videos" / key / "chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True)
        frames = np.stack([np.full((16, 16, 3), 20 + i * 5 + f * 2, dtype=np.uint8) for f in range(12)])
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "16x16",
                "-r",
                "30",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "0",
                "-threads",
                "1",
                str(path),
            ],
            input=frames.tobytes(),
            check=True,
        )
    lr.write_json(
        date / "meta/info.json",
        {
            "codebase_version": "v3.0",
            "fps": 30,
            "features": features,
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        },
    )
    lr.write_json(date / "conversion_report.json", {"feature_mapping": {}})
    lr.write_json(
        date / "_conversion/reports/batch-000000.json",
        {
            "episodes": [
                {
                    "episode_index": i,
                    "source_grid_start_ns": 1_000_000_000 + i * 10_000_000_000,
                    "length": 6,
                    "task": "Pass the pipette",
                    "diagnostics": {},
                }
                for i in range(2)
            ]
        },
    )
    lr.write_json(
        date / "temporal_quality.json",
        {
            "schema_id": lr.SCHEMA_ID,
            "source_success": success,
            "episodes": {
                "1": {"frames": 6, "invalid_by_feature": {lr.STATE_KEYS[0]: [[2, 3]], lr.ACTION_KEYS[0]: [[4, 5]]}}
            },
        },
    )
    return root


def test_reader_applies_episode_selection_and_distinguishes_state_from_teleop_targets(collection):
    episodes = lr.load_episodes(collection)
    assert len(episodes) == 1
    episode = episodes[0]
    assert episode.index == 1
    np.testing.assert_allclose(episode.states[0, :9], [1, 2, 3, 0, 1, 0, -1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(episode.actions[0, :9], [10, 20, 30, 1, 0, 0, 0, 1, 0])
    assert episode.joints.shape == (6, 58)
    assert episode.force.shape == (6, 10, 6)
    np.testing.assert_array_equal(episode.force[0, :, 0], np.arange(10))
    assert episode.states[0, 9] == 0
    assert episode.states[0, 40] == 1


def test_shared_video_offsets_and_camera_identity(collection):
    episode = lr.load_episodes(collection)[0]
    # Selected episode starts six frames into the shared video, rather than at frame zero.
    image = episode.rgb("head", 0)
    assert image.shape == (16, 16, 3)
    assert 30 <= float(image.mean()) <= 34
    right = episode.rgb("right_wrist", 0)
    assert float(right.mean()) > float(image.mean()) + 6
    assert episode.deform(0).shape == (10, 16, 16)


def test_action_windows_do_not_cross_invalid_targets_but_do_not_require_future_observations(collection):
    episode = lr.load_episodes(collection)[0]
    observation, action = episode.valid(lr.STATE_KEYS), episode.valid(lr.ACTION_KEYS)
    anchors = lr.valid_windows(action, 2)
    anchors = anchors[observation[anchors]]
    assert anchors.tolist() == [0, 1]
    assert observation[2] == np.False_
    assert action[4] == np.False_


def test_export_update_requires_refreshing_temporal_quality(collection):
    path = collection / "20261022/_SUCCESS.json"
    value = json.loads(path.read_text())
    value["signature"] = "updated_export"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="need refreshing"):
        lr.load_episodes(collection)


def test_selection_changes_normalization_identity(collection):
    before = lr.collection_identity(collection)
    lr.write_json(collection / "20261022/train_episodes.json", {"training_episode_indices": []})
    assert lr.collection_identity(collection) != before


def test_openpi_windows_keep_future_labels_when_only_future_observation_is_bad(collection):
    dataset = TianjiLeRobotDataset(collection, 2, decode_images=False)
    assert dataset.samples == [(0, 0), (0, 1)]
    sample = dataset[1]
    np.testing.assert_allclose(sample["actions"], dataset.episodes[0].actions[1:3])
    assert sample["observation/state"].shape == (62,)


def test_training_rejects_normalization_from_another_window_profile(collection, tmp_path):
    profile = tmp_path / "profile.json"
    lr.write_json(
        profile, {"data_schema_id": lr.SCHEMA_ID, "dataset_identity": lr.collection_identity(collection), "action_horizon": 2, "rgb_views": ["head"]}
    )
    config = DataConfig(
        lerobot_collection_path=str(collection),
        lerobot_rgb_views=("head",),
        lerobot_norm_profile_path=str(profile),
        norm_stats={},
    )
    assert len(create_torch_dataset(config, 2, Pi0Config())) == 2
    with pytest.raises(ValueError, match="horizon/RGB"):
        create_torch_dataset(config, 3, Pi0Config())


def test_arm_target_quality_cannot_be_reused_for_wrist_targets(collection):
    path = collection / "20261022/temporal_quality.json"
    quality = lr.read_json(path)
    quality["schema_id"] = "tianji_sharpa_lerobot_teleop_v1"
    lr.write_json(path, quality)
    with pytest.raises(ValueError, match="wrist-target temporal quality"):
        lr.load_episodes(collection)


@pytest.mark.parametrize("flattened", [False, True])
@pytest.mark.parametrize("native_frame", [False, True])
def test_raw_timing_uses_current_stream_ids_for_the_same_recording(tmp_path, flattened, native_frame):
    source = tmp_path / "raw/episode_000001"
    reported = source / "old_revision" if flattened else source
    stream = source / "native_streams"
    stream.mkdir(parents=True)
    lr.write_json(source / "episode_meta.json", {"start_unix_ns": 123})
    lr.write_json(stream / "manifest.json", {"/wrist": {"id": "current_id"}})
    root = tmp_path / "export"
    lr.write_json(
        root / "_conversion/source_metadata/000000.json",
        {
            "episode_meta.json": {"start_unix_ns": 123},
            "native_streams/manifest.json": {"/wrist": {"id": "outdated_id"}},
        },
    )
    value = {"host_unix_ns": 456}
    if native_frame:
        value["data"] = {"frame": {"ts": 1_790_000_000.25}}
    packet = json.dumps(value).encode()
    (stream / "current_id.bin").write_bytes(struct.pack("<4sI", b"RXN1", len(packet)) + packet)
    (stream / "current_id.idx").write_bytes(np.asarray([[456, 0, 8 + len(packet)]], dtype="<u8").tobytes())
    times = lr.raw_source_times(root, 0, {"source": str(reported)}, "/wrist")
    assert times.shape == (1,)
    expected = 1_790_000_000_250_000_000 if native_frame else 456
    assert abs(int(times[0]) - expected) <= 256  # Unix seconds arrive as an SDK float.
    lr.write_json(source / "episode_meta.json", {"start_unix_ns": 124})
    with pytest.raises(ValueError, match="different recording"):
        lr.raw_source_times(root, 0, {"source": str(reported)}, "/wrist")


def test_prepare_quality_recovers_gaps_from_wrist_diagnostics(collection, monkeypatch):
    root = collection / "20261022"
    path = root / "_conversion/reports/batch-000000.json"
    report = lr.read_json(path)
    entry = report["episodes"][1]
    entry["diagnostics"] = {key: {"stale_frames": 0} for key in lr.QUALITY_KEYS}
    entry["diagnostics"]["action.left_wrist_pose"]["stale_frames"] = 6
    lr.write_json(path, report)
    lr.write_json(
        root / "conversion_report.json",
        {
            "config": {"max_age_ms": 100, "alignment": "nearest"},
            "feature_mapping": {"action.left_wrist_pose": ["/teleop/left_wrist/pose_cmd"]},
        },
    )

    def source_times(root, index, report, topic):
        assert index == 1
        assert topic == "/teleop/left_wrist/pose_cmd"
        return np.asarray([entry["source_grid_start_ns"] - 1_000_000_000])

    monkeypatch.setattr(lr, "raw_source_times", source_times)
    lr.prepare_quality(collection)
    quality = lr.read_json(root / "temporal_quality.json")
    assert quality["schema_id"] == lr.SCHEMA_ID
    assert quality["episodes"]["1"]["invalid_by_feature"] == {"action.left_wrist_pose": [[0, 6]]}


def test_old_arm_normalization_is_rejected_even_if_episode_selection_matches(collection):
    profile_path = collection / "lerobot_profile.json"
    profile = {
        "data_schema_id": "tianji_sharpa_lerobot_teleop_v1",
        "dataset_identity": lr.collection_identity(collection),
        "action_horizon": 2,
        "rgb_views": ["head", "left_wrist", "right_wrist"],
    }
    lr.write_json(profile_path, profile)
    config = DataConfig(
        lerobot_collection_path=str(collection),
        lerobot_norm_profile_path=str(profile_path),
        lerobot_decode_images=False,
        norm_stats={},
    )
    model = Pi0Config(pi05=True, action_dim=62, action_horizon=2)
    with pytest.raises(ValueError, match="wrist-target label profile"):
        create_torch_dataset(config, 2, model)
    profile["data_schema_id"] = lr.SCHEMA_ID
    lr.write_json(profile_path, profile)
    assert len(create_torch_dataset(config, 2, model)) == 2
