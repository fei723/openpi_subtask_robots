"""Disabled views, crop-once behavior and portable inference camera contracts."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from config import Inputs, build
from dataset import SharpaDataset
from openpi import transforms
from prepare import CAMERAS, FIELDS, prepare
from visual_preprocessing import transform_images
from workbench_export import dataset_contract

POLICY = {
    "version": 1,
    "camera_masks": {"head_color": True, "left_wrist_color": False, "right_wrist_color": True},
    "camera_crops": {
        "right_wrist_color": {"source_shape": [720, 1280, 3], "xywh": [0, 160, 500, 500]}
    },
    "placeholder_shape": [224, 224, 3],
    "model_image_size": [224, 224],
}


def test_raw_and_pre_cropped_have_identical_model_inputs():
    right = np.random.default_rng(5).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    head = np.ones((720, 1280, 3), dtype=np.uint8)
    data = {"images": {"head_color": head, "right_wrist_color": right}, "state": np.zeros(58)}
    raw = Inputs(POLICY)(data)
    cropped = Inputs(POLICY)(
        {**data, "images": {**data["images"], "right_wrist_color": right[160:660, :500]}}
    )
    assert not raw["image_mask"]["left_wrist_0_rgb"]
    assert raw["image_mask"]["right_wrist_0_rgb"]
    assert not raw["image"]["left_wrist_0_rgb"].any()
    assert raw["image"]["base_0_rgb"] is head
    np.testing.assert_array_equal(raw["image"]["right_wrist_0_rgb"], right[160:660, :500])
    resize = transforms.ResizeImages(224, 224)
    a, b = resize(raw), resize(cropped)
    for key in a["image"]:
        np.testing.assert_array_equal(a["image"][key], b["image"][key])


def test_disabled_left_cannot_influence_input():
    images = {camera: np.ones((500, 500, 3), np.uint8) for camera in CAMERAS}
    result, masks = transform_images(images, POLICY)
    assert not result["left_wrist_color"].any() and not masks["left_wrist_color"]


def test_legacy_three_camera_input_is_unchanged():
    images = {camera: np.full((224, 224, 3), i, np.uint8) for i, camera in enumerate(CAMERAS)}
    result = Inputs()({"images": images, "state": np.zeros(58)})
    assert all(result["image_mask"].values())
    for name, camera in zip(result["image"], CAMERAS, strict=True):
        assert result["image"][name] is images[camera]


def test_resize_before_roi_is_rejected():
    with pytest.raises(ValueError, match="crop before resizing"):
        transform_images(
            {
                "head_color": np.zeros((224, 224, 3), np.uint8),
                "right_wrist_color": np.zeros((224, 224, 3), np.uint8),
            },
            POLICY,
        )


def test_checkpoint_loading_does_not_require_training_dataset(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "training_manifest.json").write_text(
        json.dumps({"dataset": {"visual_preprocessing": POLICY}})
    )
    settings = {
        "dataset": str(tmp_path / "deleted_dataset"),
        "pretrained": str(tmp_path / "base"),
        "output": str(tmp_path / "out"),
        "batch_size": 32,
        "steps": 20,
        "save_freq": 10,
    }
    config = build(settings, checkpoint=checkpoint)
    assert config.data.visual_preprocessing == POLICY
    assert config.policy_metadata["visual_preprocessing"] == POLICY


def test_disabled_camera_staleness_does_not_remove_actions_or_decode_left(tmp_path, monkeypatch):
    root = tmp_path / "source"
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    n = 4
    columns = {
        f"{prefix}.{field}": [[0.1] * width] * n
        for prefix in ["observation.state", "action"]
        for field, width in FIELDS
    }
    columns.update(
        timestamp=np.arange(n) / 30,
        episode_index=np.zeros(n, np.int64),
        task_index=np.zeros(n, np.int64),
        frame_index=np.arange(n),
        index=np.arange(n),
    )
    pq.write_table(pa.table(columns), root / "data/chunk-000/file-000.parquet")
    row = {"episode_index": 0, "length": n, "dataset_from_index": 0, "dataset_to_index": n}
    for camera in CAMERAS:
        key = "observation.images." + camera
        for field, value in [("chunk_index", 0), ("file_index", 0), ("from_timestamp", 0.0)]:
            row[f"videos/{key}/{field}"] = value
        video = root / f"videos/{key}/chunk-000/file-000.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"decoder is mocked")
    pq.write_table(pa.Table.from_pylist([row]), root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(
        pa.Table.from_pylist([{"task_index": 0, "task": "attach tip"}]), root / "meta/tasks.parquet"
    )
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 30,
                "total_frames": n,
                "total_episodes": 1,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "visual_preprocessing": POLICY,
            }
        )
    )
    quality = {str(root): {"0": {"observation.images.left_wrist_color": [[0, n]]}}}
    cache = tmp_path / "prepared"
    prepare([root], cache, quality=quality)
    assert np.load(cache / "anchors.npy").tolist() == [0, 1, 2, 3]
    assert dataset_contract(cache)["visual_preprocessing"] == POLICY
    calls = []

    def decode(path, *args, **kwargs):
        calls.append(str(path))
        assert "left_wrist" not in str(path)
        return np.zeros((1, 3, 500, 500), np.float32)

    monkeypatch.setattr("lerobot.common.datasets.video_utils.decode_video_frames", decode)
    sample = SharpaDataset(cache)[0]
    assert len(calls) == 2 and not sample["images"]["left_wrist_color"].any()
    assert sample["action_valid"].sum() == n
