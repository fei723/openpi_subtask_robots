"""Task4 materialized images and raw robot inputs must reach identical model views."""

import copy
import json

import numpy as np
import pytest

from config import Inputs, build
from openpi import transforms
from serve_washcrop import WashCropPolicy
from visual_preprocessing import raw_cameras

POLICY = {
    "version": 2,
    "camera_masks": {"head_color": True, "left_wrist_color": True, "right_wrist_color": True},
    "camera_sources": {"left_wrist_color": "right_wrist_color"},
    "camera_crops": {
        "left_wrist_color": {"source_shape": [720, 1280, 3], "xywh": [0, 160, 500, 500]}
    },
    "model_image_size": [224, 224],
}
TASK = "Aspirate sample liquid and dispense it into the extraction tray"


def raw_images():
    generator = np.random.default_rng(41)
    return {
        "head_color": generator.integers(0, 256, (720, 1280, 3), dtype=np.uint8),
        "right_wrist_color": generator.integers(0, 256, (720, 1280, 3), dtype=np.uint8),
    }


def test_materialized_and_raw_camera_inputs_match_after_resize():
    images = raw_images()
    data = {"images": images, "state": np.zeros(58)}
    raw = Inputs(POLICY)(data)
    prepared = Inputs(POLICY)(
        {
            **data,
            "images": {
                **images,
                "left_wrist_color": images["right_wrist_color"][160:660, :500].copy(),
            },
        }
    )
    assert raw_cameras(POLICY) == ("head_color", "right_wrist_color")
    assert all(raw["image_mask"].values())
    assert raw["image"]["right_wrist_0_rgb"] is images["right_wrist_color"]
    np.testing.assert_array_equal(
        raw["image"]["left_wrist_0_rgb"], images["right_wrist_color"][160:660, :500]
    )
    resize = transforms.ResizeImages(224, 224)
    a, b = resize(raw), resize(prepared)
    for key in a["image"]:
        np.testing.assert_array_equal(a["image"][key], b["image"][key])


def test_physical_left_is_ignored_but_materialized_left_is_used():
    images = raw_images()
    before = Inputs(POLICY)({"images": images, "state": np.zeros(58)})
    images["left_wrist_color"] = np.zeros((720, 1280, 3), np.uint8)
    after = Inputs(POLICY)({"images": images, "state": np.zeros(58)})
    np.testing.assert_array_equal(
        before["image"]["left_wrist_0_rgb"], after["image"]["left_wrist_0_rgb"]
    )
    images["left_wrist_color"] = np.full((500, 500, 3), 17, np.uint8)
    materialized = Inputs(POLICY)({"images": images, "state": np.zeros(58)})
    np.testing.assert_array_equal(materialized["image"]["left_wrist_0_rgb"], 17)


def test_alias_rejects_resizing_the_source_before_the_crop():
    images = raw_images()
    images["right_wrist_color"] = np.zeros((224, 224, 3), np.uint8)
    with pytest.raises(ValueError, match="crop before resizing"):
        Inputs(POLICY)({"images": images, "state": np.zeros(58)})


def test_checkpoint_preserves_alias_without_the_training_dataset(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "training_manifest.json").write_text(
        json.dumps({"dataset": {"visual_preprocessing": POLICY, "tasks": [TASK]}})
    )
    config = build(
        {
            "dataset": str(tmp_path / "absent"),
            "pretrained": str(tmp_path / "base"),
            "output": str(tmp_path / "out"),
            "batch_size": 64,
            "steps": 20,
            "save_freq": 5,
        },
        checkpoint=checkpoint,
    )
    assert config.data.visual_preprocessing == POLICY
    assert config.policy_metadata["visual_preprocessing"] == POLICY


def test_server_uses_two_physical_views_and_task4_prompt():
    class Policy:
        def infer(self, data):
            self.data = data
            self.model_inputs = Inputs(POLICY)(data)
            return {"actions": np.zeros((50, 58), np.float32)}

    policy = Policy()
    manifest = {
        "model": {"action_horizon": 50, "action_dim": 58, "train_time_rtc_max_delay": 10},
        "dataset": {"visual_preprocessing": copy.deepcopy(POLICY), "fps": 30, "tasks": [TASK]},
    }
    server = WashCropPolicy(policy, manifest)
    output = server.infer({"images": raw_images(), "state": np.zeros(58)})
    assert output["actions"].shape == (50, 58)
    assert policy.data["prompt"] == TASK
    assert policy.data["prefix_length"] == 0
    assert all(policy.model_inputs["image_mask"].values())
    assert server.metadata["rgb_views"] == ["head_color", "right_wrist_color"]
    assert server.metadata["visual_preprocessing"]["camera_sources"] == POLICY["camera_sources"]
