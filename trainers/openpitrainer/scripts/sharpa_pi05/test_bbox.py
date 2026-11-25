"""Regression checks for the annotation join, loss mask and RTC isolation."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bbox import CAMERA, HEAD_CAMERA, LEFT_CROP_CAMERA, LOC_BINS, TASK4_OBJECTS, load_bbox_targets
from model import bbox_metrics, isolate_bbox_attention
from openpi.models.pi0 import make_attn_mask


def test_joins_source_episode_and_frame_without_dropping_unlabeled_actions(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({
        "sources": ["/data/demo-crop"], "frames": 5,
        "episodes": [{"source_episode": 7, "start": 0, "end": 3}, {"source_episode": 2, "start": 3, "end": 5}],
        "visual_preprocessing": {"camera_crops": {CAMERA: {"xywh": [0, 160, 500, 500]}}},
    }))
    np.save(tmp_path / "anchors.npy", [0, 2, 3, 4])
    annotation = tmp_path / "bbox.json"
    labels = {
        "version": 2, "dataset_id": "demo-crop", "camera": CAMERA, "image_size": [500, 500],
        "coordinate_space": "crop_xyxy_pixels",
        "annotations": [
            {"episode_index": 2, "frame_index": 0, "target_tip_in_rack": [0, 250, 500, 375]},
            {"episode_index": 7, "frame_index": 1, "pipette_nozzle": [0, 0, 10, 20]},
        ],
    }
    annotation.write_text(json.dumps(labels))
    targets, report = load_bbox_targets(tmp_path, annotation)
    np.testing.assert_array_equal(targets[3, 1], [512, 0, 768, 1023])
    np.testing.assert_array_equal(targets[[0, 2, 4]], -1)
    assert report["labeled_anchors"] == 1
    assert report["labeled_anchors_by_object"] == {"pipette_nozzle": 0, "target_tip_in_rack": 1}

    labels["annotations"].append(labels["annotations"][0])
    annotation.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="Duplicate"):
        load_bbox_targets(tmp_path, annotation)


def test_coordinate_ce_ignores_unlabeled_slots():
    logits = jnp.zeros((2, 2, 4, LOC_BINS), dtype=jnp.float32)
    targets = jnp.full((2, 2, 4), -1).at[0, 1].set(jnp.arange(4))
    metrics = bbox_metrics(logits, targets)
    np.testing.assert_allclose(metrics["bbox_ce"], np.log(LOC_BINS))
    assert metrics["bbox_boxes"] == 1
    grads = jax.grad(lambda x: bbox_metrics(x, targets)["bbox_ce"])(logits)
    np.testing.assert_array_equal(grads[np.asarray(targets) < 0], 0)
    assert bbox_metrics(logits, jnp.full_like(targets, -1))["bbox_ce"] == 0


def test_task4_targets_use_three_objects_and_letterboxed_pixel_coordinates(tmp_path):
    source = tmp_path / "task4-demo"
    (source / "meta").mkdir(parents=True)
    (source / "meta/info.json").write_text(json.dumps({
        "features": {f"observation.images.{CAMERA}": {"shape": [720, 1280, 3]}},
    }))
    (tmp_path / "metadata.json").write_text(json.dumps({
        "sources": [str(source)], "frames": 2,
        "episodes": [{"source_episode": 0, "start": 0, "end": 2}],
    }))
    np.save(tmp_path / "anchors.npy", [0, 1])
    annotation = tmp_path / "bbox.json"
    annotation.write_text(json.dumps({
        "version": 3, "dataset_id": source.name, "camera": CAMERA,
        "image_size": [1280, 720], "coordinate_space": "full_image_xyxy_pixels",
        "annotations": [
            {"episode_index": 0, "frame_index": 0, "pipette_tip": [0, 0, 1280, 720],
             "vial_mouth": [320, 0, 640, 360], "plate_well": [640, 360, 1280, 720]},
        ],
    }))
    bins, report = load_bbox_targets(tmp_path, annotation)
    # Image letterboxes to 224x126 with 49 blank rows above and below.
    np.testing.assert_array_equal(bins[0], [[224, 0, 800, 1023], [224, 256, 512, 512], [512, 512, 800, 1023]])
    np.testing.assert_array_equal(bins[1], -1)
    assert report["labeled_anchors_by_object"] == dict.fromkeys(TASK4_OBJECTS, 1)


def test_bbox_teacher_tokens_cannot_affect_existing_action_context():
    # Two different-length query blocks between observation and actions.
    original_ar = jnp.asarray([False, False, False, True, False])
    original = make_attn_mask(jnp.ones((1, 5), bool), original_ar)[0]
    ar = jnp.concatenate([original_ar[:3], jnp.ones(13, bool), original_ar[3:]])
    mask = isolate_bbox_attention(make_attn_mask(jnp.ones((1, 18), bool), ar), 3, (5, 8))[0]
    original_tokens = jnp.array([0, 1, 2, 16, 17])
    np.testing.assert_array_equal(mask[original_tokens[:, None], original_tokens], original)
    assert not np.any(mask[original_tokens, 3:16])
    assert np.all(mask[3:16, :3])
    assert not np.any(mask[3:8, 8:])
    assert not np.any(mask[8:16, 3:8])
    assert not np.any(mask[8:16, 16:])
    np.testing.assert_array_equal(mask[3:8, 3:8], np.tril(np.ones((5, 5), bool)))
    np.testing.assert_array_equal(mask[8:16, 8:16], np.tril(np.ones((8, 8), bool)))


def test_left_crop_targets_reuse_coordinates_and_reject_wrong_view(tmp_path):
    source = tmp_path / "task3-dual"
    (source / "meta").mkdir(parents=True)
    (source / "meta/info.json").write_text(json.dumps({
        "features": {
            f"observation.images.{LEFT_CROP_CAMERA}": {"shape": [500, 500, 3]},
            f"observation.images.{CAMERA}": {"shape": [720, 1280, 3]},
        },
    }))
    policy = {
        "camera_masks": {LEFT_CROP_CAMERA: True, CAMERA: True},
        "camera_sources": {LEFT_CROP_CAMERA: CAMERA},
        "camera_crops": {LEFT_CROP_CAMERA: {"source_shape": [720, 1280, 3], "xywh": [0, 160, 500, 500]}},
    }
    metadata = {
        "sources": [str(source)], "frames": 2,
        "episodes": [{"source_episode": 3, "start": 0, "end": 2}],
        "visual_preprocessing": policy,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    np.save(tmp_path / "anchors.npy", [0, 1])
    annotation = tmp_path / "bbox.json"
    labels = {
        "version": 4, "dataset_id": source.name, "camera": LEFT_CROP_CAMERA,
        "image_size": [500, 500], "coordinate_space": "crop_xyxy_pixels",
        "annotations": [{"episode_index": 3, "frame_index": 0,
                         "pipette_nozzle": [0, 250, 500, 375]}],
    }
    annotation.write_text(json.dumps(labels))
    targets, report = load_bbox_targets(tmp_path, annotation)
    np.testing.assert_array_equal(targets[0, 0], [512, 0, 768, 1023])
    np.testing.assert_array_equal(targets[1], -1)
    assert report["camera"] == LEFT_CROP_CAMERA
    assert all("close-up image" in query for query in report["queries"])

    labels["camera"] = CAMERA
    annotation.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="camera view"):
        load_bbox_targets(tmp_path, annotation)
    labels["camera"] = LEFT_CROP_CAMERA
    annotation.write_text(json.dumps(labels))
    policy["camera_sources"] = {}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="left crop"):
        load_bbox_targets(tmp_path, annotation)


def test_openbag_head_targets_support_one_object_and_full_image_padding(tmp_path):
    source = tmp_path / "openbag"
    (source / "meta").mkdir(parents=True)
    (source / "meta/info.json").write_text(json.dumps({
        "features": {f"observation.images.{HEAD_CAMERA}": {"shape": [720, 1280, 3]}},
    }))
    (tmp_path / "metadata.json").write_text(json.dumps({
        "sources": [str(source)], "frames": 3,
        "episodes": [{"source_episode": 1, "start": 0, "end": 3}],
    }))
    np.save(tmp_path / "anchors.npy", [0, 1, 2])
    annotation = tmp_path / "bbox.json"
    labels = {
        "version": 5, "dataset_id": source.name, "camera": HEAD_CAMERA,
        "image_size": [1280, 720], "coordinate_space": "full_image_xyxy_pixels",
        # The producer's inclusive [0,0,1279,719] is converted to exclusive
        # [0,0,1280,720] by the annotation importer before this reader.
        "annotations": [{"episode_index": 1, "frame_index": 0,
                         "bag_top_opening": [0, 0, 1280, 720]}],
    }
    annotation.write_text(json.dumps(labels))
    bins, report = load_bbox_targets(tmp_path, annotation)
    assert bins.shape == (3, 1, 4)
    np.testing.assert_array_equal(bins[0, 0], [224, 0, 800, 1023])
    np.testing.assert_array_equal(bins[1:], -1)
    assert report["objects"] == ["bag_top_opening"] and report["camera"] == HEAD_CAMERA
    assert report["labeled_anchors_by_object"] == {"bag_top_opening": 1}
    labels["camera"] = CAMERA
    annotation.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="camera view"):
        load_bbox_targets(tmp_path, annotation)
