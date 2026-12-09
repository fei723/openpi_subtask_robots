"""Tests for joint head-camera image + BBox/point spatial augmentation and schema v7."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bbox import BOX_OBJECTS, BOX_QUERIES, LOC_BINS, query_coord_counts
from model import SharpaConfig, SharpaObservation, augment_image_and_bbox


def _bins_to_px(bins, size=224.0):
    return (np.asarray(bins, dtype=np.float32) + 0.5) / LOC_BINS * size


def _px_to_bins(coords, size=224.0):
    return np.clip(np.floor(np.asarray(coords, dtype=np.float32) / size * LOC_BINS), 0, LOC_BINS - 1).astype(np.int32)


def test_joint_crop_resize_rotate_matches_synthetic_white_box():
    """Verify augmented BBox coordinates match actual transformed pixels across 32 seeds."""
    h = w = 224
    y1, x1, y2, x2 = 82, 118, 134, 152  # realistic test tube box inside head view
    img = np.full((h, w, 3), -1.0, dtype=np.float32)
    img[y1:y2, x1:x2, :] = 1.0  # bright white rectangle in [-1, 1]

    # Second slot: 2D point at (140, 175)
    py, px = 140, 175
    img_pt = np.full((h, w, 3), -1.0, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-((yy - (py - 0.5)) ** 2 + (xx - (px - 0.5)) ** 2) / (2 * 2.0**2))
    img_pt[..., 0] = np.clip(blob * 2.0 - 1.0, -1.0, 1.0)

    # Combine: channel 0 has white box, channel 1 has bright gaussian dot!
    combined = np.full((h, w, 3), -1.0, dtype=np.float32)
    combined[y1:y2, x1:x2, 0] = 1.0
    combined[..., 1] = np.clip(blob * 2.0 - 1.0, -1.0, 1.0)

    batch = 32
    images = jnp.broadcast_to(jnp.asarray(combined)[None], (batch, h, w, 3))
    box_bin = _px_to_bins([y1, x1, y2, x2], h)
    pt_bin = np.array([_px_to_bins(py, h), _px_to_bins(px, w), -1, -1], dtype=np.int32)
    targets = jnp.broadcast_to(jnp.asarray(np.stack([box_bin, pt_bin]))[None], (batch, 2, 4))

    aug_imgs, aug_targets = jax.jit(augment_image_and_bbox, static_argnums=(3,))(
        jax.random.key(42), images, targets, (4, 2)
    )
    aug_imgs_np = np.asarray(aug_imgs)
    aug_targets_np = np.asarray(aug_targets)

    max_box_err = 0.0
    max_pt_err = 0.0
    moved_count = 0
    for i in range(batch):
        # Actual white rectangle extent in channel 0
        mask = aug_imgs_np[i, :, :, 0] > 0.0
        ys, xs = np.nonzero(mask)
        assert len(ys) > 50, f"Sample {i} box vanished unexpectedly"
        actual_box = np.array([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1], dtype=np.float32)
        pred_box = _bins_to_px(aug_targets_np[i, 0], h)
        assert np.all(aug_targets_np[i, 0] >= 0)
        err = float(np.max(np.abs(pred_box - actual_box)))
        max_box_err = max(max_box_err, err)
        if np.max(np.abs(pred_box - np.array([y1, x1, y2, x2]))) > 1.0:
            moved_count += 1

        # Actual dot peak in channel 1
        peak_flat = int(np.argmax(aug_imgs_np[i, :, :, 1]))
        peak_y, peak_x = divmod(peak_flat, w)
        pred_pt = _bins_to_px(aug_targets_np[i, 1, :2], h)
        assert np.all(aug_targets_np[i, 1, :2] >= 0)
        assert np.all(aug_targets_np[i, 1, 2:] == -1)
        pt_err = float(np.hypot(pred_pt[0] - (peak_y + 0.5), pred_pt[1] - (peak_x + 0.5)))
        max_pt_err = max(max_pt_err, pt_err)

    assert moved_count >= 24, f"Spatial augmentation did not actually move boxes ({moved_count}/{batch})"
    assert max_box_err <= 2.0, f"Max box alignment error too high: {max_box_err:.2f} px"
    assert max_pt_err <= 1.5, f"Max point alignment error too high: {max_pt_err:.2f} px"


def test_cropped_out_and_missing_boxes_stay_masked():
    """Tiny corner boxes pushed out of frame and pre-masked (-1) boxes stay -1."""
    images = jnp.zeros((16, 224, 224, 3), dtype=jnp.float32)
    # Slot 0: missing (-1), Slot 1: tiny 1px corner box at (0,0,1,1) -> always invalid (<2px)
    t = np.full((16, 2, 4), -1, dtype=np.int32)
    t[:, 1, :] = _px_to_bins([0, 0, 1, 1], 224)
    _, out = augment_image_and_bbox(jax.random.key(7), images, jnp.asarray(t), (4, 4))
    out_np = np.asarray(out)
    assert np.all(out_np[:, 0, :] == -1)
    assert np.all(out_np[:, 1, :] == -1)


def test_schema_v7_and_real_model_forward_backward_isolation():
    """Verify schema v7 (2 semantic boxes), action-loss isolation, and small aux loss weight."""
    assert BOX_OBJECTS[7] == ("selected_bottle", "rack_bottom_left_slot")
    assert len(BOX_QUERIES[7]) == 2
    assert query_coord_counts(7) == (4, 4)

    cfg = SharpaConfig(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        max_token_len=32,
        bbox_loss_weight=0.003,
        affordance_loss_weight=0.0,
        bbox_query_token_ids=((10, 11), (12, 13)),
        bbox_query_coord_counts=(4, 4),
        bbox_camera="head_color",
        bbox_spatial_augmentation=True,
    )
    model = cfg.create(jax.random.key(0))
    b = 2
    obs1 = SharpaObservation(
        images={
            "base_0_rgb": jnp.zeros((b, 224, 224, 3), dtype=jnp.float32),
            "left_wrist_0_rgb": jnp.zeros((b, 224, 224, 3), dtype=jnp.float32),
            "right_wrist_0_rgb": jnp.zeros((b, 224, 224, 3), dtype=jnp.float32),
        },
        image_masks={
            "base_0_rgb": jnp.ones((b,), dtype=jnp.bool_),
            "left_wrist_0_rgb": jnp.ones((b,), dtype=jnp.bool_),
            "right_wrist_0_rgb": jnp.ones((b,), dtype=jnp.bool_),
        },
        state=jnp.zeros((b, 58), dtype=jnp.float32),
        tokenized_prompt=jnp.ones((b, 32), dtype=jnp.int32),
        tokenized_prompt_mask=jnp.ones((b, 32), dtype=jnp.bool_),
        action_valid=jnp.ones((b, 50), dtype=jnp.bool_),
        bbox_bins=jnp.asarray([[[300, 400, 500, 600], [600, 700, 700, 800]]] * b, dtype=jnp.int32),
    )
    obs2 = SharpaObservation(
        **{**vars(obs1), "bbox_bins": jnp.asarray([[[100, 120, 200, 220], [500, 520, 600, 620]]] * b, dtype=jnp.int32)}
    )
    actions = jnp.zeros((b, 50, 58), dtype=jnp.float32)

    rng = jax.random.key(123)
    loss1, m1 = model.compute_loss_with_metrics(rng, obs1, actions, train=True)
    loss2, m2 = model.compute_loss_with_metrics(rng, obs2, actions, train=True)
    assert np.isfinite(float(loss1)) and np.isfinite(float(m1["bbox_ce"]))
    # Ground-truth bbox coordinates must NOT leak into action flow loss!
    np.testing.assert_allclose(float(m1["loss_action"]), float(m2["loss_action"]), atol=1e-5)
    assert float(m1["bbox_boxes"]) == 4.0
    assert float(m1["affordance_points"]) == 0.0

    # Verify gradient flows cleanly and is finite
    graphdef, params = nnx.split(model)
    def loss_fn(p):
        m = nnx.merge(graphdef, p)
        total, _ = m.compute_loss_with_metrics(rng, obs1, actions, train=True)
        return total
    grads = jax.grad(loss_fn)(params)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
