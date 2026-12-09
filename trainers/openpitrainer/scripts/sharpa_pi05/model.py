"""58-D pi05 with global valid-target normalization and trained RTC."""

import dataclasses
import json
from pathlib import Path

import augmax
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct, traverse_util
from openpi.models import model as base
from openpi.models import pi0, pi0_config
from openpi.training import weight_loaders

from bbox import COORDS, LEGACY_QUERY_IDS, LOC_BINS, LOC_START


def augment_image_and_bbox(rng, images, targets, coord_counts):
    """Apply OpenPI head-camera crop/resize/rotate jointly to images and bbox/point bins."""
    height, width = images.shape[1], images.shape[2]
    geom = augmax.Chain(
        augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
        augmax.Resize(width, height),
        augmax.Rotate((-5, 5)),
        input_types=(augmax.InputType.IMAGE, augmax.InputType.KEYPOINTS),
    )
    is_point = jnp.asarray(coord_counts) == 2
    sizes = jnp.asarray([height, width, height, width], dtype=jnp.float32)
    coords_aug = (jnp.maximum(targets, 0).astype(jnp.float32) + 0.5) / LOC_BINS * sizes - 0.5
    y1, x1, y2, x2 = coords_aug[..., 0], coords_aug[..., 1], coords_aug[..., 2], coords_aug[..., 3]
    y2 = jnp.where(is_point[None, :], y1, y2)
    x2 = jnp.where(is_point[None, :], x1, x2)
    corners = jnp.stack(
        [
            jnp.stack([y1, x1], axis=-1),
            jnp.stack([y1, x2], axis=-1),
            jnp.stack([y2, x1], axis=-1),
            jnp.stack([y2, x2], axis=-1),
        ],
        axis=-2,
    )
    batch, slots = targets.shape[:2]
    corners_flat = corners.reshape(batch, slots * 4, 2)

    img01 = images.astype(jnp.float32) / 2.0 + 0.5
    sub_rngs = jax.random.split(rng, batch)

    def _apply_one(r, img, pts):
        return geom(r, (img, pts))

    aug_img01, aug_pts = jax.vmap(_apply_one)(sub_rngs, img01, corners_flat)
    aug_images = jnp.clip(aug_img01, 0.0, 1.0) * 2.0 - 1.0
    aug_images = aug_images.astype(images.dtype)

    pts_edge = aug_pts.reshape(batch, slots, 4, 2) + 0.5
    raw_y1 = jnp.min(pts_edge[..., 0], axis=-1)
    raw_x1 = jnp.min(pts_edge[..., 1], axis=-1)
    raw_y2 = jnp.max(pts_edge[..., 0], axis=-1)
    raw_x2 = jnp.max(pts_edge[..., 1], axis=-1)
    raw_area = jnp.maximum(raw_y2 - raw_y1, 0.0) * jnp.maximum(raw_x2 - raw_x1, 0.0)
    cy1, cy2 = jnp.clip(raw_y1, 0.0, float(height)), jnp.clip(raw_y2, 0.0, float(height))
    cx1, cx2 = jnp.clip(raw_x1, 0.0, float(width)), jnp.clip(raw_x2, 0.0, float(width))
    clip_area = jnp.maximum(cy2 - cy1, 0.0) * jnp.maximum(cx2 - cx1, 0.0)
    orig_valid = targets[..., 0] >= 0
    valid_box = (
        orig_valid
        & ((cy2 - cy1) >= 2.0)
        & ((cx2 - cx1) >= 2.0)
        & (clip_area >= 0.25 * jnp.maximum(raw_area, 1e-6))
    )
    box_norm = jnp.stack([cy1 / height, cx1 / width, cy2 / height, cx2 / width], axis=-1)
    box_bins = jnp.clip(jnp.floor(box_norm * LOC_BINS), 0, LOC_BINS - 1).astype(jnp.int32)
    box_bins = jnp.where(valid_box[..., None], box_bins, -1)

    py, px = pts_edge[..., 0, 0], pts_edge[..., 0, 1]
    valid_pt = orig_valid & (py >= 0.0) & (py < height) & (px >= 0.0) & (px < width)
    pt_y = jnp.clip(jnp.floor(py / height * LOC_BINS), 0, LOC_BINS - 1).astype(jnp.int32)
    pt_x = jnp.clip(jnp.floor(px / width * LOC_BINS), 0, LOC_BINS - 1).astype(jnp.int32)
    minus_one = jnp.full_like(pt_y, -1)
    pt_bins = jnp.stack(
        [jnp.where(valid_pt, pt_y, -1), jnp.where(valid_pt, pt_x, -1), minus_one, minus_one],
        axis=-1,
    )
    new_targets = jnp.where(is_point[None, :, None], pt_bins, box_bins)
    return aug_images, new_targets


@struct.dataclass
class SharpaObservation(base.Observation):
    action_valid: object = None
    bbox_bins: object = None


def global_masked_loss(per_action_loss, valid):
    """Native trainer mean() yields sum(valid*loss)/sum(valid) over GLOBAL batch.

    Each per-action loss already averages all 58 physical dimensions. All
    actions have the same dimension count, so this equals valid-element MSE.
    JAX jit NamedSharding executes this sum over global (not local-device) arrays.
    """
    valid = valid.astype(jnp.bool_)
    return jnp.where(valid, per_action_loss, 0) * (valid.size / jnp.maximum(jnp.sum(valid), 1))


def rtc_masks(valid, delay):
    delay = jnp.minimum(delay, jnp.maximum(jnp.sum(valid, axis=-1) - 1, 0))
    prefix = jnp.arange(valid.shape[-1]) < delay[..., None]
    return prefix, valid & ~prefix


def isolate_bbox_attention(mask, prefix_length, block_lengths):
    """Box tokens see the observation and their own causal history only."""
    token = jnp.arange(mask.shape[-1]) - prefix_length
    ends = jnp.asarray(np.cumsum(block_lengths))
    groups = jnp.sum(token[:, None] >= ends, axis=-1)
    groups = jnp.where((token >= 0) & (token < ends[-1]), groups, -1)
    return mask & ((groups[None, :] < 0) | (groups[:, None] == groups[None, :]))


def isolate_bbox_positions(positions, prefix_length, block_lengths):
    """Start every isolated geometry query block and the action suffix right after observation prefix."""
    total_box = int(sum(block_lengths))
    if not total_box:
        return positions
    starts = np.cumsum((0, *block_lengths[:-1]))
    slot_offsets = np.concatenate(
        [np.full(length, start, dtype=np.int32) for start, length in zip(starts, block_lengths, strict=True)]
    )
    positions = positions.at[:, prefix_length : prefix_length + total_box].add(
        -jnp.asarray(slot_offsets)[None, :]
    )
    return positions.at[:, prefix_length + total_box :].add(-total_box)


def bbox_metrics(logits, targets, coord_counts=None):
    valid = targets >= 0
    indices = jnp.maximum(targets, 0)[..., None]
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    errors = -jnp.take_along_axis(log_probs, indices, axis=-1)[..., 0]
    counts = np.asarray(coord_counts if coord_counts else (4,) * targets.shape[-2])
    metrics = {}
    for prefix, n, name in (("bbox", 4, "boxes"), ("affordance", 2, "points")):
        mask = valid & jnp.asarray(counts == n)[None, :, None]
        count = jnp.sum(mask)
        denominator = jnp.maximum(count, 1)
        metrics[prefix + "_ce"] = jnp.sum(jnp.where(mask, errors, 0)) / denominator
        metrics[prefix + "_token_accuracy"] = jnp.sum(mask & (jnp.argmax(logits, axis=-1) == targets)) / denominator
        metrics[prefix + "_" + name] = count.astype(jnp.float32) / n
    return metrics


class SharpaPi0(pi0.Pi0):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.bbox_loss_weight = config.bbox_loss_weight
        self.affordance_loss_weight = config.affordance_loss_weight
        self.bbox_spatial_augmentation = config.bbox_spatial_augmentation
        cameras = {"head_color": "base_0_rgb", "left_wrist_color": "left_wrist_0_rgb",
                   "right_wrist_color": "right_wrist_0_rgb"}
        self.bbox_image_key = cameras[config.bbox_camera]
        self.bbox_query_token_ids = tuple(tuple(query) for query in config.bbox_query_token_ids)
        self.bbox_query_coord_counts = tuple(config.bbox_query_coord_counts) or (4,) * len(self.bbox_query_token_ids)
        if (len(self.bbox_query_coord_counts) != len(self.bbox_query_token_ids)
                or any(n not in (2, 4) for n in self.bbox_query_coord_counts)):
            raise ValueError("Each geometry query must predict either four box or two point coordinates")
        self.bbox_block_lengths = tuple(len(query) + n - 1 for query, n in zip(
            self.bbox_query_token_ids, self.bbox_query_coord_counts, strict=True))

    def compute_loss(self, rng, observation, actions, *, train=False):
        action_loss, metrics = self._loss_terms(rng, observation, actions, train=train)
        return (action_loss + self.bbox_loss_weight * metrics["bbox_ce"]
                + self.affordance_loss_weight * metrics["affordance_ce"]) if metrics else action_loss

    def compute_loss_with_metrics(self, rng, observation, actions, *, train=False):
        action_loss, metrics = self._loss_terms(rng, observation, actions, train=train)
        action_mean = jnp.mean(action_loss)
        auxiliary = (self.bbox_loss_weight * metrics["bbox_ce"]
                     + self.affordance_loss_weight * metrics["affordance_ce"]) if metrics else 0
        return action_mean + auxiliary, {"loss_action": action_mean, **metrics}

    def _bbox_embeddings(self, targets):
        parts = []
        for slot, query in enumerate(self.bbox_query_token_ids):
            parts.append(jnp.broadcast_to(jnp.asarray(query), (targets.shape[0], len(query))))
            n = self.bbox_query_coord_counts[slot]
            parts.append(LOC_START + jnp.maximum(targets[:, slot, :n - 1], 0))
        inputs = jnp.concatenate(parts, axis=-1)
        return self.PaliGemma.llm(inputs, method="embed")

    def _bbox_logits(self, hidden):
        # The last query token predicts the first coordinate. The three
        # teacher-forced coordinates predict the three subsequent positions.
        ends = np.cumsum(self.bbox_block_lengths)
        counts = np.asarray(self.bbox_query_coord_counts)[:, None]
        # Point queries have two predictions. Duplicate their final hidden
        # position only in the unused, masked array slots to keep a fixed shape.
        indices = ends[:, None] - counts + np.minimum(np.arange(COORDS), counts - 1)
        observed = jnp.take(hidden, jnp.asarray(indices), axis=1)
        tokens = LOC_START + jnp.arange(LOC_BINS, dtype=jnp.int32)[None, :]
        locations = self.PaliGemma.llm(tokens, method="embed")[0]
        # Tied LM output projection over the valid coordinate-token vocabulary.
        # Gemma's input embedding method also applies sqrt(width), so undo it here.
        logits = jnp.einsum("bscd,kd->bsck", observed.astype(jnp.float32), locations.astype(jnp.float32))
        return logits * hidden.shape[-1] ** -0.5

    def _forward_action_features(self, rng, observation, actions, *, train):
        valid = observation.action_valid
        if valid is None or valid.shape != actions.shape[:2] or actions.shape[-1] != 58:
            raise ValueError("Expected 58-D actions and [B,H] action_valid")
        auxiliary = self.bbox_loss_weight or self.affordance_loss_weight
        targets = observation.bbox_bins if auxiliary else None
        expected_boxes = (len(actions), len(self.bbox_query_token_ids), COORDS)
        if auxiliary and (targets is None or targets.shape != expected_boxes):
            raise ValueError(f"BBox supervision requires {expected_boxes} coordinate bins")
        prep_rng, geom_rng, noise_rng, time_rng, delay_rng = jax.random.split(rng, 5)
        observation = base.preprocess_observation(
            prep_rng, observation, train=train,
            spatial_augmentation_excluded=(self.bbox_image_key,) if auxiliary else (),
        )
        if train and auxiliary and self.bbox_spatial_augmentation and "wrist" not in self.bbox_image_key:
            aug_img, targets = augment_image_and_bbox(
                geom_rng,
                observation.images[self.bbox_image_key],
                targets,
                self.bbox_query_coord_counts,
            )
            observation = dataclasses.replace(
                observation,
                images={**observation.images, self.bbox_image_key: aug_img},
            )
        shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, shape) * 0.999 + 0.001
        xt = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
        ut = noise - actions
        keep = valid
        if train and self.train_time_rtc_max_delay > 0:
            delay = jax.random.randint(delay_rng, shape, 0, self.train_time_rtc_max_delay + 1)
            prefix, keep = rtc_masks(valid, delay)
            time = jnp.where(prefix, 0.0, time[..., None])
            xt = jnp.where(prefix[..., None], actions, xt)
        pt, pm, pa = self.embed_prefix(observation)
        # Mask padded tail actions (~valid) out of bidirectional suffix attention so
        # valid action tokens cannot leak the repeated last target from padded copies.
        st, sm, sa, cond = self.embed_suffix(observation, xt, time, action_mask=valid)
        prefix_length = pt.shape[1]
        if targets is not None:
            box_tokens = self._bbox_embeddings(targets)
            pt = jnp.concatenate([pt, box_tokens], axis=1)
            pm = jnp.concatenate([pm, jnp.ones(box_tokens.shape[:2], dtype=bool)], axis=1)
            pa = jnp.concatenate([pa, jnp.ones(box_tokens.shape[1], dtype=bool)])
        inputs = jnp.concatenate([pm, sm], axis=1)
        ar = jnp.concatenate([pa, sa], axis=0)
        mask = pi0.make_attn_mask(inputs, ar)
        positions = jnp.cumsum(inputs, axis=1) - 1
        if targets is not None:
            mask = isolate_bbox_attention(mask, prefix_length, self.bbox_block_lengths)
            # Reset each isolated query block and preserve action RoPE positions from bbox-free inference.
            positions = isolate_bbox_positions(positions, prefix_length, self.bbox_block_lengths)
        (prefix, suffix), _ = self.PaliGemma.llm(
            [pt, st],
            mask=mask,
            positions=positions,
            adarms_cond=[None, cond],
        )
        return prefix, suffix[:, -self.action_horizon :], ut, keep, targets, prefix_length

    def _loss_terms(self, rng, observation, actions, *, train):
        prefix, action_hidden, ut, keep, targets, prefix_length = self._forward_action_features(
            rng, observation, actions, train=train
        )
        vt = self.action_out_proj(action_hidden)
        loss = jnp.mean(jnp.square(vt - ut), axis=-1)
        metrics = {} if targets is None else bbox_metrics(
            self._bbox_logits(prefix[:, prefix_length:]), targets, self.bbox_query_coord_counts
        )
        return global_masked_loss(loss, keep), metrics

    def calibration_features(self, rng, observation, actions):
        """Extract frozen post-final_norm action features and free-suffix targets for expanded dims 32:58."""
        _, action_hidden, ut, keep, _, _ = self._forward_action_features(
            rng, observation, actions, train=True
        )
        return (
            action_hidden.astype(jnp.float32),
            ut[:, :, BASE_ACTION_DIM:].astype(jnp.float32),
            keep,
        )


BASE_ACTION_DIM = 32
TARGET_ACTION_DIM = 58
EXPANDED_INPUT_ACTIVE_CHANNELS = 256
EXPANDED_INPUT_INIT_SEED = 42
EXPANDED_READOUT_RIDGE_LAMBDA = 0.1
DEFAULT_PROJECTION_INIT = "ortho_zero_out"
PROJECTION_INIT_MODES = ("ortho_zero_out", "zero", "plan_d")
PROJECTION_INIT_CONTRACTS = {
    "ortho_zero_out": "ortho_zero_out_v1",
    "zero": "zero_v1",
    "plan_d": "plan_d_channel_ortho_ridge_v1",
}
PROJECTION_INIT_ALIASES = {
    "ortho_zero_out": "ortho_zero_out",
    "ortho_zero_out_v1": "ortho_zero_out",
    "plan_d_channel_ortho_uncalibrated_v1": "ortho_zero_out",
    "zero": "zero",
    "zero_v1": "zero",
    "plan_d": "plan_d",
    "plan_d_channel_ortho_ridge_v1": "plan_d",
}
PROJECTION_INIT_CONTRACT = PROJECTION_INIT_CONTRACTS[DEFAULT_PROJECTION_INIT]


def normalize_projection_init(mode: str | None) -> str:
    """Normalize a projection-init mode or legacy contract string to a canonical mode name."""
    if mode is None:
        return DEFAULT_PROJECTION_INIT
    resolved = PROJECTION_INIT_ALIASES.get(str(mode))
    if resolved is None:
        raise ValueError(
            f"Unsupported projection_init={mode!r}; expected one of {PROJECTION_INIT_MODES}"
        )
    return resolved


def pretrained_action_dim(params_path: str | Path) -> int | None:
    """Inspect Orbax _METADATA to detect pretrained action_dim without loading weights."""
    meta_path = Path(params_path) / "_METADATA"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return None
    tree_meta = meta.get("tree_metadata")
    if not isinstance(tree_meta, dict):
        return None
    for entry in tree_meta.values():
        key_meta = entry.get("key_metadata") if isinstance(entry, dict) else None
        val_meta = entry.get("value_metadata") if isinstance(entry, dict) else None
        if not isinstance(key_meta, list) or not isinstance(val_meta, dict):
            continue
        keys = [str(item.get("key")) for item in key_meta if isinstance(item, dict)]
        if keys and keys[-1] == "value":
            keys = keys[:-1]
        if len(keys) >= 2 and keys[-2:] == ["action_out_proj", "kernel"]:
            shape = val_meta.get("write_shape") or val_meta.get("shape")
            if isinstance(shape, list) and len(shape) == 2:
                return int(shape[-1])
    return None


@dataclasses.dataclass(frozen=True)
class SharpaConfig(pi0_config.Pi0Config):
    action_dim: int = TARGET_ACTION_DIM
    pi05: bool = True
    max_token_len: int = 512
    train_time_rtc_max_delay: int = 10
    bbox_loss_weight: float = 0.0
    bbox_query_token_ids: tuple[tuple[int, ...], ...] = LEGACY_QUERY_IDS
    bbox_query_coord_counts: tuple[int, ...] = ()
    affordance_loss_weight: float = 0.0
    bbox_camera: str = "right_wrist_color"
    bbox_spatial_augmentation: bool = False

    def create(self, rng):
        return SharpaPi0(self, rngs=nnx.Rngs(rng))


def _init_expanded_input_rows(
    pretrained_in: np.ndarray,
    pretrained_out: np.ndarray | None,
    *,
    extra_dims: int = TARGET_ACTION_DIM - BASE_ACTION_DIM,
    active_channels: int = EXPANDED_INPUT_ACTIVE_CHANNELS,
    seed: int = EXPANDED_INPUT_INIT_SEED,
) -> np.ndarray:
    """Plan D Step 1: place expanded input rows in top active readout channels, orthogonal to pretrained dims."""
    w_in = np.asarray(pretrained_in, dtype=np.float64)
    _, hidden_dim = w_in.shape
    row_norms = np.linalg.norm(w_in, axis=1)
    target_norm = float(np.mean(row_norms))
    if target_norm <= 0.0:
        return np.zeros((extra_dims, hidden_dim), dtype=pretrained_in.dtype)

    rng = np.random.default_rng(int(seed))
    if pretrained_out is not None and np.shape(pretrained_out)[0] == hidden_dim:
        w_out = np.asarray(pretrained_out, dtype=np.float64)
        ch_energy = np.linalg.norm(w_out, axis=1)
        k = min(int(active_channels), hidden_dim)
        selected = np.sort(np.argsort(-ch_energy, kind="mergesort")[:k])
        basis_inputs = np.concatenate([w_in[:, selected].T, w_out[selected, :]], axis=1)
    else:
        k = min(int(active_channels), hidden_dim)
        selected = np.arange(k, dtype=np.int64)
        basis_inputs = w_in[:, selected].T

    u_b, s_b, _ = np.linalg.svd(basis_inputs, full_matrices=False)
    rank = int(np.sum(s_b > 1e-6 * max(float(s_b[0]) if len(s_b) else 0.0, 1e-12)))
    if k - rank >= extra_dims:
        q = u_b[:, :rank]
        g = rng.standard_normal((k, extra_dims))
        proj = g - q @ (q.T @ g)
        proj = proj - q @ (q.T @ proj)
        u_new, r_new = np.linalg.qr(proj, mode="reduced")
        # Guarantee positive diagonal sign convention for determinism across BLAS versions.
        signs = np.where(np.diag(r_new) >= 0.0, 1.0, -1.0)
        u_new = u_new * signs[None, :]
        u_full = np.zeros((hidden_dim, extra_dims), dtype=np.float64)
        u_full[selected, :] = u_new
        return (target_norm * u_full.T).astype(pretrained_in.dtype)

    # Fallback only for tiny synthetic unit-test widths where hidden_dim < rank + extra_dims.
    fallback = rng.standard_normal((extra_dims, hidden_dim))
    fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12)
    return (target_norm * fallback).astype(pretrained_in.dtype)


def fit_expanded_readout_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    ridge_lambda: float = EXPANDED_READOUT_RIDGE_LAMBDA,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Plan D Step 2: closed-form centered ridge calibration of action_out_proj[:, 32:58] and bias[32:58]."""
    h = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if h.ndim != 2 or y.ndim != 2 or h.shape[0] != y.shape[0] or h.shape[0] < 1:
        raise ValueError(f"Expected matching 2-D calibration arrays, got features={h.shape}, targets={y.shape}")
    if y.shape[1] != TARGET_ACTION_DIM - BASE_ACTION_DIM:
        raise ValueError(f"Expected {TARGET_ACTION_DIM - BASE_ACTION_DIM} expanded target dims, got {y.shape[1]}")
    if not (np.isfinite(h).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite activations or targets in readout calibration")
    if not np.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
        raise ValueError(f"ridge_lambda must be positive finite, got {ridge_lambda}")

    n, d = h.shape
    h_mean = h.mean(axis=0)
    y_mean = y.mean(axis=0)
    hc = h - h_mean
    yc = y - y_mean
    gram = (hc.T @ hc) / float(n) + float(ridge_lambda) * np.eye(d, dtype=np.float64)
    rhs = (hc.T @ yc) / float(n)
    w_new = np.linalg.solve(gram, rhs)
    b_new = y_mean - h_mean @ w_new
    if not (np.isfinite(w_new).all() and np.isfinite(b_new).all()):
        raise ValueError("Ridge calibration produced nonfinite readout parameters")

    before_mse = float(np.mean(np.square(y)))
    pred = h @ w_new + b_new
    after_mse = float(np.mean(np.square(pred - y)))
    col_norms = np.linalg.norm(w_new, axis=0)
    stats = {
        "tokens": int(n),
        "hidden_dim": int(d),
        "ridge_lambda": float(ridge_lambda),
        "before_mse": round(before_mse, 6),
        "after_mse": round(after_mse, 6),
        "out_norm_mean": round(float(np.mean(col_norms)), 6),
        "out_norm_min": round(float(np.min(col_norms)), 6),
        "out_norm_max": round(float(np.max(col_norms)), 6),
        "bias_abs_max": round(float(np.max(np.abs(b_new))), 6),
    }
    return w_new.astype(np.float32), b_new.astype(np.float32), stats


def _patch_readout_state_tree(param_state, w_new, b_new, sharding_tree=None):
    """Return updated NNX State / pure dict with expanded readout columns [:, 32:58] and bias [32:58]."""
    is_state = isinstance(param_state, nnx.State)
    root = dict(param_state._mapping) if is_state else dict(param_state)
    out_raw = root["action_out_proj"]
    out_is_state = isinstance(out_raw, nnx.State)
    out_dict = dict(out_raw._mapping) if out_is_state else dict(out_raw)
    k_leaf = out_dict["kernel"]
    b_leaf = out_dict["bias"]
    k_val = k_leaf.value if hasattr(k_leaf, "value") else k_leaf
    b_val = b_leaf.value if hasattr(b_leaf, "value") else b_leaf

    def _update(k, b, w, bb):
        return (
            k.at[:, BASE_ACTION_DIM:].set(w.astype(k.dtype)),
            b.at[BASE_ACTION_DIM:].set(bb.astype(b.dtype)),
        )

    if sharding_tree is not None:
        s_root = dict(sharding_tree._mapping) if isinstance(sharding_tree, nnx.State) else dict(sharding_tree)
        s_out_raw = s_root["action_out_proj"]
        s_out = dict(s_out_raw._mapping) if isinstance(s_out_raw, nnx.State) else dict(s_out_raw)
        k_sh = s_out["kernel"].value if hasattr(s_out["kernel"], "value") else s_out["kernel"]
        b_sh = s_out["bias"].value if hasattr(s_out["bias"], "value") else s_out["bias"]
        new_k_val, new_b_val = jax.jit(_update, out_shardings=(k_sh, b_sh))(k_val, b_val, w_new, b_new)
    else:
        new_k_val, new_b_val = _update(k_val, b_val, w_new, b_new)

    new_k = k_leaf.replace(new_k_val) if hasattr(k_leaf, "value") else new_k_val
    new_b = b_leaf.replace(new_b_val) if hasattr(b_leaf, "value") else new_b_val
    new_out = {**out_dict, "kernel": new_k, "bias": new_b}
    if out_is_state:
        new_out = nnx.State(new_out)
    new_root = {**root, "action_out_proj": new_out}
    return nnx.State(new_root) if is_state else new_root


def update_expanded_readout_in_state(train_state, w_new, b_new, state_sharding=None):
    """Apply calibrated readout weights to both raw params and EMA params, preserving FSDP sharding."""
    p_shard = None if state_sharding is None else state_sharding.params
    e_shard = None if state_sharding is None else state_sharding.ema_params
    new_params = _patch_readout_state_tree(train_state.params, w_new, b_new, sharding_tree=p_shard)
    new_ema = (
        None
        if train_state.ema_params is None
        else _patch_readout_state_tree(train_state.ema_params, w_new, b_new, sharding_tree=e_shard)
    )
    return dataclasses.replace(train_state, params=new_params, ema_params=new_ema)


def expand_projection_weights(
    loaded,
    reference,
    *,
    mode: str = DEFAULT_PROJECTION_INIT,
    seed: int = EXPANDED_INPUT_INIT_SEED,
    active_channels: int = EXPANDED_INPUT_ACTIVE_CHANNELS,
):
    resolved_mode = normalize_projection_init(mode)
    flat = traverse_util.flatten_dict(loaded, sep="/")
    ref = traverse_util.flatten_dict(reference, sep="/")
    if flat.keys() != ref.keys():
        raise ValueError("Pretrained parameter keys mismatch")
    allowed = {
        "action_in_proj/kernel": 0,
        "action_out_proj/kernel": 1,
        "action_out_proj/bias": 0,
    }
    raw_out_kernel = next(
        (v for k, v in flat.items() if k.removesuffix("/value") == "action_out_proj/kernel"),
        None,
    )
    for key, value in flat.items():
        target = ref[key]
        if value.shape == target.shape:
            continue
        # Flax NNX pure dictionaries can append /value depending on version.
        normalized = key.removesuffix("/value")
        if normalized not in allowed:
            raise ValueError(
                f"Unexpected pretrained shape mismatch {key}: {value.shape} -> {target.shape}"
            )
        axis = allowed[normalized]
        expected = list(value.shape)
        if expected[axis] != BASE_ACTION_DIM:
            raise ValueError(f"Expected pretrained action_dim32: {key}")
        expected[axis] = TARGET_ACTION_DIM
        if tuple(expected) != target.shape:
            raise ValueError(f"Invalid target shape: {key}")
        result = np.zeros(target.shape, dtype=target.dtype)
        slices = tuple(slice(0, s) for s in value.shape)
        result[slices] = value
        if normalized == "action_in_proj/kernel" and resolved_mode != "zero":
            result[BASE_ACTION_DIM:, :] = _init_expanded_input_rows(
                value,
                raw_out_kernel,
                extra_dims=TARGET_ACTION_DIM - BASE_ACTION_DIM,
                active_channels=active_channels,
                seed=seed,
            ).astype(target.dtype)
        flat[key] = result
    return traverse_util.unflatten_dict(flat, sep="/")


@dataclasses.dataclass(frozen=True)
class SharpaWeightLoader:
    params_path: str
    mode: str = DEFAULT_PROJECTION_INIT
    init_seed: int = EXPANDED_INPUT_INIT_SEED
    active_channels: int = EXPANDED_INPUT_ACTIVE_CHANNELS

    def load(self, params):
        loaded = weight_loaders.CheckpointWeightLoader(self.params_path).load(params)
        return expand_projection_weights(
            loaded,
            params,
            mode=self.mode,
            seed=self.init_seed,
            active_channels=self.active_channels,
        )
