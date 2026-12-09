"""Comprehensive CPU tests for the frozen PI0.5-Sharpa v1.0 contract."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from action_postprocess import (
    ARM_SLICE_INDICES,
    HAND_SLICE_INDICES,
    Joint58Postprocessor,
    Joint58RTCQueue,
    PostprocessConfig,
    soft_limits_from_stats,
)
from archive import archive_checkpoint
from bbox import HEAD_CAMERA, encode_bbox_queries, load_bbox_targets
from config import DEFAULT_BBOX_LOSS_WEIGHT, PI05_CONTRACT_VERSION
from dataset import SharpaDataset
from dlc_launch import build_plan
from eval_pi05 import evaluate_policy
from model import SharpaConfig, SharpaObservation
from openpi.models import model as base_model
from openpi.models import pi0, pi0_realtime
from openpi.models.tokenizer import PaligemmaTokenizer
from pi05_rxmotion import Pi05Joint58Client
from prepare import CAMERAS, FIELDS, prepare
from serve_pi05 import Pi05SharpaPolicy, warmup_policy
from test_data_pipeline import make_source
from train import vendor_module
from validate_data import validate


def test_tokenizer_clips_state_to_unit_interval_eliminating_minus_one():
    tokenizer = PaligemmaTokenizer(512)
    state = np.linspace(-3.5, 3.5, 58, dtype=np.float32)
    state[0] = -10.0
    state[1] = -1.0001
    state[2] = -1.0
    state[55] = 1.0
    state[56] = 1.0001
    state[57] = 10.0
    tokens, mask = tokenizer.tokenize("Open the tube cap", state)
    decoded = tokenizer._tokenizer.decode(tokens[mask].tolist())
    assert " -1" not in decoded and "State: -1" not in decoded
    state_part = decoded.split("State: ")[1].split(";")[0]
    bins = [int(x) for x in state_part.split()]
    assert len(bins) == 58
    assert min(bins) == 0 and max(bins) == 255
    assert bins[0] == 0 and bins[1] == 0 and bins[2] == 0
    assert bins[55] == 255 and bins[56] == 255 and bins[57] == 255


def test_preprocess_observation_uses_independent_rng_per_camera():
    img = jnp.broadcast_to(jnp.linspace(-0.4, 0.4, 32, dtype=jnp.float32)[None, :, None, None], (2, 32, 32, 3))
    obs = base_model.Observation(
        images={
            "base_0_rgb": img,
            "left_wrist_0_rgb": img,
            "right_wrist_0_rgb": img,
        },
        image_masks={
            "base_0_rgb": jnp.ones((2,), dtype=jnp.bool_),
            "left_wrist_0_rgb": jnp.ones((2,), dtype=jnp.bool_),
            "right_wrist_0_rgb": jnp.ones((2,), dtype=jnp.bool_),
        },
        state=jnp.zeros((2, 58), dtype=jnp.float32),
    )
    out = base_model.preprocess_observation(
        jax.random.key(7),
        obs,
        train=True,
        image_resolution=(32, 32),
        spatial_augmentation_excluded=("base_0_rgb",),
    )
    left = np.asarray(out.images["left_wrist_0_rgb"])
    right = np.asarray(out.images["right_wrist_0_rgb"])
    base = np.asarray(out.images["base_0_rgb"])
    assert not np.allclose(left, right), "Wrist cameras must receive independent ColorJitter RNGs"
    assert not np.allclose(base, left), "Head and wrist cameras must receive independent ColorJitter RNGs"


def test_affordance_only_train_step_calls_compute_loss_with_metrics():
    from flax import nnx
    from openpi.training import config as native_config, optimizer
    from openpi.training.utils import TrainState

    class AffordanceOnlyModel(base_model.BaseModel):
        def __init__(self):
            super().__init__(58, 4, 32)
            self.w = nnx.Linear(58, 58, rngs=nnx.Rngs(0))

        def compute_loss(self, rng, obs, actions, *, train=False):
            raise AssertionError("Affordance-only runs must call compute_loss_with_metrics")

        def compute_loss_with_metrics(self, rng, obs, actions, *, train=False):
            pred = self.w(obs.state)[:, None, :]
            action_loss = jnp.mean((pred - actions) ** 2)
            return action_loss + 0.003 * jnp.asarray(2.0), {
                "loss_action": action_loss,
                "affordance_ce": jnp.asarray(2.0),
                "affordance_token_accuracy": jnp.asarray(0.5),
                "affordance_points": jnp.asarray(1.0),
            }

        def sample_actions(self, rng, obs, **kwargs):
            return jnp.zeros((obs.state.shape[0], 4, 58))

    net = AffordanceOnlyModel()
    cfg = native_config.TrainConfig(
        name="aff",
        exp_name="aff",
        model=SharpaConfig(bbox_loss_weight=0.0, affordance_loss_weight=0.003),
        freeze_filter=nnx.Nothing,
    )
    params = nnx.state(net)
    tx = optimizer.create_optimizer(cfg.optimizer, cfg.lr_schedule)
    state = TrainState(
        step=jnp.int32(0),
        params=params,
        model_def=nnx.graphdef(net),
        tx=tx,
        opt_state=tx.init(params),
        ema_decay=0.99,
        ema_params=params,
    )
    batch = (
        SharpaObservation(images={}, image_masks={}, state=jnp.ones((2, 58)), action_valid=jnp.ones((2, 4), bool)),
        jnp.zeros((2, 4, 58)),
    )
    vendor = vendor_module()
    _, info = vendor.train_step(cfg, jax.random.key(0), state, batch)
    assert "loss_action" in info and "affordance_ce" in info and "affordance_points" in info
    assert np.isclose(float(info["affordance_ce"]), 2.0)


def test_realtime_patch_supports_trained_guided_and_off_rtc(monkeypatch):
    from flax import nnx

    original_siglip = pi0._siglip.Module

    def tiny_siglip(*args, **kwargs):
        kwargs.update(variant=None, width=32, depth=1, mlp_dim=64, num_heads=2, patch_size=(32, 32))
        return original_siglip(*args, **kwargs)

    monkeypatch.setattr(pi0._siglip, "Module", tiny_siglip)
    pi0_realtime.install_realtime_patch()
    config = SharpaConfig(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=8,
        max_token_len=16,
        dtype="float32",
        train_time_rtc_max_delay=4,
    )
    model = config.create(jax.random.key(0))
    obs = config.fake_obs()

    # 1) RTC off
    out_off = nnx.jit(lambda m: m.sample_actions(jax.random.key(1), obs, num_steps=2))(model)
    assert out_off.shape == (1, 8, 58) and bool(jnp.isfinite(out_off).all())

    # 2) Trained RTC (action_prefix + prefix_length passed cleanly through realtime patch)
    prefix = jnp.full((1, 8, 58), 0.25, dtype=jnp.float32)
    out_trained = nnx.jit(
        lambda m: m.sample_actions(
            jax.random.key(2), obs, num_steps=2, action_prefix=prefix, prefix_length=3
        )
    )(model)
    assert out_trained.shape == (1, 8, 58) and bool(jnp.isfinite(out_trained).all())
    np.testing.assert_allclose(np.asarray(out_trained[0, :3]), 0.25, atol=1e-6)

    # 3) Guided RTC (prev_action_chunk + guidance mode)
    out_guided = nnx.jit(
        lambda m: m.sample_actions(
            jax.random.key(3),
            obs,
            num_steps=2,
            prev_action_chunk=prefix,
            prefix_attention_start=2,
            prefix_attention_horizon=5,
            prefix_attention_schedule="exp",
            max_guidance_weight=5.0,
            rtc_sample_mode="guidance",
        )
    )(model)
    assert out_guided.shape == (1, 8, 58) and bool(jnp.isfinite(out_guided).all())


def test_prepare_val_split_diagnostics_and_validate_no_leakage(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPI_VIDEO_BACKEND", "pyav")
    src = tmp_path / "src"
    make_source(src, lengths=(4, 5, 6))
    out = tmp_path / "prepared"
    prepare([str(src)], out, val_ratio=0.34, split_seed=7)

    split = json.loads((out / "split.json").read_text())
    assert len(split["val_episodes"]) == 1
    assert len(split["train_episodes"]) == 2
    assert set(split["train_episodes"]).isdisjoint(set(split["val_episodes"]))

    train_ds = SharpaDataset(out, split="train")
    val_ds = SharpaDataset(out, split="val")
    all_ds = SharpaDataset(out, split="all")
    assert len(train_ds) + len(val_ds) == len(all_ds) == 15
    assert np.intersect1d(train_ds.anchors, val_ds.anchors).size == 0

    # Stats must be computed strictly over training-split frames
    stats = json.loads((out / "stats.json").read_text())
    assert stats["state"]["count"] == len(train_ds)
    assert (out / "diagnostics.json").is_file()

    report = validate(out, decode=True)
    assert report["training_anchors"] == len(train_ds)
    assert report["validation_anchors"] == len(val_ds)
    assert report["diagnostics"]["state"]["count"] == len(train_ds)
    assert "max_minmax_to_q98_ratio" in report["diagnostics"]["actions"]


def test_generic_bbox_v8_multi_source_and_query_encoding(tmp_path):
    src_a = tmp_path / "batch_a"
    src_b = tmp_path / "batch_b"
    for src in (src_a, src_b):
        (src / "meta").mkdir(parents=True)
        (src / "meta/info.json").write_text(
            json.dumps({"features": {f"observation.images.{HEAD_CAMERA}": {"shape": [720, 1280, 3]}}})
        )
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "sources": [str(src_a), str(src_b)],
                "frames": 4,
                "episodes": [
                    {"source": str(src_a), "source_episode": 0, "start": 0, "end": 2},
                    {"source": str(src_b), "source_episode": 0, "start": 2, "end": 4},
                ],
            }
        )
    )
    np.save(tmp_path / "anchors.npy", [0, 1, 2, 3])
    ann = tmp_path / "generic_bbox.json"
    ann.write_text(
        json.dumps(
            {
                "version": "generic_v1",
                "dataset_ids": ["batch_a", "batch_b"],
                "camera": HEAD_CAMERA,
                "image_size": [1280, 720],
                "coordinate_space": "full_image_xyxy_pixels",
                "targets": [
                    {"name": "target_tube", "kind": "box", "query": "Locate the target tube in the head image."},
                    {"name": "grasp_pt", "kind": "point", "query": "Locate the grasp point in the head image."},
                ],
                "annotations": [
                    {"dataset_id": "batch_a", "episode_index": 0, "frame_index": 1, "target_tube": [0, 0, 1280, 720]},
                    {"dataset_id": "batch_b", "episode_index": 0, "frame_index": 0, "grasp_pt": [640, 360]},
                ],
            }
        )
    )
    targets, summary = load_bbox_targets(tmp_path, ann)
    assert targets.shape == (4, 2, 4)
    np.testing.assert_array_equal(targets[1, 0], [224, 0, 800, 1023])
    np.testing.assert_array_equal(targets[2, 1], [512, 512, -1, -1])
    assert summary["query_coord_counts"] == [4, 2]
    assert summary["labeled_anchors"] == 2
    token_ids = encode_bbox_queries(summary["version"], queries=summary["queries"])
    assert len(token_ids) == 2 and all(len(ids) > 0 for ids in token_ids)


def test_action_postprocess_safety_and_rtc_prefix_invariance():
    # 1) Serial mode: blending + limits + velocity clamping
    stats = {
        "actions": {
            "min": np.full(58, -1.0).tolist(),
            "max": np.full(58, 1.0).tolist(),
        }
    }
    lo, hi = soft_limits_from_stats(stats, margin_rad=0.1)
    cfg = PostprocessConfig(
        control_hz=30.0,
        max_arm_speed_rad_s=0.9,
        max_hand_speed_rad_s=3.0,
        blend_duration_s=0.1,
        joint_min=lo,
        joint_max=hi,
    )
    pp = Joint58Postprocessor(cfg)
    anchor = np.zeros(58, dtype=np.float32)
    raw = np.full((50, 58), 2.0, dtype=np.float32)
    out, tel = pp.process_chunk(raw, anchor_state=anchor, prefix_length=0, apply_blend=True)
    assert tel["blended_steps"] == 3
    assert tel["limit_clipped_dims"] > 0
    assert tel["rate_limited_steps"] > 0
    assert float(np.max(out)) <= 1.1 + 1e-5
    diffs = np.abs(np.diff(np.vstack([anchor[None], out]), axis=0))
    assert float(np.max(diffs[:, ARM_SLICE_INDICES])) <= 0.9 / 30.0 + 1e-5
    assert float(np.max(diffs[:, HAND_SLICE_INDICES])) <= 3.0 / 30.0 + 1e-5

    # 2) Trained RTC mode: committed prefix MUST be bit-identical even if outside limits,
    #    and continuation ramps smoothly back without instantaneous jumps.
    raw_rtc = np.full((50, 58), 0.5, dtype=np.float32)
    raw_rtc[:4] = 1.8  # Deliberately outside soft limits to prove prefix protection
    out_rtc, tel_rtc = pp.process_chunk(raw_rtc, anchor_state=anchor, prefix_length=4, apply_blend=True)
    assert tel_rtc["blended_steps"] == 0
    assert tel_rtc["prefix_preserved"] is True
    np.testing.assert_array_equal(out_rtc[:4], raw_rtc[:4])
    rtc_diffs = np.abs(np.diff(out_rtc[3:], axis=0))
    assert float(np.max(rtc_diffs[:, ARM_SLICE_INDICES])) <= 0.9 / 30.0 + 1e-5
    assert float(np.max(out_rtc[-1])) <= 1.1 + 1e-5

    # And when committed prefix is inside soft limits while tail exceeds limits, tail stays <= 1.1
    raw_rtc_in = np.full((50, 58), 2.0, dtype=np.float32)
    raw_rtc_in[:4] = 0.9
    out_rtc_in, tel_rtc_in = pp.process_chunk(raw_rtc_in, anchor_state=anchor, prefix_length=4, apply_blend=True)
    np.testing.assert_array_equal(out_rtc_in[:4], raw_rtc_in[:4])
    assert tel_rtc_in["limit_clipped_dims"] > 0
    assert float(np.max(out_rtc_in[4:])) <= 1.1 + 1e-5

    # 3) Reject large jump guard
    strict = Joint58Postprocessor(
        PostprocessConfig(max_initial_jump_arm_rad=0.2, reject_large_jump=True)
    )
    with pytest.raises(ValueError, match="Initial arm joint jump"):
        strict.process_chunk(np.full((50, 58), 0.5, dtype=np.float32), anchor_state=anchor)

    # 4) Joint58RTCQueue H=50 committed prefix sampling
    q = Joint58RTCQueue(hz=30.0, horizon=50, action_dim=58)
    chunk = np.arange(50 * 58, dtype=np.float32).reshape(50, 58)
    t0 = 1_000_000_000
    assert q.accept(chunk, anchor_ns=t0, delay=0, now_ns=t0)
    assert q.remaining_actions(t0) == 50
    t_query = t0 + round(8 * 1e9 / 30.0)
    pref = q.prefix(t_query, delay=6)
    np.testing.assert_array_equal(pref, chunk[8:14])
    # Late arrival after cutover must be rejected
    assert not q.accept(chunk, anchor_ns=t0, delay=2, now_ns=t0 + round(5 * 1e9 / 30.0))


def test_serve_pi05_3rgb_washcrop_rtc_modes_and_rxmotion_client():
    class FakeBackend:
        def __init__(self):
            self.last_inputs = None

        def infer(self, inputs):
            self.last_inputs = inputs
            out = np.zeros((50, 58), dtype=np.float32) + 0.1
            if "action_prefix" in inputs and inputs.get("prefix_length", 0) > 0:
                n = int(inputs["prefix_length"])
                out[:n] = inputs["action_prefix"][:n] + 1e-6  # simulate tiny fp32 roundtrip
            elif "prev_action_chunk" in inputs:
                out[:4] = inputs["prev_action_chunk"][:4]
            return {"actions": out, "policy_timing": {"infer_ms": 1.0}}

    # Full 3-RGB manifest (openbag / t03-clean3rgb / v3-task4)
    manifest_3rgb = {
        "contract_version": PI05_CONTRACT_VERSION,
        "normalization": "q01q99",
        "state_clip_range": [-1.0, 1.0],
        "model": {"action_horizon": 50, "action_dim": 58, "train_time_rtc_max_delay": 10},
        "dataset": {"fps": 30, "tasks": ["Open the bag"], "visual_preprocessing": {}},
    }
    backend = FakeBackend()
    server = Pi05SharpaPolicy(backend, manifest_3rgb, rtc_mode="trained", allow_mode_override=True)
    assert server.cameras == CAMERAS
    assert server.metadata["rgb_views"] == list(CAMERAS)
    assert server.metadata["rtc"]["mode"] == "trained"
    assert warmup_policy(server)["actions"].shape == (50, 58)

    # Trained RTC prefix exact snapping
    imgs = {c: np.zeros((64, 64, 3), dtype=np.uint8) for c in CAMERAS}
    prefix = np.linspace(-0.5, 0.5, 4 * 58, dtype=np.float32).reshape(4, 58)
    res_trained = server.infer(
        {"images": imgs, "state": np.zeros(58, np.float32), "rtc/action_prefix": prefix, "rtc/inference_delay": 4}
    )
    np.testing.assert_array_equal(res_trained["actions"][:4], prefix)
    assert res_trained["prefix_length"] == 4

    # Guided RTC routing
    prev = np.full((50, 58), 0.3, dtype=np.float32)
    res_guided = server.infer(
        {
            "images": imgs,
            "state": np.zeros(58, np.float32),
            "rtc_mode": "guided",
            "prev_action_chunk": prev,
            "prefix_attention_start": 4,
            "prefix_attention_horizon": 12,
        }
    )
    assert backend.last_inputs["rtc_sample_mode"] == "guidance"
    assert res_guided["rtc_mode"] == "guided"

    # Generic RxMotion 3-RGB client roundtrip
    cfg_3rgb = json.loads(
        (Path(__file__).resolve().parents[1] / "scripts/sharpa_pi05/pi05_rxmotion_3rgb.json").read_text()
    )
    client = Pi05Joint58Client(cfg_3rgb, mode="joint")
    client.validate_metadata(server.metadata, fps=30)
    snapshot = {
        "left_arm": np.zeros(7, np.float32),
        "left_hand": np.zeros(22, np.float32),
        "right_arm": np.zeros(7, np.float32),
        "right_hand": np.zeros(22, np.float32),
        **imgs,
        "rtc/action_prefix": prefix,
        "rtc/inference_delay": 4,
    }
    frames = client.infer(server, snapshot, "Open the bag")
    assert len(frames) == 50
    np.testing.assert_allclose(frames[0]["left_arm"], prefix[0, :7], atol=1e-6)

    # 2-camera WashCrop manifest rejects 3-RGB client
    manifest_2rgb = {
        **manifest_3rgb,
        "dataset": {
            "fps": 30,
            "tasks": ["Attach tip"],
            "visual_preprocessing": {
                "camera_masks": {"head_color": True, "left_wrist_color": False, "right_wrist_color": True},
                "camera_crops": {
                    "right_wrist_color": {"source_shape": [720, 1280, 3], "xywh": [0, 160, 500, 500]}
                },
            },
        },
    }
    server_2rgb = Pi05SharpaPolicy(FakeBackend(), manifest_2rgb, rtc_mode="trained")
    assert server_2rgb.cameras == ("head_color", "right_wrist_color")
    assert warmup_policy(server_2rgb)["actions"].shape == (50, 58)
    with pytest.raises(ValueError, match="rgb_views"):
        client.validate_metadata(server_2rgb.metadata, fps=30)


def test_archive_rolling_train_state_pruning(tmp_path):
    def make_ckpt(step):
        ckpt = tmp_path / "local" / str(step)
        (ckpt / "params").mkdir(parents=True, exist_ok=True)
        (ckpt / "train_state").mkdir(parents=True, exist_ok=True)
        (ckpt / "params/_METADATA").write_text("{}")
        (ckpt / "train_state/_METADATA").write_text("{}")
        (ckpt / "training_manifest.json").write_text("{}")
        (ckpt / "workbench.json").write_text("{}")
        return ckpt

    arc = tmp_path / "oss_latest"
    archive_checkpoint(make_ckpt(10), arc, completed_step=10, steps_per_epoch=50, archive_train_state="latest")
    assert (arc / "checkpoints/10/train_state/_METADATA").is_file()

    summary20 = archive_checkpoint(
        make_ckpt(20), arc, completed_step=20, steps_per_epoch=50, archive_train_state="latest"
    )
    assert summary20["pruned_train_state_steps"] == [10]
    assert not (arc / "checkpoints/10/train_state").exists()
    assert (arc / "checkpoints/10/params/_METADATA").is_file()
    assert (arc / "checkpoints/20/train_state/_METADATA").is_file()
    m10 = json.loads((arc / "checkpoints/10/archive_complete.json").read_text())
    assert m10["train_state_archived"] is False and m10["train_state_pruned_by_step"] == 20

    # 'all' retains every train_state; 'none' copies no train_state
    arc_all = tmp_path / "oss_all"
    archive_checkpoint(make_ckpt(10), arc_all, completed_step=10, steps_per_epoch=50, archive_train_state="all")
    archive_checkpoint(make_ckpt(20), arc_all, completed_step=20, steps_per_epoch=50, archive_train_state="all")
    assert (arc_all / "checkpoints/10/train_state/_METADATA").is_file()
    assert (arc_all / "checkpoints/20/train_state/_METADATA").is_file()

    arc_none = tmp_path / "oss_none"
    archive_checkpoint(make_ckpt(10), arc_none, completed_step=10, steps_per_epoch=50, archive_train_state="none")
    assert (arc_none / "checkpoints/10/params/_METADATA").is_file()
    assert not (arc_none / "checkpoints/10/train_state").exists()


def test_dlc_launch_v1_defaults(tmp_path):
    ds = tmp_path / "prepared"
    ds.mkdir()
    for name in ("v1.mp4", "v2.mp4", "v3.mp4"):
        (tmp_path / name).write_bytes(b"0" * 128)
    n = 64
    np.save(ds / "state.npy", np.zeros((n, 58), dtype=np.float32))
    np.save(ds / "actions.npy", np.zeros((n, 58), dtype=np.float32))
    np.save(ds / "timestamp.npy", np.arange(n, dtype=np.float64) / 30.0)
    np.save(ds / "episode.npy", np.zeros(n, dtype=np.int32))
    np.save(ds / "task.npy", np.zeros(n, dtype=np.int32))
    np.save(ds / "anchors.npy", np.arange(n, dtype=np.int64))
    np.save(ds / "target_end.npy", np.full(n, n, dtype=np.int64))
    (ds / "metadata.json").write_text(
        json.dumps(
            {
                "version": 1,
                "frames": n,
                "anchors": n,
                "action_dim": 58,
                "action_mode": "absolute_joint",
                "fields": [list(x) for x in FIELDS],
                "cameras": list(CAMERAS),
                "sources": ["/mnt/data/zsh/data/TJ_sharpa/dummy"],
                "tasks": ["dummy"],
                "visual_preprocessing": {},
                "episodes": [
                    {
                        "start": 0,
                        "end": n,
                        "fps": 30.0,
                        "videos": {
                            "head_color": {"path": str(tmp_path / "v1.mp4"), "offset": 0.0},
                            "left_wrist_color": {"path": str(tmp_path / "v2.mp4"), "offset": 0.0},
                            "right_wrist_color": {"path": str(tmp_path / "v3.mp4"), "offset": 0.0},
                        },
                    }
                ],
            }
        )
    )
    (ds / "stats.json").write_text(
        json.dumps(
            {
                k: {
                    "mean": np.zeros(58).tolist(),
                    "std": np.ones(58).tolist(),
                    "q01": np.full(58, -1.0).tolist(),
                    "q99": np.full(58, 1.0).tolist(),
                    "min": np.full(58, -1.5).tolist(),
                    "max": np.full(58, 1.5).tolist(),
                }
                for k in ("state", "actions")
            }
        )
    )
    plan = build_plan(
        run_id="v1-default-test",
        run_root=tmp_path / "runs/v1-default-test",
        prepared_data=ds,
        gpus=4,
        batch_size=64,
        epochs=1,
    )
    assert plan["contract_version"] == PI05_CONTRACT_VERSION
    assert plan["normalization"] == "q01q99"
    assert plan["state_clip_range"] == [-1.0, 1.0]
    assert plan["archive_train_state"] == "latest"
    assert plan["bbox_loss_weight"] == 0.0
    assert DEFAULT_BBOX_LOSS_WEIGHT == 0.003


def test_eval_pi05_open_loop_and_rtc_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPI_VIDEO_BACKEND", "pyav")
    src = tmp_path / "src"
    make_source(src, lengths=(20, 20, 20))
    out = tmp_path / "prepared"
    prepare([str(src)], out, val_ratio=0.34, split_seed=3)
    val_ds = SharpaDataset(out, split="val")

    class SmoothMockBackend:
        def infer(self, inputs):
            state = np.asarray(inputs["state"], dtype=np.float32)
            chunk = np.repeat(state[None, :], 50, axis=0)
            if "action_prefix" in inputs and inputs.get("prefix_length", 0) > 0:
                n = int(inputs["prefix_length"])
                chunk[:n] = inputs["action_prefix"][:n]
                chunk[n:] = inputs["action_prefix"][n - 1]
            elif "prev_action_chunk" in inputs:
                chunk[:4] = inputs["prev_action_chunk"][:4]
            return {"actions": chunk}

    manifest = {
        "contract_version": PI05_CONTRACT_VERSION,
        "normalization": "q01q99",
        "model": {"action_horizon": 50, "action_dim": 58, "train_time_rtc_max_delay": 10},
        "dataset": {"fps": 10, "tasks": ["test task"], "visual_preprocessing": {}},
    }
    policy = Pi05SharpaPolicy(SmoothMockBackend(), manifest, rtc_mode="trained", allow_mode_override=True)
    report = evaluate_policy(
        policy,
        val_ds,
        max_samples=8,
        rtc_delays=(0, 4, 8),
        rtc_stride=4,
        max_rtc_pairs=4,
        compare_guided=True,
    )
    assert report["gate_passed"] is True
    assert report["split"] == "val"
    assert report["checks"]["trained_rtc_prefix_exact"] is True
    assert report["rtc"]["4"]["prefix_max_abs_err_rad"] == 0.0
    assert "cutover_arm_jump_guided_mean_rad" in report["rtc"]["4"]

    # Failing threshold must trip gate_passed=False
    failed = evaluate_policy(policy, val_ds, max_samples=4, rtc_delays=(0,), max_arm_mae_rad=1e-9)
    assert failed["gate_passed"] is False
    assert failed["checks"]["arm_mae_within_limit"] is False


def test_v1_bundled_adapter_is_self_contained(tmp_path):
    import dataclasses
    import subprocess
    import sys

    from config import STATE_CLIP_RANGE, build
    from openpi.shared import normalize
    from train import write_deployment_metadata
    from workbench_export import validate_workbench_export

    ds = tmp_path / "data"
    ds.mkdir()
    raw = {
        k: dict(
            mean=np.zeros(58).tolist(),
            std=np.ones(58).tolist(),
            q01=np.full(58, -1.0).tolist(),
            q99=np.full(58, 1.0).tolist(),
        )
        for k in ("state", "actions")
    }
    (ds / "stats.json").write_text(json.dumps(raw))
    settings = dict(
        dataset=str(ds),
        output=str(tmp_path / "run"),
        pretrained="/unused/base",
        batch_size=2,
        steps=2,
        save_freq=1,
        fsdp_devices=1,
        workers=0,
    )
    cfg = build(settings)
    norms = normalize.load(Path(cfg.data.assets.assets_dir) / cfg.data.assets.asset_id)
    cp = tmp_path / "run/2"
    cp.mkdir(parents=True)
    normalize.save(cp / "assets/sharpa58_q01q99", norms)
    manifest = dict(
        version=1,
        contract_version=PI05_CONTRACT_VERSION,
        state_clip_range=list(STATE_CLIP_RANGE),
        settings=settings,
        model=dataclasses.asdict(cfg.model),
        fields=FIELDS,
        cameras=CAMERAS,
        normalization="q01q99",
        finetune="full_model",
        loss="global_valid_action_elements",
        optimizer=dataclasses.asdict(cfg.optimizer),
        lr_schedule=dataclasses.asdict(cfg.lr_schedule),
        ema_decay=0.99,
        deployment_params="EMA",
        dataset=dict(fps=30, sources=["/data/source"], frames=20, episodes=2),
    )
    write_deployment_metadata(cp, manifest)
    validate_workbench_export(cp, 2)
    wb = json.loads((cp / "workbench.json").read_text())
    saved_manifest = json.loads((cp / "training_manifest.json").read_text())
    assert saved_manifest["contract_version"] == PI05_CONTRACT_VERSION
    assert saved_manifest["state_clip_range"] == [-1.0, 1.0]
    # Keep workbench.json strictly Panyi-schema compatible (no unknown top-level keys).
    assert "contract_version" not in wb and "state_clip_range" not in wb and "serve_entrypoint" not in wb
    assert (cp / "adapter/pi05_rxmotion_3rgb.json").is_file()
    assert (cp / "adapter/pi05_rtc_rxmotion.py").is_file()
    assert (cp / "adapter/eval_pi05.py").is_file()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import action_postprocess, serve_pi05, pi05_rxmotion, pi05_rtc_rxmotion, eval_pi05, infer; "
            "assert serve_pi05.PI05_CONTRACT_VERSION == 'pi05_sharpa_v1.0'",
        ],
        cwd=cp / "adapter",
        check=True,
    )


def test_isolate_bbox_positions_resets_every_slot_and_preserves_actions():
    from model import isolate_bbox_positions

    # Batch of 2 with different valid observation prefix lengths (sample 0: 3 valid, sample 1: 5 valid).
    prefix_mask = jnp.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=jnp.bool_)
    block_lengths = (4, 6, 3)
    total_box = sum(block_lengths)
    suffix_len = 5
    full_mask = jnp.concatenate(
        [prefix_mask, jnp.ones((2, total_box + suffix_len), dtype=jnp.bool_)], axis=1
    )
    raw_pos = jnp.cumsum(full_mask, axis=1) - 1
    pos = isolate_bbox_positions(raw_pos, prefix_length=5, block_lengths=block_lengths)

    # Every isolated query block starts right after each sample's real observation count (3 and 5).
    np.testing.assert_array_equal(pos[0, 5:9], [3, 4, 5, 6])
    np.testing.assert_array_equal(pos[0, 9:15], [3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(pos[0, 15:18], [3, 4, 5])
    np.testing.assert_array_equal(pos[1, 9:15], [5, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(pos[1, 15:18], [5, 6, 7])

    # Action suffix RoPE positions match bbox-free inference exactly.
    no_box_mask = jnp.concatenate([prefix_mask, jnp.ones((2, suffix_len), dtype=jnp.bool_)], axis=1)
    expected_action_pos = (jnp.cumsum(no_box_mask, axis=1) - 1)[:, 5:]
    np.testing.assert_array_equal(pos[:, 5 + total_box :], expected_action_pos)


def test_small_dataset_warmup_scales_proportionally_and_preserves_large_default(tmp_path):
    from config import build

    ds = tmp_path / "data"
    ds.mkdir()
    raw = {
        k: dict(
            mean=np.zeros(58).tolist(),
            std=np.ones(58).tolist(),
            q01=np.full(58, -1.0).tolist(),
            q99=np.full(58, 1.0).tolist(),
        )
        for k in ("state", "actions")
    }
    (ds / "stats.json").write_text(json.dumps(raw))
    expected = {1: 0, 2: 1, 100: 10, 3000: 300, 16270: 1000}
    for total_steps, want_warmup in expected.items():
        cfg = build(
            dict(
                dataset=str(ds),
                output=str(tmp_path / f"run_{total_steps}"),
                pretrained="/unused/base",
                batch_size=2,
                steps=total_steps,
                save_freq=1,
                fsdp_devices=1,
                workers=0,
            )
        )
        assert cfg.lr_schedule.warmup_steps == want_warmup
        sched = cfg.lr_schedule.create()
        assert np.isfinite(float(sched(0)))
        assert np.isfinite(float(sched(total_steps)))


def test_async_joint58_rtc_controller_full_cycle_and_starvation_recovery():
    from pi05_rtc_rxmotion import AsyncJoint58RTCController

    class FakeServer:
        def infer(self, inputs):
            chunk = np.zeros((50, 58), dtype=np.float32) + 0.2
            if "action_prefix" in inputs and inputs.get("prefix_length", 0) > 0:
                n = int(inputs["prefix_length"])
                chunk[:n] = inputs["action_prefix"][:n]
                chunk[n:] = inputs["action_prefix"][n - 1] + 0.005
            return {"actions": chunk}

    manifest = {
        "contract_version": PI05_CONTRACT_VERSION,
        "normalization": "q01q99",
        "model": {"action_horizon": 50, "action_dim": 58, "train_time_rtc_max_delay": 10},
        "dataset": {"fps": 30, "tasks": ["Attach tip"], "visual_preprocessing": {}},
    }
    server = Pi05SharpaPolicy(FakeServer(), manifest, rtc_mode="trained")
    cfg_3rgb = json.loads(
        (Path(__file__).resolve().parents[1] / "scripts/sharpa_pi05/pi05_rxmotion_3rgb.json").read_text()
    )
    client = Pi05Joint58Client(cfg_3rgb, mode="joint")
    ctrl = AsyncJoint58RTCController(
        client, fps=30.0, queue_threshold=20, initial_latency_budget_s=0.12, starvation_grace_s=0.3
    )
    ctrl.validate_metadata(server.metadata)

    # Reject server in rtc_mode='off'
    off_server = Pi05SharpaPolicy(FakeServer(), manifest, rtc_mode="off")
    with pytest.raises(ValueError, match="Async RTC client requires"):
        ctrl.validate_metadata(off_server.metadata)
    ctrl.validate_metadata(server.metadata)

    imgs = {c: np.zeros((32, 32, 3), dtype=np.uint8) for c in CAMERAS}

    def snap(ts_ns):
        return {
            "time_ns": ts_ns,
            "left_arm": np.zeros(7, np.float32),
            "left_hand": np.zeros(22, np.float32),
            "right_arm": np.zeros(7, np.float32),
            "right_hand": np.zeros(22, np.float32),
            **imgs,
        }

    t0 = 10_000_000_000
    period_ns = round(1e9 / 30.0)
    assert ctrl.should_refill(t0, pending=False)
    req0 = ctrl.prepare_request(snap(t0), "Attach tip", t0)
    assert req0["delay"] == 0
    resp0 = server.infer(req0["observation"])
    t_boot = t0 + 100_000_000
    info0 = ctrl.accept_response(resp0, req0, now_ns=t_boot, request_s=0.10)
    assert info0["accepted"] is True and info0["bootstrap"] is True and info0["remaining_actions"] == 50
    cmd0, st0 = ctrl.next_command(t_boot, now_mono=0.1)
    assert cmd0 is not None and not st0["holding"] and st0["fault"] is None
    # Smooth bootstrap blend from resting state (0.0 -> 0.2): first arm step must stay within rate limit.
    assert float(np.max(np.abs(cmd0[ARM_SLICE_INDICES]))) <= 1.0 / 30.0 + 1e-5

    # Advance 32 ticks (~30Hz) from bootstrap arrival so remaining drops below queue_threshold=20
    t_mid = t_boot + 32 * period_ns
    cmd_mid, st_mid = ctrl.next_command(t_mid, now_mono=1.1)
    assert cmd_mid is not None and not st_mid["holding"] and st_mid["fault"] is None
    assert ctrl.should_refill(t_mid, pending=False)

    # Conditioned continuation with committed prefix
    req1 = ctrl.prepare_request(snap(t_mid), "Attach tip", t_mid + 10_000_000)
    assert req1 is not None and 1 <= req1["delay"] <= 10
    resp1 = server.infer(req1["observation"])

    # Mutating committed prefix must be rejected strictly
    bad_resp = {"actions": resp1["actions"].copy()}
    bad_resp["actions"][0, 0] += 0.05
    with pytest.raises(ValueError, match="modified committed joint targets"):
        ctrl.accept_response(bad_resp, req1, now_ns=t_mid + 90_000_000, request_s=0.08)

    info1 = ctrl.accept_response(resp1, req1, now_ns=t_mid + 90_000_000, request_s=0.08)
    assert info1["accepted"] is True and info1["bootstrap"] is False and info1["remaining_actions"] > 30

    # Starvation recovery: advance past trajectory end -> holds last action, then recovers cleanly via refill
    t_starve = t_mid + 60 * period_ns
    cmd_hold, st_hold = ctrl.next_command(t_starve, now_mono=10.0)
    assert cmd_hold is not None and st_hold["holding"] is True and st_hold["entered_hold"] is True
    assert ctrl.underflows == 1
    req_rec = ctrl.prepare_request(snap(t_starve), "Attach tip", t_starve + 10_000_000)
    assert req_rec is not None and req_rec["delay"] >= 1
    resp_rec = server.infer(req_rec["observation"])
    info_rec = ctrl.accept_response(resp_rec, req_rec, now_ns=t_starve + 60_000_000, request_s=0.05)
    assert info_rec["accepted"] is True and info_rec["remaining_actions"] > 30
    # Between recovery accept and activation_ns, must not spam refills or shadow the queued recovery plan.
    t_wait = t_starve + 2 * period_ns
    assert ctrl.should_refill(t_wait, pending=False) is False
    cmd_wait, st_wait = ctrl.next_command(t_wait, now_mono=10.07)
    assert cmd_wait is not None and st_wait["holding"] is True and st_wait["fault"] is None
    assert np.allclose(cmd_wait, cmd_hold, atol=1e-6)
    t_resume = t_starve + round(req_rec["delay"] * (1e9 / 30.0))
    cmd_res, st_res = ctrl.next_command(t_resume, now_mono=10.2)
    assert cmd_res is not None and st_res["holding"] is False and st_res["resumed"] is True
    assert np.allclose(cmd_res, cmd_hold + 0.005, atol=1e-5)

    # Exceeding starvation grace without refill must fault cleanly even while synthetic hold plan is active
    t_starve2 = t_resume + 60 * period_ns
    cmd_hold2, st_hold2 = ctrl.next_command(t_starve2, now_mono=20.0)
    assert cmd_hold2 is not None and st_hold2["entered_hold"] is True
    cmd_hold2_mid, st_hold2_mid = ctrl.next_command(t_starve2 + period_ns, now_mono=20.05)
    assert cmd_hold2_mid is not None and st_hold2_mid["holding"] is True and st_hold2_mid["fault"] is None
    cmd_timeout, st_timeout = ctrl.next_command(t_starve2 + 2 * period_ns, now_mono=20.5)
    assert cmd_timeout is None and st_timeout["fault"] is not None


def test_plan_d_ridge_calibration_and_suffix_tail_masking():
    from flax import nnx
    from model import fit_expanded_readout_ridge, update_expanded_readout_in_state
    from openpi.training import config as native_config, sharding
    from train import vendor_module

    # 1) Ridge calibration recovers exact linear readout on synthetic features and reduces MSE sharply.
    rng = np.random.default_rng(7)
    h = rng.standard_normal((512, 64)).astype(np.float32)
    true_w = rng.standard_normal((64, 26)).astype(np.float32) * 0.25
    true_b = rng.standard_normal((26,)).astype(np.float32) * 0.5
    y = h @ true_w + true_b + rng.standard_normal((512, 26)).astype(np.float32) * 0.05
    w_fit, b_fit, stats = fit_expanded_readout_ridge(h, y, ridge_lambda=0.1)
    assert w_fit.shape == (64, 26) and b_fit.shape == (26,)
    assert stats["after_mse"] < 0.05 * stats["before_mse"]

    # 2) Suffix tail attention masking prevents padded tail rows from leaking into valid action tokens,
    #    and update_expanded_readout_in_state updates both params and ema_params while preserving 0:32.
    cfg = SharpaConfig(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=8,
        max_token_len=16,
        dtype="float32",
        train_time_rtc_max_delay=0,
    )
    net = cfg.create(jax.random.key(0))
    obs = SharpaObservation(
        images={
            "base_0_rgb": jnp.zeros((1, 224, 224, 3), dtype=jnp.float32),
            "left_wrist_0_rgb": jnp.zeros((1, 224, 224, 3), dtype=jnp.float32),
            "right_wrist_0_rgb": jnp.zeros((1, 224, 224, 3), dtype=jnp.float32),
        },
        image_masks={
            "base_0_rgb": jnp.ones((1,), dtype=jnp.bool_),
            "left_wrist_0_rgb": jnp.ones((1,), dtype=jnp.bool_),
            "right_wrist_0_rgb": jnp.ones((1,), dtype=jnp.bool_),
        },
        state=jnp.zeros((1, 58), dtype=jnp.float32),
        tokenized_prompt=jnp.ones((1, 16), dtype=jnp.int32),
        tokenized_prompt_mask=jnp.ones((1, 16), dtype=jnp.bool_),
        action_valid=jnp.array([[True, True, False, False, False, False, False, False]]),
    )
    act_a = jnp.zeros((1, 8, 58), dtype=jnp.float32)
    act_b = act_a.at[:, 2:, :].set(5.0)
    loss_a = net.compute_loss(jax.random.key(99), obs, act_a, train=True)
    loss_b = net.compute_loss(jax.random.key(99), obs, act_b, train=True)
    np.testing.assert_allclose(np.asarray(loss_a), np.asarray(loss_b), atol=1e-6)

    feats, targs, keep = net.calibration_features(jax.random.key(99), obs, act_a)
    assert feats.shape == (1, 8, 64) and targs.shape == (1, 8, 26)
    assert int(jnp.sum(keep)) == 2

    vendor = vendor_module()
    mesh = sharding.make_mesh(len(jax.devices()))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_shard = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    train_cfg = native_config.TrainConfig(
        name="cal", exp_name="cal", model=cfg, freeze_filter=nnx.Nothing, ema_decay=0.99
    )
    tstate, state_shard = vendor.init_train_state(train_cfg, jax.random.key(0), mesh, resume=False)
    old_prefix_k = np.asarray(tstate.params["action_out_proj"]["kernel"].value[:, :32]).copy()
    old_treedef = jax.tree_util.tree_structure(tstate)
    with sharding.set_mesh(mesh):
        updated = update_expanded_readout_in_state(
            tstate,
            jax.device_put(jnp.asarray(w_fit), replicated),
            jax.device_put(jnp.asarray(b_fit), replicated),
            state_sharding=state_shard,
        )
    assert jax.tree_util.tree_structure(updated) == old_treedef
    np.testing.assert_array_equal(np.asarray(updated.params["action_out_proj"]["kernel"].value[:, :32]), old_prefix_k)
    np.testing.assert_allclose(np.asarray(updated.params["action_out_proj"]["kernel"].value[:, 32:]), w_fit, atol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.ema_params["action_out_proj"]["kernel"].value[:, 32:]), w_fit, atol=1e-6)
    np.testing.assert_allclose(np.asarray(updated.ema_params["action_out_proj"]["bias"].value[32:]), b_fit, atol=1e-6)
    # Verify calibrated FSDP state feeds directly into donated vendor.train_step without sharding or aliasing errors.
    batch_size = max(2, len(jax.devices()))
    obs_b = jax.tree.map(lambda x: jnp.repeat(x, batch_size, axis=0), obs)
    act_b_sharded = jax.device_put(jnp.repeat(act_a, batch_size, axis=0), data_shard)
    obs_b_sharded = jax.device_put(obs_b, data_shard)
    step_fn = jax.jit(
        lambda r, s, b: vendor.train_step(train_cfg, r, s, b),
        in_shardings=(replicated, state_shard, data_shard),
        out_shardings=(state_shard, replicated),
        donate_argnums=(1,),
    )
    with sharding.set_mesh(mesh):
        stepped, info = step_fn(jax.random.key(1), updated, (obs_b_sharded, act_b_sharded))
    assert int(stepped.step) == 1 and np.isfinite(float(info["loss"]))


def test_prepare_source_contracts_no_sibling_leakage_and_timestamp_gap(tmp_path):
    from prepare import _load_source_contracts, compute_stats_diagnostics

    src = tmp_path / "washed_src"
    # 4 washed segments with episode IDs 5, 6, 7, 8:
    # 5 and 6 belong to source recording 100; 7 belongs to 101; 8 is excluded by training_selection.json.
    make_source(src, lengths=(5, 5, 6, 5))
    (src / "meta/training_selection.json").write_text(
        json.dumps({"training_episode_indices": [5, 6, 7]})
    )
    (src / "meta/temporal_quality.json").write_text(
        json.dumps({"invalid_by_episode": {"5": {"action.right_arm_joint_pos": [[4, 5]]}, "6": {}, "7": {}}})
    )
    (src / "meta/segment_mapping.json").write_text(
        json.dumps(
            [
                {"washed_episode": 5, "source_episode": 100},
                {"washed_episode": 6, "source_episode": 100},
                {"washed_episode": 7, "source_episode": 101},
                {"washed_episode": 8, "source_episode": 102},
            ]
        )
    )
    sels, qual, groups, holdout = _load_source_contracts([str(src)])
    assert sels[str(src.resolve())] == [5, 6, 7]
    assert "action.right_arm_joint_pos" in qual[str(src.resolve())]["5"]
    assert groups[str(src.resolve())][5] == groups[str(src.resolve())][6] == 100
    assert holdout == {}

    out = tmp_path / "prepared_grouped"
    prepare(
        [str(src)],
        out,
        selections=sels,
        quality=qual,
        val_ratio=0.5,
        split_seed=7,
        recording_groups=groups,
    )
    split = json.loads((out / "split.json").read_text())
    assert split["mode"] == "source_recording_group_random"
    # Sibling segments 0 and 1 (washed IDs 5 and 6, source recording 100) MUST stay on the same side.
    assert (0 in split["train_episodes"]) == (1 in split["train_episodes"])
    # Excluded segment 8 must not exist in metadata episodes.
    meta = json.loads((out / "metadata.json").read_text())
    assert [e["source_episode"] for e in meta["episodes"]] == [5, 6, 7]
    # Swapping train/val anchors must fail validate().
    report = validate(out, decode=False)
    assert report["episodes"] == 3
    a_tr = np.load(out / "anchors.npy")
    a_va = np.load(out / "val_anchors.npy")
    np.save(out / "anchors.npy", a_va)
    np.save(out / "val_anchors.npy", a_tr)
    with pytest.raises(ValueError, match="outside split.json"):
        validate(out, decode=False)

    # Collapsed quantile with a single excursion must be flagged rather than hidden as ratio=1.0.
    arr = np.zeros((1000, 58), dtype=np.float32)
    arr[0, 12] = 0.1
    st = {
        k: {
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
            "min": arr.min(0).tolist(),
            "max": arr.max(0).tolist(),
        }
        for k in ("state", "actions")
    }
    diag = compute_stats_diagnostics(st, arr, arr)
    assert 12 in diag["actions"]["collapsed_quantile_outlier_dims"]
    assert diag["actions"]["max_minmax_to_q98_ratio"] > 1e4


def test_serving_client_continuity_queue_bounds_and_eval_gate_hardening(tmp_path, monkeypatch):
    from bbox import BOX_QUERIES, LEGACY_QUERY_IDS, encode_bbox_queries
    from dlc_worker import verify_final_archive
    from infer import _canonicalize_model_dict

    # 1) Legacy schema v1 query encoding remains stable when queries are supplied.
    assert encode_bbox_queries(1, queries=BOX_QUERIES[1]) == LEGACY_QUERY_IDS

    # 2) Frozen SharpaConfig reconstructed from JSON lists stays hashable.
    cfg_dict = {
        "bbox_query_token_ids": [[1, 2], [3, 4]],
        "bbox_query_coord_counts": [4, 4],
    }
    sc = SharpaConfig(**_canonicalize_model_dict(cfg_dict))
    assert isinstance(hash(sc), int)

    # 3) Fractional-epoch archive verification accepts rounded integer steps.
    verify_final_archive({"step": 12108, "epoch": 9.999707431}, {"steps": 12108, "epochs": 10, "steps_per_epoch": 1709})

    # 4) serve_pi05 rejects num_steps <= 0 and reports raw prefix drift before snapping.
    class DriftingBackend:
        def __init__(self, drift=0.0):
            self.drift = drift

        def infer(self, inputs):
            out = np.zeros((50, 58), dtype=np.float32) + 0.1
            if "action_prefix" in inputs and inputs.get("prefix_length", 0) > 0:
                n = int(inputs["prefix_length"])
                out[:n] = inputs["action_prefix"][:n] + self.drift
            return {"actions": out}

    manifest = {
        "contract_version": PI05_CONTRACT_VERSION,
        "normalization": "q01q99",
        "state_clip_range": [-1.0, 1.0],
        "model": {"action_horizon": 50, "action_dim": 58, "train_time_rtc_max_delay": 10},
        "dataset": {"fps": 30, "tasks": ["task"], "visual_preprocessing": {}},
    }
    server = Pi05SharpaPolicy(DriftingBackend(drift=0.005), manifest, rtc_mode="trained", allow_mode_override=True)
    imgs = {c: np.zeros((32, 32, 3), dtype=np.uint8) for c in CAMERAS}
    with pytest.raises(ValueError, match="num_steps"):
        server.infer({"images": imgs, "state": np.zeros(58, np.float32), "num_steps": 0})
    pref = np.zeros((4, 58), dtype=np.float32)
    resp = server.infer({"images": imgs, "state": np.zeros(58, np.float32), "action_prefix": pref, "prefix_length": 4})
    assert np.isclose(resp["raw_prefix_max_abs_err_rad"], 0.005, atol=1e-6)
    np.testing.assert_array_equal(resp["actions"][:4], pref)

    # 5) 2-RGB WashCrop config carries calibrated velocity limits (1.0/3.0 rad/s), and Pi05Joint58Client
    #    enforces cross-chunk continuity and refuses prefix exemption when server runs in 'off' mode.
    cfg_2rgb = json.loads(
        (Path(__file__).resolve().parents[1] / "scripts/sharpa_pi05/pi05_washcrop_rxmotion.json").read_text()
    )
    assert cfg_2rgb["postprocess"]["max_arm_speed_rad_s"] == 1.0
    assert cfg_2rgb["postprocess"]["max_hand_speed_rad_s"] == 3.0
    cfg_3rgb = json.loads(
        (Path(__file__).resolve().parents[1] / "scripts/sharpa_pi05/pi05_rxmotion_3rgb.json").read_text()
    )
    client = Pi05Joint58Client(cfg_3rgb, mode="joint")

    class OffServer:
        def infer(self, obs):
            return {"actions": np.ones((50, 58), dtype=np.float32), "rtc_mode": "off", "prefix_length": 0}

    snap = {
        "left_arm": np.zeros(7, np.float32),
        "left_hand": np.zeros(22, np.float32),
        "right_arm": np.zeros(7, np.float32),
        "right_hand": np.zeros(22, np.float32),
        **imgs,
        "rtc/action_prefix": np.zeros((4, 58), np.float32),
        "rtc/inference_delay": 4,
    }
    frames_1 = client.infer(OffServer(), snap, "task")
    # In 'off' mode, row 0 must NOT be exempted from rate limit (max arm step = 1.0/30 = 0.0333 rad).
    assert float(np.max(np.abs(frames_1[0]["left_arm"]))) <= 1.0 / 30.0 + 1e-5
    # Consecutive serial chunk with lagging feedback must continue from frames_1[7], not jump back to state=0.
    frames_2 = client.infer(OffServer(), snap, "task")
    boundary_arm_step = float(np.max(np.abs(frames_2[0]["left_arm"] - frames_1[7]["left_arm"])))
    assert boundary_arm_step <= 1.0 / 30.0 + 1e-5

    # 6) Joint58RTCQueue rejects expired bootstrap plans and bounds memory across 500 accepts.
    q = Joint58RTCQueue(hz=30.0, horizon=50, action_dim=58)
    chunk = np.zeros((50, 58), dtype=np.float32)
    assert q.accept(chunk, anchor_ns=1_000_000_000, delay=0, now_ns=5_000_000_000) is False
    t = 10_000_000_000
    for step_i in range(500):
        t_cur = t + step_i * 100_000_000
        assert q.accept(chunk, anchor_ns=t_cur, delay=0 if step_i == 0 else 4, now_ns=t_cur)
    assert len(q.plans) < 50

    # 7) eval_pi05 fails gate on delay=0 jump violation, 0 RTC pairs, and raw prefix drift.
    monkeypatch.setenv("OPENPI_VIDEO_BACKEND", "pyav")
    src = tmp_path / "eval_src"
    make_source(src, lengths=(15,))
    prep_out = tmp_path / "eval_prep"
    prepare([str(src)], prep_out)
    ds = SharpaDataset(prep_out)

    class JumpingPolicy:
        cameras = CAMERAS
        horizon = 50
        max_delay = 10
        allow_mode_override = True

        def __init__(self):
            self.calls = 0

        def infer(self, obs):
            self.calls += 1
            val = 0.0 if self.calls % 2 == 1 else 5.0
            return {"actions": np.full((50, 58), val, dtype=np.float32), "raw_prefix_max_abs_err_rad": 0.005}

    rep_delay0 = evaluate_policy(
        JumpingPolicy(), ds, max_samples=4, rtc_delays=(0,), rtc_stride=4, max_cutover_arm_jump_rad=0.1
    )
    assert rep_delay0["checks"]["cutover_arm_jump_within_limit"] is False
    assert rep_delay0["gate_passed"] is False

    rep_nopairs = evaluate_policy(
        JumpingPolicy(), ds, max_samples=4, rtc_delays=(4,), rtc_stride=40, max_cutover_arm_jump_rad=0.1
    )
    assert rep_nopairs["checks"]["trained_rtc_prefix_exact"] is False
    assert rep_nopairs["checks"]["cutover_arm_jump_within_limit"] is False
    assert rep_nopairs["gate_passed"] is False

    rep_drift = evaluate_policy(
        JumpingPolicy(), ds, max_samples=4, rtc_delays=(4,), rtc_stride=4
    )
    assert rep_drift["checks"]["trained_rtc_prefix_exact"] is False
    assert rep_drift["gate_passed"] is False


def test_projection_init_modes_and_58d_calibration_guard(tmp_path):
    from types import SimpleNamespace

    from dlc_launch import build_plan
    from model import DEFAULT_PROJECTION_INIT, pretrained_action_dim
    from train import _should_run_readout_calibration, resolve_projection_init_settings

    # 1) Default mainline mode is ortho_zero_out (no Step-0 calibration); opt-in zero & plan_d work cleanly.
    assert DEFAULT_PROJECTION_INIT == "ortho_zero_out"
    assert resolve_projection_init_settings(None, None) == ("ortho_zero_out", False, "ortho_zero_out_v1")
    assert resolve_projection_init_settings("ortho_zero_out", None) == ("ortho_zero_out", False, "ortho_zero_out_v1")
    assert resolve_projection_init_settings("zero", None) == ("zero", False, "zero_v1")
    assert resolve_projection_init_settings("plan_d", None) == ("plan_d", True, "plan_d_channel_ortho_ridge_v1")
    assert resolve_projection_init_settings("plan_d", False) == ("ortho_zero_out", False, "ortho_zero_out_v1")
    assert resolve_projection_init_settings("ortho_zero_out", True) == ("plan_d", True, "plan_d_channel_ortho_ridge_v1")
    with pytest.raises(ValueError, match="Cannot combine"):
        resolve_projection_init_settings("zero", True)

    # 2) pretrained_action_dim inspects Orbax _METADATA and guards 58-D warm-start checkpoints.
    def write_meta(root: Path, action_dim: int):
        p = root / "params"
        p.mkdir(parents=True, exist_ok=True)
        (p / "_METADATA").write_text(
            json.dumps(
                {
                    "tree_metadata": {
                        "out": {
                            "key_metadata": [
                                {"key": "params", "key_type": 2},
                                {"key": "action_out_proj", "key_type": 2},
                                {"key": "kernel", "key_type": 2},
                            ],
                            "value_metadata": {"write_shape": [1024, action_dim]},
                        }
                    }
                }
            )
        )

    ckpt_32 = tmp_path / "ckpt32"
    ckpt_58 = tmp_path / "ckpt58"
    ckpt_nometa = tmp_path / "ckpt_nometa"
    write_meta(ckpt_32, 32)
    write_meta(ckpt_58, 58)
    assert pretrained_action_dim(ckpt_32 / "params") == 32
    assert pretrained_action_dim(ckpt_58 / "params") == 58
    assert pretrained_action_dim(ckpt_nometa / "params") is None

    def make_state(tail_val: float):
        k = np.zeros((16, 58), dtype=np.float32)
        k[:, :32] = 0.5
        k[:, 32:] = tail_val
        b = np.zeros((58,), dtype=np.float32)
        b[32:] = tail_val
        return SimpleNamespace(
            params={
                "action_out_proj": {
                    "kernel": SimpleNamespace(value=jnp.asarray(k)),
                    "bias": SimpleNamespace(value=jnp.asarray(b)),
                }
            }
        )

    assert _should_run_readout_calibration(ckpt_32, make_state(0.0)) == (True, "expanded_from_32d")
    assert _should_run_readout_calibration(ckpt_58, make_state(0.0))[0] is False
    assert _should_run_readout_calibration(ckpt_58, make_state(0.1))[0] is False
    assert _should_run_readout_calibration(ckpt_nometa, make_state(0.1)) == (False, "expanded_readout_already_nonzero")
    assert _should_run_readout_calibration(ckpt_nometa, make_state(0.0)) == (True, "expanded_from_32d")

    # 3) dlc_launch.build_plan defaults to ortho_zero_out with calibration disabled and supports explicit opt-in.
    src = tmp_path / "proj_src"
    make_source(src, lengths=(12,))
    prep = tmp_path / "proj_prep"
    prepare([str(src)], prep)
    p_default = build_plan(run_id="r-def", run_root=tmp_path / "run_def", prepared_data=prep, gpus=2, batch_size=4)
    assert p_default["projection_init"] == "ortho_zero_out"
    assert p_default["projection_init_contract"] == "ortho_zero_out_v1"
    assert p_default["calibrate_expanded_readout"] is False
    p_zero = build_plan(
        run_id="r-z", run_root=tmp_path / "run_z", prepared_data=prep, gpus=2, batch_size=4, projection_init="zero"
    )
    assert p_zero["projection_init"] == "zero" and p_zero["calibrate_expanded_readout"] is False
    p_plan_d = build_plan(
        run_id="r-d", run_root=tmp_path / "run_d", prepared_data=prep, gpus=2, batch_size=4, projection_init="plan_d"
    )
    assert p_plan_d["projection_init"] == "plan_d" and p_plan_d["calibrate_expanded_readout"] is True


def test_real_robot_deploy_auto_config_eval_sampling_and_staging(tmp_path, monkeypatch):
    import dataclasses

    from config import STATE_CLIP_RANGE, build
    from eval_pi05 import _select_indices
    from infer import DEFAULT_TOKENIZER_REL, resolve_assets_root
    from openpi.shared import normalize
    from pi05_rxmotion import resolve_client_config_for_metadata, resolve_task_prompt
    from stage_deploy import ADAPTER_FILES, stage_checkpoint
    from train import write_deployment_metadata

    # 1) Auto-config matches both 2-RGB dualview and 3-RGB server metadata, enforces expected_checkpoint_id,
    #    and warns on prompt punctuation typos.
    meta_2rgb = {
        "checkpoint_id": "t03-run:15070",
        "action_format": "joint_abs",
        "action_dim": 58,
        "action_horizon": 50,
        "joint_units": "radians",
        "joint_order": ["left_arm:7", "left_hand:22", "right_arm:7", "right_hand:22"],
        "control_hz": 30,
        "rgb_views": ["head_color", "right_wrist_color"],
        "default_prompt": "Attach a pipette tip with the right hand",
        "supported_prompts": ["Attach a pipette tip with the right hand"],
        "rtc": {"mode": "trained", "max_delay": 10},
    }
    cfg2, desc2 = resolve_client_config_for_metadata(meta_2rgb, max_arm_speed_rad_s=0.75)
    assert list(cfg2["cameras"]) == ["head_color", "right_wrist_color"]
    assert cfg2["postprocess"]["max_arm_speed_rad_s"] == 0.75
    assert "auto(" in desc2
    c2 = Pi05Joint58Client({**cfg2, "checkpoint_id": "t03-run:15070"}, mode="joint")
    c2.validate_metadata(meta_2rgb, fps=30)
    c_wrong = Pi05Joint58Client({**cfg2, "checkpoint_id": "t04-run:25980"}, mode="joint")
    with pytest.raises(ValueError, match="checkpoint_id"):
        c_wrong.validate_metadata(meta_2rgb, fps=30)

    prompt_auto, warn_auto = resolve_task_prompt(meta_2rgb, None)
    assert prompt_auto == "Attach a pipette tip with the right hand" and warn_auto is None
    meta_t4 = {
        **meta_2rgb,
        "rgb_views": ["head_color", "left_wrist_color", "right_wrist_color"],
        "default_prompt": "Pick up the test tube, reorient it, and place it on the rack.",
        "supported_prompts": [
            "Pick up the test tube, reorient it, and place it on the rack.",
            "Pick up the left test tube, reorient it, and place it on the rack.",
        ],
    }
    cfg3, _ = resolve_client_config_for_metadata(meta_t4)
    assert list(cfg3["cameras"]) == ["head_color", "left_wrist_color", "right_wrist_color"]
    _, warn_typo = resolve_task_prompt(meta_t4, "Pick up the test tube, reorient it, and place it on the rack")
    assert warn_typo is not None and "supported_prompts" in warn_typo

    # 2) resolve_assets_root prefers bundled tokenizer and rejects missing explicit path.
    tok_dir = tmp_path / "assets_ok"
    (tok_dir / DEFAULT_TOKENIZER_REL).parent.mkdir(parents=True)
    (tok_dir / DEFAULT_TOKENIZER_REL).write_bytes(b"tok")
    assert resolve_assets_root(checkpoint=tok_dir) == tok_dir.resolve()
    with pytest.raises(FileNotFoundError, match="--assets-root"):
        resolve_assets_root(assets_root=tmp_path / "missing_assets")

    # 3) _select_indices fixes multi-source identical-prompt bias and covers all 15 episodes across full range.
    ep_ids = np.repeat(np.arange(15, dtype=np.int64), 330)
    prompts = ["Attach a pipette tip with the right hand"] * len(ep_ids)
    picks = _select_indices(len(ep_ids), 64, prompt_keys=prompts, episode_ids=ep_ids)
    assert len(picks) == 64
    assert len(set(ep_ids[picks].tolist())) == 15
    assert picks[-1] > 4600 and picks[0] < 330

    # 4) evaluate_policy reports client_postprocess telemetry and hand MAE gate.
    monkeypatch.setenv("OPENPI_VIDEO_BACKEND", "pyav")
    src = tmp_path / "eval_src2"
    make_source(src, lengths=(18, 18, 18))
    prep = tmp_path / "eval_prep2"
    prepare([str(src)], prep)
    ds = SharpaDataset(prep)

    class FastJumpBackend:
        def infer(self, inputs):
            chunk = np.zeros((50, 58), dtype=np.float32)
            chunk[:, 29] = np.linspace(0.0, 5.0, 50, dtype=np.float32)  # exceeds 1.0 rad/s
            chunk[:, 36] = 0.5  # hand error > 0.1
            return {"actions": chunk}

    manifest_eval = {
        "contract_version": PI05_CONTRACT_VERSION,
        "normalization": "q01q99",
        "model": {"action_horizon": 50, "action_dim": 58, "train_time_rtc_max_delay": 10},
        "dataset": {"fps": 30, "tasks": ["test task"], "visual_preprocessing": {}},
    }
    pol = Pi05SharpaPolicy(FastJumpBackend(), manifest_eval, rtc_mode="trained", allow_mode_override=True)
    rep = evaluate_policy(
        pol,
        ds,
        max_samples=6,
        rtc_delays=(0,),
        rtc_stride=4,
        max_hand_mae_rad=0.1,
        client_postprocess=PostprocessConfig(control_hz=30.0, max_arm_speed_rad_s=1.0, max_hand_speed_rad_s=3.0),
    )
    assert rep["open_loop"]["covered_episodes"] == 3
    assert rep["open_loop"]["client_postprocess"]["rate_limited_chunk_fraction"] == 1.0
    assert rep["open_loop"]["client_postprocess"]["max_clip_delta_arm_rad"] > 0.5
    assert rep["contract_passed"] is True
    assert rep["quality_thresholds_configured"] is True
    assert rep["checks"]["hand_mae_within_limit"] is False
    assert rep["gate_passed"] is False

    # 5) stage_checkpoint builds an offline-ready inference-only deploy directory with bundled tokenizer.
    ds_stage = tmp_path / "stage_data"
    ds_stage.mkdir()
    raw = {
        k: dict(
            mean=np.zeros(58).tolist(),
            std=np.ones(58).tolist(),
            q01=np.full(58, -1.0).tolist(),
            q99=np.full(58, 1.0).tolist(),
        )
        for k in ("state", "actions")
    }
    (ds_stage / "stats.json").write_text(json.dumps(raw))
    settings = dict(
        dataset=str(ds_stage),
        output=str(tmp_path / "run_stage"),
        pretrained="/unused/base",
        batch_size=2,
        steps=10,
        save_freq=5,
        fsdp_devices=1,
        workers=0,
    )
    cfg = build(settings)
    norms = normalize.load(Path(cfg.data.assets.assets_dir) / cfg.data.assets.asset_id)
    src_cp = tmp_path / "run_stage/checkpoints/10"
    (src_cp / "params").mkdir(parents=True)
    (src_cp / "train_state").mkdir(parents=True)
    (src_cp / "params/_METADATA").write_text("{}")
    (src_cp / "train_state/_METADATA").write_text("{}")
    normalize.save(src_cp / "assets/sharpa58_q01q99", norms)
    stage_manifest = dict(
        version=1,
        contract_version=PI05_CONTRACT_VERSION,
        state_clip_range=list(STATE_CLIP_RANGE),
        projection_init="ortho_zero_out_v1",
        settings=settings,
        model=dataclasses.asdict(cfg.model),
        fields=FIELDS,
        cameras=CAMERAS,
        normalization="q01q99",
        finetune="full_model",
        loss="global_valid_action_elements",
        optimizer=dataclasses.asdict(cfg.optimizer),
        lr_schedule=dataclasses.asdict(cfg.lr_schedule),
        ema_decay=0.99,
        deployment_params="EMA",
        dataset=dict(fps=30, sources=["/data/source"], frames=20, episodes=2, tasks=["Pick up the test tube."]),
    )
    write_deployment_metadata(src_cp, stage_manifest)
    staged_out = tmp_path / "staged/run_stage/ep10"
    cand = stage_checkpoint(src_cp, staged_out, assets_root=tok_dir)
    assert not (staged_out / "train_state").exists()
    assert (staged_out / DEFAULT_TOKENIZER_REL).is_file()
    assert (staged_out / "DEPLOY_COMMANDS.md").is_file()
    assert (staged_out / "deployment_candidate.json").is_file()
    assert all((staged_out / "adapter" / name).is_file() for name in ADAPTER_FILES)
    assert cand["checkpoint_id"] == "run_stage:ep10"
    assert cand["rgb_views"] == ["head_color", "left_wrist_color", "right_wrist_color"]
