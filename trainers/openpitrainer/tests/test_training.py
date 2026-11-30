import dataclasses
import functools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from config import build
from model import SharpaObservation, global_masked_loss, rtc_masks
from openpi.models.model import BaseModel
from train import vendor_module, write_deployment_metadata
from workbench_export import CAMERAS, FIELDS, validate_workbench_export
from openpi.training import config as native_config, optimizer, checkpoints
from openpi.training.utils import TrainState
from openpi.shared import normalize
from checkpoint_io import initialize_checkpoint_dir, save_state


class TinyPolicy(BaseModel):
    """Small network for real native optimizer/save/resume execution, not a VLA substitute."""

    def __init__(self):
        super().__init__(58, 50, 512)
        self.proj = nnx.Linear(58, 58, rngs=nnx.Rngs(9))

    def compute_loss(self, rng, obs, actions, train=False):
        prefix, keep = rtc_masks(obs.action_valid, jnp.array([2, 1]))
        pred = self.proj(obs.state)[:, None, :]
        return global_masked_loss(jnp.mean((pred - actions) ** 2, -1), keep)

    def sample_actions(self, rng, observation, **kwargs):
        return jnp.broadcast_to(self.proj(observation.state)[:, None, :], (2, 50, 58))


def test_native_train_update_and_resume(tmp_path):
    net = TinyPolicy()
    cfg = native_config.TrainConfig(name="smoke", exp_name="smoke", freeze_filter=nnx.Nothing)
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
        SharpaObservation(
            images={},
            image_masks={},
            state=jnp.ones((2, 58)),
            action_valid=jnp.arange(50)[None, :] < jnp.array([50, 3])[:, None],
        ),
        jnp.full((2, 50, 58), 0.5),
    )
    vendor = vendor_module()
    step = jax.jit(functools.partial(vendor.train_step, cfg))
    before = np.array(state.params["proj"]["kernel"].value)
    state, metrics = step(jax.random.key(1), state, batch)
    assert int(state.step) == 1
    assert all(np.isfinite(float(v)) for v in metrics.values())
    after = np.array(state.params["proj"]["kernel"].value)
    assert np.all(np.any(before != after, axis=0)), "every action dimension must update"
    norm = {
        k: normalize.NormStats(
            mean=np.zeros(58), std=np.ones(58), q01=-np.ones(58), q99=np.ones(58)
        )
        for k in ("state", "actions")
    }
    loader = SimpleNamespace(
        data_config=lambda: SimpleNamespace(asset_id="sharpa58_q01q99", norm_stats=norm)
    )
    manager, _ = initialize_checkpoint_dir(
        tmp_path / "run", keep_period=1, overwrite=False, resume=False
    )
    save_state(manager, state, loader, 1, keep_period=1)
    restored = checkpoints.restore_state(manager, state, loader)
    direct, expected = step(jax.random.key(1), state, batch)
    recovered, actual = step(jax.random.key(1), restored, batch)
    for a, b in zip(jax.tree.leaves(direct), jax.tree.leaves(recovered), strict=True):
        np.testing.assert_array_equal(a, b)
    assert int(recovered.step) == 2
    np.testing.assert_array_equal(actual["loss"], expected["loss"])
    manager.close()


def test_config_norms_and_self_contained_adapter(tmp_path):
    dataset = tmp_path / "data"
    dataset.mkdir()
    raw = {
        k: dict(
            mean=np.zeros(58).tolist(),
            std=np.ones(58).tolist(),
            q01=np.linspace(-1, 0, 58).tolist(),
            q99=np.linspace(1, 2, 58).tolist(),
        )
        for k in ("state", "actions")
    }
    (dataset / "stats.json").write_text(json.dumps(raw))
    settings = dict(
        dataset=str(dataset),
        output=str(tmp_path / "run"),
        pretrained="/unused/base",
        batch_size=2,
        steps=2,
        save_freq=1,
        fsdp_devices=1,
        workers=0,
    )
    cfg = build(settings)
    assert cfg.model.action_dim == 58 and cfg.model.train_time_rtc_max_delay == 10
    assert cfg.model.action_horizon == 50 and cfg.ema_decay == 0.99
    norms = normalize.load(Path(cfg.data.assets.assets_dir) / cfg.data.assets.asset_id)
    for k in norms:
        np.testing.assert_allclose(norms[k].q01, raw[k]["q01"])
        np.testing.assert_allclose(norms[k].q99, raw[k]["q99"])
    cp = tmp_path / "run/2"
    cp.mkdir(parents=True)
    normalize.save(cp / "assets/sharpa58_q01q99", norms)
    manifest = dict(
        version=1,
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
    # Import with the adapter as working directory, not the source scripts directory.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import config, dataset, model, infer; assert model.SharpaConfig().action_dim == 58",
        ],
        cwd=cp / "adapter",
        check=True,
    )


def test_minmax_normalization_export_and_checkpoint_reload(tmp_path):
    import pytest

    dataset = tmp_path / "data"
    dataset.mkdir()
    raw = {
        k: dict(
            mean=np.zeros(58).tolist(),
            std=np.ones(58).tolist(),
            q01=np.linspace(-1.0, 0.0, 58).tolist(),
            q99=np.linspace(1.0, 2.0, 58).tolist(),
            min=np.linspace(-1.5, -0.2, 58).tolist(),
            max=np.linspace(1.5, 2.8, 58).tolist(),
        )
        for k in ("state", "actions")
    }
    (dataset / "stats.json").write_text(json.dumps(raw))
    settings = dict(
        dataset=str(dataset),
        output=str(tmp_path / "run"),
        pretrained="/unused/base",
        batch_size=2,
        steps=2,
        save_freq=1,
        fsdp_devices=1,
        workers=0,
        normalization="minmax",
    )
    cfg = build(settings)
    assert cfg.data.assets.asset_id == "sharpa58_minmax"
    assert cfg.policy_metadata["normalization"] == "minmax"
    norms = normalize.load(Path(cfg.data.assets.assets_dir) / cfg.data.assets.asset_id)
    for k in norms:
        np.testing.assert_allclose(norms[k].q01, raw[k]["min"])
        np.testing.assert_allclose(norms[k].q99, raw[k]["max"])
    cp = tmp_path / "run/2"
    cp.mkdir(parents=True)
    normalize.save(cp / "assets/sharpa58_minmax", norms)
    manifest = dict(
        version=1,
        settings=settings,
        model=dataclasses.asdict(cfg.model),
        fields=FIELDS,
        cameras=CAMERAS,
        normalization="minmax",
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
    assert wb["normalization"] == "minmax"
    assert wb["training"]["normalization"] == "minmax"
    assert (cp / "assets/sharpa/norm_stats.json").read_bytes() == (
        cp / "assets/sharpa58_minmax/norm_stats.json"
    ).read_bytes()
    reloaded_cfg = build(manifest["settings"], checkpoint=cp)
    assert reloaded_cfg.data.assets.asset_id == "sharpa58_minmax"
    assert reloaded_cfg.policy_metadata["normalization"] == "minmax"
    reloaded_norms = normalize.load(
        Path(reloaded_cfg.data.assets.assets_dir) / reloaded_cfg.data.assets.asset_id
    )
    for k in reloaded_norms:
        np.testing.assert_allclose(reloaded_norms[k].q01, raw[k]["min"])
        np.testing.assert_allclose(reloaded_norms[k].q99, raw[k]["max"])
    with pytest.raises(ValueError, match="Unsupported normalization"):
        build({**settings, "normalization": "invalid"})


def test_dlc_worker_video_staging_and_backend_fallback(tmp_path):
    from dlc_worker import resolve_video_backend, stage_videos_to_shm

    # Two distinct sources sharing identical chunk-000/file-000.mp4 basenames
    src_a = tmp_path / "src_a/chunk-000/file-000.mp4"
    src_b = tmp_path / "src_b/chunk-000/file-000.mp4"
    disabled = tmp_path / "src_a/chunk-000/left.mp4"
    for p, payload in ((src_a, b"AAAA1234"), (src_b, b"BBBB567890"), (disabled, b"DISABLED")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)

    ds = tmp_path / "dataset"
    ds.mkdir()
    meta = {
        "visual_preprocessing": {"camera_masks": {"head_color": True, "left_wrist_color": False, "right_wrist_color": True}},
        "episodes": [
            {
                "fps": 30.0,
                "videos": {
                    "head_color": {"path": str(src_a), "offset": 0.0},
                    "left_wrist_color": {"path": str(disabled), "offset": 0.0},
                    "right_wrist_color": {"path": str(src_b), "offset": 0.0},
                },
            }
        ],
    }
    (ds / "metadata.json").write_text(json.dumps(meta))

    # Insufficient shm reserve must skip cleanly and preserve original paths
    skipped = stage_videos_to_shm(ds, tmp_path / "shm/videos", reserve_gib=1e9)
    assert skipped["status"] == "skipped_insufficient_shm"
    assert json.loads((ds / "metadata.json").read_text())["episodes"][0]["videos"]["head_color"]["path"] == str(src_a)

    # Sufficient headroom stages enabled cameras only, without basename collision
    staged = stage_videos_to_shm(ds, tmp_path / "shm/videos", reserve_gib=0.0)
    assert staged["status"] == "staged_to_shm"
    assert staged["staged_video_files"] == 2
    updated = json.loads((ds / "metadata.json").read_text())["episodes"][0]["videos"]
    p_head = Path(updated["head_color"]["path"])
    p_right = Path(updated["right_wrist_color"]["path"])
    assert p_head != p_right
    assert p_head.read_bytes() == b"AAAA1234"
    assert p_right.read_bytes() == b"BBBB567890"
    assert updated["left_wrist_color"]["path"] == str(disabled)

    # Backend resolution: explicit pass-through, and auto fallback to pyav on unreadable dummy MP4
    assert resolve_video_backend("pyav", ds) == ("pyav", None)
    backend, reason = resolve_video_backend("auto", ds)
    assert backend == "pyav" and reason is not None
