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
    import pytest
    from dlc_worker import (
        available_memory_bytes,
        resolve_video_backend,
        stage_videos_to_shm,
        verify_final_archive,
    )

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
    skipped_shm = stage_videos_to_shm(ds, tmp_path / "shm/videos", reserve_gib=1e9)
    assert skipped_shm["status"] == "skipped_insufficient_shm"
    assert json.loads((ds / "metadata.json").read_text())["episodes"][0]["videos"]["head_color"]["path"] == str(src_a)

    # Insufficient RAM headroom must also skip cleanly without mutating metadata
    skipped_ram = stage_videos_to_shm(
        ds,
        tmp_path / "shm/videos",
        reserve_gib=0.0,
        ram_reserve_gib=100.0,
        available_ram_bytes=50 * 2**30,
    )
    assert skipped_ram["status"] == "skipped_insufficient_ram"
    assert json.loads((ds / "metadata.json").read_text())["episodes"][0]["videos"]["head_color"]["path"] == str(src_a)

    # Sufficient shm + RAM headroom stages enabled cameras only, without basename collision
    staged = stage_videos_to_shm(
        ds,
        tmp_path / "shm/videos",
        reserve_gib=0.0,
        ram_reserve_gib=1.0,
        available_ram_bytes=10 * 2**30,
    )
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

    # Available RAM probe returns a positive integer on Linux
    avail = available_memory_bytes()
    assert avail is None or avail > 0

    # Final archive verification supports arbitrary epoch counts and float tolerances
    verify_final_archive({"step": 500, "epoch": 5.0}, {"steps": 500, "epochs": 5})
    verify_final_archive({"step": 17090, "epoch": 9.9999999}, {"steps": 17090, "epochs": 10})
    with pytest.raises(ValueError, match="Final archive mismatch"):
        verify_final_archive({"step": 499, "epoch": 5.0}, {"steps": 500, "epochs": 5})
    with pytest.raises(ValueError, match="Final archive mismatch"):
        verify_final_archive({"step": 500, "epoch": 4.8}, {"steps": 500, "epochs": 5})


def test_dlc_launch_plan_and_job_builder(tmp_path):
    from dlc_launch import (
        build_create_job,
        build_local_script,
        build_plan,
        inspect_dataset_videos,
        validate_offline,
    )

    # Minimal valid prepared dataset
    ds = tmp_path / "prepared"
    ds.mkdir()
    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    v3 = tmp_path / "v3.mp4"
    for p in (v1, v2, v3):
        p.write_bytes(b"0" * 1024)

    n = 128
    np.save(ds / "state.npy", np.zeros((n, 58), dtype=np.float32))
    np.save(ds / "actions.npy", np.zeros((n, 58), dtype=np.float32))
    np.save(ds / "timestamp.npy", np.arange(n, dtype=np.float64) / 30.0)
    np.save(ds / "episode.npy", np.zeros(n, dtype=np.int32))
    np.save(ds / "task.npy", np.zeros(n, dtype=np.int32))
    np.save(ds / "anchors.npy", np.arange(n, dtype=np.int64))
    np.save(ds / "target_end.npy", np.full(n, n, dtype=np.int64))
    meta = {
        "version": 1,
        "frames": n,
        "anchors": n,
        "action_dim": 58,
        "action_mode": "absolute_joint",
        "fields": [list(x) for x in FIELDS],
        "cameras": list(CAMERAS),
        "sources": ["/mnt/data/zsh/data/TJ_sharpa/dummy"],
        "tasks": ["dummy task"],
        "visual_preprocessing": {},
        "episodes": [
            {
                "start": 0,
                "end": n,
                "fps": 30.0,
                "videos": {
                    "head_color": {"path": str(v1), "offset": 0.0},
                    "left_wrist_color": {"path": str(v2), "offset": 0.0},
                    "right_wrist_color": {"path": str(v3), "offset": 0.0},
                },
            }
        ],
    }
    (ds / "metadata.json").write_text(json.dumps(meta))
    stats = {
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
    (ds / "stats.json").write_text(json.dumps(stats))

    pretrained = tmp_path / "pi05_base"
    (pretrained / "params").mkdir(parents=True)
    (pretrained / "params/_METADATA").write_text("{}")
    tokenizer = tmp_path / "paligemma_tokenizer.model"
    tokenizer.write_bytes(b"tok")

    audit = inspect_dataset_videos(ds, shared_memory_gib=128, host_memory_gib=256)
    assert audit["enabled_video_files"] == 3
    assert audit["will_stage_to_shm"] is True
    assert audit["uses_oss1"] is False

    plan = build_plan(
        run_id="t03-test-261130-r1",
        run_root=tmp_path / "runs/t03-test-261130-r1",
        prepared_data=ds,
        gpus=4,
        batch_size=64,
        epochs=5,
        normalization="minmax",
        workers=12,
        video_backend="auto",
        pretrained=str(pretrained),
        tokenizer=str(tokenizer),
        code_revision="deadbeef",
        code_branch="feat/test",
    )
    assert plan["steps_per_epoch"] == 2
    assert plan["steps"] == 10
    assert plan["normalization"] == "minmax"
    assert plan["workers"] == 12
    assert plan["video_backend"] == "auto"
    assert plan["stage_videos_to_shm"] is True
    assert plan["bbox_spatial_augmentation"] is False

    cfg = validate_offline(plan, ds, tmp_path / "cfg_check")
    assert cfg.policy_metadata["normalization"] == "minmax"
    assert cfg.batch_size == 64 and cfg.fsdp_devices == 4

    job = build_create_job(plan, mount_oss1=False)
    assert len(job["DataSources"]) == 1
    assert job["JobSpecs"][0]["ResourceConfig"] == {
        "GPU": "4",
        "CPU": "32",
        "Memory": "256Gi",
        "SharedMemory": "128Gi",
    }
    assert "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1" in job["UserCommand"]

    job_oss1 = build_create_job(plan, mount_oss1=True)
    assert len(job_oss1["DataSources"]) == 2
    assert job_oss1["DataSources"][1]["MountPath"] == "/mnt/data1"

    local_sh = build_local_script(plan, repo_root=tmp_path / "repo")
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3" in local_sh
    assert "dlc_worker.py --plan" in local_sh
