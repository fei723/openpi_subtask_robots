"""Sharpa pi05 training, exact optimizer-step checkpoint names."""

import argparse
import dataclasses
import functools
import importlib.util
import json
import math
import os
import shutil
import time
from pathlib import Path

from schedule import DEFAULT_CHECKPOINT_INTERVAL_EPOCHS, training_plan


def vendor_module():
    path = Path(__file__).resolve().parents[2] / "vendor/openpi/scripts/train.py"
    spec = importlib.util.spec_from_file_location("vendor_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_deployment_metadata(checkpoint, manifest):
    from workbench_export import write_workbench_export

    (checkpoint / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
    adapter = checkpoint / "adapter"
    adapter.mkdir(exist_ok=True)
    for name in (
        "action_postprocess.py", "bbox.py", "config.py", "model.py", "prepare.py",
        "dataset.py", "infer.py", "eval_pi05.py", "epoch_schedule.py", "visual_preprocessing.py",
        "serve_pi05.py", "pi05_rxmotion.py", "pi05_rtc_rxmotion.py",
        "pi05_rxmotion_3rgb.json", "serve_washcrop.py",
        "pi05_washcrop_rxmotion.py", "pi05_washcrop_rxmotion.json",
        "pi05_task4_rightcrop_rxmotion.py",
    ):
        shutil.copy2(Path(__file__).with_name(name), adapter / name)
    write_workbench_export(checkpoint, manifest)


def _available_memory_bytes():
    """Return conservative available RAM in bytes across host /proc/meminfo and cgroup limits."""
    candidates = []
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    for max_path, cur_path in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        if max_path.is_file() and cur_path.is_file():
            raw_max = max_path.read_text().strip()
            if raw_max.isdigit():
                limit = int(raw_max)
                used = int(cur_path.read_text().strip())
                if 0 < limit < 1 << 50:
                    candidates.append(max(0, limit - used))
    return min(candidates) if candidates else 0


def resolve_projection_init_settings(projection_init=None, calibrate_expanded_readout=None):
    """Resolve projection initialization mode and whether Step-0 ridge calibration should run."""
    from model import DEFAULT_PROJECTION_INIT, PROJECTION_INIT_CONTRACTS, normalize_projection_init

    mode = normalize_projection_init(projection_init if projection_init is not None else DEFAULT_PROJECTION_INIT)
    if calibrate_expanded_readout is None:
        calibrate = mode == "plan_d"
    else:
        calibrate = bool(calibrate_expanded_readout)
        if mode == "zero" and calibrate:
            raise ValueError(
                "Cannot combine --projection-init zero with --calibrate-expanded-readout; use --projection-init plan_d"
            )
        if mode == "ortho_zero_out" and calibrate:
            mode = "plan_d"
        elif mode == "plan_d" and not calibrate:
            mode = "ortho_zero_out"
    return mode, calibrate, PROJECTION_INIT_CONTRACTS[mode]


def _should_run_readout_calibration(pretrained_dir, state):
    """Guard Step-0 calibration so already-58-D warm-start checkpoints are never overwritten."""
    import jax
    import numpy as np
    from model import BASE_ACTION_DIM, pretrained_action_dim

    src_dim = pretrained_action_dim(Path(pretrained_dir) / "params")
    if src_dim is not None and src_dim != BASE_ACTION_DIM:
        return False, f"pretrained_action_dim_{src_dim}_already_expanded"
    out_k = np.asarray(jax.device_get(state.params["action_out_proj"]["kernel"].value[:, BASE_ACTION_DIM:]))
    out_b = np.asarray(jax.device_get(state.params["action_out_proj"]["bias"].value[BASE_ACTION_DIM:]))
    if not (np.all(out_k == 0) and np.all(out_b == 0)):
        return False, "expanded_readout_already_nonzero"
    return True, "expanded_from_32d"


def _calibrate_expanded_readout(
    state,
    state_shard,
    loader,
    mesh,
    data_shard,
    replicated,
    rng,
    *,
    num_batches: int,
    ridge_lambda: float,
):
    """Plan D Step 2: fit action_out_proj[:, 32:58] and bias[32:58] on frozen expert activations."""
    import flax.nnx as nnx
    import jax
    import numpy as np
    from model import fit_expanded_readout_ridge, update_expanded_readout_in_state
    from openpi.training import sharding

    t0 = time.monotonic()

    def _extract_batch(cal_rng, train_state, batch):
        model = nnx.merge(train_state.model_def, train_state.params)
        model.eval()
        obs, actions = batch
        return model.calibration_features(cal_rng, obs, actions)

    extract_fn = jax.jit(
        _extract_batch,
        in_shardings=(replicated, state_shard, data_shard),
        out_shardings=(replicated, replicated, replicated),
    )

    loader.seek(0)
    cal_iter = iter(loader)
    target_batches = max(1, min(int(num_batches), len(loader._data_loader.torch_loader)))
    feats_list = []
    targets_list = []
    for batch_idx in range(target_batches):
        cal_batch = next(cal_iter)
        cal_rng = jax.random.fold_in(rng, batch_idx)
        with sharding.set_mesh(mesh):
            h_b, y_b, keep_b = extract_fn(cal_rng, state, cal_batch)
        h_np, y_np, keep_np = jax.device_get((h_b, y_b, keep_b))
        mask = np.asarray(keep_np, dtype=bool)
        if mask.any():
            feats_list.append(np.asarray(h_np, dtype=np.float32)[mask])
            targets_list.append(np.asarray(y_np, dtype=np.float32)[mask])
    del cal_iter
    if not feats_list:
        raise ValueError("Expanded readout calibration collected zero valid free-suffix tokens")
    feats = np.concatenate(feats_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    w_new, b_new, stats = fit_expanded_readout_ridge(feats, targets, ridge_lambda=ridge_lambda)
    with sharding.set_mesh(mesh):
        state = update_expanded_readout_in_state(
            state,
            jax.device_put(w_new, replicated),
            jax.device_put(b_new, replicated),
            state_sharding=state_shard,
        )
    jax.block_until_ready(state)
    stats["batches"] = int(target_batches)
    stats["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    return state, stats


def run(settings, resume):
    import hashlib
    import jax
    import numpy as np
    from checkpoint_io import initialize_checkpoint_dir, save_state, restore_state
    from bbox import LEGACY_QUERY_IDS, encode_bbox_queries, load_bbox_targets
    from config import DEFAULT_BBOX_LOSS_WEIGHT, PI05_CONTRACT_VERSION, STATE_CLIP_RANGE, build
    from dataset import install_loader
    from model import EXPANDED_READOUT_RIDGE_LAMBDA
    from openpi.training import data_loader, sharding
    from epoch_schedule import epoch_at, data_cursor
    from prepare import CAMERAS, FIELDS
    from workbench_export import dataset_contract

    settings = dict(settings)
    minimum_checkpoint_ram = settings.get("checkpoint_min_free_gib", 0)
    checkpoint_ram_wait = settings.get("checkpoint_ram_wait_seconds", 600)
    if any(not math.isfinite(value) or value < 0 for value in (minimum_checkpoint_ram, checkpoint_ram_wait)):
        raise ValueError("Checkpoint memory and wait limits must be finite and non-negative")
    annotations = settings.get("bbox_annotations")
    point_weight = settings.get("affordance_loss_weight", 0.0)
    if not math.isfinite(point_weight) or point_weight < 0 or (point_weight and not annotations):
        raise ValueError("Affordance weight must be finite and non-negative and requires annotations")
    raw_weight = settings.get("bbox_loss_weight")
    if raw_weight is not None and (not math.isfinite(raw_weight) or raw_weight < 0 or (raw_weight > 0 and not annotations)):
        raise ValueError("BBox weight must be finite and non-negative; positive weight requires annotations")
    normalization = settings.get("normalization", "q01q99")
    if normalization not in ("q01q99", "minmax"):
        raise ValueError(f"Unsupported normalization: {normalization}")
    settings["normalization"] = normalization
    bbox_targets = bbox_summary = None
    need_annotations = bool(annotations) and (raw_weight is None or raw_weight > 0 or point_weight > 0)
    if need_annotations:
        bbox_targets, bbox_summary = load_bbox_targets(settings["dataset"], annotations)
        coord_counts = bbox_summary["query_coord_counts"]
        if raw_weight is None:
            if point_weight > 0:
                weight = 0.0
            elif 4 in coord_counts:
                weight = DEFAULT_BBOX_LOSS_WEIGHT
            elif 2 in coord_counts:
                weight = 0.0
                point_weight = DEFAULT_BBOX_LOSS_WEIGHT
            else:
                weight = 0.0
        else:
            weight = raw_weight
    else:
        weight = 0.0 if raw_weight is None else raw_weight
    settings["bbox_loss_weight"] = weight
    settings["affordance_loss_weight"] = point_weight
    aux_active = bool(weight or point_weight)
    if not aux_active:
        bbox_targets = bbox_summary = None
    if settings.get("bbox_spatial_augmentation") is None:
        settings["bbox_spatial_augmentation"] = aux_active
    else:
        settings["bbox_spatial_augmentation"] = bool(settings["bbox_spatial_augmentation"])
    if aux_active:
        settings["bbox_annotation_sha256"] = bbox_summary["sha256"]
        settings["bbox_query_token_ids"] = encode_bbox_queries(
            bbox_summary["version"], queries=bbox_summary.get("queries")
        )
        settings["bbox_query_coord_counts"] = bbox_summary["query_coord_counts"]
        settings["bbox_camera"] = bbox_summary["camera"]
        if weight > 0 and 4 not in settings["bbox_query_coord_counts"]:
            raise ValueError("BBox supervision requires box (4-coord) annotations")
        if point_weight > 0 and 2 not in settings["bbox_query_coord_counts"]:
            raise ValueError("Affordance supervision requires point annotations")
        labeled_by_obj = bbox_summary.get("labeled_anchors_by_object", {})
        objects = bbox_summary.get("objects", [])
        if weight > 0 and not any(
            labeled_by_obj.get(obj, 0) > 0
            for obj, n in zip(objects, settings["bbox_query_coord_counts"], strict=True)
            if n == 4
        ):
            raise ValueError("BBox supervision has zero labeled box anchors in training split")
        if point_weight > 0 and not any(
            labeled_by_obj.get(obj, 0) > 0
            for obj, n in zip(objects, settings["bbox_query_coord_counts"], strict=True)
            if n == 2
        ):
            raise ValueError("Affordance supervision has zero labeled point anchors in training split")
        print("BBOX_LABELS " + json.dumps(bbox_summary), flush=True)
    projection_init_mode, calibrate_readout, projection_init_contract = resolve_projection_init_settings(
        settings.get("projection_init"),
        settings.get("calibrate_expanded_readout"),
    )
    calibration_batches = int(settings.get("calibration_batches", 4))
    calibration_ridge = float(settings.get("calibration_ridge", EXPANDED_READOUT_RIDGE_LAMBDA))
    if calibration_batches < 1 or not math.isfinite(calibration_ridge) or calibration_ridge <= 0:
        raise ValueError("calibration_batches must be >= 1 and calibration_ridge must be positive finite")
    settings["projection_init"] = projection_init_mode
    settings["calibrate_expanded_readout"] = calibrate_readout
    settings["calibration_batches"] = calibration_batches
    settings["calibration_ridge"] = calibration_ridge
    stats_path = Path(settings["dataset"]) / "stats.json"
    if stats_path.is_file():
        settings["dataset_stats_sha256"] = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    settings.setdefault("checkpoint_interval_epochs", DEFAULT_CHECKPOINT_INTERVAL_EPOCHS)
    plan = training_plan(settings["dataset"], settings["batch_size"], settings.get("epochs", 10),
                         resume_completed_epochs=settings.get("resume_completed_epochs", 0),
                         resume_completed_updates=settings.get("resume_completed_updates", 0),
                         checkpoint_interval_epochs=settings["checkpoint_interval_epochs"])
    settings["training_anchors"] = plan["training_anchors"]
    settings.setdefault("steps_per_epoch", plan["steps_per_epoch"])
    if settings.get("steps") is None:
        settings["steps"] = plan["steps"]
    if settings.get("save_freq") is None:
        settings["save_freq"] = plan["save_freq"]
    if settings["steps"] < 1 or settings["save_freq"] < 1:
        raise ValueError("Positive update/save counts required")
    print("TRAINING_PLAN " + json.dumps({**plan, "actual_steps": settings["steps"]}), flush=True)
    config = build(settings, resume)
    install_loader(settings["dataset"], bbox_targets)
    vendor = vendor_module()
    vendor.init_logging()
    if config.batch_size % jax.device_count():
        raise ValueError("Global batch must divide device count")
    jax.config.update(
        "jax_compilation_cache_dir",
        os.environ.get("JAX_CACHE_DIR", str(Path.home() / ".cache/openpi-trainer/jax")),
    )
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_shard = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    manager, resuming = initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=False,
        resume=resume,
    )
    if settings.get("resume_completed_updates", 0) and not resuming:
        raise FileNotFoundError("Migration requires the saved full optimizer/EMA checkpoint")
    if resume and not resuming:
        has_local_manifest = (config.checkpoint_dir / "training_manifest.json").is_file()
        archive_latest = (
            Path(settings["archive"]) / "latest_checkpoint.json"
            if settings.get("archive")
            else None
        )
        has_archive = bool(archive_latest and archive_latest.is_file())
        if has_local_manifest or has_archive:
            raise FileNotFoundError(
                "Refusing silent restart from step 0 with --resume because prior run/archive metadata exists "
                "but no local checkpoint was found; stage the archived checkpoint before resuming"
            )
    if resuming:
        saved = config.checkpoint_dir / str(manager.latest_step()) / "training_manifest.json"
        if not saved.exists():
            saved = config.checkpoint_dir / "training_manifest.json"
        if saved.exists():
            previous = json.loads(saved.read_text())["settings"]
            for field, default in (
                ("bbox_loss_weight", 0.0),
                ("affordance_loss_weight", 0.0),
                ("bbox_annotation_sha256", None),
                ("bbox_spatial_augmentation", False),
                ("normalization", "q01q99"),
                ("seed", 42),
            ):
                if previous.get(field, default) != settings.get(field, default):
                    raise ValueError(f"Resume requires the original training settings: {field}")
            if (
                previous.get("dataset_stats_sha256") is not None
                and settings.get("dataset_stats_sha256") is not None
                and previous["dataset_stats_sha256"] != settings["dataset_stats_sha256"]
            ):
                raise ValueError("Resume requires matching dataset stats.json SHA256")
            if (
                previous.get("training_anchors") is not None
                and previous["training_anchors"] != settings["training_anchors"]
            ):
                raise ValueError(
                    f"Resume requires matching training_anchors ({previous['training_anchors']} != {settings['training_anchors']})"
                )
            if (
                not settings.get("resume_completed_updates", 0)
                and previous.get("batch_size") is not None
                and previous["batch_size"] != settings["batch_size"]
            ):
                raise ValueError(
                    f"Ordinary --resume cannot change batch_size ({previous['batch_size']} -> {settings['batch_size']}); "
                    "use explicit migration flags (--resume-completed-epochs/--resume-completed-updates)"
                )
            if weight or point_weight:
                previous_queries = previous.get("bbox_query_token_ids", LEGACY_QUERY_IDS)
                if tuple(tuple(query) for query in previous_queries) != settings["bbox_query_token_ids"]:
                    raise ValueError("Resume requires the original bbox queries")
                counts = previous.get("bbox_query_coord_counts", [4] * len(previous_queries))
                if list(counts) != list(settings["bbox_query_coord_counts"]):
                    raise ValueError("Resume requires the original geometry coordinate counts")
        elif weight or point_weight:
            raise FileNotFoundError("BBox resume requires the checkpoint's training manifest")
    manifest = {
        "version": 1,
        "contract_version": PI05_CONTRACT_VERSION,
        "state_clip_range": list(STATE_CLIP_RANGE),
        "projection_init": projection_init_contract,
        "settings": settings,
        "model": dataclasses.asdict(config.model),
        "fields": FIELDS,
        "cameras": CAMERAS,
        "normalization": normalization,
        "finetune": "full_model",
        "loss": "sum(valid non-RTC-prefix squared errors)/(valid actions*58)",
        "tail": "repeat last action, mask invalid suffix attention and padded targets",
        "optimizer": dataclasses.asdict(config.optimizer),
        "lr_schedule": dataclasses.asdict(config.lr_schedule),
        "ema_decay": config.ema_decay,
        "deployment_params": "EMA",
        "checkpoint_steps": "actual optimizer updates",
        "data_order": {"sampler": "epoch_seed_v1", "seed": config.seed, "resume_cursor": "state.step"},
        "dataset": dataset_contract(settings["dataset"]),
    }
    if bbox_summary is not None:
        manifest["bbox"] = {**bbox_summary, "weight": weight, "affordance_weight": point_weight,
                            "spatial_augmentation": bool(settings.get("bbox_spatial_augmentation", False)),
                            "loss": "separately normalized box and point coordinate token CE"}
    (config.checkpoint_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
    loader = data_loader.create_data_loader(config, sharding=data_shard, shuffle=True)
    actual_steps = len(loader._data_loader.torch_loader)
    if actual_steps != plan["steps_per_epoch"]:
        raise ValueError(f"Loader length {actual_steps} != planned {plan['steps_per_epoch']}")
    train_rng, init_rng, cal_rng = jax.random.split(jax.random.key(config.seed), 3)
    print(
        "INITIALIZING_FULL_MODEL "
        + json.dumps({"devices": [str(d) for d in jax.devices()], "batch": config.batch_size}),
        flush=True,
    )
    state, state_shard = vendor.init_train_state(config, init_rng, mesh, resume=resuming)
    if resuming:
        state = restore_state(manager, state, loader, state_shard)
        if int(state.step) < settings.get("resume_completed_updates", 0):
            raise ValueError("Restored optimizer step predates the migration checkpoint")
    elif calibrate_readout:
        run_cal, cal_reason = _should_run_readout_calibration(settings["pretrained"], state)
        if run_cal:
            state, cal_stats = _calibrate_expanded_readout(
                state,
                state_shard,
                loader,
                mesh,
                data_shard,
                replicated,
                cal_rng,
                num_batches=calibration_batches,
                ridge_lambda=calibration_ridge,
            )
            manifest["projection_calibration"] = cal_stats
            (config.checkpoint_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
            print("PROJECTION_CALIBRATION " + json.dumps(cal_stats), flush=True)
        else:
            skip_info = {"skipped": True, "reason": cal_reason}
            manifest["projection_init"] = "pretrained_58d_preserved"
            manifest["projection_calibration"] = skip_info
            (config.checkpoint_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
            print("PROJECTION_CALIBRATION_SKIPPED " + json.dumps(skip_info), flush=True)
    jax.block_until_ready(state)
    # Initialization/calibration have different large executables from the train step.
    # Release their caches before allocating the gradient/update workspace.
    import gc

    gc.collect()
    jax.clear_caches()
    gc.collect()
    print(
        "INITIALIZED_MEMORY " + json.dumps({str(d): d.memory_stats() for d in jax.devices()}),
        flush=True,
    )
    if resuming:
        loader.seek(data_cursor(settings, manager.latest_step(), plan["steps_per_epoch"]))
    else:
        loader.seek(0)
    iterator = iter(loader)
    batch = next(iterator)
    step_fn = jax.jit(
        functools.partial(vendor.train_step, config),
        in_shardings=(replicated, state_shard, data_shard),
        out_shardings=(state_shard, replicated),
        donate_argnums=(1,),
    )
    start = int(state.step)
    tick = time.monotonic()
    for step in range(start + 1, config.num_train_steps + 1):
        with sharding.set_mesh(mesh):
            state, info = step_fn(train_rng, state, batch)
        jax.block_until_ready(info)
        metrics = {k: float(v) for k, v in jax.device_get(info).items()}
        if not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(f"Nonfinite metrics at {step}: {metrics}")
        if step <= start + 3 or step % config.log_interval == 0:
            elapsed = time.monotonic() - tick
            rate = elapsed / (step - start)
            print(
                json.dumps(
                    {
                        "step": step,
                        "total": config.num_train_steps,
                        "epoch": epoch_at(settings, step, plan["steps_per_epoch"]),
                        "steps_per_epoch": plan["steps_per_epoch"],
                        "total_epochs": settings.get("epochs", 10),
                        **metrics,
                        "avg_seconds_per_step": rate,
                        "eta_hours": rate * (config.num_train_steps - step) / 3600,
                    }
                ),
                flush=True,
            )
        if settings.get("save_checkpoint", True) and (
            (step - settings.get("resume_completed_updates", 0)) % config.save_interval == 0
            or (step == 1 and settings.get("save_first_update", False))
            or step == config.num_train_steps
        ):
            # Wait for enough container/host RAM before staging a full optimizer state.
            if minimum_checkpoint_ram:
                import ctypes
                import gc

                gc.collect()
                ctypes.CDLL(None).malloc_trim(0)
                deadline = time.monotonic() + checkpoint_ram_wait
                while True:
                    available = _available_memory_bytes()
                    if available >= minimum_checkpoint_ram * 2**30:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Checkpoint {step}: available memory {available / 2**30:.1f} GiB, "
                            f"requires {minimum_checkpoint_ram:g} GiB available"
                        )
                    print(
                        f"WAIT_CHECKPOINT_RAM available_GiB={available / 2**30:.1f} required_GiB={minimum_checkpoint_ram}",
                        flush=True,
                    )
                    time.sleep(10)
            save_state(manager, state, loader, step, keep_period=config.keep_period)
            manager.wait_until_finished()
            write_deployment_metadata(config.checkpoint_dir / str(step), manifest)
            print(f"CHECKPOINT_COMMITTED step={step}", flush=True)
            if settings.get("archive"):
                from archive import archive_checkpoint
                archive_checkpoint(
                    config.checkpoint_dir / str(step),
                    settings["archive"],
                    completed_step=step,
                    steps_per_epoch=plan["steps_per_epoch"],
                    resume_completed_epochs=settings.get("resume_completed_epochs", 0),
                    resume_completed_updates=settings.get("resume_completed_updates", 0),
                    archive_train_state=settings.get("archive_train_state", "latest"),
                )
                # Keep the final local checkpoint for deployment metadata. An
                # archived intermediate save can release its tmpfs immediately.
                for old in manager.all_steps():
                    if old != step or (not settings.get("keep_local_checkpoint", True) and step < config.num_train_steps):
                        manager.delete(old)
                manager.wait_until_finished()
        if step < config.num_train_steps:
            batch = next(iterator)
    manager.wait_until_finished()
    if settings.get("save_checkpoint", True):
        # A restart after committing the final state but before writing the
        # export metadata or archiving must still publish a complete deployment package.
        final_step = int(state.step)
        final_dir = config.checkpoint_dir / str(final_step)
        write_deployment_metadata(final_dir, manifest)
        if settings.get("archive"):
            archive_root = Path(settings["archive"])
            final_marker = archive_root / "checkpoints" / str(final_step) / "archive_complete.json"
            latest_ptr = archive_root / "latest_checkpoint.json"
            already_archived = (
                final_marker.is_file()
                and latest_ptr.is_file()
                and json.loads(latest_ptr.read_text()).get("step") == final_step
            )
            if not already_archived:
                from archive import archive_checkpoint
                archive_checkpoint(
                    final_dir,
                    settings["archive"],
                    completed_step=final_step,
                    steps_per_epoch=plan["steps_per_epoch"],
                    resume_completed_epochs=settings.get("resume_completed_epochs", 0),
                    resume_completed_updates=settings.get("resume_completed_updates", 0),
                    archive_train_state=settings.get("archive_train_state", "latest"),
                )
        marker = config.checkpoint_dir / "COMPLETE.tmp"
        marker.write_text(
            json.dumps(
                {
                    "step": final_step,
                    "checkpoint": str(final_dir),
                    "time": time.time(),
                }
            )
        )
        marker.replace(config.checkpoint_dir / "COMPLETE.json")
    print("TRAINING_COMPLETE", flush=True)
    manager.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--bbox-annotations", help="Camera-specific box and optional 2D point annotation JSON")
    p.add_argument("--bbox-loss-weight", type=float, help="Defaults to 0.003 with annotations (unless affordance-only), otherwise 0")
    p.add_argument("--affordance-loss-weight", type=float, default=0.0)
    p.add_argument("--bbox-spatial-augmentation", action=argparse.BooleanOptionalAction, default=None,
                   help="Jointly apply RandomCrop/Resize/Rotate(+-5deg) to head image and BBox/point labels (defaults to True iff geometry supervision is active)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--resume-completed-epochs", type=float, default=0)
    p.add_argument("--resume-completed-updates", type=int, default=0)
    p.add_argument("--lr-steps-per-epoch", type=int)
    p.add_argument("--lr-decay-steps", type=int)
    p.add_argument("--steps", type=int, help="Explicit update override, e.g. GPU preflight")
    p.add_argument("--checkpoint-interval-epochs", type=float, default=DEFAULT_CHECKPOINT_INTERVAL_EPOCHS)
    p.add_argument("--save-freq", type=int, help="Explicit checkpoint interval in optimizer updates")
    p.add_argument("--archive", help="OSS-mounted archive directory; saves local Orbax files first")
    p.add_argument(
        "--archive-train-state",
        choices=("latest", "all", "none"),
        default="latest",
        help="Archive policy for optimizer train_state/: latest keeps only the newest archived train_state",
    )
    p.add_argument("--log-freq", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--normalization", choices=("q01q99", "minmax"), default="q01q99")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fsdp-devices", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-first-update", action="store_true",
                   help="Write an additional full checkpoint after the first optimizer update")
    p.add_argument("--checkpoint-min-free-gib", type=float, default=0)
    p.add_argument("--checkpoint-ram-wait-seconds", type=float, default=600)
    p.add_argument("--keep-local-checkpoint", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep the latest archived intermediate checkpoint in local storage")
    p.add_argument(
        "--projection-init",
        choices=("ortho_zero_out", "zero", "plan_d"),
        default="ortho_zero_out",
        help="32->58 projection expansion policy: ortho_zero_out (default LoRA-style active-channel ortho input + zero output), zero (legacy all-zero), or plan_d (ortho input + Step-0 ridge readout calibration)",
    )
    p.add_argument("--calibrate-expanded-readout", action=argparse.BooleanOptionalAction, default=None,
                   help="Optional override for Step-0 ridge readout calibration (defaults to True only for --projection-init plan_d)")
    p.add_argument("--calibration-batches", type=int, default=4,
                   help="Number of training batches used for Step-0 readout ridge calibration")
    p.add_argument("--calibration-ridge", type=float, default=0.1,
                   help="Ridge regularization lambda for Step-0 expanded readout calibration")
    args = vars(p.parse_args())
    resume = args.pop("resume")
    run(args, resume)
