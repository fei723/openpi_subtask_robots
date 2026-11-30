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
        "dataset.py", "infer.py", "epoch_schedule.py", "visual_preprocessing.py",
        "serve_pi05.py", "pi05_rxmotion.py", "pi05_rtc_rxmotion.py",
        "pi05_rxmotion_3rgb.json", "serve_washcrop.py",
        "pi05_washcrop_rxmotion.py", "pi05_washcrop_rxmotion.json",
        "pi05_task4_rightcrop_rxmotion.py",
    ):
        shutil.copy2(Path(__file__).with_name(name), adapter / name)
    write_workbench_export(checkpoint, manifest)


def run(settings, resume):
    import jax
    import numpy as np
    from checkpoint_io import initialize_checkpoint_dir, save_state, restore_state
    from bbox import LEGACY_QUERY_IDS, encode_bbox_queries, load_bbox_targets
    from config import DEFAULT_BBOX_LOSS_WEIGHT, PI05_CONTRACT_VERSION, STATE_CLIP_RANGE, build
    from dataset import install_loader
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
    settings["affordance_loss_weight"] = point_weight
    weight = settings.get("bbox_loss_weight")
    weight = (DEFAULT_BBOX_LOSS_WEIGHT if (annotations and not point_weight) else 0.0) if weight is None else weight
    if not math.isfinite(weight) or weight < 0 or (weight > 0 and not annotations):
        raise ValueError("BBox weight must be finite and non-negative; positive weight requires annotations")
    settings["bbox_loss_weight"] = weight
    aux_active = bool(weight or point_weight)
    if settings.get("bbox_spatial_augmentation") is None:
        settings["bbox_spatial_augmentation"] = aux_active
    else:
        settings["bbox_spatial_augmentation"] = bool(settings["bbox_spatial_augmentation"])
    normalization = settings.get("normalization", "q01q99")
    if normalization not in ("q01q99", "minmax"):
        raise ValueError(f"Unsupported normalization: {normalization}")
    settings["normalization"] = normalization
    bbox_targets = bbox_summary = None
    if weight or point_weight:
        bbox_targets, bbox_summary = load_bbox_targets(settings["dataset"], annotations)
        settings["bbox_annotation_sha256"] = bbox_summary["sha256"]
        settings["bbox_query_token_ids"] = encode_bbox_queries(
            bbox_summary["version"], queries=bbox_summary.get("queries")
        )
        settings["bbox_query_coord_counts"] = bbox_summary["query_coord_counts"]
        settings["bbox_camera"] = bbox_summary["camera"]
        if point_weight and 2 not in settings["bbox_query_coord_counts"]:
            raise ValueError("Affordance supervision requires point annotations")
        print("BBOX_LABELS " + json.dumps(bbox_summary), flush=True)
    settings.setdefault("checkpoint_interval_epochs", DEFAULT_CHECKPOINT_INTERVAL_EPOCHS)
    plan = training_plan(settings["dataset"], settings["batch_size"], settings.get("epochs", 10),
                         resume_completed_epochs=settings.get("resume_completed_epochs", 0),
                         resume_completed_updates=settings.get("resume_completed_updates", 0),
                         checkpoint_interval_epochs=settings["checkpoint_interval_epochs"])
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
            ):
                if previous.get(field, default) != settings.get(field, default):
                    raise ValueError(f"Resume requires the original training settings: {field}")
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
        "settings": settings,
        "model": dataclasses.asdict(config.model),
        "fields": FIELDS,
        "cameras": CAMERAS,
        "normalization": normalization,
        "finetune": "full_model",
        "loss": "sum(valid non-RTC-prefix squared errors)/(valid actions*58)",
        "tail": "repeat last action, exclude padded targets",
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
    if resuming:
        loader.seek(data_cursor(settings, manager.latest_step(), plan["steps_per_epoch"]))
    iterator = iter(loader)
    batch = next(iterator)
    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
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
    jax.block_until_ready(state)
    # Initialization has a different large executable from the train step.
    # Release its caches before allocating the gradient/update workspace.
    import gc

    gc.collect()
    jax.clear_caches()
    gc.collect()
    print(
        "INITIALIZED_MEMORY " + json.dumps({str(d): d.memory_stats() for d in jax.devices()}),
        flush=True,
    )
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
            # Wait for enough host RAM before staging a full optimizer state.
            if minimum_checkpoint_ram:
                import ctypes
                import gc

                gc.collect()
                ctypes.CDLL(None).malloc_trim(0)
                deadline = time.monotonic() + checkpoint_ram_wait
                while True:
                    available = next(
                        int(line.split()[1]) * 1024
                        for line in Path("/proc/meminfo").read_text().splitlines()
                        if line.startswith("MemAvailable:")
                    )
                    if available >= minimum_checkpoint_ram * 2**30:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Checkpoint {step}: host memory {available / 2**30:.1f} GiB, "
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
        # export metadata must still publish a complete deployment package.
        write_deployment_metadata(config.checkpoint_dir / str(int(state.step)), manifest)
        marker = config.checkpoint_dir / "COMPLETE.tmp"
        marker.write_text(
            json.dumps(
                {
                    "step": int(state.step),
                    "checkpoint": str(config.checkpoint_dir / str(int(state.step))),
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
    args = vars(p.parse_args())
    resume = args.pop("resume")
    run(args, resume)
