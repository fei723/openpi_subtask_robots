"""Run ten fresh epochs; validate the actual startup batches in the same run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from schedule import training_plan
from visual_preprocessing import camera_enabled


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def stage_videos_to_shm(dataset_dir: Path, video_shm_root: Path, *, reserve_gib: float = 72.0):
    """Copy referenced enabled-camera MP4 files into /dev/shm if sufficient headroom exists."""
    meta_path = dataset_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())
    policy = meta.get("visual_preprocessing", {})
    unique_sources = {}
    for ep in meta["episodes"]:
        for cam, vinfo in ep["videos"].items():
            if not camera_enabled(policy, cam):
                continue
            src_str = str(vinfo["path"])
            if src_str not in unique_sources:
                src = Path(src_str)
                tag = hashlib.sha1(src_str.encode()).hexdigest()[:12]
                unique_sources[src_str] = video_shm_root / cam / f"{tag}_{src.parent.name}_{src.name}"

    if not unique_sources:
        return {"status": "no_videos", "staged_video_files": 0, "staged_video_gib": 0.0}

    source_sizes = {src_str: Path(src_str).stat().st_size for src_str in unique_sources}
    total_bytes = sum(source_sizes.values())
    probe_root = video_shm_root.parent
    probe_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(probe_root).free
    reserve_bytes = int(reserve_gib * 2**30)
    if free_bytes < total_bytes + reserve_bytes:
        return {
            "status": "skipped_insufficient_shm",
            "staged_video_files": 0,
            "staged_video_gib": 0.0,
            "required_video_gib": round(total_bytes / 2**30, 3),
            "free_shm_gib": round(free_bytes / 2**30, 3),
            "reserve_shm_gib": reserve_gib,
        }

    t0 = time.monotonic()

    def copy_one(item):
        src_str, dst = item
        src = Path(src_str)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_size = source_sizes[src_str]
        if dst.exists() and dst.stat().st_size == src_size:
            return src_size
        tmp = dst.with_suffix(".tmp")
        with src.open("rb") as r, tmp.open("wb") as w:
            shutil.copyfileobj(r, w, 16 * 1024 * 1024)
        if tmp.stat().st_size != src_size:
            raise OSError(f"Incomplete video copy to shm: {dst}")
        tmp.replace(dst)
        return src_size

    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = list(pool.map(copy_one, unique_sources.items()))

    for ep in meta["episodes"]:
        for cam, vinfo in ep["videos"].items():
            src_str = str(vinfo["path"])
            if src_str in unique_sources:
                vinfo["path"] = str(unique_sources[src_str])
    write(meta_path, meta)
    return {
        "status": "staged_to_shm",
        "staged_video_files": len(unique_sources),
        "staged_video_gib": round(sum(sizes) / 2**30, 3),
        "free_shm_after_gib": round(shutil.disk_usage(probe_root).free / 2**30, 3),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def resolve_video_backend(requested: str, dataset_dir: Path):
    """Return an operational video backend; auto probes torchcodec and falls back to pyav."""
    if requested != "auto":
        return requested, None
    meta = json.loads((dataset_dir / "metadata.json").read_text())
    policy = meta.get("visual_preprocessing", {})
    probe = None
    for ep in meta["episodes"]:
        for cam, vinfo in ep["videos"].items():
            if camera_enabled(policy, cam):
                probe = (Path(vinfo["path"]), float(vinfo["offset"]), float(ep["fps"]))
                break
        if probe is not None:
            break
    if probe is None:
        return "pyav", "no_enabled_video_probe"
    try:
        from lerobot.common.datasets.video_utils import decode_video_frames

        path, offset, fps = probe
        decode_video_frames(path, [offset], tolerance_s=0.51 / fps, backend="torchcodec")
        return "torchcodec", None
    except Exception as exc:
        return "pyav", repr(exc)


def main(plan_path):
    plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    plan["job_id"] = os.environ.get("DLC_JOB_ID", plan.get("job_id"))
    gpus = int(plan["gpus"])
    run_root = Path(plan["run_root"])
    def update(stage, **values):
        plan.update(training_stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **values)
        write(run_root / "readiness.json", plan)
    local = Path("/tmp") / plan["run_id"]
    cache = Path("/dev/shm") / plan["run_id"]
    tmp_dir = cache / "tmp"
    checkpoint_root = Path(plan.get("local_checkpoint_root", str(local / "checkpoints")))
    local.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=False)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        update("hardware_check", status="Running", gpu_preflight_status="pending")
        hardware = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"
        ], text=True).strip().splitlines()
        if len(hardware) != gpus or not all("H20" in line for line in hardware):
            raise ValueError(f"Expected {gpus} H20 GPUs, received {hardware}")
        update("runtime_setup", hardware=hardware)
        shutil.copytree(plan["prepared_dataset"], cache / "dataset")
        if plan.get("stage_videos_to_shm", True):
            staging = stage_videos_to_shm(
                cache / "dataset",
                cache / "videos",
                reserve_gib=float(plan.get("shm_reserve_gib", 72.0)),
            )
            print("VIDEO_STAGING " + json.dumps(staging), flush=True)
            update("runtime_setup", video_staging=staging)
        requested_backend = str(plan.get("video_backend", "auto"))
        resolved_backend, fallback_reason = resolve_video_backend(requested_backend, cache / "dataset")
        print(
            "VIDEO_BACKEND "
            + json.dumps(
                {
                    "requested": requested_backend,
                    "resolved": resolved_backend,
                    "fallback_reason": fallback_reason,
                }
            ),
            flush=True,
        )
        update(
            "runtime_setup",
            resolved_video_backend=resolved_backend,
            video_backend_fallback_reason=fallback_reason,
        )
        tokenizer = cache / "assets/big_vision/paligemma_tokenizer.model"
        tokenizer.parent.mkdir(parents=True)
        shutil.copyfile(plan["tokenizer"], tokenizer)
        os.environ.update(
            OPENPI_DATA_HOME=str(cache / "assets"),
            JAX_CACHE_DIR=str(cache / "jax-cache"),
            TMPDIR=str(tmp_dir),
            OPENPI_VIDEO_BACKEND=resolved_backend,
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS=str(plan.get("omp_num_threads", 2)),
            MKL_NUM_THREADS=str(plan.get("mkl_num_threads", 2)),
            OPENBLAS_NUM_THREADS="1",
        )
        # Older submitted plans were frozen with one checkpoint per epoch.
        checkpoint_interval = plan.get("checkpoint_interval_epochs", 1.0)
        actual = training_plan(cache / "dataset", plan["batch_size"], plan["epochs"],
                               resume_completed_epochs=plan.get("resume_completed_epochs", 0),
                               resume_completed_updates=plan.get("resume_completed_updates", 0),
                               checkpoint_interval_epochs=checkpoint_interval)
        for key in ("training_anchors", "episodes", "steps_per_epoch", "steps", "save_freq"):
            if actual[key] != plan[key]:
                raise ValueError(f"Runtime data plan changed for {key}: {actual[key]} != {plan[key]}")
        command = [sys.executable, "-u", str(Path(__file__).with_name("train.py")),
                   "--dataset", str(cache / "dataset"), "--pretrained", plan["pretrained"],
                   "--batch-size", str(plan["batch_size"]), "--epochs", str(plan["epochs"]),
                   "--checkpoint-interval-epochs", str(checkpoint_interval),
                   "--fsdp-devices", str(gpus), "--workers", str(plan.get("workers", 12)),
                   "--seed", str(plan.get("seed", 42)), "--log-freq", "10"]
        if "normalization" in plan:
            command += ["--normalization", str(plan["normalization"])]
        if plan.get("bbox_annotations"):
            from bbox import load_bbox_targets

            annotations = cache / "bbox_annotations.json"
            shutil.copyfile(plan["bbox_annotations"], annotations)
            _, report = load_bbox_targets(cache / "dataset", annotations)
            if report["sha256"] != plan["bbox_annotation_sha256"]:
                raise ValueError("BBox annotations changed after the training plan was prepared")
            command += ["--bbox-annotations", str(annotations)]
        if "bbox_loss_weight" in plan:
            command += ["--bbox-loss-weight", str(plan["bbox_loss_weight"])]
        if "affordance_loss_weight" in plan:
            command += ["--affordance-loss-weight", str(plan["affordance_loss_weight"])]
        if "bbox_spatial_augmentation" in plan:
            command += [
                "--bbox-spatial-augmentation"
                if plan["bbox_spatial_augmentation"]
                else "--no-bbox-spatial-augmentation"
            ]
        if plan.get("checkpoint_min_free_gib"):
            command += ["--checkpoint-min-free-gib", str(plan["checkpoint_min_free_gib"])]
        if "checkpoint_ram_wait_seconds" in plan:
            command += ["--checkpoint-ram-wait-seconds", str(plan["checkpoint_ram_wait_seconds"])]
        if not plan.get("keep_local_checkpoint", True):
            command += ["--no-keep-local-checkpoint"]
        if plan.get("save_first_update"):
            command += ["--save-first-update"]
        if plan.get("resume_checkpoint"):
            checkpoint = Path(plan["resume_checkpoint"])
            shutil.copytree(checkpoint, checkpoint_root / checkpoint.name)
            command += ["--resume", "--resume-completed-epochs", str(plan["resume_completed_epochs"]),
                        "--resume-completed-updates", str(plan["resume_completed_updates"]),
                        "--lr-steps-per-epoch", str(plan["lr_steps_per_epoch"]),
                        "--lr-decay-steps", str(plan["lr_decay_steps"])]
        (run_root / "logs").mkdir(exist_ok=True)
        def run(stage, extra):
            metrics = []
            with (run_root / "logs" / f"{stage}.log").open("w", buffering=1) as log:
                process = subprocess.Popen(command + extra, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    if line.startswith("{"):
                        row = json.loads(line)
                        if "loss" in row and "step" in row:
                            metrics.append(row)
                            if stage == "formal":
                                update("training", formal_startup_validation_status="passed_actual_training",
                                       gpu_preflight_status="passed_actual_training",
                                       completed_optimizer_updates=row["step"], completed_epochs=row["epoch"],
                                       training_progress={"completed_updates": row["step"],
                                           "effective_epochs": row["epoch"], "total_updates": row["total"],
                                           "loss_last": row["loss"], **{
                                               key: row[key] for key in ("loss_action", "bbox_ce", "bbox_token_accuracy", "bbox_boxes",
                                                                        "affordance_ce", "affordance_token_accuracy", "affordance_points",
                                                                        "avg_seconds_per_step", "eta_hours", "grad_norm", "param_norm")
                                               if key in row
                                           }})
                    elif line.startswith("CHECKPOINT_ARCHIVED ") and stage == "formal":
                        row = json.loads(line.removeprefix("CHECKPOINT_ARCHIVED "))
                        first_save = {}
                        if plan.get("save_first_update") and row["step"] == 1:
                            first_save = {"checkpoint_startup_validation_status": "passed_full_oss_archive",
                                          "first_archived_checkpoint": row["path"]}
                        update("training", latest_archived_checkpoint=row["path"], saved_completed_epochs=row["epoch"],
                               checkpoint_wait=None, **first_save)
                    elif line.startswith("WAIT_CHECKPOINT_RAM ") and stage == "formal":
                        update("waiting_for_checkpoint_ram", checkpoint_wait=line.strip())
                code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command + extra)
            return metrics
        # The first real batches exercise strict base loading, full-batch forward,
        # backward and optimizer updates. train.py checks every metric for finiteness.
        # Continue the same run: no redundant model initialization or GPU preflight job.
        update("formal_initialization", gpu_preflight_status="integrated_actual_startup")
        run("formal", ["--output", str(checkpoint_root), "--archive", str(run_root)])
        latest = json.loads((run_root / "latest_checkpoint.json").read_text())
        if latest["step"] != plan["steps"] or latest["epoch"] != 10:
            raise ValueError("Final archive does not contain all ten epochs")
        update("completed", status="Succeeded", completed_optimizer_updates=plan["steps"], completed_epochs=10)
    except BaseException as error:
        update(plan.get("training_stage", "failed"), status="Failed", error=repr(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    main(parser.parse_args().plan)
