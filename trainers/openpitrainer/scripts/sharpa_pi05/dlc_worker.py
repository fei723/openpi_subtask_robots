"""Run ten fresh epochs; validate the actual startup batches in the same run."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from schedule import training_plan


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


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
    checkpoint_root = Path(plan.get("local_checkpoint_root", str(local / "checkpoints")))
    local.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=False)
    try:
        update("hardware_check", status="Running", gpu_preflight_status="pending")
        hardware = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"
        ], text=True).strip().splitlines()
        if len(hardware) != gpus or not all("H20" in line for line in hardware):
            raise ValueError(f"Expected {gpus} H20 GPUs, received {hardware}")
        update("runtime_setup", hardware=hardware)
        shutil.copytree(plan["prepared_dataset"], cache / "dataset")
        tokenizer = cache / "assets/big_vision/paligemma_tokenizer.model"
        tokenizer.parent.mkdir(parents=True)
        shutil.copyfile(plan["tokenizer"], tokenizer)
        os.environ.update(OPENPI_DATA_HOME=str(cache / "assets"),
                          JAX_CACHE_DIR=str(cache / "jax-cache"),
                          OPENPI_VIDEO_BACKEND=str(plan.get("video_backend", "pyav")))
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
                   "--fsdp-devices", str(gpus), "--workers", str(plan.get("workers", 4)),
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
