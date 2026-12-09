"""Prepare, validate, and optionally submit a PI0.5 training run for PAI DLC or local DSW.

Safe by default: prepares frozen plan.json, source.tar.gz, and create_job.json (or run_local.sh)
after running full offline preflight checks. Only calls PAI DLC CreateJob when --submit is passed.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from config import DEFAULT_BBOX_LOSS_WEIGHT, PI05_CONTRACT_VERSION, STATE_CLIP_RANGE, build
from model import (
    DEFAULT_PROJECTION_INIT,
    PROJECTION_INIT_CONTRACTS,
    PROJECTION_INIT_MODES,
    normalize_projection_init,
)
from schedule import DEFAULT_CHECKPOINT_INTERVAL_EPOCHS, training_plan
from visual_preprocessing import camera_enabled

DEFAULT_WORKSPACE_ID = "1475519"
DEFAULT_RESOURCE_ID = "quota13kxwcqttru"
DEFAULT_RESOURCE_NAME = "ai-dev-h20-common-001"
DEFAULT_PRIORITY = 9
DEFAULT_IMAGE = (
    "acr-molinx-sh-registry-vpc.cn-shanghai.cr.aliyuncs.com/ai-01-dev/base:"
    "tianji-openpi-a4a2130a1d1b-20261013-dual@"
    "sha256:ab0c51290af832ff3f84e1ebced2d4dbfeec3c52797dcd827fdf9d0209c79f94"
)
DEFAULT_PRETRAINED = "/mnt/data/zsh/code/model/openpi/pi05_base"
DEFAULT_TOKENIZER = "/mnt/data/zsh/ckpt/TJ_sharpa/lerobot_v002/big_vision/paligemma_tokenizer.model"
DEFAULT_RUNS_ROOT = "/mnt/data/zsh/runs/TJ_sharpa/openpitrainer"
DEFAULT_LOCAL_PYTHON = "/mnt/workspace/zsh/uv-envs/openpi/bin/python"

OSS0_DATASOURCE = {
    "Uri": "oss://ai-dev-data-system0.oss-cn-shanghai-internal.aliyuncs.com/",
    "MountPath": "/mnt/data",
    "MountAccess": "RW",
    "Options": '{"mountType": "ossfs"}',
}
OSS1_DATASOURCE = {
    "Uri": "oss://ai-dev-data-system1.oss-cn-shanghai-internal.aliyuncs.com/",
    "MountPath": "/mnt/data1",
    "MountAccess": "RW",
    "Options": '{"mountType": "ossfs"}',
}

DEFAULT_RESOURCE_PROFILES = {
    2: {"cpu": 32, "memory_gib": 256, "shm_gib": 128},
    4: {"cpu": 32, "memory_gib": 256, "shm_gib": 128},
    8: {"cpu": 64, "memory_gib": 512, "shm_gib": 128},
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def inspect_dataset_videos(
    prepared_dir: Path,
    *,
    shared_memory_gib: float = 128.0,
    host_memory_gib: float = 256.0,
    shm_reserve_gib: float = 72.0,
    checkpoint_min_free_gib: float = 96.0,
):
    """Audit enabled-camera video footprint, OSS1 dependency, and /dev/shm staging fit."""
    meta = json.loads((Path(prepared_dir) / "metadata.json").read_text())
    policy = meta.get("visual_preprocessing", {})
    unique_paths = {}
    for ep in meta["episodes"]:
        for cam, vinfo in ep["videos"].items():
            if not camera_enabled(policy, cam):
                continue
            src = str(vinfo["path"])
            if src not in unique_paths:
                unique_paths[src] = Path(src).stat().st_size

    total_bytes = sum(unique_paths.values())
    total_gib = round(total_bytes / 2**30, 3)
    uses_oss1 = any(p.startswith("/mnt/data1/") for p in unique_paths) or any(
        str(s).startswith("/mnt/data1/") for s in meta.get("sources", [])
    )
    ram_reserve_gib = max(shm_reserve_gib, checkpoint_min_free_gib + 48.0)
    shm_budget_gib = round(max(0.0, shared_memory_gib - shm_reserve_gib), 3)
    ram_budget_gib = round(max(0.0, host_memory_gib - ram_reserve_gib), 3)
    will_stage = (total_gib <= shm_budget_gib) and (total_gib <= ram_budget_gib)
    return {
        "enabled_video_files": len(unique_paths),
        "enabled_video_gib": total_gib,
        "uses_oss1": uses_oss1,
        "shm_budget_gib": shm_budget_gib,
        "ram_budget_gib": ram_budget_gib,
        "will_stage_to_shm": will_stage,
    }


def git_info(repo_root: Path, *, allow_dirty: bool = False):
    status = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain"], text=True
    ).strip()
    if status and not allow_dirty:
        raise RuntimeError(f"Git worktree is dirty ({repo_root}); commit changes first:\n{status}")
    revision = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    return {"revision": revision, "branch": branch, "dirty": bool(status)}


def pack_source_archive(repo_root: Path, revision: str, output_tar: Path):
    """Archive the exact committed revision and verify required trainer scripts exist."""
    output_tar = Path(output_tar)
    output_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_tar.with_name(output_tar.name + ".tmp")
    subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar.gz", f"--output={tmp}", revision],
        check=True,
    )
    required = {
        "trainers/openpitrainer/scripts/sharpa_pi05/action_postprocess.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/archive.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/dlc_worker.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/eval_pi05.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/train.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/config.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/dataset.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/model.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/serve_pi05.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/pi05_rxmotion.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/pi05_rtc_rxmotion.py",
        "trainers/openpitrainer/scripts/sharpa_pi05/workbench_export.py",
    }
    with tarfile.open(tmp) as tar:
        members = set(tar.getnames())
        missing = sorted(required - members)
        if missing:
            raise ValueError(f"Archived source is missing required files: {missing}")
    tmp.replace(output_tar)
    return output_tar


def build_plan(
    *,
    run_id: str,
    run_root: Path,
    prepared_data: Path,
    gpus: int,
    batch_size: int,
    epochs: int = 10,
    checkpoint_interval_epochs: float = DEFAULT_CHECKPOINT_INTERVAL_EPOCHS,
    normalization: str = "q01q99",
    projection_init: str = DEFAULT_PROJECTION_INIT,
    archive_train_state: str = "latest",
    workers: int = 12,
    video_backend: str = "auto",
    stage_videos_to_shm: bool = True,
    shm_reserve_gib: float = 72.0,
    checkpoint_min_free_gib: float = 96.0,
    checkpoint_ram_wait_seconds: float = 600.0,
    save_first_update: bool = True,
    keep_local_checkpoint: bool = False,
    seed: int = 42,
    pretrained: str = DEFAULT_PRETRAINED,
    tokenizer: str = DEFAULT_TOKENIZER,
    execution_backend: str = "dlc",
    cpu_cores: int = 32,
    host_memory_gib: int = 256,
    shared_memory_gib: int = 128,
    code_revision: str = "",
    code_branch: str = "",
    source_worktree: str = "",
    task: str = "",
    task_zh: str = "",
    variant: str = "",
    registry_key: str = "",
    bbox_annotations: str | None = None,
    bbox_loss_weight: float | None = None,
    affordance_loss_weight: float = 0.0,
    bbox_spatial_augmentation: bool | None = None,
):
    if gpus < 1 or batch_size % gpus != 0:
        raise ValueError(f"Global batch_size={batch_size} must be divisible by gpus={gpus}")
    if normalization not in ("minmax", "q01q99"):
        raise ValueError(f"Unsupported normalization: {normalization}")
    resolved_projection_init = normalize_projection_init(projection_init)
    if archive_train_state not in ("latest", "all", "none"):
        raise ValueError(f"Unsupported archive_train_state: {archive_train_state}")
    resolved_bbox_weight = (
        DEFAULT_BBOX_LOSS_WEIGHT if (bbox_annotations and not affordance_loss_weight) else 0.0
    ) if bbox_loss_weight is None else float(bbox_loss_weight)

    prepared_dir = Path(prepared_data).resolve()
    meta = json.loads((prepared_dir / "metadata.json").read_text())
    stats = json.loads((prepared_dir / "stats.json").read_text())
    req_bounds = ("min", "max") if normalization == "minmax" else ("q01", "q99")
    for key in ("state", "actions"):
        for field in ("mean", "std", *req_bounds):
            if field not in stats[key] or len(stats[key][field]) != 58:
                raise ValueError(f"stats.json missing valid 58-D {key}.{field} for {normalization}")

    plan = training_plan(
        prepared_dir,
        batch_size,
        epochs,
        checkpoint_interval_epochs=checkpoint_interval_epochs,
    )
    visual_policy = meta.get("visual_preprocessing", {})
    enabled_cameras = [c for c in meta["cameras"] if camera_enabled(visual_policy, c)]
    camera_masks = {c: camera_enabled(visual_policy, c) for c in meta["cameras"]}

    bbox_fields = {}
    if bbox_annotations and (resolved_bbox_weight > 0 or affordance_loss_weight > 0):
        from bbox import encode_bbox_queries, load_bbox_targets

        _, coverage = load_bbox_targets(prepared_dir, bbox_annotations)
        bbox_fields = {
            "bbox_annotations": str(Path(bbox_annotations).resolve()),
            "bbox_annotation_sha256": coverage["sha256"],
            "bbox_camera": coverage["camera"],
            "bbox_schema_version": coverage["version"],
            "bbox_query_token_ids": encode_bbox_queries(coverage["version"], queries=coverage["queries"]),
            "bbox_query_coord_counts": coverage["query_coord_counts"],
            "bbox_coverage": coverage,
            "bbox_spatial_augmentation": (
                True if bbox_spatial_augmentation is None else bool(bbox_spatial_augmentation)
            ),
        }
    else:
        bbox_fields = {
            "bbox_spatial_augmentation": False,
        }

    run_root = Path(run_root)
    plan.update(
        contract_version=PI05_CONTRACT_VERSION,
        state_clip_range=list(STATE_CLIP_RANGE),
        projection_init=resolved_projection_init,
        projection_init_contract=PROJECTION_INIT_CONTRACTS[resolved_projection_init],
        calibrate_expanded_readout=(resolved_projection_init == "plan_d"),
        model="pi05",
        pretrained=pretrained,
        initialization_checkpoint=str(Path(pretrained) / "params"),
        original_pretrained_base=pretrained,
        original_initialization_checkpoint=str(Path(pretrained) / "params"),
        initialization_mode="original_released_pretrained_base",
        fresh_optimizer=True,
        optimizer_initialization="fresh",
        schedule_initialization="fresh",
        initial_optimizer_update=0,
        continues_task_checkpoint=False,
        resume_checkpoint=None,
        action_dim=58,
        state_dim=58,
        action_semantics="absolute_arm_joint_and_hand_joint_targets_rad",
        normalization=normalization,
        archive_train_state=archive_train_state,
        cameras=meta["cameras"],
        enabled_cameras=enabled_cameras,
        camera_masks=camera_masks,
        visual_preprocessing=visual_policy,
        tactile=False,
        action_horizon=50,
        rtc_max_delay=10,
        rtc_enabled=True,
        moge_enabled=False,
        bbox_loss_weight=float(resolved_bbox_weight),
        affordance_loss_weight=float(affordance_loss_weight),
        **bbox_fields,
        tokenizer=tokenizer,
        run_id=run_id,
        short_name=run_id,
        display_name=run_id,
        registry_key=registry_key,
        task=task,
        task_zh=task_zh,
        variant=variant,
        run_root=str(run_root),
        dataset_root=meta["sources"][0] if meta.get("sources") else "",
        source_datasets=meta.get("sources", []),
        prepared_dataset=str(run_root / "prepared_data"),
        normalization_assets=str(run_root / "prepared_data/stats.json"),
        required_inference_adapter="adapter/infer.py:load_policy",
        code_revision=code_revision,
        code_branch=code_branch,
        source_worktree=source_worktree,
        source_archive=str(run_root / "source.tar.gz"),
        execution_backend=execution_backend,
        resource_name=DEFAULT_RESOURCE_NAME if execution_backend == "dlc" else "local_dsw",
        quota=DEFAULT_RESOURCE_ID if execution_backend == "dlc" else "local_dsw",
        priority=DEFAULT_PRIORITY,
        gpus=gpus,
        fsdp_devices=gpus,
        global_batch_size=batch_size,
        per_gpu_batch_size=batch_size // gpus,
        gradient_accumulation_steps=1,
        cpu_cores=cpu_cores,
        host_memory_gib=host_memory_gib,
        shared_memory_gib=shared_memory_gib,
        workers=workers,
        video_backend=video_backend,
        stage_videos_to_shm=stage_videos_to_shm,
        shm_reserve_gib=shm_reserve_gib,
        omp_num_threads=2,
        mkl_num_threads=2,
        seed=seed,
        num_train_epochs=epochs,
        total_optimizer_updates=plan["steps"],
        learning_rate=2.5e-5,
        ema_decay=0.99,
        save_first_update=save_first_update,
        keep_local_checkpoint=keep_local_checkpoint,
        checkpoint_min_free_gib=checkpoint_min_free_gib,
        checkpoint_ram_wait_seconds=checkpoint_ram_wait_seconds,
        local_checkpoint_root=f"/dev/shm/{run_id}/checkpoints",
        epoch_checkpoint_archive=str(run_root / "checkpoints"),
        readiness=str(run_root / "readiness.json"),
        status="Prepared",
        training_submitted=False,
        training_stage="awaiting_allocation" if execution_backend == "dlc" else "prepared_local",
        gpu_preflight_status="pending_integrated_actual_startup",
        formal_startup_validation_status="pending",
        offline_preflight_status="passed",
        prepared_utc=now_utc(),
    )
    return plan


def validate_offline(plan: dict, prepared_data: Path, tmp_output_dir: Path):
    """Verify pretrained base, tokenizer, and offline OpenPI TrainConfig construction."""
    if not (Path(plan["initialization_checkpoint"]) / "_METADATA").is_file():
        raise FileNotFoundError(f"Missing pretrained base _METADATA: {plan['initialization_checkpoint']}")
    if not Path(plan["tokenizer"]).is_file():
        raise FileNotFoundError(f"Missing tokenizer: {plan['tokenizer']}")

    settings = {
        "dataset": str(prepared_data),
        "output": str(tmp_output_dir / "checkpoints"),
        "pretrained": plan["pretrained"],
        "normalization": plan["normalization"],
        "projection_init": plan.get("projection_init", DEFAULT_PROJECTION_INIT),
        "batch_size": plan["batch_size"],
        "steps": plan["steps"],
        "save_freq": plan["save_freq"],
        "steps_per_epoch": plan["steps_per_epoch"],
        "fsdp_devices": plan["gpus"],
        "workers": plan["workers"],
        "seed": plan["seed"],
        "bbox_loss_weight": plan["bbox_loss_weight"],
        "affordance_loss_weight": plan["affordance_loss_weight"],
        "bbox_spatial_augmentation": plan["bbox_spatial_augmentation"],
    }
    if plan.get("bbox_query_token_ids"):
        settings["bbox_camera"] = plan["bbox_camera"]
        settings["bbox_query_token_ids"] = plan["bbox_query_token_ids"]
        settings["bbox_query_coord_counts"] = plan["bbox_query_coord_counts"]

    cfg = build(settings)
    if cfg.batch_size != plan["batch_size"] or cfg.fsdp_devices != plan["gpus"]:
        raise ValueError("TrainConfig batch/FSDP mismatch")
    if cfg.policy_metadata["normalization"] != plan["normalization"]:
        raise ValueError("TrainConfig normalization mismatch")
    if cfg.model.action_dim != 58 or cfg.model.train_time_rtc_max_delay != 10:
        raise ValueError("TrainConfig model contract mismatch")
    return cfg


def build_create_job(
    plan: dict,
    *,
    image: str = DEFAULT_IMAGE,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    resource_id: str = DEFAULT_RESOURCE_ID,
    priority: int = DEFAULT_PRIORITY,
    mount_oss1: bool = False,
    max_running_minutes: int = 20160,
):
    """Build PAI DLC CreateJob payload and validate UserCommand syntax via bash -n."""
    run_root = plan["run_root"]
    user_command = (
        "set -eu\n"
        f"tar -xzf {run_root}/source.tar.gz -C /opt/project\n"
        "cd /opt/project/trainers/openpitrainer\n"
        "export PYTHONPATH=/opt/project/trainers/openpitrainer/vendor/openpi/src:"
        "/opt/project/trainers/openpitrainer/vendor/openpi/packages/openpi-client/src\n"
        f"export DLC_CODE_REVISION={plan['code_revision']}\n"
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1\n"
        "export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1\n"
        "export TOKENIZERS_PARALLELISM=false\n"
        f"export OMP_NUM_THREADS={plan.get('omp_num_threads', 2)} "
        f"MKL_NUM_THREADS={plan.get('mkl_num_threads', 2)} OPENBLAS_NUM_THREADS=1\n"
        "export WANDB_MODE=disabled XLA_PYTHON_CLIENT_MEM_FRACTION=0.90\n"
        f"exec /opt/venv/bin/python -u scripts/sharpa_pi05/dlc_worker.py --plan {run_root}/plan.json\n"
    )
    subprocess.run(["bash", "-n"], input=user_command, text=True, check=True)
    data_sources = [dict(OSS0_DATASOURCE)]
    if mount_oss1:
        data_sources.append(dict(OSS1_DATASOURCE))
    return {
        "WorkspaceId": workspace_id,
        "DisplayName": plan["display_name"],
        "JobType": "PyTorchJob",
        "Accessibility": "PRIVATE",
        "JobSpecs": [
            {
                "Type": "Worker",
                "PodCount": 1,
                "Image": image,
                "ResourceConfig": {
                    "GPU": str(plan["gpus"]),
                    "CPU": str(plan["cpu_cores"]),
                    "Memory": f"{plan['host_memory_gib']}Gi",
                    "SharedMemory": f"{plan['shared_memory_gib']}Gi",
                },
            }
        ],
        "DataSources": data_sources,
        "UserCommand": user_command,
        "JobMaxRunningTimeMinutes": int(max_running_minutes),
        "ResourceId": resource_id,
        "Priority": int(priority),
    }


def build_local_script(
    plan: dict,
    *,
    repo_root: Path,
    python_bin: str = DEFAULT_LOCAL_PYTHON,
    cuda_visible_devices: str | None = None,
):
    """Build a standalone local DSW bash launcher invoking the same dlc_worker.py."""
    trainer_root = Path(repo_root).resolve() / "trainers/openpitrainer"
    devices = cuda_visible_devices or ",".join(str(i) for i in range(int(plan["gpus"])))
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"export CUDA_VISIBLE_DEVICES={devices}\n"
        f"export PYTHONPATH={trainer_root}/vendor/openpi/src:{trainer_root}/vendor/openpi/packages/openpi-client/src\n"
        f"exec {python_bin} -u {trainer_root}/scripts/sharpa_pi05/dlc_worker.py --plan {plan['run_root']}/plan.json\n"
    )
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    return script


def dlc_api(action: str, *args):
    result = subprocess.run(
        [
            "aliyun",
            "pai-dlc",
            action,
            "--endpoint",
            "pai-dlc.cn-shanghai.aliyuncs.com",
            "--region",
            "cn-shanghai",
            *args,
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.split("EncodedDiagnosticMessage:")[0][:1500])
    return json.loads(result.stdout)


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", help="Optional JSON run specification file; CLI flags override config keys")
    pre_args, _ = pre.parse_known_args(argv)
    config_defaults = {}
    if pre_args.config:
        raw_cfg = json.loads(Path(pre_args.config).read_text())
        if not isinstance(raw_cfg, dict):
            raise ValueError("--config must contain a JSON object")
        config_defaults = raw_cfg

    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    p.add_argument("--run-id", required="run_id" not in config_defaults)
    p.add_argument(
        "--prepared-data",
        required="prepared_data" not in config_defaults,
        help="Existing prepared_data directory",
    )
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--backend", choices=("dlc", "local"), default="dlc")
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--checkpoint-interval-epochs", type=float, default=DEFAULT_CHECKPOINT_INTERVAL_EPOCHS)
    p.add_argument("--normalization", choices=("q01q99", "minmax"), default="q01q99")
    p.add_argument("--projection-init", choices=PROJECTION_INIT_MODES, default=DEFAULT_PROJECTION_INIT)
    p.add_argument("--archive-train-state", choices=("latest", "all", "none"), default="latest")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--video-backend", choices=("auto", "torchcodec", "pyav"), default="auto")
    p.add_argument("--stage-videos-to-shm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shm-reserve-gib", type=float, default=72.0)
    p.add_argument("--checkpoint-min-free-gib", type=float, default=96.0)
    p.add_argument("--save-first-update", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--keep-local-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--cpu", type=int, help="Override pod CPU cores")
    p.add_argument("--memory-gib", type=int, help="Override pod RAM GiB")
    p.add_argument("--shm-gib", type=int, help="Override pod SharedMemory GiB")
    p.add_argument("--mount-oss1", action="store_true", help="Force mounting OSS1 at /mnt/data1")
    p.add_argument("--bbox-annotations")
    p.add_argument("--bbox-loss-weight", type=float, default=None)
    p.add_argument("--affordance-loss-weight", type=float, default=0.0)
    p.add_argument("--bbox-spatial-augmentation", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--task", default="")
    p.add_argument("--task-zh", default="")
    p.add_argument("--variant", default="")
    p.add_argument("--registry-key", default="")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--workspace-id", default=DEFAULT_WORKSPACE_ID)
    p.add_argument("--resource-id", default=DEFAULT_RESOURCE_ID)
    p.add_argument("--priority", type=int, default=DEFAULT_PRIORITY)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-dirty", action="store_true", help="Allow dry-run from a dirty worktree")
    p.add_argument("--submit", action="store_true", help="Actually call PAI DLC CreateJob")
    if config_defaults:
        unknown = sorted(set(config_defaults) - {action.dest for action in p._actions})
        if unknown:
            raise ValueError(f"Unknown keys in --config file: {unknown}")
        p.set_defaults(**config_defaults)
    args = p.parse_args(argv)

    if args.submit and args.backend != "dlc":
        raise ValueError("--submit is only supported with --backend dlc")
    if args.submit and args.allow_dirty:
        raise ValueError("Refusing --submit from a dirty worktree; commit code first")

    repo_root = Path(__file__).resolve().parents[4]
    git = git_info(repo_root, allow_dirty=args.allow_dirty)
    profile = DEFAULT_RESOURCE_PROFILES.get(args.gpus, {"cpu": 32, "memory_gib": 256, "shm_gib": 128})
    cpu_cores = args.cpu or profile["cpu"]
    host_memory_gib = args.memory_gib or profile["memory_gib"]
    shared_memory_gib = args.shm_gib or profile["shm_gib"]

    run_root = Path(args.runs_root) / args.run_id
    if run_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {run_root}")

    prepared_src = Path(args.prepared_data).resolve()
    video_audit = inspect_dataset_videos(
        prepared_src,
        shared_memory_gib=shared_memory_gib,
        host_memory_gib=host_memory_gib,
        shm_reserve_gib=args.shm_reserve_gib,
        checkpoint_min_free_gib=args.checkpoint_min_free_gib,
    )
    plan = build_plan(
        run_id=args.run_id,
        run_root=run_root,
        prepared_data=prepared_src,
        gpus=args.gpus,
        batch_size=args.batch_size,
        epochs=args.epochs,
        checkpoint_interval_epochs=args.checkpoint_interval_epochs,
        normalization=args.normalization,
        projection_init=args.projection_init,
        archive_train_state=args.archive_train_state,
        workers=args.workers,
        video_backend=args.video_backend,
        stage_videos_to_shm=args.stage_videos_to_shm,
        shm_reserve_gib=args.shm_reserve_gib,
        checkpoint_min_free_gib=args.checkpoint_min_free_gib,
        save_first_update=args.save_first_update,
        keep_local_checkpoint=args.keep_local_checkpoint,
        seed=args.seed,
        pretrained=args.pretrained,
        tokenizer=args.tokenizer,
        execution_backend=args.backend,
        cpu_cores=cpu_cores,
        host_memory_gib=host_memory_gib,
        shared_memory_gib=shared_memory_gib,
        code_revision=git["revision"],
        code_branch=git["branch"],
        source_worktree=str(repo_root),
        task=args.task,
        task_zh=args.task_zh,
        variant=args.variant,
        registry_key=args.registry_key,
        bbox_annotations=args.bbox_annotations,
        bbox_loss_weight=args.bbox_loss_weight,
        affordance_loss_weight=args.affordance_loss_weight,
        bbox_spatial_augmentation=args.bbox_spatial_augmentation,
    )
    plan["video_staging_preflight"] = video_audit

    tmp_check = Path("/dev/shm") / f"preflight-{args.run_id}"
    try:
        validate_offline(plan, prepared_src, tmp_check)
    finally:
        if tmp_check.exists():
            shutil.rmtree(tmp_check)

    run_root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(prepared_src, run_root / "prepared_data")
    if plan.get("bbox_annotations"):
        (run_root / "data").mkdir(exist_ok=True)
        frozen_bbox = run_root / "data/bbox_annotations.json"
        shutil.copyfile(plan["bbox_annotations"], frozen_bbox)
        plan["bbox_annotations"] = str(frozen_bbox)

    pack_source_archive(repo_root, git["revision"], run_root / "source.tar.gz")

    if args.backend == "dlc":
        request = build_create_job(
            plan,
            image=args.image,
            workspace_id=args.workspace_id,
            resource_id=args.resource_id,
            priority=args.priority,
            mount_oss1=bool(args.mount_oss1 or video_audit["uses_oss1"]),
        )
        write_json(run_root / "create_job.json", request)
    else:
        script_path = run_root / "run_local.sh"
        script_path.write_text(build_local_script(plan, repo_root=repo_root))
        script_path.chmod(0o755)
        request = None

    write_json(run_root / "plan.json", plan)
    write_json(run_root / "readiness.json", plan)

    if args.submit:
        write_json(run_root / "submission_attempt.json", {"started_utc": now_utc(), "display_name": args.run_id})
        receipt = dlc_api("CreateJob", "--body", json.dumps(request))
        write_json(run_root / "submission.json", receipt)
        job = dlc_api("GetJob", "--JobId", receipt["JobId"])
        write_json(run_root / "job_status.json", job)
        if int(job.get("RequestGPU", -1)) != int(plan["gpus"]) or job.get("ResourceId") != args.resource_id:
            raise ValueError(
                f"Submitted job spec mismatch: RequestGPU={job.get('RequestGPU')}, ResourceId={job.get('ResourceId')}"
            )
        plan.update(
            job_id=receipt["JobId"],
            status=job["Status"],
            training_submitted=True,
            submitted_utc=job["GmtCreateTime"],
            job_request=str(run_root / "create_job.json"),
            submission_receipt=str(run_root / "submission.json"),
        )
        write_json(run_root / "plan.json", plan)
        write_json(run_root / "readiness.json", plan)

    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "run_root": str(run_root),
                "backend": args.backend,
                "submitted": args.submit,
                "job_id": plan.get("job_id"),
                "gpus": plan["gpus"],
                "batch_size": plan["batch_size"],
                "normalization": plan["normalization"],
                "workers": plan["workers"],
                "video_backend": plan["video_backend"],
                "steps": plan["steps"],
                "save_freq": plan["save_freq"],
                "video_staging_preflight": video_audit,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
