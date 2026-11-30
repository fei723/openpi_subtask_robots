"""Export the existing 58-D trainer into the Sharpa workbench JAX contract.

Only deployment metadata and a byte-identical normalization asset are added.
No model parameters, optimizer settings, action order or loss are converted.
This module deliberately has no JAX/Torch/workbench dependency.
"""

import json
import math
from pathlib import Path

FIELDS = [
    ("left_arm_joint_pos", 7),
    ("left_hand_joint_pos", 22),
    ("right_arm_joint_pos", 7),
    ("right_hand_joint_pos", 22),
]
CAMERAS = ("head_color", "left_wrist_color", "right_wrist_color")
HAND_NAMES = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)
JOINT_NAMES = [
    f"{group}_{i + 1}" if group.endswith("arm") else f"{group}_{HAND_NAMES[i]}"
    for group, width in (
        ("left_arm", 7),
        ("left_hand", 22),
        ("right_arm", 7),
        ("right_hand", 22),
    )
    for i in range(width)
]


def dataset_contract(dataset):
    meta = json.loads((Path(dataset) / "metadata.json").read_text())
    if (
        meta["fields"] != [list(x) for x in FIELDS]
        or meta["cameras"] != list(CAMERAS)
        or meta["action_dim"] != 58
        or meta["action_mode"] != "absolute_joint"
    ):
        raise ValueError("Unsupported dataset order or action semantics")
    fps = {float(e["fps"]) for e in meta["episodes"]}
    if len(fps) != 1 or not all(math.isfinite(x) and x > 0 for x in fps):
        raise ValueError("A single positive dataset FPS is required for deployment")
    return {
        "fps": fps.pop(),
        "sources": meta["sources"],
        "frames": meta["frames"],
        "episodes": len(meta["episodes"]),
        "tasks": meta.get("tasks", []),
        **({"visual_preprocessing": meta["visual_preprocessing"]} if meta.get("visual_preprocessing") else {}),
    }


def workbench_manifest(manifest, step):
    model, settings = manifest["model"], manifest["settings"]
    if (
        model["action_dim"] != 58
        or not model["pi05"]
        or not model["discrete_state_input"]
        or manifest["normalization"] not in ("q01q99", "minmax")
        or manifest["finetune"] != "full_model"
        or manifest["fields"] != [list(x) for x in FIELDS]
        or manifest["cameras"] != list(CAMERAS)
    ):
        raise ValueError("Unsupported training contract for workbench export")
    if model["paligemma_variant"] != "gemma_2b" or model["action_expert_variant"] != "gemma_300m":
        raise ValueError("Workbench export requires the matching non-LoRA pi05 architecture")
    data = manifest["dataset"]
    lr = manifest["lr_schedule"]
    horizon, delay = model["action_horizon"], model["train_time_rtc_max_delay"]
    # These fields reconstruct inference via workbench.trainer.openpi_native.build.
    # Resume training with the source trainer: its masked-tail loss is retained.
    training = dict(
        backend="openpi",
        action_format="joint_abs",
        contract=None,
        mapping={},
        state_ee=False,
        normalization=manifest["normalization"],
        tail="repeat",
        padding_loss_mask=True,
        loss_reduction="global_valid_action_elements",
        source_trainer="sharpa_pi05/train.py",
        dataset=data["sources"][0],
        source_datasets=data["sources"],
        prepared=settings["dataset"],
        output=settings["output"],
        base_model=settings["pretrained"],
        horizon=horizon,
        model_dim=58,
        max_token_len=model["max_token_len"],
        precision=model["dtype"],
        tune="full",
        gradient_checkpointing=model["gradient_checkpointing"],
        trained_rtc_delay=delay,
        fps=data["fps"],
        batch=settings["batch_size"],
        steps=settings["steps"],
        save_steps=settings["save_freq"],
        keep=max(1, math.ceil((settings["steps"] - settings.get("resume_completed_updates", 0)) / settings["save_freq"])),
        workers=settings.get("workers", 4),
        seed=settings.get("seed", 42),
        fsdp_devices=settings.get("fsdp_devices", 2),
        gpus=",".join(str(x) for x in range(settings.get("fsdp_devices", 2))),
        resume=False,
        log_steps=settings.get("log_freq", 10),
        learning_rate=lr["peak_lr"],
        end_lr=lr["decay_lr"],
        warmup_steps=lr["warmup_steps"],
        lr_decay_steps=lr["decay_steps"],
        weight_decay=manifest["optimizer"]["weight_decay"],
        ema=manifest["ema_decay"],
        **({"visual_preprocessing": data["visual_preprocessing"]} if data.get("visual_preprocessing") else {}),
    )
    return dict(
        schema=1,
        **({"contract_version": manifest["contract_version"]} if "contract_version" in manifest else {}),
        backend="openpi",
        checkpoint_format="openpi_orbax",
        action_format="joint_abs",
        contract=None,
        normalization=manifest["normalization"],
        **({"state_clip_range": manifest["state_clip_range"]} if "state_clip_range" in manifest else {}),
        state_ee=False,
        horizon=horizon,
        action_horizon=horizon,
        action_dim=58,
        state_dim=58,
        model_dim=58,
        fps=data["fps"],
        joint_names=JOINT_NAMES,
        joint_units="radians",
        cameras=["head", "left_wrist", "right_wrist"],
        camera_sources=dict(zip(("head", "left_wrist", "right_wrist"), CAMERAS)),
        **({"visual_preprocessing": data["visual_preprocessing"]} if data.get("visual_preprocessing") else {}),
        **({"inference_adapter": "adapter/infer.py:load_policy"} if (data.get("visual_preprocessing") or "contract_version" in manifest) else {}),
        **({"serve_entrypoint": "adapter/serve_pi05.py"} if "contract_version" in manifest else {}),
        trained_rtc_delay=delay,
        rtc_modes=["guided"] + (["trained"] if delay else []),
        rtc_training=dict(
            method="clean_prefix",
            version=1,
            max_delay=delay,
            enabled=delay > 0,
            clean_time=0,
        ),
        max_token_len=model["max_token_len"],
        training=training,
        checkpoint_step=int(step),
        deployment_params=manifest["deployment_params"],
        tail_loss=manifest["loss"],
        source_training_manifest="training_manifest.json",
    )


def write_workbench_export(checkpoint, manifest):
    checkpoint = Path(checkpoint)
    # Canonicalize tuples just as the on-disk training manifest does.
    meta = workbench_manifest(json.loads(json.dumps(manifest)), int(checkpoint.name))
    source = checkpoint / f"assets/sharpa58_{manifest['normalization']}/norm_stats.json"
    destination = checkpoint / "assets/sharpa/norm_stats.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(source.read_bytes())
    temporary.replace(destination)
    temporary = checkpoint / "workbench.json.tmp"
    temporary.write_text(json.dumps(meta, indent=2) + "\n")
    temporary.replace(checkpoint / "workbench.json")
    validate_workbench_export(checkpoint, int(checkpoint.name))


def validate_workbench_export(checkpoint, step):
    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
    meta = json.loads((checkpoint / "workbench.json").read_text())
    if meta != workbench_manifest(manifest, step):
        raise ValueError("Workbench metadata differs from the actual training contract")
    original = (checkpoint / f"assets/sharpa58_{manifest['normalization']}/norm_stats.json").read_bytes()
    if original != (checkpoint / "assets/sharpa/norm_stats.json").read_bytes():
        raise ValueError("Workbench normalization differs from training")
    norms = json.loads(original)["norm_stats"]
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            value = norms[key][field]
            if len(value) != 58 or not all(math.isfinite(x) for x in value):
                raise ValueError("Invalid 58-D normalization asset")
        if any(a > b for a, b in zip(norms[key]["q01"], norms[key]["q99"])):
            raise ValueError("Invalid q01/q99 normalization bounds")
