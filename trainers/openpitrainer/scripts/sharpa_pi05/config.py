"""Tianji + Sharpa training adapter using the framework native OpenPI."""

import dataclasses
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import numpy as np
from bbox import LEGACY_QUERY_IDS
from model import (
    DEFAULT_PROJECTION_INIT,
    PROJECTION_INIT_CONTRACTS,
    SharpaConfig,
    SharpaWeightLoader,
    normalize_projection_init,
)
from openpi import transforms
from openpi.shared import normalize
from openpi.training import config as cfg
from epoch_schedule import EpochCosineDecaySchedule
from prepare import CAMERAS, DIM
from visual_preprocessing import transform_images

PI05_CONTRACT_VERSION = "pi05_sharpa_v1.0"
STATE_CLIP_RANGE = (-1.0, 1.0)
DEFAULT_BBOX_LOSS_WEIGHT = 0.003


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    visual_preprocessing: dict = dataclasses.field(default_factory=dict)

    def __call__(self, data):
        if np.shape(data["state"])[-1] != DIM:
            raise ValueError("Expected 58-D state")
        names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        images, masks = transform_images(data["images"], self.visual_preprocessing)
        result = {
            "image": dict(zip(names, (images[k] for k in CAMERAS), strict=True)),
            "image_mask": dict(zip(names, (masks[k] for k in CAMERAS), strict=True)),
            "state": data["state"],
        }
        for key in ("actions", "action_valid", "bbox_bins", "prompt"):
            if key in data:
                result[key] = data[key]
        return result


@dataclasses.dataclass(frozen=True)
class DataConfig(cfg.DataConfigFactory):
    visual_preprocessing: dict = dataclasses.field(default_factory=dict)

    def create(self, assets_dirs, model_config):
        base = self.create_base_config(assets_dirs, model_config)
        return dataclasses.replace(
            base,
            data_transforms=transforms.Group(inputs=[Inputs(self.visual_preprocessing)]),
            model_transforms=cfg.ModelTransformFactory()(model_config),
            use_quantile_norm=True,
            action_sequence_keys=("actions",),
            prompt_from_task=False,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig(cfg.TrainConfig):
    output_dir: str = ""

    @property
    def checkpoint_dir(self):
        return Path(self.output_dir).resolve()


def build(settings, resume=False, checkpoint=None):
    model = SharpaConfig(
        gradient_checkpointing=True,
        bbox_loss_weight=settings.get("bbox_loss_weight", 0.0),
        bbox_query_token_ids=tuple(tuple(query) for query in settings.get("bbox_query_token_ids", LEGACY_QUERY_IDS)),
        bbox_query_coord_counts=tuple(settings.get("bbox_query_coord_counts", ())),
        affordance_loss_weight=settings.get("affordance_loss_weight", 0.0),
        bbox_camera=settings.get("bbox_camera", "right_wrist_color"),
        bbox_spatial_augmentation=settings.get("bbox_spatial_augmentation", False),
    )
    if checkpoint:
        asset_root = Path(checkpoint) / "assets"
        manifest = json.loads((Path(checkpoint) / "training_manifest.json").read_text())
        normalization = manifest.get("normalization", settings.get("normalization", "q01q99"))
        if normalization not in ("q01q99", "minmax"):
            raise ValueError(f"Unsupported normalization: {normalization}")
        identifier = f"sharpa58_{normalization}"
        visual_policy = manifest.get("dataset", {}).get("visual_preprocessing", {})
    else:
        normalization = settings.get("normalization", "q01q99")
        if normalization not in ("q01q99", "minmax"):
            raise ValueError(f"Unsupported normalization: {normalization}")
        identifier = f"sharpa58_{normalization}"
        lo_key, hi_key = ("min", "max") if normalization == "minmax" else ("q01", "q99")
        meta_path = Path(settings["dataset"]) / "metadata.json"
        metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        visual_policy = metadata.get("visual_preprocessing", {})
        source = Path(settings["dataset"]) / "stats.json"
        raw = json.loads(source.read_text())
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        asset_root = Path(settings["output"]).parent / ".assets" / f"{digest}_{normalization}"
        stats = {
            k: normalize.NormStats(
                mean=np.asarray(v["mean"], dtype=np.float32),
                std=np.asarray(v["std"], dtype=np.float32),
                q01=np.asarray(v[lo_key], dtype=np.float32),
                q99=np.asarray(v[hi_key], dtype=np.float32),
            )
            for k, v in raw.items()
        }
        normalize.save(asset_root / identifier, stats)
    projection_init = normalize_projection_init(settings.get("projection_init", DEFAULT_PROJECTION_INIT))
    return TrainConfig(
        name="sharpa_pi05",
        exp_name=Path(settings["output"]).name,
        model=model,
        data=DataConfig(
            repo_id="sharpa58",
            assets=cfg.AssetsConfig(assets_dir=str(asset_root), asset_id=identifier),
            visual_preprocessing=visual_policy,
        ),
        # If a crashed run has no committed checkpoint yet, OpenPI falls back
        # to fresh initialization. Keep the pretrained loader available then.
        weight_loader=SharpaWeightLoader(
            str(Path(settings["pretrained"]) / "params"),
            mode=projection_init,
        ),
        freeze_filter=nnx.Nothing,
        batch_size=settings["batch_size"],
        num_train_steps=settings["steps"],
        save_interval=settings["save_freq"],
        keep_period=settings["save_freq"],
        log_interval=settings.get("log_freq", 10),
        num_workers=settings.get("workers", 4),
        seed=settings.get("seed", 42),
        fsdp_devices=settings.get("fsdp_devices", 2),
        lr_schedule=EpochCosineDecaySchedule(
            warmup_steps=min(
                1000,
                max(1, int((settings.get("lr_decay_steps") or settings["steps"]) * 0.1)),
                max(0, (settings.get("lr_decay_steps") or settings["steps"]) - 1),
            ),
            peak_lr=2.5e-5, decay_steps=settings.get("lr_decay_steps") or settings["steps"], decay_lr=2.5e-6,
            steps_per_epoch=settings.get("steps_per_epoch", 1),
            lr_steps_per_epoch=settings.get("lr_steps_per_epoch") or settings.get("steps_per_epoch", 1),
            resume_completed_epochs=settings.get("resume_completed_epochs", 0),
            resume_completed_updates=settings.get("resume_completed_updates", 0),
        ),
        ema_decay=0.99,
        wandb_enabled=False,
        resume=resume,
        output_dir=settings["output"],
        policy_metadata={
            "contract_version": PI05_CONTRACT_VERSION,
            "robot": "tianji-sharpa",
            "action_dim": 58,
            "action_mode": "absolute_joint",
            "normalization": normalization,
            "projection_init": PROJECTION_INIT_CONTRACTS[projection_init],
            "state_clip_range": list(STATE_CLIP_RANGE),
            "rtc_max_delay": 10,
            "tail": "repeat_last_mask_global_valid_mean",
            "visual_preprocessing": visual_policy,
        },
    )
