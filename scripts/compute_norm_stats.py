"""Compute normalization statistics for a config without decoding videos by default.

Normalization only consumes state and actions.  LeRobot video decoding is therefore
replaced with small zero-image placeholders unless ``--decode-videos`` is passed.
The placeholders keep robot-specific transforms working without paying the cost of
decoding every frame.
"""

import dataclasses
import os

# 使用 HF Mirror 加速下载，并设置本地存储路径
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_LEROBOT_HOME", "/storages/liweile/.cache/huggingface/lerobot")

# 如果需要代理，请取消注释并设置
# os.environ["HTTP_PROXY"] = "http://127.0.0.1:17890"
# os.environ["HTTPS_PROXY"] = "http://127.0.0.1:17890"
import numpy as np
import torch
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
from openpi.shared.tianji_lerobot import ACTION_SEMANTICS
from openpi.shared.tianji_lerobot import SCHEMA_ID
from openpi.shared.tianji_lerobot import collection_identity
from openpi.shared.tianji_lerobot import write_json
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms

def _enable_legacy_lerobot_feature_compatibility() -> None:
    """Accept datasets metadata that used the old ``List`` feature name."""

    try:
        import datasets.features.features as features
    except (ImportError, AttributeError):
        return

    generate_from_dict = features.generate_from_dict

    def generate_from_dict_compat(obj):
        if isinstance(obj, dict) and obj.get("_type") == "List":
            obj = {**obj, "_type": "Sequence"}
        return generate_from_dict(obj)

    features.generate_from_dict = generate_from_dict_compat


def _disable_lerobot_video_decoding() -> None:
    """Replace LeRobot's private video query with transform-compatible placeholders."""

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    def fake_query_videos(self, query_timestamps, ep_idx):
        del ep_idx
        images = {}
        for key, timestamps in query_timestamps.items():
            count = len(timestamps) if hasattr(timestamps, "__len__") else 1
            shape = (3, 32, 32) if count == 1 else (count, 3, 32, 32)
            images[key] = torch.zeros(shape, dtype=torch.uint8)
        return images

    # LeRobot currently has no public hook for replacing video loading. Keep
    # this compatibility shim isolated to the short-lived statistics process.
    LeRobotDataset._query_videos = fake_query_videos  # noqa: SLF001
class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        # NOTE: this length is currently hard-coded for DROID.
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def main(
    config_name: str,
    *,
    max_frames: int | None = None,
    num_workers: int | None = None,
    repo_id: str | None = None,
    decode_videos: bool = False,
    assets_base_dir: str | None = None,
):
    config = _config.get_config(config_name)
    if assets_base_dir is not None:
        config = dataclasses.replace(config, assets_base_dir=assets_base_dir)
    data_factory = config.data if repo_id is None else dataclasses.replace(config.data, repo_id=repo_id)
    data_config = data_factory.create(config.assets_dirs, config.model)
    num_workers = config.num_workers if num_workers is None else num_workers
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}.")

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        if data_config.lerobot_collection_path is not None:
            data_config = dataclasses.replace(data_config, lerobot_decode_images=decode_videos, norm_stats=None)
            print("Computing LeRobot teleoperation statistics from selected valid training windows only.")
        elif data_config.mcap_manifest_path is not None:
            print("Computing native MCAP statistics from training episodes only.")
        else:
            _enable_legacy_lerobot_feature_compatibility()
            if decode_videos:
                print("Video decoding enabled while computing normalization statistics.")
            else:
                print("Video decoding disabled; using 32x32 zero-image placeholders.")
                _disable_lerobot_video_decoding()
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model, num_workers, max_frames
        )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}
    norm_stats = normalize.apply_fixed_quantiles(norm_stats, data_config.fixed_quantile_stats)

    asset_id = data_config.asset_id or data_config.repo_id
    if asset_id is None:
        raise ValueError("Asset id is required to save normalization stats.")
    output_path = config.assets_dirs / asset_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)
    if data_config.lerobot_collection_path is not None:
        write_json(
            output_path / "lerobot_profile.json",
            {
                "data_schema_id": SCHEMA_ID,
                "action_semantics": ACTION_SEMANTICS,
                "dataset_identity": collection_identity(data_config.lerobot_collection_path),
                "action_horizon": config.model.action_horizon,
                "rgb_views": list(data_config.lerobot_rgb_views),
            },
        )


if __name__ == "__main__":
    tyro.cli(main)
