"""Read validated numeric caches and three original RGB videos."""

import json
from pathlib import Path

import numpy as np
from prepare import CAMERAS, DIM, FIELDS
from visual_preprocessing import camera_enabled, placeholder


class EpochSampler:
    """Reconstruct an epoch's shuffle without decoding already consumed batches."""

    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.seek(0)

    def seek(self, completed_steps):
        steps_per_epoch = self.size // self.batch_size
        self.epoch, offset = divmod(completed_steps, steps_per_epoch)
        self.offset = offset * self.batch_size

    def __len__(self):
        return self.size

    def __iter__(self):
        import torch

        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.size, generator=generator).tolist()
        offset = self.offset
        self.epoch += 1
        self.offset = 0
        return iter(indices[offset:])


class SharpaDataset:
    def __init__(self, root, horizon=50, bbox_targets=None, *, split="train"):
        if split not in ("train", "val", "all"):
            raise ValueError(f"Unsupported dataset split: {split}")
        self.root = Path(root)
        self.horizon = horizon
        self.bbox_targets = bbox_targets
        self.split = split
        self.meta = json.loads((self.root / "metadata.json").read_text())
        expected_fields = [list(item) for item in FIELDS]
        if (
            self.meta.get("action_dim") != DIM
            or self.meta.get("fields") != expected_fields
            or self.meta.get("cameras") != list(CAMERAS)
            or self.meta.get("action_mode") != "absolute_joint"
        ):
            raise ValueError(
                "Dataset does not match Tianji arms + Sharpa hands (58 absolute joints)"
            )
        self._open()

    def _open(self):
        for key in ("state", "actions", "timestamp", "episode", "task", "target_end"):
            setattr(self, key, np.load(self.root / (key + ".npy"), mmap_mode="r"))
        if self.split == "train":
            self.anchors = np.load(self.root / "anchors.npy", mmap_mode="r")
        elif self.split == "val":
            val_path = self.root / "val_anchors.npy"
            if not val_path.is_file():
                raise FileNotFoundError(f"Dataset has no held-out validation split: {val_path}")
            self.anchors = np.load(val_path, mmap_mode="r")
        else:
            train_anchors = np.load(self.root / "anchors.npy", mmap_mode="r")
            val_path = self.root / "val_anchors.npy"
            if val_path.is_file():
                val_anchors = np.load(val_path, mmap_mode="r")
                self.anchors = np.union1d(train_anchors, val_anchors)
            else:
                self.anchors = train_anchors

    def __getstate__(self):
        return {
            "root": self.root,
            "horizon": self.horizon,
            "meta": self.meta,
            "bbox_targets": self.bbox_targets,
            "split": self.split,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __len__(self):
        return len(self.anchors)

    def chunk(self, index):
        index = int(self.anchors[index])
        end = int(self.target_end[index])
        indices = np.arange(index, index + self.horizon)
        return self.actions[np.minimum(indices, end - 1)].copy(), indices < end

    def __getitem__(self, index):
        import os

        from lerobot.common.datasets.video_utils import decode_video_frames

        actions, valid = self.chunk(index)
        index = int(self.anchors[index])
        episode = self.meta["episodes"][int(self.episode[index])]
        images = {}
        for camera in CAMERAS:
            policy = self.meta.get("visual_preprocessing", {})
            if not camera_enabled(policy, camera):
                images[camera] = placeholder(policy)
                continue
            video = episode["videos"][camera]
            frame = decode_video_frames(
                Path(video["path"]),
                [float(self.timestamp[index]) + video["offset"]],
                tolerance_s=0.51 / episode["fps"],
                backend=os.getenv("OPENPI_VIDEO_BACKEND", "torchcodec"),
            )[0]
            # Decoder returns RGB CHW float [0,1]; native OpenPI resizes below.
            images[camera] = np.clip(np.asarray(frame).transpose(1, 2, 0) * 255, 0, 255).astype(
                np.uint8
            )
        sample = {
            "images": images,
            "state": self.state[index].copy(),
            "actions": actions,
            "action_valid": valid,
            "prompt": self.meta["tasks"][int(self.task[index])],
        }
        if self.bbox_targets is not None:
            sample["bbox_bins"] = self.bbox_targets[index].copy()
        return sample


def install_loader(root, bbox_targets=None):
    from model import SharpaObservation
    from openpi.models.model import Observation
    from openpi.training import data_loader

    def factory(_data_config, action_horizon, _model_config):
        return SharpaDataset(root, action_horizon, bbox_targets)

    class Loader(data_loader.DataLoaderImpl):
        def __init__(self, data_config, wrapped):
            import torch

            super().__init__(data_config, wrapped)
            previous = wrapped.torch_loader
            self._sampler = EpochSampler(
                len(previous.dataset), previous.batch_size, previous.generator.initial_seed()
            )
            # Reuse the native transforms, collation, workers and global batch.
            # Per-epoch seeds make the exact next batch recoverable from state.step.
            wrapped._data_loader = torch.utils.data.DataLoader(
                previous.dataset,
                batch_size=previous.batch_size,
                sampler=self._sampler,
                num_workers=previous.num_workers,
                multiprocessing_context=previous.multiprocessing_context,
                persistent_workers=previous.persistent_workers,
                collate_fn=previous.collate_fn,
                worker_init_fn=previous.worker_init_fn,
                drop_last=True,
                generator=previous.generator,
            )

        def seek(self, completed_steps):
            self._sampler.seek(completed_steps)

        def __iter__(self):
            for batch in self._data_loader:
                obs = Observation.from_dict(batch)
                yield (
                    SharpaObservation(**vars(obs), action_valid=batch["action_valid"], bbox_bins=batch.get("bbox_bins")),
                    batch["actions"],
                )

    data_loader.create_torch_dataset = factory
    data_loader.DataLoaderImpl = Loader
