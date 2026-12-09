import dataclasses
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest

from openpi.policies.tianji_sharpa_policy import TianjiSharpaInputs
from openpi.shared.tianji_mcap_test import write_episode
from openpi.shared.tianji_mcap_test import write_manifest
from openpi.training.tianji_mcap_dataset import TianjiMcapDataset
from openpi.training.config import get_config
from openpi.training.data_loader import create_torch_dataset


class NativeOpenPiTest(unittest.TestCase):
    def test_three_views_reach_model_masks_and_stale_wrists_exclude_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_episode(root / "train.mcap", frames=12, wrists=True, wrist_missing_frames=(3, 4, 5, 6))
            manifest = write_manifest(root, [{"path": "train.mcap", "task": "press", "split": "train"}])
            base = get_config("pi05_tianji_sharpa_mcap")
            factory = dataclasses.replace(
                base.data, manifest_path=str(manifest), rgb_views=("head", "left_wrist", "right_wrist")
            )
            data_config = factory.create(root / "assets", base.model)
            baseline = TianjiMcapDataset(manifest, 3)
            dataset = create_torch_dataset(data_config, 3, base.model)
            assert (0, 6) in baseline.samples and (0, 6) not in dataset.samples
            sample = dataset[0]
            transformed = data_config.data_transforms.inputs[0](sample)
            assert all(transformed["image_mask"].values())
            for key, value in (("base_0_rgb", 127), ("left_wrist_0_rgb", 32), ("right_wrist_0_rgb", 224)):
                np.testing.assert_allclose(transformed["image"][key], value, atol=1)
            np.testing.assert_array_equal(sample["actions"], baseline[0]["actions"])

    def test_missing_requested_wrist_images_fail_instead_of_using_masked_placeholders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_episode(root / "train.mcap")
            manifest = write_manifest(root, [{"path": "train.mcap", "task": "press", "split": "train"}])
            with pytest.raises(ValueError, match="Missing requested RGB"):
                TianjiMcapDataset(manifest, 3, rgb_views=("head", "left_wrist", "right_wrist"))

    def test_failed_targets_break_windows_and_validation_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_episode(root / "train.mcap", failed_frame=4)
            write_episode(root / "validation.mcap", offset=10_000_000_000)
            manifest = write_manifest(
                root,
                [
                    {"path": "train.mcap", "task": "train", "split": "train"},
                    {"path": "validation.mcap", "task": "validation", "split": "validation"},
                ],
            )
            dataset = TianjiMcapDataset(manifest, 3)
            assert dataset.samples == [(0, 0), (0, 1), (0, 5), (0, 6)]
            sample = dataset[2]
            np.testing.assert_allclose(sample["observation/state"][0], 0.05)
            transformed = TianjiSharpaInputs(head_only=True)(sample)
            assert transformed["actions"].shape == (3, 62)
            assert transformed["prompt"] == "train"
            assert not transformed["image_mask"]["left_wrist_0_rgb"]
            assert not transformed["image_mask"]["right_wrist_0_rgb"]
            np.testing.assert_allclose(transformed["actions"][0, :3], [0.1, 0, 0], atol=1e-7)
