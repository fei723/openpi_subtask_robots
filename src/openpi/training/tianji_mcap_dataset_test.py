from pathlib import Path
import tempfile
import unittest

import numpy as np

from openpi.policies.tianji_sharpa_policy import TianjiSharpaInputs
from openpi.shared.tianji_mcap_test import write_episode
from openpi.shared.tianji_mcap_test import write_manifest
from openpi.training.tianji_mcap_dataset import TianjiMcapDataset


class NativeOpenPiTest(unittest.TestCase):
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
