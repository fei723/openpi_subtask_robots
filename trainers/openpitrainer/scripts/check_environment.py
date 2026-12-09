"""Check installed training packages without allocating a model or touching hardware."""

import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "sharpa_pi05"))
import jax
import model
import config
import train
from lerobot.common.datasets.video_utils import decode_video_frames

assert callable(config.build) and callable(decode_video_frames)
train.vendor_module()
print(
    json.dumps(
        {
            "openpi_source": __import__("openpi").__path__[0],
            "versions": {
                k: importlib.metadata.version(k)
                for k in ("jax", "flax", "orbax-checkpoint", "torch", "lerobot")
            },
            "devices": [str(d) for d in jax.devices()],
            "action_dim": model.SharpaConfig().action_dim,
            "trained_rtc_max_delay": model.SharpaConfig().train_time_rtc_max_delay,
        },
        indent=2,
    )
)
