"""Offline Tianji + Sharpa checkpoint inference; never connects to hardware."""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
from config import build
from dataset import SharpaDataset
from model import SharpaConfig
from openpi.policies.policy_config import create_trained_policy


def load_policy(checkpoint, *, install_realtime=False, sample_kwargs=None):
    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
    if install_realtime:
        from openpi.models.pi0_realtime import install_realtime_patch

        install_realtime_patch()
    config = build(manifest["settings"], checkpoint=checkpoint)
    config = dataclasses.replace(config, model=SharpaConfig(**manifest["model"]))
    return create_trained_policy(config, checkpoint, sample_kwargs=sample_kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    sample = SharpaDataset(args.dataset)[args.index]
    policy = load_policy(args.checkpoint)
    result = policy.infer({k: sample[k] for k in ("images", "state", "prompt")})
    actions = np.asarray(result["actions"])
    if actions.shape != (50, 58) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid output shape/values: {actions.shape}")
    print(
        json.dumps(
            {
                "status": "INFERENCE_OK",
                "shape": list(actions.shape),
                "absolute_joint_action_first": actions[0].tolist(),
            }
        )
    )
