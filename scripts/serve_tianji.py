"""Serve Tianji/Sharpa policies using their saved label and RGB input profile."""

# Configure the runtime cache before importing model code.
# ruff: noqa: PLC0415

import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    os.environ.setdefault("OPENPI_DATA_HOME", str(Path(args.checkpoint_dir).resolve().parent))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training.config import get_config

    teleop_targets = (Path(args.checkpoint_dir) / "assets/tianji_sharpa_lerobot").is_dir()
    config = get_config("pi05_tianji_sharpa_lerobot" if teleop_targets else "pi05_tianji_sharpa_mcap")
    saved_profile = Path(args.checkpoint_dir) / "assets/policy_profile.json"
    if saved_profile.exists():
        saved = json.loads(saved_profile.read_text())
        config = dataclasses.replace(
            get_config(saved["config_name"]),
            model=Pi0Config(**saved["model"]),
            policy_metadata=saved["policy_metadata"],
        )
    asset_id = "tianji_sharpa_lerobot" if teleop_targets else "tianji_sharpa_mcap"
    profile_path = Path(args.checkpoint_dir) / "assets" / asset_id / "input_profile.json"
    if teleop_targets and not profile_path.is_file():
        raise ValueError("LeRobot checkpoint is missing its input profile")
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
    rgb_views = tuple(profile.get("rgb_views", ("head",)))
    metadata = dict(config.policy_metadata)
    if teleop_targets:
        label_profile = Path(args.checkpoint_dir) / "assets" / asset_id / "lerobot_profile.json"
        schema = json.loads(label_profile.read_text())["data_schema_id"]
        if schema not in {"tianji_sharpa_lerobot_teleop_v1", "tianji_sharpa_lerobot_wrist_v1"}:
            raise ValueError(f"Unknown LeRobot action schema: {schema}")
        target = "wrist" if schema == "tianji_sharpa_lerobot_wrist_v1" else "arm"
        metadata.update(
            data_schema_id=schema,
            action_semantics=f"absolute_world_teleop_{target}_pose_absolute_teleop_hand_joints",
            end_effectors=[f"teleop_left_{target}", f"teleop_right_{target}"],
        )
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, rgb_views=rgb_views),
        policy_metadata={**metadata, "rgb_views": list(rgb_views)},
    )
    policy = create_trained_policy(config, args.checkpoint_dir)
    state = np.zeros(62, dtype=np.float32)
    state[3:9] = state[34:40] = [1, 0, 0, 0, 1, 0]
    # Compile JAX before accepting live observations; the first call takes seconds.
    observation = {"observation/state": state, "prompt": "Press the button."}
    for view in rgb_views:
        key = "observation/image" if view == "head" else f"observation/{view}_image"
        observation[key] = np.zeros((224, 224, 3), dtype=np.uint8)
    output = policy.infer(observation)
    horizon = config.model.action_horizon
    if output["actions"].shape != (horizon, 62) or not np.isfinite(output["actions"]).all():
        raise ValueError("Native-profile warm-up failed")
    logging.info("Native Tianji warm-up passed: (%d,62) absolute actions", horizon)
    metadata = {**policy.metadata, "action_horizon": horizon, "control_hz": 30, "head_only": rgb_views == ("head",)}
    WebsocketPolicyServer(policy, args.host, args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
