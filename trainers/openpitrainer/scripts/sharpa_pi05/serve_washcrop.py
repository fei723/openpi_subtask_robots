"""Serve the WashCrop PI0.5 joint policy using the OpenPI WebSocket protocol."""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from visual_preprocessing import raw_cameras

PROMPT = "Attach a pipette tip with the right hand"
CAMERAS = ("head_color", "right_wrist_color")


class WashCropPolicy:
    def __init__(self, policy, manifest):
        model = manifest["model"]
        visual = manifest["dataset"]["visual_preprocessing"]
        enabled = {key for key, value in visual["camera_masks"].items() if value}
        remapped = visual.get("camera_sources", {}) == {"left_wrist_color": "right_wrist_color"}
        crop_slot = "left_wrist_color" if remapped else "right_wrist_color"
        crop = visual["camera_crops"][crop_slot]
        expected = (
            {"head_color", "left_wrist_color", "right_wrist_color"} if remapped else set(CAMERAS)
        )
        self.cameras = raw_cameras(visual)
        if enabled != expected or self.cameras != CAMERAS or crop["xywh"] != [0, 160, 500, 500]:
            raise ValueError("Expected a right-source 500px crop and head/right physical cameras")
        self.prompt = (manifest["dataset"].get("tasks") or [PROMPT])[0]
        self.horizon = model["action_horizon"]
        self.action_dim = model["action_dim"]
        self.max_delay = model["train_time_rtc_max_delay"]
        if (self.horizon, self.action_dim, self.max_delay) != (50, 58, 10):
            raise ValueError("Expected a 50-step, 58-joint WashCrop RTC checkpoint")
        self.raw_right_shape = tuple(crop["source_shape"])
        if self.raw_right_shape != (720, 1280, 3) or manifest["dataset"]["fps"] != 30:
            raise ValueError("Expected 720p RGB and 30 Hz joint targets")
        self.policy = policy
        self.metadata = {
            "profile": "tianji_sharpa_pi05_washcrop_joint58",
            "action_dim": 58,
            "action_horizon": 50,
            "action_format": "joint_abs",
            "joint_units": "radians",
            "joint_order": ["left_arm:7", "left_hand:22", "right_arm:7", "right_hand:22"],
            "control_hz": 30,
            "rgb_views": list(self.cameras),
            "model_camera_inputs": sorted(enabled),
            "default_prompt": self.prompt,
            "visual_preprocessing": visual,
            "rtc_max_delay": self.max_delay,
        }

    def infer(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError("Expected 58 finite measured joint angles in radians")
        images = {camera: np.asarray(observation["images"][camera]) for camera in self.cameras}
        for camera, image in images.items():
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{camera}: expected HWC uint8 RGB")
        prompt = observation.get("prompt", self.prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty task prompt")
        raw_prefix = observation.get("action_prefix")
        if raw_prefix is None:
            raw_prefix = observation.get("rtc/action_prefix")
        raw_len = observation.get("prefix_length")
        if raw_len is None:
            raw_len = observation.get("rtc/inference_delay")
        if raw_prefix is None:
            if raw_len is not None and int(raw_len) > 0:
                raise ValueError("prefix_length > 0 requires action_prefix")
            prefix = np.empty((0, self.action_dim), dtype=np.float32)
            prefix_len = 0
        else:
            prefix = np.asarray(raw_prefix, dtype=np.float32)
            if prefix.ndim != 2 or prefix.shape[1] != self.action_dim or not np.isfinite(prefix).all():
                raise ValueError(f"Expected finite 2-D (*, {self.action_dim}) RTC prefix rows")
            prefix_len = len(prefix) if raw_len is None else int(raw_len)
            if prefix_len < 0 or prefix_len > len(prefix) or prefix_len > self.max_delay:
                raise ValueError(f"Expected prefix_length in [0, min({len(prefix)}, {self.max_delay})], got {prefix_len}")
            prefix = prefix[:prefix_len]
        aligned = np.zeros((self.horizon, self.action_dim), dtype=np.float32)
        if prefix_len:
            aligned[:prefix_len] = prefix
        inputs = {
            "images": images,
            "state": state,
            "prompt": prompt,
            "action_prefix": aligned,
            "prefix_length": prefix_len,
        }
        result = self.policy.infer(inputs)
        actions = np.asarray(result["actions"])
        if actions.shape != aligned.shape or not np.isfinite(actions).all():
            raise ValueError("Checkpoint returned invalid joint targets")
        return {"actions": actions, "policy_timing": result.get("policy_timing", {})}


def create_policy(checkpoint):
    from infer import load_policy

    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
    return WashCropPolicy(load_policy(checkpoint), manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--assets-root", type=Path, help="Directory containing big_vision/paligemma_tokenizer.model"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    os.environ.setdefault("OPENPI_DATA_HOME", str((args.assets_root or checkpoint).resolve()))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    policy = create_policy(checkpoint)
    blank = np.zeros(policy.raw_right_shape, dtype=np.uint8)
    policy.infer(
        {"images": dict.fromkeys(policy.cameras, blank), "state": np.zeros(58, np.float32)}
    )
    logging.info("WashCrop warm-up passed. Serving 50 steps of 58 absolute joint targets.")
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
