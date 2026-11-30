"""Generic RxMotion WebSocket client for PI0.5-Sharpa v1.0 (joint58, H=50, 2-RGB or 3-RGB)."""

from __future__ import annotations

from pathlib import Path
import os
import sys
import time

import numpy as np

from action_postprocess import (
    ACTION_DIM,
    ARM_SLICE_INDICES,
    JOINTS,
    Joint58Postprocessor,
    PostprocessConfig,
    concat_joint58,
    split_joint58,
)

VALID_CAMERAS = ("head_color", "left_wrist_color", "right_wrist_color")


class Pi05Joint58Client:
    """Metadata-driven RxMotion client for full 3-RGB and cropped 2-RGB PI0.5 checkpoints."""

    def __init__(self, config: dict, mode: str):
        if mode != "joint":
            raise ValueError("PI0.5-Sharpa v1.0 requires joint command mode")
        cameras = config.get("cameras", {})
        if not isinstance(cameras, dict) or not cameras or not set(cameras) <= set(VALID_CAMERAS):
            raise ValueError(f"Client cameras must be a nonempty subset of {VALID_CAMERAS}")
        self.cameras = cameras
        self.camera_order = tuple(cam for cam in VALID_CAMERAS if cam in cameras)
        self.required_keys = [*(name for name, _ in JOINTS), *self.camera_order]
        self.postprocess_config = PostprocessConfig.from_dict(config.get("postprocess"))
        self.postprocessor = Joint58Postprocessor(self.postprocess_config)
        self.execute_steps = max(1, int(config.get("execute_steps", os.environ.get("PI05_EXECUTE_STEPS", "8"))))
        self.stale_timeout_s = float(config.get("stale_timeout_s", 2.0))
        self.max_state_divergence_rad = float(config.get("max_state_divergence_rad", 0.5))
        self._last_infer_mono: float | None = None
        self.server_metadata: dict = {}
        self.horizon = 50
        self.max_delay = 10

    def reset(self) -> None:
        self.postprocessor.reset()
        self._last_infer_mono = None

    def record_published(self, action: np.ndarray | dict[str, np.ndarray]) -> None:
        vec = concat_joint58(action) if isinstance(action, dict) else np.asarray(action, dtype=np.float32)
        self.postprocessor.record_published(vec)
        self._last_infer_mono = time.monotonic()

    def validate_metadata(self, metadata: dict, fps: float) -> None:
        expected_order = [f"{name}:{width}" for name, width in JOINTS]
        expected = {
            "action_format": "joint_abs",
            "action_dim": ACTION_DIM,
            "joint_units": "radians",
            "joint_order": expected_order,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"Server metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")
        control_hz = float(metadata.get("control_hz", -1))
        if abs(control_hz - float(fps)) > 1e-6:
            raise ValueError(f"Server control_hz={control_hz} != client fps={fps}")
        server_views = list(metadata.get("rgb_views", []))
        if set(server_views) != set(self.cameras):
            raise ValueError(
                f"Server rgb_views={server_views} does not match client cameras={list(self.camera_order)}"
            )
        horizon = int(metadata.get("action_horizon", 0))
        if horizon < 1:
            raise ValueError(f"Invalid server action_horizon={horizon}")
        self.horizon = horizon
        self.max_delay = int(metadata.get("rtc_max_delay", metadata.get("rtc", {}).get("max_delay", 0)))
        self.server_metadata = dict(metadata)

    def build_observation(self, snapshot: dict, task: str) -> tuple[dict, np.ndarray, int]:
        state = concat_joint58(snapshot)
        observation = {
            "images": {camera: snapshot[camera] for camera in self.camera_order},
            "state": state,
            "prompt": task,
        }
        prefix_len = 0
        if "rtc/action_prefix" in snapshot:
            prefix = np.asarray(snapshot["rtc/action_prefix"], dtype=np.float32)
            prefix_len = int(snapshot.get("rtc/inference_delay", len(prefix)))
            observation["action_prefix"] = prefix
            observation["prefix_length"] = prefix_len
        elif "action_prefix" in snapshot:
            prefix = np.asarray(snapshot["action_prefix"], dtype=np.float32)
            prefix_len = int(snapshot.get("prefix_length", len(prefix)))
            observation["action_prefix"] = prefix
            observation["prefix_length"] = prefix_len
        elif "prev_action_chunk" in snapshot:
            observation["prev_action_chunk"] = np.asarray(snapshot["prev_action_chunk"], dtype=np.float32)
            for key in (
                "prefix_attention_start",
                "prefix_attention_horizon",
                "prefix_attention_schedule",
                "max_guidance_weight",
            ):
                if key in snapshot:
                    observation[key] = snapshot[key]
            prefix_len = int(snapshot.get("prefix_attention_start", 0))
        return observation, state, prefix_len

    def infer(self, transport, snapshot: dict, task: str) -> list[dict[str, np.ndarray]]:
        observation, state, outgoing_prefix_len = self.build_observation(snapshot, task)
        response = transport.infer(observation)
        raw_actions = self.postprocessor.validate_chunk(response["actions"], horizon=self.horizon)
        # Only exempt committed rows actually honored by a Trained-RTC server; never exempt
        # uncommitted predictions returned in 'off' or soft 'guided' modes.
        resp_mode = response.get("rtc_mode")
        if resp_mode is not None:
            effective_prefix_len = (
                min(outgoing_prefix_len, max(0, int(response.get("prefix_length", 0))))
                if resp_mode == "trained"
                else 0
            )
        else:
            effective_prefix_len = min(outgoing_prefix_len, max(0, int(response.get("prefix_length", outgoing_prefix_len))))

        now = time.monotonic()
        if effective_prefix_len == 0 and self.postprocessor.last_action is not None:
            stale = self._last_infer_mono is not None and (now - self._last_infer_mono) > self.stale_timeout_s
            diverged = (
                float(np.max(np.abs(state[ARM_SLICE_INDICES] - self.postprocessor.last_action[ARM_SLICE_INDICES])))
                > self.max_state_divergence_rad
            )
            if stale or diverged:
                self.postprocessor.reset()

        processed, _ = self.postprocessor.process_chunk(
            raw_actions,
            anchor_state=state,
            prefix_length=effective_prefix_len,
            apply_blend=(effective_prefix_len == 0),
        )
        if effective_prefix_len == 0:
            last_idx = min(self.execute_steps, len(processed)) - 1
            self.postprocessor.record_published(processed[last_idx])
            self._last_infer_mono = now
        return [split_joint58(row) for row in processed]


def main():
    from RxTianjiSharpa.inference import client_node, clients

    plugin = "pi05_joint58"
    sys.modules[f"{clients.__package__}.{plugin}"] = sys.modules[__name__]
    clients.CLIENTS[plugin] = (plugin, "Pi05Joint58Client")
    default_config = Path(__file__).with_name("pi05_rxmotion_3rgb.json")
    argv = list(sys.argv[1:])
    for i, token in enumerate(argv):
        if token == "--execute-steps" and i + 1 < len(argv):
            os.environ["PI05_EXECUTE_STEPS"] = argv[i + 1]
        elif token.startswith("--execute-steps="):
            os.environ["PI05_EXECUTE_STEPS"] = token.split("=", 1)[1]
    if "--config" not in argv:
        argv = ["--config", str(default_config), *argv]
    if "--port" not in argv:
        argv = ["--port", "8000", *argv]
    sys.argv[1:] = [*argv, "--algorithm", plugin, "--mode", "joint"]
    client_node.main()


if __name__ == "__main__":
    main()
