"""Run the existing RxMotion WebSocket client node with the WashCrop joint profile."""

from pathlib import Path
import sys

import numpy as np

CAMERAS = ("head_color", "right_wrist_color")
JOINTS = (("left_arm", 7), ("left_hand", 22), ("right_arm", 7), ("right_hand", 22))


class Pi05WashCropClient:
    def __init__(self, config, mode):
        if mode != "joint":
            raise ValueError("WashCrop requires joint command mode")
        self.cameras = config["cameras"]
        if set(self.cameras) != set(CAMERAS):
            raise ValueError("WashCrop uses head and right-wrist RGB")
        self.required_keys = [*(name for name, _ in JOINTS), *CAMERAS]

    def validate_metadata(self, metadata, fps):
        expected = {
            "profile": "tianji_sharpa_pi05_washcrop_joint58",
            "action_format": "joint_abs",
            "action_horizon": 50,
            "action_dim": 58,
            "joint_units": "radians",
            "control_hz": 30,
            "joint_order": [f"{key}:{width}" for key, width in JOINTS],
            "rgb_views": list(CAMERAS),
        }
        if fps != 30 or any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Server metadata does not match the WashCrop joint protocol")

    def infer(self, transport, snapshot, task):
        state = [np.asarray(snapshot[name], dtype=np.float32) for name, _ in JOINTS]
        if any(
            x.shape != (width,) or not np.isfinite(x).all()
            for x, (_, width) in zip(state, JOINTS, strict=True)
        ):
            raise ValueError("Invalid robot joint feedback")
        observation = {
            "images": {camera: snapshot[camera] for camera in CAMERAS},
            "state": np.concatenate(state),
            "prompt": task,
        }
        actions = np.asarray(transport.infer(observation)["actions"], dtype=np.float32)
        if actions.shape != (50, 58) or not np.isfinite(actions).all():
            raise ValueError("Expected 50 finite absolute joint commands of width 58")
        return [
            dict(zip((key for key, _ in JOINTS), np.split(row, [7, 29, 36]), strict=True))
            for row in actions
        ]


def main():
    from RxTianjiSharpa.inference import client_node, clients

    plugin = "pi05_washcrop"
    sys.modules[f"{clients.__package__}.{plugin}"] = sys.modules[__name__]
    clients.CLIENTS[plugin] = (plugin, "Pi05WashCropClient")
    config = Path(__file__).with_name("pi05_washcrop_rxmotion.json")
    sys.argv[1:] = [
        "--port",
        "8000",
        "--config",
        str(config),
        "--task",
        "Attach a pipette tip with the right hand",
        *sys.argv[1:],
        "--algorithm",
        plugin,
        "--mode",
        "joint",
    ]
    client_node.main()


if __name__ == "__main__":
    main()
