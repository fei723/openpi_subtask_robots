"""Serve the trained native-MCAP, head-only Tianji/Sharpa policy."""

import argparse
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
    from openpi.policies.policy_config import create_trained_policy  # noqa: PLC0415 -- set cache root first
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer  # noqa: PLC0415
    from openpi.training.config import get_config  # noqa: PLC0415

    policy = create_trained_policy(get_config("pi05_tianji_sharpa_mcap"), args.checkpoint_dir)
    state = np.zeros(62, dtype=np.float32)
    state[3:9] = state[34:40] = [1, 0, 0, 0, 1, 0]
    # Compile JAX before accepting live observations; the first call takes seconds.
    output = policy.infer(
        {
            "observation/state": state,
            "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
            "prompt": "Press the button.",
        }
    )
    if output["actions"].shape != (50, 62) or not np.isfinite(output["actions"]).all():
        raise ValueError("Native-profile warm-up failed")
    logging.info("Native Tianji warm-up passed: (50,62) absolute actions")
    metadata = {**policy.metadata, "action_horizon": 50, "control_hz": 30, "head_only": True}
    WebsocketPolicyServer(policy, args.host, args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
