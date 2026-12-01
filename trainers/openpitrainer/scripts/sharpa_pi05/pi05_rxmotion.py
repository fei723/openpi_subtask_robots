"""Generic RxMotion WebSocket client for PI0.5-Sharpa v1.0 (joint58, H=50, 2-RGB or 3-RGB)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from action_postprocess import (  # noqa: E402
    ACTION_DIM,
    ARM_SLICE_INDICES,
    JOINTS,
    Joint58Postprocessor,
    PostprocessConfig,
    concat_joint58,
    split_joint58,
)

VALID_CAMERAS = ("head_color", "left_wrist_color", "right_wrist_color")


def resolve_client_config_for_metadata(
    metadata: dict,
    *,
    explicit_config_path: Path | None = None,
    base_dir: Path | None = None,
    max_arm_speed_rad_s: float | None = None,
    max_hand_speed_rad_s: float | None = None,
) -> tuple[dict, str]:
    """Build a client config matching server rgb_views when --config is omitted, or load explicit JSON."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
    if explicit_config_path is not None:
        cfg_path = Path(explicit_config_path).expanduser().resolve()
        config = json.loads(cfg_path.read_text())
        source_desc = str(cfg_path)
    else:
        server_views = list(metadata.get("rgb_views", []))
        if not server_views or not set(server_views) <= set(VALID_CAMERAS):
            raise ValueError(
                f"Cannot auto-configure cameras from server rgb_views={server_views!r}; "
                f"expected a nonempty subset of {list(VALID_CAMERAS)}"
            )
        template_name = (
            "pi05_washcrop_rxmotion.json"
            if set(server_views) == {"head_color", "right_wrist_color"}
            else "pi05_rxmotion_3rgb.json"
        )
        template = json.loads((root / "pi05_rxmotion_3rgb.json").read_text())
        specific_path = root / template_name
        if specific_path.is_file():
            specific = json.loads(specific_path.read_text())
            postprocess = dict(specific.get("postprocess", template.get("postprocess", {})))
        else:
            postprocess = dict(template.get("postprocess", {}))
        all_cameras = template["cameras"]
        config = {
            "cameras": {cam: dict(all_cameras[cam]) for cam in VALID_CAMERAS if cam in server_views},
            "postprocess": postprocess,
        }
        source_desc = f"auto({','.join(config['cameras'])})"

    postprocess = dict(config.get("postprocess") or {})
    if max_arm_speed_rad_s is not None:
        postprocess["max_arm_speed_rad_s"] = float(max_arm_speed_rad_s)
    if max_hand_speed_rad_s is not None:
        postprocess["max_hand_speed_rad_s"] = float(max_hand_speed_rad_s)
    if postprocess:
        config["postprocess"] = postprocess
    return config, source_desc


def resolve_task_prompt(metadata: dict, requested_task: str | None) -> tuple[str, str | None]:
    """Resolve the active prompt from CLI or server default_prompt and warn on unknown prompt text."""
    task = (requested_task or "").strip()
    if not task:
        default_prompt = str(metadata.get("default_prompt", "") or "").strip()
        if not default_prompt:
            raise ValueError("Server metadata did not advertise a default_prompt; pass --task explicitly")
        return default_prompt, None
    supported = [
        str(p).strip()
        for p in (metadata.get("supported_prompts") or [])
        if isinstance(p, str) and str(p).strip()
    ]
    if not supported:
        default_prompt = str(metadata.get("default_prompt", "") or "").strip()
        if default_prompt:
            supported = [default_prompt]
    if supported and task not in supported:
        return (
            task,
            f"Requested --task {task!r} is not in server supported_prompts={supported!r}; "
            "double-check punctuation/wording before real-robot execution.",
        )
    return task, None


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
        self.expected_checkpoint_id = (
            config.get("checkpoint_id") or os.environ.get("PI05_EXPECTED_CHECKPOINT_ID") or None
        )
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
        if self.expected_checkpoint_id:
            actual_ckpt = metadata.get("checkpoint_id")
            if actual_ckpt != self.expected_checkpoint_id:
                raise ValueError(
                    f"Server checkpoint_id={actual_ckpt!r} != expected {self.expected_checkpoint_id!r}"
                )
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


def _extract_flag(argv: list[str], flag: str, *, consume: bool = False) -> str | None:
    value = None
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            value = argv[i + 1]
            if not consume:
                out.extend([tok, argv[i + 1]])
            i += 2
            continue
        if tok.startswith(flag + "="):
            value = tok.split("=", 1)[1]
            if not consume:
                out.append(tok)
            i += 1
            continue
        out.append(tok)
        i += 1
    if consume:
        argv[:] = out
    return value


def main():
    argv = list(sys.argv[1:])
    help_requested = any(tok in ("-h", "--help") for tok in argv)
    try:
        from RxTianjiSharpa.inference import client_node, clients
        from RxTianjiSharpa.inference.transport import WebsocketTransport
    except ModuleNotFoundError:
        if help_requested:
            print(
                "usage: pi05_rxmotion.py [--host HOST] [--port PORT] [--config CONFIG] [--task TASK]\n"
                "                        [--expected-checkpoint-id ID] [--max-arm-speed-rad-s RAD_S]\n"
                "                        [--max-hand-speed-rad-s RAD_S] [--execute] [--execute-steps N]\n\n"
                "Serial RxMotion fallback wrapper for PI0.5-Sharpa (joint58). Requires RxTianjiSharpa on the robot host."
            )
            return
        raise

    plugin = "pi05_joint58"
    sys.modules[f"{clients.__package__}.{plugin}"] = sys.modules[__name__]
    clients.CLIENTS[plugin] = (plugin, "Pi05Joint58Client")

    exec_steps = _extract_flag(argv, "--execute-steps", consume=False)
    if exec_steps is not None:
        os.environ["PI05_EXECUTE_STEPS"] = exec_steps
    expected_ckpt = _extract_flag(argv, "--expected-checkpoint-id", consume=True)
    if expected_ckpt is not None:
        os.environ["PI05_EXPECTED_CHECKPOINT_ID"] = expected_ckpt
    max_arm_raw = _extract_flag(argv, "--max-arm-speed-rad-s", consume=True)
    max_hand_raw = _extract_flag(argv, "--max-hand-speed-rad-s", consume=True)
    max_arm = float(max_arm_raw) if max_arm_raw is not None else None
    max_hand = float(max_hand_raw) if max_hand_raw is not None else None

    explicit_config = _extract_flag(argv, "--config", consume=False)
    requested_task = _extract_flag(argv, "--task", consume=False)
    host = _extract_flag(argv, "--host", consume=False) or "localhost"
    port_raw = _extract_flag(argv, "--port", consume=False)
    port = int(port_raw) if port_raw is not None else 8000
    timeout_raw = _extract_flag(argv, "--timeout", consume=False)
    timeout = float(timeout_raw) if timeout_raw is not None else 10.0

    temp_config_path: Path | None = None
    if not help_requested and (
        explicit_config is None or requested_task is None or max_arm is not None or max_hand is not None
    ):
        probe = WebsocketTransport(host, port, timeout)
        try:
            meta = dict(probe.metadata)
        finally:
            probe.close()
        resolved_task, prompt_warn = resolve_task_prompt(meta, requested_task)
        if prompt_warn:
            print(f"WARNING: {prompt_warn}", file=sys.stderr, flush=True)
        if requested_task is None:
            argv = ["--task", resolved_task, *argv]
            print(f"Auto-selected default prompt from server: {resolved_task!r}", flush=True)
        if explicit_config is None or max_arm is not None or max_hand is not None:
            cfg_dict, cfg_desc = resolve_client_config_for_metadata(
                meta,
                explicit_config_path=Path(explicit_config) if explicit_config else None,
                max_arm_speed_rad_s=max_arm,
                max_hand_speed_rad_s=max_hand,
            )
            _extract_flag(argv, "--config", consume=True)
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", prefix="pi05_rxmotion_", delete=False) as f:
                json.dump(cfg_dict, f, indent=2)
                temp_config_path = Path(f.name)
            argv = ["--config", str(temp_config_path), *argv]
            print(f"Configured serial client cameras/postprocess: {cfg_desc}", flush=True)

    if not help_requested and port_raw is None:
        argv = ["--port", "8000", *argv]
    sys.argv[1:] = [*argv, "--algorithm", plugin, "--mode", "joint"] if not help_requested else argv
    try:
        client_node.main()
    finally:
        if temp_config_path is not None:
            temp_config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
