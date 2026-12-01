"""Unified PI0.5-RTC v1.0 WebSocket policy server for Tianji + Sharpa (58-D joint_abs).

Auto-configures camera layout (full 3-RGB, right-crop WashCrop, dual right+leftcrop),
normalization, horizon, default prompt, and RTC mode (trained / guided / off) directly
from the checkpoint's ``training_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from infer import ensure_vendor_openpi_on_path, resolve_assets_root  # noqa: E402

ensure_vendor_openpi_on_path()

from action_postprocess import ACTION_DIM, JOINTS, Joint58Postprocessor, PostprocessConfig  # noqa: E402
from config import PI05_CONTRACT_VERSION, STATE_CLIP_RANGE  # noqa: E402
from visual_preprocessing import CAMERAS, camera_enabled, raw_cameras  # noqa: E402

SUPPORTED_RTC_MODES = ("trained", "guided", "off")
DEFAULT_WARMUP_SHAPE = (720, 1280, 3)


def _warmup_shapes(visual: dict, cameras: tuple[str, ...]) -> dict[str, tuple[int, int, int]]:
    crops = visual.get("camera_crops", {})
    sources = visual.get("camera_sources", {})
    shapes = {cam: DEFAULT_WARMUP_SHAPE for cam in cameras}
    for dst_cam, crop in crops.items():
        src_cam = sources.get(dst_cam, dst_cam)
        if src_cam in shapes and "source_shape" in crop:
            shapes[src_cam] = tuple(int(v) for v in crop["source_shape"])
    return shapes


class Pi05SharpaPolicy:
    """Contract-enforcing policy wrapper for all PI0.5-Sharpa joint58 checkpoints."""

    def __init__(
        self,
        policy,
        manifest: dict,
        *,
        rtc_mode: str = "trained",
        default_prompt: str | None = None,
        postprocess: PostprocessConfig | None = None,
        guidance_schedule: str = "exp",
        max_guidance_weight: float = 5.0,
        allow_mode_override: bool = False,
        profile: str = "tianji_sharpa_pi05_joint58_v1",
        checkpoint_id: str | None = None,
    ):
        if rtc_mode not in SUPPORTED_RTC_MODES:
            raise ValueError(f"Unsupported rtc_mode={rtc_mode!r}; expected one of {SUPPORTED_RTC_MODES}")
        model = manifest["model"]
        dataset = manifest.get("dataset", {})
        visual = dataset.get("visual_preprocessing", {}) or {}
        self.horizon = int(model["action_horizon"])
        self.action_dim = int(model["action_dim"])
        self.max_delay = int(model.get("train_time_rtc_max_delay", 0))
        if self.action_dim != ACTION_DIM or self.horizon < 1:
            raise ValueError(f"Expected 58-D joint policy, got horizon={self.horizon}, dim={self.action_dim}")
        if rtc_mode == "trained" and self.max_delay <= 0:
            raise ValueError("rtc_mode='trained' requires train_time_rtc_max_delay > 0 in checkpoint manifest")

        self.fps = float(dataset.get("fps", 30.0))
        self.normalization = manifest.get("normalization", "q01q99")
        self.state_clip_range = list(manifest.get("state_clip_range", list(STATE_CLIP_RANGE)))
        self.cameras = raw_cameras(visual)
        self.enabled_cameras = [cam for cam in CAMERAS if camera_enabled(visual, cam)]
        self.warmup_shapes = _warmup_shapes(visual, self.cameras)

        raw_tasks = dataset.get("tasks") or []
        supported_prompts = list(
            dict.fromkeys(str(t).strip() for t in raw_tasks if isinstance(t, str) and str(t).strip())
        )
        prompt = default_prompt if default_prompt is not None else (supported_prompts[0] if supported_prompts else "")
        self.prompt = prompt
        self.supported_prompts = supported_prompts
        self.rtc_mode = rtc_mode
        self.guidance_schedule = guidance_schedule
        self.max_guidance_weight = float(max_guidance_weight)
        self.allow_mode_override = bool(allow_mode_override)
        self.postprocessor = Joint58Postprocessor(postprocess or PostprocessConfig(control_hz=self.fps))
        self.policy = policy

        supported = ["guided", "off"]
        if self.max_delay > 0:
            supported = ["trained", *supported]

        self.metadata = {
            "contract_version": manifest.get("contract_version", PI05_CONTRACT_VERSION),
            "profile": profile,
            **({"checkpoint_id": checkpoint_id} if checkpoint_id else {}),
            "action_dim": self.action_dim,
            "action_horizon": self.horizon,
            "action_format": "joint_abs",
            "joint_units": "radians",
            "joint_order": [f"{name}:{width}" for name, width in JOINTS],
            "control_hz": int(round(self.fps)) if abs(self.fps - round(self.fps)) < 1e-6 else self.fps,
            "normalization": self.normalization,
            "state_clip_range": self.state_clip_range,
            "rgb_views": list(self.cameras),
            "model_camera_inputs": self.enabled_cameras,
            "default_prompt": self.prompt,
            "supported_prompts": self.supported_prompts,
            "visual_preprocessing": visual,
            "rtc_max_delay": self.max_delay,
            "rtc": {
                "mode": self.rtc_mode,
                "supported_modes": supported,
                "max_delay": self.max_delay,
                "control_hz": int(round(self.fps)) if abs(self.fps - round(self.fps)) < 1e-6 else self.fps,
                "method": "clean_prefix" if self.rtc_mode == "trained" else self.rtc_mode,
                "allow_mode_override": self.allow_mode_override,
            },
            "postprocess": self.postprocessor.config.to_dict(),
        }

    def _extract_prefix(self, observation: dict) -> tuple[np.ndarray, int]:
        raw_prefix = observation.get("action_prefix")
        if raw_prefix is None:
            raw_prefix = observation.get("rtc/action_prefix")
        raw_len = observation.get("prefix_length")
        if raw_len is None:
            raw_len = observation.get("rtc/inference_delay")
        if raw_prefix is None:
            if raw_len is not None and int(raw_len) > 0:
                raise ValueError("prefix_length > 0 requires action_prefix")
            return np.empty((0, self.action_dim), dtype=np.float32), 0
        prefix = np.asarray(raw_prefix, dtype=np.float32)
        if prefix.ndim != 2 or prefix.shape[1] != self.action_dim or not np.isfinite(prefix).all():
            raise ValueError(f"Expected finite 2-D (*, {self.action_dim}) action_prefix, got {prefix.shape}")
        if raw_len is None:
            prefix_len = len(prefix)
        else:
            prefix_len = int(raw_len)
        if prefix_len < 0 or prefix_len > len(prefix):
            raise ValueError(f"prefix_length={prefix_len} incompatible with prefix rows={len(prefix)}")
        return prefix[:prefix_len], prefix_len

    def infer(self, observation: dict) -> dict:
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f"Expected {self.action_dim} finite measured joint angles in radians")
        raw_images = observation.get("images")
        if not isinstance(raw_images, dict):
            raise ValueError("Observation must include an 'images' dict")
        images = {}
        for camera in self.cameras:
            if camera not in raw_images:
                raise ValueError(f"Missing required physical camera {camera!r}; expected {list(self.cameras)}")
            image = np.asarray(raw_images[camera])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{camera}: expected HWC uint8 RGB, got shape={image.shape} dtype={image.dtype}")
            images[camera] = image

        prompt = observation.get("prompt", self.prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty task prompt")

        requested_mode = observation.get("rtc_mode")
        if requested_mode is not None:
            if not self.allow_mode_override and requested_mode != self.rtc_mode:
                raise ValueError(
                    f"Per-request rtc_mode={requested_mode!r} rejected (server locked to {self.rtc_mode!r})"
                )
            if requested_mode not in SUPPORTED_RTC_MODES:
                raise ValueError(f"Unsupported rtc_mode={requested_mode!r}")
            mode = requested_mode
        else:
            mode = self.rtc_mode

        inputs = {"images": images, "state": state, "prompt": prompt}
        if "num_steps" in observation:
            req_steps = int(observation["num_steps"])
            if req_steps < 1:
                raise ValueError(f"num_steps must be >= 1, got {req_steps}")
            inputs["num_steps"] = req_steps
        if "noise" in observation:
            inputs["noise"] = np.asarray(observation["noise"], dtype=np.float32)

        committed_prefix = np.empty((0, self.action_dim), dtype=np.float32)
        prefix_len = 0

        if mode == "trained":
            committed_prefix, prefix_len = self._extract_prefix(observation)
            if prefix_len > self.max_delay:
                raise ValueError(f"Trained RTC prefix_length={prefix_len} exceeds max_delay={self.max_delay}")
            aligned = np.zeros((self.horizon, self.action_dim), dtype=np.float32)
            if prefix_len:
                aligned[:prefix_len] = committed_prefix
            inputs["action_prefix"] = aligned
            inputs["prefix_length"] = prefix_len
        elif mode == "guided":
            prev_chunk = observation.get("prev_action_chunk")
            if prev_chunk is not None:
                prev = np.asarray(prev_chunk, dtype=np.float32)
                if prev.ndim != 2 or prev.shape[1] != self.action_dim or not np.isfinite(prev).all():
                    raise ValueError(f"Expected finite 2-D (*, {self.action_dim}) prev_action_chunk")
                if len(prev) > self.horizon:
                    raise ValueError(f"prev_action_chunk length {len(prev)} > horizon {self.horizon}")
                aligned = np.zeros((self.horizon, self.action_dim), dtype=np.float32)
                aligned[: len(prev)] = prev
                start = int(
                    observation.get(
                        "prefix_attention_start",
                        observation.get("prefix_length", observation.get("rtc/inference_delay", 0)),
                    )
                )
                attn_horizon = int(observation.get("prefix_attention_horizon", len(prev)))
                inputs.update(
                    prev_action_chunk=aligned,
                    prefix_attention_start=start,
                    prefix_attention_horizon=attn_horizon,
                    prefix_attention_schedule=str(
                        observation.get("prefix_attention_schedule", self.guidance_schedule)
                    ),
                    max_guidance_weight=float(
                        observation.get("max_guidance_weight", self.max_guidance_weight)
                    ),
                    rtc_sample_mode="guidance",
                )
                prefix_len = min(start, len(prev))
                committed_prefix = prev[:prefix_len]
            else:
                committed_prefix, prefix_len = self._extract_prefix(observation)
                if prefix_len > 0:
                    aligned = np.zeros((self.horizon, self.action_dim), dtype=np.float32)
                    aligned[:prefix_len] = committed_prefix
                    inputs.update(
                        prev_action_chunk=aligned,
                        prefix_attention_start=prefix_len,
                        prefix_attention_horizon=int(observation.get("prefix_attention_horizon", prefix_len)),
                        prefix_attention_schedule=str(
                            observation.get("prefix_attention_schedule", self.guidance_schedule)
                        ),
                        max_guidance_weight=float(
                            observation.get("max_guidance_weight", self.max_guidance_weight)
                        ),
                        rtc_sample_mode="guidance",
                    )

        result = self.policy.infer(inputs)
        actions = self.postprocessor.validate_chunk(result["actions"], horizon=self.horizon)

        # For Trained RTC, verify the sampler respected the committed prefix within fp32
        # roundtrip tolerance, record raw drift for diagnostics/eval, then snap to exact targets.
        raw_prefix_err = 0.0
        if mode == "trained" and prefix_len > 0:
            raw_prefix_err = float(np.max(np.abs(actions[:prefix_len] - committed_prefix)))
            if raw_prefix_err > 1e-2:
                raise ValueError(
                    f"Trained RTC sampler drifted from committed prefix by {raw_prefix_err:.4e} rad"
                )
            actions[:prefix_len] = committed_prefix

        actions, telemetry = self.postprocessor.process_chunk(
            actions,
            anchor_state=state,
            prefix_length=prefix_len if mode == "trained" else 0,
            apply_blend=False,  # Server is stateless across clients; client owns cross-chunk blending.
        )
        return {
            "actions": actions,
            "rtc_mode": mode,
            "prefix_length": prefix_len if mode == "trained" else 0,
            "raw_prefix_max_abs_err_rad": raw_prefix_err,
            "postprocess_telemetry": telemetry,
            "policy_timing": result.get("policy_timing", {}),
        }


def create_policy(
    checkpoint: Path,
    *,
    rtc_mode: str = "trained",
    default_prompt: str | None = None,
    postprocess: PostprocessConfig | None = None,
    guidance_schedule: str = "exp",
    max_guidance_weight: float = 5.0,
    allow_mode_override: bool = False,
    num_steps: int = 10,
    assets_root: Path | None = None,
) -> Pi05SharpaPolicy:
    from infer import load_policy

    if int(num_steps) < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
    need_realtime = (rtc_mode == "guided") or allow_mode_override
    policy = load_policy(
        checkpoint,
        install_realtime=need_realtime,
        sample_kwargs={"num_steps": int(num_steps)},
        assets_root=assets_root,
    )
    run_name = checkpoint.parent.parent.name if checkpoint.parent.name == "checkpoints" else checkpoint.parent.name
    checkpoint_id = f"{run_name}:{checkpoint.name}"
    return Pi05SharpaPolicy(
        policy,
        manifest,
        rtc_mode=rtc_mode,
        default_prompt=default_prompt,
        postprocess=postprocess,
        guidance_schedule=guidance_schedule,
        max_guidance_weight=max_guidance_weight,
        allow_mode_override=allow_mode_override,
        checkpoint_id=checkpoint_id,
    )


def warmup_policy(policy: Pi05SharpaPolicy) -> dict:
    """Run zero-input warm-up pass(es) matching the checkpoint's physical camera & RTC contract."""
    images = {
        cam: np.zeros(shape, dtype=np.uint8)
        for cam, shape in policy.warmup_shapes.items()
    }
    obs = {
        "images": images,
        "state": np.zeros(policy.action_dim, dtype=np.float32),
        "prompt": policy.prompt or "warmup",
    }
    result = policy.infer(obs)
    if policy.rtc_mode == "guided" or policy.allow_mode_override:
        guided_obs = {
            **obs,
            "rtc_mode": "guided",
            "prev_action_chunk": np.zeros((policy.horizon, policy.action_dim), dtype=np.float32),
            "prefix_attention_start": min(4, policy.horizon - 1),
            "prefix_attention_horizon": min(12, policy.horizon),
        }
        policy.infer(guided_obs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--assets-root", type=Path, help="Directory containing big_vision/paligemma_tokenizer.model"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rtc-mode", choices=SUPPORTED_RTC_MODES, default="trained")
    parser.add_argument("--allow-mode-override", action="store_true")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--default-prompt", default=None)
    parser.add_argument("--guidance-schedule", choices=("exp", "linear", "ones", "zeros"), default="exp")
    parser.add_argument("--max-guidance-weight", type=float, default=5.0)
    parser.add_argument("--max-arm-speed-rad-s", type=float, default=None)
    parser.add_argument("--max-hand-speed-rad-s", type=float, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load checkpoint, execute warm-up, print server metadata JSON, and exit without binding a port",
    )
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    resolved_assets = resolve_assets_root(checkpoint, args.assets_root)
    os.environ["OPENPI_DATA_HOME"] = str(resolved_assets)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
    fps = float(manifest.get("dataset", {}).get("fps", 30.0))
    postprocess = PostprocessConfig(
        control_hz=fps,
        max_arm_speed_rad_s=args.max_arm_speed_rad_s,
        max_hand_speed_rad_s=args.max_hand_speed_rad_s,
    )
    policy = create_policy(
        checkpoint,
        rtc_mode=args.rtc_mode,
        default_prompt=args.default_prompt,
        postprocess=postprocess,
        guidance_schedule=args.guidance_schedule,
        max_guidance_weight=args.max_guidance_weight,
        allow_mode_override=args.allow_mode_override,
        num_steps=args.num_steps,
        assets_root=resolved_assets,
    )
    warmup_policy(policy)
    logging.info(
        "PI0.5-Sharpa v1.0 warm-up passed. checkpoint_id=%s assets_root=%s horizon=%d dim=%d cameras=%s rtc_mode=%s",
        policy.metadata.get("checkpoint_id"),
        resolved_assets,
        policy.horizon,
        policy.action_dim,
        list(policy.cameras),
        policy.rtc_mode,
    )
    if args.dry_run:
        print(json.dumps(policy.metadata, ensure_ascii=False, indent=2), flush=True)
        return
    logging.info("Serving WebSocket policy server on %s:%d", args.host, args.port)
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
