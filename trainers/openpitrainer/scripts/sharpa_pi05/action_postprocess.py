"""Safety post-processing and RTC queue utilities for 58-D Tianji + Sharpa joint targets.

Pure NumPy module (no JAX/ROS dependency) so both the policy server and the robot
client/evaluator execute the exact same validation, rate limiting, and prefix rules.
"""

from __future__ import annotations

from collections import deque
import dataclasses
import math

import numpy as np

JOINTS = (
    ("left_arm", 7),
    ("left_hand", 22),
    ("right_arm", 7),
    ("right_hand", 22),
)
ACTION_DIM = sum(width for _, width in JOINTS)
SPLIT_INDICES = (7, 29, 36)
ARM_SLICE_INDICES = np.r_[0:7, 29:36]
HAND_SLICE_INDICES = np.r_[7:29, 36:58]


def split_joint58(row: np.ndarray) -> dict[str, np.ndarray]:
    """Split a 58-D absolute joint vector into left/right arm and hand arrays."""
    vec = np.asarray(row, dtype=np.float32)
    if vec.shape != (ACTION_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Expected finite ({ACTION_DIM},) joint vector, got shape={vec.shape}")
    parts = np.split(vec, SPLIT_INDICES)
    return {name: part.copy() for (name, _), part in zip(JOINTS, parts, strict=True)}


def concat_joint58(frame: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate a dict of left/right arm and hand arrays into a 58-D float32 vector."""
    parts = []
    for name, width in JOINTS:
        arr = np.asarray(frame[name], dtype=np.float32)
        if arr.shape != (width,) or not np.isfinite(arr).all():
            raise ValueError(f"{name}: expected finite ({width},) joint array, got {arr.shape}")
        parts.append(arr)
    return np.concatenate(parts, axis=0)


@dataclasses.dataclass(frozen=True)
class PostprocessConfig:
    """Configurable safety bounds and chunk-boundary smoothing for joint58 chunks.

    When async Trained RTC is active (prefix_length > 0), committed prefix frames
    ``actions[:prefix_length]`` are NEVER modified; optional limits and rate clamps
    apply strictly to the newly predicted continuation ``actions[prefix_length:]``.
    """

    control_hz: float = 30.0
    max_arm_speed_rad_s: float | None = None
    max_hand_speed_rad_s: float | None = None
    blend_duration_s: float = 0.0
    joint_min: tuple[float, ...] | None = None
    joint_max: tuple[float, ...] | None = None
    max_initial_jump_arm_rad: float | None = None
    reject_large_jump: bool = False

    def __post_init__(self):
        if not math.isfinite(self.control_hz) or self.control_hz <= 0:
            raise ValueError(f"control_hz must be positive finite, got {self.control_hz}")
        for field_name in ("max_arm_speed_rad_s", "max_hand_speed_rad_s", "max_initial_jump_arm_rad"):
            val = getattr(self, field_name)
            if val is not None and (not math.isfinite(val) or val <= 0):
                raise ValueError(f"{field_name} must be positive finite or None, got {val}")
        if not math.isfinite(self.blend_duration_s) or self.blend_duration_s < 0:
            raise ValueError(f"blend_duration_s must be non-negative finite, got {self.blend_duration_s}")
        if (self.joint_min is None) != (self.joint_max is None):
            raise ValueError("joint_min and joint_max must both be set or both be None")
        if self.joint_min is not None:
            lo = np.asarray(self.joint_min, dtype=np.float32)
            hi = np.asarray(self.joint_max, dtype=np.float32)
            if lo.shape != (ACTION_DIM,) or hi.shape != (ACTION_DIM,):
                raise ValueError(f"joint_min/joint_max must have length {ACTION_DIM}")
            if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(lo > hi):
                raise ValueError("Invalid finite joint_min/joint_max bounds")

    def to_dict(self) -> dict:
        return {
            "control_hz": self.control_hz,
            "max_arm_speed_rad_s": self.max_arm_speed_rad_s,
            "max_hand_speed_rad_s": self.max_hand_speed_rad_s,
            "blend_duration_s": self.blend_duration_s,
            "has_joint_limits": self.joint_min is not None,
            "max_initial_jump_arm_rad": self.max_initial_jump_arm_rad,
            "reject_large_jump": self.reject_large_jump,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "PostprocessConfig":
        if not data:
            return cls()
        kwargs = dict(data)
        for key in ("joint_min", "joint_max"):
            if kwargs.get(key) is not None:
                kwargs[key] = tuple(float(x) for x in kwargs[key])
        return cls(**kwargs)


def soft_limits_from_stats(stats: dict, *, margin_rad: float = 0.15) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Derive conservative 58-D soft joint limits [min - margin, max + margin] from stats.json."""
    if not math.isfinite(margin_rad) or margin_rad < 0:
        raise ValueError(f"margin_rad must be non-negative finite, got {margin_rad}")
    actions = stats["actions"]
    lo = np.asarray(actions["min"], dtype=np.float64) - margin_rad
    hi = np.asarray(actions["max"], dtype=np.float64) + margin_rad
    if lo.shape != (ACTION_DIM,) or hi.shape != (ACTION_DIM,):
        raise ValueError(f"Expected {ACTION_DIM}-D actions min/max in stats")
    return tuple(float(x) for x in lo), tuple(float(x) for x in hi)


def _quintic(t: float) -> float:
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


class Joint58Postprocessor:
    """Stateless/stateful safety validator, boundary blender, and rate limiter."""

    def __init__(self, config: PostprocessConfig | None = None):
        self.config = config or PostprocessConfig()
        self.last_action: np.ndarray | None = None

    def reset(self) -> None:
        self.last_action = None

    def seed(self, state: np.ndarray) -> None:
        arr = np.asarray(state, dtype=np.float32)
        if arr.shape != (ACTION_DIM,) or not np.isfinite(arr).all():
            raise ValueError(f"Expected finite ({ACTION_DIM},) seed state")
        self.last_action = arr.copy()

    def record_published(self, action: np.ndarray) -> None:
        self.seed(action)

    @staticmethod
    def validate_chunk(actions: np.ndarray, *, horizon: int = 50) -> np.ndarray:
        arr = np.asarray(actions, dtype=np.float32)
        if arr.shape != (horizon, ACTION_DIM) or not np.isfinite(arr).all():
            raise ValueError(
                f"Expected finite ({horizon}, {ACTION_DIM}) joint action chunk, got shape={arr.shape}"
            )
        return arr.copy()

    def process_chunk(
        self,
        actions: np.ndarray,
        *,
        anchor_state: np.ndarray | None = None,
        prefix_length: int = 0,
        apply_blend: bool = True,
    ) -> tuple[np.ndarray, dict]:
        """Validate and post-process an action chunk while protecting committed RTC prefixes."""
        chunk = self.validate_chunk(actions, horizon=int(np.shape(actions)[0]))
        horizon = chunk.shape[0]
        if not 0 <= prefix_length <= horizon:
            raise ValueError(f"prefix_length={prefix_length} out of range [0, {horizon}]")

        anchor = None
        if anchor_state is not None:
            anchor = np.asarray(anchor_state, dtype=np.float32)
            if anchor.shape != (ACTION_DIM,) or not np.isfinite(anchor).all():
                raise ValueError(f"Expected finite ({ACTION_DIM},) anchor_state")

        cfg = self.config
        dt = 1.0 / cfg.control_hz
        initial_arm_jump = (
            float(np.max(np.abs(chunk[0, ARM_SLICE_INDICES] - anchor[ARM_SLICE_INDICES])))
            if anchor is not None
            else 0.0
        )
        initial_hand_jump = (
            float(np.max(np.abs(chunk[0, HAND_SLICE_INDICES] - anchor[HAND_SLICE_INDICES])))
            if anchor is not None
            else 0.0
        )
        if (
            prefix_length == 0
            and anchor is not None
            and cfg.max_initial_jump_arm_rad is not None
            and initial_arm_jump > cfg.max_initial_jump_arm_rad
            and cfg.reject_large_jump
        ):
            raise ValueError(
                f"Initial arm joint jump {initial_arm_jump:.3f} rad exceeds limit "
                f"{cfg.max_initial_jump_arm_rad:.3f} rad"
            )

        committed_prefix = chunk[:prefix_length].copy() if prefix_length > 0 else None

        # 1) Optional quintic chunk-boundary blending (ONLY for non-RTC replans).
        blended_steps = 0
        origin = self.last_action if self.last_action is not None else anchor
        if prefix_length == 0 and apply_blend and cfg.blend_duration_s > 0.0 and origin is not None:
            blend_steps = min(horizon, max(1, int(round(cfg.blend_duration_s * cfg.control_hz))))
            for step in range(blend_steps):
                weight = _quintic((step + 1) / blend_steps)
                chunk[step] = origin + weight * (chunk[step] - origin)
            blended_steps = blend_steps

        # 2) Optional soft joint limits on free (uncommitted) steps.
        limit_clipped_dims = 0
        if cfg.joint_min is not None and prefix_length < horizon:
            lo = np.asarray(cfg.joint_min, dtype=np.float32)
            hi = np.asarray(cfg.joint_max, dtype=np.float32)
            free = chunk[prefix_length:]
            clipped = np.clip(free, lo, hi)
            limit_clipped_dims = int(np.sum(clipped != free))
            chunk[prefix_length:] = clipped

        # 3) Optional per-step velocity clamping on free steps.
        rate_limited_steps = 0
        if (cfg.max_arm_speed_rad_s is not None or cfg.max_hand_speed_rad_s is not None) and prefix_length < horizon:
            max_delta = np.full(ACTION_DIM, np.inf, dtype=np.float32)
            if cfg.max_arm_speed_rad_s is not None:
                max_delta[ARM_SLICE_INDICES] = float(cfg.max_arm_speed_rad_s * dt)
            if cfg.max_hand_speed_rad_s is not None:
                max_delta[HAND_SLICE_INDICES] = float(cfg.max_hand_speed_rad_s * dt)
            prev = chunk[prefix_length - 1] if prefix_length > 0 else origin
            for step in range(prefix_length, horizon):
                if prev is not None:
                    delta = chunk[step] - prev
                    clamped = np.clip(delta, -max_delta, max_delta)
                    if np.any(clamped != delta):
                        chunk[step] = prev + clamped
                        rate_limited_steps += 1
                prev = chunk[step]

        # Guarantee committed prefix is bit-identical.
        prefix_preserved = True
        if committed_prefix is not None:
            prefix_preserved = bool(np.array_equal(chunk[:prefix_length], committed_prefix))
            chunk[:prefix_length] = committed_prefix

        diffs = np.abs(np.diff(chunk, axis=0)) if horizon > 1 else np.zeros((1, ACTION_DIM), dtype=np.float32)
        telemetry = {
            "initial_arm_jump_rad": round(initial_arm_jump, 6),
            "initial_hand_jump_rad": round(initial_hand_jump, 6),
            "max_arm_step_rad": round(float(np.max(diffs[:, ARM_SLICE_INDICES])), 6),
            "max_hand_step_rad": round(float(np.max(diffs[:, HAND_SLICE_INDICES])), 6),
            "blended_steps": blended_steps,
            "limit_clipped_dims": limit_clipped_dims,
            "rate_limited_steps": rate_limited_steps,
            "prefix_length": int(prefix_length),
            "prefix_preserved": prefix_preserved,
        }
        return chunk, telemetry


class Joint58RTCQueue:
    """Horizon-general (default H=50) committed-prefix queue for Trained RTC joint58 execution."""

    def __init__(self, hz: float = 30.0, *, horizon: int = 50, action_dim: int = ACTION_DIM):
        if not math.isfinite(hz) or hz <= 0 or horizon < 2 or action_dim < 1:
            raise ValueError("Invalid RTC queue parameters")
        self.hz = float(hz)
        self.period_ns = 1e9 / self.hz
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        # Entries: (activation_ns, anchor_ns, actions[H, D], meta)
        self.plans: deque[tuple[int, int, np.ndarray, dict]] = deque()

    def clear(self) -> None:
        self.plans.clear()

    def _active_plan(self, stamp_ns: int):
        chosen = None
        for entry in self.plans:
            if entry[0] <= stamp_ns:
                chosen = entry
        return chosen

    def at(self, stamp_ns: int) -> tuple[np.ndarray, dict] | None:
        entry = self._active_plan(stamp_ns)
        if entry is None:
            return None
        _, anchor_ns, actions, meta = entry
        idx = int(math.floor((stamp_ns - anchor_ns) / self.period_ns + 1e-6))
        if idx < 0 or idx >= len(actions):
            return None
        return actions[idx].copy(), meta

    def prefix(self, anchor_ns: int, delay: int) -> np.ndarray:
        """Sample ``delay`` committed targets starting at ``anchor_ns``."""
        if delay < 1 or delay >= self.horizon:
            raise ValueError(f"delay must be in [1, {self.horizon - 1}], got {delay}")
        rows = []
        for k in range(delay):
            t_ns = anchor_ns + round(k * self.period_ns)
            sampled = self.at(t_ns)
            if sampled is None:
                raise ValueError(f"Committed RTC plan missing target at step {k} (t={t_ns})")
            rows.append(sampled[0])
        return np.asarray(rows, dtype=np.float32)

    def _prune_expired(self, now_ns: int, *, retention_ns: int = 2_000_000_000) -> None:
        floor_ns = now_ns - retention_ns
        while len(self.plans) > 2 and self.plans[1][0] <= floor_ns:
            self.plans.popleft()

    def accept(
        self,
        actions: np.ndarray,
        anchor_ns: int,
        delay: int,
        now_ns: int,
        *,
        meta: dict | None = None,
    ) -> bool:
        """Accept a new conditioned chunk if it still has future targets (and cutover is not late)."""
        arr = np.asarray(actions, dtype=np.float32)
        if arr.shape != (self.horizon, self.action_dim) or not np.isfinite(arr).all():
            raise ValueError(f"Expected finite ({self.horizon}, {self.action_dim}) actions")
        activation_ns = anchor_ns + round(delay * self.period_ns)
        end_ns = anchor_ns + round(self.horizon * self.period_ns)
        if end_ns <= now_ns:
            return False
        if self.plans and activation_ns < now_ns:
            return False
        self.plans.append((activation_ns, anchor_ns, arr.copy(), dict(meta or {})))
        self._prune_expired(now_ns)
        return True

    def remaining_actions(self, stamp_ns: int) -> int:
        entry = self._active_plan(stamp_ns)
        if entry is None:
            return 0
        _, anchor_ns, actions, _ = entry
        end_ns = anchor_ns + round(len(actions) * self.period_ns)
        for activation_ns, next_anchor_ns, next_actions, _ in self.plans:
            if activation_ns <= entry[0]:
                continue
            if activation_ns > end_ns:
                break
            end_ns = max(end_ns, next_anchor_ns + round(len(next_actions) * self.period_ns))
        duration_ns = max(0, end_ns - stamp_ns)
        return max(0, math.ceil(duration_ns * self.hz / 1e9 - 1e-6))
