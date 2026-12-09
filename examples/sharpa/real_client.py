"""Real-robot Client for the Sharpa single-arm PI0.5 policy.

This process runs on the robot-side computer.  It talks to the generic OpenPI
WebSocket Server, translates between the Server's canonical 32D schema and
``hardware.py``, and schedules a caller-selected number of actions from each
returned chunk.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import dataclasses
import logging
import math
import pathlib
import signal
import time
from typing import Any, Protocol

import numpy as np
from openpi_client import websocket_client_policy

if __package__:
    from . import hardware as _hardware
else:  # Direct execution: ``python examples/sharpa/real_client.py``.
    import hardware as _hardware


STATE_DIM = 32
ACTION_DIM = 32
CONTROLLER_ACTION_DIM = 31
SKILL_INDEX = 31
ROTATION_EPS = 1e-8
# 默认指令必须与训练数据中的自然语言任务保持一致；其他任务仍可通过 --prompt 显式覆盖。
DEFAULT_PROMPT = "Pick up the orange, rotate it until the label is visible, then place it on the fruit tray."

_EXPECTED_SERVER_METADATA: dict[str, Any] = {
    "output_schema_version": 1,
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "controller_action_dim": CONTROLLER_ACTION_DIM,
    "skill_index": SKILL_INDEX,
    "skill_embedded_in_actions": True,
    "action_semantics": "absolute_ee_pose_absolute_hand_joints_skill_score",
    "rotation_6d_convention": "column_pair",
}


class PolicyClient(Protocol):
    def get_server_metadata(self) -> Mapping[str, Any]: ...

    def infer(self, observation: dict[str, Any]) -> Mapping[str, Any]: ...

    def reset(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class ClientConfig:
    """Runtime choices that must be explicit at the robot Client."""

    prompt: str
    execute_steps: int
    max_steps: int
    control_hz: float = 30.0
    enable_motion: bool = False
    reset_on_start: bool = False

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty.")
        if self.execute_steps <= 0:
            raise ValueError(f"execute_steps must be positive, got {self.execute_steps}.")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}.")
        if not math.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError(f"control_hz must be positive and finite, got {self.control_hz}.")
        if self.reset_on_start and not self.enable_motion:
            raise ValueError("reset_on_start requires enable_motion because reset can move the robot.")


@dataclasses.dataclass(frozen=True)
class DecodedAction:
    ee_position: np.ndarray
    ee_rotation_matrix: np.ndarray
    hand_joint_positions: np.ndarray
    skill_score: float


def validate_server_metadata(metadata: Mapping[str, Any]) -> None:
    """Fail fast when the Client is connected to an incompatible Server."""

    mismatches = []
    for key, expected in _EXPECTED_SERVER_METADATA.items():
        actual = metadata.get(key)
        if actual != expected:
            mismatches.append(f"{key}: expected {expected!r}, got {actual!r}")

    skill_range = metadata.get("skill_score_range")
    if not isinstance(skill_range, list | tuple) or tuple(skill_range) != (0.0, 1.0):
        mismatches.append(f"skill_score_range: expected [0.0, 1.0], got {skill_range!r}")

    if mismatches:
        details = "; ".join(mismatches)
        raise ValueError(f"Incompatible Sharpa Server metadata: {details}.")


def _validate_rotation_matrix(matrix: np.ndarray, *, name: str) -> np.ndarray:
    matrix = np.asarray(matrix)
    if matrix.shape != (3, 3):
        raise ValueError(f"Expected {name} shape (3, 3), got {matrix.shape}.")
    if not np.issubdtype(matrix.dtype, np.number):
        raise TypeError(f"Expected numeric {name}, got {matrix.dtype}.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains NaN or Inf.")

    matrix = matrix.astype(np.float32, copy=False)
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3):
        raise ValueError(f"{name} is not orthonormal.")
    determinant = float(np.linalg.det(matrix))
    if not np.isclose(determinant, 1.0, atol=1e-3):
        raise ValueError(f"{name} must have determinant +1, got {determinant}.")
    return matrix


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Encode ``R_base_ee`` using its first two columns."""

    matrix = _validate_rotation_matrix(matrix, name="ee_rotation_matrix")
    return np.concatenate((matrix[:, 0], matrix[:, 1])).astype(np.float32, copy=False)


def rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Project a column-pair Rot6D prediction onto SO(3)."""

    rotation_6d = np.asarray(rotation_6d)
    if rotation_6d.shape != (6,):
        raise ValueError(f"Expected rotation_6d shape (6,), got {rotation_6d.shape}.")
    if not np.issubdtype(rotation_6d.dtype, np.number):
        raise TypeError(f"Expected numeric rotation_6d, got {rotation_6d.dtype}.")
    if not np.all(np.isfinite(rotation_6d)):
        raise ValueError("rotation_6d contains NaN or Inf.")

    rotation_6d = rotation_6d.astype(np.float32, copy=False)
    first = rotation_6d[:3]
    second = rotation_6d[3:]
    first_norm = float(np.linalg.norm(first))
    if first_norm <= ROTATION_EPS:
        raise ValueError("The first rotation_6d column has near-zero norm.")
    first = first / first_norm

    second = second - float(np.dot(first, second)) * first
    second_norm = float(np.linalg.norm(second))
    if second_norm <= ROTATION_EPS:
        raise ValueError("The two rotation_6d columns are collinear or degenerate.")
    second = second / second_norm
    third = np.cross(first, second)
    return np.column_stack((first, second, third)).astype(np.float32, copy=False)


def _validate_vector(value: np.ndarray, shape: tuple[int, ...], *, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.shape != shape:
        raise ValueError(f"Expected {name} shape {shape}, got {value.shape}.")
    if not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"Expected numeric {name}, got {value.dtype}.")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains NaN or Inf.")
    return value.astype(np.float32, copy=False)


def _validate_image(image: np.ndarray, *, name: str) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected {name} HWC RGB shape (H, W, 3), got {image.shape}.")
    if image.dtype != np.uint8:
        raise TypeError(f"Expected {name} dtype uint8, got {image.dtype}.")
    return np.ascontiguousarray(image)


def build_policy_observation(observation: _hardware.HardwareObservation, prompt: str) -> dict[str, Any]:
    """Convert one hardware snapshot into the Server's canonical request."""

    ee_position = _validate_vector(observation.ee_position, (3,), name="ee_position")
    hand_joint_positions = _validate_vector(
        observation.hand_joint_positions,
        (22,),
        name="hand_joint_positions",
    )
    skill_active = float(observation.skill_active)
    if skill_active != 0.0:
        raise ValueError(
            f"skill_active must be 0 for the current basic-task checkpoint, got {skill_active}. "
            "Atomic-skill execution requires a new, explicitly versioned protocol."
        )

    state = np.concatenate(
        (
            ee_position,
            matrix_to_rotation_6d(observation.ee_rotation_matrix),
            hand_joint_positions,
            np.array([skill_active], dtype=np.float32),
        )
    ).astype(np.float32, copy=False)
    if state.shape != (STATE_DIM,):
        raise AssertionError(f"Internal state layout error: expected ({STATE_DIM},), got {state.shape}.")

    return {
        "observation/state": state,
        "observation/image": _validate_image(observation.head_image, name="head_image"),
        "observation/wrist_image": _validate_image(
            observation.right_hand_image,
            name="right_hand_image",
        ),
        "prompt": prompt,
    }


def extract_action_chunk(output: Mapping[str, Any]) -> np.ndarray:
    """Validate and return a unified ``(H, 32)`` Server action chunk."""

    if "actions" not in output:
        raise KeyError('Server response is missing required key "actions".')
    actions = np.asarray(output["actions"])
    if actions.ndim != 2 or actions.shape[0] <= 0 or actions.shape[1] != ACTION_DIM:
        legacy_hint = (
            " The Server may still be using the old 31D-actions-plus-skill_score protocol."
            if (actions.ndim == 2 and actions.shape[-1:] == (CONTROLLER_ACTION_DIM,))
            else ""
        )
        raise ValueError(f"Expected Server actions shape (H, {ACTION_DIM}), got {actions.shape}.{legacy_hint}")
    if not np.issubdtype(actions.dtype, np.number):
        raise TypeError(f"Expected numeric Server actions, got {actions.dtype}.")
    if not np.all(np.isfinite(actions)):
        raise ValueError("Server actions contain NaN or Inf.")
    return actions.astype(np.float32, copy=False)


def decode_action(action: np.ndarray) -> DecodedAction:
    """Decode one absolute 32D policy action for the hardware boundary."""

    action = _validate_vector(action, (ACTION_DIM,), name="action")
    skill_score = float(action[SKILL_INDEX])
    if not 0.0 <= skill_score <= 1.0:
        raise ValueError(f"skill_score must be in [0, 1], got {skill_score}.")
    return DecodedAction(
        ee_position=action[:3].copy(),
        ee_rotation_matrix=rotation_6d_to_matrix(action[3:9]),
        hand_joint_positions=action[9:CONTROLLER_ACTION_DIM].copy(),
        skill_score=skill_score,
    )


class SharpaRealClient:
    """Coordinate policy inference and hardware execution one chunk at a time."""

    def __init__(
        self,
        policy: PolicyClient,
        hardware: _hardware.Hardware,
        config: ClientConfig,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        validate_server_metadata(policy.get_server_metadata())
        self._policy = policy
        self._hardware = hardware
        self._config = config
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn

    def run(self) -> int:
        """Run until ``max_steps`` or Ctrl-C and return the executed step count."""

        completed_steps = 0
        failed = False
        try:
            self._policy.reset()
            if self._config.reset_on_start:
                self._hardware.reset()

            while completed_steps < self._config.max_steps:
                hardware_observation = self._hardware.read_observation()
                policy_observation = build_policy_observation(hardware_observation, self._config.prompt)
                output = self._policy.infer(policy_observation)
                action_chunk = extract_action_chunk(output)
                if self._config.execute_steps > action_chunk.shape[0]:
                    raise ValueError(
                        f"execute_steps={self._config.execute_steps} exceeds the Server-returned "
                        f"horizon H={action_chunk.shape[0]}."
                    )

                steps_this_chunk = min(
                    self._config.execute_steps,
                    self._config.max_steps - completed_steps,
                )
                # Validate the entire selected block before the first hardware command.  This
                # prevents a malformed later Rot6D/action from causing partial execution.
                decoded_actions = [decode_action(action) for action in action_chunk[:steps_this_chunk]]

                next_deadline = self._monotonic()
                for decoded in decoded_actions:
                    if self._config.enable_motion:
                        self._hardware.command_targets(
                            decoded.ee_position,
                            decoded.ee_rotation_matrix,
                            decoded.hand_joint_positions,
                        )
                    completed_steps += 1

                    next_deadline += 1.0 / self._config.control_hz
                    remaining = next_deadline - self._monotonic()
                    if remaining > 0.0:
                        self._sleep(remaining)
                    elif self._config.enable_motion:
                        logging.warning("Missed an action deadline by %.6f seconds.", -remaining)

        except KeyboardInterrupt:
            logging.info("Interrupted by user after %d steps.", completed_steps)
        except Exception:
            failed = True
            if self._config.enable_motion:
                try:
                    self._hardware.emergency_stop()
                except Exception:
                    logging.exception("Hardware emergency_stop() also failed.")
            raise
        finally:
            shutdown_error: Exception | None = None
            if self._config.enable_motion and not failed:
                try:
                    self._hardware.hold()
                except Exception as exc:
                    shutdown_error = exc
                    logging.exception("Hardware hold() failed during shutdown.")
                    try:
                        self._hardware.emergency_stop()
                    except Exception:
                        logging.exception("Hardware emergency_stop() also failed after hold().")
            try:
                self._hardware.close()
            except Exception as exc:
                logging.exception("Hardware close() failed during shutdown.")
                if not failed and shutdown_error is None:
                    shutdown_error = exc

            # Never report a successful run when normal safety shutdown failed.
            # During an already-failing run, preserve the original exception.
            if not failed and shutdown_error is not None:
                raise shutdown_error

        return completed_steps


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PI0.5 inference on the ECO65 + Sharpa real robot.")
    parser.add_argument("--host", default="127.0.0.1", help="OpenPI Server hostname or IP address.")
    parser.add_argument("--port", type=int, default=8000, help="OpenPI Server WebSocket port.")
    parser.add_argument("--api-key", default=None, help="Optional OpenPI Server API key.")
    parser.add_argument(
        "--inference-timeout-seconds",
        required=True,
        type=float,
        help="Maximum wait for one Server inference response; timeout triggers hardware emergency-stop.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help=f"Language instruction for the task (default: {DEFAULT_PROMPT!r}).",
    )
    parser.add_argument(
        "--execute-steps",
        required=True,
        type=int,
        help="Number of actions to execute from each returned chunk; must be <= returned H.",
    )
    parser.add_argument("--max-steps", required=True, type=int, help="Total action-step limit for this run.")
    parser.add_argument(
        "--control-hz",
        type=float,
        default=30.0,
        help="Within-chunk target dispatch frequency; waiting for the next inference creates a chunk-boundary gap.",
    )
    parser.add_argument(
        "--hardware-config",
        type=pathlib.Path,
        default=None,
        help="Optional site-specific config interpreted only by hardware.py.",
    )
    parser.add_argument(
        "--enable-motion",
        action="store_true",
        help="Actually send commands. Without this flag the Client is read/inference-only.",
    )
    parser.add_argument(
        "--reset-on-start",
        action="store_true",
        help="Ask hardware.py to reset before inference; requires --enable-motion.",
    )
    return parser.parse_args(argv)


def _handle_sigterm(signum: int, _frame: Any) -> None:
    """Route process-manager termination through the normal hold/close path."""

    logging.warning("Received signal %d; requesting safe Client shutdown.", signum)
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = ClientConfig(
        prompt=args.prompt,
        execute_steps=args.execute_steps,
        max_steps=args.max_steps,
        control_hz=args.control_hz,
        enable_motion=args.enable_motion,
        reset_on_start=args.reset_on_start,
    )

    logging.basicConfig(level=logging.INFO, force=True)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    policy = None
    hardware = None
    client_owns_hardware_shutdown = False
    failed = False
    try:
        policy = websocket_client_policy.WebsocketClientPolicy(
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            inference_timeout=args.inference_timeout_seconds,
        )
        metadata = policy.get_server_metadata()
        logging.info("Server metadata: %s", metadata)
        # An incompatible Server must be rejected before device SDKs are initialized
        # or actuators can be enabled.
        validate_server_metadata(metadata)

        hardware = _hardware.create_hardware(args.hardware_config)
        client = SharpaRealClient(policy, hardware, config)
        client_owns_hardware_shutdown = True
        completed_steps = client.run()
        logging.info("Sharpa Client finished after %d steps.", completed_steps)
        return 0
    except BaseException:
        failed = True
        raise
    finally:
        cleanup_error: Exception | None = None
        # run() always closes hardware.  Only initialization failures before run()
        # leave ownership here.
        if hardware is not None and not client_owns_hardware_shutdown:
            try:
                hardware.close()
            except Exception as exc:
                logging.exception("Hardware close() failed after Client initialization error.")
                cleanup_error = exc
        if policy is not None:
            try:
                policy.close()
            except Exception as exc:
                logging.exception("WebSocket close() failed during Client shutdown.")
                if cleanup_error is None:
                    cleanup_error = exc
        if not failed and cleanup_error is not None:
            raise cleanup_error


if __name__ == "__main__":
    raise SystemExit(main())
