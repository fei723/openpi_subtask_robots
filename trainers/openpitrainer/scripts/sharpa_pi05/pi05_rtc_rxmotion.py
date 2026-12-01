#!/usr/bin/env python3
"""Async 30 Hz Trained-RTC RxMotion client for PI0.5-Sharpa v1.0 (H=50, joint58).

Compatible with the real robot's existing RxTianjiSharpa ROS2 executor and topic
contract (/tianji_arm/{left,right}/joint_state, /wave/{left,right}/joint_states,
/camera/*/compressed, /inference/executor_enabled, /inference/action_chunk),
without requiring horizon=32 or EEF62 mode.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import select
import sys
import threading
import time

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from action_postprocess import (  # noqa: E402
    ACTION_DIM,
    Joint58RTCQueue,
    concat_joint58,
)
from pi05_rxmotion import (  # noqa: E402
    Pi05Joint58Client,
    resolve_client_config_for_metadata,
    resolve_task_prompt,
)


class AsyncJoint58RTCController:
    """Pure-NumPy async Trained/Guided-RTC scheduler and queue manager (zero ROS deps)."""

    def __init__(
        self,
        client: Pi05Joint58Client,
        *,
        fps: float = 30.0,
        queue_threshold: int = 20,
        initial_latency_budget_s: float = 0.22,
        starvation_grace_s: float = 0.5,
        max_response_age_s: float = 1.5,
        max_age_s: float = 0.5,
    ):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be positive finite, got {fps}")
        if queue_threshold < 1:
            raise ValueError(f"queue_threshold must be >= 1, got {queue_threshold}")
        if not math.isfinite(initial_latency_budget_s) or initial_latency_budget_s <= 0:
            raise ValueError("initial_latency_budget_s must be positive finite")
        if not math.isfinite(starvation_grace_s) or starvation_grace_s < 0:
            raise ValueError("starvation_grace_s must be non-negative finite")
        self.client = client
        self.fps = float(fps)
        self.period = 1.0 / self.fps
        self.queue_threshold = int(queue_threshold)
        self.initial_latency_budget_s = float(initial_latency_budget_s)
        self.starvation_grace_s = float(starvation_grace_s)
        self.max_response_age_s = float(max_response_age_s)
        self.max_age_s = float(max_age_s)

        self.rtc_mode: str = "trained"
        self.horizon: int = 50
        self.max_delay: int = 10
        self.queue = Joint58RTCQueue(hz=self.fps, horizon=self.horizon, action_dim=ACTION_DIM)
        self.latencies: deque[float] = deque(maxlen=32)
        self.last_action: np.ndarray | None = None
        self.last_action_ns: int | None = None
        self.recovery_started_at: float | None = None
        self.hold_active: bool = False
        self.underflows: int = 0
        self.last_skip_reason: str = ""

    def validate_metadata(self, metadata: dict, *, reset_queue: bool = True) -> dict:
        self.client.validate_metadata(metadata, self.fps)
        rtc = metadata.get("rtc", {})
        mode = rtc.get("mode", "trained")
        if mode not in ("trained", "guided"):
            raise ValueError(f"Async RTC client requires server rtc.mode in ('trained', 'guided'), got {mode!r}")
        horizon = int(self.client.horizon)
        max_delay = int(rtc.get("max_delay", metadata.get("rtc_max_delay", 0)))
        if mode == "trained" and not (0 < max_delay < horizon):
            raise ValueError(f"Invalid Trained RTC max_delay={max_delay} for horizon={horizon}")
        if max_delay <= 0:
            max_delay = min(10, horizon - 1)
        if self.queue_threshold < max_delay or self.queue_threshold >= horizon:
            raise ValueError(
                f"queue_threshold={self.queue_threshold} must satisfy "
                f"max_delay ({max_delay}) <= queue_threshold < horizon ({horizon})"
            )
        if not reset_queue and (mode != self.rtc_mode or horizon != self.horizon or max_delay != self.max_delay):
            raise ValueError(
                f"Reconnected server RTC contract changed: mode={mode!r}, horizon={horizon}, max_delay={max_delay}"
            )
        self.rtc_mode = mode
        self.horizon = horizon
        self.max_delay = max_delay
        if reset_queue:
            self.queue = Joint58RTCQueue(hz=self.fps, horizon=self.horizon, action_dim=ACTION_DIM)
            self.reset()
        return dict(rtc)

    def reset(self) -> None:
        self.queue.clear()
        self.latencies.clear()
        self.client.reset()
        self.last_action = None
        self.last_action_ns = None
        self.recovery_started_at = None
        self.hold_active = False
        self.last_skip_reason = ""

    def latency_budget_s(self) -> float:
        base = float(np.percentile(self.latencies, 95)) if self.latencies else self.initial_latency_budget_s
        return base + self.period

    def _has_future_non_hold_plan(self, now_ns: int) -> bool:
        for _, anchor_ns, actions, meta in self.queue.plans:
            if meta.get("rtc_hold"):
                continue
            if anchor_ns + round(len(actions) * self.queue.period_ns) > now_ns:
                return True
        return False

    def remaining_actions(self, now_ns: int) -> int:
        if not self.hold_active:
            return self.queue.remaining_actions(now_ns)
        # While holding, ignore synthetic hold plans and count only upcoming real recovery actions.
        end_ns = 0
        start_ns: int | None = None
        for activation_ns, anchor_ns, actions, meta in self.queue.plans:
            if meta.get("rtc_hold"):
                continue
            plan_end = anchor_ns + round(len(actions) * self.queue.period_ns)
            if plan_end <= now_ns:
                continue
            plan_start = max(now_ns, activation_ns)
            if start_ns is None:
                start_ns = plan_start
                end_ns = plan_end
            elif activation_ns <= end_ns:
                end_ns = max(end_ns, plan_end)
        if start_ns is None or end_ns <= start_ns:
            return 0
        return max(0, math.ceil((end_ns - start_ns) * self.fps / 1e9 - 1e-6))

    def should_refill(self, now_ns: int, *, pending: bool) -> bool:
        return (not pending) and (self.remaining_actions(now_ns) <= self.queue_threshold)

    def _append_hold_plan(self, stamp_ns: int) -> None:
        if self.last_action is None:
            return
        if self.queue.plans and stamp_ns < self.queue.plans[-1][0]:
            return
        held = np.repeat(self.last_action[None, :], self.horizon, axis=0)
        self.queue.plans.append((stamp_ns, stamp_ns, held, {"rtc_hold": True}))
        self._prune_old_plans(stamp_ns)

    def _prune_old_plans(self, now_ns: int) -> None:
        floor = now_ns - int((self.max_age_s + 1.0) * 1e9)
        while len(self.queue.plans) > 2 and self.queue.plans[1][0] <= floor:
            self.queue.plans.popleft()

    def prepare_request(self, snapshot: dict, task: str, now_ns: int) -> dict | None:
        """Build an async RTC inference request conditioned on the committed trajectory."""
        anchor_ns = int(snapshot["time_ns"])
        self.last_skip_reason = ""
        if not self.queue.plans:
            obs, state, _ = self.client.build_observation(snapshot, task)
            return {
                "observation": obs,
                "anchor_ns": anchor_ns,
                "delay": 0,
                "expected_prefix": None,
                "state": state,
            }

        if self.hold_active and self.last_action is not None and not self._has_future_non_hold_plan(now_ns):
            if self.queue.at(anchor_ns) is None:
                while (
                    self.queue.plans
                    and self.queue.plans[-1][3].get("rtc_hold")
                    and self.queue.plans[-1][0] > anchor_ns
                ):
                    self.queue.plans.pop()
                self._append_hold_plan(anchor_ns)
            max_prefix_end_ns = anchor_ns + round(self.max_delay * self.queue.period_ns)
            if self.queue.at(now_ns) is None or self.queue.at(max_prefix_end_ns) is None:
                self._append_hold_plan(now_ns)

        age_s = max(0.0, (now_ns - anchor_ns) / 1e9)
        delay = max(1, math.ceil((age_s + self.latency_budget_s()) * self.fps))
        if delay > self.max_delay:
            self.last_skip_reason = (
                f"required delay={delay} exceeds trained max_delay={self.max_delay} "
                f"(obs_age={age_s * 1000:.1f}ms, budget={self.latency_budget_s() * 1000:.1f}ms)"
            )
            return None

        try:
            prefix = self.queue.prefix(anchor_ns, delay)
        except ValueError as exc:
            self.last_skip_reason = f"committed prefix unavailable at anchor_ns={anchor_ns}: {exc}"
            return None

        enriched = dict(snapshot)
        if self.rtc_mode == "trained":
            enriched["rtc/action_prefix"] = prefix
            enriched["rtc/inference_delay"] = delay
        else:
            tail = []
            for k in range(self.horizon):
                t_ns = anchor_ns + round(k * self.queue.period_ns)
                sampled = self.queue.at(t_ns)
                if sampled is None:
                    break
                tail.append(sampled[0])
            prev_chunk = np.asarray(tail, dtype=np.float32)
            enriched["prev_action_chunk"] = prev_chunk
            enriched["prefix_attention_start"] = delay
            enriched["prefix_attention_horizon"] = min(len(prev_chunk), delay + 10)

        obs, state, _ = self.client.build_observation(enriched, task)
        return {
            "observation": obs,
            "anchor_ns": anchor_ns,
            "delay": delay,
            "expected_prefix": prefix,
            "state": state,
        }

    def accept_response(
        self,
        response: dict,
        request: dict,
        *,
        now_ns: int,
        request_s: float,
    ) -> dict:
        """Validate server response, verify committed prefix integrity, and commit to RTC queue."""
        anchor_ns = int(request["anchor_ns"])
        delay = int(request["delay"])
        obs_age_s = (now_ns - anchor_ns) / 1e9
        if obs_age_s < 0 or obs_age_s > self.max_response_age_s:
            raise ValueError(f"RTC response stale or future: observation age {obs_age_s:.3f}s")

        raw_actions = self.client.postprocessor.validate_chunk(response["actions"], horizon=self.horizon)
        expected_prefix = request["expected_prefix"]
        if delay > 0 and expected_prefix is not None and self.rtc_mode == "trained":
            if not np.allclose(raw_actions[:delay], expected_prefix, atol=2e-6, rtol=0.0):
                max_err = float(np.max(np.abs(raw_actions[:delay] - expected_prefix)))
                raise ValueError(f"RTC server modified committed joint targets (max_err={max_err:.3e})")

        is_bootstrap = delay == 0 and not self.queue.plans
        processed, telemetry = self.client.postprocessor.process_chunk(
            raw_actions,
            anchor_state=request["state"],
            prefix_length=delay,
            # On stationary bootstrap (delay=0, empty queue), smoothly blend from resting state
            # and anchor playback at arrival now_ns so step 0 starts cleanly without skipping RTT ticks.
            apply_blend=is_bootstrap,
        )
        effective_anchor_ns = now_ns if is_bootstrap else anchor_ns
        accepted = self.queue.accept(
            processed,
            anchor_ns=effective_anchor_ns,
            delay=delay,
            now_ns=now_ns,
            meta={"request_s": float(request_s), "rtc_hold": False},
        )
        self.latencies.append(max(0.0, float(request_s)))
        if accepted:
            self._prune_old_plans(now_ns)
        return {
            "accepted": accepted,
            "bootstrap": is_bootstrap,
            "delay": delay,
            "request_s": float(request_s),
            "obs_age_ms": round(obs_age_s * 1000.0, 2),
            "remaining_actions": self.remaining_actions(now_ns),
            "telemetry": telemetry,
        }

    def next_command(self, now_ns: int, now_mono: float) -> tuple[np.ndarray | None, dict]:
        """Sample the 30 Hz joint58 target at ``now_ns``, handling bounded starvation recovery."""
        sampled = self.queue.at(now_ns)
        if sampled is not None:
            action, meta = sampled
            is_hold = bool(meta.get("rtc_hold"))
            if is_hold:
                if (
                    self.recovery_started_at is not None
                    and now_mono - self.recovery_started_at >= self.starvation_grace_s
                ):
                    return None, {
                        "holding": True,
                        "entered_hold": False,
                        "resumed": False,
                        "fault": "RTC starvation recovery timed out; holding last target",
                    }
                self.last_action = action.copy()
                self.last_action_ns = now_ns
                return action, {"holding": True, "entered_hold": False, "resumed": False, "fault": None}
            resumed = False
            if self.hold_active:
                self.hold_active = False
                self.recovery_started_at = None
                resumed = True
            self.last_action = action.copy()
            self.last_action_ns = now_ns
            return action, {"holding": False, "entered_hold": False, "resumed": resumed, "fault": None}

        if self.queue.plans and self.last_action is not None:
            if self.starvation_grace_s <= 0:
                return None, {
                    "holding": True,
                    "entered_hold": False,
                    "resumed": False,
                    "fault": "RTC trajectory exhausted",
                }
            entered_hold = False
            if self.recovery_started_at is None:
                self.recovery_started_at = now_mono
                self.hold_active = True
                self.underflows += 1
                entered_hold = True
                prev_ns = self.last_action_ns or now_ns
                while self.queue.plans and self.queue.plans[-1][0] > prev_ns:
                    self.queue.plans.pop()
                self._append_hold_plan(prev_ns)
                if self.queue.at(now_ns) is None:
                    self._append_hold_plan(now_ns)
            elif now_mono - self.recovery_started_at >= self.starvation_grace_s:
                return None, {
                    "holding": True,
                    "entered_hold": False,
                    "resumed": False,
                    "fault": "RTC starvation recovery timed out; holding last target",
                }
            elif not self._has_future_non_hold_plan(now_ns):
                self._append_hold_plan(now_ns)
            self.last_action_ns = now_ns
            return self.last_action.copy(), {
                "holding": True,
                "entered_hold": entered_hold,
                "resumed": False,
                "fault": None,
            }

        return None, {"holding": False, "entered_hold": False, "resumed": False, "fault": None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional client camera/postprocess JSON (auto-configures from server rgb_views if omitted)",
    )
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--task",
        default=None,
        help="Optional task prompt (auto-uses server metadata default_prompt if omitted)",
    )
    p.add_argument(
        "--expected-checkpoint-id",
        default=None,
        help="Optional expected server checkpoint_id (rejects wrong model on the same port)",
    )
    p.add_argument("--max-arm-speed-rad-s", type=float, default=None, help="Override client arm rate limit (rad/s)")
    p.add_argument("--max-hand-speed-rad-s", type=float, default=None, help="Override client hand rate limit (rad/s)")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--queue-threshold", type=int, default=20, help="Refill when remaining actions <= threshold")
    p.add_argument("--initial-latency-budget-s", type=float, default=0.22)
    p.add_argument("--starvation-grace-s", type=float, default=0.5)
    p.add_argument("--max-age", type=float, default=0.5)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--max-response-age", type=float, default=1.5)
    p.add_argument("--dagger", action="store_true", help="Pause on human takeover; resume fresh on I")
    p.add_argument("--execute", action="store_true", help="Enable /inference/action_chunk publishing (starts paused)")
    p.add_argument("--initial-frame-config", help="Optional task initial target JSON for P return")
    args = p.parse_args()

    from RxTianjiSharpa.inference.transport import WebsocketTransport

    transport = WebsocketTransport(args.host, args.port, args.timeout)
    try:
        client_config, config_source = resolve_client_config_for_metadata(
            transport.metadata,
            explicit_config_path=args.config,
            max_arm_speed_rad_s=args.max_arm_speed_rad_s,
            max_hand_speed_rad_s=args.max_hand_speed_rad_s,
        )
        if args.expected_checkpoint_id:
            client_config["checkpoint_id"] = args.expected_checkpoint_id
        task_prompt, prompt_warning = resolve_task_prompt(transport.metadata, args.task)
        client = Pi05Joint58Client(client_config, mode="joint")
        controller = AsyncJoint58RTCController(
            client,
            fps=args.fps,
            queue_threshold=args.queue_threshold,
            initial_latency_budget_s=args.initial_latency_budget_s,
            starvation_grace_s=args.starvation_grace_s,
            max_response_age_s=args.max_response_age,
            max_age_s=args.max_age,
        )
        rtc_meta = controller.validate_metadata(transport.metadata)
    except Exception:
        transport.close()
        raise

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import Bool, Float32MultiArray, MultiArrayDimension, String

    from RxTianjiSharpa.inference.client_node import decode_rgb, validate_frames
    from RxTianjiSharpa.inference.geometry import finite
    from RxTianjiSharpa.inference.initial_frame import InitialFrameTransition, frame_keys, load_initial_frame
    from RxTianjiSharpa.inference.sensors import ObservationCache, hand_feedback_positions

    cache = ObservationCache()
    robot_cache = ObservationCache()
    robot_keys = frame_keys("joint")

    rclpy.init()
    node = rclpy.create_node("sharpa_pi05_rtc_client")
    subscriptions = []
    authority_events: deque[tuple[object, object, object]] = deque()
    authority_mode = None
    authority_active = None

    def authority_changed(msg):
        nonlocal authority_mode, authority_active
        value = json.loads(msg.data)
        mode = value["collection_mode"]
        if mode != authority_mode or value["control_active"] != authority_active:
            authority_events.append((authority_mode, mode, value["control_active"]))
            authority_mode = mode
            authority_active = value["control_active"]

    if args.dagger:
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        subscriptions.append(
            node.create_subscription(
                String,
                "/collection/control_state",
                authority_changed,
                QoSProfile(
                    depth=10,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                    reliability=ReliabilityPolicy.RELIABLE,
                ),
            )
        )

    executor_status = (False, 0.0)
    executor_events: deque[bool] = deque()

    def executor_changed(msg):
        nonlocal executor_status
        if bool(msg.data) != executor_status[0]:
            executor_events.append(bool(msg.data))
        executor_status = (bool(msg.data), time.monotonic())

    def executor_ready():
        enabled, stamp = executor_status
        dagger_ok = (not args.dagger) or (authority_mode == 0 and authority_active)
        exec_ok = (not args.execute) or (enabled and (time.monotonic() - stamp < 1.0))
        return dagger_ok and exec_ok

    if args.execute:
        subscriptions.append(node.create_subscription(Bool, "/inference/executor_enabled", executor_changed, 1))

    def source_ns(msg):
        return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

    def on_joints(msg, side, kind):
        try:
            value = hand_feedback_positions(msg, side) if kind == "hand" else finite(msg.position, (7,))
            cache.put(f"{side}_{kind}", value, source_ns(msg))
            robot_cache.put(f"{side}_{kind}", value, source_ns(msg))
        except ValueError as exc:
            node.get_logger().error(str(exc), throttle_duration_sec=2.0)

    def on_image(msg, camera):
        try:
            rgb = decode_rgb(msg.data)
        except (OSError, ValueError):
            return
        cache.put(camera, rgb, source_ns(msg))

    for side in ("left", "right"):
        for kind, topic in (
            ("arm", f"/tianji_arm/{side}/joint_state"),
            ("hand", f"/wave/{side}/joint_states"),
        ):
            subscriptions.append(
                node.create_subscription(
                    JointState,
                    topic,
                    lambda m, s=side, k=kind: on_joints(m, s, k),
                    qos_profile_sensor_data,
                )
            )
    for camera, cfg in client.cameras.items():
        subscriptions.append(
            node.create_subscription(
                CompressedImage,
                cfg["topic"],
                lambda m, c=camera: on_image(m, c),
                qos_profile_sensor_data,
            )
        )

    pub_joint = (
        node.create_publisher(Float32MultiArray, "/inference/action_chunk", 1) if args.execute else None
    )

    def publish_vec(vec58: np.ndarray) -> None:
        if pub_joint is None:
            return
        msg = Float32MultiArray()
        msg.layout.dim = [
            MultiArrayDimension(label="chunk", size=1, stride=ACTION_DIM),
            MultiArrayDimension(label="dof", size=ACTION_DIM, stride=ACTION_DIM),
        ]
        msg.data = np.asarray(vec58, dtype=np.float32).tolist()
        pub_joint.publish(msg)

    def spin_node():
        from rclpy.executors import ExternalShutdownException

        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    spin = threading.Thread(target=spin_node, daemon=True)
    spin.start()

    transport_broken = False
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05_rtc_infer")
    pending = None
    pending_request = None
    pending_started = 0.0
    pending_generation = 0

    running = False
    resume_requested = False
    returning = None
    return_tick = 0.0
    generation = 0
    observation_after_ns = 0
    keyboard_open = True
    next_command_at = 0.0
    last_command_at: float | None = None
    last_wait_log = 0.0

    def stop_control(reason: str) -> None:
        nonlocal running, resume_requested, returning, generation, next_command_at, last_command_at, observation_after_ns
        generation += 1
        running = False
        resume_requested = False
        returning = None
        next_command_at = 0.0
        last_command_at = None
        observation_after_ns = 0
        controller.reset()
        node.get_logger().info(f"PAUSED ({reason})")

    def run_inference(observation: dict):
        nonlocal transport, transport_broken
        try:
            if transport_broken:
                transport.close()
                transport = WebsocketTransport(args.host, args.port, args.timeout)
                controller.validate_metadata(transport.metadata, reset_queue=False)
                transport_broken = False
            return transport.infer(observation)
        except Exception:
            transport_broken = True
            raise

    try:
        if prompt_warning:
            node.get_logger().warning(prompt_warning)
        pp_cfg = client.postprocess_config
        print(
            f"Ready (PI0.5 Async RTC ckpt={transport.metadata.get('checkpoint_id', 'unknown')}, "
            f"mode={rtc_meta.get('mode')}, horizon={controller.horizon}, "
            f"max_delay={controller.max_delay}, threshold={controller.queue_threshold}, "
            f"cameras={list(client.camera_order)} [{config_source}], "
            f"limits=arm:{pp_cfg.max_arm_speed_rad_s}/hand:{pp_cfg.max_hand_speed_rad_s} rad/s, "
            f"task={task_prompt!r}, {'EXECUTE' if args.execute else 'DRY RUN'}). "
            "m+Enter=start RTC, p+Enter=return initial target, h+Enter=pause.",
            flush=True,
        )
        while rclpy.ok():
            while executor_events:
                if not executor_events.popleft():
                    stop_control("executor_standby")
            while authority_events:
                previous, mode, active = authority_events.popleft()
                stop_control("control_authority_changed")
                resume_requested = previous == 2 and mode == 0 and active
            if resume_requested and executor_ready():
                running = True
                resume_requested = False
                observation_after_ns = time.time_ns()
                next_command_at = time.monotonic()
                node.get_logger().info("RUN: explicit resume from DAGGER with fresh observation")
            if (running or returning is not None) and not executor_ready():
                stop_control("executor_heartbeat_lost")

            if keyboard_open and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                key = line.strip().lower()
                if not line:
                    keyboard_open = False
                    stop_control("stdin_closed")
                elif key == "h":
                    stop_control("keyboard_h")
                elif key == "m":
                    if running:
                        node.get_logger().info("RUNNING: async RTC already active")
                    elif not executor_ready():
                        node.get_logger().warning("Executor not RUNNING; press R in executor first")
                    else:
                        stop_control("restart_m")
                        running = True
                        observation_after_ns = time.time_ns()
                        next_command_at = time.monotonic()
                        node.get_logger().info("RUN: async Trained-RTC active")
                elif key == "p":
                    stop_control("keyboard_p")
                    if not executor_ready():
                        node.get_logger().warning("Executor not RUNNING; press R in executor first")
                    elif not args.initial_frame_config:
                        node.get_logger().error("Set --initial-frame-config before using P")
                    else:
                        try:
                            target, options = load_initial_frame(args.initial_frame_config, "joint")
                            target = validate_frames([target], "joint")[0]
                            fb = robot_cache.snapshot(robot_keys, args.max_age)
                            if fb is None:
                                raise ValueError("Fresh arm/hand feedback required: " + robot_cache.wait_reason)
                            fb = validate_frames([fb], "joint")[0]
                            returning = InitialFrameTransition(fb, target, "joint", options)
                            return_tick = next_command_at = time.monotonic()
                            node.get_logger().info(f"RETURN_INITIAL: {returning.duration:.1f}s planned")
                        except Exception as exc:
                            returning = None
                            node.get_logger().error(f"Initial target unavailable: {exc}")

            # Always drain completed background futures even while paused or returning.
            if pending is not None and pending.done():
                req = pending_request
                req_gen = pending_generation
                req_s = time.monotonic() - pending_started
                fut = pending
                pending = None
                pending_request = None
                if (not running) or (req_gen != generation):
                    try:
                        fut.result()
                    except Exception as exc:
                        node.get_logger().warning(f"Discarded stale inference failure: {exc}")
                else:
                    try:
                        resp = fut.result()
                        info = controller.accept_response(resp, req, now_ns=time.time_ns(), request_s=req_s)
                        tel = info["telemetry"]
                        if info["accepted"]:
                            observation_after_ns = 0
                        node.get_logger().info(
                            f"RTC chunk {'accepted' if info['accepted'] else 'late_discarded'}"
                            f"{' [bootstrap]' if info['bootstrap'] else ''}: "
                            f"delay={info['delay']} rtt={req_s * 1000:.1f}ms obs_age={info['obs_age_ms']:.1f}ms "
                            f"remaining={info['remaining_actions']} "
                            f"init_arm_jump={tel['initial_arm_jump_rad']:.4f}rad "
                            f"rate_limited={tel['rate_limited_steps']} clipped={tel['limit_clipped_dims']}"
                        )
                    except Exception as exc:
                        stop_control(f"rtc_error: {exc}")
                        continue

            if returning is not None:
                if robot_cache.snapshot(robot_keys, args.max_age) is None:
                    stop_control("initial_feedback_stale")
                    node.get_logger().error("PAUSED: initial return feedback stale; press P again after recovery")
                    continue
                now = time.monotonic()
                if now < next_command_at:
                    time.sleep(min(0.005, next_command_at - now))
                    continue
                was_complete = returning.complete
                frame = returning.advance(min(now - return_tick, controller.period))
                if executor_ready():
                    publish_vec(concat_joint58(frame))
                return_tick = now
                next_command_at = now + controller.period
                if returning.complete and not was_complete:
                    node.get_logger().info("INITIAL_TARGET: final target sent; holding, M starts inference")
                continue

            if not running:
                time.sleep(0.01)
                continue

            now_mono = time.monotonic()
            if robot_cache.snapshot(robot_keys, args.max_age) is None:
                stop_control("robot_feedback_stale: " + robot_cache.wait_reason)
                continue
            if pending is not None and (now_mono - pending_started) > args.timeout:
                stop_control(f"rtc_prediction_timeout ({args.timeout:.1f}s)")
                continue
            if last_command_at is not None and (now_mono - last_command_at) > 3.0 * controller.period:
                stop_control("rtc_publish_deadline_missed")
                continue

            now_ns = time.time_ns()
            if controller.should_refill(now_ns, pending=(pending is not None)):
                snapshot = cache.snapshot(
                    client.required_keys,
                    args.max_age,
                    alignment_backtrack=0.05,
                    min_source_ns=observation_after_ns,
                )
                if snapshot is None:
                    if now_mono - last_wait_log > 5.0:
                        node.get_logger().warning("Waiting for fresh observations: " + cache.wait_reason)
                        last_wait_log = now_mono
                else:
                    req = controller.prepare_request(snapshot, task_prompt, now_ns)
                    if req is None:
                        if now_mono - last_wait_log > 2.0:
                            node.get_logger().warning("RTC refill deferred: " + controller.last_skip_reason)
                            last_wait_log = now_mono
                    else:
                        pending_request = req
                        pending_generation = generation
                        pending_started = now_mono
                        pending = worker.submit(run_inference, req["observation"])

            if now_mono < next_command_at:
                time.sleep(min(0.005, next_command_at - now_mono))
                continue

            cmd, status = controller.next_command(now_ns, now_mono)
            if status["fault"]:
                stop_control(status["fault"])
                continue
            if cmd is not None:
                if status["entered_hold"]:
                    observation_after_ns = controller.last_action_ns or now_ns
                    node.get_logger().warning(
                        f"RTC buffer empty: holding last target for up to {controller.starvation_grace_s:g}s"
                    )
                if status["resumed"]:
                    observation_after_ns = 0
                    node.get_logger().info("RTC resumed after starvation hold")
                if executor_ready():
                    publish_vec(cmd)
                last_command_at = now_mono
                next_command_at = now_mono + controller.period
            else:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        if transport is not None:
            transport.close()
        worker.shutdown(wait=True, cancel_futures=True)
        if transport is not None:
            transport.close()
        if rclpy.ok():
            rclpy.shutdown()
        spin.join(timeout=2)
        node.destroy_node()


if __name__ == "__main__":
    main()
