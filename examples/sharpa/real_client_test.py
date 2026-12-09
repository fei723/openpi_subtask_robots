import hardware
import numpy as np
import pytest
import real_client


def _rotation_z(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _metadata() -> dict:
    return {
        "output_schema_version": 1,
        "state_dim": 32,
        "action_dim": 32,
        "controller_action_dim": 31,
        "skill_index": 31,
        "skill_embedded_in_actions": True,
        "skill_score_range": [0.0, 1.0],
        "action_semantics": "absolute_ee_pose_absolute_hand_joints_skill_score",
        "rotation_6d_convention": "column_pair",
    }


def _observation() -> hardware.HardwareObservation:
    return hardware.HardwareObservation(
        ee_position=np.array([0.4, -0.2, 0.7], dtype=np.float32),
        ee_rotation_matrix=_rotation_z(np.pi / 2),
        hand_joint_positions=np.linspace(-0.5, 0.5, 22, dtype=np.float32),
        head_image=np.zeros((12, 16, 3), dtype=np.uint8),
        right_hand_image=np.ones((10, 14, 3), dtype=np.uint8),
        skill_active=0.0,
    )


def _action_chunk(horizon: int = 3, *, skill_score: float = 0.0) -> np.ndarray:
    actions = np.zeros((horizon, real_client.ACTION_DIM), dtype=np.float32)
    actions[:, :3] = np.array([0.45, -0.1, 0.65], dtype=np.float32)
    rotation = _rotation_z(-np.pi / 3)
    actions[:, 3:9] = np.concatenate((rotation[:, 0], rotation[:, 1]))
    actions[:, 9:31] = np.linspace(-1.0, 1.0, 22, dtype=np.float32)
    actions[:, 31] = skill_score
    return actions


class FakePolicy:
    def __init__(self, actions: np.ndarray, metadata: dict | None = None):
        self._metadata = _metadata() if metadata is None else metadata
        self._actions = actions
        self.observations = []
        self.reset_calls = 0

    def get_server_metadata(self) -> dict:
        return self._metadata

    def infer(self, observation: dict) -> dict:
        self.observations.append(observation)
        return {"actions": self._actions, "policy_timing": {"infer_ms": 10.0}}

    def reset(self) -> None:
        self.reset_calls += 1


class FakeHardware(hardware.Hardware):
    def __init__(self):
        self.commands = []
        self.reset_calls = 0
        self.hold_calls = 0
        self.emergency_stop_calls = 0
        self.close_calls = 0

    def read_observation(self) -> hardware.HardwareObservation:
        return _observation()

    def command_targets(
        self,
        ee_position: np.ndarray,
        ee_rotation_matrix: np.ndarray,
        hand_joint_positions: np.ndarray,
    ) -> None:
        self.commands.append((ee_position.copy(), ee_rotation_matrix.copy(), hand_joint_positions.copy()))

    def reset(self) -> None:
        self.reset_calls += 1

    def hold(self) -> None:
        self.hold_calls += 1

    def emergency_stop(self) -> None:
        self.emergency_stop_calls += 1

    def close(self) -> None:
        self.close_calls += 1


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.now += duration


@pytest.mark.parametrize("control_hz", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_client_config_rejects_nonpositive_or_nonfinite_control_rate(control_hz):
    with pytest.raises(ValueError, match="control_hz must be positive and finite"):
        real_client.ClientConfig(
            prompt="test",
            execute_steps=1,
            max_steps=1,
            control_hz=control_hz,
        )


def test_client_builds_32d_observation_and_executes_absolute_targets():
    policy = FakePolicy(_action_chunk())
    robot = FakeHardware()
    clock = FakeClock()
    config = real_client.ClientConfig(
        prompt="pick up the apple",
        execute_steps=2,
        max_steps=2,
        enable_motion=True,
    )

    client = real_client.SharpaRealClient(
        policy,
        robot,
        config,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )
    completed_steps = client.run()

    assert completed_steps == 2
    assert policy.reset_calls == 1
    assert len(policy.observations) == 1
    sent_observation = policy.observations[0]
    assert set(sent_observation) == {
        "observation/state",
        "observation/image",
        "observation/wrist_image",
        "prompt",
    }
    assert sent_observation["observation/state"].shape == (32,)
    assert sent_observation["observation/state"].dtype == np.float32
    np.testing.assert_allclose(
        sent_observation["observation/state"][3:9],
        [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        atol=1e-6,
    )
    np.testing.assert_array_equal(sent_observation["observation/state"][9:31], _observation().hand_joint_positions)
    assert sent_observation["observation/state"][31] == 0.0
    np.testing.assert_array_equal(sent_observation["observation/image"], _observation().head_image)
    np.testing.assert_array_equal(sent_observation["observation/wrist_image"], _observation().right_hand_image)
    assert sent_observation["prompt"] == "pick up the apple"

    assert len(robot.commands) == 2
    for position, rotation, hand_joints in robot.commands:
        np.testing.assert_allclose(position, [0.45, -0.1, 0.65], atol=1e-7)
        np.testing.assert_allclose(rotation, _rotation_z(-np.pi / 3), atol=1e-6)
        np.testing.assert_array_equal(hand_joints, np.linspace(-1.0, 1.0, 22, dtype=np.float32))
    assert robot.hold_calls == 1
    assert robot.emergency_stop_calls == 0
    assert robot.close_calls == 1
    np.testing.assert_allclose(clock.sleeps, [1.0 / 30.0, 1.0 / 30.0], atol=1e-12)


def test_client_is_read_only_without_enable_motion():
    policy = FakePolicy(_action_chunk(horizon=1))
    robot = FakeHardware()
    client = real_client.SharpaRealClient(
        policy,
        robot,
        real_client.ClientConfig(prompt="test", execute_steps=1, max_steps=1),
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )

    assert client.run() == 1
    assert robot.commands == []
    assert robot.hold_calls == 0
    assert robot.close_calls == 1


@pytest.mark.parametrize(
    ("key", "value", "expected_message"),
    [
        ("action_dim", 31, r"action_dim: expected 32, got 31"),
        (
            "action_semantics",
            "delta_ee_pose",
            r"action_semantics: expected .*absolute_ee_pose.* got 'delta_ee_pose'",
        ),
    ],
)
def test_client_rejects_incompatible_server_metadata(key, value, expected_message):
    metadata = _metadata()
    metadata[key] = value

    with pytest.raises(ValueError, match=expected_message):
        real_client.SharpaRealClient(
            FakePolicy(_action_chunk(), metadata),
            FakeHardware(),
            real_client.ClientConfig(prompt="test", execute_steps=1, max_steps=1),
        )


def test_client_rejects_execute_steps_larger_than_returned_horizon_and_stops():
    policy = FakePolicy(_action_chunk(horizon=2))
    robot = FakeHardware()
    client = real_client.SharpaRealClient(
        policy,
        robot,
        real_client.ClientConfig(
            prompt="test",
            execute_steps=3,
            max_steps=3,
            enable_motion=True,
        ),
    )

    with pytest.raises(ValueError, match=r"execute_steps=3.*H=2"):
        client.run()

    assert robot.commands == []
    assert robot.emergency_stop_calls == 1
    assert robot.hold_calls == 0
    assert robot.close_calls == 1


def test_client_validates_entire_action_block_before_commanding_hardware():
    actions = _action_chunk(horizon=2)
    actions[1, 3:9] = 0.0
    policy = FakePolicy(actions)
    robot = FakeHardware()
    client = real_client.SharpaRealClient(
        policy,
        robot,
        real_client.ClientConfig(
            prompt="test",
            execute_steps=2,
            max_steps=2,
            enable_motion=True,
        ),
    )

    with pytest.raises(ValueError, match="near-zero norm"):
        client.run()

    assert robot.commands == []
    assert robot.emergency_stop_calls == 1
    assert robot.close_calls == 1


def test_policy_reset_failure_stops_and_closes_hardware():
    class ResetFailPolicy(FakePolicy):
        def reset(self) -> None:
            raise RuntimeError("reset failed")

    robot = FakeHardware()
    client = real_client.SharpaRealClient(
        ResetFailPolicy(_action_chunk(horizon=1)),
        robot,
        real_client.ClientConfig(
            prompt="test",
            execute_steps=1,
            max_steps=1,
            enable_motion=True,
        ),
    )

    with pytest.raises(RuntimeError, match="reset failed"):
        client.run()

    assert robot.emergency_stop_calls == 1
    assert robot.close_calls == 1


def test_inference_timeout_stops_and_closes_hardware():
    class TimeoutPolicy(FakePolicy):
        def infer(self, observation: dict) -> dict:
            raise TimeoutError("inference timed out")

    robot = FakeHardware()
    client = real_client.SharpaRealClient(
        TimeoutPolicy(_action_chunk(horizon=1)),
        robot,
        real_client.ClientConfig(
            prompt="test",
            execute_steps=1,
            max_steps=1,
            enable_motion=True,
        ),
    )

    with pytest.raises(TimeoutError, match="inference timed out"):
        client.run()

    assert robot.commands == []
    assert robot.emergency_stop_calls == 1
    assert robot.close_calls == 1


def test_hold_failure_escalates_to_emergency_stop():
    class HoldFailHardware(FakeHardware):
        def hold(self) -> None:
            self.hold_calls += 1
            raise RuntimeError("hold failed")

    robot = HoldFailHardware()
    client = real_client.SharpaRealClient(
        FakePolicy(_action_chunk(horizon=1)),
        robot,
        real_client.ClientConfig(
            prompt="test",
            execute_steps=1,
            max_steps=1,
            enable_motion=True,
        ),
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )

    with pytest.raises(RuntimeError, match="hold failed"):
        client.run()

    assert robot.hold_calls == 1
    assert robot.emergency_stop_calls == 1
    assert robot.close_calls == 1


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros((2, 31), dtype=np.float32),
        np.zeros((0, 32), dtype=np.float32),
        np.zeros((32,), dtype=np.float32),
        np.full((1, 32), np.nan, dtype=np.float32),
    ],
)
def test_extract_action_chunk_rejects_invalid_responses(actions):
    with pytest.raises((ValueError, TypeError)):
        real_client.extract_action_chunk({"actions": actions})


def test_current_basic_task_rejects_nonzero_observation_skill():
    observation = _observation()
    observation = hardware.HardwareObservation(
        ee_position=observation.ee_position,
        ee_rotation_matrix=observation.ee_rotation_matrix,
        hand_joint_positions=observation.hand_joint_positions,
        head_image=observation.head_image,
        right_hand_image=observation.right_hand_image,
        skill_active=1.0,
    )

    with pytest.raises(ValueError, match="must be 0 for the current basic-task checkpoint"):
        real_client.build_policy_observation(observation, "test")


@pytest.mark.parametrize("skill_score", [-0.01, 1.01])
def test_decode_action_rejects_skill_score_outside_probability_range(skill_score):
    action = _action_chunk(horizon=1, skill_score=skill_score)[0]

    with pytest.raises(ValueError, match=r"skill_score must be in \[0, 1\]"):
        real_client.decode_action(action)


def test_client_handles_multiple_chunks_and_final_short_block():
    policy = FakePolicy(_action_chunk(horizon=3))
    robot = FakeHardware()
    clock = FakeClock()
    client = real_client.SharpaRealClient(
        policy,
        robot,
        real_client.ClientConfig(
            prompt="test",
            execute_steps=2,
            max_steps=5,
            enable_motion=True,
        ),
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )

    assert client.run() == 5
    assert len(policy.observations) == 3
    assert len(robot.commands) == 5
    assert len(clock.sleeps) == 5


def test_close_failure_is_not_reported_as_success():
    class CloseFailHardware(FakeHardware):
        def close(self) -> None:
            self.close_calls += 1
            raise RuntimeError("close failed")

    robot = CloseFailHardware()
    client = real_client.SharpaRealClient(
        FakePolicy(_action_chunk(horizon=1)),
        robot,
        real_client.ClientConfig(prompt="test", execute_steps=1, max_steps=1),
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )

    with pytest.raises(RuntimeError, match="close failed"):
        client.run()


def test_main_rejects_bad_server_before_creating_hardware_and_closes_policy(monkeypatch):
    class BadServerPolicy:
        def __init__(self):
            self.close_calls = 0

        def get_server_metadata(self):
            metadata = _metadata()
            metadata["action_semantics"] = "delta_ee_pose"
            return metadata

        def close(self):
            self.close_calls += 1

    policy = BadServerPolicy()
    hardware_factory_calls = []
    monkeypatch.setattr(
        real_client.websocket_client_policy,
        "WebsocketClientPolicy",
        lambda **_kwargs: policy,
    )
    monkeypatch.setattr(
        hardware,
        "create_hardware",
        lambda config_path: hardware_factory_calls.append(config_path),
    )
    monkeypatch.setattr(real_client.signal, "signal", lambda *_args: None)

    with pytest.raises(ValueError, match="action_semantics"):
        real_client.main(
            [
                "--inference-timeout-seconds",
                "5",
                "--prompt",
                "test",
                "--execute-steps",
                "1",
                "--max-steps",
                "1",
            ]
        )

    assert hardware_factory_calls == []
    assert policy.close_calls == 1
