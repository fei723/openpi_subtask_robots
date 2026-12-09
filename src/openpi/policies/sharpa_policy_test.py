import numpy as np
import pytest

from openpi.models import model as _model
from openpi.policies import sharpa_policy


def _rotation_x(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cosine, -sine],
            [0.0, sine, cosine],
        ],
        dtype=np.float32,
    )


def _rotation_y(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array(
        [
            [cosine, 0.0, sine],
            [0.0, 1.0, 0.0],
            [-sine, 0.0, cosine],
        ],
        dtype=np.float32,
    )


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


def _make_state(
    position: np.ndarray | None = None,
    rotation: np.ndarray | None = None,
    *,
    skill_active: float = 0.0,
) -> np.ndarray:
    state = np.zeros(sharpa_policy.STATE_DIM, dtype=np.float32)
    state[:3] = np.zeros(3, dtype=np.float32) if position is None else position
    state[3:9] = sharpa_policy.matrix_to_rotation_6d(np.eye(3, dtype=np.float32) if rotation is None else rotation)
    state[9:31] = np.linspace(-0.5, 0.5, 22, dtype=np.float32)
    state[31] = skill_active
    return state


def _make_absolute_actions(horizon: int) -> np.ndarray:
    actions = np.zeros((horizon, sharpa_policy.STATE_DIM), dtype=np.float32)
    for index in range(horizon):
        actions[index, :3] = np.array(
            [0.3 + 0.02 * index, -0.4 + 0.03 * index, 0.7 - 0.01 * index],
            dtype=np.float32,
        )
        rotation = _rotation_z(-0.17 * index) @ _rotation_x(0.1 + 0.03 * index)
        actions[index, 3:9] = sharpa_policy.matrix_to_rotation_6d(rotation)
        actions[index, 9:31] = np.linspace(-1.0, 1.0, 22, dtype=np.float32) + index
        actions[index, 31] = float(index >= horizon // 2)
    return actions


def test_rotation_6d_uses_trex_column_convention():
    rotation = _rotation_z(np.pi / 2)

    encoded = sharpa_policy.matrix_to_rotation_6d(rotation)

    np.testing.assert_allclose(encoded, [0.0, 1.0, 0.0, -1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(sharpa_policy.rotation_6d_to_matrix(encoded), rotation, atol=1e-6)


def test_absolute_local_roundtrip_preserves_hand_and_skill():
    state = _make_state(
        position=np.array([0.8, -0.2, 1.1], dtype=np.float32),
        rotation=_rotation_z(0.7) @ _rotation_y(-0.4),
        skill_active=1.0,
    )
    absolute_actions = _make_absolute_actions(horizon=5)

    local_actions = sharpa_policy.absolute_actions_to_local(state, absolute_actions)
    reconstructed = sharpa_policy.local_actions_to_absolute(state, local_actions)

    np.testing.assert_array_equal(local_actions[:, 9:], absolute_actions[:, 9:])
    np.testing.assert_array_equal(reconstructed[:, 9:], absolute_actions[:, 9:])
    np.testing.assert_allclose(reconstructed[:, :9], absolute_actions[:, :9], atol=2e-6)


def test_local_translation_and_rotation_use_anchor_ee_frame():
    anchor_rotation = _rotation_z(np.pi / 2)
    state = _make_state(
        position=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        rotation=anchor_rotation,
    )
    absolute_actions = _make_absolute_actions(horizon=1)
    absolute_actions[0, :3] = state[:3] + np.array([1.0, 0.0, 0.0], dtype=np.float32)
    target_rotation = anchor_rotation @ _rotation_x(0.3)
    absolute_actions[0, 3:9] = sharpa_policy.matrix_to_rotation_6d(target_rotation)

    local_actions = sharpa_policy.absolute_actions_to_local(state, absolute_actions)

    # World +X points toward local -Y after a +90 degree rotation around Z.
    np.testing.assert_allclose(local_actions[0, :3], [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        sharpa_policy.rotation_6d_to_matrix(local_actions[0, 3:9]),
        _rotation_x(0.3),
        atol=1e-6,
    )


def test_sharpa_inputs_maps_images_and_converts_actions():
    state = _make_state(
        position=np.array([0.2, -0.3, 0.6], dtype=np.float32),
        rotation=_rotation_y(0.4),
        skill_active=1.0,
    )
    actions = _make_absolute_actions(horizon=3)
    head_image = np.linspace(0.0, 1.0, 3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    right_hand_image = np.arange(6 * 7 * 3, dtype=np.uint8).reshape(6, 7, 3)

    result = sharpa_policy.SharpaInputs(_model.ModelType.PI05)(
        {
            "observation/state": state,
            "observation/image": head_image,
            "observation/wrist_image": right_hand_image,
            "actions": actions,
            "prompt": b"pick up the object",
        }
    )

    assert set(result["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    expected_head = np.rint(np.moveaxis(head_image, 0, -1) * 255.0).astype(np.uint8)
    np.testing.assert_array_equal(result["image"]["base_0_rgb"], expected_head)
    np.testing.assert_array_equal(result["image"]["left_wrist_0_rgb"], np.zeros_like(expected_head))
    np.testing.assert_array_equal(result["image"]["right_wrist_0_rgb"], right_hand_image)
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.False_,
        "right_wrist_0_rgb": np.True_,
    }
    assert result["prompt"] == "pick up the object"
    assert result["state"].shape == (32,)
    assert result["state"].dtype == np.float32
    np.testing.assert_allclose(
        result["actions"],
        sharpa_policy.absolute_actions_to_local(state, actions),
        atol=1e-6,
    )


def test_sharpa_outputs_returns_full_actions_and_optional_trigger():
    state = _make_state(
        position=np.array([-0.2, 0.4, 0.8], dtype=np.float32),
        rotation=_rotation_z(-0.5) @ _rotation_x(0.2),
    )
    absolute_actions = _make_absolute_actions(horizon=3)
    absolute_actions[:, 31] = np.array([-0.2, 0.6, 1.2], dtype=np.float32)
    local_actions = sharpa_policy.absolute_actions_to_local(state, absolute_actions)

    result = sharpa_policy.SharpaOutputs()({"state": state, "actions": local_actions})
    thresholded = sharpa_policy.SharpaOutputs(skill_threshold=0.6)({"state": state, "actions": local_actions})

    assert set(result) == {"actions"}
    assert result["actions"].shape == (3, sharpa_policy.ACTION_DIM)
    assert result["actions"].dtype == np.float32
    np.testing.assert_allclose(
        result["actions"][:, : sharpa_policy.SKILL_INDEX],
        absolute_actions[:, : sharpa_policy.SKILL_INDEX],
        atol=2e-6,
    )
    np.testing.assert_allclose(
        result["actions"][:, sharpa_policy.SKILL_INDEX],
        np.array([0.0, 0.6, 1.0], dtype=np.float32),
    )
    assert set(thresholded) == {"actions", "skill_trigger"}
    np.testing.assert_array_equal(thresholded["skill_trigger"], [False, False, True])


@pytest.mark.parametrize(("key", "value"), [("state", 0.5), ("actions", 0.5)])
def test_sharpa_inputs_rejects_nonbinary_skill_labels(key, value):
    state = _make_state()
    actions = _make_absolute_actions(horizon=2)
    if key == "state":
        state[31] = value
    else:
        actions[0, 31] = value

    with pytest.raises(ValueError, match="binary 0/1"):
        sharpa_policy.SharpaInputs(_model.ModelType.PI05)(
            {
                "observation/state": state,
                "observation/image": np.zeros((4, 5, 3), dtype=np.uint8),
                "observation/wrist_image": np.zeros((4, 5, 3), dtype=np.uint8),
                "actions": actions,
            }
        )


@pytest.mark.parametrize(
    ("state_shape", "action_shape"),
    [
        ((31,), (2, 32)),
        ((1, 32), (2, 32)),
        ((32,), (32,)),
        ((32,), (2, 31)),
        ((32,), (2, 33)),
    ],
)
def test_se3_conversion_rejects_wrong_shapes(state_shape, action_shape):
    state = np.zeros(state_shape, dtype=np.float32)
    actions = np.zeros(action_shape, dtype=np.float32)

    with pytest.raises(ValueError, match=r"Expected (state|actions) shape"):
        sharpa_policy.absolute_actions_to_local(state, actions)


def test_sharpa_inputs_rejects_wrong_image_shape():
    with pytest.raises(ValueError, match="three channels"):
        sharpa_policy.SharpaInputs(_model.ModelType.PI0)(
            {
                "observation/state": _make_state(),
                "observation/image": np.zeros((4, 5, 1), dtype=np.uint8),
                "observation/wrist_image": np.zeros((4, 5, 3), dtype=np.uint8),
            }
        )


def test_rotation_6d_rejects_degenerate_columns():
    with pytest.raises(ValueError, match="collinear"):
        sharpa_policy.rotation_6d_to_matrix(np.array([1.0, 0.0, 0.0, 2.0, 0.0, 0.0]))
