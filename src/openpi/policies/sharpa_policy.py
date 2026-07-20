"""Input and output transforms for the single-arm Sharpa policy.

The canonical policy state and action layout is 32-dimensional::

    [ee_position(3), ee_rotation_6d(6), hand_joints(22), skill(1)]

The first 31 action dimensions are physical controller targets; the final
dimension is the skill score.  The policy server returns all 32 dimensions in
the ``actions`` array, and the robot client is responsible for separating the
physical prefix from the skill score.

The dataset stores absolute end-effector targets.  The model is trained on an
SE(3) action relative to the end-effector pose at the start of the action
chunk.  Hand targets and the skill channel remain absolute.

Rotation 6D uses the T-Rex column convention: the first two columns of a
rotation matrix are concatenated, i.e. ``[R[:, 0], R[:, 1]]``.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

STATE_DIM = 32
ACTION_DIM = 32
PHYSICAL_ACTION_DIM = 31
ROTATION_6D_INDICES = tuple(range(3, 9))
SKILL_INDEX = 31
_ROTATION_EPS = 1e-8


def rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Convert T-Rex column-convention rotation 6D vectors to matrices.

    The first and second three-vectors represent the first and second matrix
    columns.  Gram--Schmidt orthogonalization projects model predictions onto
    SO(3).
    """

    rotation_6d = np.asarray(rotation_6d)
    if rotation_6d.shape[-1:] != (6,):
        raise ValueError(f"Expected rotation 6D with last dimension 6, got {rotation_6d.shape}.")
    if not np.issubdtype(rotation_6d.dtype, np.number):
        raise TypeError(f"Expected a numeric rotation 6D array, got {rotation_6d.dtype}.")
    if not np.all(np.isfinite(rotation_6d)):
        raise ValueError("Rotation 6D contains NaN or Inf.")

    dtype = np.result_type(rotation_6d.dtype, np.float32)
    rotation_6d = rotation_6d.astype(dtype, copy=False)
    first = rotation_6d[..., :3]
    second = rotation_6d[..., 3:]

    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm <= _ROTATION_EPS):
        raise ValueError("The first rotation 6D column has near-zero norm.")
    first = first / first_norm

    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm <= _ROTATION_EPS):
        raise ValueError("The two rotation 6D columns are collinear or degenerate.")
    second = second / second_norm

    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Encode rotation matrices using concatenated first and second columns."""

    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices with shape (..., 3, 3), got {matrix.shape}.")
    if not np.issubdtype(matrix.dtype, np.number):
        raise TypeError(f"Expected a numeric rotation matrix array, got {matrix.dtype}.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Rotation matrix contains NaN or Inf.")

    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def absolute_actions_to_local(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Express absolute EE targets in the current state's local EE frame.

    Args:
        state: Current absolute 32D state, which anchors the whole chunk.
        actions: Absolute action chunk with shape ``(H, 32)``.

    Returns:
        A copy of ``actions`` whose first nine dimensions are local SE(3).
        Hand and skill dimensions are unchanged.
    """

    state, actions = _validate_state_and_actions(state, actions)
    anchor_position = state[:3]
    anchor_rotation = rotation_6d_to_matrix(state[3:9])

    target_position = actions[..., :3]
    target_rotation = rotation_6d_to_matrix(actions[..., 3:9])
    local_position = np.einsum("ij,...j->...i", anchor_rotation.T, target_position - anchor_position)
    local_rotation = np.einsum("ij,...jk->...ik", anchor_rotation.T, target_rotation)

    result = actions.copy()
    result[..., :3] = local_position
    result[..., 3:9] = matrix_to_rotation_6d(local_rotation)
    return result


def local_actions_to_absolute(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Invert :func:`absolute_actions_to_local` for an entire action chunk."""

    state, actions = _validate_state_and_actions(state, actions)
    anchor_position = state[:3]
    anchor_rotation = rotation_6d_to_matrix(state[3:9])

    local_position = actions[..., :3]
    local_rotation = rotation_6d_to_matrix(actions[..., 3:9])
    target_position = anchor_position + np.einsum("ij,...j->...i", anchor_rotation, local_position)
    target_rotation = np.einsum("ij,...jk->...ik", anchor_rotation, local_rotation)

    result = actions.copy()
    result[..., :3] = target_position
    result[..., 3:9] = matrix_to_rotation_6d(target_rotation)
    return result


def _validate_state_and_actions(state: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    state = np.asarray(state)
    actions = np.asarray(actions)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"Expected state shape ({STATE_DIM},), got {state.shape}.")
    if actions.ndim != 2 or actions.shape[-1] != ACTION_DIM:
        raise ValueError(f"Expected actions shape (H, {ACTION_DIM}), got {actions.shape}.")
    if not np.issubdtype(state.dtype, np.number) or not np.issubdtype(actions.dtype, np.number):
        raise TypeError("State and actions must be numeric arrays.")
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(actions)):
        raise ValueError("State or actions contain NaN or Inf.")

    dtype = np.result_type(state.dtype, actions.dtype, np.float32)
    return state.astype(dtype, copy=False), actions.astype(dtype, copy=False)


def _validate_binary_skill(values: np.ndarray, *, name: str) -> None:
    if not np.all((values == 0.0) | (values == 1.0)):
        raise ValueError(f"{name} must contain only binary 0/1 labels.")


def _parse_image(image: np.ndarray, *, name: str) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected {name} to be a 3D image, got shape {image.shape}.")

    if image.shape[-1] == 3:
        pass
    elif image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    else:
        raise ValueError(f"Expected {name} to have three channels, got shape {image.shape}.")

    if np.issubdtype(image.dtype, np.floating):
        if not np.all(np.isfinite(image)):
            raise ValueError(f"{name} contains NaN or Inf.")
        min_value = float(np.min(image))
        max_value = float(np.max(image))
        if min_value < 0.0 or max_value > 1.0:
            raise ValueError(f"Expected floating-point {name} values in [0, 1], got [{min_value}, {max_value}].")
        image = np.rint(image * 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise TypeError(f"Expected {name} to be uint8 or floating point, got {image.dtype}.")

    return image


@dataclasses.dataclass(frozen=True)
class SharpaInputs(transforms.DataTransformFn):
    """Convert repacked Sharpa observations and targets into model inputs."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        if self.model_type not in (_model.ModelType.PI0, _model.ModelType.PI05):
            raise ValueError(f"Unsupported model type for Sharpa: {self.model_type}.")

        if "observation/state" not in data:
            raise KeyError('Missing required key "observation/state".')
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (STATE_DIM,):
            raise ValueError(f"Expected observation/state shape ({STATE_DIM},), got {state.shape}.")
        if not np.all(np.isfinite(state)):
            raise ValueError("observation/state contains NaN or Inf.")
        _validate_binary_skill(state[SKILL_INDEX], name="observation/state skill_active")

        # Canonicalize the measured absolute orientation while preserving all
        # hand joints and the current skill-active state.
        state = state.copy()
        state[3:9] = matrix_to_rotation_6d(rotation_6d_to_matrix(state[3:9]))

        head_image = _parse_image(data["observation/image"], name="observation/image")
        right_hand_image = _parse_image(data["observation/wrist_image"], name="observation/wrist_image")
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": head_image,
                "left_wrist_0_rgb": np.zeros_like(head_image),
                "right_wrist_0_rgb": right_hand_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.False_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != ACTION_DIM:
                raise ValueError(f"Expected actions shape (H, {ACTION_DIM}), got {actions.shape}.")
            _validate_binary_skill(actions[..., SKILL_INDEX], name="actions skill_target")
            inputs["actions"] = absolute_actions_to_local(state, actions).astype(np.float32, copy=False)

        if "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt

        return inputs


@dataclasses.dataclass(frozen=True)
class SharpaOutputs(transforms.DataTransformFn):
    """Convert local model actions back to the canonical absolute 32D layout.

    The returned ``actions`` array keeps the skill score at ``SKILL_INDEX``;
    only that dimension is clipped to ``[0, 1]``.  ``skill_threshold`` is
    optional so deployment code can request a derived boolean
    ``skill_trigger`` sequence without changing the canonical action layout.
    """

    skill_threshold: float | None = None

    def __post_init__(self):
        if self.skill_threshold is not None and not 0.0 <= self.skill_threshold <= 1.0:
            raise ValueError(f"skill_threshold must be in [0, 1], got {self.skill_threshold}.")

    def __call__(self, data: dict) -> dict:
        if "state" not in data or "actions" not in data:
            raise KeyError('SharpaOutputs requires both "state" and "actions".')

        state = np.asarray(data["state"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.float32)
        absolute_actions = np.asarray(local_actions_to_absolute(state, actions), dtype=np.float32)
        absolute_actions = absolute_actions.copy()
        absolute_actions[..., SKILL_INDEX] = np.clip(absolute_actions[..., SKILL_INDEX], 0.0, 1.0)

        result = {"actions": absolute_actions}
        if self.skill_threshold is not None:
            result["skill_trigger"] = absolute_actions[..., SKILL_INDEX] > self.skill_threshold
        return result
