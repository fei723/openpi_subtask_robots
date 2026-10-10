"""62D Tianji + Sharpa boundary: left EE9/hand22, then right EE9/hand22.

State is measured, actions are commanded absolute end-effector targets (metres)
and hand angles (radians). Each end effector is converted relative to its own
measured frame at the chunk start. Rotation encoding is [R[:, 0], R[:, 1]].
"""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies.sharpa_policy import _parse_image
from openpi.policies.sharpa_policy import matrix_to_rotation_6d
from openpi.policies.sharpa_policy import rotation_6d_to_matrix

STATE_DIM = ACTION_DIM = 62
ROTATION_6D_INDICES = (*range(3, 9), *range(34, 40))
CAMERA_KEYS = {
    "base_0_rgb": "observation/image",
    "left_wrist_0_rgb": "observation/left_wrist_image",
    "right_wrist_0_rgb": "observation/right_wrist_image",
}
POLICY_METADATA = {
    "output_schema_version": 1,
    "embodiment": "tianji_sharpa_bimanual",
    "state_dim": STATE_DIM,
    "action_dim": ACTION_DIM,
    "action_layout": ["left_xyz3", "left_rot6d6", "left_hand22", "right_xyz3", "right_rot6d6", "right_hand22"],
    "action_semantics": "absolute_tcp_pose_absolute_hand_joints",
    "rotation_6d_convention": "column_pair",
    "skill_embedded_in_actions": False,
}


def validate_vector(values: np.ndarray, *, name: str = "state") -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1:] != (STATE_DIM,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite with final dimension {STATE_DIM}, got {values.shape}.")
    values = values.copy()
    for offset in (0, 31):
        rotation = rotation_6d_to_matrix(values[..., offset + 3 : offset + 9])
        values[..., offset + 3 : offset + 9] = matrix_to_rotation_6d(rotation)
    return values


def transform_actions(state: np.ndarray, actions: np.ndarray, *, to_absolute: bool = False) -> np.ndarray:
    state = validate_vector(state)
    actions = validate_vector(actions, name="actions")
    if state.shape != (STATE_DIM,) or actions.ndim != 2:
        raise ValueError("Expected one (62,) state and an (H,62) action chunk.")
    result = actions.copy()
    for offset in (0, 31):
        pos = slice(offset, offset + 3)
        rot = slice(offset + 3, offset + 9)
        anchor = rotation_6d_to_matrix(state[rot])
        target = rotation_6d_to_matrix(actions[:, rot])
        if to_absolute:
            result[:, pos] = state[pos] + np.einsum("ij,hj->hi", anchor, actions[:, pos])
            rotation = anchor @ target
        else:
            result[:, pos] = np.einsum("ij,hj->hi", anchor.T, actions[:, pos] - state[pos])
            rotation = anchor.T @ target
        result[:, rot] = matrix_to_rotation_6d(rotation)
    return result


@dataclasses.dataclass(frozen=True)
class TianjiSharpaInputs(transforms.DataTransformFn):
    model_type: _model.ModelType = _model.ModelType.PI05
    head_only: bool = False

    def __call__(self, data: dict) -> dict:
        if self.model_type is not _model.ModelType.PI05:
            raise ValueError("Tianji Sharpa configuration requires PI0.5.")
        state = validate_vector(data["observation/state"])
        if state.shape != (STATE_DIM,):
            raise ValueError(f"Expected one (62,) observation state, got {state.shape}.")
        images = {}
        masks = {}
        for target, source in CAMERA_KEYS.items():
            if self.head_only and target != "base_0_rgb":
                images[target] = np.zeros((224, 224, 3), dtype=np.uint8)
                masks[target] = np.False_
            else:
                images[target] = _parse_image(data[source], name=source)
                masks[target] = np.True_
        inputs = {
            "state": state,
            "image": images,
            "image_mask": masks,
        }
        if "actions" in data:
            inputs["actions"] = transform_actions(state, data["actions"])
        if "prompt" in data:
            prompt = data["prompt"]
            inputs["prompt"] = prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class TianjiSharpaOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": transform_actions(data["state"], data["actions"], to_absolute=True)}
