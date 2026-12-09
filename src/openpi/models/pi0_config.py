import dataclasses
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import flax.nnx as nnx
    from openpi.models.pi0 import Pi0, Pi05Subtask

import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
# Lazy import nnx_utils inside methods to avoid triggering nnx import
if TYPE_CHECKING:
    import openpi.shared.nnx_utils as nnx_utils


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    # Training-time RTC: clean committed prefix, flow loss on the remaining suffix.
    rtc_enabled: bool = False
    rtc_max_delay: int = 16

    # Optional conditional action-loss mask for policies that delegate part of
    # the physical action to an atomic skill. When enabled, target skill values
    # above ``skill_action_active_threshold`` mask the half-open action range
    # [skill_action_mask_start, skill_action_mask_end). The skill dimension
    # itself must remain outside that range and is always supervised.
    skill_action_loss_mask: bool = False
    skill_action_index: int = 31
    skill_action_mask_start: int = 9
    skill_action_mask_end: int = 31
    # Sharpa fixes raw skill 0/1 to normalized -1/+1, so zero separates states.
    skill_action_active_threshold: float = 0.0

    pytorch_compile_mode: str | None = "max-autotune"

    def __post_init__(self):
        if self.rtc_enabled and (not self.pi05 or not 0 <= self.rtc_max_delay < self.action_horizon):
            raise ValueError("RTC requires pi05=True and 0 <= rtc_max_delay < action_horizon")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]
        if self.skill_action_loss_mask:
            if not 0 <= self.skill_action_index < self.action_dim:
                raise ValueError(
                    f"skill_action_index must be in [0, {self.action_dim}), got {self.skill_action_index}."
                )
            if not 0 <= self.skill_action_mask_start < self.skill_action_mask_end <= self.action_dim:
                raise ValueError(
                    "skill action mask range must satisfy "
                    f"0 <= start < end <= {self.action_dim}, got "
                    f"[{self.skill_action_mask_start}, {self.skill_action_mask_end})."
                )
            if self.skill_action_mask_start <= self.skill_action_index < self.skill_action_mask_end:
                raise ValueError(
                    "The skill action dimension must remain supervised and cannot be inside the mask range."
                )

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        import flax.nnx as nnx
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> Any:
        """Returns the freeze filter based on the model config."""
        import flax.nnx as nnx
        import openpi.shared.nnx_utils as nnx_utils
        
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)


@dataclasses.dataclass(frozen=True)
class Pi05SubtaskConfig(Pi0Config):
    """Config for pi0.5 with subtask CE loss + flow-matching action loss.

    Same architecture as Pi0 with pi05=True, but uses a different model type
    so that the data pipeline produces token_ar_mask and token_loss_mask for
    joint subtask language-modeling training.
    """

    pi05: bool = True

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI05_SUBTASK

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi05Subtask":
        import flax.nnx as nnx
        from openpi.models.pi0 import Pi05Subtask

        return Pi05Subtask(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        obs_spec, action_spec = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            obs_spec = _model.Observation(
                images=obs_spec.images,
                image_masks=obs_spec.image_masks,
                state=obs_spec.state,
                tokenized_prompt=obs_spec.tokenized_prompt,
                tokenized_prompt_mask=obs_spec.tokenized_prompt_mask,
                token_ar_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                token_loss_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
            )
        return obs_spec, action_spec
