from collections.abc import Sequence
import logging
import os
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(
                model.sample_actions,
                static_argnames=("prefix_attention_schedule", "guidance_action_dim", "rtc_sample_mode", "return_prefix_features"),
            )
            self._rng = rng or jax.random.key(0)

    _REALTIME_FIELDS = (
        "prev_action_chunk",
        "prefix_attention_start",
        "prefix_attention_horizon",
        "prefix_attention_schedule",
        "max_guidance_weight",
        "guidance_action_dim",
        "guidance_action_mask",
        "rtc_sample_mode",
    )
    _SAMPLE_CONTROL_FIELDS = ("noise", "num_steps")

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        realtime_kwargs: dict[str, Any] = {}
        control_kwargs: dict[str, Any] = {}
        trained_prefix = inputs.pop("action_prefix", None)
        prefix_length = inputs.pop("prefix_length", 0)
        if isinstance(inputs, dict):
            for key in self._REALTIME_FIELDS:
                if key in inputs:
                    realtime_kwargs[key] = inputs.pop(key)
            for key in self._SAMPLE_CONTROL_FIELDS:
                if key in inputs:
                    control_kwargs[key] = inputs.pop(key)
        # Normalize the previous chunk with exactly the same input pipeline as
        # training actions before it reaches the guidance sampler.
        prev_raw = realtime_kwargs.pop("prev_action_chunk", None)
        if trained_prefix is not None:
            if self._is_pytorch_model or realtime_kwargs or prev_raw is not None:
                raise ValueError("A trained RTC prefix requires the JAX trained sampler")
            inputs["actions"] = np.asarray(trained_prefix, dtype=np.float32)
        if prev_raw is not None and isinstance(inputs, dict):
            inputs["actions"] = np.asarray(prev_raw, dtype=np.float32)
        inputs = self._input_transform(inputs)
        if trained_prefix is not None:
            trained_prefix = inputs.pop("actions")
        if prev_raw is not None and isinstance(inputs, dict) and "actions" in inputs:
            realtime_kwargs["prev_action_chunk"] = inputs.pop("actions")
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if trained_prefix is not None:
            sample_kwargs["action_prefix"] = jnp.asarray(trained_prefix)[None, ...]
            sample_kwargs["prefix_length"] = prefix_length
        if "num_steps" in control_kwargs:
            sample_kwargs["num_steps"] = int(control_kwargs["num_steps"])
        if noise is None and "noise" in control_kwargs:
            noise = np.asarray(control_kwargs["noise"], dtype=np.float32)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        if realtime_kwargs and not self._is_pytorch_model:
            realtime_kwargs.setdefault("rtc_sample_mode", os.environ.get("OPENPI_RTC_SAMPLE_MODE", "guidance"))
            prev = realtime_kwargs.get("prev_action_chunk")
            if prev is not None:
                prev = np.asarray(prev, dtype=np.float32)
                if prev.ndim == 2:
                    prev = prev[None, ...]
                realtime_kwargs["prev_action_chunk"] = jnp.asarray(prev)
            action_mask = realtime_kwargs.get("guidance_action_mask")
            if action_mask is not None:
                realtime_kwargs["guidance_action_mask"] = jnp.asarray(
                    np.asarray(action_mask, dtype=np.float32)
                )
            sample_kwargs.update(realtime_kwargs)

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        capture = getattr(self, "rl_capture", False)
        if capture:
            if self._is_pytorch_model:
                raise ValueError("RL final prefix capture currently requires JAX Pi0")
            sample_kwargs["return_prefix_features"] = True
        sampled = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
        if capture:
            sampled, features, valid = sampled
            self.rl_features = (np.asarray(features[0], dtype=np.float32), np.asarray(valid[0], dtype=bool))
        outputs = {"state": inputs["state"], "actions": sampled}
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
