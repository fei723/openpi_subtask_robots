"""58-D pi05 with global valid-target normalization and trained RTC."""

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct, traverse_util
from openpi.models import model as base
from openpi.models import pi0, pi0_config
from openpi.training import weight_loaders


@struct.dataclass
class SharpaObservation(base.Observation):
    action_valid: object = None


def global_masked_loss(per_action_loss, valid):
    """Native trainer mean() yields sum(valid*loss)/sum(valid) over GLOBAL batch.

    Each per-action loss already averages all 58 physical dimensions. All
    actions have the same dimension count, so this equals valid-element MSE.
    JAX jit NamedSharding executes this sum over global (not local-device) arrays.
    """
    valid = valid.astype(jnp.bool_)
    return jnp.where(valid, per_action_loss, 0) * (valid.size / jnp.maximum(jnp.sum(valid), 1))


def rtc_masks(valid, delay):
    delay = jnp.minimum(delay, jnp.maximum(jnp.sum(valid, axis=-1) - 1, 0))
    prefix = jnp.arange(valid.shape[-1]) < delay[..., None]
    return prefix, valid & ~prefix


class SharpaPi0(pi0.Pi0):
    def compute_loss(self, rng, observation, actions, *, train=False):
        valid = observation.action_valid
        if valid is None or valid.shape != actions.shape[:2] or actions.shape[-1] != 58:
            raise ValueError("Expected 58-D actions and [B,H] action_valid")
        prep_rng, noise_rng, time_rng, delay_rng = jax.random.split(rng, 4)
        observation = base.preprocess_observation(prep_rng, observation, train=train)
        shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, shape) * 0.999 + 0.001
        xt = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
        ut = noise - actions
        keep = valid
        if train and self.train_time_rtc_max_delay > 0:
            delay = jax.random.randint(delay_rng, shape, 0, self.train_time_rtc_max_delay + 1)
            prefix, keep = rtc_masks(valid, delay)
            time = jnp.where(prefix, 0.0, time[..., None])
            xt = jnp.where(prefix[..., None], actions, xt)
        pt, pm, pa = self.embed_prefix(observation)
        st, sm, sa, cond = self.embed_suffix(observation, xt, time)
        inputs = jnp.concatenate([pm, sm], axis=1)
        ar = jnp.concatenate([pa, sa], axis=0)
        (_, suffix), _ = self.PaliGemma.llm(
            [pt, st],
            mask=pi0.make_attn_mask(inputs, ar),
            positions=jnp.cumsum(inputs, axis=1) - 1,
            adarms_cond=[None, cond],
        )
        vt = self.action_out_proj(suffix[:, -self.action_horizon :])
        loss = jnp.mean(jnp.square(vt - ut), axis=-1)
        return global_masked_loss(loss, keep)


@dataclasses.dataclass(frozen=True)
class SharpaConfig(pi0_config.Pi0Config):
    action_dim: int = 58
    pi05: bool = True
    max_token_len: int = 512
    train_time_rtc_max_delay: int = 10

    def create(self, rng):
        return SharpaPi0(self, rngs=nnx.Rngs(rng))


def expand_projection_weights(loaded, reference):
    flat = traverse_util.flatten_dict(loaded, sep="/")
    ref = traverse_util.flatten_dict(reference, sep="/")
    if flat.keys() != ref.keys():
        raise ValueError("Pretrained parameter keys mismatch")
    allowed = {
        "action_in_proj/kernel": 0,
        "action_out_proj/kernel": 1,
        "action_out_proj/bias": 0,
    }
    for key, value in flat.items():
        target = ref[key]
        if value.shape == target.shape:
            continue
        # Flax NNX pure dictionaries can append /value depending on version.
        normalized = key.removesuffix("/value")
        if normalized not in allowed:
            raise ValueError(
                f"Unexpected pretrained shape mismatch {key}: {value.shape} -> {target.shape}"
            )
        axis = allowed[normalized]
        expected = list(value.shape)
        if expected[axis] != 32:
            raise ValueError(f"Expected pretrained action_dim32: {key}")
        expected[axis] = 58
        if tuple(expected) != target.shape:
            raise ValueError(f"Invalid target shape: {key}")
        result = np.zeros(target.shape, dtype=target.dtype)
        slices = tuple(slice(0, s) for s in value.shape)
        result[slices] = value
        flat[key] = result
    return traverse_util.unflatten_dict(flat, sep="/")


@dataclasses.dataclass(frozen=True)
class SharpaWeightLoader:
    params_path: str

    def load(self, params):
        loaded = weight_loaders.CheckpointWeightLoader(self.params_path).load(params)
        return expand_projection_weights(loaded, params)
