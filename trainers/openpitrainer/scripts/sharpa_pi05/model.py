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

from bbox import COORDS, LEGACY_QUERY_IDS, LOC_BINS, LOC_START


@struct.dataclass
class SharpaObservation(base.Observation):
    action_valid: object = None
    bbox_bins: object = None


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


def isolate_bbox_attention(mask, prefix_length, block_lengths):
    """Box tokens see the observation and their own causal history only."""
    token = jnp.arange(mask.shape[-1]) - prefix_length
    ends = jnp.asarray(np.cumsum(block_lengths))
    groups = jnp.sum(token[:, None] >= ends, axis=-1)
    groups = jnp.where((token >= 0) & (token < ends[-1]), groups, -1)
    return mask & ((groups[None, :] < 0) | (groups[:, None] == groups[None, :]))


def bbox_metrics(logits, targets):
    valid = targets >= 0
    indices = jnp.maximum(targets, 0)[..., None]
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    errors = -jnp.take_along_axis(log_probs, indices, axis=-1)[..., 0]
    count = jnp.sum(valid)
    denominator = jnp.maximum(count, 1)
    return {
        "bbox_ce": jnp.sum(jnp.where(valid, errors, 0)) / denominator,
        "bbox_token_accuracy": jnp.sum(valid & (jnp.argmax(logits, axis=-1) == targets)) / denominator,
        "bbox_boxes": count.astype(jnp.float32) / COORDS,
    }


class SharpaPi0(pi0.Pi0):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.bbox_loss_weight = config.bbox_loss_weight
        self.bbox_query_token_ids = tuple(tuple(query) for query in config.bbox_query_token_ids)
        self.bbox_block_lengths = tuple(len(query) + COORDS - 1 for query in self.bbox_query_token_ids)

    def compute_loss(self, rng, observation, actions, *, train=False):
        action_loss, metrics = self._loss_terms(rng, observation, actions, train=train)
        return action_loss + self.bbox_loss_weight * metrics["bbox_ce"] if metrics else action_loss

    def compute_loss_with_metrics(self, rng, observation, actions, *, train=False):
        action_loss, metrics = self._loss_terms(rng, observation, actions, train=train)
        action_mean = jnp.mean(action_loss)
        return action_mean + self.bbox_loss_weight * metrics["bbox_ce"], {"loss_action": action_mean, **metrics}

    def _bbox_embeddings(self, targets):
        history = LOC_START + jnp.maximum(targets[..., :-1], 0)
        parts = []
        for slot, query in enumerate(self.bbox_query_token_ids):
            parts.append(jnp.broadcast_to(jnp.asarray(query), (targets.shape[0], len(query))))
            parts.append(history[:, slot])
        inputs = jnp.concatenate(parts, axis=-1)
        return self.PaliGemma.llm(inputs, method="embed")

    def _bbox_logits(self, hidden):
        # The last query token predicts the first coordinate. The three
        # teacher-forced coordinates predict the three subsequent positions.
        ends = np.cumsum(self.bbox_block_lengths)
        observed = jnp.take(hidden, jnp.asarray(ends[:, None] - COORDS + np.arange(COORDS)), axis=1)
        tokens = LOC_START + jnp.arange(LOC_BINS, dtype=jnp.int32)[None, :]
        locations = self.PaliGemma.llm(tokens, method="embed")[0]
        # Tied LM output projection over the valid coordinate-token vocabulary.
        # Gemma's input embedding method also applies sqrt(width), so undo it here.
        logits = jnp.einsum("bscd,kd->bsck", observed.astype(jnp.float32), locations.astype(jnp.float32))
        return logits * hidden.shape[-1] ** -0.5

    def _loss_terms(self, rng, observation, actions, *, train):
        valid = observation.action_valid
        if valid is None or valid.shape != actions.shape[:2] or actions.shape[-1] != 58:
            raise ValueError("Expected 58-D actions and [B,H] action_valid")
        targets = observation.bbox_bins if self.bbox_loss_weight else None
        expected_boxes = (len(actions), len(self.bbox_query_token_ids), COORDS)
        if self.bbox_loss_weight and (targets is None or targets.shape != expected_boxes):
            raise ValueError(f"BBox supervision requires {expected_boxes} coordinate bins")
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
        prefix_length = pt.shape[1]
        if targets is not None:
            box_tokens = self._bbox_embeddings(targets)
            pt = jnp.concatenate([pt, box_tokens], axis=1)
            pm = jnp.concatenate([pm, jnp.ones(box_tokens.shape[:2], dtype=bool)], axis=1)
            pa = jnp.concatenate([pa, jnp.ones(box_tokens.shape[1], dtype=bool)])
        inputs = jnp.concatenate([pm, sm], axis=1)
        ar = jnp.concatenate([pa, sa], axis=0)
        mask = pi0.make_attn_mask(inputs, ar)
        positions = jnp.cumsum(inputs, axis=1) - 1
        if targets is not None:
            mask = isolate_bbox_attention(mask, prefix_length, self.bbox_block_lengths)
            # Preserve the action RoPE positions from the bbox-free inference path.
            positions = positions.at[:, pt.shape[1]:].add(prefix_length - pt.shape[1])
        (prefix, suffix), _ = self.PaliGemma.llm(
            [pt, st],
            mask=mask,
            positions=positions,
            adarms_cond=[None, cond],
        )
        vt = self.action_out_proj(suffix[:, -self.action_horizon :])
        loss = jnp.mean(jnp.square(vt - ut), axis=-1)
        metrics = {} if targets is None else bbox_metrics(
            self._bbox_logits(prefix[:, prefix_length:]), targets
        )
        return global_masked_loss(loss, keep), metrics


@dataclasses.dataclass(frozen=True)
class SharpaConfig(pi0_config.Pi0Config):
    action_dim: int = 58
    pi05: bool = True
    max_token_len: int = 512
    train_time_rtc_max_delay: int = 10
    bbox_loss_weight: float = 0.0
    bbox_query_token_ids: tuple[tuple[int, ...], ...] = LEGACY_QUERY_IDS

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
