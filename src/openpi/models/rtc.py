"""RTC flow schedule in OpenPI's t=1 noise, t=0 clean convention."""

import jax.numpy as jnp


def prefix_mask(lengths, horizon):
    return jnp.arange(horizon)[None, :] < jnp.asarray(lengths)[..., None]


def training_schedule(actions, noise, time, lengths):
    known = prefix_mask(lengths, actions.shape[-2])
    times = jnp.where(known, 0.0, time[:, None])
    noisy = times[..., None] * noise + (1.0 - times[..., None]) * actions
    return noisy, times, ~known


def suffix_loss(per_step_loss, supervised):
    # The trainer averages over batch and horizon; retain equal sample weights
    # when different examples have different numbers of committed prefix steps.
    count = jnp.maximum(supervised.sum(axis=-1, keepdims=True), 1)
    return per_step_loss * supervised * per_step_loss.shape[-1] / count
