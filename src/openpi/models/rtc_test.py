import dataclasses

import flax.linen as nn
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import gemma
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.models import rtc


class TinyVision(nn.Module):
    @nn.compact
    def __call__(self, image, *, train=False):
        del train
        return nn.Dense(64)(image.mean(axis=(1, 2)))[:, None], None


@pytest.fixture
def tiny_model(monkeypatch):
    # Retain the real Gemma blocks, adaRMS, KV cache and action head; shrink only
    # vision and vocabulary so loss/backward/sampling run on CPU in seconds.
    monkeypatch.setattr(pi0._siglip, "Module", lambda **kwargs: TinyVision())  # noqa: SLF001
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 256)
    config = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        action_dim=62,
        action_horizon=8,
        max_token_len=8,
        rtc_enabled=True,
        rtc_max_delay=4,
    )
    return config, config.create(jax.random.key(4))


def test_clean_prefix_and_equal_sample_loss_weights():
    actions = jnp.arange(2 * 8 * 62, dtype=jnp.float32).reshape(2, 8, 62)
    noisy, times, supervised = rtc.training_schedule(
        actions, jnp.ones_like(actions), jnp.array([0.3, 0.7]), jnp.array([0, 4])
    )
    np.testing.assert_array_equal(noisy[1, :4], actions[1, :4])
    np.testing.assert_array_equal(times[1, :4], 0)
    loss = rtc.suffix_loss(jnp.ones((2, 8)), supervised)
    np.testing.assert_allclose(loss.mean(axis=-1), [1, 1])
    np.testing.assert_array_equal(loss[1, :4], 0)


@pytest.mark.parametrize("kwargs", [{"rtc_max_delay": 8}, {"rtc_max_delay": -1}, {"pi05": False}])
def test_invalid_rtc_config(kwargs):
    with pytest.raises(ValueError, match="RTC requires"):
        pi0_config.Pi0Config(**{"pi05": True, "action_horizon": 8, "rtc_enabled": True, **kwargs})


def test_real_attention_backward_and_committed_prefix(tiny_model):
    config, model = tiny_model
    obs, actions = config.fake_obs(2), config.fake_act(2)
    loss, grads = nnx.value_and_grad(lambda m: m.compute_loss(jax.random.key(0), obs, actions).mean())(model)
    assert np.isfinite(loss)
    leaves = jax.tree.leaves(grads)
    assert all(np.isfinite(value).all() for value in leaves)
    assert sum(float(jnp.sum(value**2)) for value in leaves) > 0
    prefix = jnp.ones((2, 8, 62)) * 0.3
    sample = jax.jit(model.sample_actions)(
        jax.random.key(3), obs, num_steps=2, action_prefix=prefix, prefix_length=jnp.array([0, 4])
    )
    assert sample.shape == (2, 8, 62)
    assert np.isfinite(sample).all()
    np.testing.assert_array_equal(sample[1, :4], prefix[1, :4])


def test_zero_delay_matches_ordinary_flow(tiny_model):
    config, model = tiny_model
    # Changing the mode does not add/remove parameters or change pretrained keys.
    ordinary = dataclasses.replace(config, rtc_enabled=False).create(jax.random.key(4))
    model.rtc_max_delay = 0
    obs, actions = config.fake_obs(1), config.fake_act(1)
    key = jax.random.key(13)
    np.testing.assert_allclose(
        model.compute_loss(key, obs, actions), ordinary.compute_loss(key, obs, actions), atol=2e-5, rtol=2e-5
    )
    np.testing.assert_allclose(
        model.sample_actions(key, obs, num_steps=2),
        ordinary.sample_actions(key, obs, num_steps=2),
        atol=2e-5,
        rtol=2e-5,
    )
