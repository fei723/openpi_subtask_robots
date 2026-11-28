"""Exercise the actual multimodal transformer with mixed box/point queries."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from model import SharpaConfig, SharpaObservation
from openpi.models import pi0


def test_geometry_supervision_backpropagates_without_leaking_into_actions(monkeypatch):
    original = pi0._siglip.Module

    def tiny_image_encoder(*args, **kwargs):
        kwargs.update(variant=None, width=32, depth=1, mlp_dim=64, num_heads=2,
                      patch_size=(32, 32))
        return original(*args, **kwargs)

    monkeypatch.setattr(pi0._siglip, "Module", tiny_image_encoder)
    config = SharpaConfig(paligemma_variant="dummy", action_expert_variant="dummy",
        action_horizon=12, max_token_len=16, dtype="float32", gradient_checkpointing=True,
        bbox_loss_weight=.05, affordance_loss_weight=.05, bbox_camera="head_color",
        bbox_query_token_ids=tuple((30+i,) for i in range(10)),
        bbox_query_coord_counts=(4,)*5+(2,)*5)
    model = config.create(jax.random.key(0))
    targets = jnp.full((1,10,4),100).at[:,5:,2:].set(-1)
    observation = SharpaObservation(**vars(config.fake_obs()),
        action_valid=jnp.ones((1,12),bool), bbox_bins=targets)
    actions = config.fake_act()
    evaluate = nnx.jit(lambda m, o: m.compute_loss_with_metrics(jax.random.key(1), o, actions, train=False))
    loss, metrics = evaluate(model, observation)
    changed = observation.replace(bbox_bins=jnp.where(targets>=0,800,-1))
    _, different = evaluate(model, changed)
    np.testing.assert_allclose(metrics['loss_action'],different['loss_action'],rtol=1e-6,atol=1e-6)
    assert not np.isclose(metrics['affordance_ce'],different['affordance_ce'])
    value_grad = nnx.jit(nnx.value_and_grad(lambda m: m.compute_loss_with_metrics(
        jax.random.key(2),observation,actions,train=True)[0]))
    value, grads = value_grad(model)
    assert np.isfinite(float(loss)) and np.isfinite(float(value))
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(grads))
    assert any(bool(jnp.any(leaf != 0)) for leaf in jax.tree.leaves(grads))
    result = nnx.jit(lambda m: m.sample_actions(jax.random.key(3),observation,num_steps=2))(model)
    assert result.shape == (1,12,58) and bool(jnp.isfinite(result).all())
