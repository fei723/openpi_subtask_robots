import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openpi.models import siglip
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies import tianji_sharpa_policy as adapter
from openpi.shared import tianji_sharpa as schema
from openpi.training.config import get_config
from openpi.training.weight_loaders import merge_action_dim_params


def state_fixture():
    state = np.zeros(62, dtype=np.float32)
    for offset, axis in ((0, "z"), (31, "x")):
        rotation = Rotation.from_euler(axis, 90, degrees=True).as_matrix()
        state[offset : offset + 3] = [1 + offset, 2, 3]
        state[offset + 3 : offset + 9] = np.concatenate((rotation[:, 0], rotation[:, 1]))
        state[offset + 9 : offset + 31] = np.arange(22) / 20 + offset / 10
    return state


def test_two_independent_tcp_frames_and_hand_preservation():
    state = state_fixture()
    targets = np.tile(state, (3, 1))
    targets[:, :3] += [1, 0, 0]
    targets[:, 31:34] += [0, 1, 0]
    targets[:, 9:31] += 0.1
    targets[:, 40:62] += 0.2
    local = adapter.transform_actions(state, targets)
    np.testing.assert_allclose(local[:, :3], np.tile([0, -1, 0], (3, 1)), atol=1e-6)
    np.testing.assert_allclose(local[:, 31:34], np.tile([0, 0, -1], (3, 1)), atol=1e-6)
    np.testing.assert_array_equal(local[:, 9:31], targets[:, 9:31])
    np.testing.assert_array_equal(local[:, 40:62], targets[:, 40:62])
    np.testing.assert_allclose(adapter.transform_actions(state, local, to_absolute=True), targets, atol=1e-6)
    np.testing.assert_allclose(local, schema.local_chunk(state, targets), atol=1e-6)


def test_all_three_rgb_views_enabled_and_no_skill_channel():
    state = state_fixture()
    data = {"observation/state": state, "actions": state[None], "prompt": b"test"}
    for i, key in enumerate(adapter.CAMERA_KEYS.values()):
        data[key] = np.full((8, 8, 3), i + 10, dtype=np.uint8)
    transformed = adapter.TianjiSharpaInputs()(data)
    assert transformed["actions"].shape == (1, 62)
    assert all(transformed["image_mask"].values())
    assert [image[0, 0, 0] for image in transformed["image"].values()] == [10, 11, 12]
    assert transformed["prompt"] == "test"
    np.testing.assert_allclose(adapter.TianjiSharpaOutputs()(transformed)["actions"], state[None], atol=1e-6)


@pytest.mark.parametrize("bad", [np.zeros(58), np.full(62, np.nan), np.zeros(62)])
def test_bad_dimensions_or_rotation_are_rejected(bad):
    with pytest.raises(ValueError, match="finite|rotation"):
        adapter.validate_vector(bad)


def test_only_incompatible_action_projections_are_reinitialized():
    reference = {
        "action_in_proj": {"kernel": jax.ShapeDtypeStruct((62, 4), jnp.float32)},
        "action_out_proj": {"kernel": jax.ShapeDtypeStruct((4, 62), jnp.float32)},
        "PaliGemma": {"kernel": jax.ShapeDtypeStruct((2, 4), jnp.float32)},
    }
    weights = {
        "action_in_proj": {"kernel": np.ones((32, 4), dtype=np.float32)},
        "action_out_proj": {"kernel": np.ones((4, 32), dtype=np.float32)},
        "PaliGemma": {"kernel": np.ones((2, 4), dtype=np.float32)},
    }
    loaded = merge_action_dim_params(weights, reference)
    assert loaded["action_in_proj"]["kernel"] is reference["action_in_proj"]["kernel"]
    assert loaded["action_out_proj"]["kernel"] is reference["action_out_proj"]["kernel"]
    np.testing.assert_array_equal(loaded["PaliGemma"]["kernel"], weights["PaliGemma"]["kernel"])
    weights["PaliGemma"]["kernel"] = np.ones((3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="Incompatible backbone"):
        merge_action_dim_params(weights, reference)
    del weights["PaliGemma"]
    with pytest.raises(ValueError, match="Incompatible backbone"):
        merge_action_dim_params(weights, reference)


def test_training_config_and_full_62d_state_tokenization():
    config = get_config("pi05_tianji_sharpa_bimanual")
    assert config.model.action_dim == 62
    assert config.model.action_horizon == 50
    assert not config.model.skill_action_loss_mask
    tokenizer = PaligemmaTokenizer(config.model.max_token_len)
    state = np.linspace(-1, 1, 62, dtype=np.float32)
    prompt = "Move both hands to pick up the object and place it on the tray."
    tokens, mask = tokenizer.tokenize(prompt, state)
    decoded = tokenizer._tokenizer.decode(tokens[mask].tolist())  # noqa: SLF001 -- verify complete encoded state
    assert "State:" in decoded
    assert "Action:" in decoded
    assert mask.sum() < config.model.max_token_len
    broken = dataclasses.replace(config.model, skill_action_loss_mask=True)
    with pytest.raises(ValueError, match="no atomic-skill"):
        config.data.create(config.assets_dirs, broken)


def test_62d_flow_loss_forward_and_backward(monkeypatch):
    # Keep the real PI0.5 flow/action path, with small experts and a small
    # vision encoder so this regression test does not allocate a full VLM.
    original = siglip.Module
    monkeypatch.setattr(
        siglip,
        "Module",
        lambda **kwargs: original(**{**kwargs, "width": 32, "depth": 1, "mlp_dim": 64, "num_heads": 4}),
    )
    config = Pi0Config(
        pi05=True,
        action_dim=62,
        action_horizon=2,
        max_token_len=8,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(0))
    observation = config.fake_obs()
    actions = jnp.ones((1, 2, 62), dtype=jnp.float32) * 0.1

    @nnx.jit
    @nnx.value_and_grad
    def loss_fn(module):
        return module.compute_loss(jax.random.key(1), observation, actions, train=False).mean()

    loss, grads = loss_fn(model)
    assert np.isfinite(float(loss))
    assert grads["action_out_proj"]["kernel"].value.shape[-1] == 62
    assert np.any(np.asarray(grads["action_out_proj"]["kernel"].value) != 0)
