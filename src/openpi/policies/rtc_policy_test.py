from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from openpi import transforms
from openpi.policies import policy
from openpi.policies import tianji_sharpa_policy as tianji
from openpi.shared.normalize import NormStats


def state(x):
    value = np.zeros(62, dtype=np.float32)
    value[[0, 31]] = x
    value[3:9] = value[34:40] = [1, 0, 0, 0, 1, 0]
    return value


def test_rtc_world_prefix_rebased_with_each_observation(monkeypatch):
    monkeypatch.setattr(policy.nnx_utils, "module_jit", lambda function: function)
    seen = []

    def sample(rng, observation, **kwargs):
        del rng, observation
        seen.append(np.asarray(kwargs["action_prefix"]))
        return jnp.asarray(kwargs["action_prefix"])

    model = SimpleNamespace(sample_actions=sample, action_dim=62, action_horizon=4, rtc_enabled=True, rtc_max_delay=2)
    stats = {key: NormStats(mean=np.zeros(62), std=np.ones(62) * 3) for key in ["state", "actions"]}
    server = policy.Policy(
        model,
        transforms=[tianji.TianjiSharpaInputs(), transforms.Normalize(stats)],
        output_transforms=[transforms.Unnormalize(stats), tianji.TianjiSharpaOutputs()],
    )
    prefix = np.tile(state(0.8), (2, 1))
    for anchor in [0.1, 0.4]:
        obs = {"observation/state": state(anchor), "rtc/action_prefix": prefix, "rtc/inference_delay": 2}
        for key in tianji.CAMERA_KEYS.values():
            obs[key] = np.zeros((8, 8, 3), dtype=np.uint8)
        output = server.infer(obs)
        np.testing.assert_allclose(output["actions"][:2], prefix, atol=1e-6)
    assert not np.array_equal(seen[0], seen[1])
    with pytest.raises(ValueError, match="trained RTC delay"):
        server.infer({**obs, "rtc/inference_delay": 3})
    with pytest.raises(ValueError, match="requires rtc/action_prefix"):
        server.infer({k: v for k, v in obs.items() if k != "rtc/action_prefix"})
