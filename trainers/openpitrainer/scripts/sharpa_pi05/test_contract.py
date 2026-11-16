"""CPU tests: real dimensions, global masked normalization, RTC, sharding."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from model import expand_projection_weights, global_masked_loss, rtc_masks


class ContractTests(unittest.TestCase):
    def test_global_weight_not_per_sample(self):
        loss = jnp.stack([jnp.ones(50), jnp.full(50, 9.0)])
        valid = jnp.arange(50)[None, :] < jnp.array([40, 1])[:, None]
        self.assertAlmostEqual(float(global_masked_loss(loss, valid).mean()), 49 / 41, places=6)
        grad = jax.grad(lambda x: global_masked_loss(x, valid).mean())(loss)
        np.testing.assert_allclose(np.asarray(grad)[np.asarray(valid)], 1 / 41, rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(grad)[~np.asarray(valid)], 0)

    def test_rtc_retains_last_target(self):
        valid = jnp.arange(50)[None, :] < jnp.array([1, 3, 50])[:, None]
        prefix, keep = rtc_masks(valid, jnp.array([10, 10, 10]))
        np.testing.assert_array_equal(keep.sum(-1), [1, 1, 40])
        self.assertFalse(bool(jnp.any(prefix & keep)))
        self.assertFalse(bool(jnp.any(keep & ~valid)))

    def test_all_padding_and_no_padding(self):
        loss = jnp.arange(100, dtype=jnp.float32).reshape(2, 50)
        self.assertEqual(float(global_masked_loss(loss, jnp.zeros((2, 50), bool)).mean()), 0)
        self.assertEqual(float(global_masked_loss(loss, jnp.ones((2, 50), bool)).mean()), 49.5)

    def test_cross_device_global_denominator(self):
        if len(jax.devices()) < 2:
            self.skipTest("Run with XLA_FLAGS=--xla_force_host_platform_device_count=2")
        mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("batch",))
        shard = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
        replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        loss = jnp.stack([jnp.ones(50), jnp.full(50, 9.0)])
        valid = jnp.arange(50)[None, :] < jnp.array([40, 1])[:, None]
        fn = jax.jit(
            lambda x, m: global_masked_loss(x, m).mean(),
            in_shardings=(shard, shard),
            out_shardings=replicated,
        )
        self.assertAlmostEqual(
            float(fn(jax.device_put(loss, shard), jax.device_put(valid, shard))),
            49 / 41,
            places=6,
        )

    def test_projection_expansion_only(self):
        old = {
            "action_in_proj": {"kernel": np.ones((32, 8), np.float32)},
            "action_out_proj": {
                "kernel": np.ones((8, 32), np.float32),
                "bias": np.ones(32, np.float32),
            },
            "PaliGemma": {"test": np.ones((2, 2), np.float32)},
        }
        ref = {
            "action_in_proj": {"kernel": jax.ShapeDtypeStruct((58, 8), jnp.float32)},
            "action_out_proj": {
                "kernel": jax.ShapeDtypeStruct((8, 58), jnp.float32),
                "bias": jax.ShapeDtypeStruct((58,), jnp.float32),
            },
            "PaliGemma": {"test": jax.ShapeDtypeStruct((2, 2), jnp.float32)},
        }
        out = expand_projection_weights(old, ref)
        np.testing.assert_array_equal(out["action_in_proj"]["kernel"][:32], 1)
        np.testing.assert_array_equal(out["action_in_proj"]["kernel"][32:], 0)
        np.testing.assert_array_equal(out["action_out_proj"]["kernel"][:, 32:], 0)
        self.assertIs(out["PaliGemma"]["test"], old["PaliGemma"]["test"])
        ref["PaliGemma"]["test"] = jax.ShapeDtypeStruct((2, 3), jnp.float32)
        with self.assertRaises(ValueError):
            expand_projection_weights(old, ref)


if __name__ == "__main__":
    unittest.main()
