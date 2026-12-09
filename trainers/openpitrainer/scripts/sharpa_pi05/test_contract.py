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
        rng = np.random.default_rng(0)
        w_in = rng.standard_normal((32, 1024)).astype(np.float32) * 0.2
        w_out = rng.standard_normal((1024, 32)).astype(np.float32) * 0.02
        # Concentrate readout energy in 256 channels to verify active-channel selection
        w_out[256:, :] *= 0.01
        old = {
            "action_in_proj": {"kernel": w_in},
            "action_out_proj": {
                "kernel": w_out,
                "bias": np.ones(32, np.float32),
            },
            "PaliGemma": {"test": np.ones((2, 2), np.float32)},
        }
        ref = {
            "action_in_proj": {"kernel": jax.ShapeDtypeStruct((58, 1024), jnp.float32)},
            "action_out_proj": {
                "kernel": jax.ShapeDtypeStruct((1024, 58), jnp.float32),
                "bias": jax.ShapeDtypeStruct((58,), jnp.float32),
            },
            "PaliGemma": {"test": jax.ShapeDtypeStruct((2, 2), jnp.float32)},
        }
        out = expand_projection_weights(old, ref)
        np.testing.assert_array_equal(out["action_in_proj"]["kernel"][:32], w_in)
        np.testing.assert_array_equal(out["action_out_proj"]["kernel"][:, :32], w_out)
        np.testing.assert_array_equal(out["action_out_proj"]["kernel"][:, 32:], 0)
        np.testing.assert_array_equal(out["action_out_proj"]["bias"][32:], 0)
        # Default ortho_zero_out: expanded input rows match pretrained norm, stay inside top-256 active channels,
        # are strictly orthogonal to pretrained dims 0:32 and to each other, and keep output/bias 32:58 at exact 0.
        in_new = out["action_in_proj"]["kernel"][32:]
        expected_norm = float(np.mean(np.linalg.norm(w_in, axis=1)))
        np.testing.assert_allclose(np.linalg.norm(in_new, axis=1), expected_norm, rtol=1e-5)
        np.testing.assert_array_equal(in_new[:, 256:], 0.0)
        self.assertLess(float(np.max(np.abs(in_new @ w_in.T))), 1e-4)
        self.assertLess(float(np.max(np.abs(in_new @ w_out))), 1e-4)
        gram = (in_new / expected_norm) @ (in_new / expected_norm).T
        np.testing.assert_allclose(gram, np.eye(26), atol=1e-5)
        # Explicit legacy zero mode keeps both expanded input and output rows at exact 0.
        out_zero = expand_projection_weights(old, ref, mode="zero")
        np.testing.assert_array_equal(out_zero["action_in_proj"]["kernel"][:32], w_in)
        np.testing.assert_array_equal(out_zero["action_in_proj"]["kernel"][32:], 0.0)
        np.testing.assert_array_equal(out_zero["action_out_proj"]["kernel"][:, 32:], 0.0)
        np.testing.assert_array_equal(out_zero["action_out_proj"]["bias"][32:], 0.0)
        # Already-58-D checkpoints pass through untouched under any mode.
        w_in_58 = rng.standard_normal((58, 1024)).astype(np.float32) * 0.2
        w_out_58 = rng.standard_normal((1024, 58)).astype(np.float32) * 0.02
        b_58 = rng.standard_normal((58,)).astype(np.float32) * 0.1
        old_58 = {
            "action_in_proj": {"kernel": w_in_58},
            "action_out_proj": {"kernel": w_out_58, "bias": b_58},
            "PaliGemma": {"test": np.ones((2, 2), np.float32)},
        }
        out_58 = expand_projection_weights(old_58, ref, mode="ortho_zero_out")
        np.testing.assert_array_equal(out_58["action_in_proj"]["kernel"], w_in_58)
        np.testing.assert_array_equal(out_58["action_out_proj"]["kernel"], w_out_58)
        np.testing.assert_array_equal(out_58["action_out_proj"]["bias"], b_58)
        self.assertIs(out["PaliGemma"]["test"], old["PaliGemma"]["test"])
        ref["PaliGemma"]["test"] = jax.ShapeDtypeStruct((2, 3), jnp.float32)
        with self.assertRaises(ValueError):
            expand_projection_weights(old, ref)


if __name__ == "__main__":
    unittest.main()
