"""Roundtrip custom save through unmodified OpenPI restore, including Adam/EMA."""

from pathlib import Path
import tempfile
import types
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.shared.normalize import NormStats
from openpi.training import checkpoints as native
from openpi.training.utils import TrainState

from checkpoint_io import initialize_checkpoint_dir, save_state, restore_state


class CheckpointTests(unittest.TestCase):
    def test_adam_ema_restore_from_two_to_four_devices(self):
        if len(jax.devices()) < 4:
            self.skipTest("Run with four CPU devices")
        module = nnx.Linear(8, 8, rngs=nnx.Rngs(3))
        params = nnx.state(module)
        tx = optax.adamw(1e-4)
        grads = jax.tree.map(jnp.ones_like, params)
        updates, opt_state = tx.update(grads, tx.init(params), params)
        params = optax.apply_updates(params, updates)
        state = TrainState(step=jnp.int32(1), params=params, model_def=nnx.graphdef(module),
                           tx=tx, opt_state=opt_state, ema_decay=.99, ema_params=params)
        def shardings(count):
            mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:count]), ("fsdp",))
            return jax.tree.map(lambda a: jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec("fsdp") if a.ndim and a.shape[0] % count == 0
                else jax.sharding.PartitionSpec()), state)
        source = jax.device_put(state, shardings(2))
        norm = {k: NormStats(mean=np.zeros(58), std=np.ones(58), q01=-np.ones(58), q99=np.ones(58))
                for k in ("state", "actions")}
        loader = types.SimpleNamespace(data_config=lambda: types.SimpleNamespace(asset_id="test", norm_stats=norm))
        with tempfile.TemporaryDirectory() as directory:
            manager, _ = initialize_checkpoint_dir(Path(directory) / "model", keep_period=1, overwrite=False, resume=False)
            save_state(manager, source, loader, 1, keep_period=1)
            target = shardings(4)
            recovered = restore_state(manager, jax.eval_shape(lambda: state), loader, target)
            for expected, actual in zip(jax.tree.leaves(source), jax.tree.leaves(recovered), strict=True):
                np.testing.assert_array_equal(expected, actual)
                self.assertEqual(actual.sharding.mesh.devices.size, 4)
            new_grads = jax.tree.map(jnp.ones_like, recovered.params)
            _, next_opt = tx.update(new_grads, recovered.opt_state, recovered.params)
            self.assertEqual(int(next_opt[0].count), 2)
            manager.close()

    def test_native_restore_and_atomic_step(self):
        module = nnx.Linear(58, 4, rngs=nnx.Rngs(42))
        params = nnx.state(module)
        optimizer = optax.adamw(1e-4)
        state = TrainState(
            step=jnp.array(2),
            params=params,
            model_def=nnx.graphdef(module),
            opt_state=optimizer.init(params),
            tx=optimizer,
            ema_decay=0.99,
            ema_params=jax.tree.map(lambda x: x * 0.99, params),
        )
        norm = {
            key: NormStats(mean=np.zeros(58), std=np.ones(58), q01=-np.ones(58), q99=np.ones(58))
            for key in ("state", "actions")
        }
        loader = types.SimpleNamespace(
            data_config=lambda: types.SimpleNamespace(asset_id="sharpa58_q01q99", norm_stats=norm)
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "model"
            manager, resuming = initialize_checkpoint_dir(
                root, keep_period=2, overwrite=False, resume=False
            )
            self.assertFalse(resuming)
            save_state(manager, state, loader, 2, keep_period=2)
            self.assertEqual(tuple(manager.all_steps()), (2,))
            self.assertFalse(list(root.glob(".checkpoint_staging*")))
            restored = native.restore_state(manager, state, loader)
            for expected, actual in zip(
                jax.tree.leaves(state), jax.tree.leaves(restored), strict=True
            ):
                np.testing.assert_array_equal(expected, actual)
            manager.close()
            manager, resuming = initialize_checkpoint_dir(
                root, keep_period=2, overwrite=False, resume=True
            )
            self.assertTrue(resuming)
            recovered = native.restore_state(manager, state, loader)
            self.assertEqual(int(recovered.step), 2)
            manager.close()


if __name__ == "__main__":
    unittest.main()
