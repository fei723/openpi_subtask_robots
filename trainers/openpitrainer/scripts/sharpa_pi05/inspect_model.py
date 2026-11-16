"""Trace the complete train step; optionally compile production batch without running it."""

import argparse
import functools
import json

import jax
import numpy as np
from config import build
from flax import traverse_util
from model import SharpaObservation
from openpi.shared import array_typing as at
from openpi.training import sharding
from train import vendor_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()
    settings = {
        "dataset": args.dataset,
        "output": args.output,
        "pretrained": args.pretrained,
        "batch_size": 64,
        "steps": 40000,
        "save_freq": 10000,
        "fsdp_devices": 2,
        "workers": 0,
    }
    config = build(settings)
    vendor = vendor_module()
    mesh = sharding.make_mesh(2)
    rng = jax.random.key(42)
    state, state_shard = vendor.init_train_state(config, rng, mesh, resume=True)
    params = traverse_util.flatten_dict(state.params.to_pure_dict(), sep="/")
    trainable = traverse_util.flatten_dict(
        state.params.filter(config.trainable_filter).to_pure_dict(), sep="/"
    )
    count = sum(int(np.prod(v.shape)) for v in params.values())
    if params.keys() != trainable.keys():
        raise ValueError("Full finetune unexpectedly froze parameters")
    obs, actions = config.model.inputs_spec(batch_size=64)
    obs = SharpaObservation(**vars(obs), action_valid=jax.ShapeDtypeStruct((64, 50), bool))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_shard = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    fn = functools.partial(vendor.train_step, config)
    with sharding.set_mesh(mesh):
        traced = jax.eval_shape(fn, rng, state, (obs, actions))
    report = {
        "all_params_trainable": True,
        "parameter_count": count,
        "batch": 64,
        "action_shape": list(actions.shape),
        "loss_shape": list(traced[1]["loss"].shape),
        "devices": [str(d) for d in jax.devices()],
    }
    if args.compile:
        with sharding.set_mesh(mesh), at.disable_typechecking():
            compiled = (
                jax.jit(
                    fn,
                    in_shardings=(replicated, state_shard, data_shard),
                    out_shardings=(state_shard, replicated),
                    donate_argnums=(1,),
                )
                .lower(rng, state, (obs, actions))
                .compile()
            )
        memory = compiled.memory_analysis()
        report["compiled_memory_bytes"] = {
            k: int(getattr(memory, k))
            for k in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "alias_size_in_bytes",
                "temp_size_in_bytes",
            )
        }
        report["estimated_peak_GiB"] = (
            memory.argument_size_in_bytes
            + memory.output_size_in_bytes
            - memory.alias_size_in_bytes
            + memory.temp_size_in_bytes
        ) / 2**30
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
