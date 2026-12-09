"""Native OpenPI Orbax format with bounded checkpoint I/O concurrency."""

from pathlib import Path
import gc
import json
import shutil
import time
import uuid

import orbax.checkpoint as ocp
from openpi.training.checkpoints import CallbackHandler
from openpi.training import checkpoints as native
from openpi.shared import array_typing as at
from openpi.shared import normalize


def initialize_checkpoint_dir(directory, *, keep_period, overwrite, resume):
    root = Path(directory).resolve()
    if overwrite:
        raise ValueError("Use a new output directory; automatic deletion is disabled")
    if root.exists() and not resume:
        raise FileExistsError(f"{root} already exists; use --resume or a new directory")
    root.mkdir(parents=True, exist_ok=True)
    manager = ocp.CheckpointManager(
        root,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(
                save_concurrent_gb=4, restore_concurrent_gb=4
            ),
            "params": ocp.PyTreeCheckpointHandler(save_concurrent_gb=4, restore_concurrent_gb=4),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=keep_period,
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )
    return manager, bool(resume and manager.all_steps())


def restore_state(manager, state, loader, state_sharding):
    """Restore Adam/model/EMA into the new mesh, rather than the saved device mesh."""
    del loader
    with at.disable_typechecking():
        train_state, params = native._split_params(state)
        train_sharding, param_sharding = native._split_params(state_sharding)
        result = manager.restore(
            manager.latest_step(),
            args=ocp.args.Composite(
                train_state=ocp.args.PyTreeRestore(
                    train_state,
                    restore_args=ocp.checkpoint_utils.construct_restore_args(train_state, sharding_tree=train_sharding),
                ),
                params=ocp.args.PyTreeRestore(
                    {"params": params},
                    restore_args=ocp.checkpoint_utils.construct_restore_args(
                        {"params": params}, sharding_tree={"params": param_sharding},
                    ),
                ),
            )
        )
    return native._merge_params(result["train_state"], result["params"])


def save_state(manager, state, loader, step, *, keep_period):
    """Write optimizer state then EMA parameters, atomically publishing both.

    Orbax otherwise copies both items to host RAM concurrently. Each item uses
    its native handler/format; the final directory is readable by OpenPI's
    unmodified restore_state and create_trained_policy.
    """
    root = Path(manager.directory)
    final = root / str(step)
    if final.exists():
        raise FileExistsError(f"Checkpoint already exists: {final}")
    staging = root / f".checkpoint_staging-{step}-{uuid.uuid4().hex}"
    stage, _ = initialize_checkpoint_dir(
        staging, keep_period=keep_period, overwrite=False, resume=False
    )
    with at.disable_typechecking():
        train_state, params = native._split_params(state)

    def assets(directory):
        config = loader.data_config()
        normalize.save(directory / config.asset_id, config.norm_stats)

    try:
        stage.save(step, {"assets": assets, "train_state": train_state})
        stage.wait_until_finished()
    finally:
        stage.close()
    del stage
    gc.collect()
    directory = staging / str(step)
    handler = ocp.PyTreeCheckpointHandler(save_concurrent_gb=4, restore_concurrent_gb=4)
    writer = ocp.Checkpointer(handler)
    try:
        writer.save(directory / "params", {"params": params})
    finally:
        writer.close()
    metadata_path = directory / "_CHECKPOINT_METADATA"
    metadata = json.loads(metadata_path.read_text())
    metadata["item_handlers"]["params"] = handler.typestr()
    metadata["commit_timestamp_nsecs"] = time.time_ns()
    metadata_path.write_text(json.dumps(metadata))
    # No numeric step directory is visible until all three items are complete.
    directory.rename(final)
    shutil.rmtree(staging)
    manager.reload()
    for old in manager.all_steps():
        if old != step and (keep_period is None or old % keep_period):
            manager.delete(old)
