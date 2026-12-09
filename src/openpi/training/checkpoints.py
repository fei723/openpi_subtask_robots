from __future__ import annotations

import asyncio
import concurrent.futures as futures
import dataclasses
import json
import logging
from typing import Protocol

from etils import epath
import jax
import numpy as np
import orbax.checkpoint as ocp
import orbax.checkpoint.future as future

from openpi.shared import array_typing as at
import openpi.shared.normalize as _normalize
import openpi.training.data_loader as _data_loader
import openpi.training.utils as training_utils


class SequentialArrayHandler(ocp.type_handlers.ArrayHandler):
    """Save one temporary device copy at a time to bound host staging memory."""

    async def serialize(self, values, infos, args=None):
        args = args or [ocp.SaveArgs()] * len(values)
        completed = []
        extended_metadata = {}
        for value, info, arg in zip(values, infos, args, strict=True):
            # JAX caches host copies on arrays. Copy the device array so the
            # training state's arrays do not retain every staged host buffer.
            copied = value.copy()
            pending = await super().serialize([copied], [info], [arg])
            for operation in pending:
                await asyncio.to_thread(operation.result)
            extended_metadata.update(self._ext_metadata)
            completed.extend(pending)
            del copied, pending
        self._ext_metadata = extended_metadata
        return completed


def _checkpoint_handler():
    handlers = ocp.type_handlers
    registry = handlers.create_type_handler_registry(
        (int, handlers.ScalarHandler()),
        (float, handlers.ScalarHandler()),
        (bytes, handlers.ScalarHandler()),
        (np.number, handlers.ScalarHandler()),
        (np.ndarray, handlers.NumpyHandler()),
        (str, handlers.StringHandler()),
        (jax.Array, SequentialArrayHandler()),
    )
    return ocp.PyTreeCheckpointHandler(type_handler_registry=registry, save_concurrent_gb=6, restore_concurrent_gb=6)


def initialize_checkpoint_dir(
    checkpoint_dir: epath.Path | str, *, keep_period: int | None, overwrite: bool, resume: bool
) -> tuple[ocp.CheckpointManager, bool]:
    checkpoint_dir = epath.Path(checkpoint_dir).resolve()
    resuming = False
    if checkpoint_dir.exists():
        if overwrite:
            checkpoint_dir.rmtree()
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"Wiped checkpoint directory {checkpoint_dir}")
        elif resume:
            resuming = True
        else:
            raise FileExistsError(
                f"Checkpoint directory {checkpoint_dir} already exists. Use --overwrite or --resume "
                "to indicate how to handle it."
            )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    mngr = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": _checkpoint_handler(),
            "params": _checkpoint_handler(),
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=keep_period,
            create=False,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        ),
    )

    # Special case: the checkpoint directory exists and the user requests to resume training, but the training run did
    # not get to the first checkpoint saved. In this case, we don't actually want the train script to try and restore a
    # checkpoint, since it will fail.
    if resuming and tuple(mngr.all_steps()) in [(), (0,)]:
        logging.info("Checkpoint directory exists, but does not contain any checkpoints. Aborting resume.")
        resuming = False

    return mngr, resuming


def make_policy_profile(config):
    metadata = dict(config.policy_metadata or {})
    metadata["action_horizon"] = config.model.action_horizon
    enabled = bool(getattr(config.model, "rtc_enabled", False))
    metadata.update(rtc_enabled=enabled, rtc_max_delay=config.model.rtc_max_delay if enabled else 0)
    if metadata.get("training_variant") == "rtc" and not enabled:
        metadata["training_variant"] = "ordinary"
    metadata.pop("rtc", None)
    if getattr(config.model, "rtc_enabled", False):
        metadata.update(
            training_variant="rtc",
            rtc_enabled=True,
            rtc_max_delay=config.model.rtc_max_delay,
            rtc={"mode": "trained", "max_delay": config.model.rtc_max_delay, "control_hz": 30},
        )
    return {
        "config_name": config.name,
        "model": dataclasses.asdict(config.model),
        "policy_metadata": metadata,
        "initial_pretrained_params_path": getattr(config.weight_loader, "params_path", None),
        "resume": config.resume,
        "num_train_epochs": config.num_train_epochs,
        "num_train_steps": config.num_train_steps,
        "save_interval": config.save_interval,
    }


def save_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
    *,
    training_config=None,
):
    def save_assets(directory: epath.Path):
        if training_config is not None:
            (directory / "policy_profile.json").write_text(
                json.dumps(make_policy_profile(training_config), indent=2) + "\n"
            )
        # Save the normalization stats.
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)
            if data_config.mcap_manifest_path is not None:
                (directory / data_config.asset_id / "input_profile.json").write_text(
                    json.dumps({"rgb_views": list(data_config.mcap_rgb_views)}, indent=2) + "\n"
                )
            if data_config.lerobot_collection_path is not None:
                (directory / data_config.asset_id / "input_profile.json").write_text(
                    json.dumps({"rgb_views": list(data_config.lerobot_rgb_views)}, indent=2) + "\n"
                )
                (directory / data_config.asset_id / "lerobot_profile.json").write_text(
                    epath.Path(data_config.lerobot_norm_profile_path).read_text()
                )

    # Split params that can be used for inference into a separate item.
    with at.disable_typechecking():
        train_state, params = _split_params(state)
    items = {
        "assets": save_assets,
        "train_state": train_state,
        "params": {"params": params},
    }
    checkpoint_manager.save(step, items)


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int | None = None,
) -> training_utils.TrainState:
    del data_loader

    with at.disable_typechecking():
        # Split params that can be used for inference into a separate item.
        train_state, params = _split_params(state)
        restored = checkpoint_manager.restore(
            step,
            items={
                "train_state": train_state,
                "params": {"params": params},
            },
        )
    return _merge_params(restored["train_state"], restored["params"])


def load_norm_stats(assets_dir: epath.Path | str, asset_id: str) -> dict[str, _normalize.NormStats] | None:
    norm_stats_dir = epath.Path(assets_dir) / asset_id
    norm_stats = _normalize.load(norm_stats_dir)
    logging.info(f"Loaded norm stats from {norm_stats_dir}")
    return norm_stats


class Callback(Protocol):
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    """A CheckpointHandler for calling an arbitrary function asynchronously. Only for saving, not for restoring."""

    def save(self, directory: epath.Path, args: CallbackSave):
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    if state.ema_params is not None:
        params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, params


def _merge_params(train_state: training_utils.TrainState, params: dict[str, at.Params]) -> training_utils.TrainState:
    # Revert the logic inside `_split_params`. Assumes that existence of `params` means that EMA params were used during the split.
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=params["params"])
    return dataclasses.replace(train_state, params=params["params"])
