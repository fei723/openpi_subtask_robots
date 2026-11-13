import dataclasses
import json

import pytest

from openpi.models.rtc_test import tiny_model  # noqa: F401
from openpi.training import config
from openpi.training import data_loader
from openpi.training import weight_loaders
from scripts import train


def test_epoch_plan_uses_drop_last_loader():
    cfg = dataclasses.replace(config.get_config("pi05_tianji_sharpa_lerobot_rtc"), num_train_epochs=10)
    loader = [None] * 7
    planned = train.resolve_epoch_plan(cfg, loader)
    assert planned.num_train_steps == 70
    assert planned.save_interval == 7
    assert planned.lr_schedule.decay_steps == 70
    assert not planned.resume
    assert planned.weight_loader.params_path.endswith("pi05_base/params")
    with pytest.raises(ValueError, match="complete training batches"):
        train.resolve_epoch_plan(cfg, [])


def test_actual_optimizer_updates_and_checkpoint_profile(tiny_model, monkeypatch, tmp_path):  # noqa: F811
    model_cfg, _ = tiny_model
    original = data_loader.FakeDataset
    monkeypatch.setattr(data_loader, "FakeDataset", lambda model_config, num_samples: original(model_config, 4))
    cfg = dataclasses.replace(
        config.get_config("pi05_tianji_sharpa_lerobot_rtc"),
        model=model_cfg,
        data=config.FakeDataConfig(),
        weight_loader=weight_loaders.NoOpWeightLoader(),
        batch_size=2,
        num_workers=0,
        num_train_epochs=1,
        log_interval=1,
        checkpoint_base_dir=str(tmp_path),
        exp_name="cpu-smoke",
        ema_decay=None,
    )
    train.main(cfg)
    checkpoint = cfg.checkpoint_dir / "1"
    profile = json.loads((checkpoint / "assets/policy_profile.json").read_text())
    assert profile["model"]["rtc_enabled"]
    assert profile["model"]["action_dim"] == 62
    assert profile["num_train_steps"] == 2
    assert profile["save_interval"] == 2
    assert (checkpoint / "params").is_dir()
