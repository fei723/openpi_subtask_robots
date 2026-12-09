import dataclasses
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import openpi.policies.policy_config as policy_config
import openpi.serving.websocket_policy_server as serving
from openpi.shared import normalize
from openpi.training import checkpoints
from openpi.training.config import DataConfig
from openpi.training.config import get_config
from scripts import dlc_run
from scripts import serve_tianji


def test_rtc_server_restores_actual_checkpoint_horizon_and_delay(tmp_path, monkeypatch):
    cfg = get_config("pi05_tianji_sharpa_lerobot_rtc")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, action_horizon=8, rtc_max_delay=4))
    assets = tmp_path / "assets/tianji_sharpa_lerobot"
    assets.mkdir(parents=True)
    (assets / "input_profile.json").write_text(json.dumps({"rgb_views": ["head", "left_wrist", "right_wrist"]}))
    (assets / "lerobot_profile.json").write_text(json.dumps({"data_schema_id": "tianji_sharpa_lerobot_wrist_v1"}))
    (assets.parent / "policy_profile.json").write_text(json.dumps(checkpoints.make_policy_profile(cfg)))
    served = []

    def create(config, checkpoint_dir):
        assert config.model.action_horizon == 8
        assert config.model.rtc_max_delay == 4
        assert config.policy_metadata["rtc"]["max_delay"] == 4
        return SimpleNamespace(
            metadata=config.policy_metadata, infer=lambda observation: {"actions": np.zeros((8, 62), dtype=np.float32)}
        )

    class Server:
        def __init__(self, policy, host, port, *, metadata):
            assert metadata["action_horizon"] == 8

        def serve_forever(self):
            served.append(True)

    monkeypatch.setattr(policy_config, "create_trained_policy", create)
    monkeypatch.setattr(serving, "WebsocketPolicyServer", Server)
    monkeypatch.setattr(sys, "argv", ["serve_tianji", "--checkpoint-dir", str(tmp_path)])
    serve_tianji.main()
    assert served


@pytest.mark.parametrize("teleop", [None, "arm", "wrist"])
@pytest.mark.parametrize("views", [("head",), ("head", "left_wrist", "right_wrist")])
def test_checkpoint_saves_view_profile_and_server_uses_it(tmp_path, monkeypatch, views, teleop):
    checkpoint = tmp_path / "checkpoint"
    assets = checkpoint / "assets"
    assets.mkdir(parents=True)
    asset_id = "tianji_sharpa_lerobot" if teleop else "tianji_sharpa_mcap"
    profile = tmp_path / "lerobot_profile.json"
    profile.write_text(
        json.dumps({"data_schema_id": f"tianji_sharpa_lerobot_{'wrist' if teleop == 'wrist' else 'teleop'}_v1"})
    )
    data_config = DataConfig(
        asset_id=asset_id,
        mcap_manifest_path=None if teleop else "recording.json",
        mcap_rgb_views=views,
        lerobot_collection_path="dataset.json" if teleop else None,
        lerobot_rgb_views=views,
        lerobot_norm_profile_path=str(profile) if teleop else None,
        norm_stats={"state": normalize.NormStats(mean=np.zeros(62), std=np.ones(62))},
    )

    class Manager:
        def save(self, step, items):
            items["assets"](assets)

    monkeypatch.setattr(checkpoints, "_split_params", lambda state: ({}, {}))
    checkpoints.save_state(Manager(), None, SimpleNamespace(data_config=lambda: data_config), 1999)
    assert json.loads((assets / asset_id / "input_profile.json").read_text())["rgb_views"] == list(views)
    if teleop:
        assert (assets / asset_id / "lerobot_profile.json").read_text() == profile.read_text()
    if views == ("head",) and not teleop:
        # Old head-only checkpoints have no profile file.
        (assets / asset_id / "input_profile.json").unlink()

    import openpi.policies.policy_config as policy_config
    import openpi.serving.websocket_policy_server as serving

    observed = {}

    def create_policy(config, checkpoint_dir):
        assert config.data.rgb_views == views
        assert (config.name == "pi05_tianji_sharpa_lerobot") == bool(teleop)
        if teleop:
            assert (
                config.policy_metadata["action_semantics"]
                == f"absolute_world_teleop_{teleop}_pose_absolute_teleop_hand_joints"
            )
        observed["config"] = config

        def infer(observation):
            expected = {"observation/state", "prompt", "observation/image"}
            expected.update(f"observation/{view}_image" for view in views if view != "head")
            assert set(observation) == expected
            return {"actions": np.zeros((50, 62), dtype=np.float32)}

        return SimpleNamespace(infer=infer, metadata=config.policy_metadata)

    class Server:
        def __init__(self, policy, host, port, *, metadata):
            assert metadata["rgb_views"] == list(views)
            assert metadata["head_only"] == (views == ("head",))

        def serve_forever(self):
            observed["served"] = True

    monkeypatch.setattr(policy_config, "create_trained_policy", create_policy)
    monkeypatch.setattr(serving, "WebsocketPolicyServer", Server)
    monkeypatch.setattr(sys, "argv", ["serve_tianji", "--checkpoint-dir", str(checkpoint)])
    serve_tianji.main()
    assert observed["served"]


def test_openpi_training_child_receives_three_view_data_and_metadata(tmp_path, monkeypatch):
    import scripts.train as trainer

    for key, value in {
        "DLC_LOCAL_RUN": str(tmp_path),
        "DLC_RUN_ID": "three-view-test",
        "DLC_TRAIN_STEPS": "10000",
        "DLC_TRAIN_GPUS": "2",
        "DLC_TRAIN_BATCH_SIZE": "32",
        "DLC_RGB_VIEWS": '["head", "left_wrist", "right_wrist"]',
    }.items():
        monkeypatch.setenv(key, value)
    observed = []

    def train(config):
        assert config.data.rgb_views == ("head", "left_wrist", "right_wrist")
        assert config.policy_metadata["rgb_views"] == list(config.data.rgb_views)
        assert config.batch_size == 32
        assert config.fsdp_devices == 2
        assert config.num_train_steps == 10000
        assert config.save_interval == 2000
        observed.append(config)

    monkeypatch.setattr(trainer, "main", train)
    monkeypatch.setattr(trainer, "init_logging", lambda: None)
    dlc_run.openpi_train()
    assert observed
