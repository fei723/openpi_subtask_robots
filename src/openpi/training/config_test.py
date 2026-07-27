import numpy as np
import pytest

from openpi import transforms
from openpi.policies import sharpa_policy
from openpi.shared import normalize
from openpi.training import config


def test_sharpa_fixed_quantiles_skip_rot6d_normalization():
    specs = config.LeRobotSharpaDataConfig().fixed_quantile_stats
    specs_by_dimension = {(spec.key, spec.index): (spec.q01, spec.q99) for spec in specs}
    expected = {
        **{("state", index): (-1.0, 1.0) for index in sharpa_policy.ROTATION_6D_INDICES},
        **{("actions", index): (-1.0, 1.0) for index in sharpa_policy.ROTATION_6D_INDICES},
        ("state", sharpa_policy.SKILL_INDEX): (0.0, 1.0),
        ("actions", sharpa_policy.SKILL_INDEX): (0.0, 1.0),
    }

    assert specs_by_dimension == expected

    raw_stats = {}
    for key in ("state", "actions"):
        running_stats = normalize.RunningStats()
        running_stats.update(
            np.stack(
                (
                    np.linspace(-4.0, 2.0, sharpa_policy.STATE_DIM, dtype=np.float32),
                    np.linspace(3.0, 8.0, sharpa_policy.STATE_DIM, dtype=np.float32),
                )
            )
        )
        raw_stats[key] = running_stats.get_statistics()

    with pytest.raises(ValueError, match=r"Fixed quantile mismatch for state\[3\]"):
        normalize.validate_fixed_quantiles(raw_stats, specs)

    norm_stats = normalize.apply_fixed_quantiles(raw_stats, specs)
    normalize.validate_fixed_quantiles(norm_stats, specs)

    rotation_6d = np.array([0.8, 0.6, 0.0, -0.6, 0.8, 0.0], dtype=np.float32)
    sample = {
        "state": np.zeros(sharpa_policy.STATE_DIM, dtype=np.float32),
        "actions": np.zeros((2, sharpa_policy.ACTION_DIM), dtype=np.float32),
    }
    sample["state"][3:9] = rotation_6d
    sample["actions"][:, 3:9] = rotation_6d
    sample["state"][sharpa_policy.SKILL_INDEX] = 1.0
    sample["actions"][:, sharpa_policy.SKILL_INDEX] = [0.0, 1.0]

    normalized = transforms.Normalize(norm_stats, use_quantiles=True)(sample)

    np.testing.assert_allclose(normalized["state"][3:9], rotation_6d, atol=2e-6)
    np.testing.assert_allclose(normalized["actions"][:, 3:9], np.broadcast_to(rotation_6d, (2, 6)), atol=2e-6)
    assert not np.isclose(normalized["state"][0], sample["state"][0])
    np.testing.assert_allclose(normalized["state"][sharpa_policy.SKILL_INDEX], 1.0, atol=3e-6)
    np.testing.assert_allclose(normalized["actions"][:, sharpa_policy.SKILL_INDEX], [-1.0, 1.0], atol=3e-6)


def test_sharpa_policy_metadata_matches_unified_32d_output_schema():
    legacy_config = config.get_config("pi05_sharpa_single_arm")
    train_config = config.get_config("pi05_sharpa_single_arm_train100")
    metadata = train_config.policy_metadata

    assert legacy_config.data.repo_id == (
        "/public/hz_oss/suohang/data/eco65_sharpa_skillv1_0722_openpi_lowres"
    )
    assert legacy_config.data.assets.asset_id == "sharpa_single_arm"
    assert metadata is not None
    assert train_config.model.action_dim == sharpa_policy.ACTION_DIM
    assert train_config.model.action_horizon == 50
    assert train_config.data.repo_id == (
        "/public/hz_oss/suohang/data/eco65_sharpa_skillv1_0722_0724_6d_lowres_train100"
    )
    assert train_config.data.assets.asset_id == "sharpa_single_arm_train100"
    assert train_config.weight_loader.params_path == (
        "/public/hz_oss/suohang/model/openpi-assets/checkpoints/pi05_base/params"
    )
    assert train_config.assets_base_dir == "./assets"
    assert train_config.checkpoint_base_dir == "/root/ckpt"
    assert train_config.num_train_steps == 60_000
    assert train_config.batch_size == 32
    assert train_config.num_workers == 16
    assert train_config.fsdp_devices == 8
    assert train_config.save_interval == 10_000
    assert train_config.keep_period == 10_000
    assert metadata["output_schema_version"] == 1
    assert metadata["state_dim"] == sharpa_policy.STATE_DIM
    assert metadata["action_dim"] == sharpa_policy.ACTION_DIM
    assert metadata["controller_action_dim"] == sharpa_policy.PHYSICAL_ACTION_DIM
    assert metadata["skill_index"] == sharpa_policy.SKILL_INDEX
    assert metadata["skill_embedded_in_actions"] is True
    assert metadata["skill_score_range"] == [0.0, 1.0]
