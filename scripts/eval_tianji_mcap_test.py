import numpy as np
from scipy.spatial.transform import Rotation

from scripts.eval_tianji_mcap import active_anchors
from scripts.eval_tianji_mcap import episode_anchors
from scripts.eval_tianji_mcap import physical_metrics
from scripts.eval_tianji_mcap import summarize


def identity_states(n):
    states = np.zeros((n, 62), dtype=np.float32)
    states[:, 3:9] = [1, 0, 0, 0, 1, 0]
    states[:, 34:40] = [1, 0, 0, 0, 1, 0]
    return states


def test_metrics_restore_physical_units_and_column_rotations():
    target = np.repeat(identity_states(2)[:, None], 16, axis=1)
    prediction = target.copy()
    prediction[..., 0] = 0.01
    prediction[..., 32] = 0.02
    r = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    prediction[..., 3:9] = np.concatenate((r[:, 0], r[:, 1]))
    prediction[..., 9:31] = 0.1
    result = physical_metrics(target, prediction)
    np.testing.assert_allclose(result["left"]["position_mean_cm"], 1, rtol=1e-6)
    np.testing.assert_allclose(result["right"]["position_p95_cm"], 2, rtol=1e-6)
    np.testing.assert_allclose(result["left"]["rotation_mean_deg"], 90)
    np.testing.assert_allclose(result["left"]["hand_rmse_rad"], 0.1, rtol=1e-6)
    assert result["right"]["rotation_mean_deg"] == 0
    assert not active_anchors(identity_states(2), target).any()
    assert active_anchors(identity_states(2), prediction).all()


def test_shared_anchors_exclude_command_gaps_missing_observations_and_tails():
    class Reader:
        def bounds(self, topics):
            return 0, 9_000_000_000

        def vector(self, t, *, command=False):
            if command and t == 3_000_000_000:
                raise ValueError("SDK command missing")
            return identity_states(1)[0]

        def joints(self, t):
            return np.zeros(58)

        def at(self, topic, t, max_age_ns):
            if "camera" in topic and t == 5_000_000_000:
                raise ValueError("Head RGB too old")

    assert episode_anchors(Reader(), fps=1, required_future=3) == [0, 4_000_000_000, 6_000_000_000, 7_000_000_000]


def test_episode_macro_average_does_not_overweight_long_recordings():
    small = np.repeat(identity_states(1)[:, None], 16, axis=1)
    large = np.repeat(identity_states(9)[:, None], 16, axis=1)
    ep = [
        {"episode_id": "short", "targets": small, "active": np.zeros(1, dtype=bool)},
        {"episode_id": "long", "targets": large, "active": np.zeros(9, dtype=bool)},
    ]
    pred = large.copy()
    pred[..., 0] = 0.02
    pred[..., 31] = 0.02
    report = summarize(ep, [small, pred], [])
    np.testing.assert_allclose(report["macro_average"]["mean_position_cm"], 1, rtol=1e-6)
    np.testing.assert_allclose(report["pooled"]["mean_position_cm"], 1.8, rtol=1e-6)
