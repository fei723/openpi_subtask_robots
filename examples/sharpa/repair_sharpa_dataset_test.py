from types import SimpleNamespace

import numpy as np
import pytest
import repair_sharpa_dataset

from openpi.policies import sharpa_policy


def _rotation_z(angle: float) -> np.ndarray:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array(
        [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def test_row_pair_to_column_pair_preserves_rotation():
    rotation = _rotation_z(0.7)
    row_pair = np.concatenate((rotation[0], rotation[1]))

    converted = repair_sharpa_dataset.row_pair_to_column_pair(row_pair)

    np.testing.assert_allclose(converted, sharpa_policy.matrix_to_rotation_6d(rotation), atol=1e-6)
    np.testing.assert_allclose(sharpa_policy.rotation_6d_to_matrix(converted), rotation, atol=1e-6)


def test_row_pair_to_column_pair_matches_dataset_golden():
    row_pair = np.array(
        [0.031528361, 0.008151060, -0.99946964, 0.99950260, -0.000972644, 0.031521469],
        dtype=np.float32,
    )
    expected = np.array(
        [0.031528361, 0.99950260, -0.000715195, 0.008151060, -0.000972644, -0.99996632],
        dtype=np.float32,
    )

    np.testing.assert_allclose(repair_sharpa_dataset.row_pair_to_column_pair(row_pair), expected, atol=2e-7)


def test_initial_alignment_end_retains_first_moving_frame():
    state = np.zeros((6, 32), dtype=np.float32)
    state[:4, 3] = 1.0
    state[4:, 3] = 0.9
    state[4:, 4] = 0.1

    assert repair_sharpa_dataset.initial_alignment_end(state) == 4


def test_initial_alignment_end_rejects_static_episode():
    state = np.zeros((6, 32), dtype=np.float32)

    with pytest.raises(ValueError, match="never changes"):
        repair_sharpa_dataset.initial_alignment_end(state)


def test_repair_vector_sequence_changes_only_rotation():
    rotation = _rotation_z(-0.4)
    values = np.zeros((3, 32), dtype=np.float32)
    values[:, :3] = np.arange(9, dtype=np.float32).reshape(3, 3)
    values[:, 3:9] = np.concatenate((rotation[0], rotation[1]))
    values[:, 9:31] = np.linspace(-1.0, 1.0, 22, dtype=np.float32)
    values[:, 31] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    repaired = repair_sharpa_dataset.repair_vector_sequence(values)

    np.testing.assert_array_equal(repaired[:, :3], values[:, :3])
    np.testing.assert_array_equal(repaired[:, 9:], values[:, 9:])
    np.testing.assert_allclose(
        sharpa_policy.rotation_6d_to_matrix(repaired[:, 3:9]),
        np.broadcast_to(rotation, (3, 3, 3)),
        atol=1e-6,
    )


def test_validate_reloaded_metadata_reads_video_count_from_info():
    metadata = SimpleNamespace(
        total_frames=123,
        info={"total_videos": 4},
        features={"observation.state": {}, "observation.images.head": {}},
    )

    repair_sharpa_dataset._validate_reloaded_metadata(  # noqa: SLF001
        metadata,
        expected_frames=123,
        expected_videos=4,
    )


def test_validate_reloaded_metadata_rejects_wrong_video_count():
    metadata = SimpleNamespace(
        total_frames=123,
        info={"total_videos": 3},
        features={"observation.state": {}},
    )

    with pytest.raises(ValueError, match="video count mismatch"):
        repair_sharpa_dataset._validate_reloaded_metadata(  # noqa: SLF001
            metadata,
            expected_frames=123,
            expected_videos=4,
        )
