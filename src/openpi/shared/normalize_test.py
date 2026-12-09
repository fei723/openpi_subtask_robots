import numpy as np

import openpi.shared.normalize as normalize
import openpi.transforms as transforms


def test_normalize_update():
    arr = np.arange(12).reshape(4, 3)  # 4 vectors of length 3

    stats = normalize.RunningStats()
    for i in range(len(arr)):
        stats.update(arr[i : i + 1])  # Update with one vector at a time
    results = stats.get_statistics()

    assert np.allclose(results.mean, np.mean(arr, axis=0))
    assert np.allclose(results.std, np.std(arr, axis=0))


def test_serialize_deserialize():
    stats = normalize.RunningStats()
    stats.update(np.arange(12).reshape(4, 3))  # 4 vectors of length 3

    norm_stats = {"test": stats.get_statistics()}
    norm_stats2 = normalize.deserialize_json(normalize.serialize_json(norm_stats))
    assert np.allclose(norm_stats["test"].mean, norm_stats2["test"].mean)
    assert np.allclose(norm_stats["test"].std, norm_stats2["test"].std)


def test_multiple_batch_dimensions():
    # Test with multiple batch dimensions: (2, 3, 4) where 4 is vector dimension
    batch_shape = (2, 3, 4)
    arr = np.random.rand(*batch_shape)

    stats = normalize.RunningStats()
    stats.update(arr)  # Should handle (2, 3, 4) -> reshape to (6, 4)
    results = stats.get_statistics()

    # Flatten batch dimensions and compute expected stats
    flattened = arr.reshape(-1, arr.shape[-1])  # (6, 4)
    expected_mean = np.mean(flattened, axis=0)
    expected_std = np.std(flattened, axis=0)

    assert np.allclose(results.mean, expected_mean)
    assert np.allclose(results.std, expected_std)


def test_apply_and_validate_fixed_quantiles():
    stats = normalize.RunningStats()
    stats.update(np.zeros((4, 32), dtype=np.float32))
    original = {"state": stats.get_statistics()}
    spec = (normalize.FixedQuantileStat("state", 31, 0.0, 1.0),)

    result = normalize.apply_fixed_quantiles(original, spec)

    assert result["state"].q01[31] == 0.0
    assert result["state"].q99[31] == 1.0
    assert original["state"].q99[31] != 1.0
    assert np.array_equal(result["state"].mean, original["state"].mean)
    assert np.array_equal(result["state"].std, original["state"].std)
    normalize.validate_fixed_quantiles(result, spec)


def test_fixed_quantiles_reject_wrong_dimension():
    stats = normalize.RunningStats()
    stats.update(np.zeros((4, 31), dtype=np.float32))

    with np.testing.assert_raises_regex(ValueError, "out of range"):
        normalize.apply_fixed_quantiles(
            {"state": stats.get_statistics()},
            (normalize.FixedQuantileStat("state", 31, 0.0, 1.0),),
        )


def test_fixed_quantiles_reject_duplicate_and_invalid_range():
    stats = normalize.RunningStats()
    stats.update(np.zeros((4, 32), dtype=np.float32))
    norm_stats = {"actions": stats.get_statistics()}

    duplicate = normalize.FixedQuantileStat("actions", 31, 0.0, 1.0)
    with np.testing.assert_raises_regex(ValueError, "Duplicate"):
        normalize.apply_fixed_quantiles(norm_stats, (duplicate, duplicate))

    with np.testing.assert_raises_regex(ValueError, "finite and increasing"):
        normalize.apply_fixed_quantiles(
            norm_stats,
            (normalize.FixedQuantileStat("actions", 31, 1.0, 0.0),),
        )


def test_validate_fixed_quantiles_rejects_mismatch():
    stats = normalize.RunningStats()
    stats.update(np.zeros((4, 32), dtype=np.float32))

    with np.testing.assert_raises_regex(ValueError, "Fixed quantile mismatch"):
        normalize.validate_fixed_quantiles(
            {"actions": stats.get_statistics()},
            (normalize.FixedQuantileStat("actions", 31, 0.0, 1.0),),
        )


def test_fixed_binary_quantile_normalization_roundtrip():
    stats = normalize.RunningStats()
    stats.update(np.zeros((4, 32), dtype=np.float32))
    spec = (normalize.FixedQuantileStat("state", 31, 0.0, 1.0),)
    norm_stats = normalize.apply_fixed_quantiles({"state": stats.get_statistics()}, spec)
    state = np.zeros((2, 32), dtype=np.float32)
    state[:, 31] = [0.0, 1.0]

    normalized = transforms.Normalize(norm_stats, use_quantiles=True)({"state": state.copy()})
    restored = transforms.Unnormalize(norm_stats, use_quantiles=True)(normalized)

    np.testing.assert_allclose(normalized["state"][:, 31], [-1.0, 1.0], atol=3e-6)
    np.testing.assert_allclose(restored["state"][:, 31], [0.0, 1.0], atol=3e-6)
