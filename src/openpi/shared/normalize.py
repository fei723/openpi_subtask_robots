from collections.abc import Sequence
import dataclasses
import json
import pathlib

import numpy as np
import numpydantic
import pydantic


@pydantic.dataclasses.dataclass
class NormStats:
    mean: numpydantic.NDArray
    std: numpydantic.NDArray
    q01: numpydantic.NDArray | None = None  # 1st quantile
    q99: numpydantic.NDArray | None = None  # 99th quantile


@dataclasses.dataclass(frozen=True)
class FixedQuantileStat:
    """A declared quantile range for one semantically bounded vector dimension."""

    key: str
    index: int
    q01: float
    q99: float


def apply_fixed_quantiles(norm_stats: dict[str, NormStats], specs: Sequence[FixedQuantileStat]) -> dict[str, NormStats]:
    """Return a copy of norm stats with declared quantile dimensions overridden.

    The referenced dimensions must already exist. This deliberately does not
    pad statistics, so a dataset with the wrong vector shape fails loudly.
    """

    _validate_fixed_quantile_specs(norm_stats, specs)
    result = dict(norm_stats)
    specs_by_key: dict[str, list[FixedQuantileStat]] = {}
    for spec in specs:
        specs_by_key.setdefault(spec.key, []).append(spec)

    for key, key_specs in specs_by_key.items():
        stats = norm_stats[key]
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01 = np.array(stats.q01, copy=True)
        q99 = np.array(stats.q99, copy=True)
        for spec in key_specs:
            q01[spec.index] = spec.q01
            q99[spec.index] = spec.q99
        result[key] = NormStats(mean=stats.mean, std=stats.std, q01=q01, q99=q99)

    return result


def validate_fixed_quantiles(norm_stats: dict[str, NormStats], specs: Sequence[FixedQuantileStat]) -> None:
    """Validate that saved norm stats contain every declared fixed range."""

    _validate_fixed_quantile_specs(norm_stats, specs)
    for spec in specs:
        stats = norm_stats[spec.key]
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01_matches = np.isclose(stats.q01[spec.index], spec.q01, rtol=0.0, atol=1e-8)
        q99_matches = np.isclose(stats.q99[spec.index], spec.q99, rtol=0.0, atol=1e-8)
        if not q01_matches or not q99_matches:
            raise ValueError(
                f"Fixed quantile mismatch for {spec.key}[{spec.index}]: expected "
                f"({spec.q01}, {spec.q99}), got ({stats.q01[spec.index]}, {stats.q99[spec.index]})."
            )


def _validate_fixed_quantile_specs(norm_stats: dict[str, NormStats], specs: Sequence[FixedQuantileStat]) -> None:
    seen: set[tuple[str, int]] = set()
    for spec in specs:
        if (spec.key, spec.index) in seen:
            raise ValueError(f"Duplicate fixed quantile declaration for {spec.key}[{spec.index}].")
        seen.add((spec.key, spec.index))

        if spec.key not in norm_stats:
            raise KeyError(f"Fixed quantile key {spec.key!r} is missing from normalization stats.")
        if spec.index < 0:
            raise ValueError(f"Fixed quantile index must be non-negative, got {spec.index}.")
        if not np.isfinite(spec.q01) or not np.isfinite(spec.q99) or spec.q01 >= spec.q99:
            raise ValueError(
                f"Fixed quantile range for {spec.key}[{spec.index}] must be finite and increasing, "
                f"got ({spec.q01}, {spec.q99})."
            )

        stats = norm_stats[spec.key]
        if stats.q01 is None or stats.q99 is None:
            raise ValueError(f"Normalization stats for {spec.key!r} do not contain quantiles.")
        if stats.q01.shape != stats.q99.shape:
            raise ValueError(f"q01 and q99 shapes differ for {spec.key!r}.")
        if spec.index >= stats.q01.shape[-1]:
            raise ValueError(
                f"Fixed quantile index {spec.index} is out of range for {spec.key!r} "
                f"with dimension {stats.q01.shape[-1]}."
            )


class RunningStats:
    """Compute running statistics of a batch of vectors."""

    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = 5000  # for computing quantiles on the fly

    def update(self, batch: np.ndarray) -> None:
        """
        Update the running statistics with a batch of vectors.

        Args:
            vectors (np.ndarray): An array where all dimensions except the last are batch dimensions.
        """
        batch = batch.reshape(-1, batch.shape[-1])
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [np.zeros(self._num_quantile_bins) for _ in range(vector_length)]
            self._bin_edges = [
                np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1)
                for i in range(vector_length)
            ]
        else:
            if vector_length != self._mean.size:
                raise ValueError("The length of new vectors does not match the initialized vector length.")
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)

            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements

        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        # Update running mean and mean of squares.
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)

        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        """
        Compute and return the statistics of the vectors processed so far.

        Returns:
            dict: A dictionary containing the computed statistics.
        """
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(mean=self._mean, std=stddev, q01=q01, q99=q99)

    def _adjust_histograms(self):
        """Adjust histograms when min or max changes."""
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)

            # Redistribute the existing histogram counts to the new bins
            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])

            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        """Update histograms with new vectors."""
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles):
        """Compute quantiles based on histograms."""
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


class _NormStatsDict(pydantic.BaseModel):
    norm_stats: dict[str, NormStats]


def serialize_json(norm_stats: dict[str, NormStats]) -> str:
    """Serialize the running statistics to a JSON string."""
    return _NormStatsDict(norm_stats=norm_stats).model_dump_json(indent=2)


def deserialize_json(data: str) -> dict[str, NormStats]:
    """Deserialize the running statistics from a JSON string."""
    return _NormStatsDict(**json.loads(data)).norm_stats


def save(directory: pathlib.Path | str, norm_stats: dict[str, NormStats]) -> None:
    """Save the normalization stats to a directory."""
    path = pathlib.Path(directory) / "norm_stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_json(norm_stats))


def load(directory: pathlib.Path | str) -> dict[str, NormStats]:
    """Load the normalization stats from a directory."""
    path = pathlib.Path(directory) / "norm_stats.json"
    if not path.exists():
        raise FileNotFoundError(f"Norm stats file not found at: {path}")
    return deserialize_json(path.read_text())
