"""CPU validation of every numeric row plus decoded episode boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from dataset import SharpaDataset


def validate(root, decode):
    ds = SharpaDataset(root)
    stats = json.loads((Path(root) / "stats.json").read_text())
    for name in ("state", "actions"):
        array = getattr(ds, name)
        valid = np.load(Path(root) / ("obs_valid.npy" if name == "state" else "action_valid.npy"))
        array = array[valid]
        raw = stats[name]
        low, high = np.array(raw["q01"], np.float32), np.array(raw["q99"], np.float32)
        expected = np.stack(
            [np.quantile(array[:, i], [0.01, 0.99], method="linear") for i in range(58)], axis=1
        )
        np.testing.assert_allclose(low, expected[0], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(high, expected[1], rtol=1e-6, atol=1e-7)
        if not np.isfinite(array).all() or array.shape != (int(valid.sum()), 58):
            raise ValueError("Invalid arrays")
        normalized = (array - low) / (high - low + 1e-6) * 2 - 1
        # Quantile outliers may exceed [-1,1]; OpenPI does not clip them.
        if not np.isfinite(normalized).all():
            raise ValueError("Nonfinite normalized values")
        restored = (normalized + 1) / 2 * (high - low + 1e-6) + low
        np.testing.assert_allclose(restored, array, atol=2e-6, rtol=1e-6)
    # Verify physical times are never spliced across an invalid target or episode.
    target_valid = np.load(Path(root) / "action_valid.npy")
    for episode in ds.meta["episodes"]:
        lo = int(np.searchsorted(ds.anchors, episode["start"]))
        hi = int(np.searchsorted(ds.anchors, episode["end"]))
        if lo == hi:
            raise ValueError("Selected recording has no valid training anchors")
        picks = {lo, hi - 1}
        ends = np.asarray(ds.target_end[ds.anchors[lo:hi]])
        picks.update((lo + np.flatnonzero(np.diff(ends)) + 1).tolist())
        for index in sorted(picks):
            physical = int(ds.anchors[index])
            end = int(ds.target_end[physical])
            actions, valid = ds.chunk(index)
            count = min(50, end - physical)
            if not (physical < end <= episode["end"] and target_valid[physical:end].all()):
                raise ValueError("Invalid target interval")
            if valid.sum() != count or not valid[:count].all() or valid[count:].any():
                raise ValueError("Tail mask mismatch")
            np.testing.assert_array_equal(actions[:count], ds.actions[physical:physical + count])
            if count < 50:
                np.testing.assert_array_equal(actions[count:], np.broadcast_to(ds.actions[end - 1], (50 - count, 58)))
    if decode:
        from openpi.models.tokenizer import PaligemmaTokenizer

        tokenizer = PaligemmaTokenizer(512)
        selected = []
        for source in ds.meta["sources"]:
            episodes = [e for e in ds.meta["episodes"] if e["source"] == source]
            picks = (episodes[0], min(episodes, key=lambda e: e["end"] - e["start"]), episodes[-1])
            selected.extend({e["start"]: e for e in picks}.values())
        max_tokens = 0
        for episode in selected:
            for index in (episode["start"], episode["end"] - 1):
                anchor = int(np.searchsorted(ds.anchors, index))
                anchor = min(anchor, len(ds) - 1)
                sample = ds[anchor]
                for image in sample["images"].values():
                    if (
                        image.ndim != 3
                        or image.shape[-1] != 3
                        or min(image.shape[:2]) <= 0
                        or image.dtype != np.uint8
                    ):
                        raise ValueError(f"Unexpected image: {image.shape}")
                lo, hi = (
                    np.array(stats["state"]["q01"]),
                    np.array(stats["state"]["q99"]),
                )
                state = (sample["state"] - lo) / (hi - lo + 1e-6) * 2 - 1
                _, mask = tokenizer.tokenize(sample["prompt"], state)
                max_tokens = max(max_tokens, int(mask.sum()))
        if max_tokens >= 512:
            raise ValueError("Possible state token truncation")
    else:
        max_tokens = None
    report = {
        "dataset": str(root),
        "frames": ds.meta["frames"],
        "training_anchors": len(ds),
        "episodes": len(ds.meta["episodes"]),
        "dim": 58,
        "all_numeric_quantile_tail_checks": "passed",
        "decoded_boundaries": decode,
        "max_tokens_sampled": max_tokens,
    }
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", nargs="+")
    p.add_argument("--decode", action="store_true")
    args = p.parse_args()
    for root in args.datasets:
        validate(root, args.decode)
