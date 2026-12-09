"""CPU validation of every numeric row plus decoded episode boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from dataset import SharpaDataset
from prepare import compute_stats_diagnostics


def validate(root, decode):
    root = Path(root)
    ds = SharpaDataset(root)
    stats = json.loads((root / "stats.json").read_text())
    split_path = root / "split.json"
    split_info = json.loads(split_path.read_text()) if split_path.is_file() else None
    if split_info is not None:
        train_eps = set(split_info["train_episodes"])
        val_eps = set(split_info["val_episodes"])
        if train_eps & val_eps:
            raise ValueError("Train and validation episodes overlap")
        if train_eps | val_eps != set(range(len(ds.meta["episodes"]))):
            raise ValueError("Split episodes do not partition metadata episodes")
        train_frame_mask = np.isin(ds.episode, list(train_eps))
        val_ds = SharpaDataset(root, split="val")
        if np.intersect1d(ds.anchors, val_ds.anchors).size:
            raise ValueError("Train and validation anchors overlap")
        if not np.all(train_frame_mask[ds.anchors]):
            raise ValueError("Training anchors include frames outside split.json train_episodes")
        if not np.all(~train_frame_mask[val_ds.anchors]):
            raise ValueError("Validation anchors include frames outside split.json val_episodes")
        train_recordings = {
            (ep["source"], ep.get("source_recording", ep["source_episode"]))
            for i, ep in enumerate(ds.meta["episodes"])
            if i in train_eps
        }
        val_recordings = {
            (ep["source"], ep.get("source_recording", ep["source_episode"]))
            for i, ep in enumerate(ds.meta["episodes"])
            if i in val_eps
        }
        if train_recordings & val_recordings:
            raise ValueError("Train and validation splits share sibling segments from the same source recording")
    else:
        train_frame_mask = np.ones(ds.meta["frames"], dtype=bool)
        val_ds = None
    stat_arrays = {}
    for name in ("state", "actions"):
        array = getattr(ds, name)
        valid = np.load(root / ("obs_valid.npy" if name == "state" else "action_valid.npy")) & train_frame_mask
        array = array[valid]
        stat_arrays[name] = array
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
        # Quantile outliers may exceed [-1,1] in continuous actions; state tokens clip to [-1,1].
        if not np.isfinite(normalized).all():
            raise ValueError("Nonfinite normalized values")
        restored = (normalized + 1) / 2 * (high - low + 1e-6) + low
        np.testing.assert_allclose(restored, array, atol=2e-6, rtol=1e-6)
    diagnostics = compute_stats_diagnostics(stats, stat_arrays["state"], stat_arrays["actions"])
    # Verify physical times are never spliced across an invalid target or episode.
    target_valid = np.load(root / "action_valid.npy")
    all_ds = SharpaDataset(root, split="all") if val_ds is not None else ds
    for episode in all_ds.meta["episodes"]:
        lo = int(np.searchsorted(all_ds.anchors, episode["start"]))
        hi = int(np.searchsorted(all_ds.anchors, episode["end"]))
        if lo == hi:
            raise ValueError("Selected recording has no valid training anchors")
        picks = {lo, hi - 1}
        ends = np.asarray(all_ds.target_end[all_ds.anchors[lo:hi]])
        picks.update((lo + np.flatnonzero(np.diff(ends)) + 1).tolist())
        for index in sorted(picks):
            physical = int(all_ds.anchors[index])
            end = int(all_ds.target_end[physical])
            actions, valid = all_ds.chunk(index)
            count = min(50, end - physical)
            if not (physical < end <= episode["end"] and target_valid[physical:end].all()):
                raise ValueError("Invalid target interval")
            if valid.sum() != count or not valid[:count].all() or valid[count:].any():
                raise ValueError("Tail mask mismatch")
            np.testing.assert_array_equal(actions[:count], all_ds.actions[physical:physical + count])
            if count < 50:
                np.testing.assert_array_equal(actions[count:], np.broadcast_to(all_ds.actions[end - 1], (50 - count, 58)))
    if decode:
        from openpi.models.tokenizer import PaligemmaTokenizer

        tokenizer = PaligemmaTokenizer(512)
        selected = []
        for source in all_ds.meta["sources"]:
            episodes = [e for e in all_ds.meta["episodes"] if e["source"] == source]
            picks = (episodes[0], min(episodes, key=lambda e: e["end"] - e["start"]), episodes[-1])
            selected.extend({e["start"]: e for e in picks}.values())
        max_tokens = 0
        for episode in selected:
            lo = int(np.searchsorted(all_ds.anchors, episode["start"]))
            hi = int(np.searchsorted(all_ds.anchors, episode["end"]))
            if lo >= hi:
                raise ValueError(f"Selected episode {episode['start']}..{episode['end']} has no valid anchors")
            for anchor in sorted({lo, hi - 1}):
                sample = all_ds[anchor]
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
                tokens, mask = tokenizer.tokenize(sample["prompt"], state)
                decoded = tokenizer._tokenizer.decode(tokens[mask].tolist())
                if " -1" in decoded or "State: -1" in decoded:
                    raise ValueError(f"Out-of-range '-1' state token emitted: {decoded}")
                max_tokens = max(max_tokens, int(mask.sum()))
        if max_tokens >= 512:
            raise ValueError("Possible state token truncation")
    else:
        max_tokens = None
    report = {
        "dataset": str(root),
        "frames": ds.meta["frames"],
        "training_anchors": len(ds),
        **({"validation_anchors": len(val_ds)} if val_ds is not None else {}),
        "episodes": len(ds.meta["episodes"]),
        "dim": 58,
        "all_numeric_quantile_tail_checks": "passed",
        "decoded_boundaries": decode,
        "max_tokens_sampled": max_tokens,
        "diagnostics": diagnostics,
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
