"""Prepare joint58 caches from our frozen collection and selected recordings.

Existing wrist labels/masks are not reinterpreted as joint commands. Source-clock
masks are recovered for the actual joint targets when the wrist profile omitted
them. The immutable LeRobot source and its original masks are never modified.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from prepare import CAMERAS, FIELDS, prepare
from source_timing import raw_source_times


def read(path):
    return json.loads(Path(path).read_text())


def recover(root, report, entry, key):
    times = raw_source_times(root, entry["episode_index"], entry, report["feature_mapping"][key][0])
    grid = entry["source_grid_start_ns"] + np.rint(np.arange(entry["length"]) * 1e9 / 30).astype(np.int64)
    j = np.searchsorted(times, grid)
    age = np.minimum(np.abs(times[np.clip(j - 1, 0, len(times) - 1)] - grid),
                     np.abs(times[np.clip(j, 0, len(times) - 1)] - grid))
    invalid = age > 100_000_000
    if int(invalid.sum()) != entry["diagnostics"][key]["stale_frames"]:
        raise ValueError(f"Source-clock diagnostics mismatch: {root}/{entry['episode_index']}/{key}")
    return np.flatnonzero(np.diff(np.r_[False, invalid, False].astype(np.int8))).reshape(-1, 2).tolist()


def prepare_collection(collection, output, *, val_ratio=0.0, split_seed=42):
    collection = Path(collection).resolve()
    document = read(collection)
    if document["format"] != "lerobot_v3":
        raise ValueError("Expected LeRobot v3 collection")
    sources, selections, quality, identities = [], {}, {}, []
    keys = [f"{p}.{f}" for p in ("observation.state", "action") for f, _ in FIELDS]
    keys += ["observation.images." + c for c in CAMERAS]
    for item in document["datasets"]:
        root = (collection.parent / item["path"]).resolve()
        sources.append(str(root))
        selection = read(root / "train_episodes.json")
        selected = selection["training_episode_indices"]
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate selected recordings")
        selections[str(root)] = selected
        old = read(root / "temporal_quality.json")
        report = read(root / "conversion_report.json")
        if report["config"]["max_age_ms"] != 100 or report["config"]["alignment"] != "nearest":
            raise ValueError("Expected nearest/100ms source alignment")
        reports = {int(r["episode_index"]): r for p in sorted((root / "_conversion/reports").glob("*.json"))
                   for r in read(p)["episodes"]}
        masks = {str(i): {k: v for k, v in old["episodes"][str(i)]["invalid_by_feature"].items()
                          if k in keys} for i in selected}
        missing = [(reports[i], key) for i in selected for key in keys
                   if reports[i]["diagnostics"][key]["stale_frames"] and key not in masks[str(i)]]
        def recover_one(pair):
            entry, key = pair
            return str(entry["episode_index"]), key, recover(root, report, entry, key)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for eid, key, spans in pool.map(recover_one, missing):
                masks[eid][key] = spans
        quality[str(root)] = masks
        identities.append({"root": str(root), "source_success": read(root / "_SUCCESS.json"),
                           "selection": selection, "original_temporal_quality": old})
        print(json.dumps({"source": str(root), "selected_episodes": len(selected),
                          "recovered_joint_or_other_stream_gaps": len(missing)}), flush=True)
    prepare(
        sources,
        output,
        selections=selections,
        quality=quality,
        collection=str(collection),
        val_ratio=val_ratio,
        split_seed=split_seed,
    )
    (Path(output) / "collection_identity.json").write_text(json.dumps(identities, ensure_ascii=False, indent=2))
    (Path(output) / "collection.json").write_text(json.dumps(document, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collection", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-ratio", type=float, default=0.0)
    p.add_argument("--split-seed", type=int, default=42)
    args = p.parse_args()
    prepare_collection(args.collection, args.output, val_ratio=args.val_ratio, split_seed=args.split_seed)
