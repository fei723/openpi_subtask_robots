"""Build a single-subtask LeRobot collection from zero-copy annotation JSON.

Reads annotations/<dataset>.json, keeps only frames belonging to the chosen
subtask (train != false, intersected with the episode's cached train_ranges),
and writes a lerobot_v3 collection whose entry carries per-episode frame_ranges
and the subtask name as the training prompt. Action-chunk boundary protection:
intervals shorter than --chunk-size are dropped, and the loader only samples
windows fully inside an interval.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq

from openpi.shared.tianji_lerobot import write_json


def merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for lo, hi in ordered[1:]:
        if lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def intersect_intervals(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append([lo, hi])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def episode_lengths(dataset_root):
    rows = [
        r
        for p in sorted((dataset_root / "meta/episodes").rglob("*.parquet"))
        for r in pq.read_table(p, columns=["episode_index", "length"]).to_pylist()
    ]
    return {int(r["episode_index"]): int(r["length"]) for r in rows}


def clamp_intervals(intervals, length):
    out = []
    for lo, hi in intervals:
        lo, hi = max(0, int(lo)), min(length - 1, int(hi))
        if lo <= hi:
            out.append([lo, hi])
    return merge_intervals(out)


def subtask_intervals(ep_ann, subtask, length):
    spans = [
        [int(s["start_frame"]), int(s["end_frame"])]
        for s in ep_ann.get("subtasks", [])
        if s.get("subtask") == subtask and s.get("train", True) is not False
    ]
    intervals = clamp_intervals(spans, length)
    stored = ep_ann.get("train_ranges")
    if isinstance(stored, list) and stored:
        intervals = intersect_intervals(intervals, clamp_intervals(stored, length))
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann", type=Path, required=True, help="annotations/<dataset>.json path.")
    parser.add_argument("--dataset", type=Path, required=True, help="lerobot_washed/<dataset> directory.")
    parser.add_argument("--subtask", help="Subtask name (English) used as the training prompt.")
    parser.add_argument("--output", type=Path, help="Output collection JSON path.")
    parser.add_argument("--chunk-size", type=int, default=50, help="Action horizon for boundary protection.")
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional cap on episodes (newest indices first).")
    args = parser.parse_args()

    ann = json.loads(args.ann.read_text(encoding="utf-8"))
    if ann.get("dataset") != args.dataset.name:
        raise ValueError(f"Annotation dataset {ann.get('dataset')!r} does not match {args.dataset.name!r}")
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    lengths = episode_lengths(args.dataset)

    coverage = defaultdict(lambda: [0, 0])
    per_episode = {}
    for eid in sorted(lengths):
        ep_ann = ann.get("episodes", {}).get(str(eid))
        if not ep_ann or ep_ann.get("train", True) is False:
            continue
        length = lengths[eid]
        for s in ep_ann.get("subtasks", []):
            if s.get("train", True) is False:
                continue
            stats = coverage[s["subtask"]]
            stats[0] += 1
            stats[1] += min(length - 1, int(s["end_frame"])) - max(0, int(s["start_frame"])) + 1
        if args.subtask:
            intervals = [iv for iv in subtask_intervals(ep_ann, args.subtask, length) if iv[1] - iv[0] + 1 >= args.chunk_size]
            if intervals:
                per_episode[eid] = intervals

    if not args.subtask:
        print(f"Subtask coverage in {ann.get('dataset')} (episodes | frames):")
        for name, (eps, frames) in sorted(coverage.items(), key=lambda kv: -kv[1][1]):
            print(f"  {eps:4d} eps | {frames:8d} frames | {name}")
        return

    if args.output is None:
        raise ValueError("--output is required when --subtask is given")
    if not per_episode:
        raise ValueError(f"No trainable frames for subtask {args.subtask!r} with chunk_size={args.chunk_size}")
    episodes = sorted(per_episode)
    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            raise ValueError("--max-episodes must be positive")
        episodes = episodes[-args.max_episodes :]
        per_episode = {eid: per_episode[eid] for eid in episodes}
    frames = sum(hi - lo + 1 for ivs in per_episode.values() for lo, hi in ivs)
    collection = {
        "format": "lerobot_v3",
        "datasets": [
            {
                "path": str(args.dataset.resolve()),
                "task": args.subtask,
                "episodes": episodes,
                "frame_ranges": {str(eid): per_episode[eid] for eid in episodes},
                "frames": frames,
            }
        ],
    }
    write_json(args.output, collection)
    print(f"Wrote {args.output}")
    print(f"Subtask prompt: {args.subtask}")
    print(f"Episodes: {len(episodes)} | trainable frames: {frames} | chunk_size: {args.chunk_size}")


if __name__ == "__main__":
    main()