"""Scan washed LeRobot v3 directories, validate schema, and generate dataset.json."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from openpi.shared.tianji_lerobot import ACTION_KEYS
from openpi.shared.tianji_lerobot import ARM_KEYS
from openpi.shared.tianji_lerobot import RGB_KEYS
from openpi.shared.tianji_lerobot import STATE_KEYS
from openpi.shared.tianji_lerobot import read_json
from openpi.shared.tianji_lerobot import write_json

DEFAULT_ROOTS = (
    "/mnt/data/tianji-sharpa-v2/lerobot_washed",
    "/mnt/data/tianji-sharpa-v3/lerobot_washed",
    "/mnt/data/tianji-sharpa-v4/lerobot_washed",
)
REQUIRED_FEATURES = (*STATE_KEYS, *ARM_KEYS, *ACTION_KEYS, *RGB_KEYS.values())


def _validate_washed_dir(path: Path) -> tuple[bool, str, dict | None]:
    success_path = path / "_SUCCESS.json"
    info_path = path / "meta/info.json"
    if not success_path.is_file() or not info_path.is_file():
        return False, "missing _SUCCESS.json or meta/info.json", None

    success = read_json(success_path)
    if "cleaning_version" not in success:
        return False, "missing cleaning_version in _SUCCESS.json", None

    info = read_json(info_path)
    if info.get("codebase_version") != "v3.0" or info.get("fps") != 30:
        return False, f"unexpected version/fps: {info.get('codebase_version')}/{info.get('fps')}", None

    features = info.get("features", {})
    missing = [key for key in REQUIRED_FEATURES if key not in features]
    if missing:
        return False, f"missing required features: {missing}", None

    tasks_path = path / "meta/tasks.parquet"
    tasks = pq.read_table(tasks_path)["task"].to_pylist() if tasks_path.is_file() else []
    task_name = tasks[0] if tasks else ""
    entry = {
        "path": str(path.resolve()),
        "task": task_name,
        "episodes": int(info.get("total_episodes", 0)),
        "frames": int(info.get("total_frames", 0)),
    }
    return True, "ok", entry


def _load_episode_lengths(path: Path) -> list[tuple[int, int]]:
    metadata = pa.concat_tables(
        [
            pq.read_table(p, columns=["episode_index", "length"])
            for p in sorted((path / "meta/episodes").rglob("*.parquet"))
        ]
    )
    rows = sorted(metadata.to_pylist(), key=lambda r: int(r["episode_index"]))
    return [(int(r["episode_index"]), int(r["length"])) for r in rows]


def _evenly_spaced(items: list[tuple[int, int]], count: int) -> list[tuple[int, int]]:
    if count >= len(items):
        return items
    if count <= 0:
        return []
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def _dir_date_key(entry: dict) -> tuple[str, str]:
    name = Path(entry["path"]).name
    match = re.search(r"(\d{8})(?:_washed)?$", name)
    return (match.group(1) if match else "", entry["path"])


def _apply_max_episodes_per_task(
    datasets: list[dict], max_episodes_per_task: int, *, newest_first: bool = True
) -> list[dict]:
    by_task = defaultdict(list)
    for entry in datasets:
        by_task[entry["task"]].append(entry)

    selected = []
    for task_entries in by_task.values():
        if newest_first:
            ordered = sorted(task_entries, key=_dir_date_key, reverse=True)
            remaining = max_episodes_per_task
            for entry in ordered:
                if remaining <= 0:
                    break
                eps = _load_episode_lengths(Path(entry["path"]))
                take = min(remaining, len(eps))
                chosen = eps[-take:] if take < len(eps) else eps
                updated = dict(entry)
                updated["episodes"] = [ep_idx for ep_idx, _ in chosen]
                updated["frames"] = sum(length for _, length in chosen)
                selected.append(updated)
                remaining -= take
            continue

        ep_lists = [_load_episode_lengths(Path(e["path"])) for e in task_entries]
        total_avail = sum(len(eps) for eps in ep_lists)
        target = min(max_episodes_per_task, total_avail)
        # Water-fill evenly across directories up to each directory's capacity.
        counts = [0] * len(task_entries)
        remaining = target
        while remaining > 0:
            progressed = False
            for i, eps in enumerate(ep_lists):
                if counts[i] < len(eps) and remaining > 0:
                    counts[i] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
        for entry, eps, count in zip(task_entries, ep_lists, counts, strict=True):
            if count <= 0:
                continue
            chosen = _evenly_spaced(eps, count)
            updated = dict(entry)
            updated["episodes"] = [ep_idx for ep_idx, _ in chosen]
            updated["frames"] = sum(length for _, length in chosen)
            selected.append(updated)
    return selected


def build_collection(
    roots: list[str],
    output_path: Path,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    max_episodes_per_task: int | None = None,
) -> dict:
    datasets = []
    skipped = []

    for root_str in roots:
        root = Path(root_str)
        if not root.is_dir():
            continue
        for candidate in sorted(root.iterdir()):
            if not candidate.is_dir():
                continue
            name = str(candidate)
            if include and not any(token in name for token in include):
                continue
            if exclude and any(token in name for token in exclude):
                continue
            ok, reason, entry = _validate_washed_dir(candidate)
            if not ok:
                skipped.append((name, reason))
                continue
            datasets.append(entry)

    if not datasets:
        raise ValueError(f"No valid washed datasets found under {roots}")

    if max_episodes_per_task is not None:
        if max_episodes_per_task <= 0:
            raise ValueError(f"--max-episodes-per-task must be positive, got {max_episodes_per_task}")
        datasets = _apply_max_episodes_per_task(datasets, max_episodes_per_task)

    task_stats = defaultdict(lambda: [0, 0, 0])
    for entry in datasets:
        ep_count = len(entry["episodes"]) if isinstance(entry["episodes"], list) else entry["episodes"]
        stats = task_stats[entry["task"] or "<empty>"]
        stats[0] += 1
        stats[1] += ep_count
        stats[2] += entry["frames"]

    collection = {"format": "lerobot_v3", "datasets": datasets}
    write_json(output_path, collection)

    print(f"Wrote {len(datasets)} datasets to {output_path}")
    if skipped:
        print(f"Skipped {len(skipped)} directories:")
        for name, reason in skipped:
            print(f"  - {name}: {reason}")
    print("\nSummary by task:")
    total_eps = sum(v[1] for v in task_stats.values())
    total_frames = sum(v[2] for v in task_stats.values())
    for task, (dirs, eps, frames) in sorted(task_stats.items(), key=lambda item: -item[1][2]):
        print(f"  {dirs:2d} dirs | {eps:5d} eps | {frames:8d} frames | {task}")
    print(f"\nTotal: {len(datasets)} dirs | {total_eps} eps | {total_frames} frames")
    return collection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", default=list(DEFAULT_ROOTS), help="Washed dataset parent directories.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/tianji_sharpa/washed_dataset.json"),
        help="Output dataset.json path.",
    )
    parser.add_argument("--include", nargs="*", default=None, help="Optional substrings to include.")
    parser.add_argument("--exclude", nargs="*", default=None, help="Optional substrings to exclude.")
    parser.add_argument(
        "--max-episodes-per-task",
        type=int,
        default=None,
        help="Optional cap on episodes per task, evenly distributed across directories.",
    )
    args = parser.parse_args()
    build_collection(
        args.roots,
        args.output,
        include=args.include,
        exclude=args.exclude,
        max_episodes_per_task=args.max_episodes_per_task,
    )


if __name__ == "__main__":
    main()
