"""Validate raw LeRobot v3 and cache numeric arrays; video files remain in place."""

import argparse
import json
from pathlib import Path

import numpy as np
from visual_preprocessing import camera_enabled

FIELDS = [
    ("left_arm_joint_pos", 7),
    ("left_hand_joint_pos", 22),
    ("right_arm_joint_pos", 7),
    ("right_hand_joint_pos", 22),
]
CAMERAS = ("head_color", "left_wrist_color", "right_wrist_color")
DIM = sum(n for _, n in FIELDS)


def vectors(table, key, width):
    import pyarrow.compute as pc

    col = table[key].combine_chunks()
    if col.null_count or not np.all(np.asarray(pc.list_value_length(col)) == width):
        raise ValueError(f"Invalid vector: {key}")
    array = np.asarray(col.values, dtype=np.float32).reshape(-1, width)
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite: {key}")
    return array


def compute_stats_diagnostics(stats, state_array, action_array, *, narrow_band_rad=0.05):
    """Audit q01/q99 tails, minmax compression ratios, and narrow-band / collapsed-quantile joints."""
    diagnostics = {}
    for name, array in (("state", state_array), ("actions", action_array)):
        raw = stats[name]
        q01 = np.asarray(raw["q01"], dtype=np.float64)
        q99 = np.asarray(raw["q99"], dtype=np.float64)
        vmin = np.asarray(raw["min"], dtype=np.float64)
        vmax = np.asarray(raw["max"], dtype=np.float64)
        q_span = q99 - q01
        mm_span = vmax - vmin
        qnorm = (array.astype(np.float64) - q01) / (q_span + 1e-6) * 2.0 - 1.0
        abs_qnorm = np.abs(qnorm)
        # Do not hide a collapsed quantile (q99 == q01) that still has real excursions (mm_span > 0).
        ratios = np.where(
            q_span >= 1e-6,
            mm_span / np.maximum(q_span, 1e-6),
            np.where(mm_span >= 1e-6, mm_span / 1e-6, 1.0),
        )
        collapsed_outlier_dims = [
            int(i) for i in np.flatnonzero((q_span < 1e-6) & (mm_span >= 1e-6))
        ]
        order = np.argsort(ratios)[::-1][:5]
        diagnostics[name] = {
            "count": int(len(array)),
            "max_abs_qnorm": float(np.max(abs_qnorm)) if len(array) else 0.0,
            "out_of_unit_frame_rate": float(np.mean(np.any(abs_qnorm > 1.0, axis=1))) if len(array) else 0.0,
            "below_minus_one_frame_rate": float(np.mean(np.any(qnorm < -1.0, axis=1))) if len(array) else 0.0,
            "max_minmax_to_q98_ratio": float(np.max(ratios)),
            "narrow_band_dims": [int(i) for i in np.flatnonzero(q_span < narrow_band_rad)],
            "collapsed_quantile_outlier_dims": collapsed_outlier_dims,
            "top_span_ratio_dims": [
                {
                    "dim": int(i),
                    "ratio": round(float(ratios[i]), 3),
                    "q98_span": round(float(q_span[i]), 6),
                    "minmax_span": round(float(mm_span[i]), 6),
                }
                for i in order
            ],
        }
    return diagnostics


def _load_source_contracts(
    sources,
    *,
    ignore_selection: bool = False,
    ignore_quality: bool = False,
    ignore_holdout_split: bool = False,
):
    """Discover per-source selection, temporal quality, segment-to-recording grouping, and holdout split."""
    selections = {}
    quality = {}
    recording_groups = {}
    holdout_val_episodes = {}
    has_any_selection = False
    has_any_quality = False

    for source in sources:
        root = Path(source).resolve()
        root_str = str(root)
        dataset_meta_path = root / "dataset.json"
        dataset_meta = json.loads(dataset_meta_path.read_text()) if dataset_meta_path.is_file() else {}

        sel_path = root / "meta/training_selection.json"
        if not sel_path.is_file():
            sel_path = root / "train_episodes.json"
        if not ignore_selection:
            if sel_path.is_file():
                sel_doc = json.loads(sel_path.read_text())
                if "training_episode_indices" in sel_doc:
                    selections[root_str] = [int(x) for x in sel_doc["training_episode_indices"]]
                    has_any_selection = True
            elif dataset_meta.get("generic_all_episode_training_allowed") is False:
                raise FileNotFoundError(
                    f"Source {root} forbids all-episode training (dataset.json) but lacks meta/training_selection.json"
                )

        if not ignore_quality:
            tq_path = root / "meta/temporal_quality.json"
            if not tq_path.is_file():
                tq_path = root / "temporal_quality.json"
            if tq_path.is_file():
                tq_doc = json.loads(tq_path.read_text())
                if isinstance(tq_doc.get("invalid_by_episode"), dict):
                    quality[root_str] = {
                        str(k): v for k, v in tq_doc["invalid_by_episode"].items()
                    }
                    has_any_quality = True
                elif isinstance(tq_doc.get("episodes"), dict):
                    quality[root_str] = {
                        str(k): (v.get("invalid_by_feature", {}) if isinstance(v, dict) else {})
                        for k, v in tq_doc["episodes"].items()
                    }
                    has_any_quality = True

        seg_path = root / "meta/segment_mapping.json"
        if seg_path.is_file():
            seg_doc = json.loads(seg_path.read_text())
            if isinstance(seg_doc, list):
                group_map = {}
                for row in seg_doc:
                    if isinstance(row, dict) and "washed_episode" in row and "source_episode" in row:
                        group_map[int(row["washed_episode"])] = int(row["source_episode"])
                if group_map:
                    recording_groups[root_str] = group_map

        if not ignore_holdout_split:
            hs_path = root / "meta/holdout_split.json"
            if hs_path.is_file():
                hs_doc = json.loads(hs_path.read_text())
                val_segs = hs_doc.get("val_washed_segments", hs_doc.get("val_episodes"))
                if isinstance(val_segs, list) and val_segs:
                    holdout_val_episodes[root_str] = {int(x) for x in val_segs}

    return (
        selections if has_any_selection else None,
        quality if has_any_quality else None,
        recording_groups,
        holdout_val_episodes,
    )


def prepare(
    sources,
    output,
    *,
    selections=None,
    quality=None,
    collection=None,
    prompt_overrides=None,
    val_ratio=0.0,
    split_seed=42,
    recording_groups=None,
    holdout_val_episodes=None,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not 0.0 <= float(val_ratio) < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    val_ratio = float(val_ratio)
    split_seed = int(split_seed)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite prepared dataset: {output}")
    arrays = {k: [] for k in ("state", "actions", "timestamp", "episode", "task", "obs_valid", "action_valid", "target_end")}
    episodes, tasks = [], []
    offset = 0
    visual_preprocessing = None
    for source in sources:
        root = Path(source).resolve()
        info = json.loads((root / "meta/info.json").read_text())
        policy = info.get("visual_preprocessing", {})
        if visual_preprocessing is None:
            visual_preprocessing = policy
        elif visual_preprocessing != policy:
            raise ValueError("Sources must use the same visual preprocessing policy")
        if info["codebase_version"] != "v3.0":
            raise ValueError(f"Expected v3.0: {root}")
        keys = [
            f"{prefix}.{field}" for prefix in ("observation.state", "action") for field, _ in FIELDS
        ]
        keys += ["timestamp", "episode_index", "task_index", "frame_index", "index"]
        table = pa.concat_tables(
            [
                pq.read_table(p, columns=keys)
                for p in sorted((root / "data").glob("chunk-*/file-*.parquet"))
            ]
        )
        if len(table) != info["total_frames"] or not np.array_equal(
            np.asarray(table["index"]), np.arange(len(table))
        ):
            raise ValueError("Frame count/index mismatch")
        state, action = [
            np.concatenate([vectors(table, f"{prefix}.{f}", n) for f, n in FIELDS], axis=-1)
            for prefix in ("observation.state", "action")
        ]
        ts = np.asarray(table["timestamp"], dtype=np.float64)
        if not np.isfinite(ts).all():
            raise ValueError("Invalid timestamp")
        source_tasks = pq.read_table(root / "meta/tasks.parquet").to_pylist()
        task_map = {}
        for row in source_tasks:
            task_map[int(row["task_index"])] = len(tasks)
            tasks.append(str(row["task"]))
        tid = np.asarray(
            [task_map[int(i)] for i in np.asarray(table["task_index"])], dtype=np.int32
        )
        # Episode parquet files may contain different optional per-feature
        # statistics. Read only the structural fields used below; all numeric
        # training statistics are recomputed from actual frames, never these.
        episode_keys = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
        episode_keys += [
            f"videos/observation.images.{camera}/{field}"
            for camera in CAMERAS
            for field in ("chunk_index", "file_index", "from_timestamp")
        ]
        source_eps = [
            row
            for p in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
            for row in pq.read_table(p, columns=episode_keys).to_pylist()
        ]
        source_eps.sort(key=lambda row: row["dataset_from_index"])
        if len(source_eps) != info["total_episodes"]:
            raise ValueError("Episode count mismatch")
        eid = np.full(len(table), -1, dtype=np.int32)
        if selections is not None and str(root) in selections:
            selected = set(selections[str(root)])
        else:
            selected = {int(r["episode_index"]) for r in source_eps}
        if not selected <= {int(r["episode_index"]) for r in source_eps}:
            raise ValueError("Selected recording is missing")
        source_quality = quality.get(str(root), {}) if quality is not None else {}
        source_groups = (recording_groups or {}).get(str(root), {})
        if not source_groups:
            seg_path = root / "meta/segment_mapping.json"
            if seg_path.is_file():
                seg_doc = json.loads(seg_path.read_text())
                if isinstance(seg_doc, list):
                    source_groups = {
                        int(row["washed_episode"]): int(row["source_episode"])
                        for row in seg_doc
                        if isinstance(row, dict) and "washed_episode" in row and "source_episode" in row
                    }
        kept = []
        for row in source_eps:
            a, b = int(row["dataset_from_index"]), int(row["dataset_to_index"])
            if not 0 <= a < b <= len(table) or b - a != row["length"] or np.any(eid[a:b] != -1):
                raise ValueError("Invalid episode range")
            if not np.all(np.asarray(table["episode_index"])[a:b] == row["episode_index"]):
                raise ValueError("Episode index mismatch")
            if not np.array_equal(
                np.asarray(table["frame_index"])[a:b], np.arange(b - a)
            ) or np.any(np.diff(ts[a:b]) <= 0):
                raise ValueError("Frame ordering mismatch")
            if int(row["episode_index"]) not in selected:
                continue
            override = (prompt_overrides or {}).get(str(root), {}).get(str(row["episode_index"]))
            if override is not None:
                if override not in tasks:
                    tasks.append(override)
                tid[a:b] = tasks.index(override)
            videos = {}
            for camera in CAMERAS:
                key = "observation.images." + camera
                pre = "videos/" + key
                path = root / info["video_path"].format(
                    video_key=key,
                    chunk_index=int(row[pre + "/chunk_index"]),
                    file_index=int(row[pre + "/file_index"]),
                )
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
                videos[camera] = {
                    "path": str(path),
                    "offset": float(row[pre + "/from_timestamp"]),
                }
            eid[a:b] = len(episodes)
            kept.append(np.arange(a, b))
            masks = source_quality.get(str(row["episode_index"]), {})
            obs = np.ones(b - a, dtype=bool)
            act = np.ones(b - a, dtype=bool)
            for prefix, valid in (("observation.state", obs), ("action", act)):
                keys = [f"{prefix}.{field}" for field, _ in FIELDS]
                if prefix == "observation.state":
                    keys += ["observation.images." + c for c in CAMERAS if camera_enabled(policy, c)]
                for key in keys:
                    for lo, hi in masks.get(key, []):
                        if not 0 <= lo < hi <= b - a:
                            raise ValueError(f"Invalid mask: {key}: {lo, hi}")
                        valid[lo:hi] = False
            # Do not cross a missing/bad target or a large timestamp discontinuity (> 1.5 / fps).
            # All masks are a valid prefix, so RTC never receives a bad clean prefix.
            length = b - a
            local = np.arange(length, dtype=np.int64)
            barrier = np.full(length, length, dtype=np.int64)
            if length > 1:
                dt_gap = np.diff(ts[a:b]) > (1.5 / float(info["fps"]))
                barrier[:-1] = np.where(dt_gap, local[:-1] + 1, barrier[:-1])
            barrier = np.where(~act, local, barrier)
            ends = np.minimum.accumulate(barrier[::-1])[::-1]
            arrays["obs_valid"].append(obs)
            arrays["action_valid"].append(act)
            arrays["target_end"].append(ends + offset)
            src_ep_idx = int(row["episode_index"])
            ep_entry = {
                "start": offset,
                "end": offset + length,
                "source": str(root),
                "source_episode": src_ep_idx,
                "fps": float(info["fps"]),
                "videos": videos,
            }
            if src_ep_idx in source_groups:
                ep_entry["source_recording"] = int(source_groups[src_ep_idx])
            episodes.append(ep_entry)
            offset += length
        take = np.concatenate(kept) if kept else np.empty(0, dtype=np.int64)
        for key, val in zip(("state", "actions", "timestamp", "episode", "task"), (state, action, ts, eid, tid), strict=True):
            arrays[key].append(val[take])
        print(
            json.dumps({"source": str(root), "episodes": len(source_eps), "frames": len(table)}),
            flush=True,
        )
    output.mkdir(parents=True)
    arrays = {key: np.concatenate(parts) for key, parts in arrays.items()}
    all_valid = arrays["obs_valid"] & arrays["action_valid"]
    split_info = None
    explicit_holdout = bool(holdout_val_episodes)
    if val_ratio > 0.0 or explicit_holdout:
        use_manifest_holdout = False
        val_ep_ids = []
        train_ep_ids = []
        if explicit_holdout:
            for ep_idx, ep in enumerate(episodes):
                val_set = holdout_val_episodes.get(ep["source"], set())
                if ep["source_episode"] in val_set:
                    val_ep_ids.append(ep_idx)
                else:
                    train_ep_ids.append(ep_idx)
            if val_ep_ids and train_ep_ids:
                use_manifest_holdout = True
            elif val_ratio <= 0.0:
                raise ValueError("Provided holdout_val_episodes produced an empty train or val split")
        if use_manifest_holdout:
            split_mode = "source_holdout_manifest"
        else:
            # Group washed segments by original source recording so siblings never split across train/val.
            groups = {}
            for ep_idx, ep in enumerate(episodes):
                group_key = (ep["source"], ep.get("source_recording", ep["source_episode"]))
                groups.setdefault(group_key, []).append(ep_idx)
            group_keys = list(groups.keys())
            if len(group_keys) < 2:
                raise ValueError("Recording-level validation split requires at least 2 distinct source recordings")
            num_val_groups = min(len(group_keys) - 1, max(1, int(round(len(group_keys) * val_ratio))))
            perm = np.random.default_rng(split_seed).permutation(len(group_keys)).tolist()
            val_group_keys = {group_keys[i] for i in perm[:num_val_groups]}
            val_ep_ids = sorted(ep_idx for gk in val_group_keys for ep_idx in groups[gk])
            train_ep_ids = sorted(ep_idx for gk in group_keys if gk not in val_group_keys for ep_idx in groups[gk])
            split_mode = "source_recording_group_random"
        train_ep_set = set(train_ep_ids)
        train_frame_mask = np.isin(arrays["episode"], list(train_ep_set))
        val_frame_mask = ~train_frame_mask
        anchors = np.flatnonzero(all_valid & train_frame_mask)
        val_anchors = np.flatnonzero(all_valid & val_frame_mask)
        if not len(anchors) or not len(val_anchors):
            raise ValueError("Train/val episode split produced an empty anchor set")
        np.save(output / "anchors.npy", anchors)
        np.save(output / "val_anchors.npy", val_anchors)
        split_info = {
            "mode": split_mode,
            "seed": split_seed,
            "val_ratio": val_ratio,
            "train_episodes": train_ep_ids,
            "val_episodes": val_ep_ids,
            "train_anchors": int(len(anchors)),
            "val_anchors": int(len(val_anchors)),
        }
        (output / "split.json").write_text(json.dumps(split_info, indent=2) + "\n")
    else:
        train_frame_mask = np.ones(offset, dtype=bool)
        anchors = np.flatnonzero(all_valid)
        if not len(anchors):
            raise ValueError("No valid training observations/targets")
        np.save(output / "anchors.npy", anchors)
    stats = {}
    stat_arrays = {}
    for key, array in arrays.items():
        np.save(output / (key + ".npy"), array)
        if key in ("state", "actions"):
            mask = arrays["obs_valid" if key == "state" else "action_valid"] & train_frame_mask
            selected_array = array[mask]
            stat_arrays[key] = selected_array
            # Exact quantiles over all original training-split frames, per physical dimension.
            # Do not duplicate tail padding or reweight frames by chunk membership.
            q01, q99 = np.stack(
                [np.quantile(selected_array[:, i], [0.01, 0.99], method="linear") for i in range(DIM)],
                axis=1,
            )
            stats[key] = {
                "q01": q01.tolist(),
                "q99": q99.tolist(),
                "min": selected_array.min(0).tolist(),
                "max": selected_array.max(0).tolist(),
                "mean": selected_array.mean(0, dtype=np.float64).tolist(),
                "std": selected_array.std(0, dtype=np.float64).tolist(),
                "count": len(selected_array),
            }
    diagnostics = compute_stats_diagnostics(stats, stat_arrays["state"], stat_arrays["actions"])
    metadata = {
        "version": 1,
        "frames": offset,
        "episodes": episodes,
        "tasks": tasks,
        "fields": FIELDS,
        "cameras": CAMERAS,
        "action_dim": DIM,
        "action_mode": "absolute_joint",
        "normalization": "q01q99",
        "state_clip_range": [-1.0, 1.0],
        "sources": [str(Path(s).resolve()) for s in sources],
        "collection": collection,
        "prompt_overrides": prompt_overrides or {},
        "anchors": len(anchors),
        **({"split": split_info} if split_info is not None else {}),
        "invalid_observation_frames": int((~arrays["obs_valid"]).sum()),
        "invalid_action_frames": int((~arrays["action_valid"]).sum()),
        "quality_policy": "Selected recordings only; field-specific source clocks; contiguous valid action prefixes, padding excluded; no frame splicing",
        "temporal_quality": quality,
        "visual_preprocessing": visual_preprocessing or {},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    (output / "stats.json").write_text(json.dumps(stats, indent=2))
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(
        json.dumps(
            {
                "prepared": str(output),
                "frames": offset,
                "episodes": len(episodes),
                "min_episode_length": min(e["end"] - e["start"] for e in episodes),
                "train_anchors": len(anchors),
                **({"val_anchors": split_info["val_anchors"]} if split_info is not None else {}),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.0, help="Optional recording-level held-out validation ratio in [0, 1)")
    parser.add_argument("--split-seed", type=int, default=42, help="Deterministic seed for recording-level train/val split")
    parser.add_argument("--ignore-source-selection", action="store_true", help="Ignore meta/training_selection.json (include all source episodes)")
    parser.add_argument("--ignore-source-quality", action="store_true", help="Ignore meta/temporal_quality.json invalid frame masks")
    parser.add_argument("--ignore-holdout-split", action="store_true", help="Ignore meta/holdout_split.json and generate a fresh recording-level split")
    args = parser.parse_args()
    selections, quality, recording_groups, holdout_val = _load_source_contracts(
        args.sources,
        ignore_selection=args.ignore_source_selection,
        ignore_quality=args.ignore_source_quality,
        ignore_holdout_split=args.ignore_holdout_split,
    )
    prepare(
        args.sources,
        args.output,
        selections=selections,
        quality=quality,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        recording_groups=recording_groups,
        holdout_val_episodes=holdout_val if args.val_ratio > 0.0 else None,
    )
