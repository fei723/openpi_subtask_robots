"""Task 3 right-wrist box supervision for an existing prepared dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from visual_preprocessing import camera_enabled

CAMERA = "right_wrist_color"
OBJECTS = ("pipette_nozzle", "tip_opening")
# PaliGemma's tokens for '▁nozzle', '▁opening', and <loc0000>...<loc1023>.
OBJECT_TOKENS = (56839, 8816)
LOC_START = 256000
LOC_BINS = 1024
COORDS = 4


def load_bbox_targets(dataset, annotations):
    dataset = Path(dataset)
    metadata = json.loads((dataset / "metadata.json").read_text())
    raw = Path(annotations).read_bytes()
    labels = json.loads(raw)
    crop_policy = metadata.get("visual_preprocessing", {})
    crop = crop_policy.get("camera_crops", {}).get(CAMERA)
    sources = metadata["sources"]
    if (
        labels.get("version") != 1
        or labels.get("camera") != CAMERA
        or len(sources) != 1
        or labels.get("dataset_id") != Path(sources[0]).name
        or not camera_enabled(crop_policy, CAMERA)
        or not crop
        or crop["xywh"][2] != crop["xywh"][3]
        or labels.get("image_size") != crop["xywh"][2:]
        or labels.get("coordinate_space") != "crop_xyxy_pixels"
    ):
        raise ValueError("BBox labels must match the prepared single-source right-wrist crop and its pixel size")

    size = np.asarray(labels["image_size"] * 2)
    episodes = {ep["source_episode"]: ep for ep in metadata["episodes"]}
    targets = np.full((metadata["frames"], len(OBJECTS), COORDS), -1, dtype=np.int32)
    seen = set()
    rows = labels["annotations"]
    if not isinstance(rows, list):
        raise ValueError("annotations must be a list of frame records")
    for row in rows:
        episode_id, frame_id = row["episode_index"], row["frame_index"]
        if type(episode_id) is not int or episode_id not in episodes or type(frame_id) is not int:
            raise ValueError(f"Unknown episode or invalid frame index: {episode_id}, {frame_id}")
        episode = episodes[episode_id]
        index = episode["start"] + frame_id
        if not episode["start"] <= index < episode["end"] or index in seen:
            raise ValueError(f"Duplicate or out-of-range label: episode {episode_id}, frame {frame_id}")
        seen.add(index)
        if row.keys() - {"episode_index", "frame_index", *OBJECTS}:
            raise ValueError(f"Unexpected fields at episode {episode_id}, frame {frame_id}")
        for slot, name in enumerate(OBJECTS):
            if row.get(name) is None:
                continue
            box = np.asarray(row[name], dtype=np.float64)
            if (box.shape != (COORDS,) or not np.isfinite(box).all()
                    or np.any(box < 0) or np.any(box > size) or np.any(box[2:] <= box[:2])):
                raise ValueError(f"Invalid {name} xyxy at episode {episode_id}, frame {frame_id}")
            # PaliGemma serializes boxes as ymin, xmin, ymax, xmax.
            quantized = np.clip(np.floor(box / size * LOC_BINS), 0, LOC_BINS - 1)
            targets[index, slot] = quantized[[1, 0, 3, 2]]

    anchors = np.load(dataset / "anchors.npy", mmap_mode="r")
    valid = targets[anchors, :, 0] >= 0
    count = int(valid.any(axis=1).sum())
    if not count:
        raise ValueError("No bbox label matches a valid training anchor")
    summary = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_id": labels["dataset_id"],
        "camera": CAMERA,
        "objects": list(OBJECTS),
        "image_size": labels["image_size"],
        "train_anchors": len(anchors),
        "labeled_anchors": count,
        "labeled_anchors_by_object": dict(zip(OBJECTS, valid.sum(axis=0).tolist(), strict=True)),
    }
    return targets, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Prepared OpenPI dataset directory")
    parser.add_argument("--annotations", required=True, help="Reviewed box annotation JSON")
    args = parser.parse_args()
    _, report = load_bbox_targets(args.dataset, args.annotations)
    print(json.dumps(report, indent=2))
