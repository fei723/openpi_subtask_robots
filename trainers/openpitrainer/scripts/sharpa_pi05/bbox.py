"""Camera-specific box supervision for prepared Tianji + Sharpa datasets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from visual_preprocessing import camera_enabled

CAMERA = "right_wrist_color"
OBJECTS = ("pipette_nozzle", "target_tip_in_rack")
LEGACY_OBJECTS = ("pipette_nozzle", "tip_opening")
LEGACY_QUERY_IDS = ((56839,), (8816,))
OBJECT_QUERIES = (
    "Locate the pipette nozzle.",
    "Locate the target pipette tip still in the rack.",
)
TASK4_OBJECTS = ("pipette_tip", "vial_mouth", "plate_well")
TASK4_QUERIES = (
    "Locate the disposable tip attached to the pipette.",
    "Locate the opening of the reagent vial.",
    "Locate the upper-left well of the plate.",
)
LEFT_CROP_CAMERA = "left_wrist_color"
LEFT_CROP_QUERIES = (
    "Locate the pipette nozzle in the close-up image.",
    "Locate the target pipette tip still in the rack in the close-up image.",
)
HEAD_CAMERA = "head_color"
OPENBAG_OBJECTS = ("bag_top_opening",)
OPENBAG_QUERIES = ("Locate the opening of the transparent bag in the head camera image.",)
V3_BOX_OBJECTS = ("bottle_id_0", "bottle_id_1", "bottle_id_2", "selected_bottle", "rack_bottom_left_slot")
V3_POINT_OBJECTS = tuple(name + "_point" for name in V3_BOX_OBJECTS)
V3_SUBJECTS = (
    "test tube ID 0, numbered initially by rows from top to bottom and left to right",
    "test tube ID 1, numbered initially by rows from top to bottom and left to right",
    "test tube ID 2, numbered initially by rows from top to bottom and left to right",
    "the test tube selected by the instruction, including while held",
    "the bottom-left circular placement slot of the clear plastic rack",
)
V3_QUERIES = tuple(f"In the head image, locate {name}." for name in V3_SUBJECTS)
V3_QUERIES += tuple(
    f"In the head image, locate the {'placement' if i == 4 else 'grasp'} point of {name}."
    for i, name in enumerate(V3_SUBJECTS)
)
V3_SEMANTIC_BOX_OBJECTS = ("selected_bottle", "rack_bottom_left_slot")
V3_SEMANTIC_BOX_QUERIES = (
    "In the head image, locate the test tube selected by the instruction, including while held.",
    "In the head image, locate the bottom-left circular placement slot of the clear plastic rack.",
)
BOX_OBJECTS = {1: LEGACY_OBJECTS, 2: OBJECTS, 3: TASK4_OBJECTS, 4: OBJECTS, 5: OPENBAG_OBJECTS,
               6: V3_BOX_OBJECTS + V3_POINT_OBJECTS, 7: V3_SEMANTIC_BOX_OBJECTS}
BOX_QUERIES = {1: ("nozzle", "opening"), 2: OBJECT_QUERIES, 3: TASK4_QUERIES,
               4: LEFT_CROP_QUERIES, 5: OPENBAG_QUERIES, 6: V3_QUERIES, 7: V3_SEMANTIC_BOX_QUERIES}
VALID_CAMERAS = (HEAD_CAMERA, LEFT_CROP_CAMERA, CAMERA)
GENERIC_SCHEMA_VERSIONS = (8, "generic_v1")
LOC_START = 256000
LOC_BINS = 1024
COORDS = 4


def query_coord_counts(version):
    return (4,) * 5 + (2,) * 5 if version == 6 else (COORDS,) * len(BOX_OBJECTS[version])


def encode_bbox_queries(version, *, queries=None):
    if version == 1 and (queries is None or tuple(queries) == BOX_QUERIES[1]):
        return LEGACY_QUERY_IDS

    import sentencepiece
    from openpi.shared import download

    query_list = tuple(queries) if queries is not None else BOX_QUERIES[version]
    if not query_list or any(not isinstance(q, str) or not q.strip() for q in query_list):
        raise ValueError("BBox queries must be nonempty strings")
    path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(path))
    if any(tokenizer.piece_to_id(f"<loc{i:04d}>") != LOC_START + i for i in range(LOC_BINS)):
        raise ValueError("BBox supervision requires the PaliGemma coordinate-token vocabulary")
    return tuple(tuple(tokenizer.encode(query)) for query in query_list)


def _letterbox_transform(width, height, model_size=224):
    """Match OpenPI's ResizeImages(224, 224): PIL resize followed by centered padding."""
    ratio = max(width / model_size, height / model_size)
    resized_width, resized_height = int(width / ratio), int(height / ratio)
    pad_x, pad_y = (model_size - resized_width) // 2, (model_size - resized_height) // 2
    return (
        np.asarray([resized_width / width, resized_height / height] * 2),
        np.asarray([pad_x, pad_y] * 2),
        np.full(4, model_size),
    )


def _parse_generic_targets(labels):
    raw_targets = labels.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("Generic bbox schema requires a nonempty 'targets' list")
    reserved = {"episode_index", "frame_index", "source", "dataset_id"}
    objects, queries, coord_counts = [], [], []
    seen = set()
    for item in raw_targets:
        if not isinstance(item, dict):
            raise ValueError("Each generic target entry must be a JSON object")
        name = item.get("name")
        kind = item.get("kind")
        query = item.get("query")
        if not isinstance(name, str) or not name.strip() or name in reserved or name in seen:
            raise ValueError(f"Invalid or duplicate generic target name: {name!r}")
        if kind not in ("box", "point"):
            raise ValueError(f"Generic target {name!r} kind must be 'box' or 'point', got {kind!r}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Generic target {name!r} requires a nonempty query string")
        seen.add(name)
        objects.append(name)
        queries.append(query)
        coord_counts.append(4 if kind == "box" else 2)
    return tuple(objects), tuple(queries), tuple(coord_counts)


def _generic_box_geometry(labels, metadata, sources, camera, crop):
    image_size = labels.get("image_size")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or any(type(v) is not int or v < 1 for v in image_size)
    ):
        raise ValueError(f"Invalid image_size: {image_size!r}")
    width, height = image_size
    coord_space = labels.get("coordinate_space")
    policy = metadata.get("visual_preprocessing", {})
    if coord_space == "crop_xyxy_pixels":
        if not crop or crop.get("xywh", [None] * 4)[2:] != [width, height]:
            raise ValueError(f"Crop boxes for {camera} require matching camera_crops xywh size {[width, height]}")
        if width == height:
            return np.ones(4), np.zeros(4), np.asarray([width, height] * 2)
        return _letterbox_transform(width, height)
    if coord_space == "full_image_xyxy_pixels":
        if crop or policy.get("camera_sources", {}).get(camera, camera) != camera:
            raise ValueError(f"Full-image boxes require an uncropped original {camera} camera")
        for source in sources:
            info_path = Path(source) / "meta/info.json"
            if info_path.is_file():
                info = json.loads(info_path.read_text())
                actual_height, actual_width, _ = info["features"][f"observation.images.{camera}"]["shape"]
                if [width, height] != [actual_width, actual_height]:
                    raise ValueError(
                        f"Full-image box image_size {[width, height]} != source {camera} {[actual_width, actual_height]}"
                    )
        return _letterbox_transform(width, height)
    raise ValueError(f"Unsupported coordinate_space: {coord_space!r}")


def _box_geometry(labels, metadata, source, crop):
    width, height = labels["image_size"]
    if labels["version"] == 4:
        info = json.loads((Path(source) / "meta/info.json").read_text())
        policy = metadata.get("visual_preprocessing", {})
        if (policy.get("camera_sources", {}).get(LEFT_CROP_CAMERA) != CAMERA
                or not camera_enabled(policy, CAMERA)
                or not crop or crop["xywh"][2:] != [width, height] or width != height
                or labels["coordinate_space"] != "crop_xyxy_pixels"
                or info["features"][f"observation.images.{LEFT_CROP_CAMERA}"]["shape"] != [height, width, 3]
                or info["features"][f"observation.images.{CAMERA}"]["shape"] != crop["source_shape"]
                or CAMERA in policy.get("camera_crops", {})):
            raise ValueError("Task 3 left-crop boxes require a left crop from the full right-wrist camera")
        return np.ones(4), np.zeros(4), np.asarray([width, height] * 2)
    if labels["version"] not in (3, 5, 6, 7):
        if (not crop or crop["xywh"][2:] != [width, height] or width != height
                or labels["coordinate_space"] != "crop_xyxy_pixels"):
            raise ValueError("Task 3 bbox labels require the matching square right-wrist crop")
        return np.ones(4), np.zeros(4), np.asarray([width, height] * 2)

    info = json.loads((Path(source) / "meta/info.json").read_text())
    camera = HEAD_CAMERA if labels["version"] in (5, 6, 7) else CAMERA
    actual_height, actual_width, _ = info["features"][f"observation.images.{camera}"]["shape"]
    policy = metadata.get("visual_preprocessing", {})
    if (crop or policy.get("camera_sources", {}).get(camera, camera) != camera
            or [width, height] != [actual_width, actual_height]
            or width < 1 or height < 1 or labels["coordinate_space"] != "full_image_xyxy_pixels"):
        raise ValueError("Full-image boxes require the original supervised camera and its pixel size")
    return _letterbox_transform(width, height)


def load_bbox_targets(dataset, annotations):
    dataset = Path(dataset)
    metadata = json.loads((dataset / "metadata.json").read_text())
    raw = Path(annotations).read_bytes()
    labels = json.loads(raw)
    version = labels.get("version")
    is_generic = version in GENERIC_SCHEMA_VERSIONS
    if not is_generic and version not in BOX_OBJECTS:
        raise ValueError(f"Unsupported bbox schema: {version}")
    crop_policy = metadata.get("visual_preprocessing", {})
    sources = metadata["sources"]
    if is_generic:
        camera = labels.get("camera")
        if camera not in VALID_CAMERAS or not camera_enabled(crop_policy, camera):
            raise ValueError(f"Generic bbox labels require an enabled Sharpa camera, got {camera!r}")
        objects, queries, coord_counts = _parse_generic_targets(labels)
        crop = crop_policy.get("camera_crops", {}).get(camera)
        if len(sources) == 1 and labels.get("dataset_id") is not None:
            if labels["dataset_id"] != Path(sources[0]).name:
                raise ValueError("BBox labels dataset_id does not match the prepared source")
        if labels.get("dataset_ids") is not None:
            known = {Path(s).name for s in sources} | set(sources)
            if not set(labels["dataset_ids"]) <= known:
                raise ValueError("BBox labels dataset_ids contain unknown sources")
        scale, offset, model_size = _generic_box_geometry(labels, metadata, sources, camera, crop)
        # Support joining by (source/dataset_id, episode_index) across multi-source datasets.
        source_names = [Path(s).name for s in sources]
        unique_names = {name for name in source_names if source_names.count(name) == 1}
        episodes_by_source = {}
        for ep in metadata["episodes"]:
            ep_source = ep.get("source", sources[0])
            episodes_by_source[(ep_source, ep["source_episode"])] = ep
            name = Path(ep_source).name
            if name in unique_names:
                episodes_by_source[(name, ep["source_episode"])] = ep
        default_source = sources[0] if len(sources) == 1 else None
        allowed_row_keys = {"episode_index", "frame_index", "source", "dataset_id", *objects}
    else:
        camera = LEFT_CROP_CAMERA if version == 4 else HEAD_CAMERA if version in (5, 6, 7) else CAMERA
        objects = BOX_OBJECTS[version]
        queries = BOX_QUERIES[version]
        coord_counts = query_coord_counts(version)
        crop = crop_policy.get("camera_crops", {}).get(camera)
        if (
            labels.get("camera") != camera
            or len(sources) != 1
            or labels.get("dataset_id") != Path(sources[0]).name
            or not camera_enabled(crop_policy, camera)
        ):
            raise ValueError("BBox labels must match their prepared single-source camera view")
        scale, offset, model_size = _box_geometry(labels, metadata, sources[0], crop)
        episodes = {ep["source_episode"]: ep for ep in metadata["episodes"]}
        allowed_row_keys = {"episode_index", "frame_index", *objects}

    size = np.asarray(labels["image_size"] * 2)
    targets = np.full((metadata["frames"], len(objects), COORDS), -1, dtype=np.int32)
    seen = set()
    rows = labels["annotations"]
    if not isinstance(rows, list):
        raise ValueError("annotations must be a list of frame records")
    for row in rows:
        episode_id, frame_id = row["episode_index"], row["frame_index"]
        if type(episode_id) is not int or type(frame_id) is not int:
            raise ValueError(f"Unknown episode or invalid frame index: {episode_id}, {frame_id}")
        if is_generic:
            row_source = row.get("source", row.get("dataset_id", default_source))
            if row_source is None or (row_source, episode_id) not in episodes_by_source:
                raise ValueError(
                    f"Unknown source/episode in multi-source bbox label: source={row_source!r}, episode={episode_id}"
                )
            episode = episodes_by_source[(row_source, episode_id)]
        else:
            if episode_id not in episodes:
                raise ValueError(f"Unknown episode or invalid frame index: {episode_id}, {frame_id}")
            episode = episodes[episode_id]
        index = episode["start"] + frame_id
        if not episode["start"] <= index < episode["end"] or index in seen:
            raise ValueError(f"Duplicate or out-of-range label: episode {episode_id}, frame {frame_id}")
        seen.add(index)
        if row.keys() - allowed_row_keys:
            raise ValueError(f"Unexpected fields at episode {episode_id}, frame {frame_id}")
        for slot, name in enumerate(objects):
            if row.get(name) is None:
                continue
            box = np.asarray(row[name], dtype=np.float64)
            n = coord_counts[slot]
            if (box.shape != (n,) or not np.isfinite(box).all()
                    or np.any(box < 0) or np.any(box > size[:n])
                    or (n == 4 and np.any(box[2:] <= box[:2]))):
                raise ValueError(f"Invalid {name} geometry at episode {episode_id}, frame {frame_id}")
            # PaliGemma serializes boxes as ymin, xmin, ymax, xmax.
            # Points use v,u and exactly two supervised tokens; the rest stay masked.
            quantized = np.clip(np.floor((box * scale[:n] + offset[:n]) / model_size[:n] * LOC_BINS), 0, LOC_BINS - 1)
            targets[index, slot, :n] = quantized[[1, 0, 3, 2] if n == 4 else [1, 0]]

    anchors = np.load(dataset / "anchors.npy", mmap_mode="r")
    valid = targets[anchors, :, 0] >= 0
    count = int(valid.any(axis=1).sum())
    if not count:
        raise ValueError("No bbox label matches a valid training anchor")
    summary = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "version": version,
        "dataset_id": labels.get("dataset_id", Path(sources[0]).name if len(sources) == 1 else "multi_source"),
        "camera": camera,
        "objects": list(objects),
        "queries": list(queries),
        "query_coord_counts": list(coord_counts),
        "image_size": labels["image_size"],
        "train_anchors": len(anchors),
        "labeled_anchors": count,
        "labeled_anchors_by_object": dict(zip(objects, valid.sum(axis=0).tolist(), strict=True)),
    }
    return targets, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Prepared OpenPI dataset directory")
    parser.add_argument("--annotations", required=True, help="Reviewed box annotation JSON")
    args = parser.parse_args()
    _, report = load_bbox_targets(args.dataset, args.annotations)
    print(json.dumps(report, indent=2))
