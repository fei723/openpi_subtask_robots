"""Publish fully committed local Orbax checkpoints to the OSS mount with rolling train_state pruning."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

ARCHIVE_TRAIN_STATE_POLICIES = ("latest", "all", "none")


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _prune_older_train_states(archive: Path, current_step: int) -> list[int]:
    """Remove archived train_state/ from older completed checkpoints after a newer one is committed."""
    checkpoints_root = archive / "checkpoints"
    pruned_steps: list[int] = []
    if not checkpoints_root.is_dir():
        return pruned_steps
    for entry in sorted(checkpoints_root.iterdir()):
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        step = int(entry.name)
        if step >= current_step:
            continue
        marker_path = entry / "archive_complete.json"
        train_state_dir = entry / "train_state"
        if not marker_path.is_file() or not train_state_dir.exists():
            continue
        shutil.rmtree(train_state_dir)
        marker = json.loads(marker_path.read_text())
        marker["train_state_archived"] = False
        marker["train_state_pruned_by_step"] = int(current_step)
        if isinstance(marker.get("files"), list):
            marker["files"] = [
                item for item in marker["files"]
                if not str(item.get("path", "")).startswith("train_state/")
            ]
        _write_json_atomic(marker_path, marker)
        pruned_steps.append(step)
    return pruned_steps


def archive_checkpoint(
    checkpoint,
    archive,
    *,
    completed_step,
    steps_per_epoch,
    resume_completed_epochs=0,
    resume_completed_updates=0,
    archive_train_state="latest",
):
    if archive_train_state not in ARCHIVE_TRAIN_STATE_POLICIES:
        raise ValueError(
            f"Unsupported archive_train_state={archive_train_state!r}; "
            f"expected one of {ARCHIVE_TRAIN_STATE_POLICIES}"
        )
    source, archive = Path(checkpoint), Path(archive)
    target = archive / "checkpoints" / str(completed_step)
    include_train_state = archive_train_state != "none"

    files = []
    for p in source.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(source)
        if not include_train_state and rel.parts and rel.parts[0] == "train_state":
            continue
        files.append(p)

    for p in files:
        (target / p.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
    stale_marker = target / "archive_complete.json"
    if stale_marker.is_file():
        stale_marker.unlink()

    def copy(p):
        dst = target / p.relative_to(source)
        tmp = dst.with_name(dst.name + ".tmp")
        try:
            with p.open("rb") as reader, tmp.open("wb") as writer:
                shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
            if tmp.stat().st_size != p.stat().st_size:
                raise OSError(f"Incomplete checkpoint copy: {dst}")
            tmp.replace(dst)
        except BaseException:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return {"path": str(p.relative_to(source)), "bytes": p.stat().st_size}

    with ThreadPoolExecutor(max_workers=8) as pool:
        copied = list(pool.map(copy, files))

    required = ["params/_METADATA", "training_manifest.json", "workbench.json"]
    if include_train_state:
        required.append("train_state/_METADATA")
    for name in required:
        if not (target / name).is_file():
            raise FileNotFoundError(target / name)

    marker = dict(
        step=completed_step,
        epoch=resume_completed_epochs + (completed_step - resume_completed_updates) / steps_per_epoch,
        path=str(target),
        archive_train_state=archive_train_state,
        train_state_archived=include_train_state,
        files=copied,
    )
    _write_json_atomic(target / "archive_complete.json", marker)
    _write_json_atomic(archive / "latest_checkpoint.json", marker)

    pruned_steps: list[int] = []
    if archive_train_state == "latest":
        pruned_steps = _prune_older_train_states(archive, int(completed_step))

    summary = {k: v for k, v in marker.items() if k != "files"}
    if pruned_steps:
        summary["pruned_train_state_steps"] = pruned_steps
    print("CHECKPOINT_ARCHIVED " + json.dumps(summary), flush=True)
    return summary
