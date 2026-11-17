"""Publish fully committed local Orbax checkpoints to the OSS mount."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil


def archive_checkpoint(checkpoint, archive, *, completed_step, steps_per_epoch,
                       resume_completed_epochs=0, resume_completed_updates=0):
    source, archive = Path(checkpoint), Path(archive)
    target = archive / "checkpoints" / str(completed_step)
    files = [p for p in source.rglob("*") if p.is_file()]
    for p in files:
        (target / p.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
    def copy(p):
        dst = target / p.relative_to(source)
        with p.open("rb") as reader, dst.open("wb") as writer:
            shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
        if dst.stat().st_size != p.stat().st_size:
            raise OSError(f"Incomplete checkpoint copy: {dst}")
        return {"path": str(p.relative_to(source)), "bytes": p.stat().st_size}
    with ThreadPoolExecutor(max_workers=8) as pool:
        copied = list(pool.map(copy, files))
    for name in ("params/_METADATA", "train_state/_METADATA", "training_manifest.json", "workbench.json"):
        if not (target / name).is_file():
            raise FileNotFoundError(target / name)
    marker = dict(step=completed_step,
                  epoch=resume_completed_epochs + (completed_step - resume_completed_updates) / steps_per_epoch,
                  path=str(target), files=copied)
    (target / "archive_complete.json").write_text(json.dumps(marker, indent=2))
    (archive / "latest_checkpoint.json").write_text(json.dumps(marker, indent=2))
    print("CHECKPOINT_ARCHIVED " + json.dumps({k: v for k, v in marker.items() if k != "files"}), flush=True)
