"""Epoch counts follow the real drop-last, global-batch loader."""
import argparse
import json
from dataset import SharpaDataset


def training_plan(dataset, batch_size, epochs=10, *, resume_completed_epochs=0, resume_completed_updates=0):
    if batch_size < 1 or epochs < 1:
        raise ValueError("Batch and epochs must be positive")
    ds = SharpaDataset(dataset)
    steps = len(ds) // batch_size
    if not steps:
        raise ValueError("Dataset has fewer anchors than one full batch")
    return dict(episodes=len(ds.meta["episodes"]), frames=ds.meta["frames"],
                training_anchors=len(ds), batch_size=batch_size,
                steps_per_epoch=steps, epochs=epochs,
                steps=resume_completed_updates + (epochs - resume_completed_epochs) * steps,
                resume_completed_epochs=resume_completed_epochs, resume_completed_updates=resume_completed_updates,
                save_freq=steps, dropped_anchors_per_epoch=len(ds) % batch_size,
                epochs_at_40000_steps=resume_completed_epochs + (40000 - resume_completed_updates) / steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    print(json.dumps(training_plan(a.dataset, a.batch_size, a.epochs), indent=2))
