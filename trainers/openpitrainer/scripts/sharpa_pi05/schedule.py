"""Epoch counts follow the real drop-last, global-batch loader."""
import argparse
import json
import math
from dataset import SharpaDataset

DEFAULT_CHECKPOINT_INTERVAL_EPOCHS = 0.2

def training_plan(dataset, batch_size, epochs=10, *, resume_completed_epochs=0, resume_completed_updates=0,
                  checkpoint_interval_epochs=DEFAULT_CHECKPOINT_INTERVAL_EPOCHS):
    if batch_size < 1 or epochs < 1:
        raise ValueError("Batch and epochs must be positive")
    if not 0 < checkpoint_interval_epochs <= 1:
        raise ValueError("Checkpoint interval must be greater than zero and at most one epoch")
    ds = SharpaDataset(dataset)
    steps = len(ds) // batch_size
    if not steps:
        raise ValueError("Dataset has fewer anchors than one full batch")
    return dict(episodes=len(ds.meta["episodes"]), frames=ds.meta["frames"],
                training_anchors=len(ds), batch_size=batch_size,
                steps_per_epoch=steps, epochs=epochs,
                steps=resume_completed_updates + round((epochs - resume_completed_epochs) * steps),
                resume_completed_epochs=resume_completed_epochs, resume_completed_updates=resume_completed_updates,
                save_freq=math.ceil(steps * checkpoint_interval_epochs),
                checkpoint_interval_epochs=checkpoint_interval_epochs, dropped_anchors_per_epoch=len(ds) % batch_size,
                epochs_at_40000_steps=resume_completed_epochs + (40000 - resume_completed_updates) / steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--checkpoint-interval-epochs", type=float, default=DEFAULT_CHECKPOINT_INTERVAL_EPOCHS)
    a = p.parse_args()
    print(json.dumps(training_plan(a.dataset, a.batch_size, a.epochs,
                                   checkpoint_interval_epochs=a.checkpoint_interval_epochs), indent=2))
