"""Preserve epoch/LR progress when resuming with a different global batch."""

import dataclasses
from openpi.training.optimizer import CosineDecaySchedule


def epoch_at(settings, updates, steps_per_epoch):
    return settings.get("resume_completed_epochs", 0) + (
        updates - settings.get("resume_completed_updates", 0)
    ) / steps_per_epoch


def data_cursor(settings, updates, steps_per_epoch):
    return round(settings.get("resume_completed_epochs", 0) * steps_per_epoch) + (
        updates - settings.get("resume_completed_updates", 0)
    )


@dataclasses.dataclass(frozen=True)
class EpochCosineDecaySchedule(CosineDecaySchedule):
    steps_per_epoch: int = 1
    lr_steps_per_epoch: int = 1
    resume_completed_epochs: int = 0
    resume_completed_updates: int = 0

    def create(self):
        base = super().create()
        settings = dataclasses.asdict(self)
        return lambda count: base(epoch_at(settings, count, self.steps_per_epoch) * self.lr_steps_per_epoch)
