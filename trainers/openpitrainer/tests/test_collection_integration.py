"""Selection/gap regressions: no rejected labels, padding or recordings leak in."""
import json
import numpy as np
import pytest

from dataset import EpochSampler, SharpaDataset
from prepare import prepare
from schedule import training_plan
from test_data_pipeline import make_source
from validate_data import validate


def test_selection_masks_and_contiguous_targets(tmp_path):
    root = tmp_path / "source"
    make_source(root, lengths=(5, 3))
    key = str(root.resolve())
    quality = {key: {"5": {"action.left_arm_joint_pos": [[2, 3]],
                            "observation.images.head_color": [[4, 5]]}}}
    out = tmp_path / "cache"
    prepare([root], out, selections={key: [5]}, quality=quality)
    ds = SharpaDataset(out, horizon=4)
    assert ds.meta["frames"] == 5 and len(ds.meta["episodes"]) == 1
    np.testing.assert_array_equal(ds.anchors, [0, 1, 3])
    actions, valid = ds.chunk(0)
    np.testing.assert_array_equal(valid, [True, True, False, False])
    np.testing.assert_array_equal(actions[2:], np.broadcast_to(ds.actions[1], (2, 58)))
    actions, valid = ds.chunk(2)
    np.testing.assert_array_equal(valid, [True, True, False, False])
    np.testing.assert_array_equal(actions[:2], ds.actions[3:5])
    assert all(ds.chunk(i)[1][0] for i in range(len(ds)))
    stats = json.loads((out / "stats.json").read_text())
    np.testing.assert_allclose(stats["actions"]["mean"], ds.actions[[0, 1, 3, 4]].mean(0), atol=1e-8)
    np.testing.assert_allclose(stats["state"]["mean"], ds.state[[0, 1, 2, 3]].mean(0), atol=1e-8)
    assert validate(out, False)["training_anchors"] == 3
    plan = training_plan(out, 2)
    assert plan["steps_per_epoch"] == 1 and plan["steps"] == 10
    assert plan["save_freq"] == 1 and plan["dropped_anchors_per_epoch"] == 1
    with pytest.raises(ValueError, match="fewer anchors"):
        training_plan(out, 4)


def test_noncontiguous_episode_selection_keeps_video_times(tmp_path):
    root = tmp_path / "source"
    make_source(root, lengths=(5, 3, 4))
    out = tmp_path / "cache"
    prepare([root], out, selections={str(root.resolve()): [6, 7]})
    ds = SharpaDataset(out)
    assert len(ds) == 7 and [e["source_episode"] for e in ds.meta["episodes"]] == [6, 7]
    assert ds.meta["episodes"][0]["start"] == 0 and ds.meta["episodes"][1]["start"] == 3
    np.testing.assert_allclose(ds.timestamp[:3], [0, .1, .2])
    assert ds.meta["episodes"][0]["videos"]["head_color"]["offset"] == .1
    assert ds.chunk(2)[1].sum() == 1 and ds.chunk(3)[1].sum() == 4


def test_resume_reads_the_next_batch_instead_of_replaying_first_epoch():
    import torch

    def batches(sampler, count):
        loader = torch.utils.data.DataLoader(range(11), batch_size=4, sampler=sampler, drop_last=True)
        result = []
        while len(result) < count:
            result.extend(batch.tolist() for batch in loader)
        return result[:count]

    continuous = batches(EpochSampler(11, 4, 42), 12)
    for completed in (0, 1, 2, 3, 7):
        resumed = EpochSampler(11, 4, 42)
        resumed.seek(completed)
        assert batches(resumed, 12 - completed) == continuous[completed:]
    assert continuous[:2] != continuous[2:4], "Epochs must reshuffle"


def test_batch_change_preserves_epoch_and_lr_position():
    from epoch_schedule import EpochCosineDecaySchedule, epoch_at, data_cursor
    from openpi.training.optimizer import CosineDecaySchedule
    settings = dict(resume_completed_epochs=1, resume_completed_updates=14146)
    assert epoch_at(settings, 14146, 7073) == 1
    assert epoch_at(settings, 77803, 7073) == 10
    assert data_cursor(settings, 14146, 7073) == 7073
    original = CosineDecaySchedule(decay_steps=141460).create()
    resumed = EpochCosineDecaySchedule(decay_steps=141460, steps_per_epoch=7073,
        lr_steps_per_epoch=14146, **settings).create()
    for updates in (14146, 21219, 77803):
        np.testing.assert_allclose(resumed(updates), original(epoch_at(settings, updates, 7073) * 14146))
