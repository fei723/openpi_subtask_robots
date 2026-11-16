import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prepare import CAMERAS, FIELDS, prepare
from dataset import SharpaDataset
from validate_data import validate


def make_source(root, lengths=(3, 2), shift=0):
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    rows, episodes, start = [], [], 0
    # Nonzero episode/task IDs exercise remapping; videos have a leading frame.
    for n, length in enumerate(lengths):
        eid = n + 5
        for i in range(length):
            row = dict(
                index=start + i, episode_index=eid, frame_index=i, task_index=7, timestamp=i / 10
            )
            for kind, delta in [("observation.state", 0), ("action", 0.01)]:
                offset = 0
                for field, width in FIELDS:
                    row[f"{kind}.{field}"] = (
                        shift
                        + delta
                        + n * 0.01
                        + np.arange(offset, offset + width) * 0.001
                        + i * 0.002
                    ).tolist()
                    offset += width
            rows.append(row)
        meta = dict(
            episode_index=eid,
            length=length,
            dataset_from_index=start,
            dataset_to_index=start + length,
        )
        for camera in CAMERAS:
            key = "observation.images." + camera
            video = root / f"videos/{key}/chunk-000/file-{n:03d}.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(video), "w") as c:
                stream = c.add_stream("libx264", rate=10)
                stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
                for i in range(length + 1):
                    frame = av.VideoFrame.from_ndarray(
                        np.full((32, 32, 3), i * 30, np.uint8), format="rgb24"
                    )
                    for packet in stream.encode(frame):
                        c.mux(packet)
                for packet in stream.encode():
                    c.mux(packet)
            pre = "videos/" + key
            meta.update(
                {pre + "/chunk_index": 0, pre + "/file_index": n, pre + "/from_timestamp": 0.1}
            )
        episodes.append(meta)
        start += length
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    pq.write_table(
        pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet"
    )
    pq.write_table(
        pa.Table.from_pylist([dict(task_index=7, task="test task")]), root / "meta/tasks.parquet"
    )
    (root / "meta/info.json").write_text(
        json.dumps(
            dict(
                codebase_version="v3.0",
                fps=10,
                total_frames=start,
                total_episodes=len(episodes),
                video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            )
        )
    )
    return rows


@pytest.fixture
def prepared(tmp_path):
    roots = [tmp_path / "a", tmp_path / "b"]
    raw = [make_source(roots[0]), make_source(roots[1], (4,), shift=0.5)]
    output = tmp_path / "prepared"
    prepare(list(map(str, roots)), output)
    return output, raw


def test_numeric_order_statistics_and_tail(prepared):
    output, raw = prepared
    ds = SharpaDataset(output)
    for kind, array in [("observation.state", ds.state), ("action", ds.actions)]:
        expected = np.asarray(
            [
                np.concatenate([r[kind + "." + f] for f, _ in FIELDS])
                for source in raw
                for r in source
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(array, expected)
    assert ds.meta["episodes"][0]["source_episode"] == 5
    assert ds.meta["episodes"][2]["start"] == 5
    assert ds.meta["tasks"] == ["test task", "test task"]
    report = validate(output, False)
    assert report["frames"] == 9 and report["episodes"] == 3
    actions, mask = ds.chunk(2)
    assert mask.sum() == 1 and actions.shape == (50, 58)
    np.testing.assert_array_equal(actions, np.broadcast_to(ds.actions[2], (50, 58)))
    stats = json.loads((output / "stats.json").read_text())
    np.testing.assert_array_equal(stats["actions"]["min"], ds.actions.min(0))
    np.testing.assert_array_equal(stats["actions"]["max"], ds.actions.max(0))


def test_real_video_decode_and_offset(prepared, monkeypatch):
    monkeypatch.setenv("OPENPI_VIDEO_BACKEND", "pyav")
    output, _ = prepared
    ds = SharpaDataset(output)
    first, last = ds[0], ds[2]
    for cam in CAMERAS:
        assert first["images"][cam].shape == (32, 32, 3)
        assert first["images"][cam].dtype == np.uint8
        assert abs(first["images"][cam].mean() - 30) < 5
        assert abs(last["images"][cam].mean() - 90) < 5
    assert first["prompt"] == "test task"


def test_invalid_data_is_rejected(tmp_path):
    root = tmp_path / "raw"
    make_source(root)
    f = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(f).to_pylist()
    rows[0]["action.right_hand_joint_pos"][0] = float("nan")
    pq.write_table(pa.Table.from_pylist(rows), f)
    with pytest.raises(ValueError, match="Nonfinite"):
        prepare([str(root)], tmp_path / "invalid")


def test_quantiles_are_over_all_frames_not_source_extrema(prepared):
    output, _ = prepared
    ds = SharpaDataset(output)
    stats = json.loads((output / "stats.json").read_text())
    for name in ("state", "actions"):
        data = getattr(ds, name)
        lo, hi = np.quantile(data, [0.01, 0.99], axis=0, method="linear")
        np.testing.assert_allclose(stats[name]["q01"], lo)
        np.testing.assert_allclose(stats[name]["q99"], hi)
        assert not np.array_equal(lo, data.min(0))
        assert not np.array_equal(hi, data.max(0))
