"""Recover source ROS/SDK timestamps from retained RXN1 recording headers."""
import json
from pathlib import Path
import struct
import numpy as np

def read_json(path):
    return json.loads(Path(path).read_text())

def raw_source_times(root, episode_index, report, topic):
    """Read only RXN1 metadata/CDR headers; image and tactile pixel arrays are skipped."""
    metadata = read_json(Path(root) / f"_conversion/source_metadata/{episode_index:06d}.json")
    source = Path("/mnt/data1") / report["source"].removeprefix("oss://ai-dev-data-system1/")
    # Older reports include a revision subdirectory; RAW recordings are now flattened.
    if not (source / "episode_meta.json").is_file():
        source = source.parent
    current = read_json(source / "episode_meta.json")
    if current["start_unix_ns"] != metadata["episode_meta.json"]["start_unix_ns"]:
        raise ValueError(f"RAW source is a different recording: {source}")
    stem = read_json(source / "native_streams/manifest.json")[topic]["id"]
    index = np.frombuffer((source / f"native_streams/{stem}.idx").read_bytes(), dtype="<u8").reshape(-1, 3)
    times = []
    with (source / f"native_streams/{stem}.bin").open("rb") as stream:
        for callback_ns, offset, _ in index:
            stream.seek(int(offset))
            magic, length = struct.unpack("<4sI", stream.read(8))
            if magic != b"RXN1":
                raise ValueError("Expected the recorded RXN1 packet format")
            packet = json.loads(stream.read(length))
            if packet.get("__ros_cdr__"):
                stream.seek(int(offset) + 8 + length + packet["cdr"]["offset"])
                header = stream.read(12)
                sec, nano = struct.unpack(("<" if header[1] & 1 else ">") + "iI", header[4:12])
                stamp = sec * 1_000_000_000 + nano
                times.append(stamp if stamp > 0 else int(callback_ns))
            else:
                # The export uses SDK frame time for tactile pixels; host time is the callback.
                frame_time = packet.get("data", {}).get("frame", {}).get("ts", 0)
                times.append(int(frame_time * 1e9) if frame_time > 1e9 else int(packet["host_unix_ns"]))
    return np.sort(np.asarray(times, dtype=np.int64))

