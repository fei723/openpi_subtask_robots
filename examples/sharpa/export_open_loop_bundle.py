"""Build a portable Sharpa open-loop evaluation bundle.

The bundle contains inference-only checkpoint files, the first N complete
LeRobot episodes, the evaluator, and a relative-path launcher.  It deliberately
omits ``train_state`` because optimizer state is not needed for inference.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _copy_file(source: Path, destination: Path, *, hardlink: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if hardlink:
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def _copy_tree(source: Path, destination: Path, *, hardlink: bool = False) -> None:
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            _copy_file(path, target, hardlink=hardlink)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_checksums(bundle_root: Path) -> None:
    checksum_path = bundle_root / "SHA256SUMS"
    files = sorted(
        path for path in bundle_root.rglob("*") if path.is_file() and path != checksum_path
    )
    lines = [f"{_sha256(path)}  {path.relative_to(bundle_root).as_posix()}" for path in files]
    checksum_path.write_text("\n".join(lines) + "\n")


def _git_revision(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _export_checkpoint(source: Path, destination: Path, *, hardlink: bool) -> None:
    for required in ("params", "assets"):
        source_item = source / required
        if not source_item.is_dir():
            raise FileNotFoundError(f"Checkpoint is missing {source_item}")
        _copy_tree(source_item, destination / required, hardlink=hardlink)


def _export_dataset(source: Path, destination: Path, *, num_episodes: int) -> dict[str, Any]:
    meta_source = source / "meta"
    info = json.loads((meta_source / "info.json").read_text())
    episodes = _read_jsonl(meta_source / "episodes.jsonl")
    episode_stats = _read_jsonl(meta_source / "episodes_stats.jsonl")
    if num_episodes <= 0 or num_episodes > len(episodes):
        raise ValueError(f"num_episodes must be in [1, {len(episodes)}], got {num_episodes}")

    selected_episodes = episodes[:num_episodes]
    selected_indices = [row["episode_index"] for row in selected_episodes]
    if selected_indices != list(range(num_episodes)):
        raise ValueError(
            "This exporter requires the first episodes to use contiguous zero-based indices; "
            f"got {selected_indices}"
        )
    selected_stats = [row for row in episode_stats if row["episode_index"] < num_episodes]
    if [row["episode_index"] for row in selected_stats] != selected_indices:
        raise ValueError("episodes_stats.jsonl does not align with episodes.jsonl")

    chunks_size = int(info["chunks_size"])
    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    for episode_index in selected_indices:
        episode_chunk = episode_index // chunks_size
        data_relative = Path(
            info["data_path"].format(episode_chunk=episode_chunk, episode_index=episode_index)
        )
        _copy_file(source / data_relative, destination / data_relative)
        for video_key in video_keys:
            video_relative = Path(
                info["video_path"].format(
                    episode_chunk=episode_chunk,
                    video_key=video_key,
                    episode_index=episode_index,
                )
            )
            _copy_file(source / video_relative, destination / video_relative)

    meta_destination = destination / "meta"
    meta_destination.mkdir(parents=True)
    subset_info = dict(info)
    subset_info.update(
        total_episodes=num_episodes,
        total_frames=sum(int(row["length"]) for row in selected_episodes),
        total_videos=num_episodes * len(video_keys),
        total_chunks=max(index // chunks_size for index in selected_indices) + 1,
        splits={"train": f"0:{num_episodes}"},
    )
    (meta_destination / "info.json").write_text(
        json.dumps(subset_info, indent=2, ensure_ascii=False) + "\n"
    )
    _write_jsonl(meta_destination / "episodes.jsonl", selected_episodes)
    _write_jsonl(meta_destination / "episodes_stats.jsonl", selected_stats)
    shutil.copy2(meta_source / "tasks.jsonl", meta_destination / "tasks.jsonl")
    if (meta_source / "repair_manifest.json").is_file():
        shutil.copy2(meta_source / "repair_manifest.json", meta_destination / "repair_manifest.json")

    return {
        "episode_indices": selected_indices,
        "episode_lengths": [int(row["length"]) for row in selected_episodes],
        "total_frames": subset_info["total_frames"],
        "video_keys": video_keys,
    }


def _write_launcher(
    destination: Path,
    dataset_name: str,
    checkpoint_name: str,
    *,
    num_episodes: int,
) -> None:
    episode_indices = " ".join(str(index) for index in range(min(2, num_episodes)))
    launcher = "\n".join(
        (
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            'BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
            ': "${OPENPI_REPO:?Set OPENPI_REPO to the openpi-sharpa-single-arm checkout}"',
            'OPENPI_PYTHON="${OPENPI_PYTHON:-python}"',
            "",
            'export PYTHONPATH="${OPENPI_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"',
            "export XLA_PYTHON_CLIENT_PREALLOCATE=false",
            'cd "${OPENPI_REPO}"',
            "",
            '"${OPENPI_PYTHON}" "${BUNDLE_DIR}/scripts/evaluate_open_loop.py" \\',
            "  --config-name pi05_sharpa_single_arm \\",
            f'  --checkpoint-dir "${{BUNDLE_DIR}}/checkpoint/{checkpoint_name}" \\',
            f'  --dataset-dir "${{BUNDLE_DIR}}/dataset/{dataset_name}" \\',
            "  --action-horizon 50 \\",
            f"  --episode-indices {episode_indices}",
            "",
        )
    )
    destination.write_text(launcher)
    destination.chmod(destination.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_readme(
    destination: Path,
    *,
    dataset_name: str,
    checkpoint_name: str,
    git_revision: str,
    dataset_summary: dict[str, Any],
) -> None:
    readme = f"""# Sharpa PI0.5 开环评估交付包

本包用于复现 `pi05_sharpa_single_arm_h50_skillv1_v1/{checkpoint_name}` 的开环评估。

## 内容

- `checkpoint/{checkpoint_name}/params`：后训练推理权重；
- `checkpoint/{checkpoint_name}/assets`：该次训练使用的归一化统计；
- `dataset/{dataset_name}`：原训练集的前 {len(dataset_summary["episode_indices"])} 个完整 episode；
- `scripts/evaluate_open_loop.py`：开环评估脚本；
- `run_open_loop.sh`：相对路径启动脚本；
- `reference_results`：原机器运行得到的参考曲线和指标（如提供）。

为减小体积，本包不包含约 31 GB 的 `train_state`。因此可以推理和评估，但不能从这个包恢复优化器继续训练。

数据子集包含 episode `{dataset_summary["episode_indices"]}`，长度分别为
`{dataset_summary["episode_lengths"]}` 帧，共 `{dataset_summary["total_frames"]}` 帧。它们参与过后训练，
所以得到的是训练集开环拟合指标，不代表独立测试集泛化能力。

动作定义为 32D：`xyz(3) + Rot6D 前两列(6) + hand(22) + skill(1)`；action horizon 为 50。

## 环境与运行

先验证交付文件完整性：

```bash
sha256sum -c SHA256SUMS
```

从 GitHub 获取 revision `{git_revision}` 的代码并安装完整环境：

```bash
git clone https://github.com/zhangsuohang/openpi-sharpa-single-arm.git
cd openpi-sharpa-single-arm
git checkout {git_revision}
GIT_LFS_SKIP_SMUDGE=1 uv sync
```

环境中需要安装该工程的完整依赖，并保证单张 GPU 可用。

```bash
export OPENPI_REPO=/path/to/openpi-sharpa-single-arm
export OPENPI_PYTHON="$OPENPI_REPO/.venv/bin/python"
CUDA_VISIBLE_DEVICES=0 bash run_open_loop.sh
```

如果已经激活正确环境，可以不设置 `OPENPI_PYTHON`。结果默认写入代码仓库的
`open_loop_eval/YYYYMMDD_HHMMSS_pi05_sharpa_single_arm_h50_skillv1_v1_{checkpoint_name}/`。

## 注意

- 不要把 `checkpoint` 直接提交到普通 Git/GitHub；
- `--checkpoint-dir` 必须指向包含 `params/` 和 `assets/` 的 `{checkpoint_name}` 目录；
- 首次 JAX 推理会编译，耗时明显高于后续 chunk；
- 若重跑结果不同，先核对代码 revision、归一化统计 SHA256、episode、seed 和推理步数。
"""
    destination.write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument(
        "--hardlink-checkpoint",
        action="store_true",
        help="Hard-link checkpoint files when source and destination share a filesystem.",
    )
    parser.add_argument("--reference-results-dir", type=Path)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    checkpoint_source = args.checkpoint_dir.expanduser().resolve()
    dataset_source = args.dataset_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    output.mkdir(parents=True)

    checkpoint_name = checkpoint_source.name
    dataset_name = f"{dataset_source.name}_ep0_ep{args.num_episodes - 1}"
    checkpoint_destination = output / "checkpoint" / checkpoint_name
    dataset_destination = output / "dataset" / dataset_name

    _export_checkpoint(checkpoint_source, checkpoint_destination, hardlink=args.hardlink_checkpoint)
    dataset_summary = _export_dataset(dataset_source, dataset_destination, num_episodes=args.num_episodes)
    scripts_destination = output / "scripts"
    scripts_destination.mkdir()
    shutil.copy2(repo_root / "examples/sharpa/evaluate_open_loop.py", scripts_destination)

    git_revision = _git_revision(repo_root)
    if args.reference_results_dir is not None:
        reference_destination = output / "reference_results"
        reference_destination.mkdir()
        for name in ("metrics.json", "open_loop_timeseries.png"):
            source = args.reference_results_dir.expanduser().resolve() / name
            if not source.is_file():
                raise FileNotFoundError(f"Reference result is missing: {source}")
            shutil.copy2(source, reference_destination / name)

    _write_launcher(
        output / "run_open_loop.sh",
        dataset_name,
        checkpoint_name,
        num_episodes=args.num_episodes,
    )
    _write_readme(
        output / "README.md",
        dataset_name=dataset_name,
        checkpoint_name=checkpoint_name,
        git_revision=git_revision,
        dataset_summary=dataset_summary,
    )

    norm_stats = next((checkpoint_destination / "assets").glob("*/norm_stats.json"))
    manifest = {
        "created_at": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "git_revision": git_revision,
        "checkpoint": {
            "source": str(checkpoint_source),
            "bundle_path": str(checkpoint_destination.relative_to(output)),
            "inference_only": True,
            "train_state_included": False,
            "size_bytes": _directory_size(checkpoint_destination),
            "norm_stats_sha256": _sha256(norm_stats),
        },
        "dataset": {
            "source": str(dataset_source),
            "bundle_path": str(dataset_destination.relative_to(output)),
            "size_bytes": _directory_size(dataset_destination),
            **dataset_summary,
        },
    }
    (output / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    _write_checksums(output)
    print(f"Created bundle: {output}")
    print(f"Checkpoint bytes: {manifest['checkpoint']['size_bytes']}")
    print(f"Dataset bytes: {manifest['dataset']['size_bytes']}")


if __name__ == "__main__":
    main()
