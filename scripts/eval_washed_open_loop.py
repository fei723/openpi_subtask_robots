"""Open-loop evaluation and prompt-switching check on washed LeRobot v3 data."""

# ruff: noqa: PLC0415

import argparse
from collections import defaultdict
import dataclasses
import json
import os
from pathlib import Path

import numpy as np


def _load_policy(checkpoint_dir: Path):
    os.environ.setdefault("OPENPI_DATA_HOME", "/mnt/workspace/shifei/runtime/openpi")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    saved = json.loads((checkpoint_dir / "assets/policy_profile.json").read_text())
    config = dataclasses.replace(
        get_config(saved["config_name"]),
        model=Pi0Config(**saved["model"]),
        policy_metadata=saved["policy_metadata"],
    )
    profile_path = checkpoint_dir / "assets/tianji_sharpa_lerobot/input_profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
    rgb_views = tuple(profile.get("rgb_views", ("head", "left_wrist", "right_wrist")))
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, rgb_views=rgb_views),
        policy_metadata={**config.policy_metadata, "rgb_views": list(rgb_views)},
    )
    policy = create_trained_policy(config, str(checkpoint_dir))
    return policy, config.model.action_horizon, rgb_views


def _select_sample_indices(dataset, samples_per_task: int) -> dict[str, list[int]]:
    by_task: dict[str, list[int]] = defaultdict(list)
    for sample_idx, (ep_idx, _) in enumerate(dataset.samples):
        by_task[dataset.episodes[ep_idx].task].append(sample_idx)

    selected: dict[str, list[int]] = {}
    for task, indices in sorted(by_task.items()):
        if len(indices) <= samples_per_task:
            selected[task] = indices
        else:
            step = len(indices) / samples_per_task
            selected[task] = [indices[int(i * step)] for i in range(samples_per_task)]
    return selected


def _build_obs(sample: dict, rgb_views: tuple[str, ...], prompt: str | None = None) -> dict:
    obs = {
        "observation/state": sample["observation/state"],
        "prompt": sample["prompt"] if prompt is None else prompt,
    }
    for view in rgb_views:
        key = "observation/image" if view == "head" else f"observation/{view}_image"
        obs[key] = sample[key]
    return obs


def _save_plots(
    plot_dir: Path,
    per_task_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.eval_tianji_mcap import rotation_error_degrees

    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1) Mean error vs horizon step (0..H-1)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for task, (targets, preds) in per_task_arrays.items():
        short_name = task[:34] + ("..." if len(task) > 34 else "")
        horizon = np.arange(targets.shape[1])
        for row, (side, offset) in enumerate((("Left", 0), ("Right", 31))):
            pos_err = np.linalg.norm(preds[..., offset : offset + 3] - targets[..., offset : offset + 3], axis=-1) * 100
            rot_err = rotation_error_degrees(preds[..., offset + 3 : offset + 9], targets[..., offset + 3 : offset + 9])
            hand_err = np.abs(preds[..., offset + 9 : offset + 31] - targets[..., offset + 9 : offset + 31]).mean(axis=-1)

            axes[row, 0].plot(horizon, pos_err.mean(axis=0), label=short_name)
            axes[row, 1].plot(horizon, rot_err.mean(axis=0), label=short_name)
            axes[row, 2].plot(horizon, hand_err.mean(axis=0), label=short_name)

            axes[row, 0].set_ylabel(f"{side} Pos Err (cm)")
            axes[row, 1].set_ylabel(f"{side} Rot Err (deg)")
            axes[row, 2].set_ylabel(f"{side} Hand MAE (rad)")

    for col in range(3):
        axes[1, col].set_xlabel("Horizon Step")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Open-Loop Prediction Error vs Horizon Step", fontsize=13)
    fig.tight_layout()
    err_path = plot_dir / "horizon_errors.png"
    fig.savefig(err_path, dpi=150)
    plt.close(fig)
    saved_paths.append(err_path)

    # 2) Representative Pred vs GT wrist XYZ trajectory per task
    for idx, (task, (targets, preds)) in enumerate(per_task_arrays.items()):
        # Pick the sample with the largest wrist travel so motion is clearly visible.
        travel = np.linalg.norm(targets[:, -1, :3] - targets[:, 0, :3], axis=-1) + np.linalg.norm(
            targets[:, -1, 31:34] - targets[:, 0, 31:34], axis=-1
        )
        best = int(np.argmax(travel))
        gt = targets[best]
        pr = preds[best]
        horizon = np.arange(gt.shape[0])

        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
        for row, (side, offset) in enumerate((("Left Wrist", 0), ("Right Wrist", 31))):
            for col, axis_name in enumerate(("X (m)", "Y (m)", "Z (m)")):
                ax = axes[row, col]
                ax.plot(horizon, gt[:, offset + col], label="GT", linewidth=2)
                ax.plot(horizon, pr[:, offset + col], "--", label="Pred", linewidth=2)
                ax.set_ylabel(f"{side} {axis_name}")
                ax.grid(True, alpha=0.3)
        for col in range(3):
            axes[1, col].set_xlabel("Horizon Step")
        axes[0, 0].legend()
        fig.suptitle(f"Open-Loop Trajectory (Pred vs GT): {task}", fontsize=12)
        fig.tight_layout()
        traj_path = plot_dir / f"trajectory_task{idx + 1}.png"
        fig.savefig(traj_path, dpi=150)
        plt.close(fig)
        saved_paths.append(traj_path)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--samples-per-task", type=int, default=20)
    parser.add_argument("--prompt-switch-samples", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--plot-dir", type=Path, default=None)
    args = parser.parse_args()

    from openpi.training.tianji_lerobot_dataset import TianjiLeRobotDataset
    from scripts.eval_tianji_mcap import physical_metrics

    policy, horizon, rgb_views = _load_policy(args.checkpoint_dir)
    dataset = TianjiLeRobotDataset(args.collection, horizon, rgb_views=rgb_views, decode_images=True)
    selected = _select_sample_indices(dataset, args.samples_per_task)

    results = {"checkpoint_dir": str(args.checkpoint_dir), "collection": str(args.collection), "tasks": {}}
    all_targets, all_preds = [], []
    per_task_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for task, indices in selected.items():
        targets, preds = [], []
        for idx in indices:
            sample = dataset[idx]
            pred = np.asarray(policy.infer(_build_obs(sample, rgb_views))["actions"], dtype=np.float32)
            targets.append(sample["actions"])
            preds.append(pred)
        targets_arr = np.stack(targets, axis=0)
        preds_arr = np.stack(preds, axis=0)
        per_task_arrays[task] = (targets_arr, preds_arr)
        all_targets.append(targets_arr)
        all_preds.append(preds_arr)
        metrics = physical_metrics(targets_arr, preds_arr)
        results["tasks"][task] = {"num_samples": len(indices), **metrics}

        print(f"\n=== Task: {task} ({len(indices)} samples) ===")
        print(
            f"  Left  | pos_mean={metrics['left']['position_mean_cm']:.2f}cm (p95={metrics['left']['position_p95_cm']:.2f}cm) "
            f"| rot_mean={metrics['left']['rotation_mean_deg']:.2f}deg (p95={metrics['left']['rotation_p95_deg']:.2f}deg) "
            f"| hand_mae={metrics['left']['hand_mae_rad']:.4f}rad"
        )
        print(
            f"  Right | pos_mean={metrics['right']['position_mean_cm']:.2f}cm (p95={metrics['right']['position_p95_cm']:.2f}cm) "
            f"| rot_mean={metrics['right']['rotation_mean_deg']:.2f}deg (p95={metrics['right']['rotation_p95_deg']:.2f}deg) "
            f"| hand_mae={metrics['right']['hand_mae_rad']:.4f}rad"
        )

    if len(all_targets) > 1:
        overall = physical_metrics(np.concatenate(all_targets, axis=0), np.concatenate(all_preds, axis=0))
        results["overall"] = overall
        print(
            f"\n=== Overall: mean_pos={overall['mean_position_cm']:.2f}cm | mean_rot={overall['mean_rotation_deg']:.2f}deg ==="
        )

    tasks = list(selected.keys())
    if len(tasks) >= 2 and args.prompt_switch_samples > 0:
        switch_results = []
        print("\n=== Prompt Switching Check (same observation, different prompt) ===")
        for src_idx, src_task in enumerate(tasks):
            other_task = tasks[(src_idx + 1) % len(tasks)]
            orig_preds, alt_preds = [], []
            for idx in selected[src_task][: args.prompt_switch_samples]:
                sample = dataset[idx]
                orig_preds.append(
                    np.asarray(policy.infer(_build_obs(sample, rgb_views, src_task))["actions"], dtype=np.float32)
                )
                alt_preds.append(
                    np.asarray(policy.infer(_build_obs(sample, rgb_views, other_task))["actions"], dtype=np.float32)
                )
            diff = physical_metrics(np.stack(orig_preds, axis=0), np.stack(alt_preds, axis=0))
            item = {
                "source_task": src_task,
                "switched_prompt": other_task,
                "num_samples": len(orig_preds),
                "delta_mean_position_cm": diff["mean_position_cm"],
                "delta_mean_rotation_deg": diff["mean_rotation_deg"],
                "delta_left_hand_mae_rad": diff["left"]["hand_mae_rad"],
                "delta_right_hand_mae_rad": diff["right"]["hand_mae_rad"],
            }
            switch_results.append(item)
            print(
                f"  [{src_task[:28]}...] -> [{other_task[:28]}...]: "
                f"Δpos={diff['mean_position_cm']:.2f}cm, Δrot={diff['mean_rotation_deg']:.2f}deg, "
                f"Δhand(L/R)={diff['left']['hand_mae_rad']:.4f}/{diff['right']['hand_mae_rad']:.4f}rad"
            )
        results["prompt_switching"] = switch_results

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved metrics to {args.output_json}")

    if args.plot_dir is not None:
        saved_plots = _save_plots(args.plot_dir, per_task_arrays)
        for p in saved_plots:
            print(f"Saved plot to {p}")


if __name__ == "__main__":
    main()
