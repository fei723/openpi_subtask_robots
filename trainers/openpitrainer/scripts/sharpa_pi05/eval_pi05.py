"""Standardized offline evaluation gate for PI0.5-Sharpa v1.0 checkpoints.

Evaluates open-loop accuracy by joint group (left/right arm & hand), chunk smoothness,
and simulated asynchronous RTC boundary continuity across configurable delays (0/4/8/10)
without connecting to robot hardware.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from infer import ensure_vendor_openpi_on_path, resolve_assets_root  # noqa: E402

ensure_vendor_openpi_on_path()

from action_postprocess import ARM_SLICE_INDICES, HAND_SLICE_INDICES, Joint58Postprocessor, PostprocessConfig  # noqa: E402
from dataset import SharpaDataset  # noqa: E402
from pi05_rxmotion import resolve_client_config_for_metadata  # noqa: E402

JOINT_GROUPS = {
    "left_arm": slice(0, 7),
    "left_hand": slice(7, 29),
    "right_arm": slice(29, 36),
    "right_hand": slice(36, 58),
    "all": slice(0, 58),
}

STRICT_DEPLOY_DEFAULTS = {
    "max_arm_mae_rad": 0.08,
    "max_hand_mae_rad": 0.12,
    "max_cutover_arm_jump_rad": 0.15,
}


def _uniform_subset(pool: list[int], count: int) -> list[int]:
    if count <= 0 or not pool:
        return []
    if len(pool) <= count:
        return list(pool)
    picks = sorted({int(round(x)) for x in np.linspace(0, len(pool) - 1, count)})
    return [pool[p] for p in picks]


def _select_indices(
    total: int,
    max_samples: int,
    task_ids: np.ndarray | None = None,
    *,
    prompt_keys: list[str] | None = None,
    episode_ids: np.ndarray | None = None,
) -> list[int]:
    if total <= 0:
        return []
    if max_samples <= 0 or total <= max_samples:
        return list(range(total))

    selected: set[int] = set()

    # 1) Guarantee prompt-class coverage deduplicated by actual prompt text (not multi-source numeric IDs).
    if prompt_keys is not None and len(prompt_keys) == total:
        groups: dict[str, list[int]] = {}
        for i, key in enumerate(prompt_keys):
            groups.setdefault(key, []).append(i)
        if len(groups) > 1:
            base_per_prompt = max(1, min(2, max_samples // len(groups)))
            for bucket in groups.values():
                for idx in _uniform_subset(bucket, base_per_prompt):
                    selected.add(idx)
    elif task_ids is not None and len(task_ids) == total:
        unique_tasks = np.unique(task_ids)
        if len(unique_tasks) > 1:
            base_per_task = max(1, min(2, max_samples // len(unique_tasks)))
            for t in unique_tasks:
                bucket = np.flatnonzero(task_ids == t).tolist()
                for idx in _uniform_subset(bucket, base_per_task):
                    selected.add(idx)

    # 2) Stratify evenly across episodes so every held-out episode receives balanced coverage.
    if episode_ids is not None and len(episode_ids) == total and len(selected) < max_samples:
        ep_buckets: dict[int, list[int]] = {}
        for i, ep in enumerate(episode_ids.tolist()):
            ep_buckets.setdefault(int(ep), []).append(i)
        if len(ep_buckets) > 1:
            ep_keys = sorted(ep_buckets)
            # Allocate uniform per-episode quotas across all episodes, covering all episodes first.
            per_ep = max(1, max_samples // len(ep_keys))
            for ep in ep_keys:
                bucket = ep_buckets[ep]
                if len(selected) >= max_samples:
                    break
                already = [idx for idx in bucket if idx in selected]
                need = max(0, per_ep - len(already))
                if need > 0:
                    unpicked = [idx for idx in bucket if idx not in selected]
                    for idx in _uniform_subset(unpicked, min(need, max_samples - len(selected))):
                        selected.add(idx)

    # 3) Fill any remaining budget uniformly across ALL unselected indices (never stopping mid-split).
    if len(selected) < max_samples:
        remaining_pool = [i for i in range(total) if i not in selected]
        for idx in _uniform_subset(remaining_pool, max_samples - len(selected)):
            selected.add(idx)

    return sorted(selected)[:max_samples]


def _prompt_keys_for_anchors(dataset: SharpaDataset, phys_indices: np.ndarray) -> list[str]:
    tasks = dataset.meta.get("tasks") or []
    task_ids = np.asarray(dataset.task[phys_indices], dtype=np.int64)
    return [tasks[int(t)] if 0 <= int(t) < len(tasks) else str(int(t)) for t in task_ids]


def _build_obs(sample: dict, cameras: tuple[str, ...]) -> dict:
    return {
        "images": {cam: sample["images"][cam] for cam in cameras},
        "state": np.asarray(sample["state"], dtype=np.float32),
        "prompt": sample["prompt"],
    }


def _find_rtc_pairs(dataset: SharpaDataset, stride: int, delay: int, max_pairs: int) -> list[tuple[int, int]]:
    """Find anchor pairs (idx1, idx2) within the same episode separated by ``stride`` frames."""
    anchor_to_idx = {int(a): i for i, a in enumerate(dataset.anchors)}
    candidates = []
    cand_phys = []
    cand_eps = []
    for idx1, phys1 in enumerate(dataset.anchors):
        phys1 = int(phys1)
        phys2 = phys1 + stride
        idx2 = anchor_to_idx.get(phys2)
        if idx2 is None:
            continue
        ep1 = int(dataset.episode[phys1])
        if ep1 != int(dataset.episode[phys2]):
            continue
        if int(dataset.target_end[phys1]) < phys1 + stride + delay:
            continue
        if int(dataset.target_end[phys2]) <= phys2 + delay:
            continue
        candidates.append((idx1, idx2))
        cand_phys.append(phys1)
        cand_eps.append(ep1)
    if not candidates:
        return []
    picks = _select_indices(
        len(candidates),
        max_pairs,
        prompt_keys=_prompt_keys_for_anchors(dataset, np.asarray(cand_phys, dtype=np.int64)),
        episode_ids=np.asarray(cand_eps, dtype=np.int64),
    )
    return [candidates[i] for i in picks]


def evaluate_policy(
    policy,
    dataset: SharpaDataset,
    *,
    max_samples: int = 64,
    rtc_delays: tuple[int, ...] = (0, 4, 8, 10),
    rtc_stride: int = 8,
    max_rtc_pairs: int = 16,
    compare_guided: bool = False,
    max_arm_mae_rad: float | None = None,
    max_hand_mae_rad: float | None = None,
    max_cutover_arm_jump_rad: float | None = None,
    client_postprocess: PostprocessConfig | None = None,
) -> dict:
    """Run offline open-loop and simulated async RTC evaluations on ``policy``."""
    cameras = tuple(getattr(policy, "cameras", ("head_color", "left_wrist_color", "right_wrist_color")))
    horizon = int(getattr(policy, "horizon", 50))
    max_delay = int(getattr(policy, "max_delay", 10))
    phys_anchors = np.asarray(dataset.anchors, dtype=np.int64)
    anchor_episodes = np.asarray(dataset.episode[phys_anchors], dtype=np.int64) if len(dataset) else None
    anchor_prompts = _prompt_keys_for_anchors(dataset, phys_anchors) if len(dataset) else None
    indices = _select_indices(
        len(dataset),
        max_samples,
        prompt_keys=anchor_prompts,
        episode_ids=anchor_episodes,
    )
    if not indices:
        raise ValueError("Dataset split contains no anchors to evaluate")

    abs_errors_by_group = {name: [] for name in JOINT_GROUPS}
    sq_errors_by_group = {name: [] for name in JOINT_GROUPS}
    init_arm_jumps = []
    init_hand_jumps = []
    max_arm_steps = []
    max_hand_steps = []
    arm_jerks = []
    hand_jerks = []
    latencies_ms = []
    all_finite = True
    shape_valid = True

    postproc = Joint58Postprocessor(client_postprocess) if client_postprocess is not None else None
    pp_rate_limited_chunks = 0
    pp_rate_limited_steps = []
    pp_arm_clip_deltas = []
    pp_hand_clip_deltas = []
    pp_arm_abs_errors = []
    pp_hand_abs_errors = []

    t_start = time.monotonic()
    for idx in indices:
        sample = dataset[idx]
        obs = _build_obs(sample, cameras)
        t0 = time.monotonic()
        out = policy.infer({**obs, "rtc_mode": "off"} if getattr(policy, "allow_mode_override", False) else obs)
        latencies_ms.append((time.monotonic() - t0) * 1000.0)
        pred = np.asarray(out["actions"], dtype=np.float32)
        if pred.shape != (horizon, 58):
            shape_valid = False
            continue
        if not np.isfinite(pred).all():
            all_finite = False
            continue
        target = np.asarray(sample["actions"], dtype=np.float32)
        valid = np.asarray(sample["action_valid"], dtype=bool)
        diff = pred[valid] - target[valid]
        for name, sl in JOINT_GROUPS.items():
            sub = diff[:, sl]
            abs_errors_by_group[name].append(np.abs(sub))
            sq_errors_by_group[name].append(np.square(sub))
        state = np.asarray(sample["state"], dtype=np.float32)
        if postproc is not None:
            pp_pred, pp_tel = postproc.process_chunk(
                pred,
                anchor_state=state,
                prefix_length=0,
                apply_blend=False,
            )
            rl_steps = int(pp_tel["rate_limited_steps"])
            pp_rate_limited_steps.append(rl_steps)
            if rl_steps > 0:
                pp_rate_limited_chunks += 1
            delta = np.abs(pp_pred - pred)
            pp_arm_clip_deltas.append(float(np.max(delta[:, ARM_SLICE_INDICES])))
            pp_hand_clip_deltas.append(float(np.max(delta[:, HAND_SLICE_INDICES])))
            pp_diff = pp_pred[valid] - target[valid]
            pp_arm_abs_errors.append(np.abs(pp_diff[:, ARM_SLICE_INDICES]))
            pp_hand_abs_errors.append(np.abs(pp_diff[:, HAND_SLICE_INDICES]))
        init_arm_jumps.append(float(np.max(np.abs(pred[0, ARM_SLICE_INDICES] - state[ARM_SLICE_INDICES]))))
        init_hand_jumps.append(float(np.max(np.abs(pred[0, HAND_SLICE_INDICES] - state[HAND_SLICE_INDICES]))))
        if horizon > 1:
            step_diff = np.abs(np.diff(pred, axis=0))
            max_arm_steps.append(float(np.max(step_diff[:, ARM_SLICE_INDICES])))
            max_hand_steps.append(float(np.max(step_diff[:, HAND_SLICE_INDICES])))
        if horizon > 3:
            jerk = np.abs(np.diff(pred, n=3, axis=0))
            arm_jerks.append(float(np.mean(jerk[:, ARM_SLICE_INDICES])))
            hand_jerks.append(float(np.mean(jerk[:, HAND_SLICE_INDICES])))

    open_loop_groups = {}
    for name in JOINT_GROUPS:
        if abs_errors_by_group[name]:
            ae = np.concatenate(abs_errors_by_group[name], axis=0)
            se = np.concatenate(sq_errors_by_group[name], axis=0)
            open_loop_groups[name] = {
                "mae_rad": round(float(np.mean(ae)), 6),
                "rmse_rad": round(float(np.sqrt(np.mean(se))), 6),
                "p95_abs_err_rad": round(float(np.percentile(ae, 95)), 6),
            }
        else:
            open_loop_groups[name] = {"mae_rad": None, "rmse_rad": None, "p95_abs_err_rad": None}

    covered_episodes = len({int(anchor_episodes[i]) for i in indices}) if anchor_episodes is not None else 0
    total_episodes = len(np.unique(anchor_episodes)) if anchor_episodes is not None else 0
    covered_prompts = len({anchor_prompts[i] for i in indices}) if anchor_prompts is not None else 0
    total_prompts = len(set(anchor_prompts)) if anchor_prompts is not None else 0

    open_loop = {
        "samples": len(indices),
        "covered_episodes": covered_episodes,
        "total_episodes": total_episodes,
        "covered_prompts": covered_prompts,
        "total_prompts": total_prompts,
        "groups": open_loop_groups,
        "initial_jump_arm_mean_rad": round(float(np.mean(init_arm_jumps)), 6) if init_arm_jumps else None,
        "initial_jump_arm_max_rad": round(float(np.max(init_arm_jumps)), 6) if init_arm_jumps else None,
        "initial_jump_hand_mean_rad": round(float(np.mean(init_hand_jumps)), 6) if init_hand_jumps else None,
        "max_step_arm_mean_rad": round(float(np.mean(max_arm_steps)), 6) if max_arm_steps else None,
        "max_step_hand_mean_rad": round(float(np.mean(max_hand_steps)), 6) if max_hand_steps else None,
        "jerk_arm_mean": round(float(np.mean(arm_jerks)), 6) if arm_jerks else None,
        "jerk_hand_mean": round(float(np.mean(hand_jerks)), 6) if hand_jerks else None,
        "latency_ms_mean": round(float(np.mean(latencies_ms)), 3) if latencies_ms else None,
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 3) if latencies_ms else None,
    }
    if postproc is not None and pp_rate_limited_steps:
        open_loop["client_postprocess"] = {
            "config": client_postprocess.to_dict(),
            "rate_limited_chunk_fraction": round(pp_rate_limited_chunks / len(pp_rate_limited_steps), 4),
            "rate_limited_steps_mean": round(float(np.mean(pp_rate_limited_steps)), 3),
            "max_clip_delta_arm_rad": round(float(np.max(pp_arm_clip_deltas)), 6),
            "max_clip_delta_hand_rad": round(float(np.max(pp_hand_clip_deltas)), 6),
            "arm_mae_rad": round(float(np.mean(np.concatenate(pp_arm_abs_errors, axis=0))), 6),
            "hand_mae_rad": round(float(np.mean(np.concatenate(pp_hand_abs_errors, axis=0))), 6),
        }

    rtc_results = {}
    max_prefix_err_overall = 0.0
    max_cutover_arm_overall = 0.0
    evaluated_rtc_delays = 0
    evaluated_positive_delays = 0
    allow_override = bool(getattr(policy, "allow_mode_override", False))
    pair_rng = np.random.default_rng(42)

    for delay in rtc_delays:
        delay = int(delay)
        if delay < 0 or delay > max_delay or rtc_stride + delay >= horizon:
            continue
        pairs = _find_rtc_pairs(dataset, rtc_stride, max(delay, 1), max_rtc_pairs)
        if not pairs:
            rtc_results[str(delay)] = {"pairs": 0, "skipped_reason": "no_contiguous_pairs"}
            continue
        prefix_errs = []
        cutover_arm_trained = []
        cutover_hand_trained = []
        cutover_arm_open = []
        post_mae_trained = []
        post_mae_open = []
        cutover_arm_guided = []

        for idx1, idx2 in pairs:
            s1, s2 = dataset[idx1], dataset[idx2]
            obs1 = _build_obs(s1, cameras)
            obs2 = _build_obs(s2, cameras)
            noise1 = pair_rng.standard_normal((horizon, 58)).astype(np.float32)
            noise2 = pair_rng.standard_normal((horizon, 58)).astype(np.float32)
            chunk1 = np.asarray(policy.infer({**obs1, "noise": noise1})["actions"], dtype=np.float32)
            req_open = {**obs2, "noise": noise2}
            if allow_override:
                req_open["rtc_mode"] = "off"
            chunk2_open = np.asarray(policy.infer(req_open)["actions"], dtype=np.float32)
            if delay == 0:
                ref_prev = chunk1[rtc_stride - 1] if rtc_stride > 0 else np.asarray(s2["state"], dtype=np.float32)
                arm_jump_0 = float(np.max(np.abs(chunk2_open[0, ARM_SLICE_INDICES] - ref_prev[ARM_SLICE_INDICES])))
                cutover_arm_open.append(arm_jump_0)
                cutover_arm_trained.append(arm_jump_0)
                cutover_hand_trained.append(
                    float(np.max(np.abs(chunk2_open[0, HAND_SLICE_INDICES] - ref_prev[HAND_SLICE_INDICES])))
                )
                max_cutover_arm_overall = max(max_cutover_arm_overall, arm_jump_0)
                continue

            prefix = chunk1[rtc_stride : rtc_stride + delay].copy()
            req_trained = {**obs2, "action_prefix": prefix, "prefix_length": delay, "noise": noise2}
            if allow_override:
                req_trained["rtc_mode"] = "trained"
            res_trained = policy.infer(req_trained)
            chunk2_trained = np.asarray(res_trained["actions"], dtype=np.float32)
            if not np.isfinite(chunk2_trained).all():
                all_finite = False
                continue

            wire_p_err = float(np.max(np.abs(chunk2_trained[:delay] - prefix)))
            raw_p_err = float(res_trained.get("raw_prefix_max_abs_err_rad", wire_p_err))
            p_err = max(wire_p_err, raw_p_err)
            prefix_errs.append(p_err)
            max_prefix_err_overall = max(max_prefix_err_overall, p_err)

            arm_jump = float(np.max(np.abs(chunk2_trained[delay, ARM_SLICE_INDICES] - prefix[delay - 1, ARM_SLICE_INDICES])))
            hand_jump = float(np.max(np.abs(chunk2_trained[delay, HAND_SLICE_INDICES] - prefix[delay - 1, HAND_SLICE_INDICES])))
            arm_jump_open = float(np.max(np.abs(chunk2_open[delay, ARM_SLICE_INDICES] - prefix[delay - 1, ARM_SLICE_INDICES])))
            cutover_arm_trained.append(arm_jump)
            cutover_hand_trained.append(hand_jump)
            cutover_arm_open.append(arm_jump_open)
            max_cutover_arm_overall = max(max_cutover_arm_overall, arm_jump)

            valid2 = np.asarray(s2["action_valid"], dtype=bool)
            post_mask = valid2.copy()
            post_mask[:delay] = False
            if post_mask.any():
                target2 = np.asarray(s2["actions"], dtype=np.float32)
                post_mae_trained.append(float(np.mean(np.abs(chunk2_trained[post_mask] - target2[post_mask]))))
                post_mae_open.append(float(np.mean(np.abs(chunk2_open[post_mask] - target2[post_mask]))))

            if compare_guided and allow_override:
                prev_tail = chunk1[rtc_stride:]
                req_guided = {
                    **obs2,
                    "rtc_mode": "guided",
                    "prev_action_chunk": prev_tail,
                    "prefix_attention_start": delay,
                    "prefix_attention_horizon": min(len(prev_tail), delay + 10),
                    "noise": noise2,
                }
                chunk2_guided = np.asarray(policy.infer(req_guided)["actions"], dtype=np.float32)
                cutover_arm_guided.append(
                    float(np.max(np.abs(chunk2_guided[delay, ARM_SLICE_INDICES] - prefix[delay - 1, ARM_SLICE_INDICES])))
                )

        if cutover_arm_trained:
            evaluated_rtc_delays += 1
        if delay > 0 and prefix_errs:
            evaluated_positive_delays += 1

        entry = {
            "pairs": len(pairs),
            "prefix_max_abs_err_rad": round(float(np.max(prefix_errs)), 8) if prefix_errs else 0.0,
            "cutover_arm_jump_trained_mean_rad": round(float(np.mean(cutover_arm_trained)), 6) if cutover_arm_trained else None,
            "cutover_arm_jump_trained_max_rad": round(float(np.max(cutover_arm_trained)), 6) if cutover_arm_trained else None,
            "cutover_hand_jump_trained_mean_rad": round(float(np.mean(cutover_hand_trained)), 6) if cutover_hand_trained else None,
            "cutover_arm_jump_open_mean_rad": round(float(np.mean(cutover_arm_open)), 6) if cutover_arm_open else None,
            "post_cutover_mae_rad": round(float(np.mean(post_mae_trained)), 6) if post_mae_trained else None,
            "post_cutover_mae_open_rad": round(float(np.mean(post_mae_open)), 6) if post_mae_open else None,
        }
        if cutover_arm_guided:
            entry["cutover_arm_jump_guided_mean_rad"] = round(float(np.mean(cutover_arm_guided)), 6)
        rtc_results[str(delay)] = entry

    arm_mae = max(
        x for x in (
            open_loop_groups["left_arm"]["mae_rad"],
            open_loop_groups["right_arm"]["mae_rad"],
        )
        if x is not None
    ) if open_loop_groups["left_arm"]["mae_rad"] is not None else None
    hand_mae = max(
        x for x in (
            open_loop_groups["left_hand"]["mae_rad"],
            open_loop_groups["right_hand"]["mae_rad"],
        )
        if x is not None
    ) if open_loop_groups["left_hand"]["mae_rad"] is not None else None

    requested_positive = [int(d) for d in rtc_delays if int(d) > 0]
    contract_checks = {
        "all_finite": all_finite,
        "shape_valid": shape_valid,
        "trained_rtc_prefix_exact": (
            (evaluated_positive_delays > 0 and max_prefix_err_overall <= 1e-4)
            if requested_positive
            else True
        ),
    }
    checks = dict(contract_checks)
    if max_arm_mae_rad is not None and arm_mae is not None:
        checks["arm_mae_within_limit"] = arm_mae <= float(max_arm_mae_rad)
    if max_hand_mae_rad is not None and hand_mae is not None:
        checks["hand_mae_within_limit"] = hand_mae <= float(max_hand_mae_rad)
    if max_cutover_arm_jump_rad is not None:
        checks["cutover_arm_jump_within_limit"] = (
            evaluated_rtc_delays > 0 and max_cutover_arm_overall <= float(max_cutover_arm_jump_rad)
        )
    quality_configured = any(
        x is not None for x in (max_arm_mae_rad, max_hand_mae_rad, max_cutover_arm_jump_rad)
    )

    return {
        "dataset": str(dataset.root),
        "split": dataset.split,
        "horizon": horizon,
        "rtc_stride": rtc_stride,
        "open_loop": open_loop,
        "rtc": rtc_results,
        "checks": checks,
        "contract_passed": all(contract_checks.values()),
        "quality_thresholds_configured": quality_configured,
        "gate_passed": all(checks.values()),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True, help="Prepared dataset directory")
    p.add_argument("--assets-root", type=Path, help="Directory containing big_vision/paligemma_tokenizer.model")
    p.add_argument("--split", choices=("auto", "val", "train", "all"), default="auto")
    p.add_argument("--max-samples", type=int, default=64)
    p.add_argument("--rtc-delays", default="0,4,8,10")
    p.add_argument("--rtc-stride", type=int, default=8)
    p.add_argument("--max-rtc-pairs", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--compare-guided", action="store_true")
    p.add_argument("--client-config", type=Path, default=None, help="Optional client JSON for rate-limit simulation")
    p.add_argument("--no-client-postprocess", action="store_true", help="Disable client rate-limit telemetry")
    p.add_argument("--strict-deploy-gate", action="store_true", help="Apply standard arm/hand/cutover deploy thresholds")
    p.add_argument("--max-arm-mae-rad", type=float, default=None)
    p.add_argument("--max-hand-mae-rad", type=float, default=None)
    p.add_argument("--max-cutover-arm-jump-rad", type=float, default=None)
    p.add_argument("--output", type=Path, help="Optional JSON path to write eval_report.json")
    args = p.parse_args()

    checkpoint = args.checkpoint.resolve()
    resolved_assets = resolve_assets_root(checkpoint, args.assets_root)
    os.environ["OPENPI_DATA_HOME"] = str(resolved_assets)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    from serve_pi05 import create_policy

    split = args.split
    split_warning = None
    if split == "auto":
        if (args.dataset / "val_anchors.npy").is_file():
            split = "val"
        else:
            split = "train"
            split_warning = (
                "val_anchors.npy not found in dataset directory; --split auto fell back to 'train'. "
                "For separate train/val directories, pass --dataset .../prepared_data_val --split all."
            )
    dataset = SharpaDataset(args.dataset, split=split)
    delays = tuple(int(x.strip()) for x in args.rtc_delays.split(",") if x.strip())
    policy = create_policy(
        checkpoint,
        rtc_mode="trained",
        allow_mode_override=True,
        num_steps=args.num_steps,
        assets_root=resolved_assets,
    )
    client_pp = None
    if not args.no_client_postprocess:
        cfg_dict, _ = resolve_client_config_for_metadata(
            policy.metadata, explicit_config_path=args.client_config
        )
        client_pp = PostprocessConfig.from_dict(cfg_dict.get("postprocess"))

    max_arm_mae = (
        args.max_arm_mae_rad
        if args.max_arm_mae_rad is not None
        else (STRICT_DEPLOY_DEFAULTS["max_arm_mae_rad"] if args.strict_deploy_gate else None)
    )
    max_hand_mae = (
        args.max_hand_mae_rad
        if args.max_hand_mae_rad is not None
        else (STRICT_DEPLOY_DEFAULTS["max_hand_mae_rad"] if args.strict_deploy_gate else None)
    )
    max_cutover = (
        args.max_cutover_arm_jump_rad
        if args.max_cutover_arm_jump_rad is not None
        else (STRICT_DEPLOY_DEFAULTS["max_cutover_arm_jump_rad"] if args.strict_deploy_gate else None)
    )

    report = evaluate_policy(
        policy,
        dataset,
        max_samples=args.max_samples,
        rtc_delays=delays,
        rtc_stride=args.rtc_stride,
        max_rtc_pairs=args.max_rtc_pairs,
        compare_guided=args.compare_guided,
        max_arm_mae_rad=max_arm_mae,
        max_hand_mae_rad=max_hand_mae,
        max_cutover_arm_jump_rad=max_cutover,
        client_postprocess=client_pp,
    )
    if split_warning:
        report["split_warning"] = split_warning
    report["checkpoint"] = str(checkpoint)
    report["metadata"] = policy.metadata
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_name(args.output.name + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
