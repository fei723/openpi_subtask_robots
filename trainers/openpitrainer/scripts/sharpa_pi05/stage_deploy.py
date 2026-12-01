#!/usr/bin/env python3
"""Stage a trained PI0.5-Sharpa checkpoint into an offline-ready real-robot deploy package.

Copies inference-only weights (excluding train_state/), normalization assets, manifests,
refreshed canonical adapter/ scripts, and big_vision/paligemma_tokenizer.model into a target
directory (e.g. /mnt/data/zsh/ckpt/TJ_sharpa/<run_id>/<label>), verifies file sizes and
workbench export parity, writes deployment_candidate.json + DEPLOY_COMMANDS.md, and
optionally executes a CPU-only load/warmup/client-handshake smoke test.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from infer import DEFAULT_TOKENIZER_REL, ensure_vendor_openpi_on_path, resolve_assets_root  # noqa: E402
from visual_preprocessing import CAMERAS, camera_enabled, raw_cameras  # noqa: E402
from workbench_export import validate_workbench_export  # noqa: E402

ADAPTER_FILES = (
    "action_postprocess.py",
    "bbox.py",
    "config.py",
    "model.py",
    "prepare.py",
    "dataset.py",
    "infer.py",
    "eval_pi05.py",
    "epoch_schedule.py",
    "visual_preprocessing.py",
    "serve_pi05.py",
    "pi05_rxmotion.py",
    "pi05_rtc_rxmotion.py",
    "pi05_rxmotion_3rgb.json",
    "serve_washcrop.py",
    "pi05_washcrop_rxmotion.py",
    "pi05_washcrop_rxmotion.json",
    "pi05_task4_rightcrop_rxmotion.py",
)

COPIED_TOP_LEVEL_ITEMS = (
    "params",
    "assets",
    "_CHECKPOINT_METADATA",
    "training_manifest.json",
    "workbench.json",
)


def _git_head(repo_dir: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def _copy_verified(src: Path, dst: Path) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with src.open("rb") as reader, tmp.open("wb") as writer:
            shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
        expected = src.stat().st_size
        if tmp.stat().st_size != expected:
            raise OSError(f"Incomplete copy for {dst}: expected {expected} bytes")
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"path": str(dst), "bytes": expected}


def _render_deploy_commands(
    staged_dir: Path,
    manifest: dict,
    *,
    checkpoint_id: str,
    cameras: tuple[str, ...],
    prompts: list[str],
) -> str:
    vendor_root = _SCRIPT_DIR.parents[1] / "vendor/openpi"
    py_path = f"{vendor_root / 'src'}:{vendor_root / 'packages/openpi-client/src'}"
    default_prompt = prompts[0] if prompts else "<task prompt>"
    camera_note = (
        "2 physical RGB views (`head_color` + raw 720p `right_wrist_color`; server derives the 500x500 crop)"
        if len(cameras) == 2
        else f"{len(cameras)} physical RGB views (`{', '.join(cameras)}`)"
    )
    prompt_lines = "\n".join(f"- `{p}`" for p in prompts) if prompts else "- *(no default prompt in manifest)*"
    return (
        f"# Real-Robot Deployment Commands — `{checkpoint_id}`\n\n"
        f"- **Staged Checkpoint**: `{staged_dir}`\n"
        f"- **Physical Cameras**: {camera_note}\n"
        f"- **Normalization / Init**: `{manifest.get('normalization', 'q01q99')}` / "
        f"`{manifest.get('projection_init', 'unknown')}`\n"
        f"- **RTC**: `horizon={manifest['model']['action_horizon']}`, "
        f"`train_time_rtc_max_delay={manifest['model'].get('train_time_rtc_max_delay', 0)}`\n"
        f"- **Supported Prompts**:\n{prompt_lines}\n\n"
        f"## 1. GPU Policy Server\n"
        f"```bash\n"
        f"# Dry-run verification (no port bound)\n"
        f"PYTHONPATH={py_path} \\\n"
        f"python {staged_dir}/adapter/serve_pi05.py \\\n"
        f"  --checkpoint {staged_dir} --rtc-mode trained --dry-run\n\n"
        f"# Start live policy server (auto-uses bundled tokenizer)\n"
        f"PYTHONPATH={py_path} \\\n"
        f"python {staged_dir}/adapter/serve_pi05.py \\\n"
        f"  --checkpoint {staged_dir} --rtc-mode trained --host 0.0.0.0 --port 8000\n"
        f"```\n\n"
        f"## 2. Robot Host — Async 30 Hz Trained RTC (Recommended)\n"
        f"```bash\n"
        f"# Auto-configures physical cameras & default prompt from server metadata\n"
        f"python {staged_dir}/adapter/pi05_rtc_rxmotion.py \\\n"
        f"  --host <server-ip> --port 8000 \\\n"
        f"  --expected-checkpoint-id {checkpoint_id} \\\n"
        f"  --execute\n\n"
        f"# Optional: specify an explicit prompt or tighter first-run arm speed limit\n"
        f"python {staged_dir}/adapter/pi05_rtc_rxmotion.py \\\n"
        f"  --host <server-ip> --port 8000 \\\n"
        f"  --expected-checkpoint-id {checkpoint_id} \\\n"
        f"  --task {json.dumps(default_prompt)} \\\n"
        f"  --max-arm-speed-rad-s 0.8 \\\n"
        f"  --execute\n"
        f"```\n\n"
        f"## 3. Robot Host — Serial Fallback (`client_node.py`)\n"
        f"```bash\n"
        f"python {staged_dir}/adapter/pi05_rxmotion.py \\\n"
        f"  --host <server-ip> --port 8000 \\\n"
        f"  --expected-checkpoint-id {checkpoint_id} \\\n"
        f"  --execute\n"
        f"```\n"
    )


def verify_staged_checkpoint_cpu(staged_dir: Path, *, num_steps: int = 2) -> dict:
    """Run a CPU-only load, warm-up, client auto-config handshake, and Trained-RTC prefix check."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ensure_vendor_openpi_on_path()

    import numpy as np
    from pi05_rtc_rxmotion import AsyncJoint58RTCController
    from pi05_rxmotion import Pi05Joint58Client, resolve_client_config_for_metadata, resolve_task_prompt
    from serve_pi05 import create_policy, warmup_policy

    staged_dir = staged_dir.resolve()
    policy = create_policy(
        staged_dir,
        rtc_mode="trained",
        num_steps=num_steps,
        assets_root=staged_dir,
    )
    warm = warmup_policy(policy)
    cfg, cfg_desc = resolve_client_config_for_metadata(policy.metadata, base_dir=staged_dir / "adapter")
    prompt, prompt_warn = resolve_task_prompt(policy.metadata, None)
    client = Pi05Joint58Client(cfg, mode="joint")
    ctrl = AsyncJoint58RTCController(client, fps=float(policy.fps))
    rtc_meta = ctrl.validate_metadata(policy.metadata)

    # Full client->server bootstrap + conditioned delay=4 Trained-RTC roundtrip
    imgs = {cam: np.zeros(shape, dtype=np.uint8) for cam, shape in policy.warmup_shapes.items()}
    t0 = 10_000_000_000
    snap0 = {
        "time_ns": t0,
        "left_arm": np.zeros(7, dtype=np.float32),
        "left_hand": np.zeros(22, dtype=np.float32),
        "right_arm": np.zeros(7, dtype=np.float32),
        "right_hand": np.zeros(22, dtype=np.float32),
        **imgs,
    }
    req0 = ctrl.prepare_request(snap0, prompt, t0)
    resp0 = policy.infer(req0["observation"])
    t_boot = t0 + 150_000_000
    info0 = ctrl.accept_response(resp0, req0, now_ns=t_boot, request_s=0.15)
    if not info0["accepted"] or not info0["bootstrap"]:
        raise RuntimeError(f"Bootstrap RTC acceptance failed: {info0}")

    period_ns = round(1e9 / float(policy.fps))
    t_mid = t_boot + 32 * period_ns
    snap1 = {**snap0, "time_ns": t_mid}
    req1 = ctrl.prepare_request(snap1, prompt, t_mid + 10_000_000)
    if req1 is None or req1["delay"] < 1:
        raise RuntimeError(f"Conditioned RTC refill failed: {ctrl.last_skip_reason}")
    resp1 = policy.infer(req1["observation"])
    info1 = ctrl.accept_response(resp1, req1, now_ns=t_mid + 80_000_000, request_s=0.08)
    if not info1["accepted"]:
        raise RuntimeError(f"Conditioned RTC acceptance failed: {info1}")

    return {
        "status": "passed",
        "backend": "cpu",
        "num_steps": int(num_steps),
        "warmup_shape": list(np.asarray(warm["actions"]).shape),
        "config_source": cfg_desc,
        "resolved_prompt": prompt,
        "prompt_warning": prompt_warn,
        "rtc_mode": rtc_meta.get("mode"),
        "bootstrap_remaining_actions": info0["remaining_actions"],
        "conditioned_delay": req1["delay"],
        "conditioned_raw_prefix_max_abs_err_rad": float(resp1.get("raw_prefix_max_abs_err_rad", 0.0)),
        "conditioned_remaining_actions": info1["remaining_actions"],
    }


def stage_checkpoint(
    source_checkpoint: Path,
    output_dir: Path,
    *,
    assets_root: Path | None = None,
    eval_report: Path | None = None,
    overwrite: bool = False,
    verify_cpu: bool = False,
    verify_steps: int = 2,
) -> dict:
    source = Path(source_checkpoint).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if not (source / "training_manifest.json").is_file() or not (source / "params/_METADATA").is_file():
        raise FileNotFoundError(f"Not a valid PI0.5-Sharpa checkpoint directory: {source}")
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists (pass --overwrite to replace): {target}")
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    resolved_assets = resolve_assets_root(source, assets_root)
    tokenizer_src = resolved_assets / DEFAULT_TOKENIZER_REL
    manifest = json.loads((source / "training_manifest.json").read_text())

    copy_jobs: list[tuple[Path, Path]] = []
    for item_name in COPIED_TOP_LEVEL_ITEMS:
        src_item = source / item_name
        if not src_item.exists():
            if item_name == "_CHECKPOINT_METADATA":
                continue
            raise FileNotFoundError(f"Missing required checkpoint entry: {src_item}")
        if src_item.is_file():
            copy_jobs.append((src_item, target / item_name))
        else:
            for p in sorted(src_item.rglob("*")):
                if p.is_file():
                    copy_jobs.append((p, target / p.relative_to(source)))

    for adapter_name in ADAPTER_FILES:
        src_file = _SCRIPT_DIR / adapter_name
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing canonical adapter file: {src_file}")
        copy_jobs.append((src_file, target / "adapter" / adapter_name))

    copy_jobs.append((tokenizer_src, target / DEFAULT_TOKENIZER_REL))
    if eval_report is not None:
        eval_src = Path(eval_report).expanduser().resolve()
        if not eval_src.is_file():
            raise FileNotFoundError(f"Eval report not found: {eval_src}")
        copy_jobs.append((eval_src, target / "eval_report.json"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        copied = list(pool.map(lambda pair: _copy_verified(pair[0], pair[1]), copy_jobs))

    step = int(json.loads((target / "workbench.json").read_text())["checkpoint_step"])
    validate_workbench_export(target, step)

    dataset = manifest.get("dataset", {})
    visual = dataset.get("visual_preprocessing", {}) or {}
    cameras = raw_cameras(visual)
    enabled = [cam for cam in CAMERAS if camera_enabled(visual, cam)]
    prompts = list(
        dict.fromkeys(
            str(t).strip()
            for t in (dataset.get("tasks") or [])
            if isinstance(t, str) and str(t).strip()
        )
    )
    run_name = source.parent.parent.name if source.parent.name == "checkpoints" else source.parent.name
    checkpoint_id = f"{target.parent.name}:{target.name}"

    commands_md = _render_deploy_commands(
        target,
        manifest,
        checkpoint_id=checkpoint_id,
        cameras=cameras,
        prompts=prompts,
    )
    (target / "DEPLOY_COMMANDS.md").write_text(commands_md)

    offline_verification = None
    if verify_cpu:
        offline_verification = verify_staged_checkpoint_cpu(target, num_steps=verify_steps)

    candidate = {
        "model": "pi05",
        "contract_version": manifest.get("contract_version", "pi05_sharpa_v1.0"),
        "projection_init": manifest.get("projection_init"),
        "normalization": manifest.get("normalization", "q01q99"),
        "run_id": run_name,
        "checkpoint_id": checkpoint_id,
        "path": str(target),
        "source_checkpoint": str(source),
        "source_retained": True,
        "optimizer_updates": step,
        "action_dim": int(manifest["model"]["action_dim"]),
        "action_horizon": int(manifest["model"]["action_horizon"]),
        "rtc_max_delay": int(manifest["model"].get("train_time_rtc_max_delay", 0)),
        "rgb_views": list(cameras),
        "model_camera_inputs": enabled,
        "default_prompt": prompts[0] if prompts else "",
        "supported_prompts": prompts,
        "deploy_adapter_revision": _git_head(_SCRIPT_DIR.parents[2]),
        "tokenizer_bundled": str(DEFAULT_TOKENIZER_REL),
        "inference_only": True,
        "staged_file_count": len(copied),
        "staged_total_bytes": sum(item["bytes"] for item in copied),
        "offline_verification": offline_verification,
        "robot_execution_verified": False,
        "staged_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp = target / "deployment_candidate.json.tmp"
    tmp.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(target / "deployment_candidate.json")
    return candidate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Source archived checkpoint directory")
    p.add_argument("--output", type=Path, required=True, help="Destination staged deploy directory")
    p.add_argument("--assets-root", type=Path, default=None, help="Directory with big_vision/paligemma_tokenizer.model")
    p.add_argument("--eval-report", type=Path, default=None, help="Optional eval_report.json to bundle")
    p.add_argument("--overwrite", action="store_true", help="Replace destination if it already exists")
    p.add_argument("--verify-cpu", action="store_true", help="Run CPU load/warmup/RTC-client handshake smoke test")
    p.add_argument("--verify-steps", type=int, default=2, help="Denoising steps during --verify-cpu smoke")
    args = p.parse_args()

    result = stage_checkpoint(
        args.checkpoint,
        args.output,
        assets_root=args.assets_root,
        eval_report=args.eval_report,
        overwrite=args.overwrite,
        verify_cpu=args.verify_cpu,
        verify_steps=args.verify_steps,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
