# PI0.5-Sharpa v1.0 Canonical Contract (`release/pi05-sharpa-v1`)

This document defines the single canonical PI0.5-RTC pipeline for Tianji + Sharpa bimanual manipulation (58-D absolute joint targets in radians). Historical task-specific worktrees remain read-only archives for reproducibility of prior runs; all new PI0.5 training, evaluation, and deployment belong on `release/pi05-sharpa-v1`.

## 1. Frozen Core Contract (`pi05_sharpa_v1.0`)

| Layer | Locked Standard | Notes |
|---|---|---|
| **Trainer & Runtime** | `trainers/openpitrainer` (JAX / FSDP) | Full-model fine-tuning from released `pi05_base`, LoRA-style asymmetric 32→58 expansion (`ortho_zero_out_v1`: top-256 active-channel orthogonal input + zero output/bias; optional `--projection-init zero` or `plan_d`), fresh optimizer/LR schedule (1× uniform), EMA 0.99 |
| **Action / State Space** | 58-D `absolute_joint` (rad): `left_arm(7) + left_hand(22) + right_arm(7) + right_hand(22)` | Matches `DataWasher v5` LeRobot v3 layout |
| **Horizon & RTC** | `action_horizon = 50`, `train_time_rtc_max_delay = 10` (`clean_prefix` at $t=0$) | `tail = repeat_last`, invalid tail tokens masked in BOTH suffix attention (`~action_valid`) and global valid-target loss |
| **Normalization** | `q01q99` computed strictly on training-split valid frames | `minmax` retained only as explicit opt-in / legacy reload |
| **Discrete State Tokenization** | `PaligemmaTokenizer` clamps normalized state to `[-1.0, 1.0]` before 256-bin discretization | Guarantees strict `[0..255]` bins (0% `-1` tokens) in training & OOD inference; continuous actions remain unclipped |
| **Image Augmentation** | Independent per-camera RNG in `preprocess_observation` | Head camera uses `RandomCrop(95%)+Rotate(+-5°)+ColorJitter`; wrist cameras use independent `ColorJitter` only |
| **Auxiliary Geometry (Optional)** | Default OFF (`bbox_loss_weight = 0.0`, `affordance_loss_weight = 0.0`) | Generic self-describing schema `version: 8` / `"generic_v1"` (supports multi-source, boxes & 2D points); default weight when enabled = `0.003`; `bbox_spatial_augmentation` auto-aligns with active supervision |
| **Checkpointing & Archiving** | Every 0.2 actual epochs (`ceil(steps_per_epoch * 0.2)`) | Default `--archive-train-state latest`: archives full `params/ + assets/ + adapter/ + manifests` every save (~13.5 GB), prunes older `train_state/` (~25 GB) after newer commit |
| **Serving & Post-Processing** | `serve_pi05.py` + `action_postprocess.py` + `pi05_rxmotion.py` | Auto-adapts 3-RGB full & 2-RGB WashCrop/dual-right from `training_manifest.json`; supports `trained` / `guided` / `off` RTC; protects committed prefix bit-identically |

## 2. Standard End-to-End Commands

Run from `trainers/openpitrainer/` with `PYTHONPATH=vendor/openpi/src:vendor/openpi/packages/openpi-client/src:scripts/sharpa_pi05`.

### Step 1: Prepare & Validate Dataset (with Episode-Level Val Split + Diagnostics)
```bash
python scripts/sharpa_pi05/prepare.py \
  --sources /mnt/data/zsh/data/TJ_sharpa/<dataset> \
  --output /path/to/prepared_data \
  --val-ratio 0.05 --split-seed 42

python scripts/sharpa_pi05/validate_data.py /path/to/prepared_data --decode
```
Outputs `anchors.npy` (train), `val_anchors.npy` (held-out episodes), `split.json`, `stats.json` (train-only), and `diagnostics.json` (q01/q99 tail rates, `span/(q99-q01)` ratios, narrow-band joints).

### Step 2: Prepare / Submit Training (DLC or Local DSW)
```bash
# Dry-run + offline preflight + clean git archive (default: q01q99, archive-train-state=latest)
python scripts/sharpa_pi05/dlc_launch.py \
  --run-id <run-id> \
  --prepared-data /path/to/prepared_data \
  --backend dlc --gpus 4 --batch-size 64 --epochs 10

# Or via a versioned JSON run config (CLI flags override config keys):
python scripts/sharpa_pi05/dlc_launch.py --config run_spec.json --submit
```

### Step 3: Standardized Offline Evaluation Gate
```bash
python scripts/sharpa_pi05/eval_pi05.py \
  --checkpoint /path/to/checkpoints/<step> \
  --dataset /path/to/prepared_data \
  --split val --max-samples 64 --rtc-delays 0,4,8,10 \
  --strict-deploy-gate \
  --output /path/to/eval_report.json
```
Stratifies uniformly across all episodes and deduplicated prompt texts, reports per-group (`left_arm`, `left_hand`, `right_arm`, `right_hand`, `all`) MAE/RMSE, simulated client rate-limit telemetry (`client_postprocess`), first-step jump, intra-chunk jerk, and simulated async RTC cutover continuity (`delay = 0/4/8/10`) comparing Trained RTC vs Open-Loop (and optional `--compare-guided`).

### Step 4: Stage Offline-Ready Real-Robot Package (`ckpt/TJ_sharpa/`)
```bash
python scripts/sharpa_pi05/stage_deploy.py \
  --checkpoint /mnt/data/zsh/runs/TJ_sharpa/openpitrainer/<run_id>/checkpoints/<step> \
  --output /mnt/data/zsh/ckpt/TJ_sharpa/<run_id>/<label> \
  --eval-report /path/to/eval_report.json \
  --verify-cpu
```
Creates an inference-only directory (no `train_state/`) with refreshed canonical `adapter/`, bundled `big_vision/paligemma_tokenizer.model`, verified `workbench.json` + `deployment_candidate.json`, and ready-to-copy `DEPLOY_COMMANDS.md`.

### Step 5: Unified Policy Serving & RxMotion Client (Serial OR Async Trained RTC)
```bash
# Server (GPU host — works for full 3-RGB AND 2-RGB WashCrop/dual-right automatically;
# auto-resolves bundled/local tokenizer and vendored OpenPI; supports --dry-run)
python adapter/serve_pi05.py \
  --checkpoint /mnt/data/zsh/ckpt/TJ_sharpa/<run_id>/<label> \
  --rtc-mode trained --host 0.0.0.0 --port 8000

# Option A: Real-robot Async 30 Hz Trained RTC (Recommended — zero pause between chunks!)
# Automatically configures 2-RGB vs 3-RGB cameras and default prompt from server metadata.
# Optional: --task "<prompt>", --expected-checkpoint-id <run:label>, --max-arm-speed-rad-s <rad/s>, --dagger
python adapter/pi05_rtc_rxmotion.py \
  --host <server-ip> --port 8000 --execute

# Option B: Real-robot Serial fallback (uses RxTianjiSharpa client_node.py + quintic boundary blend;
# also auto-configures 2-RGB vs 3-RGB cameras and default prompt when omitted)
python adapter/pi05_rxmotion.py \
  --host <server-ip> --port 8000 --execute
```

## 3. Generic BBox / Affordance Schema (`version: "generic_v1"` or `8`)

No code changes are required to add new tasks, cameras, box/point targets, or multi-source collections:
```json
{
  "version": "generic_v1",
  "dataset_ids": ["batch_a", "batch_b"],
  "camera": "head_color",
  "image_size": [1280, 720],
  "coordinate_space": "full_image_xyxy_pixels",
  "targets": [
    {"name": "selected_bottle", "kind": "box", "query": "In the head image, locate the selected bottle."},
    {"name": "grasp_point", "kind": "point", "query": "In the head image, locate the grasp point."}
  ],
  "annotations": [
    {"dataset_id": "batch_a", "episode_index": 0, "frame_index": 12, "selected_bottle": [100, 120, 300, 420], "grasp_point": [200, 210]}
  ]
}
```

## 4. Compatibility Guarantees (`pi05-sharpa-v1.3`)

- **Asymmetric 32→58 Projection Expansion (`ortho_zero_out_v1`, default)**: Preserves pretrained `0:32` projections untouched; initializes expanded `32:58` input rows inside the top-256 active readout channels strictly orthogonal to `0:32` at matched pretrained row norm; keeps `action_out_proj[:, 32:58]` and `bias[32:58]` at exact `0` (LoRA/ControlNet zero-out warm-start, zero Step-1 gradient shock and zero Step-0 calibration overhead). Explicit opt-in switches `--projection-init zero` (legacy baseline) and `--projection-init plan_d` (adds Step-0 ridge calibration, strictly guarded against overwriting already-58-D warm-start checkpoints) are available for controlled A/B runs. Keeps exact 58-D checkpoint/inference compatibility and uniform 1× (`2.5e-5`) LR.
- **Data Contract Enforcement**: `prepare.py` CLI automatically reads `meta/training_selection.json`, `meta/temporal_quality.json`, `meta/segment_mapping.json`, and `meta/holdout_split.json`, groups washed segments by original source recording to prevent train/val leakage, and breaks action horizons at timestamp gaps (`> 1.5 / fps`).
- **Same Branch for Training, Eval, and Real-Robot Deployment**: Both the GPU policy server (`adapter/serve_pi05.py`), offline eval gate (`adapter/eval_pi05.py`), and both robot-side clients (`adapter/pi05_rtc_rxmotion.py` for 30 Hz async Trained RTC and `adapter/pi05_rxmotion.py` for serial fallback with cross-chunk continuity) live on `release/pi05-sharpa-v1` and are automatically bundled into every checkpoint's `adapter/` directory.
- **No `RxTianjiSharpa` Core Edits Required**: `adapter/pi05_rtc_rxmotion.py` speaks the robot executor's existing ROS2 topic contract (`/tianji_arm/{left,right}/joint_state`, `/wave/{left,right}/joint_states`, `/camera/*/compressed`, `/inference/executor_enabled`, `/inference/action_chunk` 58-D `Float32MultiArray`) directly.
- **Strict `workbench.json` Schema Parity**: Top-level `workbench.json` keys stay identical to upstream `YiPan-ECLab/OpenpiTrainer`; v1.x contract metadata (`contract_version`, `state_clip_range`, `projection_init`) lives in `training_manifest.json` and WebSocket metadata.
- **Self-Enforcing Tokenizer & Realtime Guard**: `adapter/infer.py:load_policy()` probes `PaligemmaTokenizer` on startup and enforces `state_clip_range` even in older containers, and validates `pi0_realtime` Trained-RTC compatibility before serving.
