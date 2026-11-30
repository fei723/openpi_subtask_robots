# PI0.5-Sharpa v1.0 Canonical Contract (`release/pi05-sharpa-v1`)

This document defines the single canonical PI0.5-RTC pipeline for Tianji + Sharpa bimanual manipulation (58-D absolute joint targets in radians). Historical task-specific worktrees remain read-only archives for reproducibility of prior runs; all new PI0.5 training, evaluation, and deployment belong on `release/pi05-sharpa-v1`.

## 1. Frozen Core Contract (`pi05_sharpa_v1.0`)

| Layer | Locked Standard | Notes |
|---|---|---|
| **Trainer & Runtime** | `trainers/openpitrainer` (JAX / FSDP) | Full-model fine-tuning from released `pi05_base`, fresh optimizer/LR schedule, EMA 0.99 |
| **Action / State Space** | 58-D `absolute_joint` (rad): `left_arm(7) + left_hand(22) + right_arm(7) + right_hand(22)` | Matches `DataWasher v5` LeRobot v3 layout |
| **Horizon & RTC** | `action_horizon = 50`, `train_time_rtc_max_delay = 10` (`clean_prefix` at $t=0$) | `tail = repeat_last_mask_global_valid_mean` |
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
  --output /path/to/eval_report.json
```
Reports per-group (`left_arm`, `left_hand`, `right_arm`, `right_hand`, `all`) MAE/RMSE, first-step jump, intra-chunk jerk, and simulated async RTC cutover continuity (`delay = 0/4/8/10`) comparing Trained RTC vs Open-Loop (and optional `--compare-guided`).

### Step 4: Unified Policy Serving & RxMotion Client
```bash
# Server (works for full 3-RGB AND 2-RGB WashCrop/dual-right checkpoints automatically)
python scripts/sharpa_pi05/serve_pi05.py \
  --checkpoint /path/to/checkpoints/<step> \
  --assets-root /mnt/data/zsh/ckpt/TJ_sharpa/lerobot_v002 \
  --rtc-mode trained --host 0.0.0.0 --port 8000

# Robot client (full 3-RGB default; pass --config adapter/pi05_washcrop_rxmotion.json for 2-RGB)
python adapter/pi05_rxmotion.py \
  --host <server-ip> --port 8000 \
  --task "<task prompt>" --execute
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

## 4. Robot Workstation (`RxTianjiSharpa`) Async Trained-RTC Checklist

Current workstation `RxTianjiSharpa/inference/rtc_nodes.py` still hardcodes `action_horizon == 32`, `mode == 'eef'`, and `EE62` (`62-D`) conversions. To enable full async Trained RTC on the robot for PI0.5-Sharpa v1.0 (`H=50, joint58`):

1. Read `action_horizon = metadata['action_horizon']` (`50`) and `action_dim = metadata['action_dim']` (`58`) dynamically instead of hardcoding `(32, 62)`.
2. Accept `mode == 'joint'` alongside `mode == 'eef'`, using `action_postprocess.concat_joint58` / `split_joint58` and `Joint58RTCQueue(hz=30, horizon=50, action_dim=58)` shipped in every checkpoint's `adapter/action_postprocess.py`.
3. Pass `rtc/action_prefix` (`(D, 58)`) and `rtc/inference_delay` (`D <= 10`) into `Pi05Joint58Client` (already supported by `adapter/pi05_rxmotion.py` and `adapter/serve_pi05.py`).
4. Keep `ChunkTransition` blending **OFF** when async Trained RTC is active (the server snaps committed prefix rows to exact targets and preserves them through post-processing); keep `ChunkTransition` / `PostprocessConfig.blend_duration_s = 0.15` **ON** only for serial fallback (`client_node.py`).
