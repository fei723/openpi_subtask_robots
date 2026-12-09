# Tianji / Sharpa joint RTC branch

Imported from YiPan-ECLab/OpenpiTrainer commit
`f01edcc87275726266885ce9e5f4431e0cac6262` (2026-11-12).
Source: https://molinx-cn-shanghai.devops.aliyuncs.com/codeup/molinx/YiPan-ECLab/OpenpiTrainer
Original README, THIRD_PARTY and vendor licenses are retained. This directory
runs its own `vendor/openpi`, without importing the parent repository's 62-D policy.

Contract: three RGB cameras, language and current measured joint state; 58-D
absolute joint targets in radians, ordered left arm7/left hand22/right arm7/right
hand22. Horizon50, trained RTC delay0..10, quantile normalization, global valid
suffix MSE, full-model fine-tuning and EMA0.99 remain upstream behavior.
This requires a joint-command robot adapter; the existing 62-D wrist-pose server
is a different model contract. No tactile or MoGe features are enabled.

Our integration reads the frozen collection's recording selection and relevant
field masks. It recovers omitted arm-joint-command gaps from original source
clocks. Wrist-pose/tactile masks do not become joint/RGB masks. Gaps terminate the
valid contiguous target prefix; padding repeats its last valid target and is
excluded from loss. Original recording timestamps, videos, selections and masks
remain unchanged. Quantiles use each valid physical frame once.

Training defaults to **10 real drop-last loader epochs**, global batch64,
checkpoints every 0.25 epoch (rounded up to whole optimizer updates), and no gradient accumulation.
The LR peak remains upstream2.5e-5,
warmup1000 (clipped for smoke runs), cosine decay ends at the actual final update.
All new jobs start from original released pi05_base with a new optimizer.
`--steps` and `--save-freq` are explicit overrides for preflight/debugging only.

Set PYTHONPATH to `vendor/openpi/src:vendor/openpi/packages/openpi-client/src`.
Prepare: `python scripts/sharpa_pi05/prepare_collection.py --collection DATASET_JSON --output CACHE`.
Plan: `python scripts/sharpa_pi05/schedule.py --dataset CACHE --batch-size 64`.
Train: `python scripts/sharpa_pi05/train.py --dataset CACHE --pretrained PI05_BASE --output LOCAL_ORBAX --archive OSS_RUN --fsdp-devices 4`.
The first actual full-batch updates validate strict base loading and finite
forward/backward/optimizer behavior, then continue directly. No duplicate GPU
smoke job or repeated model initialization is required.
Closed native Orbax checkpoint files are archived to OSS at each checkpoint.
The archived step directory is the number of completed optimizer updates.
Shuffling uses seed+epoch. Resuming this variant restores the next data batch
from the optimizer update count, without decoding previous epochs again.

Hardware/batch migration may resume this run's own full checkpoint. The epoch/LR
coordinate is preserved while the actual Adam/update count continues. Use
resume_completed_epochs, resume_completed_updates and lr_steps_per_epoch. Native
restore explicitly places optimizer, model and EMA arrays on the new FSDP mesh.
