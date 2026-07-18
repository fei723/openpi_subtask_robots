#!/usr/bin/env bash
# PI0.5 Sharpa 单臂训练启动脚本。
#
# 首次启动或从最近的 checkpoint 安全恢复（默认模式）：
#   nohup bash training_sh/start_sharpa_pi05.sh \
#     > training_sh/log_sharpa_pi05.log 2>&1 &
#
# 一次性环境初始化：
#   GIT_LFS_SKIP_SMUDGE=1 uv sync
#   GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
#
# 确认要删除同名实验后重新训练：
#   CONFIRM_OVERWRITE=1 bash training_sh/start_sharpa_pi05.sh overwrite

set -Eeuo pipefail

finish() {
    rc=$?
    trap - EXIT
    echo "===== [$(date '+%F %T')] done rc=${rc} ====="
    exit "${rc}"
}
trap finish EXIT

REPO_DIR="${OPENPI_REPO_DIR:-/public/hz_nas/suohang/code/openpi-sharpa-single-arm}"
DATASET_DIR="${SHARPA_DATASET_DIR:-/public/hz_nas/suohang/data/sharpa_pick_0717_fix}"
BASE_PARAMS_DIR="${PI05_BASE_PARAMS_DIR:-/public/hz_nas/suohang/model/openpi-assets/checkpoints/pi05_base/params}"
ASSETS_BASE_DIR="${OPENPI_ASSETS_BASE_DIR:-${REPO_DIR}/assets}"
CHECKPOINT_BASE_DIR="${OPENPI_CHECKPOINT_BASE_DIR:-${REPO_DIR}/checkpoints}"
EXP_NAME="${SHARPA_EXP_NAME:-pi05_sharpa_single_arm_v1}"
RUN_MODE="${1:-resume}"

case "${RUN_MODE}" in
    fresh)
        RUN_MODE_ARGS=()
        ;;
    resume)
        RUN_MODE_ARGS=(--resume)
        ;;
    overwrite)
        if [[ "${CONFIRM_OVERWRITE:-0}" != "1" ]]; then
            echo "拒绝覆盖已有 checkpoint。若确实需要重训，请设置 CONFIRM_OVERWRITE=1。" >&2
            exit 2
        fi
        RUN_MODE_ARGS=(--overwrite)
        ;;
    *)
        echo "用法：bash training_sh/start_sharpa_pi05.sh [fresh|resume|overwrite]" >&2
        exit 2
        ;;
esac

if ! command -v uv >/dev/null 2>&1; then
    echo "找不到 uv。请先完成项目环境初始化。" >&2
    exit 1
fi

REQUIRED_PATHS=(
    "${REPO_DIR}/scripts/train.py"
    "${DATASET_DIR}/meta/info.json"
    "${BASE_PARAMS_DIR}"
    "${ASSETS_BASE_DIR}/pi05_sharpa_single_arm/sharpa_single_arm/norm_stats.json"
)
for required_path in "${REQUIRED_PATHS[@]}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "缺少训练所需路径：${required_path}" >&2
        exit 1
    fi
done

cd "${REPO_DIR}" || exit 1

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/public/hz_nas/suohang/data}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/public/hz_nas/suohang/model}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${REPO_DIR}/wandb}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export PYTHONUNBUFFERED=1

mkdir -p "${CHECKPOINT_BASE_DIR}" "${WANDB_DIR}"

TRAIN_ARGS=(
    scripts/train.py
    pi05_sharpa_single_arm
    "--exp-name=${EXP_NAME}"
    "--data.repo-id=${DATASET_DIR}"
    "--weight-loader.params-path=${BASE_PARAMS_DIR}"
    "--assets-base-dir=${ASSETS_BASE_DIR}"
    "--checkpoint-base-dir=${CHECKPOINT_BASE_DIR}"
    --batch-size=32
    --fsdp-devices=8
    --num-train-steps=30000
    --num-workers=8
    --save-interval=10000
    --keep-period=10000
    "${RUN_MODE_ARGS[@]}"
)

echo "===== [$(date '+%F %T')] start mode=${RUN_MODE} exp=${EXP_NAME} ====="
uv run "${TRAIN_ARGS[@]}"
