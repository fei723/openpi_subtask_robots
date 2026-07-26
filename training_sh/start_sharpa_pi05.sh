#!/usr/bin/env bash
# PI0.5 Sharpa 单臂训练启动脚本。
#
# 首次启动或从最近的 checkpoint 安全恢复（默认模式）：
#   nohup bash training_sh/start_sharpa_pi05.sh \
#     > training_sh/log_sharpa_pi05.log 2>&1 &
#
# 一次性环境初始化：
#   export UV_PROJECT_ENVIRONMENT="${HOME}/.local/share/openpi-venvs/openpi-sharpa-single-arm"
#   GIT_LFS_SKIP_SMUDGE=1 uv sync
#   GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
#
# 确认要删除同名实验后重新训练：
#   CONFIRM_OVERWRITE=1 bash training_sh/start_sharpa_pi05.sh overwrite
#
# 训练已完成但上传失败时，仅重试上传：
#   bash training_sh/start_sharpa_pi05.sh upload-only
#
# 临时不上传 checkpoint：
#   UPLOAD_CHECKPOINTS=0 bash training_sh/start_sharpa_pi05.sh
#
# 常用覆盖项：
#   SHARPA_DATASET_DIR=/path/to/dataset
#   SHARPA_EXP_NAME=my_experiment
#   SHARPA_NUM_TRAIN_STEPS=60000
#   SHARPA_NUM_WORKERS=16
#   SHARPA_BATCH_SIZE=32
#   SHARPA_FSDP_DEVICES=8
#   SHARPA_SKILL_ACTION_LOSS_MASK=1  # 1=开启（默认），0=关闭对照
#   OPENPI_FFMPEG_LIB_DIR=/path/to/ffmpeg/lib
#   UV_PROJECT_ENVIRONMENT=/path/to/machine-local/venv

set -Eeuo pipefail

finish() {
    rc=$?
    trap - EXIT
    echo "===== [$(date '+%F %T')] done rc=${rc} ====="
    exit "${rc}"
}
trap finish EXIT

REPO_DIR="${OPENPI_REPO_DIR:-/public/hz_nas/suohang/code/openpi-sharpa-single-arm}"
DATASET_DIR="${SHARPA_DATASET_DIR:-/public/hz_nas/suohang/data/eco65_sharpa_skillv1_0722_openpi_lowres}"
BASE_PARAMS_DIR="${PI05_BASE_PARAMS_DIR:-/public/hz_nas/suohang/model/openpi-assets/checkpoints/pi05_base/params}"
ASSETS_BASE_DIR="${OPENPI_ASSETS_BASE_DIR:-${REPO_DIR}/assets}"
CHECKPOINT_BASE_DIR="${OPENPI_CHECKPOINT_BASE_DIR:-${REPO_DIR}/checkpoints}"
CHECKPOINT_UPLOAD_MOUNT="${OPENPI_CHECKPOINT_UPLOAD_MOUNT:-/public/hz_oss}"
CHECKPOINT_UPLOAD_ROOT="${OPENPI_CHECKPOINT_UPLOAD_ROOT:-${CHECKPOINT_UPLOAD_MOUNT}/suohang/ckpt}"
UPLOAD_CHECKPOINTS="${UPLOAD_CHECKPOINTS:-1}"
# 默认参数与服务器最近一次 skillv1 训练保持一致；均可通过环境变量覆盖。
EXP_NAME="${SHARPA_EXP_NAME:-pi05_sharpa_single_arm_h50_skillv1_v1}"
NUM_TRAIN_STEPS="${SHARPA_NUM_TRAIN_STEPS:-60000}"
NUM_WORKERS="${SHARPA_NUM_WORKERS:-16}"
BATCH_SIZE="${SHARPA_BATCH_SIZE:-32}"
FSDP_DEVICES="${SHARPA_FSDP_DEVICES:-8}"
SAVE_INTERVAL="${SHARPA_SAVE_INTERVAL:-10000}"
KEEP_PERIOD="${SHARPA_KEEP_PERIOD:-10000}"
# skill=1 时只屏蔽由原子技能接管的 22D 手关节 loss，EE 与 skill 仍监督。
SKILL_ACTION_LOSS_MASK="${SHARPA_SKILL_ACTION_LOSS_MASK:-1}"
FFMPEG_LIB_DIR="${OPENPI_FFMPEG_LIB_DIR:-/root/miniconda3/envs/openpi/lib}"
# 代码位于共享 NAS，但 Python 环境必须由每台机器独立维护。
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${HOME}/.local/share/openpi-venvs/openpi-sharpa-single-arm}"
RUN_MODE="${1:-resume}"
RUN_TRAINING=1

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
    upload-only)
        RUN_TRAINING=0
        RUN_MODE_ARGS=()
        ;;
    *)
        echo "用法：bash training_sh/start_sharpa_pi05.sh [fresh|resume|overwrite|upload-only]" >&2
        exit 2
        ;;
esac

case "${UPLOAD_CHECKPOINTS}" in
    0 | 1) ;;
    *)
        echo "UPLOAD_CHECKPOINTS 只能设为 0 或 1，当前值为：${UPLOAD_CHECKPOINTS}" >&2
        exit 2
        ;;
esac

case "${SKILL_ACTION_LOSS_MASK}" in
    0 | 1) ;;
    *)
        echo "SHARPA_SKILL_ACTION_LOSS_MASK 只能设为 0 或 1，当前值为：${SKILL_ACTION_LOSS_MASK}" >&2
        exit 2
        ;;
esac

for integer_var in NUM_TRAIN_STEPS NUM_WORKERS BATCH_SIZE FSDP_DEVICES SAVE_INTERVAL KEEP_PERIOD; do
    if [[ ! "${!integer_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "${integer_var} 必须是正整数，当前值为：${!integer_var}" >&2
        exit 2
    fi
done

if [[ "${RUN_MODE}" == "upload-only" && "${UPLOAD_CHECKPOINTS}" != "1" ]]; then
    echo "upload-only 模式要求 UPLOAD_CHECKPOINTS=1。" >&2
    exit 2
fi

REQUIRED_PATHS=(
    "${REPO_DIR}/scripts/train.py"
)
if [[ "${RUN_TRAINING}" == "1" ]]; then
    if ! command -v uv >/dev/null 2>&1; then
        echo "找不到 uv。请先完成项目环境初始化。" >&2
        exit 1
    fi
    REQUIRED_PATHS+=(
        "${DATASET_DIR}/meta/info.json"
        "${BASE_PARAMS_DIR}"
        "${ASSETS_BASE_DIR}/pi05_sharpa_single_arm/sharpa_single_arm/norm_stats.json"
    )
fi
for required_path in "${REQUIRED_PATHS[@]}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "缺少训练所需路径：${required_path}" >&2
        exit 1
    fi
done

cd "${REPO_DIR}" || exit 1

prepare_checkpoint_upload() {
    local probe

    command -v rsync >/dev/null 2>&1 || {
        echo "找不到 rsync，无法上传 checkpoint。" >&2
        return 20
    }
    command -v mountpoint >/dev/null 2>&1 || {
        echo "找不到 mountpoint，无法确认 OSS 是否已挂载。" >&2
        return 20
    }
    command -v findmnt >/dev/null 2>&1 || {
        echo "找不到 findmnt，无法确认 OSS 挂载来源。" >&2
        return 20
    }
    if [[ ! -d "${CHECKPOINT_UPLOAD_MOUNT}" ]] || ! mountpoint -q "${CHECKPOINT_UPLOAD_MOUNT}"; then
        echo "OSS 未挂载到 ${CHECKPOINT_UPLOAD_MOUNT}，拒绝写入 checkpoint。" >&2
        return 21
    fi

    mkdir -p "${CHECKPOINT_UPLOAD_ROOT}"
    probe="$(mktemp "${CHECKPOINT_UPLOAD_ROOT}/.openpi-write-test.XXXXXX")" || {
        echo "OSS checkpoint 目录不可写：${CHECKPOINT_UPLOAD_ROOT}" >&2
        return 22
    }
    rm -f -- "${probe}"

    echo "OSS 挂载：$(findmnt -n -o SOURCE,FSTYPE,TARGET -T "${CHECKPOINT_UPLOAD_MOUNT}")"
    echo "Checkpoint 上传目录：${CHECKPOINT_UPLOAD_ROOT}"
}

sync_checkpoint() {
    local source_dir="${CHECKPOINT_BASE_DIR}/pi05_sharpa_single_arm/${EXP_NAME}"
    local target_dir="${CHECKPOINT_UPLOAD_ROOT}/pi05_sharpa_single_arm/${EXP_NAME}"
    local marker="${target_dir}/.openpi-sync-complete"
    local marker_tmp="${marker}.tmp.$$"
    local mount_before
    local mount_after
    local rsync_rc

    if [[ ! -d "${source_dir}" ]]; then
        echo "找不到待上传的实验目录：${source_dir}" >&2
        return 23
    fi
    if ! find "${source_dir}" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended -regex '.*/[0-9]+' \
        -print -quit | grep -q .; then
        echo "实验目录中没有数字编号的 checkpoint：${source_dir}" >&2
        return 23
    fi

    mount_before="$(findmnt -n -o SOURCE,FSTYPE,TARGET -T "${CHECKPOINT_UPLOAD_MOUNT}")"
    mkdir -p "${target_dir}"
    rm -f -- "${marker}" "${marker_tmp}"

    echo "===== [$(date '+%F %T')] syncing checkpoint ====="
    echo "源目录：${source_dir}"
    echo "目标目录：${target_dir}"
    rsync \
        -a \
        --no-owner \
        --no-group \
        --no-perms \
        --partial \
        --partial-dir=.rsync-partial \
        --human-readable \
        --info=progress2,stats2 \
        "${source_dir}/" \
        "${target_dir}/" || {
        rsync_rc=$?
        echo "训练已成功，但 checkpoint 同步失败，rsync rc=${rsync_rc}。" >&2
        return "${rsync_rc}"
    }

    if ! mountpoint -q "${CHECKPOINT_UPLOAD_MOUNT}"; then
        echo "同步期间 OSS 挂载丢失：${CHECKPOINT_UPLOAD_MOUNT}" >&2
        return 24
    fi
    mount_after="$(findmnt -n -o SOURCE,FSTYPE,TARGET -T "${CHECKPOINT_UPLOAD_MOUNT}")"
    if [[ "${mount_before}" != "${mount_after}" ]]; then
        echo "同步期间 OSS 挂载来源发生变化，拒绝发布完成标记。" >&2
        return 24
    fi

    printf 'source=%s\nexperiment=%s\nsynced_at=%s\n' \
        "${source_dir}" "${EXP_NAME}" "$(date -Is)" > "${marker_tmp}"
    mv -f -- "${marker_tmp}" "${marker}"
    echo "===== [$(date '+%F %T')] checkpoint sync complete ====="
}

if [[ "${UPLOAD_CHECKPOINTS}" == "1" ]]; then
    prepare_checkpoint_upload
fi

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/public/hz_nas/suohang/data}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/public/hz_nas/suohang/model}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WANDB_DIR:-${REPO_DIR}/wandb}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export PYTHONUNBUFFERED=1
# 服务器通过 Conda 环境提供 torchcodec 所需的 FFmpeg 动态库；其他机器
# 可以设置 OPENPI_FFMPEG_LIB_DIR，已有系统 FFmpeg 时也可将其设为空字符串。
if [[ -n "${FFMPEG_LIB_DIR}" ]]; then
    if [[ -d "${FFMPEG_LIB_DIR}" ]]; then
        export LD_LIBRARY_PATH="${FFMPEG_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    else
        echo "警告：FFmpeg 动态库目录不存在，将继续使用系统库：${FFMPEG_LIB_DIR}" >&2
    fi
fi

if [[ "${RUN_TRAINING}" == "1" ]]; then
    mkdir -p "${CHECKPOINT_BASE_DIR}" "${WANDB_DIR}"
fi

TRAIN_ARGS=(
    scripts/train.py
    pi05_sharpa_single_arm
    "--exp-name=${EXP_NAME}"
    "--data.repo-id=${DATASET_DIR}"
    "--weight-loader.params-path=${BASE_PARAMS_DIR}"
    "--assets-base-dir=${ASSETS_BASE_DIR}"
    "--checkpoint-base-dir=${CHECKPOINT_BASE_DIR}"
    "--batch-size=${BATCH_SIZE}"
    "--fsdp-devices=${FSDP_DEVICES}"
    "--num-train-steps=${NUM_TRAIN_STEPS}"
    "--num-workers=${NUM_WORKERS}"
    "--save-interval=${SAVE_INTERVAL}"
    "--keep-period=${KEEP_PERIOD}"
    "${RUN_MODE_ARGS[@]}"
)
if [[ "${SKILL_ACTION_LOSS_MASK}" == "1" ]]; then
    TRAIN_ARGS+=("--model.skill-action-loss-mask")
else
    TRAIN_ARGS+=("--model.no-skill-action-loss-mask")
fi

if [[ "${RUN_TRAINING}" == "1" ]]; then
    echo "===== [$(date '+%F %T')] start mode=${RUN_MODE} exp=${EXP_NAME} ====="
    echo "dataset=${DATASET_DIR}"
    echo "steps=${NUM_TRAIN_STEPS} batch=${BATCH_SIZE} workers=${NUM_WORKERS} fsdp_devices=${FSDP_DEVICES}"
    echo "skill_action_loss_mask=${SKILL_ACTION_LOSS_MASK} (mask action[9:31] when target skill is active)"
    uv run "${TRAIN_ARGS[@]}"
fi

if [[ "${UPLOAD_CHECKPOINTS}" == "1" ]]; then
    sync_checkpoint
fi
