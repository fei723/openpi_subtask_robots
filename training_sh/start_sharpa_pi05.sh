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
#   mkdir -p /root/openpi_cache/openpi-assets/checkpoints
#   cp -rL --no-preserve=ownership,mode \
#     /public/hz_oss/suohang/model/openpi-assets/checkpoints/pi05_base/. \
#     /root/openpi_cache/openpi-assets/checkpoints/pi05_base/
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
#   OPENPI_CACHE_DIR=/root/openpi_cache
#   OPENPI_ASSETS_BASE_DIR=/path/to/assets  # 通常无需设置，默认使用仓库 assets/
#   OPENPI_CHECKPOINT_BASE_DIR=/root/ckpt
#   OPENPI_FFMPEG_LIB_DIR=/path/to/ffmpeg/lib

set -Eeuo pipefail

finish() {
    rc=$?
    trap - EXIT
    echo "===== [$(date '+%F %T')] done rc=${rc} ====="
    exit "${rc}"
}
trap finish EXIT

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${OPENPI_REPO_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PERSISTENT_ROOT="${SHARPA_PERSISTENT_ROOT:-/public/hz_oss/suohang}"
OPENPI_CACHE_DIR="${OPENPI_CACHE_DIR:-/root/openpi_cache}"
TRAIN_CONFIG="pi05_sharpa_single_arm_train100"
DATASET_DIR="${SHARPA_DATASET_DIR:-${PERSISTENT_ROOT}/data/eco65_sharpa_skillv1_0722_0724_6d_lowres_train100}"
# OSS 只作为持久化源。训练前先复制到本机缓存，避免每个 step 都读取 OSSFS。
BASE_PARAMS_SOURCE_DIR="${PI05_BASE_PARAMS_SOURCE_DIR:-${PERSISTENT_ROOT}/model/openpi-assets/checkpoints/pi05_base/params}"
BASE_PARAMS_DIR="${PI05_BASE_PARAMS_DIR:-${OPENPI_CACHE_DIR}/openpi-assets/checkpoints/pi05_base/params}"
ASSETS_BASE_DIR="${OPENPI_ASSETS_BASE_DIR:-${REPO_DIR}/assets}"
CHECKPOINT_BASE_DIR="${OPENPI_CHECKPOINT_BASE_DIR:-/root/ckpt}"
CHECKPOINT_UPLOAD_MOUNT="${OPENPI_CHECKPOINT_UPLOAD_MOUNT:-/public/hz_oss}"
CHECKPOINT_UPLOAD_ROOT="${OPENPI_CHECKPOINT_UPLOAD_ROOT:-${PERSISTENT_ROOT}/ckpt}"
UPLOAD_CHECKPOINTS="${UPLOAD_CHECKPOINTS:-1}"
NORM_ASSET_ID="sharpa_single_arm_train100"
NORM_STATS_PATH="${ASSETS_BASE_DIR}/${TRAIN_CONFIG}/${NORM_ASSET_ID}/norm_stats.json"
# 这份统计来自旧数据，已通过完整训练变换复算确认与 train100 不匹配。
KNOWN_INVALID_NORM_STATS_SHA256="53f7830d9a71e9ba5bdf9e37dc78c7ea377fad6d508d6d729cb7c60b22889f7a"
# 使用新实验名，避免 --resume 接续到错误 norm stats 训练出的 checkpoint。
EXP_NAME="${SHARPA_EXP_NAME:-pi05_sharpa_skill_mask_train100_normv2}"
NUM_TRAIN_STEPS="${SHARPA_NUM_TRAIN_STEPS:-60000}"
NUM_WORKERS="${SHARPA_NUM_WORKERS:-16}"
BATCH_SIZE="${SHARPA_BATCH_SIZE:-32}"
FSDP_DEVICES="${SHARPA_FSDP_DEVICES:-8}"
SAVE_INTERVAL="${SHARPA_SAVE_INTERVAL:-10000}"
KEEP_PERIOD="${SHARPA_KEEP_PERIOD:-10000}"
# skill=1 时只屏蔽由原子技能接管的 22D 手关节 loss，EE 与 skill 仍监督。
SKILL_ACTION_LOSS_MASK="${SHARPA_SKILL_ACTION_LOSS_MASK:-1}"
FFMPEG_LIB_DIR="${OPENPI_FFMPEG_LIB_DIR:-/root/miniconda3/envs/openpi/lib}"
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
        "${NORM_STATS_PATH}"
    )
fi
for required_path in "${REQUIRED_PATHS[@]}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "缺少训练所需路径：${required_path}" >&2
        exit 1
    fi
done
if [[ "${RUN_TRAINING}" == "1" && ! -d "${BASE_PARAMS_DIR}" ]]; then
    echo "缺少服务器本地 PI0.5 base 参数：${BASE_PARAMS_DIR}" >&2
    echo "请先从只读持久化源复制：${BASE_PARAMS_SOURCE_DIR}" >&2
    exit 1
fi

if [[ "${RUN_TRAINING}" == "1" ]]; then
    if ! command -v sha256sum >/dev/null 2>&1; then
        echo "找不到 sha256sum，无法校验 norm stats。" >&2
        exit 1
    fi
    norm_stats_sha256="$(sha256sum "${NORM_STATS_PATH}" | awk '{print $1}')"
    if [[ "${norm_stats_sha256}" == "${KNOWN_INVALID_NORM_STATS_SHA256}" ]]; then
        echo "检测到已确认错误的旧 norm stats：${NORM_STATS_PATH}" >&2
        echo "请为 ${NORM_ASSET_ID} 重新运行 scripts/compute_norm_stats.py 后再训练。" >&2
        exit 1
    fi
fi

cd "${REPO_DIR}" || exit 1

prepare_checkpoint_upload() {
    local probe

    command -v cp >/dev/null 2>&1 || {
        echo "找不到 cp，无法上传 checkpoint。" >&2
        return 20
    }
    command -v sha256sum >/dev/null 2>&1 || {
        echo "找不到 sha256sum，无法校验 checkpoint。" >&2
        return 20
    }
    command -v cmp >/dev/null 2>&1 || {
        echo "找不到 cmp，无法校验 checkpoint。" >&2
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
    local source_dir="${CHECKPOINT_BASE_DIR}/${TRAIN_CONFIG}/${EXP_NAME}"
    local target_dir="${CHECKPOINT_UPLOAD_ROOT}/${TRAIN_CONFIG}/${EXP_NAME}"
    local marker="${target_dir}/.openpi-sync-complete"
    local source_manifest
    local target_manifest
    local mount_before
    local mount_after
    local copy_rc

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
    rm -f -- "${marker}"
    source_manifest="$(mktemp /tmp/openpi-source-checksums.XXXXXX)"
    target_manifest="$(mktemp /tmp/openpi-target-checksums.XXXXXX)"
    trap 'rm -f -- "${source_manifest:-}" "${target_manifest:-}"' RETURN

    echo "===== [$(date '+%F %T')] syncing checkpoint ====="
    echo "源目录：${source_dir}"
    echo "目标目录：${target_dir}"
    # OSSFS 不可靠地支持 rsync 的临时文件 rename，因此直接复制，再逐文件回读校验。
    cp -rL --no-preserve=ownership,mode "${source_dir}/." "${target_dir}/" || {
        copy_rc=$?
        echo "训练已成功，但 checkpoint 复制失败，cp rc=${copy_rc}。" >&2
        return "${copy_rc}"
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

    (
        cd "${source_dir}"
        find . -type f -print0 | sort -z | xargs -0 -r sha256sum
    ) > "${source_manifest}"
    (
        cd "${target_dir}"
        find . -type f ! -name '.openpi-sync-complete' -print0 | sort -z | xargs -0 -r sha256sum
    ) > "${target_manifest}"
    if ! cmp -s "${source_manifest}" "${target_manifest}"; then
        echo "Checkpoint 复制后的文件清单或 SHA256 不一致，拒绝发布完成标记。" >&2
        echo "目标目录可能含旧文件，请人工核对：${target_dir}" >&2
        return 25
    fi

    printf 'source=%s\nexperiment=%s\nsynced_at=%s\n' \
        "${source_dir}" "${EXP_NAME}" "$(date -Is)" > "${marker}"
    echo "===== [$(date '+%F %T')] checkpoint sync complete ====="
}

if [[ "${UPLOAD_CHECKPOINTS}" == "1" ]]; then
    prepare_checkpoint_upload
fi

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${HOME}/.local/share/openpi-venvs/openpi-sharpa-single-arm}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/root/lerobot_cache}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${OPENPI_CACHE_DIR}}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WANDB_DIR:-/root/wandb}"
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
    mkdir -p "${CHECKPOINT_BASE_DIR}" "${WANDB_DIR}" "${HF_LEROBOT_HOME}" "${OPENPI_DATA_HOME}"
fi

TRAIN_ARGS=(
    scripts/train.py
    "${TRAIN_CONFIG}"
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
    echo "===== [$(date '+%F %T')] start config=${TRAIN_CONFIG} mode=${RUN_MODE} exp=${EXP_NAME} ====="
    echo "dataset=${DATASET_DIR}"
    echo "norm_stats=${NORM_STATS_PATH} sha256=${norm_stats_sha256}"
    echo "local_checkpoint=${CHECKPOINT_BASE_DIR}"
    echo "persistent_checkpoint=${CHECKPOINT_UPLOAD_ROOT}"
    echo "steps=${NUM_TRAIN_STEPS} batch=${BATCH_SIZE} workers=${NUM_WORKERS} fsdp_devices=${FSDP_DEVICES}"
    echo "skill_action_loss_mask=${SKILL_ACTION_LOSS_MASK} (mask action[9:31] when target skill is active)"
    uv run "${TRAIN_ARGS[@]}"
fi

if [[ "${UPLOAD_CHECKPOINTS}" == "1" ]]; then
    sync_checkpoint
fi
