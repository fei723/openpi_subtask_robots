#!/usr/bin/env bash

# 在 GPU 机器上启动 Sharpa PI0.5 WebSocket Server。
#
# 直接启动（默认使用 dz 上带 skill 的 H=50、59999 step checkpoint）：
#   bash examples/sharpa/start_sharpa_server.sh
#
# 临时覆盖配置：
#   CHECKPOINT_DIR=/path/to/checkpoint PORT=8001 GPU_ID=1 \
#     bash examples/sharpa/start_sharpa_server.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

# 所有配置均可通过同名环境变量覆盖，避免为不同机器反复修改脚本。
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/dz/checkpoints/openpi/pi05_sharpa_single_arm/pi05_sharpa_single_arm_h50_skillv1_v1/59999}"
POLICY_CONFIG="${POLICY_CONFIG:-pi05_sharpa_single_arm}"
PORT="${PORT:-8000}"
GPU_ID="${GPU_ID:-0}"
XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
UV_BIN="${UV_BIN:-}"

if [[ -z "${UV_BIN}" ]]; then
    if command -v uv >/dev/null 2>&1; then
        UV_BIN="$(command -v uv)"
    elif [[ -x "${HOME}/.local/bin/uv" ]]; then
        UV_BIN="${HOME}/.local/bin/uv"
    else
        echo "错误：找不到 uv。请先安装 uv，或通过 UV_BIN 指定可执行文件。" >&2
        exit 1
    fi
fi

if [[ ! -d "${CHECKPOINT_DIR}/params" ]]; then
    echo "错误：checkpoint 缺少 params/：${CHECKPOINT_DIR}" >&2
    exit 1
fi

NORM_STATS="${CHECKPOINT_DIR}/assets/sharpa_single_arm/norm_stats.json"
if [[ ! -f "${NORM_STATS}" ]]; then
    echo "错误：checkpoint 缺少归一化参数：${NORM_STATS}" >&2
    exit 1
fi

if [[ ! "${PORT}" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
    echo "错误：PORT 必须是 1 到 65535 之间的整数，当前值为 ${PORT}。" >&2
    exit 1
fi

cd "${REPO_ROOT}"

echo "启动 Sharpa PI0.5 Server"
echo "  repo:       ${REPO_ROOT}"
echo "  checkpoint: ${CHECKPOINT_DIR}"
echo "  config:     ${POLICY_CONFIG}"
echo "  GPU:        ${GPU_ID}"
echo "  port:       ${PORT}"

exec env \
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
    XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE}" \
    "${UV_BIN}" run scripts/serve_policy.py \
    --port "${PORT}" \
    policy:checkpoint \
    --policy.config "${POLICY_CONFIG}" \
    --policy.dir "${CHECKPOINT_DIR}"
