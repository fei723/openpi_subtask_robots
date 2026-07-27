#!/usr/bin/env bash
# 使用正式 train100 配置计算 norm stats；默认不解码视频。

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=training_sh/sharpa_env.sh
source "${SCRIPT_DIR}/sharpa_env.sh"
configure_sharpa_uv_environment "${REPO_DIR}"

cd "${REPO_DIR}"
echo "uv environment: ${UV_PROJECT_ENVIRONMENT}"
uv run scripts/compute_norm_stats.py \
    --config-name pi05_sharpa_single_arm_train100 \
    --num-workers "${SHARPA_NUM_WORKERS:-16}" \
    "$@"
