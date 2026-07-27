#!/usr/bin/env bash
# 在机器本地目录初始化 Sharpa OpenPI uv 环境，不在同步工程中创建 .venv。

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=training_sh/sharpa_env.sh
source "${SCRIPT_DIR}/sharpa_env.sh"
configure_sharpa_uv_environment "${REPO_DIR}"

cd "${REPO_DIR}"
echo "uv environment: ${UV_PROJECT_ENVIRONMENT}"
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
