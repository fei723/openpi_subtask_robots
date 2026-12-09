#!/usr/bin/env bash
# Run: source ./env.sh
export UV_PROJECT_ENVIRONMENT="/mnt/workspace/zsh/uv-envs/openpi"
export UV_CACHE_DIR="/mnt/workspace/zsh/uv-cache"
export OPENPI_DATA_HOME="/mnt/workspace/zsh/runtime/openpi"
export GIT_LFS_SKIP_SMUDGE=1
export HF_HUB_DISABLE_XET=1
source "${UV_PROJECT_ENVIRONMENT}/bin/activate"
