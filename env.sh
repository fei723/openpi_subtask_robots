#!/usr/bin/env bash
# Run: source ./env.sh
export UV_PROJECT_ENVIRONMENT="/mnt/workspace/shifei/uv-envs/openpi"
export UV_CACHE_DIR="/mnt/workspace/shifei/uv-cache"
export OPENPI_DATA_HOME="/mnt/workspace/shifei/runtime/openpi"
export UV_HTTP_TIMEOUT=600
export GIT_LFS_SKIP_SMUDGE=1
export HF_HUB_DISABLE_XET=1
if [ -f "${UV_PROJECT_ENVIRONMENT}/bin/activate" ]; then
    source "${UV_PROJECT_ENVIRONMENT}/bin/activate"
fi
