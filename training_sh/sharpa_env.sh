#!/usr/bin/env bash
# Sharpa 服务器/本机共用的 uv 环境保护。此文件只供其他脚本 source。

configure_sharpa_uv_environment() {
    if [[ "$#" -ne 1 ]]; then
        echo "configure_sharpa_uv_environment 需要仓库根目录参数。" >&2
        return 2
    fi

    local repo_dir
    local env_dir
    repo_dir="$(readlink -m -- "$1")"
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${HOME}/.local/share/openpi-venvs/openpi-sharpa-single-arm}"
    env_dir="$(readlink -m -- "${UV_PROJECT_ENVIRONMENT}")"

    case "${env_dir}/" in
        "${repo_dir}/"*)
            echo "拒绝使用同步工程内的 uv 环境：${env_dir}" >&2
            echo "请将 UV_PROJECT_ENVIRONMENT 设置为机器本地目录。" >&2
            return 2
            ;;
    esac
}
