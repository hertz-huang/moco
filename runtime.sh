#!/usr/bin/env bash
# Sourced by setup.sh and run.sh. All application writes stay in this checkout.
set -Eeuo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
inside() {
  local resolved
  resolved="$(realpath -m -- "$1")"
  case "$resolved" in "$PROJECT"/*) printf '%s\n' "$resolved";;
    *) echo "Refusing path outside checkout: $1" >&2; return 2;;
  esac
}
export PROJECT
HOME="$(inside "$PROJECT/.runtime/home")"
TMPDIR="$(inside "$PROJECT/.runtime/tmp")"
XDG_CACHE_HOME="$(inside "$PROJECT/.runtime/cache")"
XDG_CONFIG_HOME="$(inside "$PROJECT/.runtime/config")"
XDG_DATA_HOME="$(inside "$PROJECT/.runtime/share")"
PIP_CACHE_DIR="$(inside "$PROJECT/.runtime/pip")"
PIP_CONFIG_FILE=/dev/null
PIP_DISABLE_PIP_VERSION_CHECK=1
TORCH_HOME="$(inside "$PROJECT/.runtime/torch")"
CUDA_CACHE_PATH="$(inside "$PROJECT/.runtime/cuda")"
PYTHONPYCACHEPREFIX="$(inside "$PROJECT/.runtime/pycache")"
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER
PYTHON="$PROJECT/.venv/bin/python"
ENV_DIR="$(inside "$PROJECT/.venv")"
ROOT="$(inside "${ROOT:-$PROJECT/runs}")"
DATA_ROOT="$(inside "${DATA_ROOT:-$PROJECT/data}")"
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
prepare_runtime() {
  mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" \
    "$XDG_DATA_HOME" "$PIP_CACHE_DIR" "$TORCH_HOME" "$CUDA_CACHE_PATH"
}

export HOME TMPDIR XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME PIP_CACHE_DIR PIP_CONFIG_FILE PIP_DISABLE_PIP_VERSION_CHECK TORCH_HOME CUDA_CACHE_PATH PYTHONPYCACHEPREFIX PYTHONDONTWRITEBYTECODE PYTHONNOUSERSITE PYTHON ROOT DATA_ROOT CUBLAS_WORKSPACE_CONFIG PYTHONHASHSEED
