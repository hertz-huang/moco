#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
bootstrap="${PYTHON_BOOTSTRAP:-python3}"
"$bootstrap" -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10"'
prepare_runtime
if [[ ! -x "$PYTHON" ]]; then
  "$bootstrap" -m venv --copies "$ENV_DIR"
fi
"$PYTHON" -m pip --isolated install --cache-dir "$PIP_CACHE_DIR" \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  -r "$PROJECT/requirements.lock.txt"
"$PYTHON" -m pip check
"$PYTHON" -c 'import torch, torchvision, numpy, PIL; print("torch",torch.__version__,"torchvision",torchvision.__version__,"CUDA available",torch.cuda.is_available())'
