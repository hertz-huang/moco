#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
dry=0
case "${1:-}" in
  --dry-run) dry=1; shift;;
  --smoke) export PRETRAIN_EPOCHS=2 LINEAR_EPOCHS=1; shift;;
  --help) echo 'Usage: bash run.sh [--dry-run|--smoke]'; exit 0;;
  '') ;;
  *) echo 'Usage: bash run.sh [--dry-run|--smoke]' >&2; exit 2;;
esac
[[ $# == 0 ]] || exit 2
name="${EXPERIMENT_NAME:-rsa_strong_portable_v1}"
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo 'Invalid EXPERIMENT_NAME' >&2; exit 2; }
datasets="${DATASETS:-cifar10 cifar100}"
warmups="${WARMUPS:-0}"
export GPU="${GPU:-0}" PORT="${PORT:-30010}" SEEDS="${SEEDS:-0}"
export AUGMENTATION=rsa-strong FIXED_BETA=0
export PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-200}" LINEAR_EPOCHS="${LINEAR_EPOCHS:-100}"
export RUN_DYNAMIC=0 RUN_BASELINE="${RUN_BASELINE:-1}" RUN_FIXED="${RUN_FIXED:-1}"
for ds in $datasets; do
  [[ "$ds" == cifar10 || "$ds" == cifar100 ]] || { echo 'Only CIFAR-10/100 supported by this entrypoint' >&2; exit 2; }
done
for warmup in $warmups; do
  [[ "$warmup" =~ ^[0-9]+$ ]] && (( warmup <= PRETRAIN_EPOCHS )) || { echo 'Invalid WARMUPS' >&2; exit 2; }
done
extra=()
if (( dry )); then extra+=(--dry-run); else prepare_runtime; fi
for ds in $datasets; do
  alpha=0.10; [[ "$ds" != cifar100 ]] || alpha=0.30
  for warmup in $warmups; do
    DATASETS="$ds" FIXED_ALPHAS="$alpha" FIXED_WARMUP="$warmup" \
      EXPERIMENT_NAME="${name}_warm${warmup}" bash "$PROJECT/runner.sh" "${extra[@]}"
  done
done
