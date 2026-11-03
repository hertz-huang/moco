#!/usr/bin/env bash
# Core runner. Use bash run.sh; configuration and provenance are documented in README.md.
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"

# ===== 1. 路径、设备与实验名称 =====
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}" # 项目根目录，默认是本脚本所在目录
PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}" # 训练使用的 Python；默认 conda moco 环境
DATA_ROOT="${DATA_ROOT:-$PROJECT/data}" # 数据集根目录
ROOT="${ROOT:-$PROJECT/runs}" # 所有新实验结果的根目录
EXPERIMENT_NAME="${EXPERIMENT_NAME:-moco_comparison}" # 新重复实验可换名称
GPU="${GPU:-0}"
PORT="${PORT:-29610}"              # 评估使用 PORT+1；实验串行执行
LOG_TIMEZONE="Australia/Melbourne" # 日志文件名时间戳的时区

# ===== 2. 数据集、随机种子与方法开关 =====
DATASETS="${DATASETS:-cifar10 cifar100}" # 用空格分隔
# 切换四个数据集只需修改 DATASETS；对应配置统一从下面各表读取。
# STL-10：10万无标签图片预训练，5000有标签训练图及8000测试图用于线性评估。
declare -A NUM_CLASSES=([cifar10]=10 [cifar100]=100 [stl10]=10 [tiny_imagenet]=200)
declare -A PRETRAIN_DATA=(
  [cifar10]="$DATA_ROOT/cifar10_imagefolder"
  [cifar100]="$DATA_ROOT/cifar100_imagefolder"
  [stl10]="$DATA_ROOT/stl10_imagefolder"
  [tiny_imagenet]="$DATA_ROOT/tiny_imagenet_imagefolder"
)
declare -A LINEAR_DATA=(
  [cifar10]="$DATA_ROOT/cifar10_imagefolder"
  [cifar100]="$DATA_ROOT/cifar100_imagefolder"
  [stl10]="$DATA_ROOT/stl10_labeled_imagefolder"
  [tiny_imagenet]="$DATA_ROOT/tiny_imagenet_imagefolder"
)
declare -A IMAGE_SIZE=([cifar10]=32 [cifar100]=32 [stl10]=96 [tiny_imagenet]=64)
declare -A VAL_RESIZE_SIZE=([cifar10]=32 [cifar100]=32 [stl10]=96 [tiny_imagenet]=64)
# CIFAR 共用现有归一化；STL/Tiny 暂采用 ImageNet 归一化，并非数据集统计值。
# 每个数据集的预训练、线性训练、验证共用该数据集的 mean/std。
declare -A NORM_MEAN=(
  [cifar10]="0.4914 0.4822 0.4465" [cifar100]="0.4914 0.4822 0.4465"
  [stl10]="0.485 0.456 0.406" [tiny_imagenet]="0.485 0.456 0.406"
)
declare -A NORM_STD=(
  [cifar10]="0.2023 0.1994 0.2010" [cifar100]="0.2023 0.1994 0.2010"
  [stl10]="0.229 0.224 0.225" [tiny_imagenet]="0.229 0.224 0.225"
)
# cifar=3x3 stride1 无maxpool；standard=模型原始输入层。两个阶段始终一致。
declare -A STEM=([cifar10]=cifar [cifar100]=cifar [stl10]=cifar [tiny_imagenet]=cifar)
SEEDS="${SEEDS:-0}"                    # 当前只跑 seed 0
RUN_BASELINE="${RUN_BASELINE:-1}"       # 1=运行，0=关闭；原始 InfoNCE
RUN_DYNAMIC="${RUN_DYNAMIC:-1}"         # 动态矩阵修正 InfoNCE
RUN_FIXED="${RUN_FIXED:-1}"             # 固定矩阵枚举修正 InfoNCE
FIXED_ALPHAS="${FIXED_ALPHAS:-0.95 0.90 0.85 0.80 0.75 0.70}" # 正翻负概率
FIXED_BETA="${FIXED_BETA:-0.01}"         # 负翻正概率
# 矩阵统一为 [[1-beta, beta], [alpha, 1-alpha]]。

# ===== 3. 公共模型、数据加载及增强开关 =====
BACKBONE="${BACKBONE:-resnet18}" # 编码器模型；当前采用 CIFAR 风格 stem
BATCH_SIZE="${BATCH_SIZE:-256}" # 预训练和评估共用的全局 batch size
WORKERS="${WORKERS:-4}" # 数据加载 worker 数量
PRINT_FREQ="${PRINT_FREQ:-10}"           # 每多少 batch 打印日志
CLEAN_INTERMEDIATE_CHECKPOINTS="${CLEAN_INTERMEDIATE_CHECKPOINTS:-1}" # 1=新预训练成功后只留最终权重
# 训练过程中仍保留每轮checkpoint；此清理不降低单组训练期间的峰值占用。
# 训练报错不清理；跳过的历史实验和复用来源不清理；设为0保留所有权重。
AUG_PLUS="${AUG_PLUS:-1}"               # 使用当前 main_moco.py 的增强
AUGMENTATION="${AUGMENTATION:-legacy}"   # legacy / weak / rsa-strong
MLP="${MLP:-0}"                        # 沿用现有实验，不启用 MLP
COSINE="${COSINE:-1}"                  # 预训练使用 cosine 学习率
SGD_MOMENTUM="${SGD_MOMENTUM:-0.9}" # 预训练和评估的 SGD 动量
# 裁剪、归一化等细节仍由 Python 训练入口定义。

# ===== 4. 预训练与 MoCo 参数 =====
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-200}" # 预训练轮数；最终 checkpoint 的编号为轮数减一
PRETRAIN_LR="${PRETRAIN_LR:-0.1}" # 预训练初始学习率
PRETRAIN_WD="${PRETRAIN_WD:-5e-4}" # 预训练权重衰减
MOCO_DIM="${MOCO_DIM:-128}" # 投影后的特征维数
MOCO_K="${MOCO_K:-4096}"               # 必须能被全局 batch size 整除
MOCO_M="${MOCO_M:-0.99}" # key encoder 的动量更新系数
MOCO_T="${MOCO_T:-0.2}" # InfoNCE softmax 温度

# ===== 5. 转移矩阵修正参数 =====
TM_WARMUP="${TM_WARMUP:-30}"             # 动态模式先训练原始 InfoNCE
TM_THRESHOLD="${TM_THRESHOLD:-0.5}"      # 相似度阈值
TM_EMA="${TM_EMA:-0.9}"                  # 动态矩阵 EMA
FIXED_WARMUP="${FIXED_WARMUP:-0}"         # 固定矩阵从 epoch 0 使用

# ===== 6. 线性评估参数 =====
LINEAR_EPOCHS="${LINEAR_EPOCHS:-100}" # 冻结编码器后训练线性分类器的轮数
LINEAR_LR="${LINEAR_LR:-30}" # 线性分类器初始学习率
LINEAR_WD="${LINEAR_WD:-0}" # 线性分类器权重衰减
# 使用预训练最后一个 epoch 的 checkpoint，冻结 backbone，只训练 fc。
# ===== 以下是执行逻辑，通常无需修改 =====

DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
[[ $# -eq 0 ]] || { echo 'Usage: runner.sh [--dry-run]' >&2; exit 2; }
[[ "$PRETRAIN_EPOCHS" =~ ^[1-9][0-9]*$ && "$LINEAR_EPOCHS" =~ ^[1-9][0-9]*$ ]] || exit 2
ROOT="$(realpath -m "$ROOT")"
read -r -a selected_datasets <<< "$DATASETS"
read -r -a selected_seeds <<< "$SEEDS"
read -r -a fixed_alphas <<< "$FIXED_ALPHAS"
cases=()
[[ "$RUN_BASELINE" != 1 ]] || cases+=(baseline)
[[ "$RUN_DYNAMIC" != 1 ]] || cases+=(dynamic)
[[ "$RUN_FIXED" != 1 ]] || cases+=("${fixed_alphas[@]}")
(( ${#cases[@]} > 0 )) || { echo '请至少开启一种实验方法' >&2; exit 2; }
beta_tag="${FIXED_BETA//./p}"
# 参数参与目录名，修改参数后不会误用另一配置的 checkpoint。
# 摘要覆盖模型、损失及数据配置，避免改配置后误复用旧 checkpoint。
read -r CONFIG_HASH _ < <(
  declare -p BACKBONE PRETRAIN_EPOCHS LINEAR_EPOCHS BATCH_SIZE PRETRAIN_LR PRETRAIN_WD SGD_MOMENTUM MOCO_DIM MOCO_K MOCO_M MOCO_T AUG_PLUS MLP COSINE TM_WARMUP FIXED_WARMUP TM_THRESHOLD TM_EMA FIXED_BETA LINEAR_LR LINEAR_WD NUM_CLASSES PRETRAIN_DATA LINEAR_DATA IMAGE_SIZE VAL_RESIZE_SIZE NORM_MEAN NORM_STD STEM | sha256sum
)
EXP_TAG="${EXPERIMENT_NAME}_${BACKBONE}_pre${PRETRAIN_EPOCHS}_lin${LINEAR_EPOCHS}_bs${BATCH_SIZE}_cfg${CONFIG_HASH:0:12}"
case "$AUGMENTATION" in legacy|weak|rsa-strong) ;; *) echo 'Invalid AUGMENTATION' >&2; exit 2;; esac
if [[ "$AUGMENTATION" != legacy ]]; then
  read -r CONFIG_HASH _ < <(printf '%s\n' "$CONFIG_HASH" "$AUGMENTATION" | sha256sum)
  EXP_TAG="${EXPERIMENT_NAME}_${BACKBONE}_pre${PRETRAIN_EPOCHS}_lin${LINEAR_EPOCHS}_bs${BATCH_SIZE}_cfg${CONFIG_HASH:0:12}"
fi
augmentation_args=(--augmentation "$AUGMENTATION")
[[ "$AUG_PLUS" != 1 ]] || augmentation_args+=(--aug-plus)
[[ "$MLP" != 1 ]] || augmentation_args+=(--mlp)
[[ "$COSINE" != 1 ]] || augmentation_args+=(--cos)
for seed in "${selected_seeds[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
done
for dataset in "${selected_datasets[@]}"; do
  [[ -n "${NUM_CLASSES[$dataset]+configured}" ]] || { echo "Unsupported dataset: $dataset" >&2; exit 2; }
done
TOTAL=$((${#selected_datasets[@]} * ${#cases[@]} * ${#selected_seeds[@]}))
printf -v CKPT '%04d' "$((PRETRAIN_EPOCHS - 1))"
echo "数据集: $DATASETS | seed: $SEEDS | 共 $TOTAL 组"
echo "预训练: $PRETRAIN_EPOCHS epoch | 线性评估: $LINEAR_EPOCHS epoch"
echo "固定 alpha: $FIXED_ALPHAS | beta: $FIXED_BETA | 动态 warmup: $TM_WARMUP"
echo "保存根目录: $ROOT"

cleanup_pretrain_checkpoints() {
  local directory="$1" final_checkpoint="$2" path
  [[ "$CLEAN_INTERMEDIATE_CHECKPOINTS" == 1 ]] || return 0
  [[ -s "$final_checkpoint" ]] || { echo "拒绝清理：缺少最终权重 $final_checkpoint" >&2; return 1; }
  # 只处理本组直接目录中的编号预训练权重，不递归、不动linear_eval或来源目录。
  for path in "$directory"/checkpoint_*.pth.tar; do
    [[ -f "$path" && ! -L "$path" && "$path" != "$final_checkpoint" ]] || continue
    [[ "${path##*/}" =~ ^checkpoint_[0-9]{4,}\.pth\.tar$ ]] || continue
    rm -- "$path"
  done
}

run_command() {
  local directory="$1" logfile="$2"
  shift 2
  if (( DRY_RUN )); then
    printf 'log=%q\n' "$directory/$logfile"
    printf 'cwd=%q CUDA_VISIBLE_DEVICES=%q ' "$directory" "$GPU"
    printf '%q ' "$@"
    printf '\n'
  else
    (
      cd "$directory"
      stage_started=$SECONDS
      {
        printf 'STAGE_START %s\n' "$(TZ="$LOG_TIMEZONE" date --iso-8601=seconds)"
        printf 'COMMAND '; printf '%q ' "$@"; printf '\n'
        CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 "$@"
        printf 'STAGE_END %s\n' "$(TZ="$LOG_TIMEZONE" date --iso-8601=seconds)"
        printf 'STAGE_SECONDS %s\n' "$((SECONDS - stage_started))"
      } 2>&1 | tee "$logfile"
    )
  fi
}

if (( ! DRY_RUN )); then
  prepare_runtime
  [[ -x "$PYTHON" ]] || { echo "Python unavailable: $PYTHON" >&2; exit 1; }
  for dataset in "${selected_datasets[@]}"; do
    [[ -d "${PRETRAIN_DATA[$dataset]}/train" ]] || { echo "Missing pretraining data: ${PRETRAIN_DATA[$dataset]}/train" >&2; exit 1; }
    for split in train val; do
      [[ -d "${LINEAR_DATA[$dataset]}/$split" ]] || { echo "Missing evaluation data: ${LINEAR_DATA[$dataset]}/$split" >&2; exit 1; }
    done
  done
  "$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
  mkdir -p "$ROOT"
fi

count=0
for dataset in "${selected_datasets[@]}"; do
  dataset_root="$ROOT/$dataset/$EXP_TAG"
  classes="${NUM_CLASSES[$dataset]}"
  pretrain_data="${PRETRAIN_DATA[$dataset]}"
  linear_data="${LINEAR_DATA[$dataset]}"
  image_size="${IMAGE_SIZE[$dataset]}"
  val_resize_size="${VAL_RESIZE_SIZE[$dataset]}"
  stem="${STEM[$dataset]}"
  read -r -a norm_mean <<< "${NORM_MEAN[$dataset]}"
  read -r -a norm_std <<< "${NORM_STD[$dataset]}"
  input_args=(--image-size "$image_size" --norm-mean "${norm_mean[@]}" --norm-std "${norm_std[@]}" --stem "$stem")
  echo "[$dataset] pretrain=$pretrain_data | linear=$linear_data | size=$image_size | stem=$stem"
  for alpha_percent in "${cases[@]}"; do
    alpha=NA
    beta=NA
    warmup=0
    tm_args=()
    case "$alpha_percent" in
      baseline) method=baseline ;;
      dynamic)
        method=dynamic_tm
        warmup="$TM_WARMUP"
        tm_args=(--tm-enable --tm-infonce --tm-warmup-epochs "$warmup" --tm-sim-threshold "$TM_THRESHOLD" --tm-ema "$TM_EMA")
        ;;
      *)
        method="alpha${alpha_percent//./p}_beta${beta_tag}"
        alpha="$alpha_percent"
        beta="$FIXED_BETA"
        warmup="$FIXED_WARMUP"
        tm_args=(--tm-enable --tm-infonce --tm-warmup-epochs "$warmup" --tm-fixed-alpha "$alpha" --tm-fixed-beta "$beta")
        ;;
    esac
    for seed in "${selected_seeds[@]}"; do
      count=$((count + 1))
      dir="$dataset_root/${method}_seed${seed}"
      checkpoint="$dir/checkpoint_${CKPT}.pth.tar"
      log_prefix="${dataset}_${method}_seed${seed}_${BACKBONE}_bs${BATCH_SIZE}"
      echo "[$count/$TOTAL] $dataset method=$method alpha=$alpha beta=$beta seed=$seed"
      if (( ! DRY_RUN )); then
        mkdir -p "$dir/source/moco"
        if [[ ! -f "$dir/source/main_moco.py" ]]; then
          cp "${BASH_SOURCE[0]}" "$dir/source/experiment_script.sh"
          cp "$PROJECT/main_moco.py" "$PROJECT/main_lincls.py" "$dir/source/"
          cp "$PROJECT/scripts/write_experiment_readme.py" "$dir/source/"
          cp "$PROJECT"/moco/*.py "$dir/source/moco/"
          {
            declare -p NUM_CLASSES PRETRAIN_DATA LINEAR_DATA IMAGE_SIZE VAL_RESIZE_SIZE NORM_MEAN NORM_STD STEM PROJECT PYTHON GPU DATASETS SEEDS RUN_BASELINE RUN_DYNAMIC RUN_FIXED FIXED_ALPHAS FIXED_BETA BACKBONE PRETRAIN_EPOCHS LINEAR_EPOCHS BATCH_SIZE WORKERS PRETRAIN_LR PRETRAIN_WD LINEAR_LR LINEAR_WD SGD_MOMENTUM MOCO_DIM MOCO_K MOCO_M MOCO_T AUG_PLUS MLP COSINE TM_WARMUP FIXED_WARMUP TM_THRESHOLD TM_EMA PRINT_FREQ PORT DATA_ROOT ROOT EXPERIMENT_NAME LOG_TIMEZONE
            printf 'dataset=%s\nmethod=%s\nalpha=%s\nbeta=%s\nseed=%s\nwarmup=%s\n' "$dataset" "$method" "$alpha" "$beta" "$seed" "$warmup"
          } > "$dir/config.txt"
          printf 'AUGMENTATION=%s\n' "$AUGMENTATION" >> "$dir/config.txt"
        fi
      fi
      source_dir="$dir/source"
      (( ! DRY_RUN )) || source_dir="$PROJECT"
      if (( DRY_RUN )) || [[ ! -s "$checkpoint" ]]; then
        timestamp="$(TZ="$LOG_TIMEZONE" date +%Y%m%d_%H%M%S_%N)"
        pretrain_log="${log_prefix}_pretrain_ep${PRETRAIN_EPOCHS}_lr${PRETRAIN_LR}_wd${PRETRAIN_WD}_k${MOCO_K}_t${MOCO_T}_warm${warmup}_${timestamp}.log"
        run_command "$dir" "$pretrain_log" "$PYTHON" "$source_dir/main_moco.py" \
          -a "$BACKBONE" "${augmentation_args[@]}" --seed "$seed" \
          --epochs "$PRETRAIN_EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS" \
          --lr "$PRETRAIN_LR" --wd "$PRETRAIN_WD" --momentum "$SGD_MOMENTUM" \
          --moco-dim "$MOCO_DIM" --moco-k "$MOCO_K" --moco-m "$MOCO_M" --moco-t "$MOCO_T" \
          --print-freq "$PRINT_FREQ" \
          "${input_args[@]}" "${tm_args[@]}" --output-dir "$dir" \
          --dist-url "tcp://127.0.0.1:$PORT" --multiprocessing-distributed --world-size 1 --rank 0 "$pretrain_data"
        if (( ! DRY_RUN )); then
          ln -sfn "$pretrain_log" "$dir/pretrain.log"
          cleanup_pretrain_checkpoints "$dir" "$checkpoint"
        fi
      fi
      if (( ! DRY_RUN )); then
        [[ -s "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
      fi
      if (( DRY_RUN )) || [[ ! -f "$dir/eval_complete.flag" ]]; then
        timestamp="$(TZ="$LOG_TIMEZONE" date +%Y%m%d_%H%M%S_%N)"
        linear_log="${log_prefix}_linear_eval_ep${LINEAR_EPOCHS}_lr${LINEAR_LR}_wd${LINEAR_WD}_${timestamp}.log"
        run_command "$dir" "$linear_log" "$PYTHON" "$source_dir/main_lincls.py" \
          -a "$BACKBONE" --num-classes "$classes" --seed "$seed" \
          --epochs "$LINEAR_EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS" \
          "${input_args[@]}" --val-resize-size "$val_resize_size" \
          --lr "$LINEAR_LR" --wd "$LINEAR_WD" --momentum "$SGD_MOMENTUM" --print-freq "$PRINT_FREQ" --pretrained "$checkpoint" --output-dir "$dir/linear_eval" \
          --dist-url "tcp://127.0.0.1:$((PORT + 1))" --multiprocessing-distributed --world-size 1 --rank 0 "$linear_data"
        if (( ! DRY_RUN )); then
          ln -sfn "$linear_log" "$dir/linear_eval.log"
          touch "$dir/eval_complete.flag"
        fi
      fi
      if (( ! DRY_RUN )); then
        "$PYTHON" "$PROJECT/scripts/write_experiment_readme.py" "$dir"
      fi
    done
  done
done
if (( ! DRY_RUN )); then
  "$PYTHON" - "$ROOT" "$EXP_TAG" "${cases[*]}" "${selected_seeds[*]}" "$FIXED_BETA" "${selected_datasets[@]}" <<'PY'
import csv
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
groups = {}
methods = []
for case in sys.argv[3].split():
    if case == 'baseline':
        methods.append(('baseline', 'NA', 'NA'))
    elif case == 'dynamic':
        methods.append(('dynamic_tm', 'dynamic', 'dynamic'))
    else:
        methods.append((f"alpha{case.replace('.', 'p')}_beta{sys.argv[5].replace('.', 'p')}", float(case), float(sys.argv[5])))
seeds = [int(seed) for seed in sys.argv[4].split()]
for dataset in sys.argv[6:]:
    for method, alpha, beta in methods:
        for seed in seeds:
            log = root / dataset / sys.argv[2] / f'{method}_seed{seed}' / 'linear_eval.log'
            matches = re.findall(r'\* Acc@1\s+([\d.]+)\s+Acc@5\s+([\d.]+)', log.read_text())
            if not matches:
                raise RuntimeError(f'No evaluation accuracy: {log}')
            acc1, acc5 = map(float, matches[-1])
            rows.append((dataset, method, alpha, beta, seed, acc1, acc5))
            groups.setdefault((dataset, method, alpha, beta), []).append(acc1)
for dataset in sys.argv[6:]:
    output = root / dataset / sys.argv[2]
    with (output / 'results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('dataset', 'method', 'alpha', 'beta', 'seed', 'final_acc1', 'final_acc5'))
        writer.writerows(row for row in rows if row[0] == dataset)
    with (output / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('dataset', 'method', 'alpha', 'beta', 'seeds', 'acc1_mean', 'acc1_sample_std'))
        for (name, method, alpha, beta), values in groups.items():
            if name == dataset:
                std = statistics.stdev(values) if len(values) > 1 else 'NA'
                writer.writerow((dataset, method, alpha, beta, len(values), statistics.mean(values), std))
PY
fi
echo "Completed $count configurations. Results: $ROOT"
