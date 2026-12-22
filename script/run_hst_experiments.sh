#!/usr/bin/env bash
# 启动三个数据集的 HST 实验（每张卡一个训练，并行）。
#
# 注意：共享机械盘上并行训练会打满随机读 IO、拖慢全部训练；数据在共享盘时
# 优先使用顺序队列 script/run_hst_sequential.sh。仅当数据已迁移到本地 SSD
# 等高速存储时再使用本脚本并行启动。
#
# 前置：
#   - core/resources/hst/{phoenix2014,phoenix2014-T,CSL-Daily} 已由
#     script/build_hst_resources.py 生成；
#   - 已确认描述数据的许可（见 docs/hst/source_manifest.md）。
#
# 用法：
#   bash script/run_hst_experiments.sh
#   WORK_ROOT=/path/to/work_dir GPUS="0 3 4" bash script/run_hst_experiments.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/core"

WORK_ROOT="${WORK_ROOT:-/sda/data/guozihang/work_dir}"
read -r -a GPU_ARR <<< "${GPUS:-0 3 4}"
PY="${PYTHON:-python}"

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb=128
# 历史行为默认关闭 cuDNN；如需开启可设置 OPENCSLR_CUDNN=1
export OPENCSLR_CUDNN="${OPENCSLR_CUDNN:-0}"

run() {
  local exp="$1" gpu="$2" work="$3"
  shift 3
  mkdir -p "$work"
  setsid env PYTHONPATH=. "$PY" main.py \
    --config configs/exp.yaml --exp "$exp" --phase train \
    --device "$gpu" --work-dir "$work" "$@" \
    > "$work/train.log" 2>&1 < /dev/null &
  echo "$exp -> gpu $gpu, pid $!, log $work/train.log"
}

run hst_phoenix2014  "${GPU_ARR[0]}" "$WORK_ROOT/hst_phoenix2014"
run hst_phoenix2014t "${GPU_ARR[1]}" "$WORK_ROOT/hst_phoenix2014t"
run hst_csldaily     "${GPU_ARR[2]}" "$WORK_ROOT/hst_csldaily" \
  --num-worker 32 --prefetch-factor 4 --eval-num-worker 8
