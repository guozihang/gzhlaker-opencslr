#!/usr/bin/env bash
# 顺序运行 HST 三个实验：等当前 PHOENIX-2014 训练结束后，再依次运行
# PHOENIX-2014T、CSL-Daily。
#
# 共享机械盘上三个数据集的 memmap 并行训练会把随机读 IO 打满，GPU 长时间
# 空转；顺序执行可显著降低 IO 争用。若数据位于本地 SSD，可改用
# run_hst_experiments.sh 并行启动。
#
# 用法：
#   setsid nohup bash script/run_hst_sequential.sh \
#     > /sda/data/guozihang/work_dir/hst_sequential_queue.out 2>&1 < /dev/null &
#
# 可用环境变量：
#   WORK_ROOT  工作目录根，默认 /sda/data/guozihang/work_dir
#   GPU        顺序训练使用的显卡，默认 0
#   PYTHON     解释器，默认 python
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/core"

WORK_ROOT="${WORK_ROOT:-/sda/data/guozihang/work_dir}"
GPU="${GPU:-0}"
# 默认使用训练环境；非交互 shell 里 `python` 可能指向 base 环境（Python 3.12），
# 与训练依赖不匹配。可用 PYTHON 覆盖。
PY="${PYTHON:-/sda/home/guozihang/anaconda3/envs/gzh_vac_standard_2/bin/python}"
QUEUE_LOG="$WORK_ROOT/hst_sequential_queue.log"

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb=128
# 历史行为默认关闭 cuDNN；如需开启可设置 OPENCSLR_CUDNN=1
export OPENCSLR_CUDNN="${OPENCSLR_CUDNN:-0}"

mkdir -p "$WORK_ROOT"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$QUEUE_LOG"
}

wait_for_exp() {
  local exp="$1"
  # 只匹配 Python 进程。启动训练的 bash 包装进程命令行里也含有
  # "main.py ... --exp ..."，且不会随训练结束退出，不能作为判断依据。
  while ps -eo comm=,args= | awk -v e="$exp" '
      $1 ~ /^python/ && index($0, "main.py") &&
      $0 ~ ("--exp " e "( |$)") { found = 1 }
      END { exit found ? 0 : 1 }'
  do
    sleep 60
  done
}

archive_partial() {
  local work="$1"
  if [ -d "$work" ] && [ -n "$(ls -A "$work" 2>/dev/null)" ]; then
    local bak="${work}.partial.$(date +%Y%m%d-%H%M%S)"
    log "归档旧的部分结果: $work -> $bak"
    mv "$work" "$bak"
  fi
  mkdir -p "$work"
}

run_exp() {
  local exp="$1"
  shift
  local work="$WORK_ROOT/$exp"
  archive_partial "$work"
  log "开始 $exp (GPU $GPU)，日志 $work/train.log"
  env PYTHONPATH=. "$PY" main.py \
    --config configs/exp.yaml --exp "$exp" --phase train \
    --device "$GPU" --work-dir "$work" "$@" \
    > "$work/train.log" 2>&1 < /dev/null &
  local pid=$!
  log "$exp 主进程 PID $pid"
  wait "$pid"
  local rc=$?
  log "$exp 退出，code=$rc"
}

log "顺序队列启动，等待 hst_phoenix2014 结束"
wait_for_exp hst_phoenix2014
log "hst_phoenix2014 已结束，开始后续实验"

run_exp hst_phoenix2014t
run_exp hst_csldaily --num-worker 32 --prefetch-factor 4 --eval-num-worker 8

log "顺序队列全部结束"
