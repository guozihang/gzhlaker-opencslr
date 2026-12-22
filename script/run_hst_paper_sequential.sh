#!/usr/bin/env bash
# 论文配方（masked BERT 文本特征）顺序队列：
# 等 PHOENIX-2014 的论文训练结束后，依次启动 PHOENIX-2014T、CSL-Daily。
#
# 当前 PHOENIX-2014 进程可通过 pgrep 检测，不会启动/停止它。
# 用法：
#   setsid nohup bash script/run_hst_paper_sequential.sh \
#     > /sda/data/guozihang/work_dir/hst_paper_sequential_queue.out 2>&1 < /dev/null &
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/core"

WORK_ROOT="${WORK_ROOT:-/sda/data/guozihang/work_dir}"
GPU="${GPU:-3}"
PY="${PYTHON:-/sda/home/guozihang/anaconda3/envs/gzh_vac_standard_2/bin/python}"
QUEUE_LOG="$WORK_ROOT/hst_paper_sequential_queue.log"

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export OPENCSLR_CUDNN="${OPENCSLR_CUDNN:-0}"

mkdir -p "$WORK_ROOT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$QUEUE_LOG"; }

wait_for_exp() {
  local e="$1"
  while ps -eo comm=,args= | awk -v e="$e" '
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
  local work="$WORK_ROOT/$exp"
  archive_partial "$work"
  log "开始 $exp (GPU $GPU)，日志 $work/train.log"
  env PYTHONPATH=. "$PY" main.py \
    --config configs/exp.yaml --exp "$exp" --phase train \
    --device "$GPU" --work-dir "$work" \
    > "$work/train.log" 2>&1 < /dev/null &
  local pid=$!
  log "$exp 主进程 PID $pid"
  wait "$pid"
  log "$exp 退出，code=$?"
}

log "论文顺序队列启动，等待 hst_paper_masked_phoenix2014"
wait_for_exp hst_paper_masked_phoenix2014
log "PHOENIX-2014 已结束，开始后续数据集"

run_exp hst_paper_masked_phoenix2014t
run_exp hst_paper_masked_csldaily

log "论文顺序队列全部结束"
