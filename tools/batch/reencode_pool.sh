#!/bin/bash
# 并行重编码：每个 GPU 同时跑 3 个 NVENC 会话（4090 单卡最多 3 路并发编码）
# 用法: PARALLEL=6 CQ=30 tools/batch/reencode_pool.sh <目录1> [目录2 ...]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
PARALLEL="${PARALLEL:-6}"
CQ="${CQ:-30}"
LOG="${REENCODE_LOG:-$ROOT/work/reencode_pool.log}"
mkdir -p "$(dirname "$LOG")"
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT
LOG_START=0
[ -f "$LOG" ] && LOG_START="$(wc -l <"$LOG")"
for d in "$@"; do
  shopt -s nullglob
  for f in "$d"/*.mkv "$d"/*.mp4; do
    case "$f" in *.reenc.mkv|*.reenc.mp4) continue;; esac
    [ -f "${f%.*}.crf${CQ}" ] && continue
    MAN="$ROOT/work/done_cq${CQ}_$(basename "$d").txt"
    grep -Fxq "$(basename "$f")" "$MAN" 2>/dev/null && continue
    echo "$f" >>"$LIST"
  done
done
TOTAL=$(wc -l <"$LIST")
say "===== 并行重编码开始：待转码 $TOTAL 个，并行 $PARALLEL 路，cq=$CQ ====="
[ "$TOTAL" -eq 0 ] && { say "没有待转码文件"; exit 0; }

NGPU="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -cE '^[0-9]+$' || true)"
[ "${NGPU:-0}" -lt 1 ] && NGPU=1
PIDS=()
for ((i = 0; i < PARALLEL; i++)); do
  GPU=$((i % NGPU))
  (
    awk -v i="$i" -v n="$PARALLEL" 'NR % n == i' "$LIST" | while IFS= read -r f; do
      [ -z "$f" ] && continue
      REENCODE_LOG="$LOG" "$ROOT/tools/batch/reencode_cq.sh" "$f" "$CQ" "$GPU"
    done
  ) &
  PIDS+=($!)
  sleep 2
done
say "已启动 $PARALLEL 个 worker（分布到 $NGPU 张 GPU）"
for p in "${PIDS[@]}"; do wait "$p"; done
RUN_LOG="$(tail -n +"$((LOG_START + 1))" "$LOG" 2>/dev/null || true)"
DONE="$(printf '%s\n' "$RUN_LOG" | grep -c "完成 .*：.* → " || true)"
FAIL="$(printf '%s\n' "$RUN_LOG" | grep -c "失败 .*：rc=" || true)"
say "===== 并行重编码结束：完成 $DONE，失败 $FAIL ====="
