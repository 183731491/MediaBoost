#!/bin/bash
# 一条命令跑一个源目录：CRF / vfi-batch / chunk / workers 全部按源片自动推导
#
# 用法:
#   tools/batch/run_batch.sh <源目录> [输出根目录] [日志标签]
# 例:
#   tools/batch/run_batch.sh "F:/data/诛仙/S1"
#   tools/batch/run_batch.sh "F:/data/光阴之外" "G:/data"
#
# 可覆盖（显式指定则优先于自动推导）:
#   VFI_CRF=30 EXTRA_ARGS="--vfi-batch 2" RATIO=1.2 GPU_TEMP_MAX=60 tools/batch/run_batch.sh ...
#   RATIO>1 表示输出码率比「源码率×帧率比」更高（更保守、更大）
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
SRCDIR="${1:?用法: run_batch.sh <源目录> [输出根目录] [日志标签]}"
PARTS="$(basename "$SRCDIR")"
SRCROOT="$(dirname "$SRCDIR")"
if [ -n "${2:-}" ]; then
  OUTROOT="$2"
elif [ -d "G:/data/$(basename "$SRCROOT")_60fps" ]; then
  OUTROOT="G:/data/$(basename "$SRCROOT")_60fps"   # 沿用已有约定，如 G:/data/诛仙_60fps
else
  OUTROOT="G:/data"
fi
TAG="${3:-$PARTS}"

OUT="$(uv run --no-sync python tools/batch/auto_profile.py "$SRCDIR" --emit ${RATIO:+--ratio "$RATIO"})" || exit 1
AUTO_CRF="$(printf '%s\n' "$OUT" | sed -n 's/^export VFI_CRF=//p')"
AUTO_ARGS="$(printf '%s\n' "$OUT" | sed -n 's/^export EXTRA_ARGS="\(.*\)"$/\1/p')"
AUTO_WORKERS="$(printf '%s\n' "$OUT" | sed -n 's/^export WORKERS=//p')"

CRF="${VFI_CRF:-$AUTO_CRF}"
ARGS="${EXTRA_ARGS:-$AUTO_ARGS}"
EFF_WORKERS="${WORKERS:-$AUTO_WORKERS}"
[ -n "${VFI_CRF:-}" ] && echo "[auto] 使用显式 VFI_CRF=$CRF（自动推荐 $AUTO_CRF）" || echo "[auto] 自动选择 VFI_CRF=$CRF"

CMD=(tools/batch/run_vfi_batch.sh eps)
echo "[auto] 源: $SRCDIR"
echo "[auto] 出: $OUTROOT/$PARTS"
echo "[auto] CRF=$CRF  EXTRA_ARGS=\"$ARGS\"  workers=$EFF_WORKERS  GPU_TEMP_MAX=${GPU_TEMP_MAX:-60}"

if [ "${DRY:-0}" = "1" ]; then
  echo "[dry-run] SRCROOT=$SRCROOT PARTS=\"$PARTS\" OUTROOT=$OUTROOT WORKROOT=${WORKROOT:-auto}"
  echo "[dry-run] ${CMD[*]}"
  exit 0
fi

if [ -z "${WORKROOT:-}" ]; then
  WORKROOT="$OUTROOT/${PARTS}_work"
  # 若已有同风格段目录（如 G:/data/诛仙_60fps_work）则复用，保证断点续跑能接上
  GUESSW="$(dirname "$OUTROOT")/$(basename "$OUTROOT")_work"
  [ -d "$GUESSW" ] && WORKROOT="$GUESSW"
fi
LOGDIR_EFF="${LOGDIR:-$ROOT/work}"
mkdir -p "$LOGDIR_EFF"
SRCROOT="$SRCROOT" PARTS="$PARTS" OUTROOT="$OUTROOT" WORKROOT="$WORKROOT" \
  LOGDIR="$LOGDIR_EFF" GPU_TEMP_MAX="${GPU_TEMP_MAX:-60}" OUT_EXT="${OUT_EXT:-mkv}" \
  WORKERS="$EFF_WORKERS" VFI_CRF="$CRF" EXTRA_ARGS="$ARGS" \
  nohup "${CMD[@]}" >>"$LOGDIR_EFF/${TAG}_batch.out" 2>&1 &
echo "[auto] 已后台启动，日志 $LOGDIR_EFF/${TAG}_batch.out（pid $!）"
