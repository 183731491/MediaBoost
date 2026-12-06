#!/bin/bash
# 等指定集数的成品落盘后，自动停掉批处理续跑（保证不留半集在跑）
# 用法: tools/batch/stop_after.sh 023 [S1-S2]   # 默认阶段 S1-S2，OUTROOT 可通过环境变量覆盖
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
EP="${1:?用法: stop_after.sh <集号如 023> [阶段 S1-S2|S3]}"
STAGE="${2:-S1-S2}"
: "${OUTROOT:=G:/data/诛仙_60fps}"
OUTDIR="${OUTROOT}/${STAGE}"
LOG="${LOGDIR:-$ROOT/work}/stop_after_${EP}.log"

find_finished() {
  shopt -s nullglob
  local f
  for f in "${OUTDIR}/${EP}_60fps.mkv" "${OUTDIR}/${EP}_60fps.mp4" \
           "${OUTDIR}/${EP}"*60fps.mkv "${OUTDIR}/${EP}"*60fps.mp4; do
    [ -f "$f" ] && { echo "$f"; return 0; }
  done
  return 1
}

echo "[$(date '+%F %H:%M:%S')] 守卫启动：等 ${OUTDIR}/${EP}*60fps.{mkv,mp4} 落盘后停止续跑" >> "$LOG"
while :; do
  if FOUND="$(find_finished)"; then
    echo "[$(date '+%F %H:%M:%S')] ${EP} 已完成（$(ls -lh "$FOUND" 2>/dev/null | awk '{print $5}') ${FOUND}），停止续跑" >> "$LOG"
    # 只杀批处理续跑脚本本身，不碰其它进程
    MSYS_NO_PATHCONV=1 powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'run_vfi_batch\.sh' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" >>"$LOG" 2>&1
    sleep 8
    # 收尾：万一还有本集的 mediaboost 残留进程（正常情况下已退出）
    MSYS_NO_PATHCONV=1 powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'mediaboost\.vfi|mediaboost\.upscale' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" >>"$LOG" 2>&1
    echo "[$(date '+%F %H:%M:%S')] 已停止（可随时用 tools/batch/run_vfi_batch.sh eps 继续）" >> "$LOG"
    exit 0
  fi
  sleep 3
done
