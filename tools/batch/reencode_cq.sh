#!/bin/bash
# 把已完成的 60fps 成品按新 CRF 重编码（纯 NVENC 转码，不重跑插帧）
# 用法: tools/batch/reencode_cq.sh <目录|单个文件> [crf] [gpu]
#   例: tools/batch/reencode_cq.sh "G:/data/诛仙_60fps/S3" 24 0
#       tools/batch/reencode_cq.sh "G:/data/聚宝仙盆之杂灵根才是真BOSS/xxx-10_60fps.mkv" 24 0
# 特性: 逐文件转码 → ffprobe 校验帧数与时长一致 → 原子替换；完成后留 .crfNN 标记，可重复执行续做
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
TARGET="${1:?用法: reencode_cq.sh <目录|文件> [crf] [gpu]}"
CRF="${2:-24}"
GPU="${3:-0}"
PRESET="${PRESET:-p5}"
export CUDA_VISIBLE_DEVICES="$GPU"
NAME="$(basename "$TARGET")"
LOG="${REENCODE_LOG:-$ROOT/work/reencode_${NAME}_cq${CRF}.log}"
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

probe() {  # $1=文件 → "帧数 时长"（空格分隔）
  ffprobe -v error -select_streams v:0 -count_packets \
    -show_entries stream=nb_read_packets -show_entries format=duration -of csv=p=0 "$1" 2>/dev/null \
    | tr '\n' ' ' | sed -e 's/^ *//' -e 's/ *$//'
}

same_media() {  # $1/$2 = "帧数 时长"；帧数必须一致，时长允许 0.1s 误差
  local f1="${1%% *}" d1="${1##* }" f2="${2%% *}" d2="${2##* }"
  [ -n "$f1" ] && [ "$f1" = "$f2" ] || return 1
  awk -v a="${d1:-0}" -v b="${d2:-0}" 'BEGIN{exit (a-b<0.1 && b-a<0.1) ? 0 : 1}' 2>/dev/null     || { [ "${d1:-0}" = "${d2:-0}" ] && return 0; return 1; }
  return 0
}

probe_color_flags() {  # $1=文件 → 透传源片色彩元数据（避免 NVENC 重编码丢 bt709 标记）
  local cs cp ct cr
  IFS=',' read -r cs cp ct cr < <(
    ffprobe -v error -select_streams v:0 \
      -show_entries stream=color_space,color_primaries,color_transfer,color_range \
      -of csv=p=0 "$1" 2>/dev/null | head -1
  )
  COLOR_FLAGS=()
  case "${cs:-}" in ""|unknown|unspecified|reserved) ;; *) COLOR_FLAGS+=(-colorspace "$cs") ;; esac
  case "${cp:-}" in ""|unknown|unspecified|reserved) ;; *) COLOR_FLAGS+=(-color_primaries "$cp") ;; esac
  case "${ct:-}" in ""|unknown|unspecified|reserved) ;; *) COLOR_FLAGS+=(-color_trc "$ct") ;; esac
  case "${cr:-}" in ""|unknown|unspecified|reserved) ;; *) COLOR_FLAGS+=(-color_range "$cr") ;; esac
}

one() {  # $1=文件
  local f="$1" ext="${1##*.}" base="${1%.*}" tmp before after sz0 rc manifest
  tmp="${base}.reenc.${ext}"
  manifest="$ROOT/work/done_cq${CRF}_$(basename "$(dirname "$f")").txt"
  mkdir -p "$(dirname "$manifest")" "$(dirname "$LOG")"
  if [ -f "${base}.crf${CRF}" ] || grep -Fxq "$(basename "$f")" "$manifest" 2>/dev/null; then
    say "跳过 $(basename "$f")（清单里已有）"
    return 0
  fi
  before="$(probe "$f")"
  probe_color_flags "$f"
  sz0="$(du -h "$f" | cut -f1)"
  say "转码 $(basename "$f")  ($sz0) → cq $CRF"
  rm -f "$tmp"
  # NVENC 不认 -crf（会被忽略→退回默认 2Mbps），必须用 -rc vbr -cq N -b:v 0
  # 仅映射主视频流 v:0，避免把附带封面图（mjpeg）送进 hevc_nvenc 报错
  ffmpeg -y -hide_banner -loglevel error -nostdin -i "$f" \
    -map 0:v:0 -map 0:a? -map 0:s? \
    -c:v hevc_nvenc -preset "$PRESET" -rc vbr -cq "$CRF" -b:v 0 -pix_fmt yuv420p \
    "${COLOR_FLAGS[@]}" \
    -c:a copy -c:s copy "$tmp" >>"$LOG" 2>&1
  rc=$?
  after="$(probe "$tmp")"
  if [ "$rc" -eq 0 ] && [ -s "$tmp" ] && [ -n "$after" ] && same_media "$before" "$after"; then
    mv -f "$tmp" "$f"
    printf '%s\n' "$(basename "$f")" >>"$manifest"
    rm -f "${base}.crf${CRF}"
    say "完成 $(basename "$f")：$sz0 → $(du -h "$f" | cut -f1)"
    return 0
  fi
  rm -f "$tmp"
  say "失败 $(basename "$f")：rc=$rc 校验[$before vs $after]，保留原文件"
  return 1
}

say "===== 开始重编码：$TARGET  cq=$CRF preset=$PRESET gpu=$GPU ====="
n=0; ok=0; fail=0
if [ -d "$TARGET" ]; then
  shopt -s nullglob
  for f in "$TARGET"/*.mkv "$TARGET"/*.mp4; do
    case "$f" in *.reenc.mkv|*.reenc.mp4) continue;; esac
    n=$((n + 1))
    if one "$f"; then ok=$((ok + 1)); else fail=$((fail + 1)); fi
  done
elif [ -f "$TARGET" ]; then
  n=1
  if one "$TARGET"; then ok=1; else fail=1; fi
else
  say "目标不存在：$TARGET"; exit 1
fi
say "===== 结束：共 $n 个，成功 $ok，失败 $fail ====="
