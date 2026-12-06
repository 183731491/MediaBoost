#!/bin/bash
# RIFE 补帧批处理（带看门狗 / 断点续跑 / 按温度等温）
#
# 两种执行方式：
#   tools/batch/run_vfi_batch.sh eps     # 默认：一集一条命令（run --input），看门狗只重启该集
#   tools/batch/run_vfi_batch.sh dir     # 一次性指定目录（run --input-dir），看门狗重启整个目录任务
#   tools/batch/run_vfi_batch.sh one S1-S2/013.mkv [输出路径]   # 单文件：只跑这一个，无 cooldown
#   tools/batch/run_vfi_batch.sh status  # 只看进度，不跑
#
# 后台启动：
#   nohup tools/batch/run_vfi_batch.sh eps > work/zhuxian_eps.out 2>&1 &
#
# 可调环境变量：
#   PARTS="S1-S2 S3"   只跑指定目录
#   SRCROOT=/ OUTROOT=/ WORKROOT=  可覆盖源目录、成品目录、段目录（换别的片子时用）
#   WATCHDOG_MIN=15    连续 N 分钟「段数不增 + part 文件不增长 + 输出目录无写入」→ 判定卡死
#   POLL=30            巡检间隔秒
#   MAX_RETRY=2        失败/卡死后额外重试次数
#   GPU_TEMP_MAX=50    eps 模式：等 GPU 降到该温度（°C）再开下一集；0 = 退回固定 COOLDOWN 秒
#   TEMP_POLL=20       温度轮询间隔秒
#   TEMP_PLATEAU_MIN=5 温度连续 N 分钟不再下降即视为到底 → 继续下一集
#   TEMP_WAIT_MAX=1800 等温最长时长（安全阀）
#   COOLDOWN=300       仅当 GPU_TEMP_MAX=0 或读不到温度时的固定散热秒
#   VFI_CRF=16         x265/nvenc 质量档（越小越清晰、越大越小体积；1080p 低码率源片可用 24）
#   VFI_PRESET=p5      nvenc 预设（p1 最快 … p7 最慢最小）
#   OUT_EXT=mp4        eps/one 成品容器：mp4 或 mkv（dir 模式固定 mp4）
#   EXTRA_ARGS=""      额外传给 mediaboost run 的参数，如 "--vfi-batch 2 --vfi-chunk 16"
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
export MSYS_NO_PATHCONV=1

PY="${PY:-$ROOT/.venv/Scripts/python.exe}"
[ -x "$PY" ] || PY="python"
: "${SRCROOT:=F:/data/诛仙}"
: "${OUTROOT:=G:/data/诛仙_60fps}"
: "${WORKROOT:=G:/data/诛仙_60fps_work}"
LOGDIR="${LOGDIR:-$ROOT/work}"
: "${PARTS:=S1-S2 S3}"
: "${WATCHDOG_MIN:=15}"
: "${POLL:=30}"
: "${MAX_RETRY:=2}"
: "${COOLDOWN:=300}"
: "${GPU_TEMP_MAX:=50}"   # 每集结束后等所有 GPU 降到此温度再开下一集（0=改为固定 COOLDOWN 秒）
: "${TEMP_POLL:=20}"      # 温度轮询间隔秒
: "${TEMP_PLATEAU_MIN:=5}"   # 温度连续 N 分钟不再下降即视为到底（桌面占用 GPU 时降不到目标）
: "${TEMP_WAIT_MAX:=1800}" # 等温最长时长（安全阀，超时后照常继续）
: "${OUT_EXT:=mp4}"   # eps/one 模式的成品容器后缀（mp4 或 mkv；dir 模式由 mediaboost 内部固定 mp4）
VID_EXTS=" mp4 mkv mov avi wmv flv ts m4v webm "
: "${VFI_CRF:=16}"
: "${VFI_PRESET:=p5}"
: "${WORKERS:=2}"
COMMON=(--task vfi --target-fps 60 --vfi-encoder hevc_nvenc --vfi-preset "$VFI_PRESET" --vfi-crf "$VFI_CRF" --workers "$WORKERS")
if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a _extra_arr <<< "$EXTRA_ARGS"
  COMMON+=("${_extra_arr[@]}")
fi
if [ -d "$SRCROOT/$PARTS" ]; then
  PART_LIST=("$PARTS")
else
  read -r -a PART_LIST <<< "$PARTS"
fi
MODE="${1:-eps}"

say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOGDIR/zhuxian_watchdog.log"; }

kill_job_tree() {  # $1=工作目录（只杀关联该工作目录的 mediaboost/ffmpeg 进程树，绝不误杀自身）
  local wdir="$1"
  "$PY" - "$wdir" "$$" <<'PYEOF' >/dev/null 2>&1
import os, re, subprocess, sys
from pathlib import Path

wdir_raw = sys.argv[1]
skip_pids = {os.getpid(), os.getppid()}
if len(sys.argv) > 2 and sys.argv[2].isdigit():
    skip_pids.add(int(sys.argv[2]))

# 匹配正/反斜杠两种写法的 workdir 路径（仅针对本次卡死任务，避免误伤其他任务或看门狗自身）
norm = str(Path(wdir_raw))
tokens = {t.lower() for t in (wdir_raw, norm, norm.replace("\\", "/"), norm.replace("/", "\\")) if t}

ps = subprocess.run(
    [
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_Process | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress",
    ],
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace",
).stdout.strip()
if not ps:
    sys.exit(0)
import json
try:
    procs = json.loads(ps)
except json.JSONDecodeError:
    sys.exit(0)
if isinstance(procs, dict):
    procs = [procs]

targets = []
for p in procs:
    pid = p.get("ProcessId")
    name = (p.get("Name") or "").lower()
    cmd = (p.get("CommandLine") or "").lower()
    if not isinstance(pid, int) or pid in skip_pids:
        continue
    if name in ("powershell.exe", "pwsh.exe", "bash.exe", "sh.exe"):
        continue
    if any(tok in cmd for tok in tokens) and re.search(r"mediaboost|ffmpeg", cmd):
        targets.append(pid)

for pid in targets:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
PYEOF
  sleep 3
}

seg_count() {  # $1=监控目录；统计已完成段文件数量（vfi: out_*.mp4 / sr: sp_*.mp4）
  find "$1" -type f \( -name "out_*.mp4" -o -name "sr_*.mp4" -o -name "sp_*.mp4" \) 2>/dev/null | wc -l
}

work_progress() {  # $1=工作目录；输出「part 文件总字节数」，用于识别合并/封装阶段仍在写入
  find "$1" -type f -name "part*.mp4" -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}'
}

outdir_fresh() {  # 输出目录在 WATCHDOG_MIN 内有写入（合并/封装阶段靠这个判断活着）
  [ -n "$(find "$1" -maxdepth 1 -mmin -"$WATCHDOG_MIN" 2>/dev/null | head -1)" ]
}

run_guarded() {  # $1=标签 $2=stdout 文件 $3=监控目录 $4=输出目录 $5...=命令
  local label="$1" out="$2" wdir="$3" odir="$4"
  shift 4
  local attempt=1 rc=1
  while [ "$attempt" -le $((MAX_RETRY + 1)) ]; do
    say "[$label] 启动（第 $attempt/$((MAX_RETRY + 1)) 次）"
    : > "$out"
    ( "$@" >>"$out" 2>&1; echo "__DONE__ rc=$?" >>"$out" ) &
    local launcher=$!
    local last_n last_change last_bytes
    last_n="$(seg_count "$wdir")"
    last_bytes="$(work_progress "$wdir")"
    last_change=$(date +%s)
    while ! grep -q "^__DONE__" "$out" 2>/dev/null; do
      sleep "$POLL"
      grep -q "^__DONE__" "$out" 2>/dev/null && break
      local now n
      now=$(date +%s)
      n="$(seg_count "$wdir")"
      if [ "$n" != "$last_n" ]; then
        last_n="$n"
        last_change=$now
        continue
      fi
      # 段数没变：合并/封装阶段会有输出文件写入，也算活着
      if outdir_fresh "$odir"; then
        last_change=$now
        continue
      fi
      # 段数不变但 part.mp4 还在长大（单段耗时长 / 合并分片）也算活着
      local bytes
      bytes="$(work_progress "$wdir")"
      if [ "$bytes" != "$last_bytes" ]; then
        last_bytes="$bytes"
        last_change=$now
        continue
      fi
      if [ $((now - last_change)) -ge $((WATCHDOG_MIN * 60)) ]; then
        say "[$label] 看门狗：${WATCHDOG_MIN} 分钟没有新段完成且输出无写入（段数=$n），判定卡死 → 杀进程重试"
        kill_job_tree "$wdir"
        echo "__DONE__ rc=killed" >>"$out"
        break
      fi
    done
    wait "$launcher" 2>/dev/null
    rc=$(grep -a "^__DONE__ rc=" "$out" | tail -1 | sed 's/^__DONE__ rc=//')
    [ "$rc" = "0" ] && return 0
    say "[$label] 本次退出码 $rc"
    if [ "$attempt" -lt $((MAX_RETRY + 1)) ]; then
      say "[$label] 60 秒后重试（已完成的段会保留）"
      sleep 60
    fi
    attempt=$((attempt + 1))
  done
  return 1
}

max_gpu_temp() {  # 所有 GPU 里最高的温度（°C），读不到则输出空
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null     | grep -E "^[0-9]+$" | sort -n | tail -1
}

wait_cool() {  # 等 GPU 降温：达到 GPU_TEMP_MAX 或温度进入平台（不再下降）即继续
  local target="$GPU_TEMP_MAX" poll="$TEMP_POLL" waited=0 t prev flat=0
  if [ "$target" -le 0 ]; then
    say "固定散热 ${COOLDOWN}s（GPU_TEMP_MAX=0）"
    sleep "$COOLDOWN"
    return
  fi
  sleep 15
  prev="$(max_gpu_temp)"
  say "等待降温：目标 ≤ ${target}°C，当前 ${prev:-?}°C（平台判定 ${TEMP_PLATEAU_MIN} 分钟）"
  while :; do
    sleep "$poll"
    waited=$((waited + poll))
    t="$(max_gpu_temp)"
    if [ -z "$t" ]; then
      say "读不到 GPU 温度，退回固定散热 ${COOLDOWN}s"
      sleep "$COOLDOWN"
      return
    fi
    if [ "$t" -le "$target" ]; then
      say "已降到 ${t}°C（等待 ${waited}s），开始下一集"
      return
    fi
    if [ "$waited" -ge "$TEMP_WAIT_MAX" ]; then
      say "等待 ${waited}s 仍未达标（当前 ${t}°C），按上限继续"
      return
    fi
    # 平台判定：温度不再下降（桌面占用导致降不到目标时，不要死等）
    if [ "$t" -ge "$prev" ]; then
      flat=$((flat + poll))
      if [ "$flat" -ge $((TEMP_PLATEAU_MIN * 60)) ]; then
        say "温度已进入平台（${t}°C 持续 ${flat}s 未下降，等待 ${waited}s），开始下一集"
        return
      fi
    else
      flat=0
    fi
    prev="$t"
  done
}

out_stem() {  # $1=源文件词干 → 成品词干：源名里的 "NN(.NN)fps" 改成 60fps；没有 fps 标记则加 _60fps
  if printf '%s' "$1" | grep -Eiq '(^|[^A-Za-z0-9])[0-9]+(\.[0-9]+)?fps([^A-Za-z0-9]|$)'; then
    printf '%s' "$1" | sed -E 's/([0-9]+(\.[0-9]+)?)[Ff][Pp][Ss]/60fps/'
  else
    printf '%s_60fps' "$1"
  fi
}

existing_output() {  # $1=输出目录 $2=源词干；成品存在则回显路径（mp4/mkv 都算，不重复跑）
  local cand stem_out
  stem_out="$(out_stem "$2")"
  for cand in "$1/${stem_out}.mkv" "$1/${stem_out}.mp4" "$1/${2}_60fps.mkv" "$1/${2}_60fps.mp4"; do
    [ -f "$cand" ] && { echo "$cand"; return 0; }
  done
  return 1
}

jobdir() {  # 与 mediaboost 内部 make_job_workdir 完全一致，保证能复用已有段
  local res
  res="$(PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c "
import sys
from pathlib import Path
from mediaboost.pipeline import make_job_workdir
print(make_job_workdir(Path(sys.argv[1]), Path(sys.argv[2])))
" "$WORKROOT" "$1")" || return 1
  [ -n "$res" ] || return 1
  printf '%s\n' "$res"
}

cleanup_finished() {  # dir 模式回收"已完成集"的段目录（成品存在且目录 10 分钟没人写）
  "$PY" - "$WORKROOT" "$OUTROOT" "$1" <<'PYEOF' 2>/dev/null
import json, re, shutil, sys, time
from pathlib import Path
work, outroot, part = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
outdir = outroot / part
freed = 0
fps_pat = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?fps(?![A-Za-z0-9])", flags=re.IGNORECASE)
for d in work.iterdir():
    if not d.is_dir():
        continue
    m = d / "vfi" / "shard0" / "manifest.json"
    if not m.exists():
        m = d / "vfi" / "manifest.json"
    if not m.exists():
        continue
    try:
        src = Path(json.loads(m.read_text(encoding="utf-8"))["src"])
    except Exception:
        continue
    if src.parent.name != part:
        continue
    stem_out = fps_pat.sub("60fps", src.stem, count=1) if fps_pat.search(src.stem) else f"{src.stem}_60fps"
    candidates = (f"{stem_out}.mkv", f"{stem_out}.mp4", f"{src.stem}_60fps.mkv", f"{src.stem}_60fps.mp4")
    if not any((outdir / name).exists() for name in candidates):
        continue
    if time.time() - d.stat().st_mtime < 600:
        continue
    freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    shutil.rmtree(d, ignore_errors=True)
if freed:
    print(f"[cleanup] 回收 {freed/2**30:.1f} GiB 已完成集的段目录", flush=True)
PYEOF
}

run_single() {  # $1 = 相对路径（S1-S2/013.mkv）或绝对路径；$2 = 可选：直接指定输出文件
  local rel="$1" dst_override="${2:-}" src part base stem safe dst wdir
  case "$rel" in
    /*|[A-Za-z]:*) src="$rel"; part="$(basename "$(dirname "$src")")" ;;
    *) src="$SRCROOT/$rel"; part="${rel%%/*}" ;;
  esac
  [ -f "$src" ] || { say "找不到文件：$src"; return 1; }
  mkdir -p "$OUTROOT/$part"
  base="$(basename "$src")"
  stem="${base%.*}"
  safe="${stem// /_}"
  if [ -n "$dst_override" ]; then
    dst="$dst_override"
    mkdir -p "$(dirname "$dst")"
    if [ -f "$dst" ]; then
      say "成品已存在，无需重跑：$dst"
      return 0
    fi
  else
    dst="$OUTROOT/$part/$(out_stem "$stem").${OUT_EXT}"
    if found="$(existing_output "$OUTROOT/$part" "$stem")"; then
      say "成品已存在，无需重跑：$found"
      return 0
    fi
  fi
  wdir="$(jobdir "$src")" || { say "无法计算工作目录（请检查 Python 环境 $PY）"; return 1; }
  say "单文件模式：$src（无 cooldown；看门狗 ${WATCHDOG_MIN} 分钟）"
  if run_guarded "one:$part/$stem" "$LOGDIR/ep_${part}_${safe}.out" "$wdir" "$OUTROOT/$part" \
    uv run --no-sync mediaboost run --input "$src" --out "$dst" "${COMMON[@]}" \
      --workdir "$wdir" --log-file "$LOGDIR/ep_${part}_${safe}.log"; then
    say "完成 → $(du -h "$dst" 2>/dev/null | cut -f1) $dst"
    rm -rf "$wdir"
  else
    say "失败，段保留在 $wdir（可直接重跑续上）"
    return 1
  fi
}

run_eps() {
  for part in "${PART_LIST[@]}"; do
    outdir="$OUTROOT/$part"
    mkdir -p "$outdir"
    for src in "$SRCROOT/$part"/*; do
      [ -f "$src" ] || continue
      local ext="${src##*.}"
      ext="${ext,,}"
      case "$VID_EXTS" in *" $ext "*) ;; *) continue ;; esac
      local base stem safe dst wdir
      base="$(basename "$src")"
      stem="${base%.*}"
      safe="${stem// /_}"
      dst="$outdir/$(out_stem "$stem").${OUT_EXT}"
      if found="$(existing_output "$outdir" "$stem")"; then
        say "跳过 $part/$stem（成品已存在：$(basename "$found")）"
        continue
      fi
      wdir="$(jobdir "$src")" || { say "无法计算工作目录：$src"; echo "$part/$base" >>"$LOGDIR/failures.txt"; continue; }
      if run_guarded "eps:$part/$stem" "$LOGDIR/ep_${part}_${safe}.out" "$wdir" "$outdir" \
        uv run --no-sync mediaboost run --input "$src" --out "$dst" "${COMMON[@]}" \
          --workdir "$wdir" --log-file "$LOGDIR/ep_${part}_${safe}.log"; then
        say "完成 $part/$stem → $(du -h "$dst" 2>/dev/null | cut -f1)"
        rm -rf "$wdir"
        wait_cool
      else
        say "失败 $part/$stem（段保留在 $wdir，可续跑）"
        echo "$part/$base" >>"$LOGDIR/failures.txt"
      fi
    done
    say "===== $part 全部处理完 ====="
  done
}

run_dir() {
  for part in "${PART_LIST[@]}"; do
    outdir="$OUTROOT/$part"
    mkdir -p "$outdir"
    if run_guarded "dir:$part" "$LOGDIR/batch_${part}.out" "$WORKROOT" "$outdir" \
      uv run --no-sync mediaboost run --input-dir "$SRCROOT/$part" --out-dir "$outdir" "${COMMON[@]}" \
        --cooldown 5 --workdir "$WORKROOT" --log-file "$LOGDIR/batch_${part}.log"; then
      say "===== $part 完成 ====="
      cleanup_finished "$part"
    else
      say "===== $part 连续失败 $((MAX_RETRY + 1)) 次，跳过 ====="
      echo "$part (dir)" >>"$LOGDIR/failures.txt"
    fi
  done
}

do_status() {
  echo "== 输出目录 =="
  for part in "${PART_LIST[@]}"; do
    local cnt
    cnt="$(find "$OUTROOT/$part" -maxdepth 1 -type f 2>/dev/null | wc -l)"
    printf "  %-6s %s 集, %s\n" "$part" "$cnt" "$(du -sh "$OUTROOT/$part" 2>/dev/null | cut -f1)"
  done
  echo "== 段文件 =="
  du -sh "$WORKROOT" 2>/dev/null | sed 's/^/  /'
  find "$WORKROOT" -maxdepth 1 -mindepth 1 -printf '%T@ %f\n' 2>/dev/null | sort -nr | head -3 | cut -d' ' -f2- | sed 's/^/  /'
  echo "== 运行中 =="
  if tasklist /FI "IMAGENAME eq mediaboost.exe" 2>/dev/null | grep -qi mediaboost; then
    tasklist /FI "IMAGENAME eq mediaboost.exe" 2>/dev/null | grep -i mediaboost | sed 's/^/  /'
  else
    echo "  (无 mediaboost 进程)"
  fi
  nvidia-smi --query-gpu=index,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader | sed 's/^/  GPU /'
  echo "== 失败清单 =="
  cat "$LOGDIR/failures.txt" 2>/dev/null | sed 's/^/  /' || echo "  (无)"
}

mkdir -p "$WORKROOT" "$LOGDIR"
case "$MODE" in
  status)
    do_status
    exit 0
    ;;
  eps)
    say "===== 单集模式启动 WATCHDOG_MIN=${WATCHDOG_MIN} POLL=${POLL} MAX_RETRY=${MAX_RETRY} GPU_TEMP_MAX=${GPU_TEMP_MAX} TEMP_POLL=${TEMP_POLL} TEMP_PLATEAU_MIN=${TEMP_PLATEAU_MIN} TEMP_WAIT_MAX=${TEMP_WAIT_MAX} COOLDOWN=${COOLDOWN} OUT_EXT=${OUT_EXT} ====="
    run_eps
    ;;
  one)
    if [ -z "${2:-}" ]; then
      echo "用法: $0 one <相对路径，例如 S1-S2/013.mkv>"
      exit 2
    fi
    say "===== 单文件模式启动 WATCHDOG_MIN=${WATCHDOG_MIN} POLL=${POLL} MAX_RETRY=${MAX_RETRY} OUT_EXT=${OUT_EXT} ====="
    run_single "$2" "${3:-}" || exit 1
    ;;
  dir)
    say "===== 目录模式启动 WATCHDOG_MIN=${WATCHDOG_MIN} POLL=${POLL} MAX_RETRY=${MAX_RETRY} ====="
    run_dir
    ;;
  *)
    echo "用法: $0 {eps|dir|status}  （eps=一集一条命令，dir=一次性指定目录）"
    exit 2
    ;;
esac
say "===== 结束 ====="
