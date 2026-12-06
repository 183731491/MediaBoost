#!/usr/bin/env python
"""按源片特征自动推荐插帧参数（CRF / batch / chunk / workers），代替手工试错。

用法:
    uv run --no-sync python tools/batch/auto_profile.py "F:/data/诛仙/S1"            # 只看推荐
    uv run --no-sync python tools/batch/auto_profile.py "F:/data/诛仙/S1" --ratio 1.0

原理:
  - CRF 不是按绝对码率选，而是按「源片每像素信息量」和「目标码率」定。
  - 目标码率 = 源码率 × (目标帧率/源帧率) × ratio，默认 ratio=1.0（与源同档次）。
  - 码率模型来自本项目实测（NVENC hevc p5，1080p60）:
        1080p  cq24 → 7.9 Mbps      1608p cq24 → 27.5 Mbps
        1608p  cq30 → 15.2 Mbps     1608p cq34 → 9.9 Mbps
    即 B(cq) ∝ 像素数 × 1.81^((24-cq)/6)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mediaboost.media import detect_nvidia_gpu_ids, parse_rate_str  # noqa: E402
from mediaboost.vfi import resolve_vfi_batch  # noqa: E402

B0 = 7.9e6  # 1080p60 在 cq24 下的实测码率（bps）
PX0 = 1920 * 1080  # 参考像素数
STEP_RATIO = 1.81  # 每 6 个 cq 档的码率倍数
TARGET_FPS = 60


def probe(path: Path) -> dict | None:
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,bit_rate",
                "-show_entries",
                "format=duration,bit_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None
    streams = d.get("streams") or []
    if not streams:
        return None
    v = streams[0]
    width = int(v.get("width") or 0)
    height = int(v.get("height") or 0)
    fps = parse_rate_str(v.get("avg_frame_rate")) or parse_rate_str(v.get("r_frame_rate"))
    fmt = d.get("format") or {}
    try:
        dur = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    if width <= 0 or height <= 0 or fps <= 0:
        return None
    try:
        br = float(v.get("bit_rate") or 0) or float(fmt.get("bit_rate") or 0)
    except (TypeError, ValueError):
        br = 0.0
    if br <= 0 and dur > 0:
        try:
            br = path.stat().st_size * 8.0 / dur
        except OSError:
            br = 0.0
    return {
        "w": width,
        "h": height,
        "fps": fps,
        "bitrate": br,
        "dur": dur,
    }


def predict_cq(target_bps: float, pixels: int) -> int:
    if pixels <= 0 or target_bps <= 0:
        return 24
    base = B0 * (pixels / PX0)
    cq = 24 - 6 * math.log(target_bps / base) / math.log(STEP_RATIO)
    return max(16, min(40, round(cq)))


def predict_bitrate(cq: int, pixels: int) -> float:
    return B0 * (pixels / PX0) * STEP_RATIO ** ((24 - cq) / 6)


def vfi_batch(pixels: int) -> tuple[int, int]:
    """返回 (batch, chunk)。复用 mediaboost.vfi.resolve_vfi_batch 的分档阈值。"""
    batch = resolve_vfi_batch(0, pixels, 1)
    chunk = 16 if batch <= 4 else 0
    return batch, chunk


def gpu_count() -> int:
    return max(1, len(detect_nvidia_gpu_ids()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按源片特征自动推荐插帧参数")
    ap.add_argument("src_dir", type=Path, help="源视频目录")
    ap.add_argument("--emit", action="store_true", help="输出可直接 eval 的 shell 环境变量")
    ap.add_argument("--ratio", type=float, default=1.0, help="目标码率倍率（默认 1.0）")
    ns = ap.parse_args(argv)
    src: Path = ns.src_dir
    emit: bool = ns.emit
    ratio: float = ns.ratio
    if ratio <= 0:
        print(f"非法 --ratio（必须 > 0）：{ratio}", file=sys.stderr)
        return 1
    if not src.is_dir():
        print(f"目录不存在：{src}", file=sys.stderr)
        return 1
    files = sorted(
        p for p in src.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".mov", ".ts"}
    )
    if not files:
        print(f"目录里没有视频：{src}")
        return 1

    rows = [x for x in (probe(p) for p in files) if x]
    if not rows:
        print("无法读取任何视频参数")
        return 1
    w, h = rows[0]["w"], rows[0]["h"]
    fps = rows[0]["fps"]
    pixels = w * h
    total_dur = sum(r["dur"] for r in rows)
    if total_dur > 0:
        src_bps = sum(r["bitrate"] * r["dur"] for r in rows) / total_dur
    else:
        br_rows = [r["bitrate"] for r in rows if r["bitrate"] > 0]
        src_bps = sum(br_rows) / len(br_rows) if br_rows else 0.0
    bpp = src_bps / (pixels * fps) if src_bps > 0 else 0.0

    fps_ratio = TARGET_FPS / fps
    target_bps = src_bps * fps_ratio * ratio
    cq = predict_cq(target_bps, pixels)
    est_bps = predict_bitrate(cq, pixels)
    batch, chunk = vfi_batch(pixels)
    workers = gpu_count()

    if emit:
        args_out = f"--vfi-batch {batch}" + (f" --vfi-chunk {chunk}" if chunk else "")
        print(f"export VFI_CRF={cq}")
        print(f'export EXTRA_ARGS="{args_out}"')
        print(f"export WORKERS={workers}")
        return 0

    print(f"源目录   : {src}")
    print(f"文件数   : {len(rows)}   总时长 {total_dur / 3600:.2f} 小时")
    print(f"规格     : {w}x{h} @{fps:g}fps  源码率 {src_bps / 1e6:.2f} Mbps  bpp={bpp:.4f}")
    print(f"目标码率 : {target_bps / 1e6:.2f} Mbps（源码率 × 帧率比 {fps_ratio:.2f} × ratio {ratio:g}）")
    print()
    print("推荐参数：")
    print(
        f"  VFI_CRF={cq}                 # 预估输出 {est_bps / 1e6:.2f} Mbps，约 {est_bps * total_dur / 8 / 2**30:.1f} GiB"
    )
    print(
        f'  EXTRA_ARGS="--vfi-batch {batch}"'
        + (f" --vfi-chunk {chunk}" if chunk else "")
        + f"   # {pixels / 1e6:.1f} Mpx"
    )
    print(f"  WORKERS={workers}                 # 检测到 {workers} 张 GPU")
    print()
    print("参考：不同 cq 的预估码率/体积")
    for c in (16, 20, 24, 26, 28, 30, 32, 34, 36):
        b = predict_bitrate(c, pixels)
        mark = " ←推荐" if c == cq else ""
        print(f"  cq{c:>2}  {b / 1e6:6.2f} Mbps   全片 {b * total_dur / 8 / 2**30:6.1f} GiB{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
