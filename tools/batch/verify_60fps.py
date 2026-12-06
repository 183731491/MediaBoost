"""Verify a 60fps VFI output against its source (fps / frames / duration / audio / PTS continuity)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mediaboost.media import parse_rate_str  # noqa: E402

GAP_MS_LIMIT = 25  # mkv 时间戳是毫秒精度，1/60=16.7ms 会抖成 16/17ms；>=25ms 才算真丢帧
# 时长容差：容器（mp4→mkv）与音轨长度差异通常在 1s 内，取绝对/相对两者较大值
DUR_TOL_ABS = 1.5
DUR_TOL_REL = 0.002


def probe(path: Path) -> dict:
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,channels",
            "-show_entries",
            "format=duration,size,format_name",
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
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"ffprobe 探测失败: {path}")
    d = json.loads(r.stdout)
    streams = d.get("streams") or []
    vs = [s for s in streams if s.get("codec_type") == "video" and (s.get("width") or 0) > 300]
    if not vs:
        vs = [s for s in streams if s.get("codec_type") == "video"]
    if not vs:
        raise RuntimeError(f"未找到视频流: {path}")
    aus = [(s.get("codec_name"), s.get("channels")) for s in streams if s.get("codec_type") == "audio"]
    v = vs[0]
    fmt = d.get("format") or {}
    dur = float(fmt.get("duration") or 0.0)
    fps_str = str(v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1")
    fps = parse_rate_str(v.get("avg_frame_rate")) or parse_rate_str(v.get("r_frame_rate"))
    if fps <= 0:
        raise RuntimeError(f"无法解析帧率 ({fps_str}): {path}")
    nbf = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else round(fps * dur)
    return {
        "res": f"{v['width']}x{v['height']}",
        "fps": fps,
        "fps_str": fps_str,
        "frames": nbf,
        "dur": dur,
        "audio": aus,
        "fmt": (fmt.get("format_name") or ""),
        "size": int(fmt.get("size") or 0),
    }


def pts_gaps(path: Path) -> tuple[int, int, float, int]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    raw_ts: list[float] = []
    for tok in out.split():
        s = tok.strip().rstrip(",")
        if not s or s.upper() == "N/A":
            continue
        try:
            raw_ts.append(round(float(s), 6))
        except ValueError:
            continue
    ts = sorted(raw_ts)
    diffs = [round((b - a) * 1000) for a, b in zip(ts, ts[1:], strict=False)]
    big = [d for d in diffs if d >= GAP_MS_LIMIT]
    dups = sum(1 for a, b in zip(ts, ts[1:], strict=False) if a == b)
    return len(ts), len(big), (max(diffs) if diffs else 0), dups


def expected_target_fps(src_fps: float, requested: float = 0.0) -> float:
    if requested > 0:
        return requested
    # NTSC 23.976 / 29.97 源片 2× 或插到 59.94fps 均合法
    if abs(src_fps - 24000 / 1001) < 0.01 or abs(src_fps - 30000 / 1001) < 0.01:
        return 60000 / 1001
    return 60.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="校验补帧成品（帧率/分辨率/时长/帧数/音轨/PTS）")
    ap.add_argument("src", type=Path, help="源视频路径")
    ap.add_argument("out", type=Path, help="补帧成品路径")
    ap.add_argument("--target-fps", type=float, default=0.0, help="期望帧率（默认自动 60 或 NTSC 59.94）")
    ns = ap.parse_args(argv)
    src, out = ns.src, ns.out
    if not src.exists():
        print(f"FAIL {src.name}: 源文件不存在")
        return 1
    if not out.exists():
        print(f"FAIL {out.name}: 文件不存在")
        return 1
    try:
        s, o = probe(src), probe(out)
    except RuntimeError as exc:
        print(f"FAIL {out.name}: {exc}")
        return 1
    ngap, nbig, maxgap, ndup = pts_gaps(out)
    exp_fps = expected_target_fps(s["fps"], ns.target_fps)
    # 若显式未指定且源是 NTSC，同时接受 60fps 与 59.94fps
    fps_ok = abs(o["fps"] - exp_fps) < 0.02 or (ns.target_fps <= 0 and abs(o["fps"] - 60.0) < 0.02)
    ref_fps = o["fps"] if fps_ok else exp_fps
    ok = True
    print(f"== {out.name} ==")
    print(f"  源  : {s['res']} {s['fps_str']}fps {s['frames']}帧 {s['dur']:.1f}s audio={s['audio']}")
    print(
        f"  输出: {o['res']} {o['fps_str']}fps {o['frames']}帧 {o['dur']:.1f}s audio={o['audio']} {o['fmt']} {o['size'] / 2**30:.2f}GiB"
    )

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("  [OK]   " if cond else "  [FAIL] ") + msg)
        ok = ok and cond

    check(fps_ok, f"帧率 ≈ {exp_fps:.3f}fps（实际 {o['fps']:.3f}）")
    check(o["res"] == s["res"], f"分辨率与源一致（{o['res']}）")
    tol = max(DUR_TOL_ABS, s["dur"] * DUR_TOL_REL)
    check(abs(o["dur"] - s["dur"]) <= tol, f"时长差 ≤{tol:.2f}s（{o['dur'] - s['dur']:+.2f}s）")
    # 输出内部一致性：帧数必须与自身时长吻合（±2 帧容差，mkv 毫秒取整会造成 1 帧误差）
    check(
        abs(o["frames"] - o["dur"] * ref_fps) <= 2,
        f"帧数与输出时长自洽（{o['frames']} 帧 / {o['dur'] * ref_fps:.1f} 期望）",
    )
    # 覆盖面：输出总帧数换算时长应≈源时长（允许容器与尾段千分级偏差）
    check(
        abs(o["frames"] / ref_fps - s["dur"]) <= tol,
        f"帧数覆盖源时长（{o['frames'] / ref_fps:.2f}s vs 源 {s['dur']:.2f}s，差 {o['frames'] / ref_fps - s['dur']:+.2f}s）",
    )
    check(o["audio"] == s["audio"], f"音轨与源一致（{o['audio']}）")
    check(
        nbig == 0 and ndup == 0,
        f"PTS 连续无空隙/重复（最大间隔 {maxgap}ms，重复 {ndup}，时间戳数 {ngap}）",
    )
    print("  结论:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
