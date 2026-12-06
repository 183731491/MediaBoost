"""Shared FFmpeg/FFprobe helpers, rate formatting, concat escaping, and atomic file output."""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import threading
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path

from mediaboost.config import find_binary

STANDARD_RATES: tuple[Fraction, ...] = (
    Fraction(24000, 1001),
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(48000, 1001),
    Fraction(48, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
)


def parse_rate_str(rate_str: str | None, fallback: float = 0.0) -> float:
    """Safely parse an ffprobe rational or numeric frame-rate string without ZeroDivisionError."""
    if not rate_str:
        return fallback
    raw = str(rate_str).strip()
    if not raw or raw.upper() == "N/A":
        return fallback
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num, den = float(num_s), float(den_s)
            if den == 0.0 or num <= 0.0:
                return fallback
            val = num / den
        else:
            val = float(raw)
        return val if val > 0.0 and math.isfinite(val) else fallback
    except ValueError:
        return fallback


def normalize_fps_fraction(rate: Fraction | object | None) -> Fraction:
    """Normalize a frame rate (Fraction or PyAV AVRational) into an exact standard Fraction."""
    if rate is None:
        return Fraction(30, 1)
    if not isinstance(rate, Fraction):
        num = getattr(rate, "numerator", None)
        den = getattr(rate, "denominator", None)
        if num is None or den is None or den == 0:
            return Fraction(30, 1)
        rate = Fraction(int(num), int(den))
    if rate <= 0:
        return Fraction(30, 1)
    val = float(rate)
    for std in STANDARD_RATES:
        if abs(val - float(std)) < 5e-3:
            return std
    if rate.denominator > 1001:
        return rate.limit_denominator(1001)
    return rate


def format_rate(rate: Fraction) -> str:
    return str(rate.numerator) if rate.denominator == 1 else f"{rate.numerator}/{rate.denominator}"


def fmt_eta(seconds: float) -> str:
    if seconds < 0 or not math.isfinite(seconds):
        return "--"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m, s = divmod(int(round(seconds)), 60)
        return f"{m}m{s:02d}s"
    h, rem = divmod(int(round(seconds)), 3600)
    m = rem // 60
    return f"{h}h{m:02d}m"


def run_ffmpeg(cmd: Sequence[str], *, error_msg: str = "ffmpeg 失败") -> None:
    """Run an FFmpeg command and cleanly terminate it on interrupt."""
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        _, stderr = proc.communicate()
    except BaseException:
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=2.0)
        raise

    if proc.returncode != 0:
        tail = (stderr or "")[-3000:]
        if tail:
            print(tail, flush=True)
        raise RuntimeError(f"{error_msg} (exit={format_exit_code(proc.returncode)})")


_UNSIGNED32 = 1 << 32


def normalize_exit_code(rc: int | None) -> int | None:
    """Map Windows' unsigned rendering of negative FFmpeg codes back to signed (e.g. 4294967274 → -22)."""
    if rc is not None and rc >= _UNSIGNED32 // 2:
        return rc - _UNSIGNED32
    return rc


def format_exit_code(rc: int | None) -> str:
    """Render a process exit code for diagnostics, normalizing Windows unsigned values."""
    return "?" if rc is None else str(normalize_exit_code(rc))


class PipeStderrCollector:
    """Drain a subprocess's binary stderr pipe on a daemon thread to avoid deadlocks."""

    def __init__(self, stream, *, max_bytes: int = 16384) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._buf = bytearray()
        self._thread = threading.Thread(target=self._run, name="ffmpeg-stderr", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(4096)
                if not chunk:
                    break
                self._buf.extend(chunk)
                if len(self._buf) > self._max_bytes:
                    del self._buf[: len(self._buf) - self._max_bytes]
        except Exception:
            pass

    def text(self, timeout: float = 2.0) -> str:
        self._thread.join(timeout=timeout)
        return bytes(self._buf).decode("utf-8", errors="replace").strip()


# stderr 里出现这些字样时，几乎可以确定是显存/会话数不足，给出降 batch 的建议。
_NVENC_RESOURCE_MARKERS = (
    "out of memory",
    "outofmemory",
    "openencodesessionex",
    "initializeencoder failed",
    "no capable devices",
    "no nvenc capable devices",
    "cannot load nvcuda",
    "cuda_error_out_of_memory",
    "insufficient resources",
    "no device available",
    "session limit",
)

# 这些是参数/环境错误，跟显存无关，不要套 NVENC 降 batch 的提示。
_NVENC_CONFIG_MARKERS = (
    "error setting option",
    "unable to parse option",
    "unrecognized option",
    "undefined constant",
    "error applying encoder options",
    "unknown encoder",
    "invalid preset",
    "no such file or directory",
    "no space left",
    "permission denied",
    "nothing was written",
)


def should_suggest_nvenc_limits(encoder: str, stderr_tail: str) -> bool:
    """Decide whether to append the "lower the batch size" hint for an NVENC failure."""
    if not encoder.endswith("_nvenc"):
        return False
    low = " ".join(stderr_tail.lower().split())
    if any(m in low for m in _NVENC_RESOURCE_MARKERS):
        return True
    if any(m in low for m in _NVENC_CONFIG_MARKERS):
        return False
    # 编码器没留下任何日志就退出（历史上的 batch 8 并发崩溃），也按显存问题提示。
    return not low


def format_ffmpeg_pipe_error(
    dst: Path,
    encoder: str,
    rc: int | None,
    stderr_tail: str,
    *,
    exc: BaseException | None = None,
) -> str:
    """Build an actionable diagnostic message when a piped FFmpeg segment encoder fails."""
    lines = [f"ffmpeg 编码段失败（encoder={encoder}, exit={format_exit_code(rc)}）：{dst}"]
    if exc is not None:
        lines.append(f"管道写入中断：{type(exc).__name__}: {exc}")
    tail = stderr_tail[-3000:].strip()
    if tail:
        lines.append(tail)
    if should_suggest_nvenc_limits(encoder, tail):
        lines.append(
            "提示：NVENC 编码器异常退出（常见原因为显存不足或并发 NVENC 会话超限），"
            "可尝试降低 --vfi-batch/--batch、减少 --workers，或改用 libx264/libx265。"
        )
    return "\n".join(lines)


def format_concat_entry(path: Path) -> str:
    """Format a single FFmpeg concat demuxer line (cross-platform POSIX slashes + quote escaping)."""
    escaped = Path(path).resolve().as_posix().replace("'", r"'\''")
    return f"file '{escaped}'\n"


def write_concat_list(files: Sequence[Path], list_path: Path) -> Path:
    list_path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(format_concat_entry(f) for f in files)
    list_path.write_text(content, encoding="utf-8")
    return list_path


@contextlib.contextmanager
def atomic_output(dst: Path) -> Iterator[Path]:
    """Yield a temporary sibling path (preserving extension) and atomically replace dst on success."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp.{os.getpid()}{dst.suffix}")
    try:
        yield tmp
        if not tmp.exists():
            raise RuntimeError(f"临时输出文件未生成: {tmp}")
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def probe_video_meta(src: Path, ffprobe: str | None = None) -> dict:
    """Lightweight probe returning width, height, and fps (all 0 on failure)."""
    try:
        ffprobe_bin = find_binary("ffprobe", ffprobe, required=False)
        if not ffprobe_bin:
            return {"W": 0, "H": 0, "fps": 0.0}
        out = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate",
                "-of",
                "json",
                str(src),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout
        streams = json.loads(out).get("streams", [])
        if not streams:
            return {"W": 0, "H": 0, "fps": 0.0}
        s = streams[0]
        fps = parse_rate_str(s.get("avg_frame_rate")) or parse_rate_str(s.get("r_frame_rate"))
        return {"W": int(s.get("width", 0)), "H": int(s.get("height", 0)), "fps": fps}
    except Exception:
        return {"W": 0, "H": 0, "fps": 0.0}


def probe_color(ffprobe: str, path: Path, width: int, height: int) -> dict[str, str | None]:
    """Probe color space metadata; default HD+ untagged sources to bt709 to avoid bt601 shift."""
    color: dict[str, str | None] = {"space": None, "trc": None, "primaries": None, "range": None}
    try:
        out = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_space,color_transfer,color_primaries,color_range",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout
        streams = json.loads(out).get("streams", [])
        if streams:
            s = streams[0]
            for key, src_key in (
                ("space", "color_space"),
                ("trc", "color_transfer"),
                ("primaries", "color_primaries"),
                ("range", "color_range"),
            ):
                val = s.get(src_key)
                if val and val not in ("unknown", "unspecified", "reserved"):
                    color[key] = val
    except Exception:
        pass
    if not color["space"] and (width >= 1280 or height >= 720):
        color["space"] = "bt709"
        color["primaries"] = color["primaries"] or "bt709"
        color["trc"] = color["trc"] or "bt709"
    return color


def _parse_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return None
    try:
        f = float(s)
        return f if f >= 0.0 and math.isfinite(f) else None
    except ValueError:
        return None


def probe_video_full(ffprobe: str, src: Path) -> dict:
    """Full video probe using ffprobe (width, height, fps, frames, duration, has_audio)."""
    r = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(src),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"ffprobe 探测失败: {src}\n{(r.stderr or '')[-1000:]}")
    d = json.loads(r.stdout)
    streams = d.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError(f"未找到视频流: {src}")

    fps = parse_rate_str(v.get("avg_frame_rate")) or parse_rate_str(v.get("r_frame_rate"), fallback=30.0)
    dur = _parse_float((d.get("format") or {}).get("duration"))
    if dur is None:
        dur = _parse_float(v.get("duration"))

    nb_frames_raw = v.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        frames = int(nb_frames_raw)
        if dur is None:
            dur = frames / fps
    elif dur is not None:
        frames = int(round(dur * fps))
    else:
        raise RuntimeError(f"无法解析视频时长与帧数: {src}")

    return {
        "W": int(v["width"]),
        "H": int(v["height"]),
        "fps": fps,
        "frames": frames,
        "duration": dur,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def count_frames(ffprobe: str, path: Path) -> int:
    out = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout.strip()
    if out.isdigit():
        return int(out)
    r = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    val = r.stdout.strip()
    return int(val) if val.isdigit() else 0


def concat_videos(
    files: Sequence[Path],
    out_video: Path,
    list_path: Path,
    ffmpeg: str,
    *,
    faststart: bool = False,
) -> None:
    write_concat_list(files, list_path)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c",
        "copy",
    ]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(out_video))
    run_ffmpeg(cmd, error_msg="拼接失败")


def remux_faststart(video: Path, out: Path, ffmpeg: str) -> None:
    run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ],
        error_msg="封装 faststart 失败",
    )


def mux_audio(
    video: Path,
    src: Path,
    out: Path,
    ffmpeg: str,
    *,
    copy_audio: bool = True,
    start: float = 0.0,
    dur: float | None = None,
) -> None:
    """Mux audio from src onto video: lossless copy for full video, trimmed AAC for clips."""
    if copy_audio and start <= 0 and dur is None:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-i",
            str(video),
            "-map",
            "1:v",
            "-map",
            "0:a?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ]
    else:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        if start > 0:
            cmd += ["-ss", f"{start:.4f}"]
        if dur:
            cmd += ["-t", f"{dur:.4f}"]
        cmd += [
            "-i",
            str(src),
            "-i",
            str(video),
            "-map",
            "1:v",
            "-map",
            "0:a?",
            "-c:v",
            "copy",
            "-af",
            "apad",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
        ]
        if out.suffix.lower() in (".mp4", ".m4v", ".mov"):
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(out))
    run_ffmpeg(cmd, error_msg="音轨合并失败")
