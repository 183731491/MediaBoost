"""Shared FFmpeg/FFprobe helpers, rate formatting, concat escaping, and atomic file output."""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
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
    """Lightweight probe returning width, height, fps, duration, and bitrate (0 on failure)."""
    empty = {"W": 0, "H": 0, "fps": 0.0, "duration": 0.0, "bitrate": 0.0}
    try:
        ffprobe_bin = find_binary("ffprobe", ffprobe, required=False)
        if not ffprobe_bin:
            return empty
        out = subprocess.run(
            [
                ffprobe_bin,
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
                str(src),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout
        data = json.loads(out)
        streams = data.get("streams", [])
        if not streams:
            return empty
        s = streams[0]
        fmt = data.get("format") or {}
        fps = parse_rate_str(s.get("avg_frame_rate")) or parse_rate_str(s.get("r_frame_rate"))
        dur = _parse_float(fmt.get("duration")) or 0.0
        br = _parse_float(s.get("bit_rate")) or _parse_float(fmt.get("bit_rate")) or 0.0
        if br <= 0 and dur > 0:
            with contextlib.suppress(OSError):
                br = src.stat().st_size * 8.0 / dur
        return {
            "W": int(s.get("width", 0)),
            "H": int(s.get("height", 0)),
            "fps": fps,
            "duration": dur,
            "bitrate": br,
        }
    except Exception:
        return empty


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


_FASTSTART_EXTS: frozenset[str] = frozenset({".mp4", ".m4v", ".mov"})

LEGACY_ENCODER_MAP: dict[str, str] = {
    "hevc_nvenc": "hevc_videotoolbox",
    "h264_nvenc": "h264_videotoolbox",
}

NVENC_PRESET_MAP: dict[str, str] = {
    "auto": "p4",
    "ultrafast": "p1",
    "superfast": "p1",
    "veryfast": "p2",
    "faster": "p2",
    "fast": "p3",
    "medium": "p4",
    "slow": "p5",
    "slower": "p6",
    "veryslow": "p7",
}


def is_vt_encoder(encoder: str) -> bool:
    return encoder.endswith("_videotoolbox")


def is_nvenc_encoder(encoder: str) -> bool:
    return encoder.endswith("_nvenc")


def detect_nvidia_gpu_ids() -> list[str]:
    """Return available NVIDIA GPU IDs (respecting CUDA_VISIBLE_DEVICES when set)."""
    if sys.platform == "darwin":
        return []
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        return [tok.strip() for tok in vis.split(",") if tok.strip() and tok.strip() != "-1"]
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        r = subprocess.run(
            [nvidia_smi, "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if r.returncode != 0:
            return []
        return [line.strip() for line in r.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def has_nvidia_gpu() -> bool:
    return bool(detect_nvidia_gpu_ids())


def normalize_encoder(
    encoder: str,
    *,
    platform: str | None = None,
    nvenc_available: bool | None = None,
) -> str:
    """Resolve and normalize video encoder across macOS, Windows, and Linux."""
    plat = platform or sys.platform
    if encoder == "auto":
        if plat == "darwin":
            return "hevc_videotoolbox"
        use_nvenc = has_nvidia_gpu() if nvenc_available is None else nvenc_available
        return "hevc_nvenc" if use_nvenc else "libx265"

    if plat == "darwin" and encoder in LEGACY_ENCODER_MAP:
        return LEGACY_ENCODER_MAP[encoder]

    if plat != "darwin" and encoder in ("hevc_videotoolbox", "h264_videotoolbox"):
        use_nvenc = has_nvidia_gpu() if nvenc_available is None else nvenc_available
        if encoder == "hevc_videotoolbox":
            return "hevc_nvenc" if use_nvenc else "libx265"
        return "h264_nvenc" if use_nvenc else "libx264"

    return encoder


def build_segment_encode_cmd(
    ffmpeg: str,
    width: int,
    height: int,
    fps_frac: Fraction,
    color: dict[str, str | None] | None,
    dst: Path,
    *,
    encoder: str,
    crf: int,
    preset: str,
    quality: int,
    vt_prio_speed: bool = False,
) -> list[str]:
    """Build FFmpeg command to encode piped raw RGB24 frames with color metadata passthrough."""
    rate_str = format_rate(fps_frac)
    color = color or {}

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        rate_str,
        "-i",
        "-",
    ]

    cspace = color.get("space")
    out_range = "pc" if color.get("range") == "pc" else "tv"
    if cspace in ("bt709", "bt470bg", "smpte170m", "bt2020nc"):
        vf = f"scale=out_color_matrix={cspace}:out_range={out_range},format=yuv420p"
        cmd += ["-vf", vf]

    cmd += ["-c:v", encoder]
    if is_vt_encoder(encoder):
        cmd += ["-q:v", str(quality), "-pix_fmt", "yuv420p"]
        if vt_prio_speed and preset in ("fast", "ultrafast", "p1"):
            cmd += ["-prio_speed", "true"]
        if encoder == "hevc_videotoolbox":
            cmd += ["-tag:v", "hvc1", "-profile:v", "main"]
    elif is_nvenc_encoder(encoder):
        nv_preset = NVENC_PRESET_MAP.get(preset, preset)
        cmd += ["-preset", nv_preset, "-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-pix_fmt", "yuv420p"]
        if encoder == "hevc_nvenc":
            cmd += ["-tag:v", "hvc1"]
    else:
        sw_preset = "medium" if preset == "auto" else preset
        cmd += ["-preset", sw_preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
        if encoder == "libx265":
            cmd += ["-tag:v", "hvc1"]

    if cspace:
        cmd += ["-colorspace", cspace]
    if color.get("primaries"):
        cmd += ["-color_primaries", color["primaries"]]
    if color.get("trc"):
        cmd += ["-color_trc", color["trc"]]
    if color.get("range") or cspace in ("bt709", "bt470bg", "smpte170m", "bt2020nc"):
        cmd += ["-color_range", out_range]

    cmd.append(str(dst))
    return cmd


def probe_pyav(path: Path, ffprobe: str, *, probe_color_fn=probe_color) -> dict:
    """Fast probe via PyAV preserving exact Fraction fps, start_time, and color metadata."""
    import av

    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        fps_frac = normalize_fps_fraction(vs.average_rate or vs.guessed_rate)
        fps = float(fps_frac)
        dur = (
            float(c.duration / av.time_base)
            if c.duration
            else (float(vs.duration * vs.time_base) if vs.duration else 0.0)
        )
        frames = int(vs.frames or 0)
        if frames <= 1 and dur > 0:
            frames = int(round(dur * fps))
        if dur <= 0 and frames > 0:
            dur = frames / fps
        width, height = vs.width, vs.height
        has_audio = any(s.type == "audio" for s in c.streams)
        start_time = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
        bitrate = float(getattr(vs, "bit_rate", None) or 0) or float(getattr(c, "bit_rate", None) or 0)
        if bitrate <= 0 and dur > 0:
            with contextlib.suppress(OSError):
                bitrate = path.stat().st_size * 8.0 / dur
    color = probe_color_fn(ffprobe, path, width, height)
    return {
        "W": width,
        "H": height,
        "fps": fps,
        "fps_frac": fps_frac,
        "frames": frames,
        "has_audio": has_audio,
        "duration": dur,
        "bitrate": bitrate,
        "start_time": start_time,
        "color": color,
    }


def decode_from(
    path: Path,
    first_index: int,
    fps: float,
    count: int,
    *,
    start_time: float | None = None,
):
    """Decode up to count RGB24 frames starting at first_index (start_time-aware seek + fallback)."""
    import av

    def _run_decode(do_seek: bool):
        with av.open(str(path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            tb = float(vs.time_base)
            base_sec = (
                start_time
                if start_time is not None
                else (float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0)
            )
            dur_sec = (
                float(c.duration / av.time_base)
                if c.duration
                else (float(vs.duration * vs.time_base) if vs.duration else 0.0)
            )
            rel_start = first_index / fps
            target_sec = base_sec + rel_start
            if do_seek and rel_start > 0.5:
                with contextlib.suppress(Exception):
                    c.seek(int(round(target_sec / tb)), stream=vs, backward=True)
            tol = 0.5 / fps
            yielded = 0
            seen_any = False
            for packet in c.demux(vs):
                try:
                    decoded_frames = packet.decode()
                except av.InvalidDataError:
                    continue
                for frame in decoded_frames:
                    seen_any = True
                    if frame.pts is not None and frame.pts * tb < target_sec - tol:
                        continue
                    yield frame.to_ndarray(format="rgb24")
                    yielded += 1
                    if yielded >= count:
                        return
            if do_seek and not seen_any and dur_sec > 0 and rel_start < dur_sec - 0.1:
                # Some unindexed containers (e.g. short MPEG-TS) seek straight to EOF; fall back cleanly.
                yield None

    want_seek = (first_index / fps) > 0.5
    need_fallback = False
    for item in _run_decode(do_seek=want_seek):
        if item is None:
            need_fallback = True
            break
        yield item
    if need_fallback:
        for item in _run_decode(do_seek=False):
            if item is not None:
                yield item


def remux_faststart(video: Path, out: Path, ffmpeg: str) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-c",
        "copy",
    ]
    if out.suffix.lower() in _FASTSTART_EXTS:
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(out))
    run_ffmpeg(cmd, error_msg="封装 faststart 失败")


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
        is_mkv = out.suffix.lower() == ".mkv"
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
        ]
        if is_mkv:
            cmd += ["-map", "0:s?", "-map_chapters", "0"]
        cmd += ["-c:v", "copy", "-c:a", "copy"]
        if is_mkv:
            cmd += ["-c:s", "copy"]
        if out.suffix.lower() in _FASTSTART_EXTS:
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(out))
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
        if out.suffix.lower() in _FASTSTART_EXTS:
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(out))
    run_ffmpeg(cmd, error_msg="音轨合并失败")
