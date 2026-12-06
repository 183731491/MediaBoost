"""Standalone RIFE 2x frame interpolation engine (MPS / CUDA / CPU async pipeline)."""

from __future__ import annotations

import argparse
import contextlib
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from mediaboost.config import (
    default_rife_model,
    default_work_dir,
    ensure_utf8_stdio,
    find_binary,
    install_termination_handlers,
    sanitize_name,
)
from mediaboost.manifest import Manifest, is_segment_ready, parse_shard, select_shard_segments
from mediaboost.media import (
    PipeStderrCollector,
    atomic_output,
    concat_videos,
    fmt_eta,
    format_ffmpeg_pipe_error,
    format_rate,
    mux_audio,
    normalize_fps_fraction,
    probe_color,
    probe_video_full,
    remux_faststart,
)

VFI_ENCODERS: tuple[str, ...] = (
    "libx264",
    "libx265",
    "h264_videotoolbox",
    "hevc_videotoolbox",
    "h264_nvenc",
    "hevc_nvenc",
)

_NVENC_PRESET_MAP = {
    "ultrafast": "p1",
    "superfast": "p1",
    "veryfast": "p2",
    "faster": "p2",
    "fast": "p3",
    "medium": "p4",
    "auto": "p4",
    "slow": "p5",
    "slower": "p6",
    "veryslow": "p7",
}


def has_nvidia_gpu() -> bool:
    if sys.platform == "darwin":
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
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
        return r.returncode == 0 and any(line.strip() for line in r.stdout.splitlines())
    except Exception:
        return False


def normalize_vfi_encoder(
    encoder: str,
    *,
    platform: str | None = None,
    nvenc_available: bool | None = None,
) -> str:
    """Normalize hardware encoder selection across macOS, Windows, and Linux."""
    plat = platform or sys.platform
    if plat == "darwin":
        if encoder == "hevc_nvenc":
            return "hevc_videotoolbox"
        if encoder == "h264_nvenc":
            return "h264_videotoolbox"
        return encoder

    if encoder in ("hevc_videotoolbox", "h264_videotoolbox"):
        use_nvenc = has_nvidia_gpu() if nvenc_available is None else nvenc_available
        if encoder == "hevc_videotoolbox":
            return "hevc_nvenc" if use_nvenc else "libx265"
        return "h264_nvenc" if use_nvenc else "libx264"
    return encoder


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            print(f"提示：当前环境无 CUDA，自动切换设备 {requested} → mps", flush=True)
            return "mps"
        sys.exit(f"当前环境不支持设备 {requested}（无 CUDA），请改用 --device mps 或 --device cpu")
    if requested.startswith("mps") and not torch.backends.mps.is_available():
        if torch.cuda.is_available():
            print(f"提示：当前环境无 MPS，自动切换设备 {requested} → cuda:0", flush=True)
            return "cuda:0"
        sys.exit("当前 PyTorch / 系统不支持 MPS，请改用 --device cpu")
    return requested


def resolve_dtype(requested: str, device: str):
    import torch

    if requested == "fp16":
        return torch.float16
    if requested == "fp32":
        return torch.float32
    return torch.float16 if device.startswith(("mps", "cuda")) else torch.float32


# 自动 batch 的分档阈值（像素数）。实测 3840x2160（8.3Mpx）在 batch 4 下显存打满
# 23.8/24 GB，导致 NVENC 段编码报 [Errno 22]；batch 2 显存约 11 GB 且速度不变。
# 3840x1608（6.2Mpx）在 batch 4 下单卡约 18 GB，安全；1080p（2.1Mpx）在 8 下约 13 GB，安全。
_AUTO_BATCH_TIERS = ((8_000_000, 2), (5_000_000, 4))


def resolve_vfi_batch(requested: int, width: int, height: int) -> int:
    """Resolve effective RIFE frame-pair batch size (0=auto adapts down for 4K+ to preserve VRAM/NVENC headroom)."""
    if requested > 0:
        return requested
    pixels = max(0, width) * max(0, height)
    for threshold, batch in _AUTO_BATCH_TIERS:
        if pixels >= threshold:
            return batch
    return 8


def resolve_out_fps_fraction(src_fps_frac: Fraction, target_fps: float = 0.0) -> Fraction:
    """Resolve output frame rate Fraction: default 2x, or exact normalized target_fps."""
    if not target_fps or target_fps <= 0:
        return src_fps_frac * 2
    out_frac = normalize_fps_fraction(Fraction(str(target_fps)))
    if out_frac <= src_fps_frac:
        raise ValueError(
            f"目标帧率 ({format_rate(out_frac)}fps) 必须高于源帧率 ({format_rate(src_fps_frac)}fps)"
        )
    return out_frac


def plan_output_steps(
    g_start: int,
    g_end: int,
    ratio: Fraction,
    *,
    is_first: bool,
) -> list[tuple[int, float]]:
    """Return exact (local_src_idx, alpha) steps for output frames covered by [g_start, g_end].

    Uses exact Fraction arithmetic so consecutive chunks and segments partition the global
    output timeline {0, 1, ..., floor((N - 1) / ratio)} with zero gaps or duplicates.
    """
    if g_end < g_start:
        return []
    inv_ratio = Fraction(ratio.denominator, ratio.numerator)
    j_start = 0 if is_first and g_start == 0 else int(g_start * inv_ratio) + 1
    j_end = int(g_end * inv_ratio)
    if j_end < j_start:
        return []

    steps: list[tuple[int, float]] = []
    for j in range(j_start, j_end + 1):
        t = j * ratio
        g_idx = t.numerator // t.denominator
        alpha = float(t - g_idx)
        steps.append((g_idx - g_start, alpha))
    return steps


def probe(path: Path, ffprobe: str, *, target_fps: float = 0.0) -> dict:
    """Fast probe via PyAV preserving exact Fraction fps, start_time, and color metadata."""
    import av

    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        fps_frac = normalize_fps_fraction(vs.average_rate or vs.guessed_rate)
        out_fps_frac = resolve_out_fps_fraction(fps_frac, target_fps)
        fps = float(fps_frac)
        dur = float(c.duration / av.time_base) if c.duration else float(vs.duration * vs.time_base)
        frames = int(vs.frames or 0)
        if frames <= 1:
            frames = int(round(dur * fps))
        width, height = vs.width, vs.height
        has_audio = any(s.type == "audio" for s in c.streams)
        start_time = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
    color = probe_color(ffprobe, path, width, height)
    return {
        "W": width,
        "H": height,
        "fps": fps,
        "fps_frac": fps_frac,
        "out_fps_frac": out_fps_frac,
        "frames": frames,
        "has_audio": has_audio,
        "duration": dur,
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


def keyframe_indices(src: Path, fps: float, ffprobe: str, *, start_time: float = 0.0) -> list[int]:
    """Return sorted 0-based keyframe indices using ffprobe (empty list on failure)."""
    try:
        out = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-skip_frame",
                "nokey",
                "-show_entries",
                "frame=pts_time",
                "-of",
                "csv=p=0",
                str(src),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout
        idx: list[int] = []
        for raw in out.splitlines():
            tok = raw.strip().rstrip(",")
            if not tok:
                continue
            try:
                pts_t = float(tok)
            except ValueError:
                continue
            frame_i = int(round((pts_t - start_time) * fps))
            if frame_i >= 0:
                idx.append(frame_i)
        return sorted(set(idx))
    except Exception:
        return []


def plan_segments(
    total_frames: int,
    fps: float,
    segment: float,
    kfs: list[int] | None = None,
) -> list[dict]:
    """Plan keyframe-aligned segments with 1-frame boundary overlap."""
    k = max(2, int(round(segment * fps)))
    min_gap = max(8, (k * 2) // 3)
    segs: list[dict] = []
    a = 0
    if kfs:
        for kf in kfs:
            if kf <= a or kf >= total_frames:
                continue
            if kf - a < min_gap:
                continue
            if kf - a > k * 2:
                mid = a
                while mid + k < kf:
                    segs.append({"a": mid, "b": mid + k - 1, "n": k})
                    mid = mid + k - 1
                a = mid
            segs.append({"a": a, "b": kf, "n": kf - a + 1})
            a = kf
    while a < total_frames - 1:
        b = min(a + k - 1, total_frames - 1)
        segs.append({"a": a, "b": b, "n": b - a + 1})
        a = b
    if not segs:
        segs = [{"a": 0, "b": 0, "n": 1}]
    segs[-1]["tail"] = True
    return segs


def mark_eof_remaining(selected: Sequence[dict], after_index: int) -> None:
    """Mark segments after an early-EOF segment as skipped_eof so merge does not stall."""
    for seg in selected:
        if seg["i"] > after_index and seg.get("status") != "done":
            seg["status"] = "skipped_eof"


def _segment_encode_cmd(ffmpeg: str, info: dict, dst: Path, args) -> list[str]:
    width, height = info["W"], info["H"]
    rate_str = format_rate(info["out_fps_frac"])
    color = info.get("color") or {}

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

    if args.encoder in ("h264_videotoolbox", "hevc_videotoolbox"):
        cmd += ["-c:v", args.encoder, "-q:v", str(args.quality), "-pix_fmt", "yuv420p"]
        if args.encoder == "hevc_videotoolbox":
            cmd += ["-tag:v", "hvc1", "-profile:v", "main"]
    elif args.encoder in ("h264_nvenc", "hevc_nvenc"):
        nv_preset = _NVENC_PRESET_MAP.get(args.preset, args.preset)
        cmd += [
            "-c:v",
            args.encoder,
            "-preset",
            nv_preset,
            "-rc",
            "vbr",
            "-cq",
            str(args.crf),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
        if args.encoder == "hevc_nvenc":
            cmd += ["-tag:v", "hvc1"]
    else:
        cmd += ["-c:v", args.encoder, "-crf", str(args.crf), "-preset", args.preset, "-pix_fmt", "yuv420p"]
        if args.encoder == "libx265":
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


def _detect_scene_cuts(img_active, threshold: float) -> list[bool]:
    import torch.nn.functional as F

    pairs = img_active.shape[0] - 1
    if threshold <= 0 or pairs <= 0:
        return [False] * pairs
    k = 16 if min(img_active.shape[2], img_active.shape[3]) >= 128 else 4
    thumb = F.avg_pool2d(img_active.float(), kernel_size=k)
    mad = (thumb[:-1] - thumb[1:]).abs().mean(dim=(1, 2, 3))
    return (mad >= threshold).cpu().tolist()


def process_segment(
    model,
    src: Path,
    dst: Path,
    seg: dict,
    info: dict,
    args,
    ffmpeg: str,
    device: str,
    dtype,
) -> tuple[int, int, int]:
    """3-stage async pipeline: decoder thread -> GPU inference main thread -> ffmpeg encoder thread."""
    import numpy as np
    import torch

    from mediaboost.models.ifnet import pad_to_patch_size

    width, height, fps = info["W"], info["H"], info["fps"]
    ratio = info["fps_frac"] / info["out_fps_frac"]
    is_first = seg["a"] == 0
    non_blocking = device.startswith("cuda")
    batch_sz = resolve_vfi_batch(args.batch, width, height)

    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        _segment_encode_cmd(ffmpeg, info, dst, args),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stderr is not None
    stderr_collector = PipeStderrCollector(proc.stderr)
    pad = getattr(model, "pad_align", 1)
    chunk = max(args.chunk, batch_sz + 1)
    want = seg["n"] + (int(round(fps * 2)) if (seg.get("tail") and not getattr(args, "limit", 0)) else 0)
    start_time = info.get("start_time", 0.0)

    dec_q: queue.Queue = queue.Queue(maxsize=2)
    enc_q: queue.Queue = queue.Queue(maxsize=3)
    stop_ev = threading.Event()
    errors: list[BaseException] = []
    pipe_errors: list[BaseException] = []
    stats = {"decoded": 0, "written": 0, "scene_cuts": 0}
    ts_cache: dict[tuple[int, int], torch.Tensor] = {}

    def put_safe(q: queue.Queue, item) -> bool:
        while not stop_ev.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def get_safe(q: queue.Queue):
        while not stop_ev.is_set():
            try:
                return True, q.get(timeout=0.2)
            except queue.Empty:
                continue
        return False, None

    def decoder_worker() -> None:
        buf: list[np.ndarray] = []
        base = 0
        try:
            for fr in decode_from(src, seg["a"], fps, want, start_time=start_time):
                if stop_ev.is_set():
                    return
                stats["decoded"] += 1
                buf.append(fr)
                if len(buf) >= chunk:
                    if not put_safe(dec_q, (buf, base, False)):
                        return
                    base += len(buf) - 1
                    buf = [buf[-1]]
            if buf and not stop_ev.is_set():
                put_safe(dec_q, (buf, base, True))
        except BaseException as exc:
            errors.append(exc)
            stop_ev.set()
        finally:
            put_safe(dec_q, None)

    def encoder_worker() -> None:
        assert proc.stdin is not None
        try:
            while True:
                ok, item = get_safe(enc_q)
                if not ok or item is None:
                    return
                for frame_arr in item:
                    buf = frame_arr if frame_arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame_arr)
                    proc.stdin.write(buf)
                    stats["written"] += 1
        except OSError as exc:
            pipe_errors.append(exc)
            stop_ev.set()
        except BaseException as exc:
            errors.append(exc)
            stop_ev.set()

    def run_block(blk: list[np.ndarray], base_idx: int, _tail: bool) -> list[np.ndarray]:
        g_start = seg["a"] + base_idx
        g_end = g_start + len(blk) - 1
        steps = plan_output_steps(g_start, g_end, ratio, is_first=is_first)
        if not steps:
            return []

        if len(blk) == 1:
            return [blk[0] for _ in steps]

        out_frames: list[np.ndarray | None] = [None] * len(steps)
        interp_jobs: list[tuple[int, int, float]] = []
        for out_pos, (local_idx, alpha) in enumerate(steps):
            if alpha < 1e-6:
                out_frames[out_pos] = blk[local_idx]
            else:
                interp_jobs.append((out_pos, local_idx, alpha))

        if not interp_jobs:
            return [fr for fr in out_frames if fr is not None]

        arr = np.stack(blk)
        t = torch.from_numpy(arr).to(device, non_blocking=non_blocking)
        img_active = t.permute(0, 3, 1, 2).float().div_(255.0).to(dtype)

        cuts = _detect_scene_cuts(img_active, args.scene_threshold)

        normal_jobs: list[tuple[int, int, float]] = []
        for out_pos, local_idx, alpha in interp_jobs:
            if cuts[local_idx]:
                stats["scene_cuts"] += 1
                out_frames[out_pos] = blk[local_idx] if alpha < 0.5 else blk[local_idx + 1]
            else:
                normal_jobs.append((out_pos, local_idx, alpha))

        if normal_jobs:
            img = pad_to_patch_size(img_active, (pad, pad), padding_mode="reflect") if pad > 1 else img_active
            ph, pw = img.shape[2], img.shape[3]
            if (ph, pw) not in ts_cache:
                ts_cache[(ph, pw)] = torch.full(
                    (batch_sz, 1, ph, pw), 0.5, device=img.device, dtype=img.dtype
                )
            ts_half = ts_cache[(ph, pw)]

            with torch.inference_mode():
                needed_frames = sorted(
                    {idx for _, idx, _ in normal_jobs} | {idx + 1 for _, idx, _ in normal_jobs}
                )
                if len(needed_frames) == len(blk):
                    feats = torch.cat(
                        [model.encode(img[i : i + batch_sz]) for i in range(0, len(blk), batch_sz)],
                        dim=0,
                    )
                    feat_map = None
                else:
                    sub_idx = torch.tensor(needed_frames, device=img.device, dtype=torch.long)
                    sub_img = img.index_select(0, sub_idx)
                    feats = torch.cat(
                        [
                            model.encode(sub_img[i : i + batch_sz])
                            for i in range(0, len(needed_frames), batch_sz)
                        ],
                        dim=0,
                    )
                    feat_map = {orig_i: pos for pos, orig_i in enumerate(needed_frames)}

                for start_p in range(0, len(normal_jobs), batch_sz):
                    batch_jobs = normal_jobs[start_p : start_p + batch_sz]
                    b = len(batch_jobs)
                    pair_ids = [idx for _, idx, _ in batch_jobs]
                    alphas = [alpha for _, _, alpha in batch_jobs]
                    idx0 = torch.tensor(pair_ids, device=img.device, dtype=torch.long)
                    idx1 = idx0 + 1
                    if feat_map is None:
                        f0 = feats.index_select(0, idx0)
                        f1 = feats.index_select(0, idx1)
                    else:
                        f0 = feats.index_select(
                            0, torch.tensor([feat_map[i] for i in pair_ids], device=img.device)
                        )
                        f1 = feats.index_select(
                            0, torch.tensor([feat_map[i + 1] for i in pair_ids], device=img.device)
                        )
                    if all(abs(a - 0.5) < 1e-6 for a in alphas):
                        ts_batch = ts_half[:b]
                    else:
                        ts_batch = (
                            torch.tensor(alphas, device=img.device, dtype=img.dtype)
                            .view(b, 1, 1, 1)
                            .expand(b, 1, ph, pw)
                        )
                    mids = model(
                        img.index_select(0, idx0),
                        img.index_select(0, idx1),
                        timestep=ts_batch,
                        cache={"img0": f0, "img1": f1},
                    )
                    mids = mids[:, :, :height, :width].clamp_(0, 1)
                    mids_np = mids.mul(255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                    for k_pos, (out_pos, _, _) in enumerate(batch_jobs):
                        out_frames[out_pos] = mids_np[k_pos]

        return [fr for fr in out_frames if fr is not None]

    t_dec = threading.Thread(target=decoder_worker, name="rife-decoder", daemon=True)
    t_enc = threading.Thread(target=encoder_worker, name="rife-encoder", daemon=True)
    t_dec.start()
    t_enc.start()

    try:
        while not stop_ev.is_set():
            ok, item = get_safe(dec_q)
            if not ok or item is None:
                break
            blk, base_idx, is_tail = item
            frames_out = run_block(blk, base_idx, is_tail)
            if frames_out and not put_safe(enc_q, frames_out):
                break
    except BaseException as exc:
        errors.append(exc)
        stop_ev.set()
    finally:
        if errors or pipe_errors:
            stop_ev.set()
            if proc.stdin:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            t_dec.join(timeout=5.0)
            t_enc.join(timeout=5.0)
            if pipe_errors and not errors:
                # Encoder likely exited on its own (e.g. NVENC OOM); let it flush stderr before terminating.
                try:
                    rc = proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(Exception):
                        proc.terminate()
                    try:
                        rc = proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(Exception):
                            proc.kill()
                        rc = proc.wait()
            else:
                with contextlib.suppress(Exception):
                    proc.terminate()
                try:
                    rc = proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(Exception):
                        proc.kill()
                    rc = proc.wait()
        else:
            put_safe(enc_q, None)
            t_dec.join(timeout=10.0)
            t_enc.join()
            if proc.stdin:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            rc = proc.wait()
        stderr_tail = stderr_collector.text()
        if device.startswith("mps"):
            torch.mps.empty_cache()
        elif device.startswith("cuda"):
            torch.cuda.empty_cache()

    if errors:
        raise errors[0]
    if pipe_errors:
        raise RuntimeError(
            format_ffmpeg_pipe_error(dst, args.encoder, rc, stderr_tail, exc=pipe_errors[0])
        ) from pipe_errors[0]
    if rc != 0:
        raise RuntimeError(format_ffmpeg_pipe_error(dst, args.encoder, rc, stderr_tail))
    if stats["written"] == 0:
        if dst.exists():
            with contextlib.suppress(OSError):
                dst.unlink()
        return 0, stats["decoded"], stats["scene_cuts"]
    return stats["written"], stats["decoded"], stats["scene_cuts"]


def add_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default=None, help="最终输出（分片模式下为本分片的 part 文件）")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--segment", type=float, default=60.0, help="每段秒数（断点续跑粒度）")
    ap.add_argument(
        "--target-fps",
        type=float,
        default=0.0,
        help="目标帧率（支持非整数倍，如 60 可将 24fps→60fps；默认 0 表示 2× 倍频）",
    )
    ap.add_argument("--shard", default="0/1", help="分片 k/N：按段号连续区间均分")
    ap.add_argument("--merge-parts", default=None, help="逗号分隔多个 workdir，按段号顺序合并")
    ap.add_argument("--model", default=str(default_rife_model()))
    ap.add_argument("--device", default="auto", help="推理设备：auto / mps / cuda:0 / cpu")
    ap.add_argument(
        "--dtype",
        choices=["auto", "fp16", "fp32"],
        default="auto",
        help="推理精度（MPS/CUDA 默认 fp16，CPU 默认 fp32）",
    )
    ap.add_argument(
        "--batch",
        type=int,
        default=0,
        help="一次前向的帧对数（0=自动：4K 用 4，5K 及以上用 2，其余用 8）",
    )
    ap.add_argument("--chunk", type=int, default=32, help="一次搬上 GPU 的帧数")
    ap.add_argument(
        "--scene-threshold",
        type=float,
        default=0.25,
        help="切镜检测阈值 0~1（默认 0.25，硬切时复用原帧防鬼影；0 关闭）",
    )
    ap.add_argument(
        "--encoder",
        choices=list(VFI_ENCODERS),
        default="libx264",
        help="段编码器（默认 libx264，也可用 *_videotoolbox / *_nvenc 硬件编码）",
    )
    ap.add_argument("--crf", type=int, default=16, help="libx264/libx265/nvenc 的质量参数（越小画质越高）")
    ap.add_argument(
        "--preset", default="veryfast", help="编码器预设（如 veryfast/fast/medium 或 nvenc p1~p7）"
    )
    ap.add_argument(
        "--quality",
        "-q",
        type=int,
        default=75,
        help="VideoToolbox 编码器质量 1~100（仅 *_videotoolbox 生效，越大越好）",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧（基准测试用）")
    ap.add_argument("--only", type=int, default=-1, help="只跑第 N 段（从 0 开始）")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--keep-segments", action="store_true")
    ap.add_argument("--benchmark", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--ffprobe", default=None)
    ap.add_argument(
        "--keyframe-align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="段边界对齐关键帧（解码更准；关掉则按名义段长切）",
    )
    return ap


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MediaBoost RIFE 2x 批处理补帧（MPS/CUDA/CPU 异步流水线）")
    return add_arguments(ap)


def run_vfi(args: argparse.Namespace) -> None:
    ensure_utf8_stdio()
    install_termination_handlers()

    ffmpeg = find_binary("ffmpeg", args.ffmpeg)
    ffprobe = find_binary("ffprobe", args.ffprobe)
    assert ffmpeg and ffprobe

    src = Path(args.input).expanduser()
    if not src.exists():
        sys.exit(f"源文件不存在: {src}")
    stem = sanitize_name(src.stem, max_len=20)
    workdir = Path(args.workdir).expanduser() if args.workdir else default_work_dir("rife") / stem

    # ---- 分片合并模式（不需要加载 PyTorch / 模型；一次性无损合入源音轨）
    if args.merge_parts:
        parts: list[Path] = []
        part_manifests: list[dict] = []
        for d_str in args.merge_parts.split(","):
            d = Path(d_str.strip()).expanduser()
            mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            part = mf.get("part")
            if not part or not Path(part).exists():
                sys.exit(f"{d} 还没有 part 文件（分片未跑完？）")
            parts.append(Path(part))
            part_manifests.append(mf)
        out = Path(args.out).expanduser() if args.out else workdir / f"{src.stem}_60fps.mp4"
        src_info = probe_video_full(ffprobe, src)
        video_only = workdir / "_merged_video.mp4"
        print(f"合并 {len(parts)} 个分片并无损合入音轨 …", flush=True)
        concat_videos(parts, video_only, workdir / "concat_parts.txt", ffmpeg)
        try:
            with atomic_output(out) as tmp_out:
                if src_info["has_audio"]:
                    mux_audio(video_only, src, tmp_out, ffmpeg, copy_audio=True)
                else:
                    remux_faststart(video_only, tmp_out, ffmpeg)
        finally:
            if video_only.exists():
                with contextlib.suppress(OSError):
                    video_only.unlink()
        print(f"完成: {out}  ({out.stat().st_size / 2**30:.2f} GB)", flush=True)
        if not args.keep_segments:
            for mf in part_manifests:
                for seg in mf.get("segments", []):
                    p = Path(seg["out"]) if seg.get("out") else None
                    if p and p.exists():
                        with contextlib.suppress(OSError):
                            p.unlink()
        return

    mapped_enc = normalize_vfi_encoder(args.encoder)
    if mapped_enc != args.encoder:
        print(f"提示：当前平台不支持 {args.encoder}，自动切换为 {mapped_enc}", flush=True)
        args.encoder = mapped_enc

    import torch

    from mediaboost.models.ifnet import load_rife_model

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    torch.set_num_threads(args.threads)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = args.benchmark

    model_path = Path(args.model).expanduser()
    is_vt = args.encoder.endswith("_videotoolbox")
    try:
        info = probe(src, ffprobe, target_fps=args.target_fps)
    except ValueError as exc:
        sys.exit(str(exc))

    manifest_params = {
        "segment": args.segment,
        "model": str(model_path.resolve()) if model_path.exists() else str(model_path),
        "encoder": args.encoder,
        "crf": None if is_vt else args.crf,
        "preset": None if is_vt else args.preset,
        "quality": args.quality if is_vt else None,
        "scene_threshold": args.scene_threshold,
        "limit": args.limit,
        "keyframe_align": args.keyframe_align,
    }
    if args.target_fps > 0:
        manifest_params["target_fps"] = format_rate(info["out_fps_frac"])
    manifest = Manifest(workdir / "manifest.json", src, manifest_params)
    if manifest.rebuilt:
        print("参数变了或清单损坏，重建补帧计划", flush=True)

    total = args.limit or info["frames"]
    cspace = (info.get("color") or {}).get("space") or "auto"
    eff_batch = resolve_vfi_batch(args.batch, info["W"], info["H"])
    print(
        f"源 {info['W']}x{info['H']} {format_rate(info['fps_frac'])}→{format_rate(info['out_fps_frac'])}fps "
        f"{total} 帧（{total / info['fps']:.1f}s），音频={info['has_audio']}，色彩={cspace}，"
        f"设备={device}({dtype})，batch={eff_batch}，切镜阈值={args.scene_threshold}",
        flush=True,
    )

    if not manifest.segs():
        kfs = (
            keyframe_indices(src, info["fps"], ffprobe, start_time=info["start_time"])
            if args.keyframe_align
            else []
        )
        if kfs:
            print(f"关键帧 {len(kfs)} 个，段边界对齐关键帧（首个 {kfs[0]} / 末个 {kfs[-1]}）", flush=True)
        segs = plan_segments(total, info["fps"], args.segment, kfs)
        for i, s in enumerate(segs):
            s["i"] = i
            s["out"] = str(workdir / "segments" / f"out_{i:04d}.mp4")
            s["status"] = "pending"
        manifest.data["segments"] = segs
        manifest.save()
    segs = manifest.segs()
    (workdir / "segments").mkdir(parents=True, exist_ok=True)

    if args.status:
        done = sum(1 for s in segs if is_segment_ready(s))
        print(f"段数 {len(segs)}，已完成 {done}")
        view: list = segs[:5] + ["…"] + segs[-5:] if len(segs) > 10 else list(segs)
        for s in view:
            if isinstance(s, dict):
                print(f"  #{s['i']:4d}  帧[{s['a']},{s['b']}]  {s['status']}")
            else:
                print(f"  {s}")
        return

    k, shard_n = (0, 1) if args.only >= 0 else parse_shard(args.shard)
    selected = select_shard_segments(segs, args.shard, only=args.only)
    if not selected:
        print(f"分片 {k}/{shard_n}：没有分配到段（总段数 {len(segs)} < 分片数），本分片空跑", flush=True)
        return
    if shard_n > 1:
        print(
            f"分片 {k}/{shard_n}：负责 {len(selected)} 段（#{selected[0]['i']}…#{selected[-1]['i']}）"
            f" 帧 {selected[0]['a']}…{selected[-1]['b']}",
            flush=True,
        )

    todo = [s for s in selected if not is_segment_ready(s) and s.get("status") != "skipped_eof"]
    out_fps_tag = int(round(float(info["out_fps_frac"])))
    out = Path(args.out).expanduser() if args.out else workdir / f"{src.stem}_{out_fps_tag}fps.mp4"

    if not todo:
        print("本分片已全部完成" + (f"，结果在 {out}" if out.exists() else ""), flush=True)
        if out.exists():
            if manifest.data.get("part") != str(out):
                manifest.data["part"] = str(out)
                manifest.save()
            return
    else:
        t_load = time.time()
        try:
            model = load_rife_model(model_path, device, dtype)
        except FileNotFoundError as exc:
            sys.exit(str(exc))
        print(f"模型加载 {time.time() - t_load:.2f}s；待跑 {len(todo)}/{len(selected)} 段", flush=True)
        t_all = time.time()
        total_todo_frames = sum(s["n"] for s in todo)
        done_frames = 0
        total_cuts = 0
        already_done = len(selected) - len(todo)
        for idx_in_todo, s in enumerate(todo, 1):
            t0 = time.time()
            n_out, n_in, n_cuts = process_segment(
                model, src, Path(s["out"]), s, info, args, ffmpeg, device, dtype
            )
            dt = time.time() - t0
            s["status"] = "done" if n_out > 0 else "skipped_eof"
            s["frames_out"] = n_out
            s["frames_in"] = n_in
            s["scene_cuts"] = n_cuts
            done_frames += max(n_in, 1)
            total_cuts += n_cuts
            elapsed = time.time() - t_all
            avg_sec_per_frame = elapsed / max(done_frames, 1)
            rem_frames = max(0, total_todo_frames - done_frames)
            eta_str = fmt_eta(rem_frames * avg_sec_per_frame)
            ms_per_f = 1000.0 * dt / max(n_in, 1)
            cut_note = f"  切镜={n_cuts}" if n_cuts else ""
            tail_note = "" if n_in == s["n"] else f"  (片尾 {n_in}/{s['n']} 帧)"
            print(
                f"  #{s['i']:4d} [{already_done + idx_in_todo}/{len(selected)}] "
                f"帧[{s['a']},{s['b']}] → {n_out} 帧  {dt:.1f}s ({ms_per_f:.1f}ms/帧)"
                f"  ETA {eta_str}{cut_note}{tail_note}",
                flush=True,
            )
            if n_in < s["n"]:
                mark_eof_remaining(selected, after_index=s["i"])
                manifest.save()
                break
            manifest.save()
        total_dt = time.time() - t_all
        print(
            f"本分片完成，用时 {total_dt:.1f}s（均速 {1000.0 * total_dt / max(done_frames, 1):.1f} ms/输入帧"
            + (f"，共跳过切镜 {total_cuts} 帧" if total_cuts else "")
            + "）",
            flush=True,
        )

    unresolved = [s for s in selected if not is_segment_ready(s) and s.get("status") != "skipped_eof"]
    files = [Path(s["out"]) for s in selected if is_segment_ready(s) and s.get("frames_out")]
    if unresolved or not files:
        print(f"还有 {len(unresolved)} 段没跑完，先不拼接", flush=True)
        return

    if shard_n > 1:
        print("注意：这是本分片的纯视频 part 文件，全部分片跑完后用 --merge-parts 合并并合入音轨", flush=True)
        with atomic_output(out) as tmp_out:
            concat_videos(files, tmp_out, workdir / f"concat_{k}.txt", ffmpeg)
    else:
        video_only = workdir / f"_video_{shard_n}_{k}.mp4"
        concat_videos(files, video_only, workdir / f"concat_{k}.txt", ffmpeg)
        try:
            with atomic_output(out) as tmp_out:
                if info["has_audio"]:
                    if args.only < 0 and not args.limit:
                        mux_audio(video_only, src, tmp_out, ffmpeg, copy_audio=True)
                    else:
                        mux_audio(
                            video_only,
                            src,
                            tmp_out,
                            ffmpeg,
                            copy_audio=False,
                            start=selected[0]["a"] / info["fps"],
                            dur=(selected[-1]["b"] - selected[0]["a"] + 1) / info["fps"],
                        )
                else:
                    remux_faststart(video_only, tmp_out, ffmpeg)
        finally:
            if video_only.exists():
                with contextlib.suppress(OSError):
                    video_only.unlink()

    manifest.data["part"] = str(out)
    manifest.save()
    print(f"完成: {out}  ({out.stat().st_size / 2**30:.2f} GB)", flush=True)

    if not args.keep_segments and shard_n == 1:
        for s in selected:
            p = Path(s["out"]) if s.get("out") else None
            if p and p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_vfi(args)


if __name__ == "__main__":
    main()
