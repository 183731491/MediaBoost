"""Cross-platform AI video super-resolution engine (Spandrel fast AI + SeedVR2 diffusion)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from mediaboost.config import (
    default_comfy_dir,
    default_seedvr2_model,
    default_seedvr2_vae,
    default_upscale_model,
    default_work_dir,
    ensure_utf8_stdio,
    find_binary,
    install_termination_handlers,
    project_root,
    resolve_comfy_python,
    sanitize_name,
)
from mediaboost.manifest import Manifest, is_segment_ready, parse_shard, select_shard_segments
from mediaboost.media import (
    PipeStderrCollector,
    atomic_output,
    concat_videos,
    count_frames,
    fmt_eta,
    format_ffmpeg_pipe_error,
    format_rate,
    mux_audio,
    probe_video_full,
    remux_faststart,
)
from mediaboost.vfi import (
    decode_from,
    has_nvidia_gpu,
    mark_eof_remaining,
    probe,
    resolve_device,
    resolve_dtype,
)

LEGACY_ENCODER_MAP = {
    "hevc_nvenc": "hevc_videotoolbox",
    "h264_nvenc": "h264_videotoolbox",
}

_NVENC_PRESET_MAP = {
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

ENGINE_CHOICES: tuple[str, ...] = ("spandrel", "seedvr2")
COLOR_FIX_CHOICES: tuple[str, ...] = ("lab", "wavelet", "adain", "none")


def is_vt_encoder(encoder: str) -> bool:
    return encoder.endswith("_videotoolbox")


def is_nvenc_encoder(encoder: str) -> bool:
    return encoder.endswith("_nvenc")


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


def compute_output_dims(
    in_w: int,
    in_h: int,
    scale: float,
    width: int = 0,
    height: int = 0,
) -> tuple[int, int]:
    """Compute even output dimensions, preserving aspect ratio when only one side is given."""
    if width > 0 and height > 0:
        return width, height
    if width > 0:
        out_h = max(2, int(round(in_h * (width / in_w) / 2)) * 2) if in_w > 0 else height
        return width, out_h
    if height > 0:
        out_w = max(2, int(round(in_w * (height / in_h) / 2)) * 2) if in_h > 0 else width
        return out_w, height
    out_w = max(2, int(round(in_w * scale / 2)) * 2)
    out_h = max(2, int(round(in_h * scale / 2)) * 2)
    return out_w, out_h


def align_seedvr2_frames(n: int) -> int:
    """Round frame count up to a valid SeedVR2 4k+1 length (1, 5, 9, 13, ...)."""
    if n <= 1:
        return 1
    if n <= 5:
        return 5
    return ((n - 1 + 3) // 4) * 4 + 1


def plan_sr_segments(
    total_frames: int,
    segment_frames: int = 41,
    overlap: int = 4,
) -> list[dict]:
    """Plan checkpointed SeedVR2 segments with leading temporal warmup overlap."""
    if total_frames <= 0:
        return []
    seg_len = align_seedvr2_frames(max(1, segment_frames))
    ov = 0 if seg_len <= 1 else max(0, min(overlap, seg_len - 1))
    step = max(1, seg_len - ov)

    segs: list[dict] = []
    a = 0
    idx = 0
    while a < total_frames:
        if idx == 0:
            b = min(seg_len - 1, total_frames - 1)
            decode_a = 0
        else:
            b = min(a + step - 1, total_frames - 1)
            decode_a = max(0, a - ov)
        trim_head = a - decode_a
        decode_n = b - decode_a + 1
        segs.append(
            {
                "i": idx,
                "a": a,
                "b": b,
                "n": b - a + 1,
                "decode_a": decode_a,
                "decode_n": decode_n,
                "trim_head": trim_head,
                "status": "pending",
            }
        )
        a = b + 1
        idx += 1
    return segs


def plan_spandrel_segments(total_frames: int, fps: float, segment_sec: float = 30.0) -> list[dict]:
    """Plan disjoint checkpointed frame segments for per-frame Spandrel AI upscaling."""
    if total_frames <= 0:
        return []
    seg_len = max(1, int(round(segment_sec * fps)))
    segs: list[dict] = []
    a = 0
    idx = 0
    while a < total_frames:
        b = min(a + seg_len - 1, total_frames - 1)
        segs.append({"i": idx, "a": a, "b": b, "n": b - a + 1, "status": "pending"})
        a = b + 1
        idx += 1
    return segs


def _segment_encode_cmd(
    ffmpeg: str,
    out_w: int,
    out_h: int,
    fps_frac: Fraction,
    color: dict[str, str | None] | None,
    dst: Path,
    args,
) -> list[str]:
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
        f"{out_w}x{out_h}",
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

    cmd += ["-c:v", args.encoder]
    if is_vt_encoder(args.encoder):
        cmd += ["-q:v", str(args.quality), "-pix_fmt", "yuv420p"]
        if args.preset in ("fast", "ultrafast", "p1"):
            cmd += ["-prio_speed", "true"]
        if args.encoder == "hevc_videotoolbox":
            cmd += ["-tag:v", "hvc1", "-profile:v", "main"]
    elif is_nvenc_encoder(args.encoder):
        nv_preset = _NVENC_PRESET_MAP.get(args.preset, args.preset)
        cmd += ["-preset", nv_preset, "-rc", "vbr", "-cq", str(args.crf), "-b:v", "0", "-pix_fmt", "yuv420p"]
        if args.encoder == "hevc_nvenc":
            cmd += ["-tag:v", "hvc1"]
    else:
        preset = "medium" if args.preset == "auto" else args.preset
        cmd += ["-preset", preset, "-crf", str(args.crf), "-pix_fmt", "yuv420p"]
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


# ==============================================================================
# Engine 1: Spandrel (RealPLKSR / SPAN / Compact / ESRGAN / SwinIR / 42 arches)
# ==============================================================================


def _load_spandrel_model(model_path: Path, device: str, dtype):
    import spandrel
    import torch

    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到 AI 超分模型权重: {model_path}\n"
            "请通过 --model 或环境变量 MEDIABOOST_UPSCALE_MODEL 指定 .safetensors / .pth 权重路径。"
        )
    desc = spandrel.ModelLoader(device=torch.device("cpu")).load_from_file(str(model_path))
    if not isinstance(desc, spandrel.ImageModelDescriptor):
        raise ValueError(f"不支持的模型类型（需要图像超分模型）: {type(desc).__name__}")
    eff_dtype = dtype
    if eff_dtype == torch.float16 and not desc.supports_half:
        eff_dtype = torch.float32
    desc.model.eval().to(device=device, dtype=eff_dtype)
    return desc, eff_dtype


def infer_spandrel_batch(
    model,
    batch_nchw,
    *,
    model_scale: int,
    tile_size: int = 0,
    tile_overlap: int = 32,
    multiple_of: int = 1,
):
    """Run Spandrel SR model on an NCHW batch with optional overlap-and-crop tiling."""
    import torch
    import torch.nn.functional as F

    def _run_padded(x):
        _, _, h, w = x.shape
        pad_h = (multiple_of - h % multiple_of) % multiple_of if multiple_of > 1 else 0
        pad_w = (multiple_of - w % multiple_of) % multiple_of if multiple_of > 1 else 0
        if pad_h or pad_w:
            mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
            y = model(x_in)
            return y[:, :, : h * model_scale, : w * model_scale]
        return model(x)

    bsz, ch, height, width = batch_nchw.shape
    if tile_size <= 0 or (height <= tile_size and width <= tile_size):
        return _run_padded(batch_nchw)

    ov = max(0, min(tile_overlap, tile_size // 2))
    out = torch.empty(
        (bsz, ch, height * model_scale, width * model_scale),
        device=batch_nchw.device,
        dtype=batch_nchw.dtype,
    )
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        in_y0 = max(0, y0 - ov)
        in_y1 = min(height, y1 + ov)
        crop_y0 = (y0 - in_y0) * model_scale
        crop_y1 = (y1 - in_y0) * model_scale
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            in_x0 = max(0, x0 - ov)
            in_x1 = min(width, x1 + ov)
            crop_x0 = (x0 - in_x0) * model_scale
            crop_x1 = (x1 - in_x0) * model_scale
            tile_out = _run_padded(batch_nchw[:, :, in_y0:in_y1, in_x0:in_x1])
            out[:, :, y0 * model_scale : y1 * model_scale, x0 * model_scale : x1 * model_scale] = tile_out[
                :, :, crop_y0:crop_y1, crop_x0:crop_x1
            ]
    return out


def process_spandrel_segment(
    desc,
    src: Path,
    dst: Path,
    seg: dict,
    info: dict,
    args,
    ffmpeg: str,
    device: str,
    dtype,
) -> tuple[int, int]:
    """3-stage async Spandrel AI upscale pipeline: PyAV decode -> GPU SR -> FFmpeg encode."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    model = desc.model
    model_scale = int(desc.scale)
    multiple_of = int(getattr(desc.size_requirements, "multiple_of", 1) or 1)
    out_w, out_h = args.out_w, args.out_h
    non_blocking = device.startswith("cuda")
    batch_sz = max(1, args.batch)
    tile_size = args.spandrel_tile
    tile_overlap = args.spandrel_overlap

    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        _segment_encode_cmd(ffmpeg, out_w, out_h, info["fps_frac"], info.get("color"), dst, args),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stderr is not None
    stderr_collector = PipeStderrCollector(proc.stderr)

    dec_q: queue.Queue = queue.Queue(maxsize=2)
    enc_q: queue.Queue = queue.Queue(maxsize=3)
    stop_ev = threading.Event()
    errors: list[BaseException] = []
    pipe_errors: list[BaseException] = []
    stats = {"decoded": 0, "written": 0}
    start_time = info.get("start_time", 0.0)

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
        try:
            for fr in decode_from(src, seg["a"], info["fps"], seg["n"], start_time=start_time):
                if stop_ev.is_set():
                    return
                stats["decoded"] += 1
                buf.append(fr)
                if len(buf) >= batch_sz:
                    if not put_safe(dec_q, buf):
                        return
                    buf = []
            if buf and not stop_ev.is_set():
                put_safe(dec_q, buf)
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

    t_dec = threading.Thread(target=decoder_worker, name="sr-decoder", daemon=True)
    t_enc = threading.Thread(target=encoder_worker, name="sr-encoder", daemon=True)
    t_dec.start()
    t_enc.start()

    try:
        with torch.inference_mode():
            while not stop_ev.is_set():
                ok, blk = get_safe(dec_q)
                if not ok or blk is None:
                    break
                arr = np.stack(blk)
                t = torch.from_numpy(arr).to(device, non_blocking=non_blocking)
                x = t.permute(0, 3, 1, 2).float().div_(255.0).to(dtype)
                y = infer_spandrel_batch(
                    model,
                    x,
                    model_scale=model_scale,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    multiple_of=multiple_of,
                )
                if y.shape[2] != out_h or y.shape[3] != out_w:
                    y = F.interpolate(
                        y.float(),
                        size=(out_h, out_w),
                        mode="bicubic",
                        align_corners=False,
                        antialias=(not device.startswith("mps")),
                    )
                out_np = (
                    y.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                )
                if not put_safe(enc_q, list(out_np)):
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
        return 0, stats["decoded"]
    return stats["written"], stats["decoded"]


# ==============================================================================
# Engine 2: SeedVR2 (Headless ComfyUI core — 1-step diffusion restoration)
# ==============================================================================


def _can_import_seedvr2(comfy_dir: Path) -> bool:
    comfy_str = str(comfy_dir)
    if comfy_str not in sys.path:
        sys.path.insert(0, comfy_str)
    try:
        import av  # noqa: F401
        import comfy.sd  # noqa: F401
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        from comfy_extras.nodes_seedvr import SeedVR2Preprocess  # noqa: F401

        return True
    except Exception:
        return False


def _reexec_in_comfy_python(comfy_dir: Path, comfy_py: str) -> None:
    """Delegate current CLI invocation to ComfyUI's Python environment when needed."""
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        MEDIABOOST_SR_IN_COMFY_PY="1",
    )
    src_dir = project_root() / "src"
    if src_dir.is_dir():
        existing = env.get("PYTHONPATH", "")
        src_str = str(src_dir)
        if src_str not in existing.split(os.pathsep):
            env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
    env["MEDIABOOST_COMFY_DIR"] = str(comfy_dir)
    argv = sys.argv[1:]
    if argv and argv[0] == "upscale":
        argv = argv[1:]
    cmd = [comfy_py, "-m", "mediaboost.upscale", *argv]
    proc = subprocess.Popen(cmd, env=env)
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        with contextlib.suppress(OSError):
            proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)
        raise
    sys.exit(rc)


def _install_mps_fast_conv3d() -> None:
    """Decompose MPS F.conv3d into exact contiguous F.conv2d sums (~3.5x faster on Apple Silicon)."""
    import torch.nn.functional as F

    if getattr(F.conv3d, "_mediaboost_mps_fast", False):
        return
    orig_conv3d = F.conv3d

    def _mps_fast_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if input.device.type != "mps" or groups != 1 or isinstance(padding, str):
            return orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
        st, sh, sw = (stride, stride, stride) if isinstance(stride, int) else stride
        pt, ph, pw = (padding, padding, padding) if isinstance(padding, int) else padding
        dt, dh, dw = (dilation, dilation, dilation) if isinstance(dilation, int) else dilation
        if dt != 1:
            return orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
        if pt:
            input = F.pad(input, (0, 0, 0, 0, pt, pt))
        b, c, t, h, w_in = input.shape
        kt = weight.shape[2]
        t_out = (t - kt) // st + 1
        if t_out <= 0:
            return orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
        out = None
        for k in range(kt):
            xk = (
                input[:, :, k : k + t_out * st : st]
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .reshape(b * t_out, c, h, w_in)
            )
            wk = weight[:, :, k].contiguous()
            yk = F.conv2d(
                xk, wk, bias=bias if k == 0 else None, stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw)
            )
            out = yk if out is None else out.add_(yk)
        assert out is not None
        return (
            out.reshape(b, t_out, weight.shape[0], out.shape[2], out.shape[3])
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )

    _mps_fast_conv3d._mediaboost_mps_fast = True  # type: ignore[attr-defined]
    F.conv3d = _mps_fast_conv3d  # type: ignore[assignment]


def _load_seedvr2_runtime(comfy_dir: Path, model_path: Path, vae_path: Path) -> dict:
    """Load ComfyUI SeedVR2 UNET, EMA VAE, and official nodes headlessly."""
    comfy_str = str(comfy_dir)
    if comfy_str not in sys.path:
        sys.path.insert(0, comfy_str)

    _install_mps_fast_conv3d()

    import comfy.model_management
    import comfy.sd
    import comfy.utils
    import nodes
    from comfy_extras.nodes_seedvr import (
        SeedVR2Conditioning,
        SeedVR2PostProcessing,
        SeedVR2Preprocess,
        SeedVR2TemporalChunk,
        SeedVR2TemporalMerge,
    )

    comfy.utils.PROGRESS_BAR_ENABLED = False

    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到 SeedVR2 模型权重: {model_path}\n"
            "请通过 --model 或环境变量 MEDIABOOST_SEEDVR2_MODEL 指定（如 seedvr2_7b_int8_convrot.safetensors）。"
        )
    if not vae_path.exists():
        raise FileNotFoundError(
            f"找不到 SeedVR2 VAE 权重: {vae_path}\n"
            "请通过 --vae 或环境变量 MEDIABOOST_SEEDVR2_VAE 指定（如 seedvr2_ema_vae_fp16.safetensors）。"
        )

    model = comfy.sd.load_diffusion_model(str(model_path), model_options={})
    vae_sd, vae_meta = comfy.utils.load_torch_file(str(vae_path), return_metadata=True)
    vae = comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)
    vae.throw_exception_if_invalid()

    return {
        "model": model,
        "vae": vae,
        "nodes": nodes,
        "model_management": comfy.model_management,
        "vae_encoder": nodes.VAEEncodeTiled(),
        "vae_decoder": nodes.VAEDecodeTiled(),
        "SeedVR2Preprocess": SeedVR2Preprocess,
        "SeedVR2TemporalChunk": SeedVR2TemporalChunk,
        "SeedVR2Conditioning": SeedVR2Conditioning,
        "SeedVR2TemporalMerge": SeedVR2TemporalMerge,
        "SeedVR2PostProcessing": SeedVR2PostProcessing,
    }


def _resize_frames_rgb(frames_np: list, out_w: int, out_h: int):
    import numpy as np
    import torch
    import torch.nn.functional as F

    total = len(frames_np)
    in_h, in_w = frames_np[0].shape[:2]
    if in_h == out_h and in_w == out_w:
        arr = np.stack(frames_np)
        return torch.from_numpy(arr).float().div_(255.0)

    out = torch.empty((total, out_h, out_w, 3), dtype=torch.float32)
    batch = 16
    for start in range(0, total, batch):
        arr = np.stack(frames_np[start : start + batch])
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
        resized = F.interpolate(t, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True)
        out[start : start + len(arr)] = resized.clamp_(0.0, 1.0).permute(0, 2, 3, 1)
    return out


def _encode_frames_to_mp4(
    frames_bhwc,
    ffmpeg: str,
    out_w: int,
    out_h: int,
    fps_frac: Fraction,
    color: dict[str, str | None] | None,
    dst: Path,
    args,
) -> int:
    import numpy as np
    import torch

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = _segment_encode_cmd(ffmpeg, out_w, out_h, fps_frac, color, dst, args)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    stderr_collector = PipeStderrCollector(proc.stderr)
    written = 0
    try:
        for i in range(frames_bhwc.shape[0]):
            frame_u8 = frames_bhwc[i].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
            buf = frame_u8 if frame_u8.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame_u8)
            proc.stdin.write(buf)
            written += 1
        proc.stdin.close()
        rc = proc.wait()
    except OSError as exc:
        with contextlib.suppress(Exception):
            proc.stdin.close()
        rc = proc.poll()
        if rc is None:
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
        stderr_tail = stderr_collector.text()
        raise RuntimeError(format_ffmpeg_pipe_error(dst, args.encoder, rc, stderr_tail, exc=exc)) from exc
    except BaseException:
        with contextlib.suppress(Exception):
            proc.stdin.close()
        with contextlib.suppress(Exception):
            proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)
        raise
    stderr_tail = stderr_collector.text()
    if rc != 0:
        raise RuntimeError(format_ffmpeg_pipe_error(dst, args.encoder, rc, stderr_tail))
    return written


def process_seedvr2_segment(
    runtime: dict,
    src: Path,
    dst: Path,
    seg: dict,
    info: dict,
    args,
    ffmpeg: str,
) -> tuple[int, int]:
    """Decode, run SeedVR2 1-step diffusion upscale, strip warmup frames, and encode segment."""
    import torch

    t_stage = time.time()
    frames_np = list(
        decode_from(
            src,
            seg["decode_a"],
            info["fps"],
            seg["decode_n"],
            start_time=info.get("start_time", 0.0),
        )
    )
    n_decoded = len(frames_np)
    trim_head = seg.get("trim_head", 0)
    if n_decoded <= trim_head:
        return 0, n_decoded

    resized = _resize_frames_rgb(frames_np, args.out_w, args.out_h)
    del frames_np
    t_resize = time.time() - t_stage

    model = runtime["model"]
    vae = runtime["vae"]
    nodes = runtime["nodes"]
    mm = runtime["model_management"]

    with torch.inference_mode():
        t0 = time.time()
        padded = runtime["SeedVR2Preprocess"].execute(resized).result[0]
        (encoded_latent,) = runtime["vae_encoder"].encode(
            vae,
            padded,
            args.tile_size,
            args.tile_overlap,
            temporal_size=args.vae_temporal_size,
            temporal_overlap=args.vae_temporal_overlap,
        )
        del padded
        t_vae_enc = time.time() - t0
        print(
            f"    ↳ #{seg['i']} 预处理 {t_resize:.1f}s | VAE编码 {t_vae_enc:.1f}s "
            f"(latent={tuple(encoded_latent['samples'].shape)})",
            flush=True,
        )

        if args.chunk_frames > 0:
            chunk_mode = {
                "chunking_mode": "manual",
                "frames_per_chunk": align_seedvr2_frames(args.chunk_frames),
            }
        else:
            chunk_mode = {"chunking_mode": "auto"}

        chunks, eff_overlap = (
            runtime["SeedVR2TemporalChunk"]
            .execute(
                encoded_latent,
                args.temporal_overlap,
                chunk_mode,
            )
            .result
        )
        del encoded_latent

        t0 = time.time()
        sampled_chunks = []
        for chunk_idx, chunk_latent in enumerate(chunks):
            pos, neg = runtime["SeedVR2Conditioning"].execute(model, chunk_latent).result
            (sampled,) = nodes.common_ksampler(
                model,
                args.seed,
                1,
                1.0,
                "euler",
                "simple",
                pos,
                neg,
                chunk_latent,
                denoise=args.denoise,
            )
            sampled_chunks.append(sampled)
            del pos, neg
            if len(chunks) > 1 and chunk_idx + 1 < len(chunks):
                mm.soft_empty_cache()
        t_dit = time.time() - t0
        print(f"    ↳ #{seg['i']} DiT采样({len(chunks)}块) {t_dit:.1f}s", flush=True)

        merged_latent = runtime["SeedVR2TemporalMerge"].execute(sampled_chunks, [eff_overlap]).result[0]
        del sampled_chunks, chunks

        t0 = time.time()
        (decoded,) = runtime["vae_decoder"].decode(
            vae,
            merged_latent,
            args.tile_size,
            overlap=args.tile_overlap,
            temporal_size=args.vae_temporal_size,
            temporal_overlap=args.vae_temporal_overlap,
        )
        del merged_latent
        t_vae_dec = time.time() - t0

        t0 = time.time()
        post = runtime["SeedVR2PostProcessing"].execute(decoded, resized, args.color_fix).result[0]
        del decoded, resized
        t_post = time.time() - t0
        print(
            f"    ↳ #{seg['i']} VAE解码 {t_vae_dec:.1f}s | 色彩校正({args.color_fix}) {t_post:.1f}s",
            flush=True,
        )

    valid = post[trim_head:n_decoded]
    out_h, out_w = int(valid.shape[1]), int(valid.shape[2])
    n_written = _encode_frames_to_mp4(
        valid,
        ffmpeg,
        out_w,
        out_h,
        info["fps_frac"],
        info.get("color"),
        dst,
        args,
    )
    del post, valid
    mm.soft_empty_cache()
    return n_written, n_decoded - trim_head


# ==============================================================================
# CLI & Orchestration
# ==============================================================================


def add_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument(
        "--engine",
        choices=list(ENGINE_CHOICES),
        default="spandrel",
        help="AI 超分引擎：spandrel（默认，高速独立 RealPLKSR/SPAN/ESRGAN）或 seedvr2（单步扩散精修）",
    )
    ap.add_argument("--scale", type=float, default=2.0, help="放大倍数（默认 2.0 → 720p→1440p / 1080p→4K）")
    ap.add_argument("--width", type=int, default=0, help="指定输出宽（覆盖 --scale，未传高时等比计算）")
    ap.add_argument("--height", type=int, default=0, help="指定输出高（覆盖 --scale，未传宽时等比计算）")
    ap.add_argument("--model", default=None, help="超分模型权重路径（按 --engine 自动发现）")
    # Spandrel 参数
    ap.add_argument("--device", default="auto", help="Spandrel 推理设备：auto / mps / cuda:0 / cpu")
    ap.add_argument("--dtype", choices=["auto", "fp16", "fp32"], default="auto", help="Spandrel 推理精度")
    ap.add_argument("--batch", type=int, default=2, help="Spandrel 单批推理帧数（默认 2）")
    ap.add_argument("--segment", type=float, default=30.0, help="Spandrel 断点分段秒数（默认 30s）")
    ap.add_argument(
        "--spandrel-tile",
        type=int,
        default=0,
        help="Spandrel 空间瓦片尺寸（0=整帧直跑；显存紧张可设 512/640）",
    )
    ap.add_argument("--spandrel-overlap", type=int, default=32, help="Spandrel 空间瓦片重叠像素（默认 32）")
    ap.add_argument("--threads", type=int, default=4)
    # SeedVR2 参数
    ap.add_argument("--vae", default=None, help="SeedVR2 EMA VAE 路径（默认自动发现）")
    ap.add_argument("--comfy-dir", default=None, help="ComfyUI 安装根目录（仅 seedvr2 需要）")
    ap.add_argument("--comfy-py", default=None, help="ComfyUI Python 路径（仅 seedvr2 需要）")
    ap.add_argument("--segment-frames", type=int, default=41, help="SeedVR2 每段帧数（4n+1，默认 41）")
    ap.add_argument("--seg-overlap", type=int, default=4, help="SeedVR2 段前时序预热重叠帧数（默认 4）")
    ap.add_argument("--chunk-frames", type=int, default=0, help="SeedVR2 显存分块帧数（0=自动）")
    ap.add_argument("--temporal-overlap", type=int, default=1, help="SeedVR2 Latent 时间块重叠（默认 1）")
    ap.add_argument(
        "--tile-size", type=int, default=1024, help="SeedVR2 VAE 空间分块尺寸（默认 1024；小显存可设 512）"
    )
    ap.add_argument("--tile-overlap", type=int, default=64, help="SeedVR2 VAE 空间分块重叠（默认 64）")
    ap.add_argument("--vae-temporal-size", type=int, default=64, help="SeedVR2 VAE 时间分块帧数（默认 64）")
    ap.add_argument("--vae-temporal-overlap", type=int, default=8, help="SeedVR2 VAE 时间分块重叠（默认 8）")
    ap.add_argument(
        "--color-fix",
        choices=list(COLOR_FIX_CHOICES),
        default="lab",
        help="SeedVR2 色彩校正：lab（最保真）/ wavelet / adain / none",
    )
    ap.add_argument("--seed", type=int, default=42, help="SeedVR2 随机种子")
    ap.add_argument("--denoise", type=float, default=1.0, help="SeedVR2 去噪强度")
    # 公共编码与分片参数
    ap.add_argument(
        "--encoder",
        default="auto",
        help="输出编码器：auto（macOS=hevc_videotoolbox, Windows/Linux=hevc_nvenc/libx265）",
    )
    ap.add_argument("--quality", "-q", type=int, default=65, help="VideoToolbox 质量 1~100（默认 65）")
    ap.add_argument("--preset", default="auto", help="编码预设（软编 medium/fast…、NVENC p1~p7）")
    ap.add_argument("--crf", "--cq", dest="crf", type=int, default=20, help="软编 CRF 或 NVENC CQ")
    ap.add_argument("--limit", type=int, default=0, help="仅试跑前 N 帧（用于快速预览画质与速度）")
    ap.add_argument("--shard", default="0/1", help="分片 k/N：按段号均衡划分")
    ap.add_argument("--merge-parts", default=None, help="逗号分隔多个 workdir，按段号顺序拼接")
    ap.add_argument("--only", type=int, default=-1, help="只跑第 N 段（从 0 开始）")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--keep-segments", action="store_true", help="完成后保留分段临时文件")
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--ffprobe", default=None)
    return ap


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MediaBoost 跨平台 AI 视频超分引擎（Spandrel 高速 / SeedVR2 精修）"
    )
    return add_arguments(ap)


def _finalize_upscale_output(
    *,
    selected: list[dict],
    manifest: Manifest,
    workdir: Path,
    src: Path,
    out: Path,
    info: dict,
    total: int,
    k: int,
    shard_n: int,
    ffmpeg: str,
    ffprobe: str,
    args: argparse.Namespace,
) -> None:
    unresolved = [s for s in selected if not is_segment_ready(s) and s.get("status") != "skipped_eof"]
    files = [Path(s["out"]) for s in selected if is_segment_ready(s) and s.get("frames_out")]
    if unresolved or not files:
        print(f"还有 {len(unresolved)} 段没跑完，先不拼接", flush=True)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    if shard_n > 1:
        with atomic_output(out) as tmp_out:
            concat_videos(files, tmp_out, workdir / f"concat_{k}.txt", ffmpeg)
        manifest.data["part"] = str(out)
        manifest.save()
        print(
            f"完分片: {out}  ({out.stat().st_size / 2**30:.2f} GB)；全部分片跑完后用 --merge-parts 合并",
            flush=True,
        )
        return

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
    got = count_frames(ffprobe, out)
    manifest.data["part"] = str(out)
    manifest.save()
    print(f"完成: {out}  ({out.stat().st_size / 2**30:.2f} GB)  帧数 {got} / 目标 {total}", flush=True)
    if not args.keep_segments:
        for s in selected:
            p = Path(s["out"]) if s.get("out") else None
            if p and p.exists():
                with contextlib.suppress(OSError):
                    p.unlink()


def _run_spandrel(
    args: argparse.Namespace, src: Path, workdir: Path, stem: str, ffmpeg: str, ffprobe: str
) -> None:
    import torch

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    torch.set_num_threads(args.threads)

    model_path = Path(args.model).expanduser() if args.model else default_upscale_model()
    info = probe(src, ffprobe, target_fps=0.0)
    args.out_w, args.out_h = compute_output_dims(info["W"], info["H"], args.scale, args.width, args.height)
    total = min(args.limit, info["frames"]) if args.limit > 0 else info["frames"]

    params = {
        "engine": "spandrel",
        "W": args.out_w,
        "H": args.out_h,
        "model": str(model_path.resolve()) if model_path.exists() else str(model_path),
        "segment": args.segment,
        "spandrel_tile": args.spandrel_tile,
        "spandrel_overlap": args.spandrel_overlap,
        "limit": args.limit,
        "encoder": args.encoder,
        "preset": args.preset,
        "quality": args.quality if is_vt_encoder(args.encoder) else None,
        "crf": None if is_vt_encoder(args.encoder) else args.crf,
    }
    manifest = Manifest(workdir / "manifest.json", src, params, version=4)
    if manifest.rebuilt:
        print("参数变了或清单损坏，重建 AI 超分计划", flush=True)

    q_desc = (
        f"q={args.quality}"
        if is_vt_encoder(args.encoder)
        else (
            f"cq={args.crf} preset={args.preset}"
            if is_nvenc_encoder(args.encoder)
            else f"crf={args.crf} preset={args.preset}"
        )
    )
    cspace = (info.get("color") or {}).get("space") or "auto"
    tile_desc = f"tile={args.spandrel_tile}" if args.spandrel_tile > 0 else "整帧"
    print(
        f"Spandrel AI 超分: 源 {info['W']}x{info['H']} {format_rate(info['fps_frac'])}fps {total} 帧 "
        f"→ 输出 {args.out_w}x{args.out_h}  模型={model_path.name}  设备={device}({dtype})  "
        f"{tile_desc}  色彩={cspace}  编码={args.encoder} {q_desc}",
        flush=True,
    )

    if not manifest.segs():
        segs = plan_spandrel_segments(total, info["fps"], segment_sec=args.segment)
        for s in segs:
            s["out"] = str(workdir / "segments" / f"sp_{s['i']:04d}.mp4")
        manifest.data["segments"] = segs
        manifest.save()
    segs = manifest.segs()
    (workdir / "segments").mkdir(parents=True, exist_ok=True)

    if args.status:
        done = sum(1 for s in segs if is_segment_ready(s))
        print(f"段数 {len(segs)}，已完成 {done}（{done / max(len(segs), 1) * 100:.1f}%）")
        view = segs[:3] + segs[-3:] if len(segs) > 6 else segs
        for s in view:
            print(f"  #{s['i']:4d} 帧[{s['a']},{s['b']}] {s['status']}")
        return

    k, shard_n = (0, 1) if args.only >= 0 else parse_shard(args.shard)
    selected = select_shard_segments(segs, args.shard, only=args.only)
    if not selected:
        print(f"分片 {k}/{shard_n}：没有分配到段（总段数 {len(segs)} < 分片数），本分片空跑", flush=True)
        return
    if shard_n > 1:
        print(
            f"分片 {k}/{shard_n}：{len(selected)} 段（#{selected[0]['i']}…#{selected[-1]['i']}）", flush=True
        )

    todo = [s for s in selected if not is_segment_ready(s) and s.get("status") != "skipped_eof"]
    out = Path(args.out).expanduser() if args.out else workdir / f"{stem}_{args.out_w}x{args.out_h}.mp4"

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
            desc, eff_dtype = _load_spandrel_model(model_path, device, dtype)
        except (FileNotFoundError, ValueError) as exc:
            sys.exit(str(exc))
        print(
            f"模型加载完成 ({time.time() - t_load:.2f}s，架构={desc.architecture.name}，原生={desc.scale}×，精度={eff_dtype})；"
            f"待跑 {len(todo)}/{len(selected)} 段",
            flush=True,
        )

        t_all = time.time()
        total_todo_frames = sum(s["n"] for s in todo)
        done_frames = 0
        already_done = len(selected) - len(todo)
        for idx_in_todo, s in enumerate(todo, 1):
            t0 = time.time()
            n_out, n_in = process_spandrel_segment(
                desc, src, Path(s["out"]), s, info, args, ffmpeg, device, eff_dtype
            )
            dt = time.time() - t0
            s["status"] = "done" if n_out > 0 else "skipped_eof"
            s["frames_out"] = n_out
            done_frames += max(n_out, 1)
            elapsed = time.time() - t_all
            eta_str = fmt_eta(max(0, total_todo_frames - done_frames) * (elapsed / max(done_frames, 1)))
            fps_speed = n_out / max(dt, 1e-6)
            print(
                f"  #{s['i']:4d} [{already_done + idx_in_todo}/{len(selected)}] "
                f"帧[{s['a']},{s['b']}] → {n_out} 帧  {dt:.1f}s ({1000.0 * dt / max(n_out, 1):.1f}ms/帧, {fps_speed:.2f}fps)"
                f"  ETA {eta_str}",
                flush=True,
            )
            if n_in < s["n"]:
                mark_eof_remaining(selected, after_index=s["i"])
                manifest.save()
                break
            manifest.save()
        total_dt = time.time() - t_all
        print(
            f"本分片完成，用时 {total_dt:.1f}s（均速 {done_frames / max(total_dt, 1e-6):.2f} fps，"
            f"{1000.0 * total_dt / max(done_frames, 1):.1f} ms/帧）",
            flush=True,
        )

    _finalize_upscale_output(
        selected=selected,
        manifest=manifest,
        workdir=workdir,
        src=src,
        out=out,
        info=info,
        total=total,
        k=k,
        shard_n=shard_n,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        args=args,
    )


def _run_seedvr2(
    args: argparse.Namespace, src: Path, workdir: Path, stem: str, ffmpeg: str, ffprobe: str
) -> None:
    comfy_dir = default_comfy_dir(args.comfy_dir)
    if comfy_dir is None or not (comfy_dir / "comfy" / "sd.py").exists():
        sys.exit(
            "找不到本机 ComfyUI 目录，无法加载 SeedVR2。\n"
            "请通过 --comfy-dir 或环境变量 MEDIABOOST_COMFY_DIR 指定 ComfyUI 根目录。"
        )

    if not _can_import_seedvr2(comfy_dir):
        if os.environ.get("MEDIABOOST_SR_IN_COMFY_PY") == "1":
            sys.exit(
                f"当前 Python ({sys.executable}) 无法导入 SeedVR2 依赖（torch / torchvision / av / comfy）。"
            )
        comfy_py = resolve_comfy_python(comfy_dir, args.comfy_py)
        _reexec_in_comfy_python(comfy_dir, comfy_py)
        return

    model_path = Path(args.model).expanduser() if args.model else default_seedvr2_model(comfy_dir)
    vae_path = Path(args.vae).expanduser() if args.vae else default_seedvr2_vae(comfy_dir)

    info = probe(src, ffprobe, target_fps=0.0)
    args.out_w, args.out_h = compute_output_dims(info["W"], info["H"], args.scale, args.width, args.height)
    total = min(args.limit, info["frames"]) if args.limit > 0 else info["frames"]
    seg_frames = align_seedvr2_frames(max(1, args.segment_frames))

    params = {
        "engine": "seedvr2",
        "W": args.out_w,
        "H": args.out_h,
        "model": str(model_path.resolve()) if model_path.exists() else str(model_path),
        "vae": str(vae_path.resolve()) if vae_path.exists() else str(vae_path),
        "segment_frames": seg_frames,
        "seg_overlap": args.seg_overlap,
        "chunk_frames": args.chunk_frames,
        "temporal_overlap": args.temporal_overlap,
        "tile_size": args.tile_size,
        "tile_overlap": args.tile_overlap,
        "color_fix": args.color_fix,
        "seed": args.seed,
        "denoise": args.denoise,
        "limit": args.limit,
        "encoder": args.encoder,
        "preset": args.preset,
        "quality": args.quality if is_vt_encoder(args.encoder) else None,
        "crf": None if is_vt_encoder(args.encoder) else args.crf,
    }
    manifest = Manifest(workdir / "manifest.json", src, params, version=4)
    if manifest.rebuilt:
        print("参数变了或清单损坏，重建 SeedVR2 超分计划", flush=True)

    q_desc = (
        f"q={args.quality}"
        if is_vt_encoder(args.encoder)
        else (
            f"cq={args.crf} preset={args.preset}"
            if is_nvenc_encoder(args.encoder)
            else f"crf={args.crf} preset={args.preset}"
        )
    )
    cspace = (info.get("color") or {}).get("space") or "auto"
    print(
        f"SeedVR2 超分: 源 {info['W']}x{info['H']} {format_rate(info['fps_frac'])}fps {total} 帧 "
        f"→ 输出 {args.out_w}x{args.out_h}  模型={model_path.name}  色彩校正={args.color_fix}  "
        f"色彩={cspace}  编码={args.encoder} {q_desc}",
        flush=True,
    )

    if not manifest.segs():
        segs = plan_sr_segments(total, segment_frames=seg_frames, overlap=args.seg_overlap)
        for s in segs:
            s["out"] = str(workdir / "segments" / f"sr_{s['i']:04d}.mp4")
        manifest.data["segments"] = segs
        manifest.save()
    segs = manifest.segs()
    (workdir / "segments").mkdir(parents=True, exist_ok=True)

    if args.status:
        done = sum(1 for s in segs if is_segment_ready(s))
        print(f"段数 {len(segs)}，已完成 {done}（{done / max(len(segs), 1) * 100:.1f}%）")
        view = segs[:3] + segs[-3:] if len(segs) > 6 else segs
        for s in view:
            print(f"  #{s['i']:4d} 帧[{s['a']},{s['b']}] (预热={s.get('trim_head', 0)}) {s['status']}")
        return

    k, shard_n = (0, 1) if args.only >= 0 else parse_shard(args.shard)
    selected = select_shard_segments(segs, args.shard, only=args.only)
    if not selected:
        print(f"分片 {k}/{shard_n}：没有分配到段（总段数 {len(segs)} < 分片数），本分片空跑", flush=True)
        return
    if shard_n > 1:
        print(
            f"分片 {k}/{shard_n}：{len(selected)} 段（#{selected[0]['i']}…#{selected[-1]['i']}）", flush=True
        )

    todo = [s for s in selected if not is_segment_ready(s) and s.get("status") != "skipped_eof"]
    out = Path(args.out).expanduser() if args.out else workdir / f"{stem}_{args.out_w}x{args.out_h}.mp4"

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
            runtime = _load_seedvr2_runtime(comfy_dir, model_path, vae_path)
        except FileNotFoundError as exc:
            sys.exit(str(exc))
        dev = runtime["model_management"].get_torch_device()
        print(
            f"SeedVR2 加载完成 ({time.time() - t_load:.2f}s，设备={dev})；待跑 {len(todo)}/{len(selected)} 段",
            flush=True,
        )

        t_all = time.time()
        total_todo_frames = sum(s["n"] for s in todo)
        done_frames = 0
        already_done = len(selected) - len(todo)
        for idx_in_todo, s in enumerate(todo, 1):
            t0 = time.time()
            n_out, n_in = process_seedvr2_segment(runtime, src, Path(s["out"]), s, info, args, ffmpeg)
            dt = time.time() - t0
            s["status"] = "done" if n_out > 0 else "skipped_eof"
            s["frames_out"] = n_out
            done_frames += max(n_out, 1)
            elapsed = time.time() - t_all
            eta_str = fmt_eta(max(0, total_todo_frames - done_frames) * (elapsed / max(done_frames, 1)))
            print(
                f"  #{s['i']:4d} [{already_done + idx_in_todo}/{len(selected)}] "
                f"帧[{s['a']},{s['b']}] → {n_out} 帧  {dt:.1f}s ({dt / max(n_out, 1):.2f}s/帧)"
                f"  ETA {eta_str}",
                flush=True,
            )
            if n_in < s["n"]:
                mark_eof_remaining(selected, after_index=s["i"])
                manifest.save()
                break
            manifest.save()
        total_dt = time.time() - t_all
        print(
            f"本分片完成，用时 {total_dt:.1f}s（均速 {total_dt / max(done_frames, 1):.2f} s/帧）",
            flush=True,
        )

    _finalize_upscale_output(
        selected=selected,
        manifest=manifest,
        workdir=workdir,
        src=src,
        out=out,
        info=info,
        total=total,
        k=k,
        shard_n=shard_n,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        args=args,
    )


def run_upscale(args: argparse.Namespace) -> None:
    ensure_utf8_stdio()
    install_termination_handlers()

    ffmpeg = find_binary("ffmpeg", args.ffmpeg)
    ffprobe = find_binary("ffprobe", args.ffprobe)
    assert ffmpeg and ffprobe

    src = Path(args.input).expanduser()
    if not src.exists():
        sys.exit(f"源文件不存在: {src}")

    stem = sanitize_name(src.stem, max_len=24)
    workdir = Path(args.workdir).expanduser() if args.workdir else default_work_dir("upscale") / stem

    # ---- 分片合并模式（不需要加载模型）
    if args.merge_parts:
        parts: list[Path] = []
        part_manifests: list[dict] = []
        for d_str in args.merge_parts.split(","):
            dd = Path(d_str.strip()).expanduser()
            mf = json.loads((dd / "manifest.json").read_text(encoding="utf-8"))
            part = mf.get("part")
            if not part or not Path(part).exists():
                sys.exit(f"{dd} 还没有 part 文件（未跑完？）")
            parts.append(Path(part))
            part_manifests.append(mf)

        info_full = probe_video_full(ffprobe, src)
        out_w, out_h = compute_output_dims(
            info_full["W"], info_full["H"], args.scale, args.width, args.height
        )
        out = Path(args.out).expanduser() if args.out else workdir / f"{stem}_{out_w}x{out_h}.mp4"
        video_only = workdir / "_merged_video.mp4"
        print(f"拼接 {len(parts)} 个分片并无损合入音轨 …", flush=True)
        concat_videos(parts, video_only, workdir / "concat.txt", ffmpeg)
        try:
            with atomic_output(out) as tmp_out:
                if info_full["has_audio"]:
                    mux_audio(video_only, src, tmp_out, ffmpeg, copy_audio=True)
                else:
                    remux_faststart(video_only, tmp_out, ffmpeg)
        finally:
            if video_only.exists():
                with contextlib.suppress(OSError):
                    video_only.unlink()
        got = count_frames(ffprobe, out)
        print(
            f"完成: {out}  ({out.stat().st_size / 2**30:.2f} GB)  帧数 {got} / 源 {info_full['frames']}",
            flush=True,
        )
        if not args.keep_segments:
            for mf in part_manifests:
                for seg in mf.get("segments", []):
                    p = Path(seg["out"]) if seg.get("out") else None
                    if p and p.exists():
                        with contextlib.suppress(OSError):
                            p.unlink()
        return

    req_encoder = args.encoder
    mapped = normalize_encoder(args.encoder)
    if req_encoder != "auto" and mapped != req_encoder:
        print(f"提示：当前平台不支持 {req_encoder}，自动切换为 {mapped}", flush=True)
    args.encoder = mapped

    if args.engine == "seedvr2":
        _run_seedvr2(args, src, workdir, stem, ffmpeg, ffprobe)
    else:
        _run_spandrel(args, src, workdir, stem, ffmpeg, ffprobe)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_upscale(args)


if __name__ == "__main__":
    main()
