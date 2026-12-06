"""Standalone RIFE 2x / arbitrary-fps frame interpolation engine (MPS / CUDA / CPU async pipeline)."""

from __future__ import annotations

import argparse
import subprocess
import sys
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
from mediaboost.manifest import (
    Manifest,
    is_segment_ready,
    mark_eof_remaining,
    parse_shard,
    select_shard_segments,
)
from mediaboost.media import (
    build_segment_encode_cmd,
    decode_from,
    fmt_eta,
    format_rate,
    has_nvidia_gpu,
    normalize_encoder,
    normalize_fps_fraction,
    probe_color,
    probe_pyav,
)
from mediaboost.runner import (
    check_shard_done,
    finalize_shard_output,
    merge_sharded_parts,
    print_segment_status,
    resolve_device,
    resolve_dtype,
    run_async_segment_pipeline,
)

__all__ = [
    "VFI_ENCODERS",
    "add_arguments",
    "build_parser",
    "decode_from",
    "has_nvidia_gpu",
    "keyframe_indices",
    "main",
    "mark_eof_remaining",
    "normalize_vfi_encoder",
    "plan_output_steps",
    "plan_segments",
    "probe",
    "process_segment",
    "resolve_device",
    "resolve_dtype",
    "resolve_out_fps_fraction",
    "resolve_vfi_batch",
    "run_vfi",
]

VFI_ENCODERS: tuple[str, ...] = (
    "libx264",
    "libx265",
    "h264_videotoolbox",
    "hevc_videotoolbox",
    "h264_nvenc",
    "hevc_nvenc",
)


def normalize_vfi_encoder(
    encoder: str,
    *,
    platform: str | None = None,
    nvenc_available: bool | None = None,
) -> str:
    """Normalize hardware encoder selection across macOS, Windows, and Linux."""
    return normalize_encoder(encoder, platform=platform, nvenc_available=nvenc_available)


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
    """Fast probe via PyAV preserving exact Fraction fps, out_fps_frac, start_time, and color metadata."""
    info = probe_pyav(path, ffprobe, probe_color_fn=probe_color)
    info["out_fps_frac"] = resolve_out_fps_fraction(info["fps_frac"], target_fps)
    return info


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


def _segment_encode_cmd(ffmpeg: str, info: dict, dst: Path, args) -> list[str]:
    return build_segment_encode_cmd(
        ffmpeg,
        info["W"],
        info["H"],
        info["out_fps_frac"],
        info.get("color"),
        dst,
        encoder=args.encoder,
        crf=args.crf,
        preset=args.preset,
        quality=args.quality,
    )


def _compute_pair_mads(img_active) -> list[float]:
    import torch.nn.functional as F

    pairs = img_active.shape[0] - 1
    if pairs <= 0:
        return []
    k = 16 if min(img_active.shape[2], img_active.shape[3]) >= 128 else 4
    thumb = F.avg_pool2d(img_active, kernel_size=k).float()
    mad = (thumb[:-1] - thumb[1:]).abs().mean(dim=(1, 2, 3))
    return mad.cpu().tolist()


def _detect_scene_cuts(img_active, threshold: float) -> list[bool]:
    pairs = img_active.shape[0] - 1
    if threshold <= 0 or pairs <= 0:
        return [False] * pairs
    return [m >= threshold for m in _compute_pair_mads(img_active)]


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
    """3-stage async pipeline: decoder thread -> GPU RIFE inference -> FFmpeg encoder thread."""
    import numpy as np
    import torch

    from mediaboost.models.ifnet import pad_to_patch_size

    width, height, fps = info["W"], info["H"], info["fps"]
    ratio = info["fps_frac"] / info["out_fps_frac"]
    is_first = seg["a"] == 0
    non_blocking = device.startswith("cuda")
    batch_sz = resolve_vfi_batch(args.batch, width, height)
    pad = getattr(model, "pad_align", 1)
    chunk = max(args.chunk, batch_sz + 1)
    want = seg["n"] + (int(round(fps * 2)) if (seg.get("tail") and not getattr(args, "limit", 0)) else 0)
    start_time = info.get("start_time", 0.0)

    scene_cuts = 0
    ts_cache: dict[tuple[int, int], torch.Tensor] = {}
    static_thresh = float(getattr(args, "static_threshold", 0.0) or 0.0)
    need_mad = args.scene_threshold > 0 or static_thresh > 0

    def run_block(blk: list[np.ndarray], base_idx: int, _tail: bool) -> list[np.ndarray]:
        nonlocal scene_cuts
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
        img_active = t.permute(0, 3, 1, 2).to(dtype).div_(255.0)
        del t

        mads = _compute_pair_mads(img_active) if need_mad else None

        normal_jobs: list[tuple[int, int, float]] = []
        for out_pos, local_idx, alpha in interp_jobs:
            if mads is not None and args.scene_threshold > 0 and mads[local_idx] >= args.scene_threshold:
                scene_cuts += 1
                out_frames[out_pos] = blk[local_idx] if alpha < 0.5 else blk[local_idx + 1]
            elif mads is not None and static_thresh > 0 and mads[local_idx] <= static_thresh:
                out_frames[out_pos] = blk[local_idx] if alpha < 0.5 else blk[local_idx + 1]
            else:
                normal_jobs.append((out_pos, local_idx, alpha))

        if normal_jobs:
            img = pad_to_patch_size(img_active, (pad, pad), padding_mode="reflect") if pad > 1 else img_active
            del img_active
            ph, pw = img.shape[2], img.shape[3]
            if (ph, pw) not in ts_cache:
                ts_cache[(ph, pw)] = (
                    torch.tensor(0.5, device=img.device, dtype=img.dtype)
                    .view(1, 1, 1, 1)
                    .expand(batch_sz, 1, ph, pw)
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

                all_pair_ids = [idx for _, idx, _ in normal_jobs]
                all_idx0 = torch.tensor(all_pair_ids, device=img.device, dtype=torch.long)
                all_idx1 = all_idx0 + 1
                if feat_map is not None:
                    all_f0_idx = torch.tensor(
                        [feat_map[i] for i in all_pair_ids], device=img.device, dtype=torch.long
                    )
                    all_f1_idx = torch.tensor(
                        [feat_map[i + 1] for i in all_pair_ids], device=img.device, dtype=torch.long
                    )
                else:
                    all_f0_idx = all_idx0
                    all_f1_idx = all_idx1

                for start_p in range(0, len(normal_jobs), batch_sz):
                    end_p = min(start_p + batch_sz, len(normal_jobs))
                    batch_jobs = normal_jobs[start_p:end_p]
                    b = len(batch_jobs)
                    alphas = [alpha for _, _, alpha in batch_jobs]
                    idx0 = all_idx0[start_p:end_p]
                    idx1 = all_idx1[start_p:end_p]
                    f0 = feats.index_select(0, all_f0_idx[start_p:end_p])
                    f1 = feats.index_select(0, all_f1_idx[start_p:end_p])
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
                    mids_np = (
                        mids[:, :, :height, :width]
                        .clamp_(0, 1)
                        .mul_(255)
                        .to(torch.uint8)
                        .permute(0, 2, 3, 1)
                        .cpu()
                        .numpy()
                    )
                    for k_pos, (out_pos, _, _) in enumerate(batch_jobs):
                        out_frames[out_pos] = mids_np[k_pos]

        return [fr for fr in out_frames if fr is not None]

    written, decoded = run_async_segment_pipeline(
        frame_iter=decode_from(src, seg["a"], fps, want, start_time=start_time),
        encode_cmd=_segment_encode_cmd(ffmpeg, info, dst, args),
        dst=dst,
        encoder=args.encoder,
        block_size=chunk,
        process_block=run_block,
        device=device,
        overlap=1,
    )
    return written, decoded, scene_cuts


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
        help="一次前向的帧对数（0=自动：4K 用 4，2160p/5K 及以上用 2，其余用 8）",
    )
    ap.add_argument("--chunk", type=int, default=32, help="一次搬上 GPU 的帧数")
    ap.add_argument(
        "--scene-threshold",
        type=float,
        default=0.25,
        help="切镜检测阈值 0~1（默认 0.25，硬切时复用原帧防鬼影；0 关闭）",
    )
    ap.add_argument(
        "--static-threshold",
        type=float,
        default=1e-4,
        help="静止帧复用阈值（默认 1e-4，几乎无变化时直接复用原帧提速防闪烁；0 关闭）",
    )
    ap.add_argument(
        "--rife-scale",
        type=float,
        choices=[0.25, 0.5, 1.0],
        default=1.0,
        help="RIFE 光流尺度（默认 1.0 全分辨率；4K 大运动可设 0.5 提速约 1.5× 且扩大感受野）",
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
    ap.add_argument(
        "--benchmark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="启用 cuDNN benchmark（4K RIFE 实测无提速且增大显存，默认关闭）",
    )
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

    if args.merge_parts:
        out = Path(args.out).expanduser() if args.out else workdir / f"{src.stem}_60fps.mp4"
        merge_sharded_parts(
            merge_parts_spec=args.merge_parts,
            src=src,
            out=out,
            workdir=workdir,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            keep_segments=args.keep_segments,
        )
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
    if args.rife_scale != 1.0:
        manifest_params["rife_scale"] = args.rife_scale
    if args.static_threshold != 1e-4:
        manifest_params["static_threshold"] = args.static_threshold
    manifest = Manifest(workdir / "manifest.json", src, manifest_params)
    if manifest.rebuilt:
        print("参数变了或清单损坏，重建补帧计划", flush=True)

    total = min(args.limit, info["frames"]) if args.limit > 0 else info["frames"]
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
        print_segment_status(segs)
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

    if check_shard_done(todo, out, manifest):
        return

    if todo:
        t_load = time.time()
        try:
            model = load_rife_model(model_path, device, dtype)
        except FileNotFoundError as exc:
            sys.exit(str(exc))
        if args.rife_scale != 1.0:
            model.set_scale(args.rife_scale)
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

    finalize_shard_output(
        selected=selected,
        manifest=manifest,
        workdir=workdir,
        src=src,
        out=out,
        info=info,
        k=k,
        shard_n=shard_n,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        only=args.only,
        limit=args.limit,
        keep_segments=args.keep_segments,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_vfi(args)


if __name__ == "__main__":
    main()
