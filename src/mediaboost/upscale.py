"""Cross-platform AI video super-resolution CLI facade (Spandrel fast AI + SeedVR2 diffusion)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from mediaboost.config import (
    default_work_dir,
    ensure_utf8_stdio,
    find_binary,
    install_termination_handlers,
    sanitize_name,
)
from mediaboost.media import (
    LEGACY_ENCODER_MAP,
    build_segment_encode_cmd,
    is_nvenc_encoder,
    is_vt_encoder,
    normalize_encoder,
    probe_pyav,
    probe_video_full,
)
from mediaboost.runner import merge_sharded_parts
from mediaboost.upscale_seedvr2 import (
    align_seedvr2_frames,
    plan_sr_segments,
    process_seedvr2_segment,
    run_seedvr2,
)
from mediaboost.upscale_spandrel import (
    infer_spandrel_batch,
    plan_spandrel_segments,
    process_spandrel_segment,
    run_spandrel,
)

__all__ = [
    "COLOR_FIX_CHOICES",
    "ENGINE_CHOICES",
    "LEGACY_ENCODER_MAP",
    "add_arguments",
    "align_seedvr2_frames",
    "build_parser",
    "compute_output_dims",
    "infer_spandrel_batch",
    "is_nvenc_encoder",
    "is_vt_encoder",
    "main",
    "normalize_encoder",
    "plan_spandrel_segments",
    "plan_sr_segments",
    "process_seedvr2_segment",
    "process_spandrel_segment",
    "run_upscale",
]

ENGINE_CHOICES: tuple[str, ...] = ("spandrel", "seedvr2")
COLOR_FIX_CHOICES: tuple[str, ...] = ("lab", "wavelet", "adain", "none")


def _align_even(n: float) -> int:
    return max(2, int(round(n / 2)) * 2)


def compute_output_dims(
    in_w: int,
    in_h: int,
    scale: float,
    width: int = 0,
    height: int = 0,
) -> tuple[int, int]:
    """Compute even output dimensions, preserving aspect ratio when only one side is given."""
    if width > 0 and height > 0:
        return _align_even(width), _align_even(height)
    if width > 0:
        if in_w <= 0 or in_h <= 0:
            raise ValueError(f"仅指定 --width 时需要有效的源分辨率，实际 {in_w}x{in_h}")
        out_w = _align_even(width)
        return out_w, _align_even(in_h * (out_w / in_w))
    if height > 0:
        if in_w <= 0 or in_h <= 0:
            raise ValueError(f"仅指定 --height 时需要有效的源分辨率，实际 {in_w}x{in_h}")
        out_h = _align_even(height)
        return _align_even(in_w * (out_h / in_h)), out_h
    if scale <= 0:
        raise ValueError(f"缩放倍数必须 > 0，实际: {scale}")
    if in_w <= 0 or in_h <= 0:
        raise ValueError(f"需要有效的源分辨率，实际 {in_w}x{in_h}")
    return _align_even(in_w * scale), _align_even(in_h * scale)


def _segment_encode_cmd(
    ffmpeg: str,
    out_w: int,
    out_h: int,
    fps_frac: Fraction,
    color: dict[str, str | None] | None,
    dst: Path,
    args,
) -> list[str]:
    return build_segment_encode_cmd(
        ffmpeg,
        out_w,
        out_h,
        fps_frac,
        color,
        dst,
        encoder=args.encoder,
        crf=args.crf,
        preset=args.preset,
        quality=args.quality,
        vt_prio_speed=True,
    )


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

    if args.merge_parts:
        info_full = probe_video_full(ffprobe, src)
        out_w, out_h = compute_output_dims(
            info_full["W"], info_full["H"], args.scale, args.width, args.height
        )
        out = Path(args.out).expanduser() if args.out else workdir / f"{stem}_{out_w}x{out_h}.mp4"
        merge_sharded_parts(
            merge_parts_spec=args.merge_parts,
            src=src,
            out=out,
            workdir=workdir,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            keep_segments=args.keep_segments,
            count_output_frames=True,
        )
        return

    req_encoder = args.encoder
    mapped = normalize_encoder(args.encoder)
    if req_encoder != "auto" and mapped != req_encoder:
        print(f"提示：当前平台不支持 {req_encoder}，自动切换为 {mapped}", flush=True)
    args.encoder = mapped

    if args.engine == "seedvr2":
        run_seedvr2(args, src, workdir, stem, compute_output_dims, ffmpeg, ffprobe)
    else:
        info = probe_pyav(src, ffprobe)
        out_w, out_h = compute_output_dims(info["W"], info["H"], args.scale, args.width, args.height)
        run_spandrel(args, src, workdir, stem, info, out_w, out_h, ffmpeg, ffprobe)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_upscale(args)


if __name__ == "__main__":
    main()
