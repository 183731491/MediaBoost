"""Spandrel fast AI video super-resolution engine (RealPLKSR / SPAN / Compact / ESRGAN / SwinIR)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from mediaboost.config import default_upscale_model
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
    is_nvenc_encoder,
    is_vt_encoder,
)
from mediaboost.runner import (
    check_shard_done,
    finalize_shard_output,
    print_segment_status,
    resolve_device,
    resolve_dtype,
    run_async_segment_pipeline,
)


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
    start_time = info.get("start_time", 0.0)

    def run_block(blk: list[np.ndarray], _base_idx: int, _is_tail: bool) -> list[np.ndarray]:
        with torch.inference_mode():
            arr = np.stack(blk)
            t = torch.from_numpy(arr).to(device, non_blocking=non_blocking)
            x = t.permute(0, 3, 1, 2).to(dtype).div_(255.0)
            del t
            y = infer_spandrel_batch(
                model,
                x,
                model_scale=model_scale,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                multiple_of=multiple_of,
            )
            del x
            if y.shape[2] != out_h or y.shape[3] != out_w:
                y = F.interpolate(
                    y.float(),
                    size=(out_h, out_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=(not device.startswith("mps")),
                )
            out_np = y.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            return list(out_np)

    encode_cmd = build_segment_encode_cmd(
        ffmpeg,
        out_w,
        out_h,
        info["fps_frac"],
        info.get("color"),
        dst,
        encoder=args.encoder,
        crf=args.crf,
        preset=args.preset,
        quality=args.quality,
        vt_prio_speed=True,
    )
    return run_async_segment_pipeline(
        frame_iter=decode_from(src, seg["a"], info["fps"], seg["n"], start_time=start_time),
        encode_cmd=encode_cmd,
        dst=dst,
        encoder=args.encoder,
        block_size=batch_sz,
        process_block=run_block,
        device=device,
        overlap=0,
    )


def run_spandrel(
    args: argparse.Namespace,
    src: Path,
    workdir: Path,
    stem: str,
    info: dict,
    out_w: int,
    out_h: int,
    ffmpeg: str,
    ffprobe: str,
) -> None:
    import torch

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    torch.set_num_threads(args.threads)

    model_path = Path(args.model).expanduser() if args.model else default_upscale_model()
    args.out_w, args.out_h = out_w, out_h
    total = min(args.limit, info["frames"]) if args.limit > 0 else info["frames"]

    params = {
        "engine": "spandrel",
        "W": out_w,
        "H": out_h,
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
        f"→ 输出 {out_w}x{out_h}  模型={model_path.name}  设备={device}({dtype})  "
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
        print_segment_status(segs)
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
    out = Path(args.out).expanduser() if args.out else workdir / f"{stem}_{out_w}x{out_h}.mp4"

    if check_shard_done(todo, out, manifest):
        return

    if todo:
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
        total_target_frames=total,
    )
