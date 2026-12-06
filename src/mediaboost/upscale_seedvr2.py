"""SeedVR2 1-step diffusion super-resolution engine (headless ComfyUI core)."""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

from mediaboost.config import (
    default_comfy_dir,
    default_seedvr2_model,
    default_seedvr2_vae,
    project_root,
    resolve_comfy_python,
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
    is_nvenc_encoder,
    is_vt_encoder,
    probe_pyav,
)
from mediaboost.runner import (
    check_shard_done,
    encode_frames_pipe,
    finalize_shard_output,
    print_segment_status,
)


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
    import torch
    import torch.nn.functional as F

    if getattr(F.conv3d, "_mediaboost_mps_fast", False):
        return
    orig_conv3d = F.conv3d

    def _mps_fast_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if input.device.type != "mps" or groups != 1 or isinstance(padding, str) or torch.is_grad_enabled():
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
    frame_iter = (
        valid[i].clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
        for i in range(valid.shape[0])
    )
    n_written = encode_frames_pipe(frame_iter, encode_cmd, dst, args.encoder)
    del post, valid
    mm.soft_empty_cache()
    return n_written, n_decoded - trim_head


def run_seedvr2(
    args: argparse.Namespace,
    src: Path,
    workdir: Path,
    stem: str,
    compute_dims_fn,
    ffmpeg: str,
    ffprobe: str,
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

    info = probe_pyav(src, ffprobe)
    out_w, out_h = compute_dims_fn(info["W"], info["H"], args.scale, args.width, args.height)
    args.out_w, args.out_h = out_w, out_h
    total = min(args.limit, info["frames"]) if args.limit > 0 else info["frames"]
    seg_frames = align_seedvr2_frames(max(1, args.segment_frames))

    params = {
        "engine": "seedvr2",
        "W": out_w,
        "H": out_h,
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
        f"→ 输出 {out_w}x{out_h}  模型={model_path.name}  色彩校正={args.color_fix}  "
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
        print_segment_status(segs, show_warmup=True)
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
