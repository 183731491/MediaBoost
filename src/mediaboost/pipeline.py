"""Single-file and batch-directory pipeline scheduler for SeedVR2 AI Upscale + RIFE VFI."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from mediaboost.config import (
    VIDEO_EXTS,
    configure_logging,
    default_comfy_dir,
    default_work_dir,
    install_termination_handlers,
    project_root,
    resolve_comfy_python,
    resolve_vfi_python,
    sanitize_name,
)
from mediaboost.media import detect_nvidia_gpu_ids, probe_video_meta
from mediaboost.upscale import COLOR_FIX_CHOICES, ENGINE_CHOICES, compute_output_dims
from mediaboost.vfi import VFI_ENCODERS

logger = logging.getLogger("mediaboost")

_RES_PATTERN = re.compile(r"(?<![A-Za-z0-9])\d{3,4}[xX]\d{3,4}(?![A-Za-z0-9])")
_FPS_PATTERN = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?fps(?![A-Za-z0-9])", flags=re.IGNORECASE)


def default_workers() -> int:
    if sys.platform == "darwin":
        return 1
    return max(1, min(2, len(detect_nvidia_gpu_ids())))


def natural_sort_key(path: Path) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def _manifest_matches_src(job_dir: Path, src: Path) -> bool:
    accepted = {str(src)}
    with contextlib.suppress(OSError):
        accepted.add(str(src.resolve()))
    for rel in (
        ("vfi", "shard0", "manifest.json"),
        ("vfi", "manifest.json"),
        ("upscale", "shard0", "manifest.json"),
        ("upscale", "manifest.json"),
    ):
        mf = job_dir.joinpath(*rel)
        if not mf.exists():
            continue
        try:
            if json.loads(mf.read_text(encoding="utf-8")).get("src") in accepted:
                return True
        except (OSError, json.JSONDecodeError):
            continue
    return False


def make_job_workdir(work_root: Path, src: Path) -> Path:
    """Create a cross-platform collision-resistant job workdir using sanitized prefix + MD5 hash."""
    prefix = sanitize_name(src.stem, max_len=16, fallback="job")
    legacy_h = hashlib.md5(src.name.encode("utf-8")).hexdigest()[:6]
    parent_name = src.parent.name
    if not parent_name:
        return work_root / f"{prefix}_{legacy_h}"

    # Preserve resume compatibility with existing pre-fix checkpoints for the exact same source file.
    legacy_dir = work_root / f"{prefix}_{legacy_h}"
    if legacy_dir.is_dir() and _manifest_matches_src(legacy_dir, src):
        return legacy_dir

    key = f"{parent_name}/{src.name}"
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:6]
    return work_root / f"{prefix}_{h}"


def derive_batch_out_path(src: Path, out_dir: Path, meta: dict, args) -> Path:
    """Derive output filename, replacing existing resolution/fps tags in-place when present."""
    name = src.stem
    fps = meta["fps"]
    width, height = meta["W"], meta["H"]

    if args.task in ("upscale", "both") and width and height:
        out_w, out_h = compute_output_dims(width, height, args.scale, args.width, args.height)
        res_tag = f"{out_w}x{out_h}"
        name = _RES_PATTERN.sub(res_tag, name, count=1) if _RES_PATTERN.search(name) else f"{name}_{res_tag}"

    if args.task in ("vfi", "both"):
        req_fps = getattr(args, "target_fps", 0.0) or 0.0
        target_fps = int(round(req_fps)) if req_fps > 0 else (int(round(fps * 2)) if fps else 60)
        fps_tag = f"{target_fps}fps"
        name = _FPS_PATTERN.sub(fps_tag, name, count=1) if _FPS_PATTERN.search(name) else f"{name}_{fps_tag}"

    if name == src.stem:
        name = f"{name}_enhanced"
    return out_dir / f"{name}.mp4"


def _subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    src_dir = project_root() / "src"
    if src_dir.is_dir():
        existing = env.get("PYTHONPATH", "")
        src_str = str(src_dir)
        if src_str not in existing.split(os.pathsep):
            env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
    if extra:
        env.update(extra)
    return env


def _popen_group_kwargs() -> dict:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def _terminate_procs(procs: Sequence[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is not None:
            continue
        if sys.platform == "win32":
            ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
            sent = False
            if ctrl_break is not None:
                try:
                    p.send_signal(ctrl_break)
                    sent = True
                except OSError:
                    sent = False
            if not sent:
                with contextlib.suppress(OSError):
                    p.terminate()
        else:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                with contextlib.suppress(OSError):
                    p.terminate()

    deadline = time.time() + 5.0
    for p in procs:
        rem = max(0.0, deadline - time.time())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            if sys.platform != "win32":
                with contextlib.suppress(OSError):
                    os.killpg(p.pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                p.kill()
            with contextlib.suppress(Exception):
                p.wait(timeout=2.0)


def _print_tail(log: Path, n: int = 6) -> None:
    try:
        lines = [x for x in log.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
        for line in lines[-n:]:
            logger.info("   | %s", line)
    except Exception:
        pass


def _stream_subprocess(cmd: Sequence[str], *, env: dict[str, str], log: Path | None = None) -> int:
    proc: subprocess.Popen | None = None
    try:
        with contextlib.ExitStack() as stack:
            fh = stack.enter_context(log.open("w", encoding="utf-8")) if log is not None else None
            proc = subprocess.Popen(
                list(cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                **_popen_group_kwargs(),
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                if fh is not None:
                    fh.write(line)
                    fh.flush()
                logger.info("   | %s", line.rstrip("\r\n"))
            return proc.wait()
    except KeyboardInterrupt:
        logger.warning("收到中断信号，正在终止子进程…")
        if proc is not None:
            _terminate_procs([proc])
        raise


def run_stage(
    title: str,
    base_cmd: list[str],
    out_path: Path,
    workers: int,
    workdir: Path,
    dry: bool,
    bind_cuda: bool = False,
    cuda_gpu_ids: Sequence[str] | None = None,
) -> bool:
    """Run one stage: live streaming when workers=1, sharded parallel processes when workers>1."""
    logger.info("\n===== %s =====", title)
    workdir.mkdir(parents=True, exist_ok=True)

    if workers <= 1:
        cmd = base_cmd + ["--out", str(out_path), "--shard", "0/1", "--workdir", str(workdir)]
        logger.info("$ %s", " ".join(cmd))
        if dry:
            return True
        rc = _stream_subprocess(cmd, env=_subprocess_env(), log=workdir / "stage.log")
        return rc == 0

    gpu_ids = (
        list(cuda_gpu_ids) if cuda_gpu_ids is not None else (detect_nvidia_gpu_ids() if bind_cuda else [])
    )
    effective_bind = bind_cuda and bool(gpu_ids)

    logs: list[Path] = []
    procs: list[subprocess.Popen] = []
    with contextlib.ExitStack() as stack:
        try:
            for k in range(workers):
                shard_dir = workdir / f"shard{k}"
                shard_dir.mkdir(parents=True, exist_ok=True)
                cmd = base_cmd + [
                    "--out",
                    str(shard_dir / "part.mp4"),
                    "--shard",
                    f"{k}/{workers}",
                    "--workdir",
                    str(shard_dir),
                ]
                gpu_id = gpu_ids[k % len(gpu_ids)] if effective_bind else None
                extra_env = {"CUDA_VISIBLE_DEVICES": gpu_id} if gpu_id is not None else None
                if gpu_id is not None:
                    logger.info("$ CUDA_VISIBLE_DEVICES=%s %s", gpu_id, " ".join(cmd))
                else:
                    logger.info("$ %s", " ".join(cmd))
                if dry:
                    continue
                log = workdir / f"shard{k}.log"
                logs.append(log)
                fh = stack.enter_context(log.open("w", encoding="utf-8"))
                procs.append(
                    subprocess.Popen(
                        cmd,
                        stdout=fh,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=_subprocess_env(extra_env),
                        **_popen_group_kwargs(),
                    )
                )
            if dry:
                return True

            t0 = time.time()
            last_report = t0
            offsets = [0] * len(logs)
            done_counts = [0] * len(logs)
            while any(p.poll() is None for p in procs):
                time.sleep(2)
                if time.time() - last_report >= 15:
                    last_report = time.time()
                    parts = []
                    for i, log in enumerate(logs):
                        with (
                            contextlib.suppress(OSError),
                            log.open("r", encoding="utf-8", errors="ignore") as rf,
                        ):
                            rf.seek(offsets[i])
                            chunk_txt = rf.read()
                            offsets[i] = rf.tell()
                            done_counts[i] += sum(1 for ln in chunk_txt.splitlines() if ln.startswith("  #"))
                        parts.append(f"shard{i}:{done_counts[i]}段")
                    logger.info("  … 已跑 %.1f 分钟  %s", (time.time() - t0) / 60, "  ".join(parts))
            rcs = [p.wait() for p in procs]
        except BaseException:
            _terminate_procs(procs)
            raise

    for log in logs:
        _print_tail(log, 4)
    return all(rc == 0 for rc in rcs)


def merge_parts(
    module_name: str,
    src: Path,
    out: Path,
    workdir: Path,
    n: int,
    extra: list[str],
    dry: bool,
    py: str | None = None,
) -> bool:
    if dry:
        cmd = [
            py or sys.executable,
            "-m",
            module_name,
            "--input",
            str(src),
            "--out",
            str(out),
            "--merge-parts",
            ",".join(str(workdir / f"shard{k}") for k in range(n)),
            "--workdir",
            str(workdir),
        ] + extra
        logger.info("$ %s", " ".join(cmd))
        return True

    used: list[str] = []
    for k in range(n):
        mf = workdir / f"shard{k}" / "manifest.json"
        if not mf.exists():
            continue
        data = json.loads(mf.read_text(encoding="utf-8"))
        part = data.get("part")
        if part and Path(part).exists():
            used.append(str(workdir / f"shard{k}"))
    if not used:
        logger.error("  没有找到任何分片产物")
        return False

    cmd = [
        py or sys.executable,
        "-m",
        module_name,
        "--input",
        str(src),
        "--out",
        str(out),
        "--merge-parts",
        ",".join(used),
        "--workdir",
        str(workdir),
    ] + extra
    logger.info("$ %s", " ".join(cmd))
    rc = _stream_subprocess(cmd, env=_subprocess_env(), log=workdir / "merge.log")
    return rc == 0


def resolve_stage_order(task: str, order: str = "sr-first") -> list[str]:
    """Return ordered list of stages ('upscale', 'vfi') for a task."""
    if task == "vfi":
        return ["vfi"]
    if task == "upscale":
        return ["upscale"]
    return ["upscale", "vfi"] if order == "sr-first" else ["vfi", "upscale"]


def _build_vfi_cmd(
    rife_py: str,
    src: Path,
    vfi_workers: int,
    bind_cuda: bool,
    args: argparse.Namespace,
) -> list[str]:
    vfi_device = (
        "cuda:0" if (bind_cuda and vfi_workers > 1 and args.vfi_device == "auto") else args.vfi_device
    )
    cmd = [
        rife_py,
        "-m",
        "mediaboost.vfi",
        "--input",
        str(src),
        "--segment",
        str(args.vfi_segment),
        "--batch",
        str(args.vfi_batch),
        "--chunk",
        str(args.vfi_chunk),
        "--scene-threshold",
        str(args.scene_threshold),
        "--device",
        vfi_device,
        "--dtype",
        args.vfi_dtype,
        "--encoder",
        args.vfi_encoder,
        "--crf",
        str(args.vfi_crf),
        "--preset",
        args.vfi_preset,
        "--quality",
        str(args.vfi_quality),
        "--threads",
        str(args.vfi_threads),
    ]
    if args.target_fps > 0:
        cmd += ["--target-fps", str(args.target_fps)]
    if getattr(args, "vfi_bitrate_ratio", 1.0) != 1.0:
        cmd += ["--bitrate-ratio", str(args.vfi_bitrate_ratio)]
    if getattr(args, "rife_scale", 1.0) != 1.0:
        cmd += ["--rife-scale", str(args.rife_scale)]
    if getattr(args, "static_threshold", 1e-4) != 1e-4:
        cmd += ["--static-threshold", str(args.static_threshold)]
    if not args.keyframe_align:
        cmd.append("--no-keyframe-align")
    if args.vfi_model:
        cmd += ["--model", args.vfi_model]
    if args.keep_segments:
        cmd.append("--keep-segments")
    if args.ffmpeg:
        cmd += ["--ffmpeg", args.ffmpeg]
    if args.ffprobe:
        cmd += ["--ffprobe", args.ffprobe]
    return cmd


def _build_upscale_cmd(
    sr_py: str,
    src: Path,
    up_workers: int,
    bind_cuda: bool,
    args: argparse.Namespace,
) -> list[str]:
    cmd = [
        sr_py,
        "-m",
        "mediaboost.upscale",
        "--input",
        str(src),
        "--engine",
        args.sr_engine,
        "--scale",
        str(args.scale),
        "--encoder",
        args.encoder,
        "--quality",
        str(args.quality),
        "--preset",
        args.preset,
        "--crf",
        str(args.crf),
    ]
    if args.sr_engine == "spandrel":
        sr_device = (
            "cuda:0" if (bind_cuda and up_workers > 1 and args.sr_device == "auto") else args.sr_device
        )
        cmd += [
            "--device",
            sr_device,
            "--dtype",
            args.sr_dtype,
            "--batch",
            str(args.sr_batch),
            "--segment",
            str(args.sr_segment),
            "--spandrel-tile",
            str(args.spandrel_tile),
            "--spandrel-overlap",
            str(args.spandrel_overlap),
        ]
    else:
        cmd += [
            "--segment-frames",
            str(args.sr_segment_frames),
            "--seg-overlap",
            str(args.sr_overlap),
            "--chunk-frames",
            str(args.sr_chunk_frames),
            "--temporal-overlap",
            str(args.sr_temporal_overlap),
            "--tile-size",
            str(args.sr_tile_size),
            "--tile-overlap",
            str(args.sr_tile_overlap),
            "--color-fix",
            args.sr_color_fix,
            "--seed",
            str(args.sr_seed),
            "--denoise",
            str(args.sr_denoise),
        ]
        if args.sr_vae:
            cmd += ["--vae", args.sr_vae]
        if args.comfy_dir:
            cmd += ["--comfy-dir", args.comfy_dir]
    if args.width:
        cmd += ["--width", str(args.width)]
    if args.height:
        cmd += ["--height", str(args.height)]
    if args.sr_model:
        cmd += ["--model", args.sr_model]
    if args.keep_segments:
        cmd.append("--keep-segments")
    if args.ffmpeg:
        cmd += ["--ffmpeg", args.ffmpeg]
    if args.ffprobe:
        cmd += ["--ffprobe", args.ffprobe]
    return cmd


def run_one_video(
    src: Path,
    final: Path,
    workdir: Path,
    rife_py: str | None,
    comfy_py: str | None,
    vfi_workers: int,
    up_workers: int,
    bind_cuda: bool,
    args: argparse.Namespace,
    meta: dict | None = None,
) -> bool:
    meta = meta or probe_video_meta(src, args.ffprobe)
    src_fps = meta["fps"]
    src_dur = float(meta.get("duration") or 0.0)
    # 短片（不足 1.5 段）且用户未显式指定 --workers 时自动退回 1 worker，避免空分片与多余合片开销
    if not getattr(args, "workers", 0) and vfi_workers > 1 and 0 < src_dur < args.vfi_segment * 1.5:
        vfi_workers = 1
    stem = sanitize_name(src.stem, max_len=24)
    stages = resolve_stage_order(args.task, getattr(args, "order", "sr-first"))

    if args.intermediate and not args.input_dir:
        intermediate = Path(args.intermediate).expanduser()
    elif len(stages) == 2 and stages[0] == "upscale":
        if meta["W"] and meta["H"]:
            out_w, out_h = compute_output_dims(meta["W"], meta["H"], args.scale, args.width, args.height)
            suffix = f"_{out_w}x{out_h}"
        else:
            suffix = f"_x{args.scale:g}"
        intermediate = workdir / f"{stem}{suffix}.mp4"
    else:
        req_fps = getattr(args, "target_fps", 0.0) or 0.0
        if req_fps > 0:
            suffix = f"_{int(round(req_fps))}fps"
        else:
            suffix = f"_{int(round(src_fps * 2))}fps" if src_fps else "_2xfps"
        intermediate = workdir / f"{stem}{suffix}.mp4"

    logger.info(
        "源: %s%s%s",
        src.name,
        f"   {meta['W']}x{meta['H']}" if meta["W"] else "",
        f"   {src_fps:g}fps" if src_fps else "",
    )
    logger.info(
        "任务: %s (%s)   并行分片: vfi=%d, upscale=%d   工作目录: %s",
        args.task,
        " → ".join(stages),
        vfi_workers,
        up_workers,
        workdir,
    )
    if rife_py:
        logger.info("补帧 python: %s", rife_py)
    if comfy_py:
        logger.info("超分 python: %s", comfy_py)

    t_all = time.time()

    for idx, stage in enumerate(stages):
        stage_src = src if idx == 0 else intermediate
        stage_dst = final if idx == len(stages) - 1 else intermediate
        is_first_stage = idx == 0

        if (
            is_first_stage
            and len(stages) == 2
            and args.reuse_intermediate
            and stage_dst.exists()
            and stage_dst.stat().st_size > 0
        ):
            logger.info("跳过第一阶段 %s（已存在 %s）", stage, stage_dst)
            continue

        if not is_first_stage and not stage_src.exists() and not args.dry_run:
            logger.error("下一阶段输入不存在: %s", stage_src)
            return False

        if stage == "vfi":
            assert rife_py is not None
            vfi_cmd = _build_vfi_cmd(rife_py, stage_src, vfi_workers, bind_cuda, args)
            ok = run_stage(
                "补帧 RIFE",
                vfi_cmd,
                stage_dst,
                vfi_workers,
                workdir / "vfi",
                args.dry_run,
                bind_cuda=bind_cuda,
            )
            if not ok:
                logger.error("补帧失败，见上面的日志")
                return False
            if vfi_workers > 1:
                merge_extra = ["--segment", str(args.vfi_segment)]
                if args.keep_segments:
                    merge_extra.append("--keep-segments")
                if args.ffmpeg:
                    merge_extra += ["--ffmpeg", args.ffmpeg]
                if args.ffprobe:
                    merge_extra += ["--ffprobe", args.ffprobe]
                if not merge_parts(
                    "mediaboost.vfi",
                    stage_src,
                    stage_dst,
                    workdir / "vfi",
                    vfi_workers,
                    merge_extra,
                    args.dry_run,
                    rife_py,
                ):
                    logger.error("补帧分片合并失败")
                    return False
            if not args.dry_run and stage_dst.exists():
                logger.info("补帧完成: %s  (%.2f GB)", stage_dst, stage_dst.stat().st_size / 2**30)
        else:
            assert comfy_py is not None
            up_cmd = _build_upscale_cmd(comfy_py, stage_src, up_workers, bind_cuda, args)
            engine_title = "SeedVR2" if args.sr_engine == "seedvr2" else "Spandrel"
            ok = run_stage(
                f"AI 超分 {engine_title} x{args.scale:.2f}",
                up_cmd,
                stage_dst,
                up_workers,
                workdir / "upscale",
                args.dry_run,
                bind_cuda=bind_cuda,
            )
            if not ok:
                logger.error("AI 超分失败，见上面的日志")
                return False
            if up_workers > 1:
                merge_extra = ["--scale", str(args.scale)]
                if args.width:
                    merge_extra += ["--width", str(args.width)]
                if args.height:
                    merge_extra += ["--height", str(args.height)]
                if args.keep_segments:
                    merge_extra.append("--keep-segments")
                if args.ffmpeg:
                    merge_extra += ["--ffmpeg", args.ffmpeg]
                if args.ffprobe:
                    merge_extra += ["--ffprobe", args.ffprobe]
                if not merge_parts(
                    "mediaboost.upscale",
                    stage_src,
                    stage_dst,
                    workdir / "upscale",
                    up_workers,
                    merge_extra,
                    args.dry_run,
                    comfy_py,
                ):
                    logger.error("超分分片合并失败")
                    return False
            if not args.dry_run and stage_dst.exists():
                logger.info("AI 超分完成: %s  (%.2f GB)", stage_dst, stage_dst.stat().st_size / 2**30)

    if args.task == "both" and not args.keep_intermediate and not args.dry_run and intermediate.exists():
        intermediate.unlink()
        logger.info("已删除中间文件 %s", intermediate.name)

    logger.info("\n完成，耗时 %.1f 分钟 → %s", (time.time() - t_all) / 60, final)
    return True


def add_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", help="单个输入视频路径")
    src_group.add_argument("--input-dir", help="批量输入目录（按自然集数顺序处理目录内视频）")
    ap.add_argument("--out", default=None, help="单文件模式输出路径")
    ap.add_argument("--out-dir", default=None, help="批量目录模式输出目录（默认输出到源文件同目录）")
    ap.add_argument(
        "--skip-fps-ge",
        type=float,
        default=None,
        help="批量模式跳过帧率 >= 该值的视频（vfi/both 默认 50 或 target_fps-0.5，upscale 默认 0）",
    )
    ap.add_argument(
        "--cooldown", type=float, default=0.0, help="批量模式下每集结束后散热休息分钟数（默认 0）"
    )
    ap.add_argument("--overwrite", action="store_true", help="批量模式下若输出文件已存在则覆盖（默认跳过）")
    ap.add_argument("--task", choices=["vfi", "upscale", "both"], default="both")
    ap.add_argument(
        "--order",
        choices=["sr-first", "vfi-first"],
        default="sr-first",
        help="both 模式执行顺序：sr-first（默认，先低帧率超分再补帧，省算力且光流更稳）/ vfi-first",
    )
    ap.add_argument(
        "--workers", "--gpus", dest="workers", type=int, default=0, help="并行分片数（macOS 默认 1）"
    )
    ap.add_argument("--upscale-workers", type=int, default=0, help="仅覆盖超分阶段的并行分片数")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--log-file", default=None, help="额外将调度日志写入指定文件")
    ap.add_argument("--intermediate", default=None, help="both 模式下第一阶段中间产物路径（仅单文件模式）")
    ap.add_argument("--reuse-intermediate", action="store_true", help="中间文件已存在就跳过第一阶段")
    ap.add_argument("--keep-intermediate", action="store_true", help="结束后保留中间文件")
    ap.add_argument("--keep-segments", action="store_true", help="结束后保留分段临时文件")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--ffprobe", default=None)
    # 补帧阶段参数（RIFE）
    ap.add_argument(
        "--target-fps",
        type=float,
        default=0.0,
        help="补帧目标帧率（支持非整数倍，如 60 可将 24fps/30fps 统一补到 60fps；默认 0 表示 2×）",
    )
    ap.add_argument("--vfi-segment", type=float, default=60.0, help="补帧分段秒数（断点续跑粒度）")
    ap.add_argument(
        "--vfi-batch",
        type=int,
        default=0,
        help="RIFE 单批帧对数（0=自动按分辨率与显存选择）",
    )
    ap.add_argument(
        "--vfi-chunk", type=int, default=0, help="单次搬上 GPU 的帧数（0=自动：4K+ 用 16，其余用 32）"
    )
    ap.add_argument(
        "--scene-threshold", type=float, default=0.25, help="切镜检测阈值 0~1（默认 0.25；0 关闭）"
    )
    ap.add_argument(
        "--static-threshold",
        type=float,
        default=1e-4,
        help="静止帧复用阈值（默认 1e-4；0 关闭）",
    )
    ap.add_argument(
        "--rife-scale",
        type=float,
        choices=[0.25, 0.5, 1.0],
        default=1.0,
        help="RIFE 光流尺度（默认 1.0；4K 大运动可设 0.5 提速）",
    )
    ap.add_argument("--vfi-model", default=None)
    ap.add_argument("--vfi-device", default="auto", help="auto / mps / cuda:0 / cpu")
    ap.add_argument("--vfi-dtype", choices=["auto", "fp16", "fp32"], default="auto")
    ap.add_argument(
        "--vfi-encoder",
        choices=list(VFI_ENCODERS),
        default="auto",
        help="补帧编码器（默认 auto：NVIDIA=hevc_nvenc，macOS=hevc_videotoolbox，无硬编=libx265）",
    )
    ap.add_argument(
        "--vfi-crf",
        type=int,
        default=0,
        help="补帧质量参数 CRF/CQ（0=自动按源码率与分辨率反解）",
    )
    ap.add_argument(
        "--vfi-bitrate-ratio",
        type=float,
        default=1.0,
        help="自动 CRF/CQ 的目标码率倍率（默认 1.0；>1 更保守更大）",
    )
    ap.add_argument(
        "--vfi-preset",
        default="auto",
        help="补帧编码预设（默认 auto：NVENC 用 p5，软编用 medium）",
    )
    ap.add_argument(
        "--vfi-quality",
        type=int,
        default=0,
        help="VideoToolbox 补帧质量 1~100（0=自动按源码率推导）",
    )
    ap.add_argument("--vfi-threads", type=int, default=4)
    ap.add_argument("--keyframe-align", action=argparse.BooleanOptionalAction, default=True)
    # AI 超分阶段参数（Spandrel 高速 / SeedVR2 精修）
    ap.add_argument(
        "--sr-engine",
        choices=list(ENGINE_CHOICES),
        default="spandrel",
        help="AI 超分引擎：spandrel（默认，高速独立 RealPLKSR/SPAN）或 seedvr2（单步扩散精修）",
    )
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--sr-model", default=None, help="AI 超分模型权重路径（按引擎自动发现）")
    ap.add_argument("--sr-device", default="auto", help="Spandrel 推理设备：auto / mps / cuda:0 / cpu")
    ap.add_argument("--sr-dtype", choices=["auto", "fp16", "fp32"], default="auto")
    ap.add_argument("--sr-batch", type=int, default=2, help="Spandrel 单批帧数（默认 2）")
    ap.add_argument("--sr-segment", type=float, default=30.0, help="Spandrel 分段秒数（默认 30s）")
    ap.add_argument("--spandrel-tile", type=int, default=0, help="Spandrel 瓦片尺寸（0=整帧直跑）")
    ap.add_argument("--spandrel-overlap", type=int, default=32, help="Spandrel 瓦片重叠（默认 32）")
    ap.add_argument("--sr-vae", default=None, help="SeedVR2 EMA VAE 路径（默认自动发现）")
    ap.add_argument(
        "--comfy-dir", default=None, help="ComfyUI 安装根目录（也可通过 MEDIABOOST_COMFY_DIR 指定）"
    )
    ap.add_argument(
        "--comfy-py", default=None, help="ComfyUI Python 路径（也可通过 MEDIABOOST_COMFY_PY 指定）"
    )
    ap.add_argument("--sr-segment-frames", type=int, default=41, help="SeedVR2 每段帧数（4n+1，默认 41）")
    ap.add_argument("--sr-overlap", type=int, default=4, help="SeedVR2 段前预热重叠帧数（默认 4）")
    ap.add_argument("--sr-chunk-frames", type=int, default=0, help="SeedVR2 显存时间分块帧数（0=自动）")
    ap.add_argument("--sr-temporal-overlap", type=int, default=1, help="SeedVR2 Latent 时间块重叠（默认 1）")
    ap.add_argument(
        "--sr-tile-size", type=int, default=1024, help="SeedVR2 VAE 空间分块大小（默认 1024；小显存可设 512）"
    )
    ap.add_argument("--sr-tile-overlap", type=int, default=64, help="SeedVR2 VAE 空间分块重叠（默认 64）")
    ap.add_argument(
        "--sr-color-fix", choices=list(COLOR_FIX_CHOICES), default="lab", help="SeedVR2 色彩校正算法"
    )
    ap.add_argument("--sr-seed", type=int, default=42)
    ap.add_argument("--sr-denoise", type=float, default=1.0)
    ap.add_argument("--encoder", default="auto")
    ap.add_argument("--quality", "-q", type=int, default=65)
    ap.add_argument("--preset", default="auto")
    ap.add_argument("--crf", "--cq", dest="crf", type=int, default=20)
    return ap


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MediaBoost 跨平台 AI 超分 + RIFE 补帧调度器")
    return add_arguments(ap)


def plan_batch_queue(
    files: Sequence[Path],
    out_dir: Path,
    args: argparse.Namespace,
    *,
    skip_fps: float,
    probe_fn=probe_video_meta,
) -> tuple[list[tuple[Path, Path, dict]], list[tuple[Path, str]]]:
    """Build deduplicated batch queue and skip list for an input directory."""
    queue_jobs: list[tuple[Path, Path, dict]] = []
    skipped: list[tuple[Path, str]] = []
    planned_dsts: set[Path] = set()

    for f in files:
        meta = probe_fn(f, args.ffprobe)
        if skip_fps > 0 and meta["fps"] >= skip_fps:
            skipped.append((f, f"已是 {meta['fps']:g}fps ≥ {skip_fps:g}"))
            continue
        dst = derive_batch_out_path(f, out_dir, meta, args)
        dst_res = dst.resolve()
        if dst_res == f.resolve():
            skipped.append((f, "输出路径与源文件相同"))
            continue
        if dst_res in planned_dsts:
            skipped.append((f, f"输出路径与队列中前序任务冲突 ({dst.name})"))
            continue
        if dst.exists() and not args.overwrite:
            skipped.append((f, f"目标已存在 ({dst.name})"))
            continue
        planned_dsts.add(dst_res)
        queue_jobs.append((f, dst, meta))

    return queue_jobs, skipped


def run_pipeline(args: argparse.Namespace) -> None:
    log_path = Path(args.log_file).expanduser() if args.log_file else None
    configure_logging(log_file=log_path)
    install_termination_handlers()

    vfi_workers = args.workers or default_workers()
    up_workers = args.upscale_workers or vfi_workers
    bind_cuda = sys.platform != "darwin" and bool(detect_nvidia_gpu_ids())
    rife_py = resolve_vfi_python() if args.task in ("vfi", "both") else None
    if args.task in ("upscale", "both"):
        if args.sr_engine == "seedvr2":
            comfy_py = resolve_comfy_python(default_comfy_dir(args.comfy_dir), args.comfy_py)
        else:
            comfy_py = resolve_vfi_python(extra_pkgs=("spandrel",))
    else:
        comfy_py = None

    # ---- 单文件模式
    if args.input:
        if not args.out:
            sys.exit("单文件模式必须指定 --out")
        src = Path(args.input).expanduser()
        if not src.exists():
            sys.exit(f"源文件不存在: {src}")
        workdir = (
            Path(args.workdir).expanduser()
            if args.workdir
            else make_job_workdir(default_work_dir("pipeline"), src)
        )
        final = Path(args.out).expanduser()
        ok = run_one_video(src, final, workdir, rife_py, comfy_py, vfi_workers, up_workers, bind_cuda, args)
        if not ok:
            sys.exit(1)
        return

    # ---- 目录批量模式
    in_dir = Path(args.input_dir).expanduser()
    if not in_dir.is_dir():
        sys.exit(f"输入目录不存在: {in_dir}")
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = (
        Path(args.workdir).expanduser()
        if args.workdir
        else default_work_dir("pipeline") / sanitize_name(in_dir.resolve().name, max_len=24, fallback="batch")
    )

    skip_fps = args.skip_fps_ge
    if skip_fps is None:
        if args.task in ("vfi", "both"):
            skip_fps = max(1.0, args.target_fps - 0.5) if args.target_fps > 0 else 50.0
        else:
            skip_fps = 0.0

    files = sorted(
        (
            p
            for p in in_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in VIDEO_EXTS
        ),
        key=natural_sort_key,
    )
    if not files:
        sys.exit(f"目录中没有找到视频文件: {in_dir}")

    queue_jobs, skipped = plan_batch_queue(files, out_dir, args, skip_fps=skip_fps)

    logger.info(
        "批量扫描: %s  共 %d 个视频 → 待处理 %d 个，跳过 %d 个%s",
        in_dir,
        len(files),
        len(queue_jobs),
        len(skipped),
        f"（每集间隔散热 {args.cooldown:g} 分钟）" if args.cooldown > 0 else "",
    )
    for f, reason in skipped:
        logger.info("  [跳过] %s  (%s)", f.name, reason)
    for i, (f, dst, meta) in enumerate(queue_jobs, 1):
        logger.info(
            "  [%d/%d] %s (%dx%d %gfps) → %s",
            i,
            len(queue_jobs),
            f.name,
            meta["W"],
            meta["H"],
            meta["fps"],
            dst.name,
        )

    if not queue_jobs:
        logger.info("没有需要处理的视频。")
        return

    t_batch = time.time()
    failed: list[str] = []
    for i, (f, dst, meta) in enumerate(queue_jobs, 1):
        logger.info("\n================ 队列 [%d/%d] %s ================", i, len(queue_jobs), f.name)
        job_work = make_job_workdir(work_root, f)
        ok = run_one_video(
            f, dst, job_work, rife_py, comfy_py, vfi_workers, up_workers, bind_cuda, args, meta=meta
        )
        if not ok:
            failed.append(f.name)
        if args.cooldown > 0 and i < len(queue_jobs) and not args.dry_run:
            resume_at = time.strftime("%H:%M:%S", time.localtime(time.time() + args.cooldown * 60))
            logger.info("\n>>> 本集已完成，休息散热 %g 分钟（预计 %s 继续下一集）…", args.cooldown, resume_at)
            time.sleep(args.cooldown * 60)

    logger.info(
        "\n批量任务结束：成功 %d/%d，总耗时 %.1f 分钟",
        len(queue_jobs) - len(failed),
        len(queue_jobs),
        (time.time() - t_batch) / 60,
    )
    if failed:
        logger.error("失败列表：%s", ", ".join(failed))
        sys.exit(1)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
