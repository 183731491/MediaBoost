"""Shared PyTorch runtime helpers, 3-stage async segment pipeline, and sharded merge/finalize."""

from __future__ import annotations

import contextlib
import json
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from mediaboost.manifest import Manifest, cleanup_segment_files, is_segment_ready
from mediaboost.media import (
    PipeStderrCollector,
    atomic_output,
    concat_videos,
    count_frames,
    format_ffmpeg_pipe_error,
    mux_audio,
    probe_video_full,
    remux_faststart,
)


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


def empty_torch_cache(device: str) -> None:
    if not device.startswith(("mps", "cuda")):
        return
    import torch

    if device.startswith("mps"):
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


def _stop_ffmpeg_pipe(proc: subprocess.Popen, *, wait_first: bool) -> int:
    """Terminate a piped FFmpeg process cleanly, giving it a brief window to flush stderr when wait_first=True."""
    if wait_first:
        try:
            return proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(Exception):
                proc.terminate()
            try:
                return proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    proc.kill()
                return proc.wait()

    with contextlib.suppress(Exception):
        proc.terminate()
    try:
        return proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(Exception):
            proc.kill()
        return proc.wait()


def run_async_segment_pipeline(
    *,
    frame_iter: Iterable[Any],
    encode_cmd: Sequence[str],
    dst: Path,
    encoder: str,
    block_size: int,
    process_block: Callable[[list[Any], int, bool], list[Any]],
    device: str = "cpu",
    overlap: int = 0,
) -> tuple[int, int]:
    """Run a 3-stage async segment pipeline: decoder thread -> main GPU thread -> FFmpeg encoder thread.

    overlap=1 keeps the trailing frame of each block as the leading frame of the next block (used by VFI);
    overlap=0 emits disjoint frame batches (used by per-frame Spandrel super-resolution).
    """
    import numpy as np

    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        list(encode_cmd),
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

    def put_safe(q: queue.Queue, item: Any) -> bool:
        while not stop_ev.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def get_safe(q: queue.Queue) -> tuple[bool, Any]:
        while not stop_ev.is_set():
            try:
                return True, q.get(timeout=0.2)
            except queue.Empty:
                continue
        return False, None

    def decoder_worker() -> None:
        buf: list[Any] = []
        base = 0
        try:
            for fr in frame_iter:
                if stop_ev.is_set():
                    return
                stats["decoded"] += 1
                buf.append(fr)
                if len(buf) >= block_size:
                    if not put_safe(dec_q, (buf, base, False)):
                        return
                    if overlap > 0:
                        step = max(1, len(buf) - overlap)
                        base += step
                        buf = buf[step:]
                    else:
                        base += len(buf)
                        buf = []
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

    t_dec = threading.Thread(target=decoder_worker, name="mb-decoder", daemon=True)
    t_enc = threading.Thread(target=encoder_worker, name="mb-encoder", daemon=True)
    t_dec.start()
    t_enc.start()

    try:
        while not stop_ev.is_set():
            ok, item = get_safe(dec_q)
            if not ok or item is None:
                break
            blk, base_idx, is_tail = item
            frames_out = process_block(blk, base_idx, is_tail)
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
            # When encoder exited on its own (e.g. NVENC OOM), wait briefly so it flushes stderr first.
            rc = _stop_ffmpeg_pipe(proc, wait_first=bool(pipe_errors and not errors))
        else:
            put_safe(enc_q, None)
            t_dec.join(timeout=10.0)
            t_enc.join()
            if proc.stdin:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            rc = proc.wait()
        stderr_tail = stderr_collector.text()
        empty_torch_cache(device)

    if errors:
        raise errors[0]
    if pipe_errors:
        raise RuntimeError(
            format_ffmpeg_pipe_error(dst, encoder, rc, stderr_tail, exc=pipe_errors[0])
        ) from pipe_errors[0]
    if rc != 0:
        raise RuntimeError(format_ffmpeg_pipe_error(dst, encoder, rc, stderr_tail))
    if stats["written"] == 0:
        if dst.exists():
            with contextlib.suppress(OSError):
                dst.unlink()
        return 0, stats["decoded"]
    return stats["written"], stats["decoded"]


def encode_frames_pipe(
    frames_iter: Iterable[Any],
    encode_cmd: Sequence[str],
    dst: Path,
    encoder: str,
) -> int:
    """Write an iterable of uint8 RGB24 numpy frames synchronously into a piped FFmpeg process."""
    import numpy as np

    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        list(encode_cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stderr is not None
    stderr_collector = PipeStderrCollector(proc.stderr)
    written = 0
    try:
        for frame_u8 in frames_iter:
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
            rc = _stop_ffmpeg_pipe(proc, wait_first=True)
        stderr_tail = stderr_collector.text()
        raise RuntimeError(format_ffmpeg_pipe_error(dst, encoder, rc, stderr_tail, exc=exc)) from exc
    except BaseException:
        with contextlib.suppress(Exception):
            proc.stdin.close()
        _stop_ffmpeg_pipe(proc, wait_first=False)
        raise

    stderr_tail = stderr_collector.text()
    if rc != 0:
        raise RuntimeError(format_ffmpeg_pipe_error(dst, encoder, rc, stderr_tail))
    return written


def print_segment_status(segs: Sequence[dict[str, Any]], *, show_warmup: bool = False) -> None:
    done = sum(1 for s in segs if is_segment_ready(s))
    pct = done / max(len(segs), 1) * 100
    print(f"段数 {len(segs)}，已完成 {done}（{pct:.1f}%）")
    view: list[Any] = list(segs[:5]) + ["…"] + list(segs[-5:]) if len(segs) > 10 else list(segs)
    for s in view:
        if isinstance(s, dict):
            warmup = f" (预热={s.get('trim_head', 0)})" if show_warmup else ""
            print(f"  #{s['i']:4d}  帧[{s['a']},{s['b']}]{warmup}  {s['status']}")
        else:
            print(f"  {s}")


def check_shard_done(todo: Sequence[dict[str, Any]], out: Path, manifest: Manifest) -> bool:
    """Return True if no segments remain and output already exists and is non-empty."""
    if todo:
        return False
    out_ready = out.exists() and out.stat().st_size > 0
    print("本分片已全部完成" + (f"，结果在 {out}" if out_ready else ""), flush=True)
    if out_ready:
        if manifest.data.get("part") != str(out):
            manifest.data["part"] = str(out)
            manifest.save()
        return True
    return False


def merge_sharded_parts(
    *,
    merge_parts_spec: str,
    src: Path,
    out: Path,
    workdir: Path,
    ffmpeg: str,
    ffprobe: str,
    keep_segments: bool,
    count_output_frames: bool = False,
) -> None:
    """Concatenate finished shard part files, losslessly mux source audio, and clean up intermediates."""
    parts: list[Path] = []
    part_manifests: list[dict[str, Any]] = []
    for d_str in merge_parts_spec.split(","):
        dd = Path(d_str.strip()).expanduser()
        mf = json.loads((dd / "manifest.json").read_text(encoding="utf-8"))
        part = mf.get("part")
        if not part or not Path(part).exists():
            sys.exit(f"{dd} 还没有 part 文件（分片未跑完？）")
        parts.append(Path(part))
        part_manifests.append(mf)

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

    size_gb = out.stat().st_size / 2**30
    if count_output_frames:
        got = count_frames(ffprobe, out)
        print(f"完成: {out}  ({size_gb:.2f} GB)  帧数 {got} / 源 {src_info['frames']}", flush=True)
    else:
        print(f"完成: {out}  ({size_gb:.2f} GB)", flush=True)

    if not keep_segments:
        all_segs = [seg for mf in part_manifests for seg in mf.get("segments", [])]
        cleanup_segment_files(all_segs, parts=parts, keep_out=out)


def finalize_shard_output(
    *,
    selected: Sequence[dict[str, Any]],
    manifest: Manifest,
    workdir: Path,
    src: Path,
    out: Path,
    info: dict[str, Any],
    k: int,
    shard_n: int,
    ffmpeg: str,
    ffprobe: str,
    only: int,
    limit: int,
    keep_segments: bool,
    total_target_frames: int | None = None,
) -> None:
    """Concatenate finished segments for a shard (and mux audio when shard_n == 1)."""
    unresolved = [s for s in selected if not is_segment_ready(s) and s.get("status") != "skipped_eof"]
    files = [Path(s["out"]) for s in selected if is_segment_ready(s) and s.get("frames_out")]
    if unresolved or not files:
        print(f"还有 {len(unresolved)} 段没跑完，先不拼接", flush=True)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    if shard_n > 1:
        print("注意：这是本分片的纯视频 part 文件，全部分片跑完后用 --merge-parts 合并并合入音轨", flush=True)
        with atomic_output(out) as tmp_out:
            concat_videos(files, tmp_out, workdir / f"concat_{k}.txt", ffmpeg)
        manifest.data["part"] = str(out)
        manifest.save()
        print(f"完成分片: {out}  ({out.stat().st_size / 2**30:.2f} GB)", flush=True)
        return

    video_only = workdir / f"_video_{shard_n}_{k}.mp4"
    concat_videos(files, video_only, workdir / f"concat_{k}.txt", ffmpeg)
    try:
        with atomic_output(out) as tmp_out:
            if info["has_audio"]:
                if only < 0 and not limit:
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
    size_gb = out.stat().st_size / 2**30
    if total_target_frames is not None:
        got = count_frames(ffprobe, out)
        print(f"完成: {out}  ({size_gb:.2f} GB)  帧数 {got} / 目标 {total_target_frames}", flush=True)
    else:
        print(f"完成: {out}  ({size_gb:.2f} GB)", flush=True)

    if not keep_segments:
        cleanup_segment_files(selected)
