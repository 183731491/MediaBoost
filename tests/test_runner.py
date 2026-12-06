from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mediaboost.manifest import Manifest, cleanup_segment_files
from mediaboost.runner import (
    check_shard_done,
    finalize_shard_output,
    merge_sharded_parts,
    run_async_segment_pipeline,
)


def test_cleanup_segment_files_preserves_keep_out(tmp_path: Path):
    s0 = tmp_path / "seg0.mp4"
    s1 = tmp_path / "seg1.mp4"
    part = tmp_path / "part.mp4"
    final = tmp_path / "final.mp4"
    for p in (s0, s1, part, final):
        p.write_bytes(b"data")

    cleanup_segment_files(
        [{"out": str(s0)}, {"out": str(s1)}],
        parts=[part, final],
        keep_out=final,
    )
    assert not s0.exists()
    assert not s1.exists()
    assert not part.exists()
    assert final.exists()


def test_check_shard_done_requires_non_empty_output(tmp_path: Path):
    src = tmp_path / "in.mp4"
    out = tmp_path / "out.mp4"
    mf = Manifest(tmp_path / "manifest.json", src, {"k": 1})

    assert check_shard_done([{"i": 0}], out, mf) is False
    assert check_shard_done([], out, mf) is False

    out.write_bytes(b"")
    assert check_shard_done([], out, mf) is False

    out.write_bytes(b"ok")
    assert check_shard_done([], out, mf) is True
    assert mf.data["part"] == str(out)


def test_merge_sharded_parts_muxes_and_cleans_segments_and_parts(monkeypatch, tmp_path: Path):
    import mediaboost.runner as runner_mod

    src = tmp_path / "src.mp4"
    src.write_bytes(b"src")
    out = tmp_path / "final.mp4"
    workdir = tmp_path / "merge"

    shard_dirs: list[Path] = []
    seg_files: list[Path] = []
    part_files: list[Path] = []
    for k in range(2):
        sd = tmp_path / f"shard{k}"
        sd.mkdir()
        seg = sd / f"out_{k:04d}.mp4"
        part = sd / "part.mp4"
        seg.write_bytes(b"seg")
        part.write_bytes(b"part")
        (sd / "manifest.json").write_text(
            json.dumps({"part": str(part), "segments": [{"out": str(seg)}]}),
            encoding="utf-8",
        )
        shard_dirs.append(sd)
        seg_files.append(seg)
        part_files.append(part)

    calls: list[str] = []
    monkeypatch.setattr(runner_mod, "probe_video_full", lambda *_a: {"has_audio": True, "frames": 100})

    def fake_concat(_files, dst: Path, *_a, **_kw):
        calls.append("concat")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"video-only")

    def fake_mux(_vid, _src, dst: Path, *_a, **_kw):
        calls.append("mux")
        dst.write_bytes(b"muxed-final")

    monkeypatch.setattr(runner_mod, "concat_videos", fake_concat)
    monkeypatch.setattr(runner_mod, "mux_audio", fake_mux)

    merge_sharded_parts(
        merge_parts_spec=",".join(str(d) for d in shard_dirs),
        src=src,
        out=out,
        workdir=workdir,
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        keep_segments=False,
    )
    assert calls == ["concat", "mux"]
    assert out.read_bytes() == b"muxed-final"
    assert all(not p.exists() for p in seg_files)
    assert all(not p.exists() for p in part_files)
    assert not (workdir / "_merged_video.mp4").exists()


def test_finalize_shard_output_handles_multi_and_single_shard(monkeypatch, tmp_path: Path):
    import mediaboost.runner as runner_mod

    src = tmp_path / "src.mp4"
    src.write_bytes(b"src")
    seg0 = tmp_path / "seg0.mp4"
    seg0.write_bytes(b"s0")
    selected = [{"i": 0, "a": 0, "b": 9, "n": 10, "status": "done", "out": str(seg0), "frames_out": 20}]
    mf = Manifest(tmp_path / "manifest.json", src, {"k": 1})
    info = {"fps": 10.0, "has_audio": False}

    def fake_concat(_files, dst: Path, *_a, **_kw):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"cat")

    def fake_remux(_vid, dst: Path, *_a, **_kw):
        dst.write_bytes(b"remuxed")

    monkeypatch.setattr(runner_mod, "concat_videos", fake_concat)
    monkeypatch.setattr(runner_mod, "remux_faststart", fake_remux)

    # Multi-shard keeps segment files for merge stage and writes part file directly
    part_out = tmp_path / "part0.mp4"
    finalize_shard_output(
        selected=selected,
        manifest=mf,
        workdir=tmp_path,
        src=src,
        out=part_out,
        info=info,
        k=0,
        shard_n=2,
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        only=-1,
        limit=0,
        keep_segments=False,
    )
    assert part_out.read_bytes() == b"cat"
    assert seg0.exists()

    # Single-shard remuxes and cleans up segment file
    final_out = tmp_path / "final.mp4"
    finalize_shard_output(
        selected=selected,
        manifest=mf,
        workdir=tmp_path,
        src=src,
        out=final_out,
        info=info,
        k=0,
        shard_n=1,
        ffmpeg="ffmpeg",
        ffprobe="ffprobe",
        only=-1,
        limit=0,
        keep_segments=False,
    )
    assert final_out.read_bytes() == b"remuxed"
    assert not seg0.exists()


def test_upscale_does_not_couple_to_vfi_and_runner_stays_lazy():
    code = (
        "import sys; "
        "import mediaboost.upscale as u; "
        "import mediaboost.runner as r; "
        "assert 'mediaboost.vfi' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'av' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "assert 'spandrel' not in sys.modules; "
        "assert u.build_parser().prog and callable(r.run_async_segment_pipeline)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_run_async_segment_pipeline_overlap_modes_and_pipe_error(tmp_path: Path):
    np = pytest.importorskip("numpy")

    frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(5)]
    seen_blocks: list[tuple[int, int, bool]] = []

    def sink_cmd(out_file: Path) -> list[str]:
        return [
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                f"data = sys.stdin.buffer.read(); pathlib.Path({str(out_file)!r}).write_bytes(data)"
            ),
        ]

    # overlap=0 -> disjoint batches [0,1], [2,3], [4]
    out_disjoint = tmp_path / "disjoint.raw"
    written, decoded = run_async_segment_pipeline(
        frame_iter=iter(frames),
        encode_cmd=sink_cmd(out_disjoint),
        dst=out_disjoint,
        encoder="libx264",
        block_size=2,
        process_block=lambda blk, base, tail: seen_blocks.append((base, len(blk), tail)) or blk,
        overlap=0,
    )
    assert (written, decoded) == (5, 5)
    assert seen_blocks == [(0, 2, False), (2, 2, False), (4, 1, True)]
    assert out_disjoint.stat().st_size == 5 * 4 * 4 * 3

    # overlap=1 -> overlapping blocks [0,1,2], [2,3,4], [4]
    seen_blocks.clear()
    out_overlap = tmp_path / "overlap.raw"
    written2, decoded2 = run_async_segment_pipeline(
        frame_iter=iter(frames),
        encode_cmd=sink_cmd(out_overlap),
        dst=out_overlap,
        encoder="libx264",
        block_size=3,
        process_block=lambda blk, base, tail: seen_blocks.append((base, len(blk), tail)) or blk[:1],
        overlap=1,
    )
    assert decoded2 == 5 and written2 == len(seen_blocks)
    assert seen_blocks == [(0, 3, False), (2, 3, False), (4, 1, True)]

    # Encoder crash surfaces stderr cleanly
    fail_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('[hevc_nvenc] out of memory\\n'); sys.stderr.flush(); sys.exit(1)",
    ]
    with pytest.raises(RuntimeError, match="out of memory"):
        run_async_segment_pipeline(
            frame_iter=iter(frames),
            encode_cmd=fail_cmd,
            dst=tmp_path / "fail.mp4",
            encoder="hevc_nvenc",
            block_size=2,
            process_block=lambda blk, _b, _t: blk,
            overlap=0,
        )
