from __future__ import annotations

import shutil
import subprocess
import sys
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import pytest

from mediaboost.vfi import (
    _segment_encode_cmd,
    decode_from,
    mark_eof_remaining,
    normalize_vfi_encoder,
    plan_output_steps,
    plan_segments,
    probe,
    process_segment,
    resolve_out_fps_fraction,
    resolve_vfi_batch,
    resolve_vfi_chunk,
    resolve_vfi_crf,
    resolve_vfi_preset,
    resolve_vfi_quality,
)


def test_resolve_out_fps_fraction_and_non_integer_steps():
    assert resolve_out_fps_fraction(Fraction(24, 1), 0.0) == Fraction(48, 1)
    assert resolve_out_fps_fraction(Fraction(24, 1), 60.0) == Fraction(60, 1)
    assert resolve_out_fps_fraction(Fraction(24000, 1001), 59.94) == Fraction(60000, 1001)
    with pytest.raises(ValueError, match="必须高于源帧率"):
        resolve_out_fps_fraction(Fraction(60, 1), 60.0)

    # Verify exact disjoint partitioning across segments and chunks for 24 -> 60fps (2.5x)
    ratio = Fraction(24, 60)
    full = plan_output_steps(0, 11, ratio, is_first=True)
    # 12 frames [0..11] -> j in [0..floor(11 * 5/2)=27] => 28 frames
    assert len(full) == 28
    assert full[0] == (0, 0.0)
    assert full[1] == (0, pytest.approx(0.4))
    assert full[2] == (0, pytest.approx(0.8))
    assert full[3] == (1, pytest.approx(0.2))
    assert full[4] == (1, pytest.approx(0.6))
    assert full[5] == (2, 0.0)

    # Split into 2 overlapping segments [0..5] and [5..11] -> must match full timeline exactly
    seg0 = plan_output_steps(0, 5, ratio, is_first=True)
    seg1 = plan_output_steps(5, 11, ratio, is_first=False)
    reconstructed = [(i, a) for i, a in seg0] + [(5 + i, a) for i, a in seg1]
    assert len(reconstructed) == len(full)
    for (i1, a1), (i2, a2) in zip(reconstructed, full, strict=True):
        assert i1 == i2 and a1 == pytest.approx(a2)


def test_plan_segments_aligns_to_keyframes_with_overlap():
    segs = plan_segments(total_frames=300, fps=30.0, segment=3.0, kfs=[0, 90, 180, 270])
    assert segs[0]["a"] == 0 and segs[0]["b"] == 90
    assert segs[1]["a"] == 90 and segs[1]["b"] == 180
    assert segs[2]["a"] == 180 and segs[2]["b"] == 270
    assert segs[-1]["b"] == 299
    assert segs[-1].get("tail") is True


def test_plan_segments_without_keyframes_and_tiny_segment_no_infinite_loop():
    segs = plan_segments(total_frames=250, fps=30.0, segment=3.0, kfs=[])
    assert segs[0]["a"] == 0
    assert segs[-1]["b"] == 249
    for prev, nxt in zip(segs, segs[1:], strict=False):
        assert prev["b"] == nxt["a"]

    tiny_segs = plan_segments(total_frames=10, fps=30.0, segment=0.01, kfs=[])
    assert tiny_segs[0]["a"] == 0
    assert tiny_segs[-1]["b"] == 9


def test_normalize_vfi_encoder_cross_platform():
    assert normalize_vfi_encoder("hevc_nvenc", platform="darwin") == "hevc_videotoolbox"
    assert normalize_vfi_encoder("hevc_videotoolbox", platform="win32", nvenc_available=True) == "hevc_nvenc"
    assert normalize_vfi_encoder("hevc_videotoolbox", platform="win32", nvenc_available=False) == "libx265"
    assert normalize_vfi_encoder("h264_videotoolbox", platform="win32", nvenc_available=False) == "libx264"


def test_segment_encode_cmd_bt709_pc_range_and_nvenc(tmp_path: Path):
    info = {
        "W": 1920,
        "H": 1080,
        "out_fps_frac": Fraction(60000, 1001),
        "color": {"space": "bt709", "primaries": "bt709", "trc": "bt709", "range": "tv"},
    }
    args = Namespace(encoder="hevc_videotoolbox", quality=75, crf=16, preset="veryfast")
    cmd = _segment_encode_cmd("/usr/bin/ffmpeg", info, tmp_path / "out.mp4", args)
    assert "60000/1001" in cmd
    assert "hevc_videotoolbox" in cmd
    assert "hvc1" in cmd
    assert any("out_color_matrix=bt709:out_range=tv" in part for part in cmd)

    info_pc = {**info, "color": {"space": "bt709", "primaries": "bt709", "trc": "bt709", "range": "pc"}}
    cmd_pc = _segment_encode_cmd("/usr/bin/ffmpeg", info_pc, tmp_path / "out_pc.mp4", args)
    assert any("out_range=pc" in part for part in cmd_pc)
    assert "-color_range" in cmd_pc and cmd_pc[cmd_pc.index("-color_range") + 1] == "pc"

    args_nv = Namespace(encoder="hevc_nvenc", quality=75, crf=18, preset="veryfast")
    cmd_nv = _segment_encode_cmd("ffmpeg.exe", info, tmp_path / "out_nv.mp4", args_nv)
    assert "hevc_nvenc" in cmd_nv
    assert "-rc" in cmd_nv and "vbr" in cmd_nv
    assert "-cq" in cmd_nv and "18" in cmd_nv
    assert "-preset" in cmd_nv and "p2" in cmd_nv

    args_x264_auto = Namespace(encoder="libx264", quality=75, crf=18, preset="auto")
    cmd_x264 = _segment_encode_cmd("ffmpeg", info, tmp_path / "out_x264.mp4", args_x264_auto)
    assert cmd_x264[cmd_x264.index("-preset") + 1] == "medium"


def test_vfi_probe_handles_missing_container_and_stream_duration(monkeypatch, tmp_path: Path):
    import types

    import mediaboost.vfi as vfi_mod

    class FakeStream:
        type = "video"
        average_rate = Fraction(24, 1)
        guessed_rate = Fraction(24, 1)
        duration = None
        time_base = Fraction(1, 1000)
        frames = 240
        width = 1280
        height = 720
        start_time = None

    class FakeStreams:
        def __init__(self, stream):
            self.video = [stream]

        def __iter__(self):
            return iter(self.video)

    class FakeContainer:
        duration = None
        streams = FakeStreams(FakeStream())

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    fake_av = types.SimpleNamespace(time_base=1_000_000, open=lambda *_a, **_kw: FakeContainer())
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setattr(vfi_mod, "probe_color", lambda *_a, **_kw: {"space": "bt709"})

    info = probe(tmp_path / "nodur.mkv", "ffprobe")
    assert info["frames"] == 240
    assert info["duration"] == pytest.approx(10.0)


def test_mark_eof_remaining_marks_following_pending_segments():
    segs = [
        {"i": 0, "status": "done"},
        {"i": 1, "status": "done"},
        {"i": 2, "status": "pending"},
        {"i": 3, "status": "pending"},
    ]
    mark_eof_remaining(segs, after_index=1)
    assert segs[0]["status"] == "done"
    assert segs[1]["status"] == "done"
    assert segs[2]["status"] == "skipped_eof"
    assert segs[3]["status"] == "skipped_eof"


def test_resolve_vfi_batch_auto_and_explicit():
    assert resolve_vfi_batch(0, 1920, 1080) == 8
    assert resolve_vfi_batch(0, 2560, 1440) == 8
    # 3840x1608 = 6.2Mpx：batch 4 单卡约 18 GB，仍在 24 GB 内，保留 4
    assert resolve_vfi_batch(0, 3840, 1608) == 4
    assert resolve_vfi_batch(0, 3840, 1640) == 4
    # 3840x2160 = 8.3Mpx：batch 4 曾打满 23.8/24 GB 导致 NVENC 段编码失败（[Errno 22]）
    assert resolve_vfi_batch(0, 3840, 2160) == 2
    assert resolve_vfi_batch(0, 5120, 2880) == 2
    # 3.7Mpx（2560x1440 之上的常见档）仍可 4
    assert resolve_vfi_batch(0, 2560, 1600) == 8
    assert resolve_vfi_batch(0, 3000, 2000) == 4
    assert resolve_vfi_batch(6, 3840, 2160) == 6
    assert resolve_vfi_batch(2, 1920, 1080) == 2
    # VRAM-aware caps on smaller GPUs
    assert resolve_vfi_batch(0, 1920, 1080, vram_gb=24.0) == 8
    assert resolve_vfi_batch(0, 1920, 1080, vram_gb=12.0) == 4
    assert resolve_vfi_batch(0, 3840, 1608, vram_gb=12.0) == 2
    assert resolve_vfi_batch(0, 3840, 2160, vram_gb=8.0) == 1


def test_smart_vfi_auto_profile_adapts_to_input_metadata():
    # Chunk adapts to resolution
    assert resolve_vfi_chunk(0, 1920, 1080) == 32
    assert resolve_vfi_chunk(0, 3840, 1608) == 16
    assert resolve_vfi_chunk(24, 3840, 2160) == 24

    # 1080p 30->60fps @ 2.53 Mbps (e.g. 凡人百世书) -> cq 29
    assert (
        resolve_vfi_crf(
            0,
            width=1920,
            height=1080,
            src_fps=30.0,
            out_fps=60.0,
            src_bitrate=2.53e6,
            encoder="hevc_nvenc",
        )
        == 29
    )
    # 4K 25->60fps @ 9.01 Mbps (e.g. 沧元图) -> cq 28
    assert (
        resolve_vfi_crf(
            0,
            width=3840,
            height=2160,
            src_fps=25.0,
            out_fps=60.0,
            src_bitrate=9.01e6,
            encoder="hevc_nvenc",
        )
        == 28
    )
    # High-bitrate Blu-ray clamps to 16; missing bitrate falls back cleanly; explicit wins
    assert (
        resolve_vfi_crf(
            0,
            width=1920,
            height=1080,
            src_fps=24.0,
            out_fps=48.0,
            src_bitrate=20.0e6,
            encoder="hevc_nvenc",
        )
        == 16
    )
    assert (
        resolve_vfi_crf(
            0,
            width=1920,
            height=1080,
            src_fps=30.0,
            out_fps=60.0,
            src_bitrate=0.0,
            encoder="hevc_nvenc",
        )
        == 24
    )
    assert (
        resolve_vfi_crf(
            0,
            width=1920,
            height=1080,
            src_fps=30.0,
            out_fps=60.0,
            src_bitrate=0.0,
            encoder="libx264",
        )
        == 20
    )
    assert (
        resolve_vfi_crf(
            18,
            width=1920,
            height=1080,
            src_fps=30.0,
            out_fps=60.0,
            src_bitrate=2.53e6,
            encoder="hevc_nvenc",
        )
        == 18
    )

    # Preset & VideoToolbox quality auto-resolution
    assert resolve_vfi_preset("auto", "hevc_nvenc") == "p5"
    assert resolve_vfi_preset("auto", "libx265") == "medium"
    assert resolve_vfi_preset("p3", "hevc_nvenc") == "p3"
    assert resolve_vfi_quality(0, crf_equiv=16) == 80
    assert resolve_vfi_quality(0, crf_equiv=29) == 64
    assert resolve_vfi_quality(72, crf_equiv=29) == 72


def test_vfi_process_segment_surfaces_ffmpeg_stderr_on_pipe_failure(monkeypatch, tmp_path: Path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    import mediaboost.vfi as vfi_mod
    from mediaboost.models.ifnet import IFNet

    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
    monkeypatch.setattr(vfi_mod, "decode_from", lambda *_a, **_kw: iter(frames))

    # Replace ffmpeg invocation with a Python child that prints an NVENC OOM stderr and exits immediately.
    monkeypatch.setattr(
        vfi_mod,
        "_segment_encode_cmd",
        lambda *_a, **_kw: [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('[hevc_nvenc] OpenEncodeSessionEx failed: out of memory\\n'); sys.stderr.flush(); sys.exit(1)",
        ],
    )

    model = IFNet(head_ch=4, channels=(16, 16, 16, 16, 16)).eval()
    info = {
        "W": 64,
        "H": 64,
        "fps": 10.0,
        "fps_frac": Fraction(10, 1),
        "out_fps_frac": Fraction(20, 1),
        "start_time": 0.0,
        "color": {},
    }
    args = Namespace(
        chunk=4,
        batch=0,
        scene_threshold=0.0,
        encoder="hevc_nvenc",
        crf=16,
        preset="veryfast",
        quality=75,
        limit=4,
    )
    seg = {"i": 0, "a": 0, "b": 3, "n": 4}
    with pytest.raises(RuntimeError) as exc_info:
        process_segment(
            model, tmp_path / "in.mp4", tmp_path / "out.mp4", seg, info, args, "ffmpeg", "cpu", torch.float32
        )

    msg = str(exc_info.value)
    assert "hevc_nvenc" in msg
    assert "exit=1" in msg
    assert "out of memory" in msg
    assert "NVENC 编码器异常退出" in msg


def test_vfi_help_does_not_import_torch():
    """Importing mediaboost.vfi and printing --help must not require torch or av."""
    code = (
        "import sys; "
        "import mediaboost.vfi as v; "
        "assert 'torch' not in sys.modules; "
        "assert 'av' not in sys.modules; "
        "p = v.build_parser(); "
        "assert p.prog"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)
def test_vfi_process_segment_and_nonzero_start_time_e2e(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("av")
    from mediaboost.models.ifnet import IFNet

    src = tmp_path / "offset.ts"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=10:duration=1.2",
            "-output_ts_offset",
            "5.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ],
        check=True,
    )

    info = probe(src, "ffprobe")
    assert info["start_time"] >= 4.9

    # Decoding segment 1 (starting at frame 6) must still yield 6 frames despite 5s PTS offset
    frames = list(decode_from(src, 6, info["fps"], 6, start_time=info["start_time"]))
    assert len(frames) == 6

    model = IFNet(head_ch=4, channels=(16, 16, 16, 16, 16)).eval()
    args = Namespace(
        chunk=8,
        batch=4,
        scene_threshold=0.0,
        encoder="libx264",
        crf=23,
        preset="ultrafast",
        quality=75,
        limit=12,
    )
    seg0 = {"i": 0, "a": 0, "b": 5, "n": 6}
    seg1 = {"i": 1, "a": 5, "b": 11, "n": 7, "tail": True}

    out0 = tmp_path / "out0.mp4"
    out1 = tmp_path / "out1.mp4"
    w0, in0, _ = process_segment(model, src, out0, seg0, info, args, "ffmpeg", "cpu", torch.float32)
    w1, in1, _ = process_segment(model, src, out1, seg1, info, args, "ffmpeg", "cpu", torch.float32)
    # 6 input frames -> 2*6 - 1 = 11 output frames; segment 1 skips overlap frame -> 2*(7-1) = 12 frames
    assert (w0, in0) == (11, 6)
    assert (w1, in1) == (12, 7)
    assert out0.exists() and out1.exists()

    # Non-integer 2.5x (10fps -> 25fps) across 2 overlapping segments: floor(11 * 2.5) + 1 = 28 total frames
    info_25 = probe(src, "ffprobe", target_fps=25.0)
    assert info_25["out_fps_frac"] == Fraction(25, 1)
    out25_0 = tmp_path / "out25_0.mp4"
    out25_1 = tmp_path / "out25_1.mp4"
    w25_0, in25_0, _ = process_segment(
        model, src, out25_0, seg0, info_25, args, "ffmpeg", "cpu", torch.float32
    )
    w25_1, in25_1, _ = process_segment(
        model, src, out25_1, seg1, info_25, args, "ffmpeg", "cpu", torch.float32
    )
    assert (in25_0, in25_1) == (6, 7)
    assert (w25_0, w25_1) == (13, 15)
    assert w25_0 + w25_1 == 28
    assert out25_0.exists() and out25_1.exists()


def test_vfi_static_frame_skip_bypasses_model_inference(monkeypatch, tmp_path: Path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    import mediaboost.vfi as vfi_mod

    identical = [np.full((64, 64, 3), 42, dtype=np.uint8) for _ in range(4)]
    monkeypatch.setattr(vfi_mod, "decode_from", lambda *_a, **_kw: iter(identical))
    out_raw = tmp_path / "static.raw"
    monkeypatch.setattr(
        vfi_mod,
        "_segment_encode_cmd",
        lambda *_a, **_kw: [
            sys.executable,
            "-c",
            f"import pathlib, sys; pathlib.Path({str(out_raw)!r}).write_bytes(sys.stdin.buffer.read())",
        ],
    )

    class FailIfCalledModel:
        pad_align = 64

        def encode(self, _x):
            raise AssertionError("model.encode should not run on identical static frames")

        def __call__(self, *_a, **_kw):
            raise AssertionError("model forward should not run on identical static frames")

    info = {
        "W": 64,
        "H": 64,
        "fps": 10.0,
        "fps_frac": Fraction(10, 1),
        "out_fps_frac": Fraction(20, 1),
        "start_time": 0.0,
        "color": {},
    }
    args = Namespace(
        chunk=8,
        batch=2,
        scene_threshold=0.25,
        static_threshold=1e-4,
        encoder="libx264",
        crf=23,
        preset="ultrafast",
        quality=75,
        limit=4,
    )
    seg = {"i": 0, "a": 0, "b": 3, "n": 4}
    written, decoded, cuts = process_segment(
        FailIfCalledModel(), tmp_path / "in.mp4", out_raw, seg, info, args, "ffmpeg", "cpu", torch.float32
    )
    assert (written, decoded, cuts) == (7, 4, 0)
    assert out_raw.stat().st_size == 7 * 64 * 64 * 3
