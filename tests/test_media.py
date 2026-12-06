from __future__ import annotations

import io
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from mediaboost.media import (
    PipeStderrCollector,
    atomic_output,
    count_frames,
    detect_nvidia_gpu_ids,
    fmt_eta,
    format_concat_entry,
    format_exit_code,
    format_ffmpeg_pipe_error,
    format_rate,
    mux_audio,
    normalize_exit_code,
    normalize_fps_fraction,
    parse_rate_str,
    probe_video_full,
    remux_faststart,
    write_concat_list,
)


def test_parse_rate_str_handles_zero_and_invalid_inputs():
    assert parse_rate_str("30000/1001") == pytest.approx(29.97002997)
    assert parse_rate_str("60") == 60.0
    assert parse_rate_str("0/0") == 0.0
    assert parse_rate_str("0/1", fallback=30.0) == 30.0
    assert parse_rate_str("N/A", fallback=24.0) == 24.0
    assert parse_rate_str(None, fallback=25.0) == 25.0


def test_normalize_fps_fraction_standard_rates():
    class FakeAVRational:
        def __init__(self, numerator: int, denominator: int):
            self.numerator = numerator
            self.denominator = denominator

    assert normalize_fps_fraction(Fraction(2997, 100)) == Fraction(30000, 1001)
    assert normalize_fps_fraction(Fraction(23976, 1000)) == Fraction(24000, 1001)
    assert normalize_fps_fraction(Fraction(60, 1)) == Fraction(60, 1)
    assert normalize_fps_fraction(None) == Fraction(30, 1)
    assert normalize_fps_fraction(Fraction(0, 1)) == Fraction(30, 1)
    # PyAV AVRational (no limit_denominator) and slightly-off container avg_frame_rate
    assert normalize_fps_fraction(FakeAVRational(80203776, 3342053)) == Fraction(24, 1)
    non_std = normalize_fps_fraction(FakeAVRational(123456, 10001))
    assert isinstance(non_std, Fraction) and non_std.denominator <= 1001


def test_format_rate():
    assert format_rate(Fraction(60, 1)) == "60"
    assert format_rate(Fraction(60000, 1001)) == "60000/1001"


def test_fmt_eta():
    assert fmt_eta(-1) == "--"
    assert fmt_eta(float("inf")) == "--"
    assert fmt_eta(42.4) == "42s"
    assert fmt_eta(125) == "2m05s"
    assert fmt_eta(3665) == "1h01m"


def test_format_concat_entry_escapes_single_quotes(tmp_path: Path):
    weird = tmp_path / "Don't Stop '26.mp4"
    weird.write_bytes(b"")
    line = format_concat_entry(weird)
    assert line.startswith("file '")
    assert line.endswith("'\n")
    assert r"Don'\''t Stop '\''26.mp4" in line


def test_write_concat_list(tmp_path: Path):
    f1 = tmp_path / "a'b.mp4"
    f2 = tmp_path / "c.mp4"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    lst = tmp_path / "sub" / "concat.txt"
    write_concat_list([f1, f2], lst)
    lines = lst.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert r"a'\''b.mp4" in lines[0]


def test_atomic_output_commits_on_success(tmp_path: Path):
    dst = tmp_path / "nested" / "out.mp4"
    with atomic_output(dst) as tmp:
        assert tmp != dst
        assert tmp.suffix == ".mp4"
        tmp.write_bytes(b"video-data")
        assert not dst.exists()
    assert dst.read_bytes() == b"video-data"
    assert not tmp.exists()


def test_atomic_output_cleans_up_on_error(tmp_path: Path):
    dst = tmp_path / "out.mp4"
    tmp_seen: Path | None = None
    with pytest.raises(RuntimeError, match="boom"), atomic_output(dst) as tmp:
        tmp_seen = tmp
        tmp.write_bytes(b"partial")
        raise RuntimeError("boom")
    assert not dst.exists()
    assert tmp_seen is not None and not tmp_seen.exists()


def test_probe_video_full_fallbacks_and_errors(monkeypatch, tmp_path: Path):
    payload = {
        "streams": [
            {
                "codec_type": "video",
                "width": 1280,
                "height": 720,
                "avg_frame_rate": "0/0",
                "r_frame_rate": "0/0",
                "duration": "2.0",
            },
            {"codec_type": "audio"},
        ],
        "format": {"duration": "N/A"},
    }

    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    info = probe_video_full("ffprobe", tmp_path / "clip.ts")
    assert info == {"W": 1280, "H": 720, "fps": 30.0, "frames": 60, "duration": 2.0, "has_audio": True}

    def fake_audio_only(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, stdout=json.dumps({"streams": [{"codec_type": "audio"}], "format": {}}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_audio_only)
    with pytest.raises(RuntimeError, match="未找到视频流"):
        probe_video_full("ffprobe", tmp_path / "audio.m4a")


def test_count_frames_handles_na(monkeypatch, tmp_path: Path):
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, stdout="N/A\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert count_frames("ffprobe", tmp_path / "clip.mp4") == 0


def test_pipe_stderr_collector_and_format_ffmpeg_pipe_error(tmp_path: Path):
    stream = io.BytesIO(b"A" * 100 + b"NVENC out of memory")
    collector = PipeStderrCollector(stream, max_bytes=32)
    text = collector.text()
    assert text.endswith("NVENC out of memory")
    assert len(text) <= 32

    msg_nv = format_ffmpeg_pipe_error(
        tmp_path / "seg.mp4",
        "hevc_nvenc",
        1,
        "[hevc_nvenc] OpenEncodeSessionEx failed: out of memory",
        exc=OSError(22, "Invalid argument"),
    )
    assert "hevc_nvenc" in msg_nv
    assert "exit=1" in msg_nv
    assert "Invalid argument" in msg_nv
    assert "out of memory" in msg_nv
    assert "NVENC 编码器异常退出" in msg_nv

    msg_x264 = format_ffmpeg_pipe_error(tmp_path / "seg.mp4", "libx264", 1, "bad option")
    assert "libx264" in msg_x264
    assert "bad option" in msg_x264
    assert "NVENC 编码器异常退出" not in msg_x264


def test_exit_code_is_normalized_from_windows_unsigned(tmp_path: Path):
    assert normalize_exit_code(4294967274) == -22
    assert normalize_exit_code(1) == 1
    assert normalize_exit_code(0) == 0
    assert normalize_exit_code(None) is None
    assert format_exit_code(4294967274) == "-22"
    assert format_exit_code(None) == "?"

    msg = format_ffmpeg_pipe_error(tmp_path / "seg.mp4", "hevc_nvenc", 4294967274, "")
    assert "exit=-22" in msg
    assert "4294967274" not in msg


def test_nvenc_hint_skipped_for_argument_errors(tmp_path: Path):
    # 参数解析错误（如 --preset bogus）跟显存无关，不应该建议降 batch。
    msg = format_ffmpeg_pipe_error(
        tmp_path / "seg.mp4",
        "hevc_nvenc",
        4294967274,
        '[hevc_nvenc] Unable to parse option value "bogus"\n'
        "[hevc_nvenc] Error setting option preset to value bogus.\n"
        "Error opening output files: Invalid argument",
        exc=OSError(22, "Invalid argument"),
    )
    assert "NVENC 编码器异常退出" not in msg
    assert "exit=-22" in msg

    # 编码器没输出任何 stderr 就退出（历史 batch 8 崩溃）仍然给出降 batch 提示。
    msg_empty = format_ffmpeg_pipe_error(tmp_path / "seg.mp4", "hevc_nvenc", 1, "")
    assert "NVENC 编码器异常退出" in msg_empty


def test_detect_nvidia_gpu_ids_respects_cuda_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1, 3")
    assert detect_nvidia_gpu_ids() == ["1", "3"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert detect_nvidia_gpu_ids() == []

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert detect_nvidia_gpu_ids() == []


def test_faststart_flag_only_added_for_mp4_containers(monkeypatch, tmp_path: Path):
    import mediaboost.media as media_mod

    seen_cmds: list[list[str]] = []
    monkeypatch.setattr(media_mod, "run_ffmpeg", lambda cmd, **_kw: seen_cmds.append(list(cmd)))

    mux_audio(tmp_path / "v.mp4", tmp_path / "s.mkv", tmp_path / "out.mkv", "ffmpeg", copy_audio=True)
    mux_audio(tmp_path / "v.mp4", tmp_path / "s.mp4", tmp_path / "out.mp4", "ffmpeg", copy_audio=True)
    remux_faststart(tmp_path / "v.mp4", tmp_path / "out.mkv", "ffmpeg")
    remux_faststart(tmp_path / "v.mp4", tmp_path / "out.mp4", "ffmpeg")

    assert "-movflags" not in seen_cmds[0]
    assert "-map" in seen_cmds[0] and "0:s?" in seen_cmds[0]
    assert "-c:s" in seen_cmds[0] and "-map_chapters" in seen_cmds[0]
    assert "-movflags" in seen_cmds[1]
    assert "0:s?" not in seen_cmds[1]
    assert "-movflags" not in seen_cmds[2]
    assert "-movflags" in seen_cmds[3]
