from __future__ import annotations

import subprocess
import sys
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

from mediaboost.config import (
    _has_comfy_deps,
    default_comfy_dir,
    default_seedvr2_model,
    default_seedvr2_vae,
    default_upscale_model,
)
from mediaboost.upscale import (
    _segment_encode_cmd,
    align_seedvr2_frames,
    compute_output_dims,
    infer_spandrel_batch,
    normalize_encoder,
    plan_spandrel_segments,
    plan_sr_segments,
)


def test_align_seedvr2_frames():
    assert align_seedvr2_frames(1) == 1
    assert align_seedvr2_frames(3) == 5
    assert align_seedvr2_frames(5) == 5
    assert align_seedvr2_frames(20) == 21
    assert align_seedvr2_frames(41) == 41
    assert align_seedvr2_frames(42) == 45


def test_plan_sr_segments_disjoint_with_warmup_overlap():
    segs = plan_sr_segments(total_frames=100, segment_frames=41, overlap=4)
    assert len(segs) == 3
    assert segs[0]["a"] == 0 and segs[0]["b"] == 40 and segs[0]["trim_head"] == 0
    assert segs[0]["decode_a"] == 0 and segs[0]["decode_n"] == 41

    assert segs[1]["a"] == 41 and segs[1]["b"] == 77 and segs[1]["trim_head"] == 4
    assert segs[1]["decode_a"] == 37 and segs[1]["decode_n"] == 41

    assert segs[2]["a"] == 78 and segs[2]["b"] == 99 and segs[2]["trim_head"] == 4
    assert segs[2]["decode_a"] == 74 and segs[2]["decode_n"] == 26

    # Output ranges must exactly partition [0, 99] with zero gaps and zero duplicates
    covered: list[int] = []
    for s in segs:
        covered.extend(range(s["a"], s["b"] + 1))
        assert s["n"] == s["b"] - s["a"] + 1
    assert covered == list(range(100))

    assert plan_sr_segments(total_frames=0) == []
    one = plan_sr_segments(total_frames=1, segment_frames=41, overlap=4)
    assert len(one) == 1 and one[0]["a"] == 0 and one[0]["b"] == 0 and one[0]["trim_head"] == 0


def test_normalize_encoder_cross_platform():
    assert normalize_encoder("hevc_nvenc", platform="darwin") == "hevc_videotoolbox"
    assert normalize_encoder("h264_nvenc", platform="darwin") == "h264_videotoolbox"
    assert normalize_encoder("hevc_nvenc", platform="linux") == "hevc_nvenc"
    assert normalize_encoder("auto", platform="darwin") == "hevc_videotoolbox"
    assert normalize_encoder("auto", platform="win32", nvenc_available=True) == "hevc_nvenc"
    assert normalize_encoder("auto", platform="win32", nvenc_available=False) == "libx265"
    assert normalize_encoder("hevc_videotoolbox", platform="win32", nvenc_available=True) == "hevc_nvenc"
    assert normalize_encoder("hevc_videotoolbox", platform="win32", nvenc_available=False) == "libx265"
    assert normalize_encoder("h264_videotoolbox", platform="win32", nvenc_available=False) == "libx264"


def test_compute_output_dims_preserves_aspect_ratio():
    import pytest

    assert compute_output_dims(1920, 1080, 2.0) == (3840, 2160)
    assert compute_output_dims(1280, 720, 2.0) == (2560, 1440)
    assert compute_output_dims(1920, 1080, 2.0, width=2560, height=0) == (2560, 1440)
    assert compute_output_dims(1920, 1080, 2.0, width=0, height=720) == (1280, 720)
    # Explicit odd width/height must still align to even dimensions for yuv420p encoders
    assert compute_output_dims(1920, 1080, 2.0, width=1921, height=1081) == (1920, 1080)
    assert compute_output_dims(1920, 1080, 2.0, width=1281, height=0)[0] % 2 == 0
    with pytest.raises(ValueError):
        compute_output_dims(1920, 1080, 0.0)
    with pytest.raises(ValueError):
        compute_output_dims(0, 1080, 2.0, width=1920, height=0)


def test_segment_encode_cmd_macos_windows_and_software(tmp_path: Path):
    color = {"space": "bt709", "primaries": "bt709", "trc": "bt709", "range": "tv"}
    args_vt = Namespace(encoder="hevc_videotoolbox", quality=65, preset="auto", crf=20)
    cmd_vt = _segment_encode_cmd(
        "/usr/bin/ffmpeg", 2560, 1440, Fraction(24, 1), color, tmp_path / "out.mp4", args_vt
    )
    assert "2560x1440" in cmd_vt
    assert "hevc_videotoolbox" in cmd_vt
    assert "-q:v" in cmd_vt and "65" in cmd_vt
    assert "-tag:v" in cmd_vt and "hvc1" in cmd_vt
    assert "-colorspace" in cmd_vt and "bt709" in cmd_vt

    args_nv = Namespace(encoder="hevc_nvenc", quality=65, preset="auto", crf=20)
    cmd_nv = _segment_encode_cmd(
        "ffmpeg.exe", 2560, 1440, Fraction(24000, 1001), color, tmp_path / "out.mp4", args_nv
    )
    assert "24000/1001" in cmd_nv
    assert "-rc" in cmd_nv and "vbr" in cmd_nv
    assert "-cq" in cmd_nv and "20" in cmd_nv
    assert "-preset" in cmd_nv and "p4" in cmd_nv
    assert "-tag:v" in cmd_nv and "hvc1" in cmd_nv

    args_x265 = Namespace(encoder="libx265", quality=65, preset="auto", crf=18)
    cmd_x265 = _segment_encode_cmd(
        "/usr/bin/ffmpeg", 2560, 1440, Fraction(24, 1), color, tmp_path / "out.mp4", args_x265
    )
    assert "-crf" in cmd_x265 and "18" in cmd_x265
    assert "-preset" in cmd_x265 and "medium" in cmd_x265


def test_comfy_and_seedvr2_discovery_cross_platform(tmp_path: Path, monkeypatch):
    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "comfy").mkdir(parents=True)
    (comfy_dir / "comfy" / "sd.py").write_text("", encoding="utf-8")
    (comfy_dir / "models" / "diffusion_models").mkdir(parents=True)
    (comfy_dir / "models" / "vae").mkdir(parents=True)
    unet = comfy_dir / "models" / "diffusion_models" / "seedvr2_7b_int8_convrot.safetensors"
    vae = comfy_dir / "models" / "vae" / "seedvr2_ema_vae_fp16.safetensors"
    unet.write_bytes(b"u")
    vae.write_bytes(b"v")

    monkeypatch.setenv("MEDIABOOST_COMFY_DIR", str(comfy_dir))
    monkeypatch.delenv("COMFYCLI_COMFY_DIR", raising=False)
    monkeypatch.delenv("MEDIABOOST_SEEDVR2_MODEL", raising=False)
    monkeypatch.delenv("COMFYCLI_SEEDVR2_MODEL", raising=False)
    monkeypatch.delenv("SEEDVR2_MODEL", raising=False)
    monkeypatch.delenv("MEDIABOOST_SEEDVR2_VAE", raising=False)
    monkeypatch.delenv("COMFYCLI_SEEDVR2_VAE", raising=False)
    monkeypatch.delenv("SEEDVR2_VAE", raising=False)

    assert default_comfy_dir() == comfy_dir
    # Legacy COMFYCLI_* fallback still works when MEDIABOOST_* is unset
    monkeypatch.delenv("MEDIABOOST_COMFY_DIR")
    monkeypatch.setenv("COMFYCLI_COMFY_DIR", str(comfy_dir))
    assert default_comfy_dir() == comfy_dir
    assert default_seedvr2_model(comfy_dir).name == "seedvr2_7b_int8_convrot.safetensors"
    assert default_seedvr2_vae(comfy_dir).name == "seedvr2_ema_vae_fp16.safetensors"

    # Simulated Windows ComfyUI venv layout
    py_exe = comfy_dir / ".venv" / "Scripts" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"")
    site = comfy_dir / ".venv" / "Lib" / "site-packages"
    for pkg in ("torch", "torchvision", "av", "safetensors"):
        (site / pkg).mkdir(parents=True)
    assert _has_comfy_deps(py_exe, comfy_dir) is True


def test_plan_spandrel_segments_and_tiled_inference():
    import pytest

    segs = plan_spandrel_segments(total_frames=100, fps=10.0, segment_sec=3.0)
    assert [s["n"] for s in segs] == [30, 30, 30, 10]
    covered: list[int] = []
    for s in segs:
        covered.extend(range(s["a"], s["b"] + 1))
    assert covered == list(range(100))

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    # Pure 2x nearest-upsample dummy model should match identically between tiled and untiled
    class Dummy2x(torch.nn.Module):
        def forward(self, x):
            return F.interpolate(x, scale_factor=2, mode="nearest")

    x = torch.rand((2, 3, 20, 30))
    full = infer_spandrel_batch(Dummy2x(), x, model_scale=2, tile_size=0)
    tiled = infer_spandrel_batch(Dummy2x(), x, model_scale=2, tile_size=12, tile_overlap=4, multiple_of=4)
    assert full.shape == (2, 3, 40, 60)
    assert torch.allclose(full, tiled)


def test_default_upscale_model_discovery(tmp_path: Path, monkeypatch):
    comfy_dir = tmp_path / "ComfyUI"
    up_dir = comfy_dir / "models" / "upscale_models"
    up_dir.mkdir(parents=True)
    m = up_dir / "2x_custom_span.safetensors"
    m.write_bytes(b"x")
    monkeypatch.delenv("MEDIABOOST_UPSCALE_MODEL", raising=False)
    monkeypatch.delenv("COMFYCLI_UPSCALE_MODEL", raising=False)
    monkeypatch.delenv("UPSCALE_MODEL", raising=False)
    monkeypatch.setenv("MEDIABOOST_COMFY_DIR", str(comfy_dir))
    assert default_upscale_model(comfy_dir).suffix in (".safetensors", ".pth")


def test_upscale_help_does_not_import_torch():
    """Importing mediaboost.upscale and building parser must not require torch, spandrel, av, or comfy."""
    code = (
        "import sys; "
        "import mediaboost.upscale as u; "
        "assert 'torch' not in sys.modules; "
        "assert 'spandrel' not in sys.modules; "
        "assert 'av' not in sys.modules; "
        "assert 'comfy' not in sys.modules; "
        "p = u.build_parser(); "
        "assert p.prog"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
