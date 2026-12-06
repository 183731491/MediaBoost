from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str):
    path = _ROOT / "tools" / "batch" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"mediaboost_tool_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_auto_profile_guards_invalid_inputs_and_missing_nvidia_smi(monkeypatch, tmp_path: Path):
    ap = _load_tool("auto_profile")

    assert ap.predict_cq(0.0, 1920 * 1080) == 24
    assert ap.predict_cq(10e6, 0) == 24
    assert ap.vfi_batch(1920 * 1080) == (8, 0)
    assert ap.vfi_batch(3840 * 1608) == (4, 16)
    assert ap.vfi_batch(3840 * 2160) == (2, 16)

    monkeypatch.setattr(ap, "detect_nvidia_gpu_ids", lambda: [])
    assert ap.gpu_count() == 1

    # Empty stream list or 0/0 frame rate returns None instead of crashing
    def fake_bad_probe(*_a, **_kw):
        return subprocess.CompletedProcess([], 0, stdout=json.dumps({"streams": [], "format": {}}), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_bad_probe)
    assert ap.probe(tmp_path / "bad.mkv") is None

    # Falls back to file-size bitrate when stream/format bit_rate is absent
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"0" * 1000)

    def fake_no_br(*_a, **_kw):
        payload = {
            "streams": [{"width": 1920, "height": 1080, "r_frame_rate": "24/1"}],
            "format": {"duration": "10.0"},
        }
        return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_no_br)
    res = ap.probe(clip)
    assert res is not None
    assert res["bitrate"] == pytest.approx(800.0)


def test_verify_60fps_pts_gaps_detects_duplicates_and_ignores_na(monkeypatch, tmp_path: Path):
    vf = _load_tool("verify_60fps")

    def fake_pts(*_a, **_kw):
        return subprocess.CompletedProcess([], 0, stdout="0.000\nN/A\n0.017\n0.017\n0.033\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_pts)
    n_pts, n_big, max_gap, n_dup = vf.pts_gaps(tmp_path / "out.mkv")
    assert n_pts == 4
    assert n_big == 0
    assert max_gap == 17
    assert n_dup == 1


def test_verify_60fps_accepts_ntsc_59_94_and_handles_missing_files(tmp_path: Path):
    vf = _load_tool("verify_60fps")

    assert vf.expected_target_fps(24000 / 1001) == pytest.approx(60000 / 1001)
    assert vf.expected_target_fps(30000 / 1001) == pytest.approx(60000 / 1001)
    assert vf.expected_target_fps(25.0) == 60.0
    assert vf.expected_target_fps(25.0, 48.0) == 48.0

    assert vf.main([str(tmp_path / "missing_src.mkv"), str(tmp_path / "missing_out.mkv")]) == 1
