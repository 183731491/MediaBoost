from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from mediaboost.cli import build_parser as build_cli_parser
from mediaboost.config import _has_vfi_deps, sanitize_name
from mediaboost.pipeline import (
    derive_batch_out_path,
    make_job_workdir,
    natural_sort_key,
    plan_batch_queue,
    resolve_stage_order,
    run_stage,
)


def test_natural_sort_key_orders_episodes():
    paths = [Path("第 10 集.mp4"), Path("第 2 集.mp4"), Path("第 1 集.mp4")]
    assert [p.name for p in sorted(paths, key=natural_sort_key)] == [
        "第 1 集.mp4",
        "第 2 集.mp4",
        "第 10 集.mp4",
    ]


def test_sanitize_name_strips_windows_illegal_chars():
    assert sanitize_name('Ep 1: "Test" <a|b>*. ') == "Ep 1_ _Test_ _a_b_"
    assert sanitize_name("   ...   ", fallback="batch") == "batch"


def test_derive_batch_out_path_handles_spaces_underscores_chinese_and_single_dim(tmp_path: Path):
    args_vfi = Namespace(task="vfi", width=0, height=0, scale=2.0)
    meta = {"W": 1920, "H": 1080, "fps": 30.0}

    p1 = derive_batch_out_path(Path("剧名 第 1 集 1920x1080 30fps.mp4"), tmp_path, meta, args_vfi)
    assert p1.name == "剧名 第 1 集 1920x1080 60fps.mp4"

    p2 = derive_batch_out_path(Path("movie_1920x1080_30fps.mp4"), tmp_path, meta, args_vfi)
    assert p2.name == "movie_1920x1080_60fps.mp4"

    args_both = Namespace(task="both", width=0, height=0, scale=2.0)
    p3 = derive_batch_out_path(Path("movie_1920x1080_30fps.mp4"), tmp_path, meta, args_both)
    assert p3.name == "movie_3840x2160_60fps.mp4"

    p4 = derive_batch_out_path(Path("第4集30fps.mp4"), tmp_path, meta, args_vfi)
    assert p4.name == "第4集60fps.mp4"

    p5 = derive_batch_out_path(Path("clip.mp4"), tmp_path, meta, args_both)
    assert p5.name == "clip_3840x2160_60fps.mp4"

    args_width_only = Namespace(task="upscale", width=2560, height=0, scale=2.0)
    p6 = derive_batch_out_path(Path("clip.mp4"), tmp_path, meta, args_width_only)
    assert p6.name == "clip_2560x1440.mp4"

    # Non-integer --target-fps 60 on 24fps source
    args_t60 = Namespace(task="vfi", width=0, height=0, scale=2.0, target_fps=60.0)
    p7 = derive_batch_out_path(
        Path("存在感_零 第1集 1280x720 24fps.mp4"), tmp_path, {"W": 1280, "H": 720, "fps": 24.0}, args_t60
    )
    assert p7.name == "存在感_零 第1集 1280x720 60fps.mp4"


def test_make_job_workdir_avoids_long_prefix_collisions(tmp_path: Path):
    a = Path("非常长的剧集名称前缀完全一致的第10集_1920x1080_30fps.mp4")
    b = Path("非常长的剧集名称前缀完全一致的第11集_1920x1080_30fps.mp4")
    wa = make_job_workdir(tmp_path, a)
    wb = make_job_workdir(tmp_path, b)
    assert wa != wb
    assert wa.parent == tmp_path
    assert wb.parent == tmp_path


def test_make_job_workdir_isolates_same_filename_across_seasons_and_reuses_legacy(tmp_path: Path):
    import hashlib
    import json

    s1 = tmp_path / "S1" / "01.mkv"
    s3 = tmp_path / "S3" / "01.mkv"
    s1.parent.mkdir(parents=True)
    s3.parent.mkdir(parents=True)
    s1.write_bytes(b"a")
    s3.write_bytes(b"b")
    work_root = tmp_path / "work"

    w1 = make_job_workdir(work_root, s1)
    w3 = make_job_workdir(work_root, s3)
    assert w1 != w3

    # Pre-existing legacy workdir (hashed only by src.name) with matching manifest should still resume
    legacy_h = hashlib.md5(s1.name.encode("utf-8")).hexdigest()[:6]
    legacy_dir = work_root / f"01_{legacy_h}"
    mf = legacy_dir / "vfi" / "shard0" / "manifest.json"
    mf.parent.mkdir(parents=True)
    mf.write_text(json.dumps({"src": str(s1.resolve())}), encoding="utf-8")
    assert make_job_workdir(work_root, s1) == legacy_dir
    # Different season must NOT reuse S1's legacy checkpoint dir
    assert make_job_workdir(work_root, s3) != legacy_dir


def test_run_stage_wraps_cuda_visible_devices_to_available_gpus(monkeypatch, tmp_path: Path):
    import subprocess

    import mediaboost.pipeline as pipe_mod

    seen_envs: list[str | None] = []

    class FakeProc:
        def __init__(self, _cmd, **kwargs):
            seen_envs.append((kwargs.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    monkeypatch.setattr(pipe_mod, "detect_nvidia_gpu_ids", lambda: ["0"])
    ok = run_stage(
        "test",
        ["python", "-m", "mediaboost.vfi"],
        tmp_path / "out.mp4",
        workers=2,
        workdir=tmp_path / "w1",
        dry=False,
        bind_cuda=True,
    )
    assert ok is True
    assert seen_envs == ["0", "0"]

    seen_envs.clear()
    ok2 = run_stage(
        "test",
        ["python", "-m", "mediaboost.vfi"],
        tmp_path / "out.mp4",
        workers=2,
        workdir=tmp_path / "w2",
        dry=False,
        bind_cuda=True,
        cuda_gpu_ids=["1", "3"],
    )
    assert ok2 is True
    assert seen_envs == ["1", "3"]


def test_plan_batch_queue_skips_high_fps_and_deduplicates_output_collisions(tmp_path: Path):
    f1 = tmp_path / "ep1.mkv"
    f2 = tmp_path / "ep1.mp4"
    f3 = tmp_path / "ep2_60fps.mp4"
    for f in (f1, f2, f3):
        f.write_bytes(b"x")

    args = Namespace(task="vfi", width=0, height=0, scale=2.0, overwrite=False, ffprobe=None)

    def fake_probe(p: Path, _ffprobe=None):
        return {"W": 1920, "H": 1080, "fps": 60.0 if "60fps" in p.name else 30.0}

    jobs, skipped = plan_batch_queue([f1, f2, f3], tmp_path, args, skip_fps=50.0, probe_fn=fake_probe)
    assert [j[0].name for j in jobs] == ["ep1.mkv"]
    assert len(skipped) == 2
    assert any("冲突" in reason for _, reason in skipped)
    assert any("60fps" in reason for _, reason in skipped)


def test_has_vfi_deps_detects_windows_venv_layout(tmp_path: Path):
    py_exe = tmp_path / ".venv" / "Scripts" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"")
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    for pkg in ("torch", "av", "safetensors", "numpy"):
        (site / pkg).mkdir(parents=True)
    assert _has_vfi_deps(py_exe) is True
    assert _has_vfi_deps(py_exe, extra_pkgs=("spandrel",)) is False
    (site / "spandrel").mkdir(parents=True)
    assert _has_vfi_deps(py_exe, extra_pkgs=("spandrel",)) is True


def test_resolve_stage_order():
    assert resolve_stage_order("both", "sr-first") == ["upscale", "vfi"]
    assert resolve_stage_order("both", "vfi-first") == ["vfi", "upscale"]
    assert resolve_stage_order("vfi", "sr-first") == ["vfi"]
    assert resolve_stage_order("upscale", "vfi-first") == ["upscale"]


def test_cli_subcommands_parse():
    parser = build_cli_parser()
    ns = parser.parse_args(
        ["run", "--input", "a.mp4", "--out", "b.mp4", "--task", "both", "--target-fps", "60"]
    )
    assert ns.command == "run"
    assert ns.task == "both"
    assert ns.order == "sr-first"
    assert ns.sr_engine == "spandrel"
    assert ns.target_fps == 60.0
    assert ns.sr_color_fix == "lab"
    assert ns.encoder == "auto"
    assert ns.vfi_encoder == "auto"
    assert ns.vfi_preset == "auto"
    assert ns.vfi_crf == 0
    assert ns.vfi_batch == 0
    assert ns.vfi_chunk == 0
    assert ns.vfi_quality == 0

    ns2 = parser.parse_args(
        ["vfi", "--input", "a.mp4", "--out", "b.mp4", "--encoder", "hevc_nvenc", "--target-fps", "59.94"]
    )
    assert ns2.command == "vfi"
    assert ns2.encoder == "hevc_nvenc"
    assert ns2.target_fps == 59.94

    ns3 = parser.parse_args(["upscale", "--input", "a.mp4", "--out", "b.mp4", "--limit", "41"])
    assert ns3.command == "upscale"
    assert ns3.engine == "spandrel"
    assert ns3.limit == 41
    assert ns3.segment_frames == 41
    assert ns3.color_fix == "lab"
    assert ns3.encoder == "auto"
