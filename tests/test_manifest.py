from __future__ import annotations

from pathlib import Path

import pytest

from mediaboost.manifest import (
    Manifest,
    is_segment_ready,
    parse_shard,
    select_shard_segments,
)


def test_manifest_atomic_save_and_reload(tmp_path: Path):
    mf_path = tmp_path / "work" / "manifest.json"
    src = tmp_path / "in.mp4"
    params = {"encoder": "libx264", "crf": 16}

    mf = Manifest(mf_path, src, params)
    mf.data["segments"] = [{"i": 0, "status": "done"}]
    mf.save()

    reloaded = Manifest(mf_path, src, params)
    assert reloaded.segs() == [{"i": 0, "status": "done"}]
    assert list(mf_path.parent.glob("*.tmp")) == []


def test_manifest_resumes_across_relative_and_absolute_src(tmp_path: Path, monkeypatch):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"dummy")
    mf_path = tmp_path / "manifest.json"
    params = {"encoder": "libx264"}

    mf = Manifest(mf_path, src, params)
    mf.data["segments"] = [{"i": 0, "status": "done"}]
    mf.save()

    monkeypatch.chdir(tmp_path)
    resumed = Manifest(mf_path, Path("in.mp4"), params)
    assert not resumed.rebuilt
    assert resumed.segs() == [{"i": 0, "status": "done"}]


def test_manifest_rebuilds_when_params_or_version_change(tmp_path: Path):
    mf_path = tmp_path / "manifest.json"
    src = tmp_path / "in.mp4"

    mf = Manifest(mf_path, src, {"encoder": "libx264", "crf": 16}, version=3)
    mf.data["segments"] = [{"i": 0, "status": "done"}]
    mf.save()

    changed = Manifest(mf_path, src, {"encoder": "hevc_videotoolbox", "quality": 75}, version=3)
    assert changed.segs() == []
    assert changed.rebuilt is True

    bumped = Manifest(mf_path, src, {"encoder": "libx264", "crf": 16}, version=4)
    assert bumped.segs() == []
    assert bumped.rebuilt is True


def test_manifest_recovers_from_corrupted_json(tmp_path: Path):
    mf_path = tmp_path / "manifest.json"
    mf_path.write_text("{corrupt json...", encoding="utf-8")

    mf = Manifest(mf_path, tmp_path / "in.mp4", {"a": 1})
    assert mf.segs() == []
    assert mf.rebuilt is True


def test_is_segment_ready_checks_file_existence_and_size(tmp_path: Path):
    seg_file = tmp_path / "seg_0000.mp4"
    seg = {"status": "done", "out": str(seg_file)}
    assert not is_segment_ready(seg)

    seg_file.write_bytes(b"")
    assert not is_segment_ready(seg)

    seg_file.write_bytes(b"mp4-content")
    assert is_segment_ready(seg)

    assert not is_segment_ready({"status": "pending", "out": str(seg_file)})


def test_parse_and_select_shard_balanced():
    assert parse_shard("1/3") == (1, 3)
    segs = [{"i": i} for i in range(5)]
    s0 = select_shard_segments(segs, "0/2")
    s1 = select_shard_segments(segs, "1/2")
    assert [s["i"] for s in s0] == [0, 1, 2]
    assert [s["i"] for s in s1] == [3, 4]
    assert [s["i"] for s in select_shard_segments(segs, "0/1", only=3)] == [3]

    # 5 segments across 4 shards should utilize all 4 shards: [0,1], [2], [3], [4]
    shards = [[s["i"] for s in select_shard_segments(segs, f"{k}/4")] for k in range(4)]
    assert shards == [[0, 1], [2], [3], [4]]

    with pytest.raises(ValueError, match="越界"):
        select_shard_segments(segs, "0/1", only=99)
