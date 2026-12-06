"""Atomic checkpoint manifest and sharding utilities."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


def parse_shard(spec: str) -> tuple[int, int]:
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"非法分片格式（应为 k/N）: {spec}")
    k, n = int(parts[0]), int(parts[1])
    if n < 1 or k < 0 or k >= n:
        raise ValueError(f"分片索引越界: {spec}")
    return k, n


def select_shard_segments(
    segs: Sequence[dict[str, Any]], shard: str, *, only: int = -1
) -> list[dict[str, Any]]:
    if only >= 0:
        if only >= len(segs):
            raise ValueError(f"段索引越界: --only {only}（总段数 {len(segs)}）")
        return [segs[only]]
    k, shard_n = parse_shard(shard)
    total = len(segs)
    if not total:
        return []
    base, rem = divmod(total, shard_n)
    start = k * base + min(k, rem)
    end = start + base + (1 if k < rem else 0)
    return list(segs[start:end])


def is_segment_ready(seg: dict[str, Any]) -> bool:
    """Return True only if segment is marked done AND its output file exists and is non-empty."""
    if seg.get("status") != "done":
        return False
    out = seg.get("out")
    if not out:
        return False
    p = Path(out)
    return p.exists() and p.stat().st_size > 0


def mark_eof_remaining(selected: Sequence[dict[str, Any]], after_index: int) -> None:
    """Mark segments after an early-EOF segment as skipped_eof so merge does not stall."""
    for seg in selected:
        if seg["i"] > after_index and seg.get("status") != "done":
            seg["status"] = "skipped_eof"


def cleanup_segment_files(
    segments: Iterable[dict[str, Any]],
    *,
    parts: Iterable[Path] = (),
    keep_out: Path | None = None,
) -> None:
    """Remove temporary segment and intermediate shard part files, preserving keep_out."""
    keep_resolved: Path | None = None
    if keep_out is not None:
        with contextlib.suppress(OSError):
            keep_resolved = keep_out.resolve()

    for seg in segments:
        out = seg.get("out")
        if not out:
            continue
        p = Path(out)
        if p.exists():
            with contextlib.suppress(OSError):
                p.unlink()

    for part in parts:
        if not part.exists():
            continue
        if keep_resolved is not None:
            with contextlib.suppress(OSError):
                if part.resolve() == keep_resolved:
                    continue
        with contextlib.suppress(OSError):
            part.unlink()


def _normalize_src(src: Path) -> str:
    try:
        return str(src.resolve())
    except OSError:
        return str(src)


class Manifest:
    """Checkpoint manifest persisted atomically via temp-file + os.replace."""

    def __init__(self, path: Path, src: Path, params: dict[str, Any], *, version: int = 3):
        self.path = path
        self.rebuilt = False
        src_norm = _normalize_src(src)
        accepted_srcs = {str(src), src_norm}
        self.data: dict[str, Any] = {
            "version": version,
            "src": src_norm,
            "params": params,
            "segments": [],
        }
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                if (
                    isinstance(old, dict)
                    and old.get("version") == version
                    and old.get("src") in accepted_srcs
                    and old.get("params") == params
                    and isinstance(old.get("segments"), list)
                ):
                    old["src"] = src_norm
                    self.data = old
                else:
                    self.rebuilt = True
            except (OSError, json.JSONDecodeError):
                self.rebuilt = True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        payload = json.dumps(self.data, ensure_ascii=False, indent=1)
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.path)

    def segs(self) -> list[dict[str, Any]]:
        return self.data["segments"]
