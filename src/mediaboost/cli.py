"""Unified MediaBoost command-line interface."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from mediaboost import __version__, pipeline, upscale, vfi
from mediaboost.config import ensure_utf8_stdio


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mediaboost",
        description="MediaBoost — 跨平台 AI 媒体增强命令行工具（视频超分 / 补帧，macOS & Windows）",
    )
    ap.add_argument("--version", action="version", version=f"MediaBoost {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="单文件或整目录批量调度（AI 超分 / 补帧 / 一条龙）")
    pipeline.add_arguments(run_p)

    vfi_p = sub.add_parser("vfi", help="直接运行 RIFE 补帧（支持 2× 与任意 --target-fps）")
    vfi.add_arguments(vfi_p)

    up_p = sub.add_parser("upscale", help="直接运行 AI 视频超分（默认 Spandrel 高速 / 可选 SeedVR2 精修）")
    upscale.add_arguments(up_p)

    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.command == "run":
        pipeline.run_pipeline(args)
    elif args.command == "vfi":
        vfi.run_vfi(args)
    elif args.command == "upscale":
        upscale.run_upscale(args)


if __name__ == "__main__":
    main()
