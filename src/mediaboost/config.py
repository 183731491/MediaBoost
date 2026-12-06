"""Environment discovery, cross-platform paths, signals, and logging configuration."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v"})
_ILLEGAL_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def sanitize_name(raw: str, *, max_len: int = 24, fallback: str = "job") -> str:
    """Sanitize a filename/dirname stem to be safe on macOS, Windows, and Linux."""
    cleaned = _ILLEGAL_NAME_CHARS.sub("_", raw.strip())
    cleaned = cleaned.strip(" .")[:max_len].strip(" .")
    return cleaned or fallback


def ensure_utf8_stdio() -> None:
    """Configure UTF-8 stdout/stderr when possible (avoids GBK/CP1252 crashes on Windows)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(Exception):
                reconfigure(encoding="utf-8", errors="replace")


def install_termination_handlers() -> None:
    """Convert SIGTERM (and Windows SIGBREAK) into KeyboardInterrupt so finally blocks run."""

    def _handle_term(_signum, _frame):
        raise KeyboardInterrupt

    with contextlib.suppress(OSError, ValueError):
        signal.signal(signal.SIGTERM, _handle_term)
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        with contextlib.suppress(OSError, ValueError):
            signal.signal(sigbreak, _handle_term)


def project_root() -> Path:
    """Return workspace root when running from source, or cwd when installed."""
    src_pkg = Path(__file__).resolve().parent
    candidate = src_pkg.parent.parent
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


def default_work_dir(stage: str) -> Path:
    base = os.environ.get("MEDIABOOST_WORK_DIR") or os.environ.get("COMFYCLI_WORK_DIR")
    if base:
        return Path(base).expanduser() / stage
    return project_root() / "work" / stage


def default_rife_model() -> Path:
    """Resolve the default RIFE weights path from env or standard model locations."""
    env_model = (
        os.environ.get("MEDIABOOST_RIFE_MODEL")
        or os.environ.get("COMFYCLI_RIFE_MODEL")
        or os.environ.get("RIFE_MODEL")
    )
    if env_model:
        return Path(env_model).expanduser()

    candidates = [
        project_root() / "models" / "rife_v4.26.safetensors",
        Path.home() / "ComfyUI-Shared" / "models" / "frame_interpolation" / "rife_v4.26.safetensors",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _comfy_dir_candidates(plat: str) -> list[Path]:
    home = Path.home()
    if plat == "win32":
        return [
            home / "ComfyUI",
            home / "Code" / "ComfyUI",
            home / "ComfyUI_windows_portable" / "ComfyUI",
            Path("C:/ComfyUI"),
            Path("D:/ComfyUI"),
        ]
    return [
        home / "ComfyUI-Installs" / "ComfyUI" / "ComfyUI",
        home / "ComfyUI",
        home / "Code" / "ComfyUI",
    ]


def default_comfy_dir(explicit: str | None = None, *, platform: str | None = None) -> Path | None:
    """Locate a local ComfyUI installation directory across macOS, Windows, and Linux."""
    if explicit:
        return Path(explicit).expanduser()
    env_dir = (
        os.environ.get("MEDIABOOST_COMFY_DIR")
        or os.environ.get("COMFYCLI_COMFY_DIR")
        or os.environ.get("COMFY_DIR")
    )
    if env_dir:
        return Path(env_dir).expanduser()

    plat = platform or sys.platform
    for cand in _comfy_dir_candidates(plat):
        if (cand / "comfy" / "sd.py").exists():
            return cand
    return None


def _shared_model_roots(comfy_dir: Path | None = None) -> list[Path]:
    home = Path.home()
    roots = [
        project_root() / "models",
        home / "ComfyUI-Shared" / "models",
    ]
    resolved_comfy = comfy_dir or default_comfy_dir()
    if resolved_comfy is not None:
        roots.append(resolved_comfy / "models")
    return roots


def default_seedvr2_model(comfy_dir: Path | None = None) -> Path:
    """Resolve the default SeedVR2 diffusion model path (prefers 7B/3B INT8 weights)."""
    env_model = (
        os.environ.get("MEDIABOOST_SEEDVR2_MODEL")
        or os.environ.get("COMFYCLI_SEEDVR2_MODEL")
        or os.environ.get("SEEDVR2_MODEL")
    )
    if env_model:
        return Path(env_model).expanduser()

    preferred_names = (
        "seedvr2_7b_int8_convrot.safetensors",
        "seedvr2_3b_int8_convrot.safetensors",
        "seedvr2_7b_fp16.safetensors",
        "seedvr2_3b_fp16.safetensors",
    )
    roots = _shared_model_roots(comfy_dir)
    for root in roots:
        dm_dir = root / "diffusion_models"
        for name in preferred_names:
            cand = dm_dir / name
            if cand.exists():
                return cand
        if dm_dir.is_dir():
            matches = sorted(dm_dir.glob("seedvr2*.safetensors"))
            if matches:
                return matches[0]
    return roots[0] / "diffusion_models" / preferred_names[0]


def default_seedvr2_vae(comfy_dir: Path | None = None) -> Path:
    """Resolve the default SeedVR2 EMA VAE path."""
    env_vae = (
        os.environ.get("MEDIABOOST_SEEDVR2_VAE")
        or os.environ.get("COMFYCLI_SEEDVR2_VAE")
        or os.environ.get("SEEDVR2_VAE")
    )
    if env_vae:
        return Path(env_vae).expanduser()

    preferred_names = (
        "seedvr2_ema_vae_fp16.safetensors",
        "seedvr2_ema_vae.safetensors",
    )
    roots = _shared_model_roots(comfy_dir)
    for root in roots:
        vae_dir = root / "vae"
        for name in preferred_names:
            cand = vae_dir / name
            if cand.exists():
                return cand
        if vae_dir.is_dir():
            matches = sorted(vae_dir.glob("seedvr2*vae*.safetensors"))
            if matches:
                return matches[0]
    return roots[0] / "vae" / preferred_names[0]


def default_upscale_model(comfy_dir: Path | None = None) -> Path:
    """Resolve the default Spandrel AI upscale model path (prefers 2x photorealistic RealPLKSR/SPAN)."""
    env_model = (
        os.environ.get("MEDIABOOST_UPSCALE_MODEL")
        or os.environ.get("COMFYCLI_UPSCALE_MODEL")
        or os.environ.get("UPSCALE_MODEL")
    )
    if env_model:
        return Path(env_model).expanduser()

    preferred_names = (
        "2xPublic_realplksr_dysample_layernorm_real.safetensors",
        "2xPublic_realplksr_dysample_layernorm_real.pth",
        "2xNomosUni_span_multijpg.safetensors",
        "2xNomosUni_span_multijpg.pth",
        "2x_OpenProteus_Compact_i2_70K.pth",
        "RealESRGAN_x2plus.pth",
    )
    roots = _shared_model_roots(comfy_dir)
    for root in roots:
        up_dir = root / "upscale_models"
        for name in preferred_names:
            cand = up_dir / name
            if cand.exists():
                return cand
    for root in roots:
        up_dir = root / "upscale_models"
        if not up_dir.is_dir():
            continue
        for pattern in ("2x*realplksr*", "2x*span*", "2x*", "*.safetensors", "*.pth"):
            matches = sorted(
                p
                for p in up_dir.glob(pattern)
                if p.is_file() and p.suffix.lower() in (".safetensors", ".pth", ".pt")
            )
            if matches:
                return matches[0]
    return roots[0] / "upscale_models" / preferred_names[0]


def _has_comfy_deps(py: Path, comfy_dir: Path | None) -> bool:
    if not py.exists():
        return False
    env_root = py.parent.parent
    site_dirs: list[Path] = []
    win_site = env_root / "Lib" / "site-packages"
    if win_site.is_dir():
        site_dirs.append(win_site)
    posix_lib = env_root / "lib"
    if posix_lib.is_dir():
        site_dirs.extend(p for p in posix_lib.glob("python*/site-packages") if p.is_dir())

    required_pkgs = ("torch", "torchvision", "av", "safetensors")
    if comfy_dir is not None and (comfy_dir / "comfy" / "sd.py").exists():
        for site in site_dirs:
            if all((site / pkg).exists() for pkg in required_pkgs):
                return True

    check_code = "import torch, torchvision, av, safetensors"
    if comfy_dir is not None:
        check_code = f"import sys; sys.path.insert(0, {str(comfy_dir)!r}); {check_code}; import comfy.sd"
    try:
        r = subprocess.run(
            [str(py), "-c", check_code],
            capture_output=True,
            timeout=20,
            check=False,
        )
        return r.returncode == 0
    except Exception:
        return False


def resolve_comfy_python(comfy_dir: Path | None = None, explicit: str | None = None) -> str:
    """Find a Python interpreter capable of running ComfyUI SeedVR2 headlessly."""
    resolved_dir = comfy_dir or default_comfy_dir()
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for env_key in ("MEDIABOOST_COMFY_PY", "COMFYCLI_COMFY_PY", "COMFY_PY"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val).expanduser())

    if resolved_dir is not None:
        if sys.platform == "win32":
            candidates.extend(
                [
                    resolved_dir / ".venv" / "Scripts" / "python.exe",
                    resolved_dir.parent / "python_embeded" / "python.exe",
                ]
            )
        else:
            candidates.extend(
                [
                    resolved_dir / ".venv" / "bin" / "python3",
                    resolved_dir / ".venv" / "bin" / "python",
                ]
            )

    candidates.append(Path(sys.executable))

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if _has_comfy_deps(cand, resolved_dir):
            return key

    sys.exit(
        "找不到可运行 SeedVR2 的 ComfyUI Python 环境（需包含 torch、torchvision、av、safetensors 与 ComfyUI）。\n"
        "请设置环境变量 MEDIABOOST_COMFY_DIR 指向 ComfyUI 根目录，或设置 MEDIABOOST_COMFY_PY 指向其 Python 解释器。"
    )


def _extra_binary_dirs(plat: str) -> list[Path]:
    if plat == "darwin":
        return [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    if plat == "win32":
        dirs: list[Path] = []
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            dirs.append(Path(local_app) / "Microsoft" / "WinGet" / "Links")
        dirs.extend(
            [
                Path.home() / "scoop" / "shims",
                Path("C:/ProgramData/chocolatey/bin"),
                Path("C:/ffmpeg/bin"),
            ]
        )
        return dirs
    return [Path("/usr/local/bin"), Path("/usr/bin")]


def find_binary(
    name: str,
    explicit: str | None = None,
    *,
    required: bool = True,
    platform: str | None = None,
) -> str | None:
    """Locate an external binary (ffmpeg / ffprobe) across macOS, Windows, and Linux."""
    if explicit:
        return explicit
    found = shutil.which(name)
    if found:
        return found

    plat = platform or sys.platform
    exe_name = f"{name}.exe" if plat == "win32" and not name.lower().endswith(".exe") else name
    for directory in _extra_binary_dirs(plat):
        cand = directory / exe_name
        if cand.exists():
            return str(cand)

    if required:
        if plat == "win32":
            hint = "请用 --{0} 指定，或先通过 `winget install Gyan.FFmpeg` / `scoop install ffmpeg` 安装"
        elif plat == "darwin":
            hint = "请用 --{0} 指定，或先通过 `brew install ffmpeg` 安装"
        else:
            hint = "请用 --{0} 指定，或先通过系统包管理器安装 ffmpeg"
        sys.exit(f"找不到 {name}，" + hint.format(name))
    return None


def _has_vfi_deps(py: Path) -> bool:
    if not py.exists():
        return False

    # Fast check for POSIX (.venv/lib/pythonX.Y/site-packages) and Windows (.venv/Lib/site-packages)
    env_root = py.parent.parent
    site_dirs: list[Path] = []
    win_site = env_root / "Lib" / "site-packages"
    if win_site.is_dir():
        site_dirs.append(win_site)
    posix_lib = env_root / "lib"
    if posix_lib.is_dir():
        site_dirs.extend(p for p in posix_lib.glob("python*/site-packages") if p.is_dir())

    required_pkgs = ("torch", "av", "safetensors", "numpy")
    for site in site_dirs:
        if all((site / pkg).exists() for pkg in required_pkgs):
            return True

    try:
        r = subprocess.run(
            [str(py), "-c", "import torch, av, safetensors, numpy"],
            capture_output=True,
            timeout=15,
            check=False,
        )
        return r.returncode == 0
    except Exception:
        return False


def resolve_vfi_python() -> str:
    """Find a Python interpreter with torch, av, safetensors, and numpy installed."""
    candidates: list[Path] = []
    for env_key in ("MEDIABOOST_PY", "COMFYCLI_PY", "COMFY_PY"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val).expanduser())

    root = project_root()
    home = Path.home()
    candidates.append(Path(sys.executable))

    if sys.platform == "win32":
        candidates.extend(
            [
                root / ".venv" / "Scripts" / "python.exe",
                home / "ComfyUI" / ".venv" / "Scripts" / "python.exe",
                home / "Code" / "ComfyUI" / ".venv" / "Scripts" / "python.exe",
            ]
        )
    else:
        candidates.extend(
            [
                root / ".venv" / "bin" / "python3",
                root / ".venv" / "bin" / "python",
                home / "ComfyUI-Installs" / "ComfyUI" / "ComfyUI" / ".venv" / "bin" / "python3",
                home / "ComfyUI-Installs" / "ComfyUI" / "ComfyUI" / ".venv" / "bin" / "python",
                home / "Code" / "ComfyUI" / ".venv" / "bin" / "python3",
            ]
        )

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if _has_vfi_deps(cand):
            return key

    sys.exit(
        "找不到同时包含 torch、av、safetensors、numpy 的 Python 环境。\n"
        "请运行 `uv sync --extra vfi` 创建本地环境，或设置环境变量 MEDIABOOST_PY 指向含依赖的 Python 可执行文件。"
    )


def configure_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure root logger for MediaBoost with clean console + optional file output."""
    ensure_utf8_stdio()
    logger = logging.getLogger("mediaboost")
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(fh)

    return logger
