# MediaBoost

跨平台 AI 媒体增强命令行工具，当前内置视频超分（**Spandrel 通用高速 AI / SeedVR2 单步扩散**）与补帧（**RIFE 任意帧率**），原生支持 **macOS（Apple Silicon MPS + VideoToolbox）** 与 **Windows（NVIDIA CUDA + NVENC / CPU）**，同时兼容 Linux。

## 核心特性

- **双引擎 AI 视频超分**：
  - **Spandrel 高速引擎（默认，零 ComfyUI 依赖）**：内置三级异步流水线，支持 `RealPLKSR`、`SPAN`、`Compact`、`Real-ESRGAN`、`SwinIR`、`HAT` 等 42 种开源架构（默认推荐 `2xPublic_realplksr_dysample_layernorm_real.safetensors` 写实 2× 权重），兼顾高画质与批量速度。
  - **SeedVR2 扩散精修引擎（`--engine seedvr2`）**：无头复用本机 ComfyUI 核心运行字节跳动 SeedVR2（3B / 7B INT8）单步扩散模型，内置 Apple Silicon MPS `Conv3d → Conv2d` 5× 提速优化，适合短片极致精修。
- **独立 RIFE 任意帧率补帧**：零 ComfyUI 运行时依赖，内置纯 PyTorch `IFNet` 与三级异步流水线，支持 2× 倍频及任意 `--target-fps`（如 `24fps → 60fps`、`23.976 → 59.94fps`），含头部特征复用与轻量切镜防鬼影。
- **一条龙最优顺序**：`mediaboost run --task both` 默认**先对低帧率原片做超分，再 RIFE 补帧**（如 `24fps → 2K → 60fps`），减少 60% 超分计算量并提升光流精度。
- **精确分数帧率与色彩透传**：完整保留 `29.97 → 59.94`（`60000/1001`）、`23.976 → 47.952` 与 `BT.709` / 色彩范围元数据。
- **长视频分段、断点续跑与原子落盘**：SeedVR2 按 `4n+1` 帧分段 + 段前预热重叠上下文，RIFE 关键帧对齐分段；`manifest.json` 原子保存、输出文件临时落盘再原子替换，中断时回收整棵子进程树。
- **单文件 & 整目录批量队列**：自然集数排序、高帧率自动跳过、同名输出冲突检测、散热冷却间隔、分片多 worker 并行且无损合入源音轨。

## 环境要求

- **Python**：`>= 3.11`，推荐 **Python 3.14**
- **FFmpeg / FFprobe**：
  - **macOS**：`brew install ffmpeg`
  - **Windows**：`winget install Gyan.FFmpeg` 或 `scoop install ffmpeg`
- **SeedVR2 模型与 ComfyUI**（仅 `--engine seedvr2` 需要）：
  - 本机已安装包含 SeedVR2 核心节点的 ComfyUI（默认自动发现 `~/ComfyUI-Installs/ComfyUI/ComfyUI`、`~/ComfyUI`、`C:\ComfyUI` 等路径，或设置 `MEDIABOOST_COMFY_DIR`）。
  - SeedVR2 权重：`seedvr2_7b_int8_convrot.safetensors`（或 `3b`）与 `seedvr2_ema_vae_fp16.safetensors`。

## 安装

使用 [`uv`](https://docs.astral.sh/uv/)（macOS 与 Windows 通用）：

```bash
# 安装完整功能（含补帧、AI 超分依赖与开发测试工具）
uv sync
```

> **Windows NVIDIA CUDA 说明**：PyPI 及其镜像上的 `torch` / `torchvision` 都只有 CPU-only 构建，因此 `pyproject.toml` 已用 `[[tool.uv.index]]`（cu130 索引）+ `[tool.uv.sources]` 的 `sys_platform == 'win32'` 标记，让 `uv sync` **自动装 GPU 版**（torch 2.14.1+cu130 / torchvision 0.29.1+cu130），无需再手动替换。
>
> 该索引默认指向国内镜像 `https://mirrors.nju.edu.cn/pytorch/whl/cu130`（官方 `download.pytorch.org` 在境内经常龟速/断流）；想改用官方源或别的 CUDA 版本，改 `pyproject.toml` 里这个 index 的 `url` 后执行 `uv lock && uv sync`。macOS / Linux 不受影响，仍从默认索引安装。

## 快速上手

### 统一 CLI（推荐）

```bash
# 查看帮助与版本
uv run mediaboost --version
uv run mediaboost --help

# 单文件：仅补帧（默认 2×；传 --target-fps 支持非整数倍如 24 → 60fps）
uv run mediaboost run --input in.mp4 --out out_60fps.mp4 --task vfi --target-fps 60

# 单文件：AI 超分（先用 --limit 41 试跑前 1~2 秒看画质与耗时）
uv run mediaboost upscale --input in_720p.mp4 --out preview_2k.mp4 --scale 2.0 --limit 41
uv run mediaboost upscale --input in_720p.mp4 --out out_2k.mp4 --scale 2.0

# 单文件：AI 超分 + RIFE 补帧一条龙（默认先低帧率超分，再补帧到 60fps）
uv run mediaboost run --input in_720p_24fps.mp4 --out out_2k_60fps.mp4 --task both --scale 2.0 --target-fps 60

# 整目录批量补帧（先 dry-run 预览，再正式执行）
uv run mediaboost run --input-dir "/path/to/series" --task vfi --target-fps 60 --dry-run
uv run mediaboost run --input-dir "/path/to/series" --task vfi --target-fps 60 --cooldown 10 --log-file work/batch.log
```

> **智能自动选参说明**：`mediaboost run` / `mediaboost vfi` 的编码器（`--vfi-encoder auto`）、预设（`--vfi-preset auto`）、质量（`--vfi-crf 0` / `--vfi-quality 0`）、批大小（`--vfi-batch 0`）、分块（`--vfi-chunk 0`）与并发卡数（`--workers 0`）默认全部开启**按源视频信息 + 本机硬件智能推导**：
> - **编码器与预设**：NVIDIA GPU 自动选 `hevc_nvenc` + `p5`，macOS 自动选 `hevc_videotoolbox`，无硬编退回 `libx265` + `medium`。
> - **质量（CRF/CQ）**：根据源片分辨率、源码率与帧率比（`target_fps / src_fps`）自动反解目标码率对应的 `cq/crf`（范围 `16~36`，避免低码率源片体积暴涨，也可传 `--vfi-bitrate-ratio 1.2` 或显式 `--vfi-crf` 覆盖）。
> - **显存与批大小**：按分辨率像素数与实际 GPU 显存自动分档（24 GB 卡：`<5Mpx` 用 `batch=8, chunk=32`，`5~8Mpx` 用 `batch=4, chunk=16`，`≥8Mpx` 如 `3840×2160` 用 `batch=2, chunk=16`；12 GB / 8 GB 卡自动再降档）。任何参数均可显式传参覆盖。

Windows PowerShell 示例：

```powershell
$env:MEDIABOOST_COMFY_DIR = "D:\ComfyUI"
$env:MEDIABOOST_RIFE_MODEL = "D:\Models\rife_v4.26.safetensors"
uv run mediaboost upscale --input "D:\Videos\ep1.mp4" --out "D:\Videos\ep1_2k.mp4" --scale 2.0 --encoder hevc_nvenc
uv run mediaboost run --input "D:\Videos\ep1.mp4" --out "D:\Videos\ep1_2k_60fps.mp4" --task both --target-fps 60
```

## 常用环境变量

> 旧前缀 `COMFYCLI_*` 仍保留作为向后兼容兜底。

| 变量名 | 说明 |
| --- | --- |
| `MEDIABOOST_RIFE_MODEL` / `RIFE_MODEL` | RIFE 模型权重路径（默认查找 `./models/rife_v4.26.safetensors` 与 `~/ComfyUI-Shared/models/frame_interpolation/rife_v4.26.safetensors`） |
| `MEDIABOOST_UPSCALE_MODEL` / `UPSCALE_MODEL` | Spandrel 超分模型权重路径 |
| `MEDIABOOST_COMFY_DIR` / `COMFY_DIR` | 本机 ComfyUI 根目录（仅 `--engine seedvr2` 无头加载需要） |
| `MEDIABOOST_COMFY_PY` | 执行 SeedVR2 的 ComfyUI Python 路径（默认自动发现 ComfyUI `.venv`） |
| `MEDIABOOST_SEEDVR2_MODEL` / `SEEDVR2_MODEL` | SeedVR2 扩散模型权重路径（默认自动发现 `seedvr2_7b_int8_convrot.safetensors` / `3b`） |
| `MEDIABOOST_SEEDVR2_VAE` / `SEEDVR2_VAE` | SeedVR2 EMA VAE 权重路径（默认自动发现 `seedvr2_ema_vae_fp16.safetensors`） |
| `MEDIABOOST_PY` | 指定执行 RIFE 补帧子进程的 Python 路径 |
| `MEDIABOOST_WORK_DIR` | 覆盖默认中间工作目录（默认 `./work`） |

## 项目结构

```text
.
├── pyproject.toml           # 包元数据、依赖与 CLI 入口
├── .python-version          # 默认 Python 版本（3.14）
├── src/mediaboost/
│   ├── cli.py               # 统一命令行入口（mediaboost run / vfi / upscale）
│   ├── config.py            # 跨平台路径/ComfyUI/模型发现、命名清洗、信号与日志
│   ├── media.py             # FFmpeg/FFprobe/PyAV 封装、编码命令、concat 转义与原子输出
│   ├── manifest.py          # 原子 Manifest 断点续跑、均衡分片与临时段清理
│   ├── runner.py            # 共享三段式异步流水线、设备精度与分片合并/封装
│   ├── models/ifnet.py      # 独立纯 PyTorch IFNet（RIFE v4.x）
│   ├── vfi.py               # RIFE 任意帧率补帧引擎（MPS / CUDA / CPU）
│   ├── upscale.py           # AI 超分统一 CLI 与尺寸规划入口
│   ├── upscale_spandrel.py  # Spandrel 高速 AI 超分引擎（RealPLKSR / SPAN / ESRGAN）
│   ├── upscale_seedvr2.py   # SeedVR2 单步扩散精修引擎（无头 ComfyUI 核心）
│   └── pipeline.py          # 单文件与整目录批量调度器
├── tools/batch/             # 批量补帧运维脚本（自动选参 / 看门狗 / 校验 / 重编码）
│   ├── run_batch.sh         # 入口：按源目录自动推导 CRF、batch、workers 并后台启动
│   ├── auto_profile.py      # 源片探测 → 推荐参数（码率模型实测标定）
│   ├── run_vfi_batch.sh     # 批处理主程序（eps/dir/one/status，等温 + 看门狗 + 续跑）
│   ├── verify_60fps.py      # 成品校验（帧率/帧数/时长/音轨/PTS）
│   ├── reencode_cq.sh       # 按新 cq 重编码（纯转码，带清单式断点）
│   ├── reencode_pool.sh     # 并行重编码（每卡 3 路 NVENC）
│   └── stop_after.sh        # 停在指定集边界
└── tests/                   # 单元测试与端到端合成视频测试
```

批量补帧的完整用法（含新机器复现清单、参数自动推导原理、已知坑）见
[docs/vfi-batch.md](docs/vfi-batch.md)。一条命令即可：

```bash
tools/batch/run_batch.sh "F:/data/诛仙/S1"
```

## 开发与测试

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```
