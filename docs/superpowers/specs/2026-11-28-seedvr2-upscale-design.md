# Comfycli SeedVR2 AI 视频超分引擎设计方案

> **历史快照（勿按本文路径/命名操作）**：项目已于 2026-12-06 改名为 **mediaboost**——包目录 `src/comfycli/` → `src/mediaboost/`，CLI `comfycli` → `mediaboost`，环境变量前缀 `COMFYCLI_*` → `MEDIABOOST_*`（旧前缀仍作兼容兜底）。
> 本文的 `src/comfycli/...` 路径与 `comfycli` 命令均为当时的写法；另注：`upscale` 的**默认引擎后来改为 Spandrel**（`--engine spandrel`），SeedVR2 变为可选的 `--engine seedvr2` 精修路径。当前行为以 [README](../../../README.md) 为准。

日期：2026-11-28（已采纳精简方案：移除原有传统数学缩放，`upscale` 全面升级为 SeedVR2 AI 超分）

## 1. 背景与目标

原有的 `upscale` 仅提供传统数学重采样（VideoToolbox `scale_vt` / CPU `swscale`），与播放器全屏拉伸观感无异，已无保留价值。本次将其彻底替换为 **SeedVR2 单步扩散 AI 视频超分引擎**，复刻 ComfyUI 官方 `Upscale Video (SeedVR2)` 蓝图流程：

- **真正画质重建**：无头复用本机 ComfyUI 核心运行 `seedvr2_7b_int8_convrot.safetensors`（兼容 3B/7B INT8/FP16）+ `seedvr2_ema_vae_fp16.safetensors`，实现单步扩散细节重建与强视频时序一致性。
- **长视频分段与断点续跑**：按 `4n+1` 帧分段 + `manifest.json` 原子断点续跑 + 段前预热重叠上下文，杜绝长视频 OOM 且支持任意中断续跑。
- **跨平台（macOS MPS + Windows CUDA）**：自动发现本机 ComfyUI 安装目录、Python 解释器及模型权重，并支持环境变量显式覆盖。
- **一条龙最优顺序**：`comfycli run --task both` 默认采用 **先低帧率原片 SeedVR2 超分 → 再 RIFE 补帧**（如 `24fps → 2K → 60fps`），减少 60% 超分计算量并提升光流精度；同时保留 `--order vfi-first` 可选。
- **快速试看**：支持 `--limit N` 试跑前 N 帧（如 41 帧，约 1.7 秒）快速确认画质和单帧耗时。

### 移除项
- 彻底移除 `scale_vt`、`swscale`、`cas` 及相关参数（`--scaler`、`--interp`、`--cas`、`--upscale-extra`）。

---

## 2. 核心架构与数据流

### 2.1 模块职责
1. **[src/comfycli/config.py](file:///Users/gelu/Code/Comfycli/src/comfycli/config.py)**（新增跨平台 ComfyUI & SeedVR2 自动发现）：
   - `default_comfy_dir()`：`COMFYCLI_COMFY_DIR` → macOS/Windows 常见安装目录（`~/ComfyUI-Installs/ComfyUI/ComfyUI`、`~/ComfyUI`、`~/Code/ComfyUI`、`C:/ComfyUI` 等）。
   - `resolve_comfy_python(comfy_dir)`：`COMFYCLI_COMFY_PY` → `comfy_dir/.venv/bin/python3`（macOS/Linux）或 `comfy_dir/.venv/Scripts/python.exe`（Windows）→ `sys.executable`，校验 `torch`、`torchvision`、`av`、`comfy`。
   - `default_seedvr2_model(comfy_dir)`：`COMFYCLI_SEEDVR2_MODEL` → 依次在 `./models/diffusion_models/`、`~/ComfyUI-Shared/models/diffusion_models/`、`comfy_dir/models/diffusion_models/` 中查找 `seedvr2_7b_int8_convrot.safetensors` / `seedvr2_3b_int8_convrot.safetensors` 或匹配 `seedvr2*.safetensors`。
   - `default_seedvr2_vae(comfy_dir)`：`COMFYCLI_SEEDVR2_VAE` → 对应 `vae/` 目录下的 `seedvr2_ema_vae_fp16.safetensors`。
2. **[src/comfycli/upscale.py](file:///Users/gelu/Code/Comfycli/src/comfycli/upscale.py)**（彻底重构为 SeedVR2 AI 超分引擎）：
   - 保持顶层轻量（`--help` 与纯逻辑函数不导入 `torch` / `comfy` / `av`）。
   - 保留 `compute_output_dims`、`normalize_encoder`、`is_vt_encoder`、`is_nvenc_encoder` 等跨平台输出尺寸与硬件编码能力（输出编码继续支持 macOS `hevc_videotoolbox`、Windows `hevc_nvenc` 及软编 `libx265`/`libx264`，并完整透传 `bt709` 色彩元数据与源精确分数帧率）。
   - 新增 `plan_sr_segments(total_frames, segment_frames, overlap)`：
     - 将 `segment_frames` 向上规整为 `4n+1`（最小 5）。
     - 第 0 段编码区间 `[0, b0]`，解码区间 `[0, b0]`，`trim_head = 0`。
     - 后续第 `i` 段编码区间 `[a, b]`（与前段无缝衔接 `a = prev_b + 1`），解码区间 `[max(0, a - overlap), b]`，`trim_head = a - decode_a`。推理获得前序时序上下文后，仅写出 `[trim_head:]`，保证全片帧数严格等于源帧数、零重复、零丢帧、各段可独立断点续跑。
3. **[src/comfycli/pipeline.py](file:///Users/gelu/Code/Comfycli/src/comfycli/pipeline.py)** & **[src/comfycli/cli.py](file:///Users/gelu/Code/Comfycli/src/comfycli/cli.py)**：
   - `comfycli upscale` / `comfycli-upscale` 直接对应 SeedVR2 AI 超分引擎。
   - `comfycli run` 在 `task in ("upscale", "both")` 时自动通过 `resolve_comfy_python` 调度 `comfycli.upscale`，`--task both` 默认按 `--order sr-first` 执行（`原片 → SeedVR2 超分 → RIFE 补帧`），并透传 SeedVR2 参数（`--sr-model`、`--sr-vae`、`--comfy-dir`、`--sr-segment-frames`、`--sr-overlap`、`--sr-color-fix`、`--sr-seed`、`--sr-tile-size`、`--sr-chunk-frames`、`--sr-temporal-overlap`）。

### 2.2 单段 SeedVR2 推理流程（与 ComfyUI 官方蓝图严格一致）

```text
PyAV decode_from(src, decode_a, fps, decode_n, start_time)
  ↓  RGB24 numpy → float32 [0, 1] (T, H, W, 3)
Lanczos/Bicubic Resize → (T, out_h, out_w, 3)   # original_resized_images
  ↓
SeedVR2Preprocess.execute(resized_images)       # 空间 pad 到 16 倍数，时间 pad 到 4n+1
  ↓
VAEEncodeTiled (tile_size=512, overlap=128, temporal_size=64, temporal_overlap=8)
  ↓
SeedVR2TemporalChunk (auto 或 manual 4n+1, temporal_overlap)
  ↓  逐块执行
SeedVR2Conditioning + KSampler (steps=1, cfg=1.0, euler, simple, denoise=1.0, seed)
  ↓
SeedVR2TemporalMerge (Hann 窗平滑融合)
  ↓
VAEDecodeTiled (tile_size=512, overlap=128, temporal_size=64, temporal_overlap=8)
  ↓
SeedVR2PostProcessing (color_correction_method=lab|wavelet|adain|none)
  ↓
裁剪掉段前预热帧 [trim_head:] → FFmpeg 编码（精确原 fps_frac + bt709 色彩透传）
  ↓
全段完成 → concat + 源音轨无损拷贝 (-c:a copy) + atomic_output
```

---

## 3. 验证计划
1. **单元测试**：
   - `plan_sr_segments` 分段、`4n+1` 规整、段前预热裁剪覆盖 `[0, total_frames - 1]` 零丢帧零重复验证。
   - 跨平台 ComfyUI 目录 / Python / SeedVR2 模型与 VAE 自动发现测试（macOS & Windows 路径布局）。
   - `upscale` 输出编码命令跨平台测试（macOS VideoToolbox / Windows NVENC / CPU libx265 + 色彩元数据 + 精确分数帧率）。
   - `pipeline` `--task both` 下 `sr-first` 与 `vfi-first` 顺序和参数透传测试。
   - `comfycli upscale --help` 惰性导入校验（不加载 `torch`/`comfy`/`av`）。
2. **真实片源实测**：
   - 用《存在感_零》第 1 集 `1280×720 24fps` 跑 `comfycli upscale --scale 2.0 --limit 41`（前 41 帧，约 1.7 秒）在 M3 Max 64GB 上实测 `seedvr2_7b_int8_convrot` 真实画质、色彩保真度与单帧耗时。
