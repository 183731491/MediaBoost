# RIFE 补帧批处理（Windows）

把一整个目录的片子批量做 `N fps → 60 fps` 补帧（RIFE + NVENC），带看门狗、按温度等温、断点续跑、成品校验和按需重编码。全部脚本在 `tools/batch/`，随仓库走 git。

## 0. 一条命令

```bash
tools/batch/run_batch.sh "F:/data/诛仙/S1"
```

它会自动推导 CRF、`--vfi-batch`、`--vfi-chunk`、并行卡数、输出目录、段目录、成品命名，日志写到 `work/S1_batch.out`。

想覆盖任意项就显式给，显式值优先：

```bash
RATIO=1.2 VFI_CRF=30 GPU_TEMP_MAX=55 OUT_EXT=mp4 tools/batch/run_batch.sh "F:/data/xxx" "G:/out"
```

## 1. 新 Windows 机器复现清单

| 步骤 | 命令 / 要求 | 说明 |
|---|---|---|
| 1. Python | 3.14（3.11+ 亦可）| 项目用 `uv` 管理依赖 |
| 2. uv | `curl -LsSf https://astral.sh/uv/install.sh \| sh` 或 winget | |
| 3. ffmpeg | **必须带 NVENC**：`ffmpeg -encoders \| findstr nvenc` 能看到 `hevc_nvenc` | 建议 gyan.dev 的 essentials/full build |
| 4. 驱动 | NVIDIA 驱动 ≥ 当前 CUDA 13 支持版本 | `nvidia-smi` 正常 |
| 5. 依赖 | `uv sync --extra vfi` | 默认 `dependencies = []`，**不装 vfi extra 就没有 torch/av/numpy** |
| 6. CUDA 版 torch | 已在 `pyproject.toml` 的 `[[tool.uv.index]] pytorch-cu130` + `[tool.uv.sources] win32` 里固定 | 国内走南大镜像；装完 `uv run --no-sync python -c "import torch;print(torch.cuda.is_available())"` 应为 True |
| 7. RIFE 权重 | `--vfi-model` 不传时按 `default_rife_model()` 找；本机在 `C:\Users\<user>\ComfyUI-Shared\models\frame_interpolation\rife_v4.26.safetensors` | 换机器要么同名同路径，要么每次传 `--vfi-model <路径>`（可用环境变量 `EXTRA_ARGS`）|
| 8. 磁盘 | 输入/输出/段目录留 ≥ 3 倍成品体积 | 4K 60fps crf16 约 4 GB/20min，cq30 约 1.6 GB |

自检：

```bash
uv run --no-sync python -c "import torch, av, numpy; print(torch.cuda.is_available())"
ffmpeg -hide_banner -encoders | grep hevc_nvenc
nvidia-smi --query-gpu=index,name,memory.total --format=csv
uv run --no-sync python tools/batch/auto_profile.py "F:/data/诛仙/S3"   # 只读源片，打印推荐参数
```

## 2. 脚本一览

| 脚本 | 作用 |
|---|---|
| `tools/batch/run_batch.sh` | **入口**。按源目录自动推导参数并后台启动批处理 |
| `tools/batch/auto_profile.py` | 探测源片（分辨率/帧率/码率/bpp）→ 推荐 CRF、batch、chunk、workers；`--emit` 输出 shell 变量 |
| `tools/batch/run_vfi_batch.sh` | 批处理主程序：`eps`（默认，一集一条命令）/ `dir` / `one <相对路径> [输出]` / `status`；看门狗 + 等温 + 断点续跑 |
| `tools/batch/verify_60fps.py` | 校验成品：帧率/分辨率/时长/帧数/音轨/PTS 空隙，输出 PASS/FAIL |
| `tools/batch/reencode_cq.sh` | 把已完成的成品按新 cq 重编码（纯转码，不重跑插帧），带清单式断点 |
| `tools/batch/reencode_pool.sh` | 并行重编码驱动：**每卡 3 路** NVENC（实测消费卡上限） |
| `tools/batch/stop_after.sh <集号>` | 停在指定集边界：该集出片后自动终止批处理 |

`work/` 目录被 `.gitignore` 忽略，只放日志、清单、临时文件，**不要**往里放脚本。

## 3. 参数自动推导原理

CRF 不是「越小越好」，而是由**源片每像素信息量**决定：

```
bpp = 源码率 ÷ (宽 × 高 × 源帧率)
目标码率 = 源码率 × (60 ÷ 源帧率) × RATIO      # RATIO 默认 1.0
```

再用本项目实测标定的码率模型反解 NVENC 的 `-cq`：

```
B(cq) ≈ 7.9 Mbps × (像素数 / 1920×1080) × 1.81^((24 - cq)/6)
```

标定数据（NVENC hevc p5，60fps）：

| 分辨率 | cq16 | cq24 | cq30 | cq34 | cq38 |
|---|---|---|---|---|---|
| 1080p | — | 7.9 Mbps | — | — | — |
| 3840×1608 | 29 Mbps | 27.5 | 15.2 | 9.9 | 6.6 |

要点：**4K 上 cq < 24 几乎压不动**（都是 27–31 Mbps），真正省体积要从 26 起步；1080p 在 cq24 就已经接近饱和。

`--vfi-batch` 的取值（与 `resolve_vfi_batch()` 保持一致）：

| 像素数 | batch | chunk |
|---|---|---|
| ≥ 8 Mpx（2160p 及以上）| 2 | 16 |
| 5 ~ 8 Mpx（如 3840×1608）| 4 | 16 |
| 其余（1080p 及以下）| 8 | 0 |

## 4. 行为约定

- **成品命名**：源名里若含 `NNfps` → 改写为 `60fps`（`27 3840x1608 25fps.mp4` → `27 3840x1608 60fps.mkv`）；否则追加 `_60fps`
- **跳过已完成**：`_60fps.mkv` / `_60fps.mp4` / 新命名都算成品，存在即跳过
- **断点续跑**：段文件留在 `<WORKROOT>/<stem>_<md5前6>/vfi/shard{0,1}`，重跑自动复用
- **看门狗**：`WATCHDOG_MIN`（默认 15）分钟内段数不增且输出目录无写入 → 判卡死，杀掉重试（`MAX_RETRY` 默认 2）
- **等温**：每集结束后等 GPU 降到 `GPU_TEMP_MAX`（默认 60 °C）；若温度连续 `TEMP_PLATEAU_MIN`（默认 5）分钟不再下降（桌面占用导致降不下去），视为已到底直接继续；`TEMP_WAIT_MAX`（默认 1800 s）是安全阀
- **日志**：`work/<TAG>_batch.out`（调度）、`work/ep_<part>_<集>.out`（单集）、`work/zhuxian_watchdog.log`（汇总）、`work/failures.txt`

## 5. 已知坑（都是实际踩过的）

1. **`hevc_nvenc` 不认 `-crf`**：传了会被静默忽略，退回默认 2 Mbps（画质塌方且看不出来）。必须 `-rc vbr -cq N -b:v 0`。mediaboost 内部是对的（`src/mediaboost/vfi.py`），自己写 ffmpeg 命令时注意
2. **消费级卡 NVENC 并发会话上限 = 3**：同卡第 4 路报 `OpenEncodeSessionEx failed: incompatible client key`。并行转码按每卡 3 路规划
3. **2160p 用 `--vfi-batch 4` 会崩**：显存打满 23.8/24 GB，NVENC 段编码报 `[Errno 22]`；用 batch 2（显存约 11 GB，速度不变）。`resolve_vfi_batch()` 已将降档阈值调整为 `≥8 Mpx → 2`、`5~8 Mpx → 4`、`其余 → 8`
4. **`-hwaccel cuda` 对纯 NVENC 转码无收益**（实测 38 s vs 32 s，更慢）
5. **文件名里的 `25fps`**：源站命名带帧率，直接继承会出现「60fps 的片子叫 25fps」，见命名规则
6. **别用 `&` 拼多个 `nohup`**：一次误操作会把同一批启动两次，两个 ffmpeg 抢同一个临时文件导致校验失败。启动后确认 `nvidia-smi` 或进程数
7. **SSD + TRIM**：误删的成品（`rm`/`Shift+Del`）在 SSD 上基本无法恢复，`DisableDeleteNotify=0` 时尤其如此。删之前先确认

## 6. 校验与重编码

```bash
# 单集校验
uv run --no-sync python tools/batch/verify_60fps.py "F:/data/诛仙/S3/01 4K.mkv" "G:/data/诛仙_60fps/S3/01 4K_60fps.mkv"

# 批量校验（示例：对目录里每集跑一遍，统计 PASS/FAIL）
uv run --no-sync python - <<'PY'
import subprocess, sys
from pathlib import Path
src, out = Path("F:/data/诛仙/S3"), Path("G:/data/诛仙_60fps/S3")
for s in sorted(src.iterdir()):
    r = subprocess.run([sys.executable, "tools/batch/verify_60fps.py", str(s), str(out / f"{s.stem}_60fps.mkv")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(s.stem, "PASS" if "结论: PASS" in r.stdout else "FAIL")
PY

# 单个文件降到 cq24（纯转码）
tools/batch/reencode_cq.sh "G:/data/xxx/某集_60fps.mkv" 24 0

# 整目录并行重编码（每卡 3 路）
PARALLEL=6 CQ=30 tools/batch/reencode_pool.sh "G:/data/诛仙_60fps/S3" "G:/data/诛仙_60fps/S2"
```

重编码完成后会在 `work/done_cq<N>_<目录名>.txt` 里记清单，重跑自动跳过；不再生成 `.crfNN` 空标记文件。

## 7. 换机器后的最小复现步骤

```powershell
git clone <repo> D:\MediaBoost; cd D:\MediaBoost
uv sync --extra vfi
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"     # 应为 True
tools/batch/run_batch.sh "F:/data/诛仙/S1"                             # Git Bash 里执行
```

如果需要 RIFE 权重放在非默认位置：

```bash
EXTRA_ARGS="--vfi-model D:/models/rife_v4.26.safetensors" tools/batch/run_batch.sh "F:/data/xxx"
```
