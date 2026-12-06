"""Standalone PyTorch IFNet (RIFE v4.x) implementation with zero ComfyUI runtime dependency."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def pad_to_patch_size(
    img: torch.Tensor,
    patch_size: tuple[int, int] = (64, 64),
    padding_mode: str = "reflect",
) -> torch.Tensor:
    """Pad spatial dims (H, W) of a 4D NCHW tensor up to multiples of patch_size."""
    pad: tuple[int, ...] = ()
    needs_fallback = False
    for i in range(img.ndim - 2):
        dim = img.shape[i + 2]
        rem = (patch_size[i] - dim % patch_size[i]) % patch_size[i]
        if padding_mode == "reflect" and rem >= dim:
            needs_fallback = True
        pad = (0, rem) + pad
    if any(pad):
        mode = "replicate" if needs_fallback else padding_mode
        return F.pad(img, pad, mode=mode)
    return img


def state_dict_prefix_replace(
    state_dict: dict[str, torch.Tensor],
    replace_prefix: dict[str, str],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k
        while True:
            changed = False
            for old_p, new_p in replace_prefix.items():
                if new_k.startswith(old_p):
                    new_k = new_p + new_k[len(old_p) :]
                    changed = True
                    break
            if not changed:
                break
        out[new_k] = v
    return out


def _warp_grid(flow: torch.Tensor, warp_grids: dict) -> torch.Tensor:
    _, _, height, width = flow.shape
    base_grid, inv_flow_div = warp_grids[(height, width, flow.device)]
    return (base_grid + flow.float() * inv_flow_div).permute(0, 2, 3, 1)


def _sample_with_grid(img: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(
        img.float(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).to(img.dtype)


def _warp(img: torch.Tensor, flow: torch.Tensor, warp_grids: dict) -> torch.Tensor:
    return _sample_with_grid(img, _warp_grid(flow, warp_grids))


class Head(nn.Module):
    def __init__(self, out_ch: int = 4, device=None, dtype=None):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1, device=device, dtype=dtype)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1, device=device, dtype=dtype)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1, device=device, dtype=dtype)
        self.cnn3 = nn.ConvTranspose2d(16, out_ch, 4, 2, 1, device=device, dtype=dtype)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c: int, device=None, dtype=None):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1, device=device, dtype=dtype)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1), device=device, dtype=dtype))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(torch.addcmul(x, self.conv(x), self.beta))


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int = 64, device=None, dtype=None):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(in_planes, c // 2, 3, 2, 1, device=device, dtype=dtype), nn.LeakyReLU(0.2, True)
            ),
            nn.Sequential(nn.Conv2d(c // 2, c, 3, 2, 1, device=device, dtype=dtype), nn.LeakyReLU(0.2, True)),
        )
        self.convblock = nn.Sequential(*(ResConv(c, device=device, dtype=dtype) for _ in range(8)))
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1, device=device, dtype=dtype),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor, flow: torch.Tensor | None = None, scale: int = 1):
        if scale != 1:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear")
        if flow is not None:
            if scale != 1:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear").div_(scale)
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = self.lastconv(feat)
        if scale != 1:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear")
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNet(nn.Module):
    def __init__(
        self,
        head_ch: int = 4,
        channels: tuple[int, ...] = (192, 128, 96, 64, 32),
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.encode = Head(out_ch=head_ch, device=device, dtype=dtype)
        block_in = [7 + 2 * head_ch] + [8 + 4 + 8 + 2 * head_ch] * 4
        self.blocks = nn.ModuleList(
            [IFBlock(block_in[i], channels[i], device=device, dtype=dtype) for i in range(5)]
        )
        self.scale_list = [16, 8, 4, 2, 1]
        self.pad_align = 64
        self._warp_grids: dict = {}

    def set_scale(self, scale: float = 1.0) -> None:
        """Configure optical-flow pyramid scale (1.0=full res, 0.5=half res for 4K fast motion)."""
        if scale not in (0.25, 0.5, 1.0):
            raise ValueError(f"Unsupported RIFE scale {scale}; expected one of 1.0, 0.5, 0.25")
        mult = int(round(1.0 / scale))
        self.scale_list = [16 * mult, 8 * mult, 4 * mult, 2 * mult, mult]
        self.pad_align = 64 * mult

    def _get_warp_grid(
        self, height: int, width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (height, width, device)
        cached = self._warp_grids.get(key)
        if cached is not None:
            return cached
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        inv_w = 2.0 / max(width - 1.0, 1.0)
        inv_h = 2.0 / max(height - 1.0, 1.0)
        entry = (
            torch.stack((grid_x, grid_y), dim=0).unsqueeze(0),
            torch.tensor([inv_w, inv_h], dtype=torch.float32, device=device).view(1, 2, 1, 1),
        )
        self._warp_grids[key] = entry
        return entry

    def _build_warp_grids(self, height: int, width: int, device: torch.device) -> None:
        key = (height, width, device)
        if key in self._warp_grids:
            return
        self._warp_grids = {}
        self._get_warp_grid(height, width, device)

    def warp(self, img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        self._get_warp_grid(img.shape[2], img.shape[3], img.device)
        return _warp(img, flow, self._warp_grids)

    def extract_features(self, img: torch.Tensor) -> torch.Tensor:
        """Extract head features for a batch of frames for caching across pairs."""
        return self.encode(img)

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        timestep: float | torch.Tensor = 0.5,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, _, height, width = img0.shape
        if not isinstance(timestep, torch.Tensor):
            timestep = (
                torch.tensor(timestep, device=img0.device, dtype=img0.dtype)
                .view(1, 1, 1, 1)
                .expand(bsz, 1, height, width)
            )
        ts_const_spatial = timestep.stride(2) == 0 and timestep.stride(3) == 0

        self._build_warp_grids(height, width, img0.device)

        f0 = cache["img0"].expand(bsz, -1, -1, -1) if cache and "img0" in cache else self.encode(img0)
        f1 = cache["img1"].expand(bsz, -1, -1, -1) if cache and "img1" in cache else self.encode(img1)

        # Keep coarse IFBlocks at their native pyramid resolution instead of upsampling 13ch outputs
        # and warping 7ch features at full 4K only to downsample them again on the next block.
        # Only scale=1 blocks and the final RGB warp + lerp touch full resolution (~1.7x faster at 4K).
        img0_f0 = torch.cat((img0, f0), 1)
        img1_f1 = torch.cat((img1, f1), 1)

        def _at_scale(x: torch.Tensor, s: int) -> torch.Tensor:
            if s == 1:
                return x
            return F.interpolate(x, size=(height // s, width // s), mode="bilinear")

        def _warp_native(x: torch.Tensor, fl: torch.Tensor) -> torch.Tensor:
            self._get_warp_grid(x.shape[2], x.shape[3], x.device)
            return _sample_with_grid(x, _warp_grid(fl, self._warp_grids))

        flow = mask = feat = None
        w0 = w1 = None
        last_idx = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            s = self.scale_list[i]
            hs, ws = height // s, width // s
            if s == 1:
                ts_s = timestep
            elif ts_const_spatial:
                ts_s = timestep[:, :, :hs, :ws]
            else:
                ts_s = F.interpolate(timestep, size=(hs, ws), mode="bilinear")

            if flow is None:
                i0f0_s = _at_scale(img0_f0, s)
                i1f1_s = _at_scale(img1_f1, s)
                flow, mask, feat = block(
                    torch.cat((i0f0_s[:, :3], i1f1_s[:, :3], i0f0_s[:, 3:], i1f1_s[:, 3:], ts_s), 1),
                    None,
                    scale=1,
                )
            else:
                assert w0 is not None and w1 is not None and mask is not None and feat is not None
                fd, mask, feat = block(
                    torch.cat((w0[:, :3], w1[:, :3], w0[:, 3:], w1[:, 3:], ts_s, mask, feat), 1),
                    flow,
                    scale=1,
                )
                flow = flow.add_(fd)

            if i < last_idx:
                nxt_s = self.scale_list[i + 1]
                nxt_size = (height // nxt_s, width // nxt_s)
                ratio = s / nxt_s
                flow = F.interpolate(flow, size=nxt_size, mode="bilinear").mul_(ratio)
                mask = F.interpolate(mask, size=nxt_size, mode="bilinear")
                feat = F.interpolate(feat, size=nxt_size, mode="bilinear")
                w0 = _warp_native(_at_scale(img0_f0, nxt_s), flow[:, :2])
                w1 = _warp_native(_at_scale(img1_f1, nxt_s), flow[:, 2:4])
            else:
                if s != 1:
                    flow = F.interpolate(flow, size=(height, width), mode="bilinear").mul_(s)
                    mask = F.interpolate(mask, size=(height, width), mode="bilinear")
                warped_img0 = _warp_native(img0, flow[:, :2])
                warped_img1 = _warp_native(img1, flow[:, 2:4])

        assert mask is not None
        return torch.lerp(warped_img1, warped_img0, torch.sigmoid(mask))


def detect_rife_config(state_dict: dict[str, torch.Tensor]) -> tuple[int, list[int]]:
    head_ch = int(state_dict["encode.cnn3.weight"].shape[1])
    channels: list[int] = []
    for i in range(5):
        key = f"blocks.{i}.conv0.1.0.weight"
        if key in state_dict:
            channels.append(int(state_dict[key].shape[0]))
    if len(channels) != 5:
        raise ValueError(f"Unsupported RIFE model: expected 5 blocks, found {len(channels)}")
    return head_ch, channels


def load_rife_model(model_path: Path, device: str, dtype: torch.dtype) -> IFNet:
    if not model_path.exists():
        raise FileNotFoundError(
            f"找不到 RIFE 模型权重: {model_path}\n"
            "请通过 --model 或环境变量 MEDIABOOST_RIFE_MODEL / RIFE_MODEL 指定权重路径。"
        )
    if model_path.suffix.lower() == ".safetensors":
        sd = load_file(str(model_path))
    else:
        sd = torch.load(str(model_path), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
    sd = state_dict_prefix_replace(sd, {"module.": "", "flownet.": ""})
    key_map: dict[str, str] = {}
    for k in list(sd):
        for i in range(5):
            if k.startswith(f"block{i}."):
                key_map[k] = f"blocks.{i}.{k[len(f'block{i}.') :]}"
    if key_map:
        sd = {key_map.get(k, k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}
    head_ch, channels = detect_rife_config(sd)
    model = IFNet(head_ch=head_ch, channels=tuple(channels))
    model.load_state_dict(sd)
    model.eval().to(device=device, dtype=dtype)
    return model
