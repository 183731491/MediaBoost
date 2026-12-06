from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from mediaboost.models.ifnet import (  # noqa: E402
    IFNet,
    detect_rife_config,
    load_rife_model,
    pad_to_patch_size,
    state_dict_prefix_replace,
)


def test_pad_to_patch_size_aligns_to_64_and_handles_tiny_inputs():
    x = torch.zeros((1, 3, 70, 100))
    padded = pad_to_patch_size(x, (64, 64), padding_mode="reflect")
    assert padded.shape == (1, 3, 128, 128)

    aligned = torch.zeros((1, 3, 64, 128))
    assert pad_to_patch_size(aligned, (64, 64)).shape == (1, 3, 64, 128)

    # Tiny tensor where reflect pad would exceed dim -> safely falls back to replicate
    tiny = torch.ones((1, 3, 16, 20))
    padded_tiny = pad_to_patch_size(tiny, (64, 64), padding_mode="reflect")
    assert padded_tiny.shape == (1, 3, 64, 64)


def test_state_dict_prefix_replace_handles_nested_prefixes():
    sd = {
        "module.encode.cnn0.weight": torch.zeros(1),
        "flownet.blocks.0.w": torch.ones(1),
        "module.flownet.encode.cnn1.weight": torch.ones(1),
    }
    replaced = state_dict_prefix_replace(sd, {"module.": "", "flownet.": ""})
    assert "encode.cnn0.weight" in replaced
    assert "blocks.0.w" in replaced
    assert "encode.cnn1.weight" in replaced


def test_ifnet_forward_detect_config_and_device_grid_cache():
    model = IFNet(head_ch=4, channels=(16, 16, 16, 16, 16)).eval()
    head_ch, channels = detect_rife_config(model.state_dict())
    assert head_ch == 4
    assert channels == [16, 16, 16, 16, 16]

    img0 = torch.rand((2, 3, 64, 64))
    img1 = torch.rand((2, 3, 64, 64))
    with torch.inference_mode():
        f0 = model.extract_features(img0)
        f1 = model.extract_features(img1)
        out = model(img0, img1, timestep=0.5, cache={"img0": f0, "img1": f1})
    assert out.shape == (2, 3, 64, 64)
    assert (64, 64, torch.device("cpu")) in model._warp_grids


def test_ifnet_set_scale_and_half_scale_forward():
    model = IFNet(head_ch=4, channels=(16, 16, 16, 16, 16)).eval()
    model.set_scale(0.5)
    assert model.scale_list == [32, 16, 8, 4, 2]
    assert model.pad_align == 128

    img0 = torch.rand((1, 3, 128, 128))
    img1 = torch.rand((1, 3, 128, 128))
    with torch.inference_mode():
        out = model(img0, img1, timestep=0.5)
    assert out.shape == (1, 3, 128, 128)

    with pytest.raises(ValueError, match="Unsupported RIFE scale"):
        model.set_scale(0.75)


def test_load_rife_model_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="找不到 RIFE 模型权重"):
        load_rife_model(tmp_path / "missing.safetensors", "cpu", torch.float32)
