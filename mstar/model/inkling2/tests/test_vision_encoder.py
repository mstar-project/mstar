"""Inkling's merged patch order, per-image attention, and checkpoint packing."""

from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from mstar.model.inkling2.components.vision import Inkling2VisionEncoder, load_vision_weights
from mstar.model.inkling2.ops import vision

_SMALL = {
    "native_patch_size": 2, "adapter_merge_size": 2, "posemb_grid_size": 3,
    "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
    "layer_norm_eps": 1e-5, "mlp_ratio": 2, "projection_hidden_dim": 24, "projector_bias": False,
}


def _encoder():
    model = Inkling2VisionEncoder(_SMALL, 12).requires_grad_(False)
    rng = torch.Generator().manual_seed(123)
    for name, param in model.named_parameters():
        if ".ln_" in name and name.endswith(".weight"):
            param.fill_(1)
        else:
            param.uniform_(-0.25, 0.25, generator=rng)
    return model


def _single(model, pixels, h, w):
    """Independent eager calculation from a single spatial grid, without gather or pool indices."""
    b = model.backbone
    emb = b.embeddings
    # A native patch is 2x2, each input tile contains four such patches.
    raw = pixels.float().view(h, w, 2, 2, 2, 2, 3).permute(0, 2, 1, 4, 3, 5, 6)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])
    clip = ((raw / 255 - mean) / torch.tensor([0.26862954, 0.2613026, 0.2757771])).bfloat16()
    pe = 2 * (clip.float() * torch.tensor([0.26862954, 0.26130258, 0.27577711]) + mean) - 1
    patches = emb.patch_embedding(pe.bfloat16().reshape(-1, 12))
    pos = emb.position_embedding.float().T.reshape(1, 16, 3, 3)
    pos = F.interpolate(pos, size=(2*h, 2*w), mode="bilinear", align_corners=False)
    cls = emb.class_embedding + emb.cls_position_embedding
    x = b.ln_pre(torch.cat((cls[None], patches + pos.flatten(2)[0].T.bfloat16())))
    y_axis, x_axis = torch.meshgrid(torch.arange(1, 2*h+1), torch.arange(1, 2*w+1), indexing="ij")
    axes = torch.stack((x_axis, y_axis), -1).view(-1, 2)
    # Two complex pairs per axis in each 8-dimensional head. The CLS has zero phase.
    angles = (axes[..., None] * torch.tensor([1.0, 0.01])).reshape(-1, 4)
    angles = F.pad(angles, (0, 0, 1, 0))
    phase = torch.polar(torch.ones_like(angles), angles)[:, None]

    def rotate(q):
        pairs = torch.view_as_complex(q.float().reshape(-1, 2, 4, 2))
        return torch.view_as_real(pairs * phase).flatten(-2).bfloat16()

    for layer in b.layers:
        q, k, v = layer.self_attn.qkv_proj(layer.ln_1(x)).view(-1, 3, 2, 8).unbind(1)
        attn = F.scaled_dot_product_attention(*(t.transpose(0, 1) for t in (rotate(q), rotate(k), v)))
        x = x + layer.self_attn.out_proj(attn.transpose(0, 1).reshape_as(x)) * layer.ls_1.gamma
        x = x + layer.mlp(layer.ln_2(x)) * layer.ls_2.gamma
    merged = x[1:].view(h, 2, w, 2, 16).transpose(1, 2).reshape(h*w, 64)
    return model.proj_out(F.gelu(model.proj_in(merged)))


def test_packed_stills_match_independent_rectangular_grids():
    model = _encoder()
    rgb = torch.arange(8 * 4 * 4 * 3).remainder(256).view(-1, 4, 4, 3).bfloat16()
    rgb[0, 0] = -1
    result = model(rgb, [(1, 2, 3), (1, 2, 1)])
    expected = torch.cat((_single(model, rgb[:6], 2, 3), _single(model, rgb[6:], 2, 1)))
    assert result.shape == (8, 12) and result.dtype == torch.bfloat16
    torch.testing.assert_close(result, expected, atol=0.004, rtol=0.01)


def test_blackwell_vision_falls_back_only_when_fa4_is_missing():
    real_import = builtins.__import__

    def resolve_without(missing):
        def fake_import(name, *args, **kwargs):
            if name == "flash_attn.cute.interface":
                raise ModuleNotFoundError(missing, name=missing)
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", fake_import):
            # Bypass the device cache so the simulated installation cannot affect later tests.
            return vision._varlen_attention.__wrapped__(torch.device("cuda"))

    with patch.object(vision.current_platform, "cuda_capability", return_value=(10, 3)):
        for name in ("flash_attn", "flash_attn.cute", "flash_attn.cute.interface"):
            assert resolve_without(name) is None
        with pytest.raises(ModuleNotFoundError, match="cutlass"):
            resolve_without("cutlass")


def test_load_visual_shards_and_refuse_incomplete_qkv(tmp_path):
    source, target = _encoder(), Inkling2VisionEncoder(_SMALL, 12)
    checkpoint = {}
    for name, param in source.named_parameters():
        key = "model.visual." + name
        if "qkv_proj" in key:
            for proj, value in zip(("q_proj", "k_proj", "v_proj"), param.chunk(3), strict=True):
                checkpoint[key.replace("qkv_proj", proj)] = value.clone()
        else:
            checkpoint[key] = param
    items = list(checkpoint.items())
    save_file(dict(items[::2]), tmp_path / "model-01.safetensors")
    save_file(dict(items[1::2], **{"model.llm.embed.weight": torch.ones(3)}), tmp_path / "model-02.safetensors")
    assert load_vision_weights(target, tmp_path) == set(source.state_dict())
    torch.testing.assert_close(source.state_dict(), target.state_dict(), atol=0, rtol=0)
    name = "model.visual.backbone.layers.0.self_attn.k_proj.bias"
    with pytest.raises(ValueError, match="duplicate"):
        target.load_weights([*items, (name, checkpoint[name])])
    with pytest.raises(ValueError, match="shape"):
        target.load_weights([(name, checkpoint[name][:1])])
    del checkpoint[name]
    with pytest.raises(ValueError, match="missing.*k_proj.bias"):
        target.load_weights(checkpoint.items())


def test_reject_invalid_patches():
    model = _encoder()
    pixels = torch.zeros(2, 4, 4, 3, dtype=torch.bfloat16)
    for bad in ([], [(2, 1, 2)], [(1, 1, 1)], [(1, 0, 1), (1, 1, 2)]):
        with pytest.raises(ValueError):
            model(pixels, bad)
    with pytest.raises(ValueError, match="bf16"):
        model(pixels.float(), [(1, 1, 2)])


@pytest.fixture
def hopper(monkeypatch):
    # Exercise dispatch on CPU too, without caching the simulated capability for other tests.
    monkeypatch.setattr(vision, "current_platform", SimpleNamespace(cuda_capability=lambda device: (9, 0)))
    monkeypatch.setattr(vision, "_varlen_attention", vision._varlen_attention.__wrapped__)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_hopper_without_fa3_attends_within_each_image(hopper, monkeypatch, device):
    monkeypatch.setitem(sys.modules, "fa3_fwd_interface", None)
    lengths = [5, 9]  # CLS plus four or eight patches.
    qkv = torch.randn(14, 3, 2, 64, generator=torch.Generator().manual_seed(7)).to(device, torch.bfloat16)
    offsets = torch.tensor([0, 5, 14], device=device, dtype=torch.int32)
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
        out = vision.packed_attention(qkv, offsets, 9, lengths)
    assert [call.args[0].shape for call in sdpa.call_args_list] == [(1, 2, 5, 64), (1, 2, 9, 64)]
    assert out.dtype == qkv.dtype and out.device == qkv.device
    expected = []
    for image in qkv.cpu().float().split(lengths):
        q, k, v = image.transpose(0, 2).unbind(1)
        scores = (q @ k.transpose(-1, -2)) / 8
        expected.append((scores.softmax(-1) @ v).transpose(0, 1))
    torch.testing.assert_close(out.cpu().float(), torch.cat(expected), atol=0.008, rtol=0.008)


def test_hopper_uses_installed_fa3_and_surfaces_failures(hopper, monkeypatch):
    fa3 = Mock(side_effect=RuntimeError("kernel failed"))
    monkeypatch.setitem(sys.modules, "fa3_fwd_interface", SimpleNamespace(flash_attn_varlen_func=fa3))
    qkv = torch.zeros(5, 3, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kernel failed"):
        vision.packed_attention(qkv, torch.tensor([0, 5], dtype=torch.int32), 5, [5])
    assert fa3.call_args.kwargs["causal"] is False


def test_hopper_does_not_hide_broken_fa3_import(hopper, monkeypatch):
    class BrokenFA3:
        @property
        def flash_attn_varlen_func(self):
            raise ModuleNotFoundError("missing extension", name="fa3_fwd_cuda")

    monkeypatch.setitem(sys.modules, "fa3_fwd_interface", BrokenFA3())
    with pytest.raises(ModuleNotFoundError, match="missing extension"):
        vision._varlen_attention(torch.device("cuda"))
