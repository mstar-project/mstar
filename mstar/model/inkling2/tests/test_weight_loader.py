"""Inkling 2's weight loader on a small checkpoint spread over two files: the attention projections into their
fused weights' shards, an expert whose tensors sit in different files, and every shard required."""

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mstar.model.components.linear import FusedColumnLinear
from mstar.model.inkling2.weight_loader import load_inkling2_weights

H, Q, KV, HEADS, REL, E, INTER = 64, 32, 16, 4, 8, 2, 32
PREFIX = "model.llm.layers.0."


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_proj = FusedColumnLinear(H, {"q": Q, "rel": REL, "sink": HEADS, "gate": Q})
        self.kv_proj = FusedColumnLinear(H, {"k": KV, "v": KV})


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(E, 2 * INTER, H))
        self.down_proj = nn.Parameter(torch.zeros(E, H, INTER))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Attn()
        self.experts = _Experts()


class _Model(nn.Module):
    """The parameters the test's tensors fill, at the paths `_param_name` names."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer()])


def _mxfp8(rows: int, cols: int, value: float):
    """An MXFP8 expert tensor of ``value`` everywhere: e4m3 codes, one E8M0 power of two per 32 values."""
    weight = torch.full((E, rows, cols), value).to(torch.float8_e4m3fn)
    scale = torch.full((E, rows, cols // 32), 127, dtype=torch.uint8)  # 2 ** 0
    return weight, scale


def _checkpoint(tmp_path, drop: str | None = None):
    torch.manual_seed(0)
    proj = {"wq_du": Q, "wr_du": REL, "attn_sink_proj": HEADS, "gate_attn": Q, "wk_dv": KV, "wv_dv": KV}
    tensors = {f"{PREFIX}attn.{name}.weight": torch.randn(rows, H) for name, rows in proj.items()}
    w13, s13 = _mxfp8(2 * INTER, H, 0.5)
    w2, s2 = _mxfp8(H, INTER, 0.25)
    tensors |= {f"{PREFIX}mlp.experts.w13_weight": w13, f"{PREFIX}mlp.experts.w13_weight_scale": s13,
                f"{PREFIX}mlp.experts.w2_weight": w2, f"{PREFIX}mlp.experts.w2_weight_scale": s2}
    if drop:
        tensors.pop(f"{PREFIX}attn.{drop}.weight")
    # every other tensor in the second file: an expert's codes and its scales apart
    keys = sorted(tensors)
    save_file({k: tensors[k] for k in keys[::2]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({k: tensors[k] for k in keys[1::2]}, str(tmp_path / "model-00002-of-00002.safetensors"))
    return tensors


def test_a_checkpoint_in_two_files_fills_the_fused_shards_and_the_experts(tmp_path):
    tensors = _checkpoint(tmp_path)
    model = _Model()
    filled = load_inkling2_weights(model, tmp_path)
    attn = model.model.layers[0].attn
    want_query = torch.cat([tensors[f"{PREFIX}attn.{n}.weight"] for n in ("wq_du", "wr_du", "attn_sink_proj",
                                                                        "gate_attn")])
    torch.testing.assert_close(attn.query_proj.weight.data, want_query)
    want_kv = torch.cat([tensors[f"{PREFIX}attn.{n}.weight"] for n in ("wk_dv", "wv_dv")])
    torch.testing.assert_close(attn.kv_proj.weight.data, want_kv)
    experts = model.model.layers[0].experts
    assert torch.all(experts.gate_up_proj == 0.5) and torch.all(experts.down_proj == 0.25)
    assert "model.layers.0.attn.query_proj.weight:sink" in filled


def test_a_missing_shard_is_an_error(tmp_path):
    _checkpoint(tmp_path, drop="attn_sink_proj")
    with pytest.raises(ValueError, match="query_proj.weight:sink"):
        load_inkling2_weights(_Model(), tmp_path)


def test_a_tensor_in_two_files_is_an_error(tmp_path):
    tensors = _checkpoint(tmp_path)
    key = sorted(tensors)[0]
    save_file({key: tensors[key]}, str(tmp_path / "model-extra.safetensors"))
    with pytest.raises(ValueError, match="in two checkpoint files"):
        load_inkling2_weights(_Model(), tmp_path)
