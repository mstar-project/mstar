"""Inkling 2's weight loader on a small checkpoint spread over two files: the attention projections into their
fused weights' shards, an expert whose tensors sit in different files, and every shard required."""

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.moe import FusedExperts
from mstar.model.inkling2.weight_loader import detect_expert_formats, load_inkling2_weights

H, Q, KV, HEADS, REL, E, INTER, RANK = 64, 32, 16, 4, 8, 2, 32, 8
PREFIX = "model.llm.layers.0."


class _Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Linear(2 * H, RANK, bias=False)
        self.up_proj = FusedColumnLinear(RANK, {"forget": H, "gain": H})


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
        self.gates = nn.ModuleDict({"q": _Gate()})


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
    tensors |= {
        f"{PREFIX}controllers.attn.down_weight": torch.randn(RANK, 2 * H),
        f"{PREFIX}controllers.attn.forget_weight": torch.randn(H, RANK),
        f"{PREFIX}controllers.attn.gain_weight": torch.randn(H, RANK),
    }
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
    want_gate_up = torch.cat([
        tensors[f"{PREFIX}controllers.attn.forget_weight"],
        tensors[f"{PREFIX}controllers.attn.gain_weight"],
    ])
    torch.testing.assert_close(model.model.layers[0].gates["q"].up_proj.weight.data, want_gate_up)
    experts = model.model.layers[0].experts
    assert torch.all(experts.gate_up_proj == 0.5) and torch.all(experts.down_proj == 0.25)
    assert "model.layers.0.attn.query_proj.weight:sink" in filled
    assert "model.layers.0.gates.q.up_proj.weight:forget" in filled
    assert "model.layers.0.gates.q.up_proj.weight:gain" in filled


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


def _nvfp4_tensors(rows: int, cols: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=g)
    scale = (torch.rand((E, rows, cols // 16), generator=g) * 2.0 + 0.25).to(torch.float8_e4m3fn)
    amax = torch.rand((E,), generator=g) * 4.0 + 0.5
    denom = torch.full((E,), 6.0 * 448.0, dtype=torch.float32)
    return weight, scale, amax, denom


def _mixed_expert_checkpoint(tmp_path):
    g = torch.Generator().manual_seed(7)
    w13_4, s13_4, a13_4, d13_4 = _nvfp4_tensors(2 * INTER, H, 1)
    w2_4, s2_4, a2_4, d2_4 = _nvfp4_tensors(H, INTER, 2)
    w13_8 = (torch.randn((E, 2 * INTER, H), generator=g) * 0.5).to(torch.float8_e4m3fn)
    s13_8 = torch.randint(123, 130, (E, 2 * INTER, H // 32), dtype=torch.uint8, generator=g)
    w2_8 = (torch.randn((E, H, INTER), generator=g) * 0.5).to(torch.float8_e4m3fn)
    s2_8 = torch.randint(123, 130, (E, H, INTER // 32), dtype=torch.uint8, generator=g)
    tensors = {
        "model.llm.layers.0.mlp.experts.w13_weight": w13_4,
        "model.llm.layers.0.mlp.experts.w13_weight_scale": s13_4,
        "model.llm.layers.0.mlp.experts.w13_weight_amax": a13_4,
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": d13_4,
        "model.llm.layers.0.mlp.experts.w2_weight": w2_4,
        "model.llm.layers.0.mlp.experts.w2_weight_scale": s2_4,
        "model.llm.layers.0.mlp.experts.w2_weight_amax": a2_4,
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": d2_4,
        "model.llm.layers.1.mlp.experts.w13_weight": w13_8,
        "model.llm.layers.1.mlp.experts.w13_weight_scale": s13_8,
        "model.llm.layers.1.mlp.experts.w2_weight": w2_8,
        "model.llm.layers.1.mlp.experts.w2_weight_scale": s2_8,
    }
    keys = sorted(tensors)
    save_file({k: tensors[k] for k in keys[::2]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({k: tensors[k] for k in keys[1::2]}, str(tmp_path / "model-00002-of-00002.safetensors"))


class _ExpertsOnlyModel(nn.Module):
    def __init__(self, formats: dict[int, str]):
        super().__init__()
        self.model = nn.Module()
        layers = []
        for i in range(2):
            layer = nn.Module()
            layer.experts = FusedExperts(
                num_experts=E, hidden_size=H, intermediate_size=INTER,
                softcaps=(4.0, 25.0), weight_format=formats.get(i),
            )
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)


def test_detect_expert_formats_and_packed_load_match_dequantized(tmp_path):
    _mixed_expert_checkpoint(tmp_path)
    formats = detect_expert_formats(tmp_path)
    assert formats == {0: "nvfp4", 1: "mxfp8"}

    packed = _ExpertsOnlyModel(formats)
    bf16 = _ExpertsOnlyModel({}).to(torch.bfloat16)
    load_inkling2_weights(packed, tmp_path)
    load_inkling2_weights(bf16, tmp_path)

    x = torch.randn(4, H, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int64)
    weights = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.2, 0.8]], dtype=torch.float32)
    for i in range(2):
        got = packed.model.layers[i].experts(x, weights, ids)
        want = bf16.model.layers[i].experts(x, weights, ids)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
