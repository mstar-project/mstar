"""Inkling 2's weight loader. On a small checkpoint spread over two files: the attention projections into their fused
weights' shards, experts whose codes and scales sit in different files, and every shard required. On a mixed NVFP4 /
MXFP8 checkpoint: the formats `detect_expert_formats` finds, what it and the loader refuse, and the experts and their
routers loaded as the checkpoint stores them. The models are built from the formats discovery finds, as
`Inkling2DecoderLayer` builds its experts."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mstar.model.components.linear import FusedColumnLinear
from mstar.model.inkling2.components.experts import Inkling2Experts
from mstar.model.inkling2.components.language_model import MessageGates
from mstar.model.inkling2.weight_loader import (
    EXPERT_RECIPES,
    QUANT_CONFIG,
    detect_expert_formats,
    load_inkling2_weights,
)

# H and INTER: the smallest experts the kernels take (`nvfp4_mxfp8.check_expert_shapes`)
H, Q, KV, HEADS, REL, E, INTER, RANK = 256, 32, 16, 4, 8, 2, 128, 8
PREFIX = "model.llm.layers.0."
# each `Inkling2Experts` parameter's tensor under ``model.llm.layers.N.mlp.``
_CHECKPOINT_NAMES = {
    "gate_weight": "gate.weight", "gate_bias": "gate.bias",
    "gate_up_proj": "experts.w13_weight", "gate_up_scale": "experts.w13_weight_scale",
    "gate_up_amax": "experts.w13_weight_amax", "gate_up_denominator": "experts.w13_weight_outer_scale_denominator",
    "down_proj": "experts.w2_weight", "down_scale": "experts.w2_weight_scale",
    "down_amax": "experts.w2_weight_amax", "down_denominator": "experts.w2_weight_outer_scale_denominator",
}


def _discovered_experts(path, layers: int) -> list[Inkling2Experts]:
    """Each layer's experts in the format `detect_expert_formats` finds in the checkpoint under ``path``."""
    formats = detect_expert_formats(path)
    return [Inkling2Experts(num_experts=E, hidden_size=H, intermediate_size=INTER, top_k=2, route_scale=2.0,
                            softcaps=(4.0, 25.0), weight_format=formats[layer]) for layer in range(layers)]


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_proj = FusedColumnLinear(H, {"q": Q, "rel": REL, "gate": Q, "sink": HEADS, "k": KV, "v": KV})


class _Layer(nn.Module):
    def __init__(self, experts: Inkling2Experts):
        super().__init__()
        self.attn = _Attn()
        self.experts = experts
        self.gates = nn.ModuleDict({
            "qkv": MessageGates(("q", "k", "v"), H, RANK), "mlp": MessageGates(("mlp",), H, RANK),
        })


class _Model(nn.Module):
    """The parameters the two-file checkpoint's tensors fill, at the paths `_param_name` names."""

    def __init__(self, path):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer(experts) for experts in _discovered_experts(path, 1)])


class _ExpertsOnlyModel(nn.Module):
    def __init__(self, path, layers: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for experts in _discovered_experts(path, layers):
            layer = nn.Module()
            layer.experts = experts
            self.model.layers.append(layer)


def _experts(fmt: str, layer: int, seed: int) -> dict[str, torch.Tensor]:
    """One layer's checkpoint tensors in ``fmt``: random codes and scales, and the router's bf16 weight and fp32
    bias."""
    g = torch.Generator().manual_seed(seed)
    p = f"model.llm.layers.{layer}.mlp."
    out = {f"{p}gate.weight": torch.randn(E, H, generator=g).to(torch.bfloat16),
           f"{p}gate.bias": torch.randn(E, generator=g) * 0.1}
    for which, (rows, cols) in (("w13", (2 * INTER, H)), ("w2", (H, INTER))):
        w = f"{p}experts.{which}_weight"
        if fmt == "nvfp4":
            out[w] = torch.randint(0, 256, (E, rows, cols // 2), dtype=torch.uint8, generator=g)
            out[w + "_scale"] = (torch.rand((E, rows, cols // 16), generator=g) * 2.0 + 0.25).to(torch.float8_e4m3fn)
            out[w + "_amax"] = torch.rand((E,), generator=g) * 4.0 + 0.5
            out[w + "_outer_scale_denominator"] = torch.full((1,), 6.0 * 448.0)
        else:
            out[w] = (torch.randn((E, rows, cols), generator=g) * 0.5).to(torch.float8_e4m3fn)
            out[w + "_scale"] = torch.randint(118, 130, (E, rows, cols // 32), dtype=torch.uint8, generator=g)
    return out


def _quant_config(
    path, recipes: dict[int, str], tamper: tuple[str, object] | None = None, only_fmt: str | None = None,
) -> None:
    """An ``hf_quant_config.json`` with one parameter group per format, as the checkpoint has."""
    groups = []
    for fmt in sorted(set(recipes.values())):
        group = {"compute_dtype": fmt, "tensors": [
            f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
            for layer, f in recipes.items() if f == fmt for which in ("w13", "w2")
        ]}
        group |= json.loads(json.dumps(EXPERT_RECIPES[fmt]))
        if fmt == "mxfp8":
            group["weight_block_shape"] = [32, 32]
        if tamper is not None and (only_fmt is None or fmt == only_fmt):
            key, value = tamper
            if key == "scale_selection_rule" and fmt == "nvfp4":
                group["required_activation_quantization"][key] = value
            elif key in group and key != "required_activation_quantization":
                group[key] = value
            elif key == "required_activation_quantization":
                group[key] = value
        groups.append(group)
    (path / QUANT_CONFIG).write_text(json.dumps({"model": {"parameter_groups": groups}, "quant_method": "inkling2"}))


def _checkpoint(tmp_path, drop: str | None = None):
    torch.manual_seed(0)
    proj = {"wq_du": Q, "wr_du": REL, "attn_sink_proj": HEADS, "gate_attn": Q, "wk_dv": KV, "wv_dv": KV}
    tensors = {f"{PREFIX}attn.{name}.weight": torch.randn(rows, H) for name, rows in proj.items()}
    tensors |= _experts("mxfp8", 0, seed=1)
    for controller in ("attn", "k", "v", "mlp"):
        tensors |= {
            f"{PREFIX}controllers.{controller}.down_weight": torch.randn(RANK, 2 * H),
            f"{PREFIX}controllers.{controller}.forget_weight": torch.randn(H, RANK),
            f"{PREFIX}controllers.{controller}.gain_weight": torch.randn(H, RANK),
        }
    if drop:
        tensors.pop(f"{PREFIX}attn.{drop}.weight")
    # every other tensor in the second file: an expert's codes and its scales apart
    keys = sorted(tensors)
    save_file({k: tensors[k] for k in keys[::2]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({k: tensors[k] for k in keys[1::2]}, str(tmp_path / "model-00002-of-00002.safetensors"))
    _quant_config(tmp_path, {0: "mxfp8"})
    return tensors


def _assert_experts_are_the_checkpoints(model: nn.Module, tensors: dict[str, torch.Tensor]) -> None:
    """Every expert parameter holds its checkpoint tensor bit for bit, in its dtype and layout:
    `Inkling2Experts.finalize` lays them out for the GEMMs."""
    for layer, module in enumerate(model.model.layers):
        for name, param in module.experts.named_parameters():
            want = tensors[f"model.llm.layers.{layer}.mlp.{_CHECKPOINT_NAMES[name]}"]
            assert param.dtype == want.dtype and torch.equal(param.view(torch.uint8), want.view(torch.uint8)), name


def test_a_checkpoint_in_two_files_fills_the_fused_shards_and_the_experts(tmp_path):
    tensors = _checkpoint(tmp_path)
    model = _Model(tmp_path)
    filled = load_inkling2_weights(model, tmp_path)
    attn = model.model.layers[0].attn
    want = torch.cat([tensors[f"{PREFIX}attn.{n}.weight"] for n in ("wq_du", "wr_du", "gate_attn", "attn_sink_proj",
                                                                  "wk_dv", "wv_dv")])
    torch.testing.assert_close(attn.qkv_proj.weight.data, want)
    # the query, key and value controllers' weights stack stream by stream (attn feeds the query input), gain then
    # forget, the MLP's in a gate of its own
    qkv = model.model.layers[0].gates["qkv"]
    streams = ("attn", "k", "v")
    want_down = torch.cat([tensors[f"{PREFIX}controllers.{s}.down_weight"] for s in streams])
    torch.testing.assert_close(qkv.down_proj.weight.data, want_down)
    want_up = torch.cat([tensors[f"{PREFIX}controllers.{s}.{g}_weight"] for s in streams for g in ("gain", "forget")])
    torch.testing.assert_close(qkv.up_proj.weight.data, want_up)
    mlp = model.model.layers[0].gates["mlp"]
    torch.testing.assert_close(mlp.down_proj.weight.data, tensors[f"{PREFIX}controllers.mlp.down_weight"])
    _assert_experts_are_the_checkpoints(model, tensors)
    assert "model.layers.0.attn.qkv_proj.weight:sink" in filled
    assert "model.layers.0.gates.qkv.down_proj.weight:k" in filled
    assert "model.layers.0.gates.qkv.up_proj.weight:q.forget" in filled
    assert "model.layers.0.gates.qkv.up_proj.weight:v.gain" in filled
    assert "model.layers.0.gates.mlp.up_proj.weight:mlp.gain" in filled


def test_a_missing_shard_is_an_error(tmp_path):
    _checkpoint(tmp_path, drop="attn_sink_proj")
    with pytest.raises(ValueError, match="qkv_proj.weight:sink"):
        load_inkling2_weights(_Model(tmp_path), tmp_path)


def test_a_tensor_in_two_files_is_an_error(tmp_path):
    tensors = _checkpoint(tmp_path)
    key = sorted(tensors)[0]
    save_file({key: tensors[key]}, str(tmp_path / "model-extra.safetensors"))
    with pytest.raises(ValueError, match="in two checkpoint files"):
        load_inkling2_weights(_Model(tmp_path), tmp_path)


def _mixed_checkpoint(tmp_path, extra: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Layer 0's experts NVFP4, layer 1's MXFP8 (and ``extra``), in one file."""
    tensors = _experts("nvfp4", 0, seed=1) | _experts("mxfp8", 1, seed=2) | (extra or {})
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tensors


def test_detect_expert_formats_and_the_experts_load_as_the_checkpoint_stores_them(tmp_path):
    tensors = _mixed_checkpoint(tmp_path)
    _quant_config(tmp_path, {0: "nvfp4", 1: "mxfp8"})
    assert detect_expert_formats(tmp_path) == {0: "nvfp4", 1: "mxfp8"}
    model = _ExpertsOnlyModel(tmp_path)
    load_inkling2_weights(model, tmp_path)
    _assert_experts_are_the_checkpoints(model, tensors)


def test_detect_and_the_loader_refuse_what_the_kernels_do_not_implement(tmp_path):
    tensors = _mixed_checkpoint(tmp_path)
    with pytest.raises(ValueError, match=QUANT_CONFIG):
        detect_expert_formats(tmp_path)  # no config
    for tamper, match in (
        (("scale_selection_rule", "max"), "required_activation_quantization"),
        (("required_activation_quantization", None), "required_activation_quantization"),
        (("weight_transform", "cast"), "weight_transform"),
    ):
        _quant_config(tmp_path, {0: "nvfp4", 1: "mxfp8"}, tamper)
        with pytest.raises(ValueError, match=match):
            detect_expert_formats(tmp_path)
    # Tampering only the MXFP8 group exercises its recipe check independently of layer 0's NVFP4 group.
    _quant_config(tmp_path, {0: "nvfp4", 1: "mxfp8"}, ("weight_transform", "cast"), only_fmt="mxfp8")
    with pytest.raises(ValueError, match="weight_transform"):
        detect_expert_formats(tmp_path)
    _quant_config(tmp_path, {0: "mxfp8", 1: "mxfp8"})  # layer 0's tensors are NVFP4
    with pytest.raises(ValueError, match="amax"):
        detect_expert_formats(tmp_path)
    _quant_config(tmp_path, {0: "nvfp4", 1: "mxfp8"})
    # dense experts: the kernels are NVFP4 and MXFP8 only, and nothing dequantizes them
    dense = {f"model.llm.layers.2.mlp.experts.{w}_weight": torch.zeros(E, *shape, dtype=torch.bfloat16)
             for w, shape in (("w13", (2 * INTER, H)), ("w2", (H, INTER)))}
    _mixed_checkpoint(tmp_path, dense)
    with pytest.raises(ValueError, match=r"layers \[2\] have no block scales"):
        detect_expert_formats(tmp_path)
    # a scale stored in another dtype is an error, not a silent cast (both NVFP4 and MXFP8)
    for layer in (0, 1):
        key = f"model.llm.layers.{layer}.mlp.experts.w13_weight_scale"
        _mixed_checkpoint(tmp_path, {key: tensors[key].float()})
        with pytest.raises(ValueError, match="dtype"):
            load_inkling2_weights(_ExpertsOnlyModel(tmp_path), tmp_path)
    # and a router weight bf16 cannot hold, not a silent rounding
    _mixed_checkpoint(tmp_path, {"model.llm.layers.0.mlp.gate.weight": torch.full((E, H), 1.0 + 2.0**-12)})
    with pytest.raises(ValueError, match="bf16"):
        load_inkling2_weights(_ExpertsOnlyModel(tmp_path), tmp_path)
