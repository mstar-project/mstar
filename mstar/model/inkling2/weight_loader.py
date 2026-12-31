"""Loading the Inkling 2 checkpoint's text stack into `Inkling2ForCausalLM`.

The checkpoint names its tensors as Thinking Machines' code does (``model.llm.layers.N.attn.wq_du``);
`_param_name` maps each to this stack's parameter. Three take more than a rename:

- **Routed experts** are NVFP4 (two E2M1 codes a byte, the even element in the low nibble, an
  E4M3 scale per 16 values and a per-expert factor ``amax / outer_scale_denominator``) in most
  layers, and MXFP8 (an E8M0 power of two per 32 values) in the last four. On Blackwell they
  quantize their activations as ``hf_quant_config.json`` requires (`detect_expert_formats` checks
  its recipes; dense experts are refused); on Hopper they run Humming on bf16 activations.
  `Inkling2Experts` take the codes and scales in the checkpoint's layout, and the router's weights;
  its ``finalize`` lays them out as its GEMMs read them.
- **Message queries** are stored as two (2 * core layers, hidden) tensors, ``[query, mlp]`` and
  ``[key, value]`` per core layer, merged into one (core layers, 4, hidden) in q, k, v, mlp order.
- **The unembedding** is padded to ``vocab_size`` rows; the head keeps all of them, and its logits are the first
  ``unpadded_vocab_size`` (an aligned GEMM output, `Inkling2ForCausalLM.lm_head`).
- **The attention projections** fill shards of a single fused ``attn.qkv_proj.weight`` (`_FUSED`) in
  ``q, rel, gate, sink, k, v`` order.

The tensors may be spread over any number of ``model*.safetensors`` files: each is read from the file that
holds it.

Every parameter must be filled; an unfilled one is an error, since a half-loaded model gives
plausible text.
"""

from __future__ import annotations

import json
import re
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from mstar.model.components.linear import FusedColumnLinear

_LLM = "model.llm."

# checkpoint suffix under ``layers.N.`` -> parameter under ``model.layers.N.``
_LAYER_RENAMES = {
    "attn.q_l2_clip.scale": "attn.q_scale",
    "attn.k_sconv.weight": "attn.k_conv.weight",
    "attn.v_sconv.weight": "attn.v_conv.weight",
    "attn.k_sconv.static_w": "attn.k_conv.static_weight",
    "attn.v_sconv.static_w": "attn.v_conv.static_weight",
    "attn.k_sconv.weight_proj": "attn.k_conv.weight_proj.weight",
    "attn.v_sconv.weight_proj": "attn.v_conv.weight_proj.weight",
    "attn.rel_l2_clip.scale": "attn.rel_scale",
    "attn.rel_logits_proj.proj": "attn.rel_logits",
    "attn.wo_ud.weight": "attn.o_proj.weight",
    "attn_norm.weight": "input_norm.weight",
    "q_input_norm.weight": "q_input_norm.weight",
    "k_input_norm.weight": "k_input_norm.weight",
    "v_input_norm.weight": "v_input_norm.weight",
    "mlp_norm.weight": "post_attention_norm.weight",
    "attn_sconv.weight": "attn_conv.weight",
    "mlp_sconv.weight": "mlp_conv.weight",
    # the experts route the tokens themselves, with the router's weights (`Inkling2Experts`)
    "mlp.gate.weight": "experts.gate_weight",
    "mlp.gate.bias": "experts.gate_bias",
}
# checkpoint suffix under ``layers.N.`` -> (fused parameter under ``model.layers.N.``, its shard)
_FUSED = {
    "attn.wq_du.weight": ("attn.qkv_proj.weight", "q"),
    "attn.wr_du.weight": ("attn.qkv_proj.weight", "rel"),
    "attn.gate_attn.weight": ("attn.qkv_proj.weight", "gate"),
    "attn.attn_sink_proj.weight": ("attn.qkv_proj.weight", "sink"),
    "attn.wk_dv.weight": ("attn.qkv_proj.weight", "k"),
    "attn.wv_dv.weight": ("attn.qkv_proj.weight", "v"),
}
# the message gates (`MessageGates`) and stream a controller feeds: ``attn`` gates the query input
_CONTROLLERS = {"attn": ("qkv", "q"), "k": ("qkv", "k"), "v": ("qkv", "v"), "mlp": ("mlp", "mlp")}
_CONTROLLER_WEIGHTS = {
    "down_weight": ("down_proj.weight", None),
    "forget_weight": ("up_proj.weight", "forget"),
    "gain_weight": ("up_proj.weight", "gain"),
}
_TOP = {
    "embed.weight": "model.embed_tokens.weight",
    "embed_norm.weight": "model.embed_norm.weight",
    "norm.weight": "model.norm.weight",
    "attn_res.output_query": "model.final_input.query",
}
_LAYER = re.compile(r"layers\.(\d+)\.(.+)")
_CONTROLLER = re.compile(r"controllers\.(\w+)\.(\w+)")
_EXPERTS = re.compile(r"layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight(.*)")


# What `hf_quant_config.json` must say of each quantized expert tensor for the experts to compute as the kernels
# do (`mstar.utils.block_scaled_moe.nvfp4_mxfp8`): the weight encoding, and the quantization each expert GEMM applies to
# its input activations (on Blackwell; Hopper runs Humming on bf16 activations).
EXPERT_RECIPES = {
    "nvfp4": {
        "weight_block_shape": [1, 16],
        "weight_scale_format": "amax_denominator",
        "weight_transform": "nvfp4_nearest",
        "required_activation_quantization": {
            "amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1", "rounding": "nearest",
            "scale_dtype": "float8_e4m3fn", "scale_selection_rule": "fouroversix_mae",
        },
    },
    "mxfp8": {
        "weight_transform": "mxfp8_nearest",
        "required_activation_quantization": {
            "block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest", "scale_dtype": "ue8m0",
        },
    },
}
QUANT_CONFIG = "hf_quant_config.json"


def _expert_groups(config: dict) -> dict[tuple[int, str], dict]:
    """``(layer, "w13" | "w2")`` -> its parameter group, for each expert weight `QUANT_CONFIG` lists."""
    groups = {}
    for group in config.get("model", {}).get("parameter_groups", []):
        for name in group.get("tensors", []):
            if name.startswith(_LLM) and (m := _EXPERTS.fullmatch(name[len(_LLM):])) and not m[3]:
                groups[(int(m[1]), m[2])] = group
    return groups


def detect_expert_formats(weights_dir: str | Path) -> dict[int, str]:
    """Each layer's routed-expert format (``"nvfp4"`` or ``"mxfp8"``), from the checkpoint's `QUANT_CONFIG`,
    checked against the safetensors headers (no tensor reads). Raises on dense (unscaled) experts, and unless every
    expert tensor's recipe matches `EXPERT_RECIPES` (whose activation quantization Blackwell applies directly, while
    Hopper runs Humming on bf16 activations). Returns ``{}`` for a checkpoint without expert tensors or without
    ``model*.safetensors``."""
    files = sorted(Path(weights_dir).glob("model*.safetensors"))
    suffixes: dict[int, set[str]] = {}
    for file in files:
        with safe_open(str(file), framework="pt") as handle:
            for full in handle.keys():
                if full.startswith(_LLM) and (m := _EXPERTS.fullmatch(full[len(_LLM):])) and m[2] == "w13":
                    suffixes.setdefault(int(m[1]), set()).add(m[3])
    dense = sorted(layer for layer, parts in suffixes.items() if "_scale" not in parts)
    if dense:
        # vLLM has no dense path for them either
        raise ValueError(f"{weights_dir}: the routed experts of layers {dense} have no block scales; Inkling 2's "
                         f"experts run NVFP4 or MXFP8 only")
    quantized = set(suffixes)
    if not quantized:
        return {}
    path = Path(weights_dir) / QUANT_CONFIG
    if not path.is_file():
        raise ValueError(f"{weights_dir}: quantized routed experts but no {QUANT_CONFIG} to say how they compute")
    groups = _expert_groups(json.loads(path.read_text()))
    formats: dict[int, str] = {}
    for layer in sorted(quantized):
        fmts = set()
        for which in ("w13", "w2"):
            group = groups.get((layer, which))
            if group is None:
                raise ValueError(f"{QUANT_CONFIG} lists no parameter group for layer {layer}'s {which} experts")
            fmt = group.get("compute_dtype")
            recipe = EXPERT_RECIPES.get(fmt)
            if recipe is None:
                raise ValueError(f"layer {layer} {which} experts: compute_dtype {fmt!r} is not one of "
                                 f"{sorted(EXPERT_RECIPES)}")
            for key, want in recipe.items():
                if group.get(key) != want:
                    raise ValueError(f"layer {layer} {which} experts ({fmt}): {key} is {group.get(key)!r}, the "
                                     f"kernels implement {want!r}")
            fmts.add(fmt)
        if len(fmts) != 1:
            raise ValueError(f"layer {layer}: w13 and w2 experts compute in different formats {sorted(fmts)}")
        fmt = fmts.pop()
        if (fmt == "nvfp4") != ("_amax" in suffixes[layer]):
            raise ValueError(f"layer {layer}: {QUANT_CONFIG} says {fmt}, but the tensors "
                             f"{'lack' if fmt == 'nvfp4' else 'have'} an NVFP4 amax")
        formats[layer] = fmt
    return formats


def _param_name(key: str) -> tuple[str, str | None] | None:
    """The parameter a checkpoint tensor ``key`` (under ``model.llm.``) fills, and the shard of it where the
    parameter is fused; None for the tensors that take more (experts, message queries, the head)."""
    if key in _TOP:
        return _TOP[key], None
    if m := re.fullmatch(r"attn_res\.attn_queries\.(\d+)", key):
        # the first layer reads the embeddings directly, so query i is layer i + 1's
        return f"model.layers.{int(m[1]) + 1}.attention_input.query", None
    if m := re.fullmatch(r"attn_res\.mlp_queries\.(\d+)", key):
        return f"model.layers.{m[1]}.mlp_input.query", None
    if not (m := _LAYER.fullmatch(key)):
        return None
    layer, rest = m[1], m[2]
    if rest in _LAYER_RENAMES:
        return f"model.layers.{layer}.{_LAYER_RENAMES[rest]}", None
    if rest in _FUSED:
        name, shard = _FUSED[rest]
        return f"model.layers.{layer}.{name}", shard
    if c := _CONTROLLER.fullmatch(rest):
        name, gate = _CONTROLLER_WEIGHTS[c[2]]
        gates, stream = _CONTROLLERS[c[1]]
        return f"model.layers.{layer}.gates.{gates}.{name}", stream if gate is None else f"{stream}.{gate}"
    return None


def _check_dtypes(prefix: str, which: str, got: dict[str, torch.Tensor],
                  allowed: dict[str, tuple[torch.dtype, ...]]) -> None:
    """Raise unless each quantized expert tensor has the dtype its format stores it in: `_copy` would cast any
    other dtype to the parameter's silently, so the check is on the checkpoint's own tensor."""
    for part, dtypes in allowed.items():
        if part not in got:
            raise ValueError(f"{prefix}: the checkpoint has no {which}{'' if part == 'weight' else part} tensor")
        if got[part].dtype not in dtypes:
            raise ValueError(f"{prefix} {which}{'' if part == 'weight' else part}: checkpoint dtype "
                             f"{got[part].dtype}, expected {' or '.join(map(str, dtypes))}")


def merge_message_queries(queries: torch.Tensor, kv_queries: torch.Tensor) -> torch.Tensor:
    """(2L, hidden) ``[query, mlp]`` and ``[key, value]`` per core layer -> (L, 4, hidden) as q, k, v, mlp."""
    q = queries.unflatten(0, (-1, 2))
    kv = kv_queries.unflatten(0, (-1, 2))
    return torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)


def _copy(params: dict[str, nn.Parameter], name: str, value: torch.Tensor, filled: set[str],
          shard: str | None = None) -> None:
    """Fills parameter ``name``, or its ``shard`` (a `FusedColumnLinear` weight's), recorded in ``filled`` as
    ``name`` or ``name:shard``."""
    param = params.get(name)
    if param is None:
        raise ValueError(f"checkpoint tensor maps to {name!r}, which the model has no parameter for")
    key = name if shard is None else f"{name}:{shard}"
    if key in filled:
        raise ValueError(f"{key} filled twice")
    with torch.no_grad():
        if shard is not None:
            # the fused weight's loader checks the shard's shape
            param.weight_loader(param, value.to(param.dtype), shard)
        else:
            # equal shapes, but for size-1 dims (an attention residual's query is (hidden,) there, (1, hidden) here)
            if value.squeeze().shape != param.squeeze().shape:
                raise ValueError(f"{name}: checkpoint shape {tuple(value.shape)}, parameter {tuple(param.shape)}")
            param.copy_(value.reshape(param.shape).to(param.dtype))
    filled.add(key)


def _expected(model: nn.Module) -> set[str]:
    """What a whole load fills (`_copy`'s keys): each parameter, or each shard of a fused one (its weight's and,
    with one, its bias's)."""
    fused = {f"{path}.{name}": m for path, m in model.named_modules() if isinstance(m, FusedColumnLinear)
             for name in ("weight", "bias") if getattr(m, name) is not None}
    out = set()
    for name, _ in model.named_parameters():
        out |= {f"{name}:{shard}" for shard in fused[name]._shard_sizes} if name in fused else {name}
    return out


def load_inkling2_weights(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> set[str]:
    """Fill every parameter of ``model`` (an `Inkling2ForCausalLM`) from the text stack's tensors (``model.llm.``)
    of the checkpoint under ``path``, in any number of ``model*.safetensors`` files. Returns what it filled
    (`_copy`'s keys); raises on any parameter or shard left unfilled or text-stack tensor left unread. The
    vision tower's tensors and the draft head's file are not read."""
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())
    files = sorted(Path(path).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model*.safetensors under {path}")
    filled: set[str] = set()
    unused: list[str] = []
    device = str(device)
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(str(file), framework="pt", device=device)) for file in files]
        # each text-stack tensor's file; a tensor in two files is an error, not the last one's copy
        where: dict[str, object] = {}
        for file, h in zip(files, handles, strict=True):
            for key in (k for k in h.keys() if k.startswith(_LLM)):
                if key in where:
                    raise ValueError(f"{key} is in two checkpoint files, the second {file.name}")
                where[key] = h

        def get(key: str) -> torch.Tensor:
            return where[key].get_tensor(key)

        experts: dict[tuple[str, str], dict[str, str]] = {}
        for full in where:
            key = full[len(_LLM):]
            if m := _EXPERTS.fullmatch(key):
                experts.setdefault((m[1], m[2]), {})[m[3] or "weight"] = full
                continue
            if key in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
                continue
            if key == "unembed.weight":
                head = params["lm_head.weight"]
                _copy(params, "lm_head.weight", get(full)[: head.shape[0]], filled)
                continue
            target = _param_name(key)
            if target is None:
                unused.append(full)
                continue
            value = get(full)
            # the routing kernels take the router weight in bf16, the checkpoint's: `_copy` would round any other
            if target[0].endswith(".experts.gate_weight") and not torch.equal(
                    value.to(torch.bfloat16).to(value.dtype), value):
                raise ValueError(f"{full}: Inkling 2's routing kernels take a bf16 router weight; this one is "
                                 f"{value.dtype} and not bf16-exact")
            _copy(params, target[0], value, filled, target[1])
        if f"{_LLM}middle_cycle_cross_pass_queries" in where:
            merged = merge_message_queries(
                get(f"{_LLM}middle_cycle_cross_pass_queries"), get(f"{_LLM}middle_cycle_cross_pass_kv_queries"),
            )
            _copy(params, "model.message_input.query", merged, filled)
        for (layer, which), parts in sorted(experts.items()):
            prefix = f"model.layers.{layer}.experts"
            proj = "gate_up" if which == "w13" else "down"
            fmt = getattr(modules.get(prefix), "weight_format", None)
            got = {name: get(key) for name, key in parts.items()}
            if fmt == "nvfp4":
                if "_amax" not in got or "_outer_scale_denominator" not in got:
                    raise ValueError(f"{prefix}: expected nvfp4 checkpoint tensors for {which}, got {sorted(got)}")
                _check_dtypes(prefix, which, got, {"weight": (torch.uint8,), "_scale": (torch.float8_e4m3fn,),
                                                   "_amax": (torch.float32,),
                                                   "_outer_scale_denominator": (torch.float32,)})
                _copy(params, f"{prefix}.{proj}_amax", got["_amax"], filled)
                _copy(params, f"{prefix}.{proj}_denominator", got["_outer_scale_denominator"], filled)
            elif fmt == "mxfp8":
                if "_amax" in got:
                    raise ValueError(f"{prefix}: expected mxfp8 checkpoint tensors for {which}, got nvfp4 (_amax)")
                _check_dtypes(prefix, which, got, {"weight": (torch.float8_e4m3fn,),
                                                   "_scale": (torch.uint8, torch.float8_e8m0fnu)})
                got["_scale"] = got["_scale"].view(torch.uint8)
            else:
                raise ValueError(f"{prefix}: no NVFP4 / MXFP8 experts to load {which} into; build the model with the "
                                 f"formats detect_expert_formats finds")
            # the checkpoint's layout: `Inkling2Experts.finalize` makes the GEMMs'
            _copy(params, f"{prefix}.{proj}_proj", got["weight"], filled)
            _copy(params, f"{prefix}.{proj}_scale", got["_scale"], filled)
            del got
    if unused:
        raise ValueError(f"{len(unused)} checkpoint tensor(s) map to no parameter, e.g. {unused[:5]}")
    missing = sorted(_expected(model) - filled)
    if missing:
        raise ValueError(f"{len(missing)} parameter(s) got no weight, e.g. {missing[:5]}")
    return filled


_VISION = "model.visual."


# the checkpoint's attention and MLP names -> the shared ViT blocks' (`qwen3_vit`): q, k and v into one fused
# weight's shards, the output projection and the MLP renamed
_VISION_RENAMES = {
    "self_attn.q_proj": ("self_attn.qkv", "q"), "self_attn.k_proj": ("self_attn.qkv", "k"),
    "self_attn.v_proj": ("self_attn.qkv", "v"), "self_attn.out_proj": ("self_attn.proj", None),
    "mlp.c_fc": ("mlp.linear_fc1", None), "mlp.c_proj": ("mlp.linear_fc2", None),
}


def _vision_param_name(key: str) -> tuple[str, str | None]:
    """A ``model.visual.`` checkpoint suffix as its `Inkling2VisionTower` parameter, and its shard of a fused one."""
    name = key.removeprefix("backbone.").removeprefix("embeddings.").replace(".gamma", "")
    for old, (new, shard) in _VISION_RENAMES.items():
        if f".{old}." in name:
            return name.replace(f".{old}.", f".{new}."), shard
    return name, None


def load_inkling2_vision_weights(
    tower: nn.Module, path: str | Path, device: torch.device | str = "cpu",
) -> set[str]:
    """Fill every parameter of ``tower`` (an `Inkling2VisionTower`) from the checkpoint's ``model.visual.``
    tensors, bf16 there as here. Returns the parameter names filled; raises on any parameter left unfilled or
    tensor left unread."""
    params = dict(tower.named_parameters())
    files = sorted(Path(path).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model*.safetensors under {path}")
    filled: set[str] = set()
    unused: list[str] = []
    for file in files:
        with safe_open(str(file), framework="pt", device=str(device)) as f:
            for full in (k for k in f.keys() if k.startswith(_VISION)):
                name, shard = _vision_param_name(full[len(_VISION):])
                if name not in params:
                    unused.append(full)
                    continue
                _copy(params, name, f.get_tensor(full), filled, shard)
    if unused:
        raise ValueError(f"{len(unused)} vision tensor(s) map to no parameter, e.g. {unused[:5]}")
    missing = sorted(_expected(tower) - filled)
    if missing:
        raise ValueError(f"{len(missing)} vision parameter(s) got no weight, e.g. {missing[:5]}")
    return filled
