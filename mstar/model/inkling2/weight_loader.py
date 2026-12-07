"""Loading the Inkling 2 checkpoint's text stack into `Inkling2ForCausalLM`, and its vision tower into
`Inkling2VisionTower` (`load_inkling2_vision_weights`: bf16 there as here, renames only).

The checkpoint names its tensors as Thinking Machines' code does (``model.llm.layers.N.attn.wq_du``);
`_param_name` maps each to this stack's parameter. Three take more than a rename:

- **Routed experts** are NVFP4 (two E2M1 codes a byte, the even element in the low nibble, an
  E4M3 scale per 16 values and a per-expert factor ``amax / outer_scale_denominator``) in most
  layers, and MXFP8 (an E8M0 power of two per 32 values) in the last four. Both are dequantized
  to the parameter's dtype here, value for value as transformers' ``Inkling2LoopDequantizeExperts``
  does. ``w13`` interleaves gate and up rows, which ``gate_up_proj`` holds gate first.
- **Message queries** are stored as two (2 * core layers, hidden) tensors, ``[query, mlp]`` and
  ``[key, value]`` per core layer, merged into one (core layers, 4, hidden) in q, k, v, mlp order.
- **The unembedding** is padded to ``vocab_size`` rows; the head keeps the first
  ``unpadded_vocab_size``.

Every parameter must be filled; an unfilled one is an error, since a half-loaded model gives
plausible text.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

_LLM = "model.llm."
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# experts dequantized at a time, which bounds the fp32 scratch
_EXPERTS_PER_CHUNK = 8

# checkpoint suffix under ``layers.N.`` -> parameter under ``model.layers.N.``
_LAYER_RENAMES = {
    "attn.wq_du.weight": "attn.q_proj.weight",
    "attn.q_l2_clip.scale": "attn.q_scale",
    "attn.wk_dv.weight": "attn.k_proj.weight",
    "attn.wv_dv.weight": "attn.v_proj.weight",
    "attn.k_sconv.weight": "attn.k_conv.weight",
    "attn.v_sconv.weight": "attn.v_conv.weight",
    "attn.k_sconv.static_w": "attn.k_conv.static_weight",
    "attn.v_sconv.static_w": "attn.v_conv.static_weight",
    "attn.k_sconv.weight_proj": "attn.k_conv.weight_proj.weight",
    "attn.v_sconv.weight_proj": "attn.v_conv.weight_proj.weight",
    "attn.wr_du.weight": "attn.rel_proj.weight",
    "attn.rel_l2_clip.scale": "attn.rel_scale",
    "attn.rel_logits_proj.proj": "attn.rel_logits",
    "attn.attn_sink_proj.weight": "attn.sink_proj.weight",
    "attn.gate_attn.weight": "attn.gate_proj.weight",
    "attn.wo_ud.weight": "attn.o_proj.weight",
    "attn_norm.weight": "input_norm.weight",
    "q_input_norm.weight": "q_input_norm.weight",
    "k_input_norm.weight": "k_input_norm.weight",
    "v_input_norm.weight": "v_input_norm.weight",
    "mlp_norm.weight": "post_attention_norm.weight",
    "attn_sconv.weight": "attn_conv.weight",
    "mlp_sconv.weight": "mlp_conv.weight",
    "mlp.gate.weight": "router.weight",
    "mlp.gate.bias": "router.e_score_correction_bias",
}
# the message gate a controller feeds: ``attn`` gates the query input
_CONTROLLERS = {"attn": "q", "k": "k", "v": "v", "mlp": "mlp"}
_CONTROLLER_WEIGHTS = {"down_weight": "down_proj", "forget_weight": "forget_proj", "gain_weight": "gain_proj"}
_TOP = {
    "embed.weight": "model.embed_tokens.weight",
    "embed_norm.weight": "model.embed_norm.weight",
    "norm.weight": "model.norm.weight",
    "attn_res.output_query": "model.final_input.query",
}
_LAYER = re.compile(r"layers\.(\d+)\.(.+)")
_CONTROLLER = re.compile(r"controllers\.(\w+)\.(\w+)")
_EXPERTS = re.compile(r"layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight(.*)")


def _param_name(key: str) -> str | None:
    """The parameter a checkpoint tensor ``key`` (under ``model.llm.``) fills by a rename, None for the
    tensors that take more (experts, message queries, the head)."""
    if key in _TOP:
        return _TOP[key]
    if m := re.fullmatch(r"attn_res\.attn_queries\.(\d+)", key):
        # the first layer reads the embeddings directly, so query i is layer i + 1's
        return f"model.layers.{int(m[1]) + 1}.attention_input.query"
    if m := re.fullmatch(r"attn_res\.mlp_queries\.(\d+)", key):
        return f"model.layers.{m[1]}.mlp_input.query"
    if not (m := _LAYER.fullmatch(key)):
        return None
    layer, rest = m[1], m[2]
    if rest in _LAYER_RENAMES:
        return f"model.layers.{layer}.{_LAYER_RENAMES[rest]}"
    if c := _CONTROLLER.fullmatch(rest):
        return f"model.layers.{layer}.gates.{_CONTROLLERS[c[1]]}.{_CONTROLLER_WEIGHTS[c[2]]}.weight"
    return None


def dequantize_experts(
    weight: torch.Tensor, scale: torch.Tensor, amax: torch.Tensor | None, denominator: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """One layer's routed experts ``(experts, rows, columns)`` in ``dtype``: NVFP4 where ``amax`` is given,
    MXFP8 otherwise (see the module docstring)."""
    experts, rows = weight.shape[:2]
    columns = weight.shape[2] * 2 if amax is not None else weight.shape[2]
    out = torch.empty(experts, rows, columns, dtype=dtype, device=weight.device)
    if amax is not None:
        values = torch.tensor(_E2M1, device=weight.device)
        byte = torch.arange(256, device=weight.device)
        byte_values = torch.stack((values[byte & 0xF], values[byte >> 4]), dim=-1)
        factor = amax.float() / denominator.float()
    for start in range(0, experts, _EXPERTS_PER_CHUNK):
        chunk = slice(start, start + _EXPERTS_PER_CHUNK)
        block = scale[chunk].float() if amax is not None else scale[chunk].view(torch.uint8).float()
        if amax is None:
            vals = weight[chunk].float().view(*block.shape, 32) * torch.exp2(block - 127)[..., None]
        else:
            vals = byte_values[weight[chunk].view(torch.uint8).long()].view(*block.shape, 16) * block[..., None]
            vals = vals * factor[chunk, None, None, None]
        out[chunk] = vals.reshape(-1, rows, columns).to(dtype)
    return out


def _deinterleave_rows(w: torch.Tensor) -> torch.Tensor:
    """``(experts, 2 * inter, hidden)`` with gate and up rows alternating -> gate rows, then up rows."""
    e, rows, cols = w.shape
    return w.view(e, rows // 2, 2, cols).transpose(1, 2).reshape(e, rows, cols)


def merge_message_queries(queries: torch.Tensor, kv_queries: torch.Tensor) -> torch.Tensor:
    """(2L, hidden) ``[query, mlp]`` and ``[key, value]`` per core layer -> (L, 4, hidden) as q, k, v, mlp."""
    q = queries.unflatten(0, (-1, 2))
    kv = kv_queries.unflatten(0, (-1, 2))
    return torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)


def _copy(params: dict[str, nn.Parameter], name: str, value: torch.Tensor, filled: set[str]) -> None:
    param = params.get(name)
    if param is None:
        raise ValueError(f"checkpoint tensor maps to {name!r}, which the model has no parameter for")
    # equal shapes, but for size-1 dims (an attention residual's query is (hidden,) there, (1, hidden) here)
    if value.squeeze().shape != param.squeeze().shape:
        raise ValueError(f"{name}: checkpoint shape {tuple(value.shape)}, parameter {tuple(param.shape)}")
    if name in filled:
        raise ValueError(f"{name} filled twice")
    with torch.no_grad():
        param.copy_(value.reshape(param.shape).to(param.dtype))
    filled.add(name)


def load_inkling2_weights(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> set[str]:
    """Fill every parameter of ``model`` (an `Inkling2ForCausalLM`) from the text stack's tensors (``model.llm.``)
    of the checkpoint under ``path``. Returns the parameter names filled; raises on any parameter left unfilled or
    text-stack tensor left unread. The vision tower's tensors and the draft head's file are not read."""
    params = dict(model.named_parameters())
    files = sorted(Path(path).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model*.safetensors under {path}")
    filled: set[str] = set()
    unused: list[str] = []
    device = str(device)
    for file in files:
        with safe_open(str(file), framework="pt", device=device) as f:
            keys = [k for k in f.keys() if k.startswith(_LLM)]
            experts: dict[tuple[str, str], dict[str, str]] = {}
            for full in keys:
                key = full[len(_LLM):]
                if m := _EXPERTS.fullmatch(key):
                    experts.setdefault((m[1], m[2]), {})[m[3] or "weight"] = full
                    continue
                if key in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
                    continue
                if key == "unembed.weight":
                    head = params["lm_head.weight"]
                    _copy(params, "lm_head.weight", f.get_tensor(full)[: head.shape[0]], filled)
                    continue
                name = _param_name(key)
                if name is None:
                    unused.append(full)
                    continue
                _copy(params, name, f.get_tensor(full), filled)
            if f"{_LLM}middle_cycle_cross_pass_queries" in keys:
                merged = merge_message_queries(
                    f.get_tensor(f"{_LLM}middle_cycle_cross_pass_queries"),
                    f.get_tensor(f"{_LLM}middle_cycle_cross_pass_kv_queries"),
                )
                _copy(params, "model.message_input.query", merged, filled)
            for (layer, which), parts in sorted(experts.items()):
                target = f"model.layers.{layer}.experts.{'gate_up_proj' if which == 'w13' else 'down_proj'}"
                get = {name: f.get_tensor(key) for name, key in parts.items()}
                value = dequantize_experts(
                    get["weight"], get["_scale"], get.get("_amax"), get.get("_outer_scale_denominator"),
                    params[target].dtype,
                )
                _copy(params, target, _deinterleave_rows(value) if which == "w13" else value, filled)
                del value, get
    if unused:
        raise ValueError(f"{len(unused)} checkpoint tensor(s) map to no parameter, e.g. {unused[:5]}")
    missing = sorted(set(params) - filled)
    if missing:
        raise ValueError(f"{len(missing)} parameter(s) got no weight, e.g. {missing[:5]}")
    return filled


_VISION = "model.visual."


def _vision_param_name(key: str) -> str:
    """A ``model.visual.`` checkpoint suffix as its `Inkling2VisionTower` parameter."""
    name = key.removeprefix("backbone.").removeprefix("embeddings.")
    name = name.replace(".mlp.", ".").replace(".gamma", "")
    return name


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
                name = _vision_param_name(full[len(_VISION):])
                if name not in params:
                    unused.append(full)
                    continue
                _copy(params, name, f.get_tensor(full), filled)
    if unused:
        raise ValueError(f"{len(unused)} vision tensor(s) map to no parameter, e.g. {unused[:5]}")
    missing = sorted(set(params) - filled)
    if missing:
        raise ValueError(f"{len(missing)} vision parameter(s) got no weight, e.g. {missing[:5]}")
    return filled
