"""Loading a Gemma 4 checkpoint's text stack into this one.

The text stack sits under ``model.language_model`` (the vision and audio towers
beside it aren't loaded); the LM head is tied to the embedding, so the
checkpoint has none. The separate q/k/v and gate/up load into their fused
parameters (the global layers have no ``v_proj``). 26B-A4B stores each layer's
experts fused, ``experts.gate_up_proj`` ``(E, 2I, H)`` and ``experts.down_proj``
``(E, H, I)``, which are split per expert here so `FusedExperts`' loaders take
each expert's slice for this rank.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import torch
from torch import nn

from mstar.model.components.gemma4 import Gemma4TextConfig
from mstar.model.loader.base import StackedParamRule, load_weights_into
from mstar.model.loader.iterators import iter_safetensors_shards

_TEXT_PREFIX = "model.language_model."


def _stacked(num_experts: int | None) -> list[StackedParamRule]:
    rules = [
        # a layer whose V is its key projection has q and k only (`text_name_remapper`)
        StackedParamRule(".self_attn.qk_proj", ".self_attn.qk_proj.q", "q"),
        StackedParamRule(".self_attn.qk_proj", ".self_attn.qk_proj.k", "k"),
        StackedParamRule(".self_attn.qkv_proj", ".self_attn.q_proj", "q"),
        StackedParamRule(".self_attn.qkv_proj", ".self_attn.k_proj", "k"),
        StackedParamRule(".self_attn.qkv_proj", ".self_attn.v_proj", "v"),
    ]
    for i in range(num_experts or 0):
        rules += [
            StackedParamRule(".experts.gate_up_proj", f".experts.gate_proj.__expert{i}__.weight", f"gate:{i}"),
            StackedParamRule(".experts.gate_up_proj", f".experts.up_proj.__expert{i}__.weight", f"up:{i}"),
            StackedParamRule(".experts.down_proj", f".experts.down_proj.__expert{i}__.weight", f"down:{i}"),
        ]
    # after the experts': first match wins
    return rules + [
        StackedParamRule(".mlp.gate_up_proj", ".mlp.gate_proj", 0),
        StackedParamRule(".mlp.gate_up_proj", ".mlp.up_proj", 1),
    ]


def _split_experts(weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
    """Each fused expert tensor as one tensor per expert (and gate apart from up)."""
    for name, tensor in weights:
        if name.endswith(".experts.gate_up_proj"):
            base = name[: -len("gate_up_proj")]
            for i, w in enumerate(tensor):
                gate, up = w.chunk(2, dim=0)
                yield f"{base}gate_proj.__expert{i}__.weight", gate
                yield f"{base}up_proj.__expert{i}__.weight", up
        elif name.endswith(".experts.down_proj"):
            base = name[: -len("down_proj")]
            for i, w in enumerate(tensor):
                yield f"{base}down_proj.__expert{i}__.weight", w
        else:
            yield name, tensor


def text_name_remapper(k_eq_v_layers: frozenset[int]) -> Callable[[str], str | None]:
    """Our names for the text tower's: the layers in ``k_eq_v_layers`` load q and k into their
    ``qk_proj``, the rest q, k and v into ``qkv_proj``."""

    def remap(name: str) -> str | None:
        if not name.startswith(_TEXT_PREFIX):
            return None
        name = "model." + name[len(_TEXT_PREFIX):]
        parts = name.split(".")
        # model.layers.<i>.self_attn.<q|k>_proj.weight
        if len(parts) == 6 and parts[3] == "self_attn" and parts[4] in ("q_proj", "k_proj"):
            if int(parts[2]) in k_eq_v_layers:
                return f"model.layers.{parts[2]}.self_attn.qk_proj.{parts[4][0]}.{parts[5]}"
        return name

    return remap


def load_text_weights(
    model: nn.Module, path: str | Path, config: Gemma4TextConfig, device: torch.device | str = "cpu",
) -> set[str]:
    """Fill every parameter of ``model`` (a `Gemma4ForCausalLM`), or raise: a
    half-loaded stack, or a tensor this port has no parameter for, produces
    plausible garbage."""
    weights = iter_safetensors_shards(Path(path), device=device, prefix=_TEXT_PREFIX)
    return load_text_tensors(model, weights, config)


def load_text_tensors(
    model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]], config: Gemma4TextConfig,
) -> set[str]:
    """`load_text_weights` from ``(checkpoint name, tensor)`` pairs."""
    k_eq_v = config.global_layers if config.attention_k_eq_v else frozenset()
    return load_weights_into(
        model, _split_experts(_checked(weights, config)), stacked_params=_stacked(config.num_experts),
        name_remapper=text_name_remapper(k_eq_v), strict=True,
    )


def _checked(
    weights: Iterable[tuple[str, torch.Tensor]], config: Gemma4TextConfig,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Each attention projection checked whole against the config's geometry for its layer, before
    a TP loader takes its rank's rows: a config that lost the global layers' geometry would
    otherwise load a slice of each and run."""
    for name, tensor in weights:
        parts = name.split(".")
        # model.language_model.layers.<i>.self_attn.<q|k|v>_proj.weight
        if len(parts) == 7 and parts[4] == "self_attn" and parts[5] in ("q_proj", "k_proj", "v_proj"):
            sliding = config.is_sliding[int(parts[3])]
            head_dim = config.head_dim if sliding else config.global_head_dim
            heads = config.num_attention_heads if parts[5] == "q_proj" else (
                config.num_key_value_heads if sliding else config.num_global_key_value_heads
            )
            if tuple(tensor.shape) != (heads * head_dim, config.hidden_size):
                raise ValueError(
                    f"{name} is {tuple(tensor.shape)}, and the config gives layer {parts[3]} "
                    f"{heads} heads of {head_dim}: ({heads * head_dim}, {config.hidden_size})"
                )
        yield name, tensor
