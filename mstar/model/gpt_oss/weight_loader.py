"""Loading a gpt-oss checkpoint into this stack.

Names match the checkpoint's except q/k/v, which fill one fused projection. The experts' MXFP4 blocks, scales
and biases load as stored, and `GptOssForCausalLM.finalize` lays them out for the kernel afterwards.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from mstar.model.loader.base import StackedParamRule, load_weights_into
from mstar.model.loader.iterators import iter_safetensors_shards

STACKED_PARAMS: list[StackedParamRule] = [
    StackedParamRule(".self_attn.qkv_proj", f".self_attn.{shard}_proj", shard) for shard in ("q", "k", "v")
]


def load_weights(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> set[str]:
    """Fill every parameter of ``model`` from the checkpoint at ``path``, or raise: a checkpoint tensor with no
    parameter, or a parameter with no tensor, would leave a plausible-looking wrong model."""
    return load_weights_into(
        model, iter_safetensors_shards(Path(path), device=device, quant_methods=("mxfp4",)),
        stacked_params=STACKED_PARAMS, strict=True,
    )
