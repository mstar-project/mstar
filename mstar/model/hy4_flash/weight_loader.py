"""Hy4-flash checkpoint loading. The module tree uses the checkpoint's own names, so the remap only drops what the
text model doesn't serve (the ViT, the DFly2 drafter) and the TP read plan slices the big tensors per rank."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import torch
from torch import nn

from mstar.model.loader.base import StackedParamRule
from mstar.model.loader.iterators import TensorSlice

logger = logging.getLogger(__name__)

_SKIP_PREFIXES = ("vit.", "model.dfly_layers.")
_EXPERTS_RE = re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$")
_ENGRAM_TABLE_RE = re.compile(r"^model\.layers\.(\d+)\.engram_layer\.multi_head_embedding\.embedding\.weight$")

STACKED_PARAMS = [
    StackedParamRule(".gate_up_proj", ".gate_proj", 0),
    StackedParamRule(".gate_up_proj", ".up_proj", 1),
]

# what the reference keeps in fp32 (`_keep_in_fp32_modules_strict`); everything else follows the engine's compute
# dtype. The fp32 LM head's weights stay in the checkpoint's bf16, which the head's fp32 product reads exactly
# (`Hy4FlashForCausalLM.logits`).
FP32_PARAM_SUFFIXES = (
    "mlp.gate.weight", "e_score_correction_bias",
    "hc_fn", "hc_base", "hc_scale", "hc_head_fn", "hc_head_base", "hc_head_scale",
    "learnable_sink_param", "key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape",
)


def remapper(num_layers: int):
    """Checkpoint name -> module name, None for what the text model doesn't hold: the ViT, the drafter, and the
    layers past ``num_layers`` when serving the first layers of the checkpoint."""

    def remap(name: str) -> str | None:
        if name.startswith(_SKIP_PREFIXES) or not name.startswith(("model.", "lm_head.")):
            return None
        if name.startswith("model.layers.") and int(name.split(".")[2]) >= num_layers:
            return None
        return name.replace(".multi_head_embedding.embedding.weight", ".multi_head_embedding.weight")

    return remap


def restore_fp32_params(module: nn.Module) -> None:
    """Re-widen the params the reference runs in fp32, after a cast of the whole tree to the compute dtype."""
    for name, param in module.named_parameters():
        if name.endswith(FP32_PARAM_SUFFIXES) and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.float()


def read_plan(keys, model: nn.Module, tp_size: int) -> tuple[set[str], dict[str, TensorSlice]]:
    """The keys to read and this rank's slices of the stacked experts (by expert, under EP) and the Engram tables
    (by row), as the modules placed them."""
    remap = remapper(len(model.model.layers))
    wanted = {key for key in keys if remap(key) is not None}
    specs: dict[str, TensorSlice] = {}
    if tp_size == 1:
        return wanted, specs
    layers = model.model.layers
    for key in wanted:
        if (m := _EXPERTS_RE.search(key)) is not None:
            layer = int(key.split(".")[2])
            experts = layers[layer].mlp.experts
            if experts.num_local != experts.num_experts:
                specs[key] = TensorSlice(0, experts.expert_start, experts.expert_start + experts.num_local)
            elif m.group(1) == "down_proj":
                specs[key] = TensorSlice(2, experts.inter_start, experts.inter_start + experts.local_inter)
        elif (m := _ENGRAM_TABLE_RE.match(key)) is not None:
            table = layers[int(m.group(1))].engram_layer.multi_head_embedding
            specs[key] = TensorSlice(0, table.start, table.start + table.local_rows)
    return wanted, specs


def load_checkpoint(model: nn.Module, config, source: str, device, tp_group) -> set[str]:
    """Load ``source`` into ``model`` (`Hy4FlashForCausalLM`), refusing a parameter the checkpoint left unset."""
    from mstar.model.loader.base import load_weights_into
    from mstar.model.loader.iterators import iter_safetensors_shards

    del config
    index = Path(source) / "model.safetensors.index.json"
    if index.is_file():
        with open(index) as f:
            keys = list(json.load(f)["weight_map"])
    else:
        from safetensors import safe_open

        with safe_open(str(Path(source) / "model.safetensors"), framework="pt") as f:
            keys = list(f.keys())
    tp_rank = tp_group.rank if tp_group is not None else 0
    tp_size = tp_group.world_size if tp_group is not None else 1
    wanted, specs = read_plan(keys, model, tp_size)
    logger.info("Hy4-flash read plan: %d of %d keys, %d sliced (tp %d/%d)", len(wanted), len(keys), len(specs),
                tp_rank, tp_size)
    weights = iter_safetensors_shards(source, device=device, keys=wanted, slice_spec=specs.get)
    # strict: every key read lands, and every parameter (each shard of a fused one) gets a weight
    return load_weights_into(model, weights, stacked_params=STACKED_PARAMS,
                             name_remapper=remapper(len(model.model.layers)), strict=True)
