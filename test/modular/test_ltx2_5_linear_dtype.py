"""LTX-2.5's DiT in block FP8 (``linear_dtype: fp8_block``) without a GPU.

Every DiT linear is a tensor-parallel one, so each rank of ``ltx2_5_tp2`` quantizes its own shard. The declaration
has to classify every linear, so a new layer can't change dtype silently, and every selected linear's parts have to
be whole blocks at TP 1 and TP 2, so both quantize the same blocks."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.model.components.diffusion.compile_utils import step_schedule_recompile_limit
from mstar.model.components.distributed.linear import ColumnParallelLinear
from mstar.model.components.fp8_formats import FP8_BLOCK, Fp8BlockFormat
from mstar.model.components.quant_linear import AppliedLinears, QuantWeight, StepDtypes, quant_capability
from mstar.model.ltx2_5 import weight_loader
from mstar.model.ltx2_5.components.transformer import QUANTIZABLE_LINEARS, LTX2DiT
from mstar.model.ltx2_5.config import DENOISE_LOOP, LTX2TransformerConfig, LTX25Config
from mstar.model.ltx2_5.ltx2_5_model import LTX25Model
from mstar.model.ltx2_5.submodules import LTXDenoiseSubmodule


@pytest.mark.parametrize("tp", [1, 2])
def test_the_declaration_classifies_every_dit_linear_and_each_part_is_whole_blocks(tp):
    with torch.device("meta"):
        dit = LTX2DiT(LTX25Config().transformer, SimpleNamespace(rank=0, world_size=tp))
    linears = {name: module for name, module in dit.named_modules() if quant_capability(module) is not None}
    selected = [name for name in linears if QUANTIZABLE_LINEARS.selected(name)]
    assert len(selected) == 48 * 20, "six attentions' projections and two feed-forwards' two linears a block"
    for name in selected:
        linear = linears[name]
        assert quant_capability(linear).capable, name
        for part in linear.output_partition_sizes:
            FP8_BLOCK.check(part, linear.weight.shape[1], torch.bfloat16)


def test_ltx_refuses_a_format_it_was_never_measured_in():
    with pytest.raises(ValueError, match=r"mxfp8 is not among the formats it was measured in \(fp8_block\)"):
        LTX25Model(model_path_hf="test/ltx2_5", skip_weight_loading=True, linear_dtype="mxfp8")


_TINY = LTX2TransformerConfig(
    num_attention_heads=1, cross_attention_dim=128, audio_num_attention_heads=2, audio_cross_attention_dim=128,
    num_layers=1,
)


def _tiny_dit(config, snapshot, device, comm_group=None, dtype=torch.bfloat16):
    """``build_transformer``'s DiT at one block of 128-wide streams, with random weights."""
    torch.manual_seed(0)
    dit = LTX2DiT(config.transformer, comm_group).to(dtype)
    with torch.no_grad():
        for param in dit.parameters():
            param.normal_(0, 0.05)
    return dit


def test_the_dit_node_quantizes_its_declared_linears_and_keeps_a_bf16_twin(monkeypatch):
    monkeypatch.setattr(weight_loader, "build_transformer", _tiny_dit)
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    model = LTX25Model(model_path_hf="unused", compile=False, accelerator_graph=False, linear_dtype="fp8_block",
                       linear_dtype_steps=1)
    model.set_config(LTX25Config(transformer=_TINY))
    model._snapshot = Path("unused")
    sub = model._create_submodule("dit", torch.device("cpu"))
    block, twin = sub.transformer.transformer_blocks[0], sub.bf16_transformer.transformer_blocks[0]
    assert isinstance(block.ff.up, QuantWeight) and isinstance(block.attn1.to_qkv, QuantWeight)
    assert type(block.attn1.to_gate_logits) is ColumnParallelLinear, "a gate logit stays bf16"
    assert not any(isinstance(m, QuantWeight) for m in sub.bf16_transformer.modules())
    assert twin.ff.up.weight.dtype == torch.bfloat16 and sub.step_dtypes == StepDtypes(("bf16", "fp8_block"))


class _Recording(nn.Module):
    """A stand-in DiT for the compile calls."""

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32


def test_both_transformers_run_compiled_under_the_schedules_recompile_limit(monkeypatch):
    import torch._dynamo.config as dynamo_config

    seen = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: lambda: seen.append(dynamo_config.recompile_limit))
    steps = StepDtypes(("bf16", "fp8_block"))
    node = LTXDenoiseSubmodule(
        _Recording(), LTX25Config(), loop_name=DENOISE_LOOP, compile_transformer=True,
        linears=AppliedLinears(("x",), steps, _Recording()),
    )
    with dynamo_config.patch(recompile_limit=8):  # restores by assignment, unlike monkeypatch
        for module in node.transformers:
            module.forward()
        assert dynamo_config.recompile_limit == 8, "the limit stayed raised for every other compiled frame"
    limit = step_schedule_recompile_limit(steps)
    assert seen == [limit, limit], "past the limit a frame runs uncompiled"
