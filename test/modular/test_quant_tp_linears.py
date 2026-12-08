"""Tensor-parallel linears holding a format (``fp8_block``) without a GPU.

Each rank swaps its column or row linear to the kind's twin, which quantizes the rank's own weight and runs the
format in ``_local``, so the parent's gather and all-reduce still run around it. A rank of a merged or QKV linear
holds one slice of each part, so a 128 x 128 block across two parts would round q rows with k rows: such a part is
refused. The oracle is a ``QuantLinear`` of the whole checkpoint weight, which on host tensors runs the format's
dequantized reference.
"""
from __future__ import annotations

import copy
import gc
import weakref

import pytest
import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.precision import NodePrecision, apply_loaded_precision
from mstar.model.components import quant_linear
from mstar.model.components.block_scaled import NVFP4
from mstar.model.components.distributed.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from mstar.model.components.fp8_formats import FP8_BLOCK, Fp8BlockFormat
from mstar.model.components.lora.capable import lora_capability
from mstar.model.components.quant_linear import (
    LinearSelection,
    QuantCapability,
    QuantizableLinears,
    QuantLinear,
    check_linear_kwargs,
    quant_capability,
    quantize_at_load,
    quantize_linears,
    select_linears,
)
from mstar.testing_utils.comm import run_ranks

K = 256
DTYPE = torch.bfloat16
# name -> (build at a rank, the checkpoint's tensors as (shard id, rows))
KINDS = {
    "column": (lambda g: ColumnParallelLinear(g, K, 512, bias=True, gather_output=True, dtype=DTYPE), [(None, 512)]),
    "merged": (lambda g: MergedColumnParallelLinear(g, K, [256, 512], bias=True, gather_output=True, dtype=DTYPE),
               [(0, 256), (1, 512)]),
    "qkv": (lambda g: QKVParallelLinear(g, K, 128, total_num_heads=4, total_num_kv_heads=2, bias=True, dtype=DTYPE),
            [("q", 512), ("k", 256), ("v", 256)]),
    "row": (lambda g: RowParallelLinear(g, 512, K, bias=True, dtype=DTYPE), [(None, K)]),
    "row_split": (lambda g: RowParallelLinear(g, 512, K, bias=True, input_is_parallel=False, dtype=DTYPE),
                  [(None, K)]),
}


def _rows(kind: str) -> bool:
    return kind.startswith("row")


def _checkpoint(kind: str) -> dict:
    g = torch.Generator().manual_seed(0)
    in_features = 512 if _rows(kind) else K
    return {shard: (torch.randn(rows, in_features, generator=g).to(torch.bfloat16) * 0.05,
                    torch.randn(rows, generator=g).to(torch.bfloat16))
            for shard, rows in KINDS[kind][1]}


class _Root(nn.Module):
    def __init__(self, linear: nn.Module):
        super().__init__()
        self.proj = linear


def _loaded(kind: str, group: CommGroup) -> _Root:
    root = _Root(KINDS[kind][0](group))
    for shard, (weight, bias) in _checkpoint(kind).items():
        for param, loaded in ((root.proj.weight, weight), (root.proj.bias, bias)):
            param.weight_loader(param, loaded, *(() if shard is None else (shard,)))
    return root


def _quantized(kind: str, group: CommGroup, fmt=FP8_BLOCK) -> _Root:
    root = _loaded(kind, group)
    quantize_linears(root, LinearSelection(fmt, ("proj",), (None,)))
    return root


def _x(kind: str) -> torch.Tensor:
    return torch.randn(5, 512 if _rows(kind) else K, generator=torch.Generator().manual_seed(1)).to(DTYPE)


def _rank_input(kind: str, rank: int, world: int) -> torch.Tensor:
    x = _x(kind)
    return x.chunk(world, dim=-1)[rank] if kind == "row" else x


def _whole(kind: str) -> torch.Tensor:
    """The checkpoint's layer as one ``QuantLinear``, run on the whole input."""
    weights, biases = zip(*_checkpoint(kind).values(), strict=True)
    return QuantLinear(torch.cat(weights), torch.cat(biases), FP8_BLOCK)(_x(kind))


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("kind", ["column", "merged", "row", "row_split"])
def test_a_tp_forward_in_the_format_matches_the_whole_layers_with_the_bias_added_once(kind, tp):
    want = _whole(kind)
    for out in run_ranks(tp, lambda rank, group: _quantized(kind, group).proj(_rank_input(kind, rank, tp))):
        if _rows(kind):
            # the ranks' partial products sum in another order than one GEMM's
            torch.testing.assert_close(out, want, atol=2e-2, rtol=2e-2)
        else:
            _assert_columns(out, want, kind, tp)


def _assert_columns(out: torch.Tensor, want: torch.Tensor, kind: str, tp: int) -> None:
    if kind == "merged":
        # gathered rank by rank, so the parts interleave: [part0_r0 part1_r0 part0_r1 part1_r1]
        sizes = [rows // tp for _, rows in KINDS[kind][1]]
        ranks = out.split(sum(sizes), dim=-1)
        out = torch.cat([torch.cat([r.split(sizes, dim=-1)[p] for r in ranks], dim=-1) for p in range(len(sizes))],
                        dim=-1)
    torch.testing.assert_close(out, want, atol=0, rtol=0)


def _settings(linear_dtype="fp8_block"):
    declaration = QuantizableLinears(candidates=("proj",), keep_bf16=(), formats=frozenset({"fp8_block"}))
    return check_linear_kwargs(declaration, linear_dtype, None, None, "test")


def test_a_merged_part_that_isnt_whole_blocks_is_refused(monkeypatch):
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    root = _Root(MergedColumnParallelLinear(CommGroup.trivial(), K, [192, 64], dtype=DTYPE))
    with pytest.raises(ValueError, match=r"'proj': fp8_block needs N a multiple of 128 .* this linear is 192 x 256"):
        select_linears(root, _settings())

    def at_rank(rank, group):
        # whole blocks at TP 1, 128 and 64 rows a rank at TP 2
        linear = MergedColumnParallelLinear(group, K, [256, 128], dtype=DTYPE)
        return select_linears(_Root(linear), _settings())

    with pytest.raises(ValueError, match=r"this linear is 64 x 256"):
        run_ranks(2, at_rank)


class _OwnLocal(ColumnParallelLinear):
    def _local(self, input_):
        return super()._local(input_) * 2


class _OwnForward(RowParallelLinear):
    def forward(self, input_):
        return super().forward(input_)


def test_kinds_whose_rank_gemm_a_twin_would_skip_say_why():
    group = CommGroup.trivial()
    assert quant_capability(ColumnParallelLinear(group, 8, 8)) == QuantCapability(True)
    assert quant_capability(QKVParallelLinear(group, 8, 4, 2)) == QuantCapability(True)
    assert "has a _local of its own" in quant_capability(_OwnLocal(group, 8, 8)).reason
    assert "has a forward of its own" in quant_capability(_OwnForward(group, 8, 8)).reason
    head = ColumnParallelLinear(group, 8, 32, output_start=4)
    assert "output window" in quant_capability(head).reason
    # rank 1 of this head computes all of its rows, and still has to refuse as rank 0 does
    windows = run_ranks(2, lambda rank, g: quant_capability(ColumnParallelLinear(g, 8, 32, output_start=4)).capable)
    assert windows == [False, False], "the ranks would hold different formats"


def test_a_quantized_tp_linear_binds_lora_over_its_rank_gemm():
    # NVFP4 packs two values a byte, so the stored weight's shape isn't the linear's
    proj = _quantized("qkv", CommGroup.trivial(), NVFP4).proj
    assert quant_capability(proj).reason == "already nvfp4" and proj.weight.shape == (1024, K // 2)
    assert proj.lora_local_shape() == (K, 1024), "the delta is over the rank's widths, not the packed weight"
    capable = lora_capability(proj).capable
    assert capable.forward is ColumnParallelLinear.lora_twin.forward and capable._local is type(proj)._local, (
        "a bound delta would skip the format or the parent's gather"
    )


@pytest.mark.parametrize("kind", ["column", "row"])
def test_a_twin_moved_by_to_refuses_a_reload(kind):
    """After a move the parent attaches its loader again, and a bf16 loader would copy rows into the e4m3 buffer
    and leave its scales stale."""
    root = _quantized(kind, CommGroup.trivial()).to("cpu")
    with pytest.raises(ValueError, match="quantized at load, and loads no checkpoint tensor"):
        root.proj.weight.weight_loader(root.proj.weight, torch.zeros(root.proj.weight.shape))


def test_the_node_policy_leaves_a_twins_scales_fp32():
    root = apply_loaded_precision(_quantized("row", CommGroup.trivial()), NodePrecision(torch.bfloat16))
    assert root.proj.weight_scale_inv.dtype is torch.float32 and root.proj.bias.dtype is torch.bfloat16


def test_a_step_schedules_bf16_copy_shares_the_ranks_group_without_being_told_it(monkeypatch):
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    declaration = QuantizableLinears(candidates=("proj",), keep_bf16=(), formats=frozenset({"fp8_block"}))
    settings = check_linear_kwargs(declaration, "fp8_block", None, 1, "test")

    def at_rank(rank, group):
        root = _loaded("row", group)
        with pytest.raises(TypeError):
            copy.deepcopy(root)  # the group's barrier holds a lock
        applied = quantize_at_load(root, settings)
        return applied.bf16_twin.proj.comm_group is group and type(applied.bf16_twin.proj) is RowParallelLinear

    assert run_ranks(2, at_rank) == [True, True], "the bf16 twin needs the rank's own group for its all-reduce"


def test_under_a_step_schedule_each_bf16_weight_goes_as_its_linear_is_quantized(monkeypatch):
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    settings = check_linear_kwargs(
        QuantizableLinears(candidates=("proj",), keep_bf16=(), formats=frozenset({"fp8_block"})), "fp8_block", None, 1,
        "test",
    )
    root = _loaded("row", CommGroup.trivial())
    weight = weakref.ref(root.proj.weight)
    alive = []
    real = quant_linear.quantize_linears

    def quantize_then_look(module, selection):
        names = real(module, selection)
        gc.collect()
        alive.append(weight() is not None)
        return names

    monkeypatch.setattr(quant_linear, "quantize_linears", quantize_then_look)
    quantize_at_load(root, settings)
    assert alive == [False], "the copy's memo kept the bf16 weight, so the load holds both copies and every original"
