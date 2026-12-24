"""Tensor-parallel linears holding a format (``fp8_block``) without a GPU.

Each rank swaps its column or row linear to the kind's twin, which quantizes the rank's own weight and runs the
format in ``_local``, so the parent's gather and all-reduce still run around it. A rank of a merged or QKV linear
holds one slice of each part, so a 128 x 128 block across two parts would round q rows with k rows: such a part is
refused. The oracle is a ``QuantLinear`` of the whole checkpoint weight, which on host tensors runs the format's
dequantized reference.
"""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.precision import NodePrecision, apply_loaded_precision
from mstar.model.components.block_scaled import NVFP4, Mxfp8Format
from mstar.model.components.distributed.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from mstar.model.components.fp8_formats import FP8_BLOCK, Fp8BlockFormat
from mstar.model.components.lora.capable import lora_capability, make_lora_capable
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


def _settings(linear_dtype="fp8_block", formats=frozenset({"fp8_block"})):
    declaration = QuantizableLinears(candidates=("proj",), keep_bf16=(), formats=frozenset(formats))
    return check_linear_kwargs(declaration, linear_dtype, None, None, "test")


def test_a_merged_part_that_isnt_whole_blocks_is_refused(monkeypatch):
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    root = _Root(MergedColumnParallelLinear(CommGroup.trivial(), K, [192, 64], dtype=DTYPE))
    with pytest.raises(ValueError, match=r"'proj': fp8_block scales 128 rows at a time, .* \[192, 64\] rows"):
        select_linears(root, _settings())

    def at_rank(rank, group):
        # whole blocks at TP 1, 192 and 64 rows a rank at TP 2
        linear = MergedColumnParallelLinear(group, K, [384, 128], dtype=DTYPE)
        return select_linears(_Root(linear), _settings())

    with pytest.raises(ValueError, match=r"\[192, 64\] rows"):
        run_ranks(2, at_rank)


def test_a_format_that_scales_along_k_alone_takes_parts_of_any_whole_width(monkeypatch):
    monkeypatch.setattr(Mxfp8Format, "unavailable_reason", lambda self, device: None)
    # 16-row multiples overall, and neither part is one
    root = _Root(MergedColumnParallelLinear(CommGroup.trivial(), K, [8, 24], dtype=DTYPE))
    assert select_linears(root, _settings("mxfp8", {"mxfp8"})).names == ("proj",)


def test_the_gated_qkvs_gate_is_a_part_of_its_own(monkeypatch):
    """Its q region holds q and the gate, so q's 64 rows and the gate's would share a block."""
    from mstar.model.muse.components.text import GatedQKVParallelLinear

    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    proj = GatedQKVParallelLinear(CommGroup.trivial(), K, 64, total_num_heads=1, total_num_kv_heads=2).to(DTYPE)
    with pytest.raises(ValueError, match=r"\[64, 64, 128, 128\] rows"):
        select_linears(_Root(proj), _settings())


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


class _StubDelta:
    """``y + x @ a.T @ b.T``, a bound ``LoraLayerDelta``'s arithmetic without the pool."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor):
        self.a, self.b = a, b

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return y + (x @ self.a.T) @ self.b.T


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("kind", ["column", "row"])
def test_a_delta_bound_to_a_quantized_tp_linear_adds_to_the_whole_output_once(kind, tp):
    """Column ranks add the delta's rows before the gather, and row ranks their partial before the all-reduce."""
    g = torch.Generator().manual_seed(2)
    in_features, out_features = (512, K) if _rows(kind) else (K, 512)
    a = (torch.randn(4, in_features, generator=g) * 0.05).to(DTYPE)
    b = (torch.randn(out_features, 4, generator=g) * 0.05).to(DTYPE)
    x = _x(kind)
    want = _whole(kind) + (x @ a.T) @ b.T

    def at_rank(rank, group):
        proj = make_lora_capable(_quantized(kind, group).proj)
        if _rows(kind):
            proj.lora_delta = _StubDelta(a.chunk(tp, dim=1)[rank], b)
        else:
            proj.lora_delta = _StubDelta(a, b.chunk(tp, dim=0)[rank])
        return proj(_rank_input(kind, rank, tp))

    for out in run_ranks(tp, at_rank):
        torch.testing.assert_close(out, want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("kind", ["column", "row"])
def test_every_tensor_of_a_twin_refuses_a_reload_before_and_after_a_move(kind, moved):
    """A bf16 loader would copy rows into the e4m3 buffer and leave its scales stale, and after a move the parent
    attaches its loaders again."""
    root = _quantized(kind, CommGroup.trivial())
    if moved:
        # every tensor reallocated, as a move to another device does
        root = root.to_empty(device="cpu")
    for tensor in (root.proj.weight, root.proj.weight_scale_inv, root.proj.bias):
        with pytest.raises(ValueError, match="quantized at load, and loads no checkpoint tensor"):
            tensor.weight_loader(tensor, torch.zeros(tensor.shape))


def test_the_node_policy_leaves_a_twins_scales_fp32():
    root = apply_loaded_precision(_quantized("row", CommGroup.trivial()), NodePrecision(torch.bfloat16))
    assert root.proj.weight_scale_inv.dtype is torch.float32 and root.proj.bias.dtype is torch.bfloat16


def test_a_step_schedules_bf16_copy_shares_the_ranks_group(monkeypatch):
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    declaration = QuantizableLinears(candidates=("proj",), keep_bf16=(), formats=frozenset({"fp8_block"}))
    settings = check_linear_kwargs(declaration, "fp8_block", None, 1, "test")

    def at_rank(rank, group):
        # the group holds process groups, which can't be copied, wherever a module keeps it
        assert copy.deepcopy({"groups": [group]})["groups"][0] is group
        applied = quantize_at_load(_loaded("row", group), settings)
        return applied.bf16_twin.proj.comm_group is group and type(applied.bf16_twin.proj) is RowParallelLinear

    assert run_ranks(2, at_rank) == [True, True], "the bf16 twin needs the rank's own group for its all-reduce"


