"""CPU tests for `ShortConvAddress`, `address`, `store_tail` and handle-level `short_conv_address`."""

from __future__ import annotations

import pytest
import torch

from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.recurrent.short_conv import address, store_tail
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    ArrayStep,
    Entry,
    ShortConv,
    TensorType,
    Value,
    short_conv_address,
    short_conv_store_tail,
)
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs, state_steps


def test_address_decode_and_verify_padding_and_slots():
    pos = torch.tensor([5, 6, 10, 11, 0, 0], dtype=torch.long)
    slots = torch.tensor([3, 1, 0], dtype=torch.int32)
    addr = address(pos, slots, sink=0, ring=16, kernel=4, span=2)
    assert addr.tail is None
    assert addr.seq_idx.tolist() == [0, 0, 1, 1, 2, 2]
    assert addr.query_start.tolist() == [0, 0, 2, 2, 4, 4]
    assert addr.block_table.squeeze(1).tolist() == [3, 1, 0]
    assert addr.padding.tolist() == [False, False, False, False, True, True]
    assert addr.slot_mapping.tolist() == [3 * 16 + 5, 3 * 16 + 6, 1 * 16 + 10, 1 * 16 + 11, -1, -1]


def test_address_prompt_padding_snapshots_and_store_tail():
    # Two real rows of lengths 2 and 5, one empty padding row, plus 2 bucket-padding tokens.
    pos = torch.tensor([0, 1, 10, 11, 12, 13, 14, 0, 0], dtype=torch.long)
    slots = torch.tensor([2, 4, 0], dtype=torch.int32)
    last = torch.tensor([1, 6, 6], dtype=torch.long)
    snapshots = torch.tensor([[1, 4, 5], [0, 0, 0]], dtype=torch.int32)
    addr = address(pos, slots, sink=0, ring=8, kernel=4, last=last, snapshots=snapshots)

    assert addr.padding.tolist() == [False] * 7 + [True, True]
    assert addr.slot_mapping[:7].tolist() == [p % 8 for p in pos[:7].tolist()]
    assert addr.slot_mapping[7:].tolist() == [-1, -1]
    assert addr.tail is not None
    # 3 rows + 2 snapshots, each (kernel - 1) = 3 entries
    assert addr.tail.shape == (3, 5 * 3)

    cache = torch.zeros((6, 2, 8, 6), dtype=torch.bfloat16)
    x = torch.arange(pos.shape[0] * 4, dtype=torch.bfloat16).view(pos.shape[0], 4)
    store_tail(cache, x=x, tail=addr.tail, offset=1, width=2)
    # Row 1 ended at token 6 (pos 14); tokens 4, 5, 6 (pos 12, 13, 14) land in slot 4 at entries 4, 5, 6.
    for tok, p in ((4, 12), (5, 13), (6, 14)):
        assert torch.equal(cache[4, :, p % 8, 1:3], x[tok].view(2, 2))
    # Snapshot at offset 4 into row 1 (cu[1] + 4 - 1 = 5): tokens 3, 4, 5 (pos 11, 12, 13) land in slot 5.
    for tok, p in ((3, 11), (4, 12), (5, 13)):
        assert torch.equal(cache[5, :, p % 8, 1:3], x[tok].view(2, 2))
    # Public wrapper delegates identically and is a no-op when tail is None.
    before = cache.clone()
    short_conv_store_tail(cache, x=x, tail=None, offset=1, width=2)
    assert torch.equal(cache, before)


def test_address_snapshot_early_offset_never_reads_prior_row():
    """A snapshot at offset < kernel - 1 on row > 0 clamps to cu[row], never leaking tokens from row - 1."""
    pos = torch.tensor([0, 1, 2, 10, 11, 12], dtype=torch.long)
    slots = torch.tensor([1, 2], dtype=torch.int32)
    last = torch.tensor([2, 5], dtype=torch.long)
    # Row 1 starts at token index 3 (cu[1] == 3); snapshot at offset=1 with kernel=4 (lags 0, 1, 2)
    snapshots = torch.tensor([[1, 1, 3]], dtype=torch.int32)
    addr = address(pos, slots, sink=0, ring=8, kernel=4, last=last, snapshots=snapshots)
    snap_tokens = addr.tail[0, -3:].tolist()
    assert all(tok >= 3 for tok in snap_tokens), snap_tokens


def test_short_conv_address_handle_checks():
    with pytest.raises(ValueError, match="exactly one of span or last"):
        address(torch.arange(2), torch.tensor([1], dtype=torch.int32), 0, 8, 4)

    array = Value(
        "sconv", nodes={"LLM"}, layers=frozenset({0}),
        entry=Entry({"conv": TensorType((2, 8, 4), dtype=torch.bfloat16)}),
        updates={"short": ShortConv(kernel=4)},
    )
    spec = next(s for s in build_specs([array]) if s.resource_key == "sconv")
    pool = RecurrentStatePool(torch.device("cpu"), spec.config, name="sconv")
    handle = build_handle(array, {"sconv": pool}, _resolve([array], StateSetup()))
    pool.ingest_request("r0")
    ctx = StepContext(request_ids=["r0"], graph_walk="decode", slot=0, capture=False)
    step = state_steps(SubmoduleStep(segments=[Segment("r0", "main", 1)], state={"sconv": ArrayStep()}),
                       {"sconv": handle}, graph_walk="decode")
    step.set_ctx(ctx)
    rstep = step.steps["sconv"]
    assert pool.admit(rstep, ctx).ok
    ctx.plan_results["sconv"] = pool.plan(rstep, ctx)
    handle.begin_step(step)
    addr = short_conv_address(handle, torch.tensor([3]), span=1)
    assert addr.tail is None and addr.padding.tolist() == [False]
    with pytest.raises(ValueError, match="exactly one of span or last"):
        short_conv_address(handle, torch.tensor([3]))
    handle.end_step(step)

    plain = Value(
        "plain", nodes={"LLM"}, layers=frozenset({0}),
        entry=Entry({"h": TensorType((4,), dtype=torch.bfloat16)}),
    )
    pspec = next(s for s in build_specs([plain]) if s.resource_key == "plain")
    ppool = RecurrentStatePool(torch.device("cpu"), pspec.config, name="plain")
    phandle = build_handle(plain, {"plain": ppool}, _resolve([plain], StateSetup()))
    ppool.ingest_request("r0")
    pctx = StepContext(request_ids=["r0"], graph_walk="decode", slot=0, capture=False)
    pstep = state_steps(SubmoduleStep(segments=[Segment("r0", "main", 1)], state={"plain": ArrayStep()}),
                        {"plain": phandle}, graph_walk="decode")
    pstep.set_ctx(pctx)
    prstep = pstep.steps["plain"]
    assert ppool.admit(prstep, pctx).ok
    pctx.plan_results["plain"] = ppool.plan(prstep, pctx)
    phandle.begin_step(pstep)
    with pytest.raises(ValueError, match="declares no ShortConv"):
        short_conv_address(phandle, torch.tensor([0]), span=1)
    phandle.end_step(pstep)
