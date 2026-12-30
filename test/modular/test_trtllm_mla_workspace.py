"""CPU tests for TRT-LLM sparse MLA workspace sizing, LSE reservation, and chunk-warning contracts."""
import logging

import pytest
import torch

from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.dsa import trtllm_mla
from mstar.utils.h2d import PinnedStager

CPU = torch.device("cpu")
WIDTH, SCALE = 6, 0.1


@pytest.fixture
def launches(monkeypatch):
    """Record row counts per kernel launch and tag output/LSE slices deterministically."""
    rows: list[int] = []

    def launch(query, latent, slots, lens, workspace, counters, sm_scale, out, lse=None):
        del latent, slots, lens, workspace, counters, sm_scale
        rows.append(len(query))
        out.copy_(query[..., :trtllm_mla.RANK])
        if lse is not None:
            lse.fill_(float(len(query)))

    monkeypatch.setattr(trtllm_mla, "_launch", launch)
    monkeypatch.setattr(trtllm_mla, "_counters", lambda rows, heads, device: torch.zeros(1))
    return rows


def _inputs(rows: int, heads: int):
    latent = torch.zeros(2, 32, trtllm_mla.RANK + trtllm_mla.ROPE, dtype=torch.bfloat16)
    q_nope = torch.zeros(rows, heads, trtllm_mla.RANK, dtype=torch.bfloat16)
    q_pe = torch.zeros(rows, heads, trtllm_mla.ROPE, dtype=torch.bfloat16)
    slots = torch.zeros(rows, WIDTH, dtype=torch.int32)
    return latent, q_nope, q_pe, slots


def test_lse_graph_plan_grows_workspace_past_eager_floor_before_seal(launches, caplog):
    """An LSE plan requiring more than `_EAGER_BYTES` (64 heads x 4,096 rows = 545 MiB) grows the workspace before
    `seal()` and runs both captured and eager LSE reads in a single launch after `seal()`."""
    heads, rows = 64, 4096
    pool = Workspace(torch.empty(22 << 20, dtype=torch.uint8, device=CPU), "dsa-lse")
    eager = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=heads, lse=True)
    assert pool.tensor.numel() == trtllm_mla._EAGER_BYTES == 128 << 20

    # A small bucket stays within the 128 MiB eager floor; the 4,096-row bucket must grow to 545 MiB.
    small = trtllm_mla.TrtllmGraphPlan(16, WIDTH, heads, SCALE, pool, PinnedStager(torch.int32), lse=True)
    assert pool.tensor.numel() == 128 << 20

    large = trtllm_mla.TrtllmGraphPlan(rows, WIDTH, heads, SCALE, pool, PinnedStager(torch.int32), lse=True)
    expected_bytes = trtllm_mla._GUARD_BYTES + trtllm_mla._PARTIAL_BYTES + rows * heads * trtllm_mla._LSE_BYTES
    assert expected_bytes == 545 << 20
    assert pool.tensor.numel() == expected_bytes
    pool.seal()

    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        for n, plan in ((16, small), (rows, large), (rows, None)):
            latent, q_nope, q_pe, slots = _inputs(n, heads)
            plan = plan or eager.plan([1] * n, WIDTH, *geometry)
            launches.clear()
            out, lse = plan.attend(q_nope, q_pe, latent, slots, return_lse=True)
            assert launches == [n]
            assert out.shape == (n, heads, trtllm_mla.RANK)
            assert lse.shape == (n, heads)
    assert not caplog.records


@pytest.mark.parametrize("heads", [8, 64])
def test_non_lse_plans_stay_at_compact_workspace(launches, caplog, heads):
    """Callers that never request LSE (such as GLM-5.2) keep the compact 34 MiB workspace instead of paying
    128-545 MiB."""
    rows = 4096
    pool = Workspace(torch.empty(22 << 20, dtype=torch.uint8, device=CPU), "dsa-plain")
    eager = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=heads)
    assert pool.tensor.numel() == 34 << 20

    graph = trtllm_mla.TrtllmGraphPlan(rows, WIDTH, heads, SCALE, pool, PinnedStager(torch.int32))
    assert pool.tensor.numel() == 34 << 20
    pool.seal()

    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    latent, q_nope, q_pe, slots = _inputs(rows, heads)
    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        for plan in (graph, eager.plan([1] * rows, WIDTH, *geometry)):
            launches.clear()
            out = plan.attend(q_nope, q_pe, latent, slots)
            assert launches == [rows]
            assert out.shape == (rows, heads, trtllm_mla.RANK)
    assert not caplog.records


def test_chunked_lse_after_seal_logs_warning_once(launches, caplog):
    """When a sealed workspace cannot fit all rows' LSE in one launch, chunking succeeds and logs WARNING once."""
    heads = 64
    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)

    # 1. A graph plan created after seal() on a 34 MiB workspace holds 8 rows of LSE at 64 heads.
    graph_pool = Workspace(torch.empty(34 << 20, dtype=torch.uint8, device=CPU), "dsa-graph")
    graph_pool.seal()
    graph = trtllm_mla.TrtllmGraphPlan(32, WIDTH, heads, SCALE, graph_pool, PinnedStager(torch.int32), lse=True)
    latent, q_nope, q_pe, slots = _inputs(32, heads)

    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        launches.clear()
        graph.attend(q_nope, q_pe, latent, slots, return_lse=False)
        assert launches == [32]
        assert not caplog.records

        for _ in range(2):
            launches.clear()
            _, lse = graph.attend(q_nope, q_pe, latent, slots, return_lse=True)
            assert launches == [8, 8, 8, 8]
            assert torch.equal(lse, torch.full((32, heads), 8.0))
    assert len(caplog.records) == 1
    assert "dsa-graph" in caplog.records[0].message
    assert "sealed" in caplog.records[0].message
    assert "8 of 32" in caplog.records[0].message
    assert "4 launches" in caplog.records[0].message

    # 2. Repeated eager plans exceeding a sealed 128 MiB floor (760 rows at 64 heads) also warn only once.
    caplog.clear()
    eager_pool = Workspace(torch.empty(22 << 20, dtype=torch.uint8, device=CPU), "dsa-eager")
    eager = trtllm_mla.TrtllmEagerPlans(eager_pool, PinnedStager(torch.int32), heads=heads, lse=True)
    assert eager_pool.tensor.numel() == 128 << 20
    eager_pool.seal()
    latent, q_nope, q_pe, slots = _inputs(1000, heads)

    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        for _ in range(2):
            launches.clear()
            plan = eager.plan([1] * 1000, WIDTH, *geometry)
            _, lse = plan.attend(q_nope, q_pe, latent, slots, return_lse=True)
            assert launches == [760, 240]
            assert torch.equal(lse[:760], torch.full((760, heads), 760.0))
            assert torch.equal(lse[760:], torch.full((240, heads), 240.0))
    assert len(caplog.records) == 1
    assert "dsa-eager" in caplog.records[0].message
    assert "sealed" in caplog.records[0].message
    assert "760 of 1000" in caplog.records[0].message
    assert "2 launches" in caplog.records[0].message
