"""CPU tests for TRT-LLM sparse MLA workspace sizing, LSE reservation, preflight, and plan contracts."""
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mstar.distributed.agreement import GpuFaultError, PeerRaisedError, raises_together
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.dsa import trtllm_mla
from mstar.utils.fp8_block import FP8_DTYPE
from mstar.utils.h2d import PinnedStager

CPU = torch.device("cpu")
WIDTH, SCALE = 6, 0.1


class _FakeTwoRankGroup:
    """In-process two-rank collective implementing ``agree(votes) -> list[int]`` with strict length checks."""

    def __init__(self) -> None:
        self._barrier = threading.Barrier(2)
        self._votes: list[list[int] | None] = [None, None]
        self.calls = [0, 0]

    def rank_group(self, rank: int):
        group = self

        class _Rank:
            def agree(self, votes: list[int]) -> list[int]:
                group.calls[rank] += 1
                group._votes[rank] = list(votes)
                group._barrier.wait(timeout=5.0)
                a, b = group._votes
                assert a is not None and b is not None
                if len(a) != len(b):
                    raise AssertionError(f"agree length mismatch: rank0={len(a)} rank1={len(b)}")
                out = [min(x, y) for x, y in zip(a, b, strict=True)]
                group._barrier.wait(timeout=5.0)
                return out

        return _Rank()


def _run_two_ranks(fn0, fn1):
    results: list[tuple[str, object]] = [("empty", None), ("empty", None)]

    def run(idx, fn):
        try:
            results[idx] = ("ok", fn())
        except BaseException as exc:  # noqa: BLE001
            results[idx] = ("err", exc)

    t0 = threading.Thread(target=run, args=(0, fn0))
    t1 = threading.Thread(target=run, args=(1, fn1))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not t0.is_alive() and not t1.is_alive(), "two-rank agreement deadlocked"
    return results[0], results[1]


@pytest.fixture
def launches(monkeypatch):
    """Record row counts and verify exact slice forwarding per kernel launch."""
    records: list[dict] = []

    def launch(query, latent, slots, lens, workspace, counters, sm_scale, out, lse=None):
        del latent, workspace, counters, sm_scale
        assert slots.shape[0] == len(query)
        assert lens.shape == (len(query),)
        records.append({
            "rows": len(query),
            "slots_first": slots[:, 0].tolist(),
            "lens": lens.tolist(),
            "has_lse": lse is not None,
        })
        out.copy_(query[..., :trtllm_mla.RANK])
        if lse is not None:
            lse.fill_(float(len(query)))

    monkeypatch.setattr(trtllm_mla, "_launch", launch)
    monkeypatch.setattr(trtllm_mla, "_counters", lambda rows, heads, device: torch.zeros(1))
    return records


def _inputs(rows: int, heads: int, width: int = WIDTH):
    latent = torch.zeros(2, 32, trtllm_mla.RANK + trtllm_mla.ROPE, dtype=torch.bfloat16)
    q_nope = torch.zeros(rows, heads, trtllm_mla.RANK, dtype=torch.bfloat16)
    q_pe = torch.zeros(rows, heads, trtllm_mla.ROPE, dtype=torch.bfloat16)
    slots = torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, width).contiguous()
    return latent, q_nope, q_pe, slots


def test_lse_graph_plan_grows_workspace_past_eager_floor_before_seal(launches, caplog):
    """An LSE plan requiring more than `_EAGER_BYTES` (64 heads x 4,096 rows = 561 MiB) grows the workspace before
    `seal()` and runs both captured and eager LSE reads in a single launch after `seal()`."""
    heads, rows = 64, 4096
    pool = Workspace(torch.empty(22 << 20, dtype=torch.uint8, device=CPU), "dsa-lse")
    eager = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=heads, lse=True)
    assert pool.tensor.numel() == trtllm_mla._EAGER_BYTES == 128 << 20
    assert eager._counters is not None

    # A small bucket stays within the 128 MiB eager floor; the 4,096-row bucket must grow to 561 MiB.
    small = trtllm_mla.TrtllmGraphPlan(16, WIDTH, heads, SCALE, pool, PinnedStager(torch.int32), lse=True)
    assert pool.tensor.numel() == 128 << 20

    large = trtllm_mla.TrtllmGraphPlan(rows, WIDTH, heads, SCALE, pool, PinnedStager(torch.int32), lse=True)
    expected_bytes = trtllm_mla._GUARD_BYTES + trtllm_mla._PARTIAL_BYTES + rows * heads * trtllm_mla._LSE_BYTES
    assert expected_bytes == 561 << 20
    assert pool.tensor.numel() == expected_bytes
    pool.seal()

    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        for n, plan in ((16, small), (rows, large), (rows, None)):
            latent, q_nope, q_pe, slots = _inputs(n, heads)
            plan = plan or eager.plan([1] * n, WIDTH, *geometry)
            launches.clear()
            out, lse = plan.attend(q_nope, q_pe, latent, slots, return_lse=True)
            assert [r["rows"] for r in launches] == [n]
            assert out.shape == (n, heads, trtllm_mla.RANK)
            assert lse.shape == (n, heads)
    assert not caplog.records


@pytest.mark.parametrize("heads", [8, 64])
def test_non_lse_plans_stay_at_compact_workspace(launches, caplog, heads):
    """Callers that never request LSE keep the compact 50 MiB workspace (48 MiB split-KV partials + 1 MiB guard +
    one row's LSE scratch) instead of paying 128-561 MiB."""
    rows = 4096
    pool = Workspace(torch.empty(22 << 20, dtype=torch.uint8, device=CPU), "dsa-plain")
    eager = trtllm_mla.TrtllmEagerPlans(pool, PinnedStager(torch.int32), heads=heads)
    assert pool.tensor.numel() == 50 << 20

    graph = trtllm_mla.TrtllmGraphPlan(rows, WIDTH, heads, SCALE, pool, PinnedStager(torch.int32))
    assert pool.tensor.numel() == 50 << 20
    pool.seal()

    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    latent, q_nope, q_pe, slots = _inputs(rows, heads)
    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        for plan in (graph, eager.plan([1] * rows, WIDTH, *geometry)):
            launches.clear()
            out = plan.attend(q_nope, q_pe, latent, slots)
            assert [r["rows"] for r in launches] == [rows]
            assert out.shape == (rows, heads, trtllm_mla.RANK)
    assert not caplog.records


def test_chunked_lse_after_seal_logs_warning_once_and_slices_exact_chunks(launches, caplog):
    """When a sealed workspace cannot fit all rows' LSE in one launch, chunking forwards exact slices and warns once."""
    heads = 64
    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)

    # 1. A graph plan created after seal() on a 50 MiB workspace holds 8 rows of LSE at 64 heads (1 MiB / 128 KiB).
    graph_pool = Workspace(torch.empty(50 << 20, dtype=torch.uint8, device=CPU), "dsa-graph")
    graph_pool.seal()
    graph = trtllm_mla.TrtllmGraphPlan(32, WIDTH, heads, SCALE, graph_pool, PinnedStager(torch.int32), lse=True)
    graph.plan([i % WIDTH + 1 for i in range(32)], *geometry)
    latent, q_nope, q_pe, slots = _inputs(32, heads)

    with caplog.at_level(logging.WARNING, logger=trtllm_mla.__name__):
        launches.clear()
        graph.attend(q_nope, q_pe, latent, slots, return_lse=False)
        assert [r["rows"] for r in launches] == [32]
        assert not caplog.records

        for _ in range(2):
            launches.clear()
            _, lse = graph.attend(q_nope, q_pe, latent, slots, return_lse=True)
            assert [r["rows"] for r in launches] == [8, 8, 8, 8]
            assert [r["slots_first"] for r in launches] == [
                list(range(0, 8)), list(range(8, 16)), list(range(16, 24)), list(range(24, 32)),
            ]
            assert [r["lens"] for r in launches] == [
                [i % WIDTH + 1 for i in range(s, s + 8)] for s in (0, 8, 16, 24)
            ]
            assert torch.equal(lse, torch.full((32, heads), 8.0))
    assert len(caplog.records) == 1
    assert "dsa-graph" in caplog.records[0].message
    assert "sealed" in caplog.records[0].message
    assert "8 of 32" in caplog.records[0].message
    assert "4 launches" in caplog.records[0].message

    # 2. Repeated eager plans exceeding a sealed 128 MiB floor (632 rows at 64 heads) also warn only once.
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
            assert [r["rows"] for r in launches] == [632, 368]
            assert launches[0]["slots_first"] == list(range(632))
            assert launches[1]["slots_first"] == list(range(632, 1000))
            assert torch.equal(lse[:632], torch.full((632, heads), 632.0))
            assert torch.equal(lse[632:], torch.full((368, heads), 368.0))
    assert len(caplog.records) == 1
    assert "dsa-eager" in caplog.records[0].message
    assert "sealed" in caplog.records[0].message
    assert "632 of 1000" in caplog.records[0].message
    assert "2 launches" in caplog.records[0].message


def test_geometry_validation_and_eager_head_check(launches):
    heads = 16
    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    pool = Workspace(torch.empty(50 << 20, dtype=torch.uint8, device=CPU), "dsa-geom")
    stager = PinnedStager(torch.int32)
    eager = trtllm_mla.TrtllmEagerPlans(pool, stager, heads=heads)

    with pytest.raises(ValueError, match="heads=16"):
        eager.plan([1, 1], WIDTH, heads=32, kv_lora_rank=trtllm_mla.RANK, kpe=trtllm_mla.ROPE, sm_scale=SCALE)

    plan = eager.plan([1, 2], WIDTH, *geometry)
    latent, q_nope, q_pe, slots = _inputs(2, heads)
    # Wrong head count in query
    with pytest.raises(ValueError, match="built for 16 heads"):
        plan.attend(torch.zeros(2, 8, trtllm_mla.RANK), torch.zeros(2, 8, trtllm_mla.ROPE), latent, slots)
    # Wrong slot width
    _, _, _, wide_slots = _inputs(2, heads, width=WIDTH + 2)
    with pytest.raises(ValueError, match=f"slots \\[2, {WIDTH}\\]"):
        plan.attend(q_nope, q_pe, latent, wide_slots)


def test_gather_clamps_lengths_and_packed_plan_uses_same_stager(launches):
    heads, rows = 8, 4
    geometry = (heads, trtllm_mla.RANK, trtllm_mla.ROPE, SCALE)
    pool = Workspace(torch.empty(50 << 20, dtype=torch.uint8, device=CPU), "dsa-packed")
    stager = PinnedStager(torch.int32)
    slot_buf = torch.full((rows * WIDTH,), -1, dtype=torch.int32)
    graph = trtllm_mla.TrtllmGraphPlan(rows, WIDTH, heads, SCALE, pool, stager, slots=slot_buf)

    # gather clamps <= 0 -> 1 and > width -> width, maps empty rows' slot 0 (even positive stale or -1) to sink slot 0,
    # and masks empty rows' LSE to -inf so merge_mla_banks gives them zero weight.
    raw_slots = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    raw_slots[0, 0] = 99  # stale positive index on an empty row must also become sink slot 0
    raw_slots[1, :3] = torch.tensor([10, 11, 12], dtype=torch.int32)
    raw_slots[2, :] = torch.arange(WIDTH, dtype=torch.int32)
    graph.gather(torch.tensor([0, 3, WIDTH + 9, -5], dtype=torch.int32), raw_slots)
    assert graph._lens.tolist() == [1, 3, WIDTH, 1]
    assert graph._slots[:, 0].tolist() == [0, 10, 0, 0]
    latent, q_nope, q_pe, _ = _inputs(rows, heads)
    _, lse = graph.attend(q_nope, q_pe, latent, return_lse=True)
    assert torch.isneginf(lse[0]).all() and torch.isneginf(lse[3]).all()
    assert torch.isfinite(lse[1]).all() and torch.isfinite(lse[2]).all()

    # An owned-slots gathered plan given an explicit external slots override also sanitizes empty rows' slot 0.
    override_slots = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    override_slots[1, :3] = torch.tensor([20, 21, 22], dtype=torch.int32)
    override_slots[2, :] = torch.arange(1, WIDTH + 1, dtype=torch.int32)
    launches.clear()
    _, ov_lse = graph.attend(q_nope, q_pe, latent, slots=override_slots, return_lse=True)
    assert launches[0]["slots_first"] == [0, 20, 1, 0]
    assert override_slots[0, 0].item() == -1
    assert torch.isneginf(ov_lse[0]).all() and torch.isneginf(ov_lse[3]).all()

    # External slots passed to attend() on a gathered plan without owned slots also clamp without mutating caller.
    ext_graph = trtllm_mla.TrtllmGraphPlan(rows, WIDTH, heads, SCALE, pool, stager, slots=None)
    ext_graph.gather(torch.tensor([0, 2, 1, -1], dtype=torch.int32))
    ext_slots = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    ext_slots[1, :2] = torch.tensor([4, 5], dtype=torch.int32)
    ext_slots[2, 0] = 7
    launches.clear()
    _, ext_lse = ext_graph.attend(q_nope, q_pe, latent, slots=ext_slots, return_lse=True)
    assert launches[0]["slots_first"] == [0, 4, 7, 0]
    assert ext_slots[0, 0].item() == -1  # caller buffer was not mutated
    assert torch.isneginf(ext_lse[0]).all() and torch.isneginf(ext_lse[3]).all()

    # plan with packed array (-1 padded past lens) stages both lens and slots through the same stager cleanly
    packed = np.full((rows, WIDTH), -1, dtype=np.int32)
    for r, length in enumerate((1, 2, WIDTH, 3)):
        packed[r, :length] = np.arange(length, dtype=np.int32)
    graph.plan([1, 2, WIDTH + 4, 3], *geometry, packed=packed)
    assert graph._lens.tolist() == [1, 2, WIDTH, 3]
    assert torch.equal(graph._slots, torch.from_numpy(packed))

    # Eager plan also stages packed slots cleanly
    eager = trtllm_mla.TrtllmEagerPlans(pool, stager, heads=heads)
    eplan = eager.plan([2, 1], WIDTH, *geometry, packed=packed[:2])
    assert eplan._lens.tolist() == [2, 1]
    assert torch.equal(eplan._slots, torch.from_numpy(packed[:2]))

    # _checked rejects non-positive lengths
    with pytest.raises(ValueError, match="answers with NaN"):
        trtllm_mla._checked([1, 0], WIDTH)


def test_partial_bytes_scales_with_device_sm_count(monkeypatch):
    """On GPUs whose SM count exceeds the 48 MiB floor (190 SMs), `_partial_bytes` scales with SM count."""
    import sys
    import types

    fake_utils = types.ModuleType("flashinfer.utils")
    fake_utils.get_device_sm_count = lambda dev: 240
    fake_pkg = types.ModuleType("flashinfer")
    fake_pkg.utils = fake_utils
    monkeypatch.setitem(sys.modules, "flashinfer", fake_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.utils", fake_utils)
    want = 240 * 256 * (2 * 4 + 2 * trtllm_mla.RANK)
    assert want > trtllm_mla._PARTIAL_BYTES
    assert trtllm_mla._partial_bytes(SimpleNamespace(type="cuda")) == want
    assert trtllm_mla._partial_bytes(CPU) == trtllm_mla._PARTIAL_BYTES


def test_preflight_effective_capacity_lse_oom_and_gpu_fault_voting(monkeypatch):
    trtllm_mla._load_error.cache_clear()
    monkeypatch.setattr(trtllm_mla, "_counters", lambda rows, heads, device: torch.zeros(1))
    monkeypatch.setattr(trtllm_mla, "device_fault", lambda device: None)
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *a, **kw: None)

    seen: list[tuple[int, int, bool, int]] = []

    def fake_launch(query, latent, slots, lens, workspace, counters, sm_scale, out, lse=None):
        seen.append((len(query), latent.shape[0] * latent.shape[1], lse is not None, workspace.numel()))

    monkeypatch.setattr(trtllm_mla, "_launch", fake_launch)

    small_pool = SimpleNamespace(
        num_qo_heads=32, kv_lora_rank=512, qk_rope_head_dim=64, tokens_per_page=32, max_num_pages=4,
    )
    large_pool = SimpleNamespace(
        num_qo_heads=32, kv_lora_rank=512, qk_rope_head_dim=64, tokens_per_page=32, max_num_pages=2048,
    )
    # 1. Small pool (128 entries) with lse=True probes current (128), intermediate power-of-2 growth thresholds
    #    (256, 512, 1024), and full width (2048) in BOTH non-LSE and LSE modes; large pool hits cache.
    assert trtllm_mla.usable(small_pool, CPU, width=2048, owner="dsa", lse=True) is True
    assert {(cap, has_lse) for _, cap, has_lse, _ in seen} == {
        (cap, has_lse) for cap in (128, 256, 512, 1024, 2048) for has_lse in (False, True)
    }
    seen.clear()
    assert trtllm_mla.usable(large_pool, CPU, width=2048, owner="dsa", lse=False) is True
    assert seen == []  # (2048, False) was already covered and cached by the preflight above

    # 2. Unsupported dtype in too_small returns a refusal string instead of KeyError.
    assert "float16" in (trtllm_mla.too_small(small_pool, torch.float16) or "")

    # 3. Transient OOM is NOT cached and votes -1 across ranks without deadlocking.
    trtllm_mla._load_error.cache_clear()
    attempts = [0]

    def oom_once(query, latent, slots, lens, workspace, counters, sm_scale, out, lse=None):
        attempts[0] += 1
        if attempts[0] == 1:
            raise torch.OutOfMemoryError("transient probe OOM")

    monkeypatch.setattr(trtllm_mla, "_launch", oom_once)
    with pytest.raises(torch.OutOfMemoryError):
        trtllm_mla.usable(small_pool, CPU, width=64, owner="dsa")
    # Second call succeeds because the OOM was not cached.
    assert trtllm_mla.usable(small_pool, CPU, width=64, owner="dsa") is True

    # 4. Standalone usable() (no raises_together) and usable() inside raises_together both fail all ranks on fault.
    def fault_on_rank0(*a, **kw):
        if threading.current_thread().name == "r0":
            raise GpuFaultError("boom")

    monkeypatch.setattr(trtllm_mla, "_load_error", fault_on_rank0)
    for wrap in (False, True):
        fake = _FakeTwoRankGroup()

        def call(rank: int, group_holder: _FakeTwoRankGroup = fake, use_wrap: bool = wrap):
            threading.current_thread().name = f"r{rank}"
            grp = group_holder.rank_group(rank)
            if use_wrap:
                with raises_together(grp):
                    return trtllm_mla.usable(small_pool, CPU, width=64, owner="dsa", group=grp)
            return trtllm_mla.usable(small_pool, CPU, width=64, owner="dsa", group=grp)

        r0, r1 = _run_two_ranks(lambda: call(0), lambda: call(1))
        assert r0[0] == "err" and isinstance(r0[1], GpuFaultError)
        assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
        assert fake.calls == [2, 2]  # 1 refusal vote + 1 load vote; no duplicate -1 vote inside raises_together

    # 5. keep_readable strips quant together on refusal.
    quant_pool = SimpleNamespace(
        num_qo_heads=32, kv_lora_rank=512, qk_rope_head_dim=64, tokens_per_page=32, max_num_pages=4,
        quant=SimpleNamespace(format=FP8_DTYPE),
    )
    monkeypatch.setattr(trtllm_mla, "refusal", lambda *a, **kw: "not sm100")
    # keep_readable checks device.type == "cuda", so stub device as cuda-like SimpleNamespace
    trtllm_mla.keep_readable(quant_pool, SimpleNamespace(type="cuda"), torch.bfloat16, "kv", None)
    assert quant_pool.quant is None
