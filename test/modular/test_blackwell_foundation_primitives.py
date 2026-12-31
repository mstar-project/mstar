"""CPU tests for Blackwell foundation primitives: agreement, low_row_gemm, mla_banks, MXFP8/e4m3, and PinnedStager."""
import threading

import pytest
import torch
from torch import nn

from mstar.distributed.agreement import (
    GpuFaultError,
    PeerRaisedError,
    agreed_all,
    node_refusal,
    raises_together,
)
from mstar.utils import low_row_gemm
from mstar.utils.fp8_block import (
    E8M0_DTYPE,
    FP8_DTYPE,
    Mxfp8QuantConfig,
    dequant_fp8_block_stream,
    dequantize_fp8_block_weight,
)
from mstar.utils.h2d import PinnedStager
from mstar.utils.mla_banks import merge_mla_banks
from mstar.utils.quant_fp8 import to_e4m3


class _FakeTwoRankGroup:
    """In-process N-rank collective enforcing matching vector lengths on every ``agree`` call."""

    def __init__(self, members: tuple[int, ...] = (0, 1)) -> None:
        self.members = members
        self._barrier = threading.Barrier(len(members))
        self._votes: list[list[int] | None] = [None] * len(members)
        self.calls = [0] * len(members)

    def rank_group(self, rank: int):
        group = self

        class _Rank:
            group_members = list(group.members)

            def agree(self, votes: list[int]) -> list[int]:
                group.calls[rank] += 1
                group._votes[rank] = list(votes)
                group._barrier.wait(timeout=5.0)
                all_votes = list(group._votes)
                assert all(v is not None for v in all_votes)
                lengths = {len(v) for v in all_votes}
                if len(lengths) != 1:
                    raise AssertionError(f"agree length mismatch across ranks: {[len(v) for v in all_votes]}")
                out = [min(col) for col in zip(*all_votes, strict=True)]
                group._barrier.wait(timeout=5.0)
                return out

        return _Rank()


def _run_ranks(*fns):
    results: list[tuple[str, object]] = [("empty", None) for _ in fns]

    def run(idx, fn):
        try:
            results[idx] = ("ok", fn())
        except BaseException as exc:  # noqa: BLE001
            results[idx] = ("err", exc)

    threads = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(fns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert all(not t.is_alive() for t in threads), "multi-rank test deadlocked"
    return tuple(results)


def _run_two_ranks(fn0, fn1):
    return _run_ranks(fn0, fn1)


def test_agreement_agreed_all_and_raises_together_no_length_mismatch():
    fake = _FakeTwoRankGroup()
    g0, g1 = fake.rank_group(0), fake.rank_group(1)

    # Normal vector agreement
    r0, r1 = _run_two_ranks(
        lambda: agreed_all(g0, [True, False, True]),
        lambda: agreed_all(g1, [True, True, False]),
    )
    assert r0 == ("ok", [True, False, False])
    assert r1 == ("ok", [True, False, False])

    # Rank 0 raises before agreed_all inside raises_together: rank 1 surfaces PeerRaisedError without length mismatch.
    fake2 = _FakeTwoRankGroup()
    g0, g1 = fake2.rank_group(0), fake2.rank_group(1)

    def rank0_fail():
        with raises_together(g0):
            raise RuntimeError("rank0 early failure")

    def rank1_vote():
        with raises_together(g1):
            return agreed_all(g1, [True, True, True, True])

    r0, r1 = _run_two_ranks(rank0_fail, rank1_vote)
    assert r0[0] == "err" and isinstance(r0[1], RuntimeError)
    assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
    assert fake2.calls == [1, 1]

    # Unequal vector lengths across ranks (including empty vs non-empty) raise ValueError on both without hanging.
    for v0, v1 in (([], [True, True]), ([True], [True, False])):
        fake_len = _FakeTwoRankGroup()
        r0, r1 = _run_two_ranks(
            lambda v=v0, g=fake_len.rank_group(0): agreed_all(g, v),
            lambda v=v1, g=fake_len.rank_group(1): agreed_all(g, v),
        )
        assert r0[0] == "err" and isinstance(r0[1], ValueError)
        assert r1[0] == "err" and isinstance(r1[1], ValueError)


def test_agreement_wrapper_alias_dedup_and_multiaxis_subgroup_propagation():
    from types import SimpleNamespace

    # 1. Single-axis TP: wrapper alias (`joint` wrapping `instance`) shares collective identity (0, 1) -> 1 vote total.
    tp = _FakeTwoRankGroup(members=(0, 1))
    inst = [tp.rank_group(0), tp.rank_group(1)]
    joints = [SimpleNamespace(instance=inst[r], agree=inst[r].agree) for r in (0, 1)]

    def single_axis(rank: int):
        def check():
            if rank == 0:
                raise GpuFaultError("boom")

        with raises_together(joints[rank]):
            return node_refusal(inst[rank], check)

    r0, r1 = _run_ranks(lambda: single_axis(0), lambda: single_axis(1))
    assert r0[0] == "err" and isinstance(r0[1], GpuFaultError)
    assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
    assert tp.calls == [1, 1]

    # 2. Multi-axis TPxCFG: tp0=(0,1), tp1=(2,3) inside joint=(0,1,2,3). Rank 0 faults in tp0 -> rank 1 raises
    #    PeerRaisedError marked for (0,1), BOTH ranks 0 & 1 cast -1 on joint (0,1,2,3), and ranks 2 & 3 exit cleanly.
    tp0 = _FakeTwoRankGroup(members=(0, 1))
    tp1 = _FakeTwoRankGroup(members=(2, 3))
    world = _FakeTwoRankGroup(members=(0, 1, 2, 3))
    tp_groups = [tp0.rank_group(0), tp0.rank_group(1), tp1.rank_group(0), tp1.rank_group(1)]
    world_groups = [world.rank_group(r) for r in range(4)]

    def multi_axis(rank: int):
        with raises_together(world_groups[rank]):
            node_refusal(
                tp_groups[rank],
                (lambda: (_ for _ in ()).throw(GpuFaultError("tp0 boom"))) if rank == 0 else (lambda: None),
            )

    res = _run_ranks(*(lambda r=r: multi_axis(r) for r in range(4)))
    assert res[0][0] == "err" and isinstance(res[0][1], GpuFaultError)
    assert all(res[r][0] == "err" and isinstance(res[r][1], PeerRaisedError) for r in (1, 2, 3))
    assert tp0.calls == [1, 1] and tp1.calls == [1, 1] and world.calls == [1, 1, 1, 1]


def test_agreement_retry_inside_except_wrapped_and_swallow_then_raise():
    # 1. Retry inside an except handler (both raises_together and standalone node_refusal OOM retry):
    #    must cast a fresh -1 vote on the second attempt instead of skipping due to __context__.
    for fail_second_on in (0, 1):
        fake = _FakeTwoRankGroup(members=(0, 1))
        g = [fake.rank_group(0), fake.rank_group(1)]

        def retry_raises_together(rank: int, second: int = fail_second_on, groups=g):
            try:
                with raises_together(groups[rank]):
                    if rank == 0:
                        raise RuntimeError("first failure")
            except (RuntimeError, PeerRaisedError):
                with raises_together(groups[rank]):
                    if rank == second:
                        raise ValueError("retry failure")  # noqa: B904 - intentionally test implicit __context__

        r0, r1 = _run_two_ranks(lambda: retry_raises_together(0), lambda: retry_raises_together(1))
        if fail_second_on == 0:
            assert r0[0] == "err" and isinstance(r0[1], ValueError)
            assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
        else:
            assert r0[0] == "err" and isinstance(r0[1], PeerRaisedError)
            assert r1[0] == "err" and isinstance(r1[1], ValueError)
        assert fake.calls == [2, 2]

    # 2. Standalone node_refusal OOM retry inside except handler casts a fresh vote even when reusing the same
    #    exception instance.
    fake_oom = _FakeTwoRankGroup(members=(0, 1))
    g_oom = [fake_oom.rank_group(0), fake_oom.rank_group(1)]
    shared_oom = torch.OutOfMemoryError("reused oom")

    def retry_oom(rank: int):
        def oom1():
            if rank == 0:
                raise shared_oom

        def oom2():
            if rank == 0:
                raise shared_oom

        try:
            node_refusal(g_oom[rank], oom1)
        except (torch.OutOfMemoryError, PeerRaisedError):
            node_refusal(g_oom[rank], oom2)

    r0, r1 = _run_two_ranks(lambda: retry_oom(0), lambda: retry_oom(1))
    assert r0[0] == "err" and r0[1] is shared_oom
    assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
    assert fake_oom.calls == [2, 2]

    # 3. Wrapping, swallowing-then-raising, AND swallowing-then-exiting-normally inside the SAME raises_together
    #    must never cast a second vote or enter the closing agreed(group, True) alone.
    for mode in ("explicit_wrap", "swallow_then_raise", "swallow_normal_exit"):
        fake_w = _FakeTwoRankGroup(members=(0, 1))
        g_w = [fake_w.rank_group(0), fake_w.rank_group(1)]

        def same_scope(rank: int, m: str = mode, groups=g_w):
            with raises_together(groups[rank]):
                try:
                    node_refusal(
                        groups[rank],
                        (lambda: (_ for _ in ()).throw(GpuFaultError("inner"))) if rank == 0 else (lambda: None),
                    )
                except (GpuFaultError, PeerRaisedError) as exc:
                    if m == "explicit_wrap":
                        raise RuntimeError("wrapped") from exc
                    if rank == 1:
                        pass  # swallow PeerRaisedError
                    else:
                        raise
                if m == "swallow_then_raise" and rank == 1:
                    raise RuntimeError("later unrelated error")

        r0, r1 = _run_two_ranks(lambda: same_scope(0), lambda: same_scope(1))
        assert r0[0] == "err" and r1[0] == "err"
        if mode == "swallow_normal_exit":
            assert isinstance(r1[1], PeerRaisedError)
        assert fake_w.calls == [1, 1]


@pytest.mark.parametrize("exc_type", [GpuFaultError, torch.OutOfMemoryError])
@pytest.mark.parametrize("wrap", [False, True])
def test_node_refusal_gpu_fault_and_oom_safe_standalone_and_in_raises_together(exc_type, wrap):
    fake = _FakeTwoRankGroup()
    g0, g1 = fake.rank_group(0), fake.rank_group(1)

    def rank0():
        def fail():
            raise exc_type("rank0 fault")

        if wrap:
            with raises_together(g0):
                return node_refusal(g0, fail)
        return node_refusal(g0, fail)

    def rank1():
        if wrap:
            with raises_together(g1):
                return node_refusal(g1, lambda: None)
        return node_refusal(g1, lambda: None)

    r0, r1 = _run_two_ranks(rank0, rank1)
    assert r0[0] == "err" and isinstance(r0[1], exc_type)
    assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
    assert fake.calls == [1, 1]


def test_low_row_gemm_take_agreement_and_gpu_fault_isolation(monkeypatch):
    class _Lin(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(16, 128, dtype=torch.bfloat16))
            self.takes_low_rows = False

    monkeypatch.setattr(low_row_gemm, "unavailable", lambda w: None)
    monkeypatch.setattr(low_row_gemm, "start", lambda w: None)

    # 1. Normal multi-module agreement inside raises_together
    fake = _FakeTwoRankGroup()
    m0 = [_Lin(), _Lin()]
    m1 = [_Lin(), _Lin()]
    monkeypatch.setattr(low_row_gemm, "device_fault", lambda d: None)

    def run_ok(mods, grp):
        with raises_together(grp):
            return low_row_gemm.take(mods, grp)

    r0, r1 = _run_two_ranks(lambda: run_ok(m0, fake.rank_group(0)), lambda: run_ok(m1, fake.rank_group(1)))
    assert r0 == ("ok", 2) and r1 == ("ok", 2)
    assert all(m.takes_low_rows for m in m0 + m1)

    # 2. Rank-local GPU fault raises GpuFaultError on faulting rank and PeerRaisedError on peer, no length mismatch.
    fake2 = _FakeTwoRankGroup()
    m0 = [_Lin(), _Lin(), _Lin()]
    m1 = [_Lin(), _Lin(), _Lin()]
    monkeypatch.setattr(
        low_row_gemm,
        "device_fault",
        lambda d: RuntimeError("cuda illegal access") if threading.current_thread().name == "r0" else None,
    )

    def run_fault(rank, mods, grp):
        threading.current_thread().name = f"r{rank}"
        with raises_together(grp):
            return low_row_gemm.take(mods, grp)

    r0, r1 = _run_two_ranks(
        lambda: run_fault(0, m0, fake2.rank_group(0)),
        lambda: run_fault(1, m1, fake2.rank_group(1)),
    )
    assert r0[0] == "err" and isinstance(r0[1], GpuFaultError)
    assert r1[0] == "err" and isinstance(r1[1], PeerRaisedError)
    assert fake2.calls == [1, 1]


def test_low_row_gemm_clones_unaligned_activation_before_mm_bf16(monkeypatch):
    """A contiguous view with a non-32-byte-aligned address is materialized via `.clone()` so mm_bf16 still runs."""
    import sys
    import types

    seen_ptrs: list[int] = []

    def fake_mm_bf16(x, w_t, *, backend, pdl):
        seen_ptrs.append(x.data_ptr())
        assert x.data_ptr() % low_row_gemm._ALIGN_BYTES == 0
        return torch.nn.functional.linear(x, w_t.T)

    fake_gemm = types.ModuleType("flashinfer.gemm")
    fake_gemm.mm_bf16 = fake_mm_bf16
    fake_pkg = types.ModuleType("flashinfer")
    fake_pkg.gemm = fake_gemm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", fake_gemm)

    # Create a 32-byte-aligned weight and a deliberately 2-byte-offset (unaligned) contiguous bf16 activation view.
    base_w = torch.randn(32, 128, dtype=torch.bfloat16)
    if base_w.data_ptr() % low_row_gemm._ALIGN_BYTES != 0:
        pytest.skip("CPU allocator did not return a 32-byte-aligned weight buffer")
    backing = torch.randn(1 + 2 * 128, dtype=torch.bfloat16)
    unaligned_x = backing[1:].view(2, 128)
    assert unaligned_x.is_contiguous() and unaligned_x.data_ptr() % low_row_gemm._ALIGN_BYTES != 0

    out = low_row_gemm._low_row_gemm(unaligned_x, base_w)
    assert seen_ptrs and seen_ptrs[0] != unaligned_x.data_ptr()
    assert torch.allclose(out, torch.nn.functional.linear(unaligned_x, base_w))


def test_merge_mla_banks_cpu_correctness_and_empty_banks():
    torch.manual_seed(0)
    o_a = torch.randn(4, 3, 16, dtype=torch.bfloat16)
    o_b = torch.randn(4, 3, 16, dtype=torch.bfloat16)
    lse_a = torch.randn(4, 3, dtype=torch.float32)
    lse_b = torch.randn(4, 3, dtype=torch.float32)

    got = merge_mla_banks(o_a, lse_a, o_b, lse_b)
    wa = torch.exp(lse_a)
    wb = torch.exp(lse_b)
    expected = ((wa[..., None] * o_a.float() + wb[..., None] * o_b.float()) / (wa + wb)[..., None]).to(torch.bfloat16)
    assert torch.allclose(got.float(), expected.float(), atol=1e-2, rtol=1e-2)

    # Empty bank (-inf or +inf) must ignore NaN/Inf garbage in its output tensor; both empty -> zeros.
    o_bad = torch.full_like(o_b, float("nan"))
    lse_empty = torch.tensor([[-float("inf"), float("inf"), -float("inf")]] * 4, dtype=torch.float32)
    assert torch.equal(merge_mla_banks(o_a, lse_a, o_bad, lse_empty), o_a)
    assert torch.equal(merge_mla_banks(o_bad, lse_empty, o_bad, lse_empty), torch.zeros_like(o_a))

    with pytest.raises(ValueError):
        merge_mla_banks(o_a, lse_a, o_b[:, :2], lse_b)


def test_mxfp8_config_dequant_stream_and_to_e4m3():
    cfg = Mxfp8QuantConfig.from_hf_config_dict({
        "quant_method": "mxfp8",
        "weight_block_size": [1, 32],
        "fmt": "e4m3",
        "scale_fmt": "ue8m0",
        "activation_scheme": "dynamic",
        "modules_to_not_convert": ["lm_head"],
    })
    assert cfg == Mxfp8QuantConfig(ignore=("lm_head",))
    assert Mxfp8QuantConfig.from_hf_config_dict({"quant_method": "fp8"}) is None
    with pytest.raises(ValueError):
        Mxfp8QuantConfig.from_hf_config_dict({"quant_method": "mxfp8", "weight_block_size": [128, 128]})

    # UE8M0 byte 128 == 2 ** (128 - 127) == 2.0
    w_fp8 = torch.full((2, 32), 1.5, dtype=FP8_DTYPE)
    s_u8 = torch.full((2, 1), 128, dtype=torch.uint8)
    got_u8 = dequantize_fp8_block_weight(w_fp8.view(torch.uint8), s_u8, block_size=(1, 32), out_dtype=torch.float32)
    got_e8m0 = dequantize_fp8_block_weight(w_fp8, s_u8.view(E8M0_DTYPE), block_size=(1, 32), out_dtype=torch.float32)
    assert torch.allclose(got_u8, torch.full((2, 32), 3.0))
    assert torch.equal(got_u8, got_e8m0)

    emitted = dict(dequant_fp8_block_stream([("proj.weight", w_fp8.view(torch.uint8)), ("proj.weight_scale_inv", s_u8)],
                                            cfg, out_dtype=torch.float32))
    assert torch.allclose(emitted["proj.weight"], torch.full((2, 32), 3.0))

    # Wrong scale dtype rejected by stream
    with pytest.raises(TypeError):
        list(dequant_fp8_block_stream(
            [("proj.weight", w_fp8), ("proj.weight_scale_inv", torch.ones((2, 1), dtype=torch.float32))], cfg,
        ))
    # Unpaired weight rejected
    with pytest.raises(ValueError):
        list(dequant_fp8_block_stream([("proj.weight", w_fp8)], cfg))

    # to_e4m3 saturates > 448 (and > 464, which raw torch cast turns into NaN)
    sat = to_e4m3(torch.tensor([-1000.0, -464.0, 0.0, 464.0, 1000.0], dtype=torch.bfloat16))
    assert sat.dtype == FP8_DTYPE
    assert not torch.isnan(sat.float()).any()
    assert sat.float().tolist() == [-448.0, -448.0, 0.0, 448.0, 448.0]


def test_pinned_stager_lend_rejects_negative_and_reentrant_use():
    stager = PinnedStager(torch.int32)
    with pytest.raises(ValueError, match="non-negative"):
        with stager.lend(-1, torch.device("cpu")):
            pass

    dst = torch.zeros(4, dtype=torch.int32)
    with stager.lend(4, torch.device("cpu")) as buf:
        buf[:] = [1, 2, 3, 4]
        with pytest.raises(RuntimeError, match="re-entrantly"):
            stager.copy_(dst, [1, 2, 3, 4])
        with pytest.raises(RuntimeError, match="re-entrantly"):
            with stager.lend(2, torch.device("cpu")):
                pass
    # After exiting lend(), normal copy_ works cleanly.
    stager.copy_(dst, [5, 6, 7, 8])
    assert dst.tolist() == [5, 6, 7, 8]
