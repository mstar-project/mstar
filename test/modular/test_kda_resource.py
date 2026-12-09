"""The KDA resource's plan: which rows run, on which kernels, and the token layout its bundle
asks for, staged where a captured graph reads it. A recording bundle stands in for the math;
the torch bundle runs at the end.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.base import EngineResourceInfo, build_resource
from mstar.engine.resources.linear_attn.config import (
    LinearAttnBackend,
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnStep,
    LinearAttnVariant,
)
from mstar.engine.resources.linear_attn.kda import KDAManager, KDAParams, SpecBlocks
from mstar.engine.resources.linear_attn.kda_torch import TorchKDAKernels
from mstar.engine.resources.linear_attn.kda_triton import (
    TritonKDAKernels,
    _merged_row,
    varlen_layout,
)
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import SINK_SLOT, RecurrentStatePool
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.engine.state import adapters

POOL, KDA = "kda_state", "kda"
HEADS, DIM = 2, 16
CPU = torch.device("cpu")


class _Recorder:
    """A bundle that asks for its spans back as the layout and records runs."""

    prefill_capturable = True

    def __init__(self):
        self.layouts: list[tuple] = []
        self.runs: list[tuple] = []
        self.verifies: list[tuple] = []

    def layout(self, spans, num_tokens, fixed, snapshots=None):
        self.layouts.append((spans, num_tokens, fixed))
        return [num_tokens, *spans]

    def run_paged(self, qkv, g, beta, plan, conv_state, rec_state, p, gate=None):
        self.runs.append((plan, conv_state, rec_state, gate))
        return qkv

    def run_verify(self, qkv, g, beta, plan, conv_state, rec_state, spec, p, gate=None):
        self.verifies.append((plan, spec, gate))
        return qkv


def specs(heads=HEADS, v_heads=HEADS, backend=LinearAttnBackend.TRITON, speculative_tokens=0,
          sink=True, dim=DIM, conv_dtype=torch.bfloat16):
    geometry = DeltaNetGeometry(
        num_k_heads=heads, num_v_heads=v_heads, head_k_dim=dim, head_v_dim=dim,
        conv_kernel_size=4,
    )
    pool = RecurrentStateSpec(POOL, {"llm"}, RecurrentStateConfig(
        num_layers=3,
        blocks=geometry.to_blocks(speculative_tokens=speculative_tokens, conv_dtype=conv_dtype),
        max_slots=6, disable_sink_slot=not sink,
    ))
    kda = LinearAttnSpec(KDA, {"llm"}, LinearAttnConfig(
        recurrent_state=POOL, variant=LinearAttnVariant.KDA, backend=backend,
    ))
    return pool, kda


def build(device=CPU, **kwargs) -> tuple[RecurrentStatePool, KDAManager]:
    pool_spec, kda_spec = specs(**kwargs)
    pool = build_resource(pool_spec, EngineResourceInfo(device=device))
    kda = build_resource(kda_spec, EngineResourceInfo(
        device=device, dependencies={POOL: pool_spec},
    ))
    return pool, kda


def plan(pool, kda, rids, spans, ctx, speculative=False):
    segments = tuple(Segment(rid, "main", n) for rid, n in zip(rids, spans, strict=True))
    for rid in rids:
        if rid not in pool._slots:  # once per request, as the worker does (#725)
            pool.ingest_request(rid)
    pool_step = RecurrentStep(segments=segments)
    assert pool.admit(pool_step, ctx).ok
    ctx.plan_results[POOL] = pool.plan(pool_step, ctx)
    return kda.plan(LinearAttnStep(segments=segments, speculative=speculative), ctx)["main"]


def commit(pool, rids, spans, ctx):
    """The pool's commit of the step just planned: its rows' slots now have state."""
    segments = tuple(Segment(rid, "main", n) for rid, n in zip(rids, spans, strict=True))
    pool.commit(RecurrentStep(segments=segments), ctx)


def params(h=HEADS, d=DIM):
    return KDAParams(
        conv_weight=torch.zeros(3 * h * d, 4), A_log=torch.zeros(h), dt_bias=torch.zeros(h * d),
        lower_bound=-5.0, num_heads=h, head_dim=d, scale=d ** -0.5,
    )


def eager(rids, walk="prefill"):
    return StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False)


def leased(real, padded, bs, tokens, walk="prefill", slot=0, capture=False):
    ctx = StepContext(
        request_ids=tuple(real), graph_walk=walk, slot=slot, capture=capture,
        slot_lease=SlotLease(slot=slot, bucket=BucketKey(walk, bs, tokens)),
        # the prefill buckets here are packed, which the engine marks so
        force_prefill=walk == "prefill",
    )
    ctx.set_padded_rids(tuple(padded))
    return ctx


@pytest.mark.parametrize("kwargs, match", [
    (dict(heads=1, v_heads=2), "one head count"),
    # padding rows address the sink; without one they would land on a live slot
    (dict(sink=False), "sink slot"),
], ids=["uneven-heads", "no-sink"])
def test_refuses_a_pool_it_cannot_run(kwargs, match):
    with pytest.raises(ValueError, match=match):
        build(**kwargs)


def test_default_kernels(monkeypatch):
    """The resource picks the fused kernels where they run the pool and the layers it binds
    (a ``"cuda"`` device, NVIDIA's or AMD's), and the torch reference (no captured prefill) off
    the GPU, at a head dim they aren't validated for, and for a layer with a full-rank output
    gate. A spec that leaves the config's default backend builds."""
    _, kda = build(backend=LinearAttnBackend.FLASHINFER)
    assert isinstance(kda, KDAManager) and isinstance(kda.kernels, TorchKDAKernels)
    assert not kda.prefill_capturable
    from mstar.engine.resources.linear_attn import kda as kda_mod

    def built_on_cuda(**kwargs) -> KDAManager:
        pool_spec, kda_spec = specs(**kwargs)
        return build_resource(kda_spec, EngineResourceInfo(
            device=torch.device("cuda"), dependencies={POOL: pool_spec},
        ))

    monkeypatch.setattr(kda_mod.kda_triton, "_HAS_TRITON", True)
    kda = built_on_cuda(dim=128)
    kda.bind_layer(lower_bound=-5.0, full_rank_output_gate=False)
    assert isinstance(kda.kernels, TritonKDAKernels) and kda.prefill_capturable
    assert isinstance(built_on_cuda(dim=16).kernels, TorchKDAKernels)
    kda = built_on_cuda(dim=128)
    kda.bind_layer(lower_bound=-5.0, full_rank_output_gate=True)
    assert isinstance(kda.kernels, TorchKDAKernels)


@pytest.mark.parametrize(("rocm", "smem", "bv", "expected_stages"), [
    (False, 228 * 1024, 32, 3),   # H100/H200/B200
    (False, 228 * 1024, 64, 3),
    (False, 99 * 1024, 32, 3),    # Ada sm_89 / L40S / sm_86 / sm_120: 3 stages at BV=32
    (False, 99 * 1024, 64, 2),    # Ada sm_89 / L40S / sm_86 / sm_120: 2 stages at BV=64 (not 1)
    (True, 64 * 1024, 32, 2),     # gfx942 MI300X: 2 stages fit at BV=32
    (True, 64 * 1024, 64, 1),     # gfx942 MI300X: 1 stage at BV=64
    (True, 160 * 1024, 32, 3),    # gfx950
    (True, 160 * 1024, 64, 3),
    (False, None, 64, 3),         # CPU / unknown
])
def test_kda_prefill_passes_platform_is_rocm_and_smem_stages(
    monkeypatch, rocm, smem, bv, expected_stages,
):
    """``kda_prefill`` passes ``IS_ROCM`` from ``current_platform`` to the kernels that call
    ``_sigmoid`` (so PTX inline asm is never compiled on ROCm) and derives scan ``STAGES`` from
    tile bytes against ``current_platform.max_shared_mem_per_block``."""
    from types import SimpleNamespace

    from mstar import platforms
    from mstar.engine.resources.linear_attn import kda_triton

    kib = 1024
    assert kda_triton.scan_stages_for(64 * kib, bv=32) == 2
    assert kda_triton.scan_stages_for(64 * kib, bv=64) == 1
    assert kda_triton.scan_stages_for(99 * kib, bv=32) == 3
    assert kda_triton.scan_stages_for(99 * kib, bv=64) == 2
    assert kda_triton.scan_stages_for(128 * kib, bv=64) == 3
    assert kda_triton.scan_stages_for(160 * kib, bv=64) == 3
    assert kda_triton.scan_stages_for(228 * kib, bv=64) == 3
    assert kda_triton.scan_stages_for(None, bv=64) == 3
    assert kda_triton.CONFIG.scan_stages == kda_triton.PrefillConfig().scan_stages == 0

    recorded: dict[str, dict] = {}

    def spy_kernel(name):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    recorded[name] = kwargs
                return _call
        return _Launcher()

    monkeypatch.setattr(
        platforms, "resolve_platform",
        lambda: SimpleNamespace(
            is_rocm=lambda: rocm,
            max_shared_mem_per_block=lambda device=None: smem,
        ),
    )
    monkeypatch.setattr(kda_triton, "triton", SimpleNamespace(cdiv=lambda a, b: -(-a // b)), raising=False)
    # 1 span * H=2 * D=128 // 32 = 8 programs: <= 128 picks BV=32, > 1 picks BV=64
    monkeypatch.setattr(kda_triton, "_num_sms", lambda dev: 128 if bv == 32 else 1)
    for kname in ("_kda_conv_kernel", "_kda_intra_kernel", "_kda_scan_kernel", "_kda_out_norm_kernel"):
        monkeypatch.setattr(kda_triton, kname, spy_kernel(kname), raising=False)

    H, D, T = 2, 128, 4
    P = H * D
    proj = torch.zeros(T, 3 * P + H + 2 * D, dtype=torch.bfloat16)
    conv_pool = torch.zeros(2, 3 * P, 3, dtype=torch.bfloat16)
    conv_w = torch.zeros(3 * P, 4)
    f_b = torch.zeros(P, D, dtype=torch.bfloat16)
    g_b = torch.zeros(P, D, dtype=torch.bfloat16)
    dt_bias = torch.zeros(P)
    a_log = torch.zeros(H)
    norm_w = torch.ones(D)
    state_pool = torch.zeros(2, H, D, D)
    layout = torch.tensor(kda_triton.varlen_layout([T], chunk=64), dtype=torch.int32)
    varlen = kda_triton.varlen_view(layout, torch.zeros(1, dtype=torch.int32), 1, T, chunk=64)

    kda_triton.kda_prefill(
        proj, conv_pool, conv_w, f_b, g_b, dt_bias, a_log, norm_w, state_pool, varlen,
        num_heads=H, head_dim=D, lower_bound=-5.0, scale=D ** -0.5, norm_eps=1e-5,
    )
    assert recorded["_kda_conv_kernel"]["IS_ROCM"] is rocm
    assert recorded["_kda_out_norm_kernel"]["IS_ROCM"] is rocm
    assert recorded["_kda_scan_kernel"]["BV"] == bv
    assert recorded["_kda_scan_kernel"]["STAGES"] == expected_stages


def test_what_the_fused_kernels_cant_run_is_refused_at_load(monkeypatch):
    """Where the fused kernels would run, an activation dtype or a forget-gate bound they don't
    take is a ValueError at build or bind, not a fall back to the torch reference (which also
    leaves prefill uncaptured)."""
    from mstar.engine.resources.linear_attn import kda as kda_mod

    monkeypatch.setattr(kda_mod.kda_triton, "_HAS_TRITON", True)
    pool_spec, kda_spec = specs(dim=128, conv_dtype=torch.float16)
    with pytest.raises(ValueError, match="take bf16 activations.*float16"):
        build_resource(kda_spec, EngineResourceInfo(
            device=torch.device("cuda"), dependencies={POOL: pool_spec},
        ))
    pool_spec, kda_spec = specs(dim=128)
    kda = build_resource(kda_spec, EngineResourceInfo(
        device=torch.device("cuda"), dependencies={POOL: pool_spec},
    ))
    with pytest.raises(ValueError, match="bound -6.0 is below the fused kernels' -5"):
        kda.bind_layer(lower_bound=-6.0, full_rank_output_gate=False)
    # a full-rank gate runs the torch reference, which takes any bound
    kda.bind_layer(lower_bound=-6.0, full_rank_output_gate=True)
    assert isinstance(kda.kernels, TorchKDAKernels)


def test_eager_plans():
    """A prefill stages the layout its bundle asks for, at the pool's slots; a decode needs none."""
    pool, kda = build()
    rec = kda.kernels = _Recorder()
    p = plan(pool, kda, ["a", "b"], [5, 3], eager(["a", "b"]))
    assert not p.is_decode and p.num_tokens == 8 and p.num_rows == 2
    assert rec.layouts == [((5, 3), 8, False)]
    assert p.layout.tolist() == [8, 5, 3]
    slots = [pool._slots[r]["main"].index for r in "ab"]
    assert p.slot_ids.tolist() == slots and SINK_SLOT not in slots

    p = plan(pool, kda, ["c", "d"], [1, 1], eager(["c", "d"], walk="decode"))
    assert p.is_decode and p.layout is None and len(rec.layouts) == 1


def test_a_captured_prefill_keeps_one_layout_buffer():
    """Replays of one bucket and slot fill one buffer, sized by the bucket; a padding row
    is on the sink."""
    pool, kda = build()
    rec = kda.kernels = _Recorder()
    first = plan(pool, kda, ["a", "pad"], [5, 0], leased(["a"], ["a", "pad"], bs=2, tokens=64))
    assert first.slot_ids.tolist()[1] == SINK_SLOT
    second = plan(pool, kda, ["b", "c"], [1, 1], leased(["b", "c"], ["b", "c"], bs=2, tokens=64))
    assert not first.is_decode and not second.is_decode
    assert first.num_tokens == second.num_tokens == 64
    assert rec.layouts == [((5, 0), 64, True), ((1, 1), 64, True)]
    assert first.layout.data_ptr() == second.layout.data_ptr()
    assert second.layout.tolist() == [64, 1, 1]
    # another capture slot of the same bucket has its own buffer
    third = plan(pool, kda, ["d"], [2], leased(["d"], ["d"], bs=1, tokens=64, slot=1))
    assert third.layout.data_ptr() != first.layout.data_ptr()


def test_a_prefill_bucket_of_one_token_rows_is_still_a_prefill():
    """A packed bucket replays uneven spans, so it runs the prefill kernels even when it
    captures one token per row; a batched decode bucket decodes."""
    pool, kda = build()
    kda.kernels = _Recorder()
    capture = plan(pool, kda, ["a", "b"], [1, 1], leased(["a", "b"], ["a", "b"], bs=2, tokens=2))
    replay = plan(pool, kda, ["c", "pad"], [2, 0], leased(["c"], ["c", "pad"], bs=2, tokens=2))
    assert not capture.is_decode and not replay.is_decode
    # a decode bucket stays a decode
    decode = plan(pool, kda, ["d", "e"], [1, 1],
                  leased(["d", "e"], ["d", "e"], bs=2, tokens=2, walk="decode", slot=1))
    assert decode.is_decode


def test_a_captured_prefill_on_the_torch_bundle_is_refused():
    """The torch bundle's prefill slices the spans on the host, so a replay would run the
    capture's: a prefill under a lease fails at warmup. Its decode and verify still capture."""
    pool, kda = build(speculative_tokens=2)
    assert isinstance(kda.kernels, TorchKDAKernels)
    with pytest.raises(RuntimeError, match="can't run a captured prefill"):
        plan(pool, kda, ["a", "pad"], [5, 0], leased(["a"], ["a", "pad"], bs=2, tokens=64))
    assert plan(pool, kda, ["b"], [5], eager(["b"])).layout is None  # eager prefill runs
    decode = plan(pool, kda, ["c", "d"], [1, 1],
                  leased(["c", "d"], ["c", "d"], bs=2, tokens=2, walk="decode", slot=1))
    assert decode.is_decode
    verify = plan(pool, kda, ["e"], [3],
                  leased(["e"], ["e"], bs=1, tokens=3, walk="decode", capture=True),
                  speculative=True)
    assert verify.is_verify


def test_preplan_promotes_the_staged_plan():
    pool, kda = build()
    kda.kernels = _Recorder()
    ctx = eager(["a"], walk="decode")
    ctx.is_preplan = True
    staged = plan(pool, kda, ["a"], [1], ctx)
    ctx.is_preplan = False
    promoted = kda.plan(LinearAttnStep(segments=(Segment("a", "main", 1),)), ctx)["main"]
    assert promoted is staged
    with pytest.raises(KeyError, match="no plan for label 'draft'"):
        kda.current_plan("draft")


def _ptr(t):
    return t.data_ptr(), tuple(t.shape)


def _run(pool, kda, layer, qkv, g, beta, p, gate=None):
    """`KDAManager.run` on ``layer``'s blocks, as a KDA Value's update hands them over."""
    spec = SpecBlocks.of(pool, layer) if kda.speculative_tokens else None
    return kda.run(qkv, g, beta, pool.block("conv", layer), pool.block("state", layer), p, gate=gate, spec=spec)


def _settle(pool, kda, accepted):
    """A KDA Value's settle: each row keeps its accepted drafts and the token after them."""
    adapters.KDA().settle(SimpleNamespace(kda=kda, pool=pool), accepted + 1, "main")


def test_a_speculative_step_runs_verify_blocks():
    pool, kda = build(speculative_tokens=2)
    assert kda.speculative_tokens == 2
    rec = kda.kernels = _Recorder()
    # each request's prefill commits before its first verify step
    ctx = eager(["a", "b"])
    plan(pool, kda, ["a", "b"], [4, 2], ctx)
    commit(pool, ["a", "b"], [4, 2], ctx)
    layouts = len(rec.layouts)
    p = plan(pool, kda, ["a", "b"], [3, 3], eager(["a", "b"], walk="decode"), speculative=True)
    assert p.is_verify and p.block == 3 and not p.is_decode
    assert p.layout is None and len(rec.layouts) == layouts
    gate = torch.zeros(6, DIM)
    _run(pool, kda, 1, torch.zeros(6, 3 * HEADS * DIM), torch.zeros(6, DIM), torch.zeros(6, HEADS), params(),
         gate=gate)
    ((got, spec, got_gate),) = rec.verifies
    assert got is p and got_gate is gate and rec.runs == []
    want = SpecBlocks.of(pool, 1)
    assert spec.prefix.shape == (6, 2, 3, 3 * HEADS * DIM) and spec.prefix_len.shape == (6, 1)
    assert [_ptr(t) for t in spec] == [_ptr(t) for t in want]

    # the verdicts: a keeps one of its two drafts, b none; the next step reads the other side
    slots = [pool._slots[r]["main"].index for r in "ab"]
    _settle(pool, kda, torch.tensor([1, 0]))
    assert want.prefix_len[slots, 0].tolist() == [2, 1]
    assert want.side[slots, 0].tolist() == [1, 1]
    commit(pool, ["a", "b"], [3, 3], ctx)
    plan(pool, kda, ["a", "b"], [3, 3], eager(["a", "b"], walk="decode"), speculative=True)
    _settle(pool, kda, torch.tensor([2, 2]))
    assert want.prefix_len[slots, 0].tolist() == [3, 3]
    assert want.side[slots, 0].tolist() == [0, 0]
    # every layer shares the count
    assert SpecBlocks.of(pool, 0).prefix_len.data_ptr() == want.prefix_len.data_ptr()


def test_a_settle_leaves_the_slots_outside_the_step():
    """A captured verify bucket's padding row writes the sink; another request's slot,
    not in the step, keeps its count and side."""
    pool, kda = build(speculative_tokens=2)
    kda.kernels = _Recorder()
    ctx = eager(["a", "c"])
    plan(pool, kda, ["a", "c"], [2, 2], ctx)
    commit(pool, ["a", "c"], [2, 2], ctx)
    spec = SpecBlocks.of(pool, 0)
    a, c = (pool._slots[r]["main"].index for r in "ac")
    spec.prefix_len[c], spec.side[c] = 2, 1
    capture = ["cap0", "cap1"]
    plan(pool, kda, capture, [3, 3],
         leased(capture, capture, bs=2, tokens=6, walk="decode", capture=True), speculative=True)
    _settle(pool, kda, torch.tensor([0, 0]))
    plan(pool, kda, ["a", "pad"], [3, 3],
         leased(["a"], ["a", "pad"], bs=2, tokens=6, walk="decode"), speculative=True)
    _settle(pool, kda, torch.tensor([1, 2]))
    assert (spec.prefix_len[a, 0].item(), spec.side[a, 0].item()) == (2, 1)
    assert (spec.prefix_len[c, 0].item(), spec.side[c, 0].item()) == (2, 1)
    assert spec.prefix_len[SINK_SLOT, 0].item() == 3


def test_a_verify_step_settles_its_count_once_and_its_requests_keep_verifying():
    """The resource refuses a verify step whose forward skips its settle or settles it
    twice, a replay of a capture that skipped it, and a step that doesn't verify for a
    request that verified, whose state is behind its accepted drafts."""
    pool, kda = build(speculative_tokens=2)
    kda.kernels = _Recorder()
    ctx = eager(["a", "b"])
    plan(pool, kda, ["a", "b"], [2, 2], ctx)
    with pytest.raises(RuntimeError, match="didn't verify"):
        _settle(pool, kda, torch.tensor([0, 0]))
    commit(pool, ["a", "b"], [2, 2], ctx)

    def verify(rids, ctx):
        plan(pool, kda, rids, [3] * len(rids), ctx, speculative=True)
        return LinearAttnStep(
            segments=tuple(Segment(r, "main", 3) for r in rids), speculative=True,
        )

    ctx = eager(["a"], walk="decode")
    step = verify(["a"], ctx)
    with pytest.raises(RuntimeError, match="without a settle"):
        kda.commit(step, ctx)
    _settle(pool, kda, torch.tensor([1]))
    with pytest.raises(RuntimeError, match="a second settle"):
        _settle(pool, kda, torch.tensor([1]))
    kda.commit(step, ctx)
    commit(pool, ["a"], [3], ctx)
    with pytest.raises(ValueError, match="only a verify step replays"):
        plan(pool, kda, ["a"], [1], eager(["a"], walk="decode"))
    plan(pool, kda, ["b"], [1], eager(["b"], walk="decode"))  # b never verified

    verify(["c0"], leased(["c0"], ["c0"], bs=1, tokens=3, walk="decode", capture=True))
    with pytest.raises(RuntimeError, match="ran no settle"):
        verify(["a"], leased(["a"], ["a"], bs=1, tokens=3, walk="decode"))
    kda.remove_request("a")  # its handle can go to a request that hasn't verified
    plan(pool, kda, ["a"], [1], eager(["a"], walk="decode"))


def test_a_verify_step_fits_the_pools_blocks():
    pool, kda = build()
    with pytest.raises(ValueError, match="one block of 1..1"):
        plan(pool, kda, ["a"], [2], eager(["a"], walk="decode"), speculative=True)
    pool, kda = build(speculative_tokens=2)
    with pytest.raises(ValueError, match="got spans"):
        plan(pool, kda, ["a", "b"], [3, 2], eager(["a", "b"], walk="decode"), speculative=True)


# --- the torch reference bundle -------------------------------------------------


def _torch_params(device, seed=0):
    gen = torch.Generator().manual_seed(seed)
    h, d = HEADS, DIM

    def rand(*shape, scale=0.3):
        return (torch.randn(*shape, generator=gen) * scale).to(device)

    return KDAParams(
        conv_weight=rand(3 * h * d, 4), A_log=rand(h), dt_bias=rand(h * d), lower_bound=-5.0,
        num_heads=h, head_dim=d, scale=d ** -0.5,
    )


def _torch_inputs(tokens, device, seed=1):
    gen = torch.Generator().manual_seed(seed)
    h, d = HEADS, DIM
    return (
        torch.randn(tokens, 3 * h * d, generator=gen).to(device, torch.bfloat16),
        torch.randn(tokens, h * d, generator=gen).to(device),
        torch.randn(tokens, h, generator=gen).to(device),
    )


def _prefill_then_decode(pool, kda, rids, spans, p, device, guard=contextlib.nullcontext):
    """A prefill step over ``spans``, then one decode token per row; the outputs. Only the
    layer calls run under ``guard()``."""
    prompt = _torch_inputs(sum(spans), device)
    token = _torch_inputs(len(rids), device, seed=2)
    ctx = eager(rids)
    plan(pool, kda, rids, spans, ctx)
    with guard():
        first = _run(pool, kda, 1, *prompt, p)
    commit(pool, rids, spans, ctx)
    ctx = eager(rids, walk="decode")
    plan(pool, kda, rids, [1] * len(rids), ctx)
    with guard():
        second = _run(pool, kda, 1, *token, p)
    commit(pool, rids, [1] * len(rids), ctx)
    return first, second


def test_the_torch_bundle_keeps_each_row_in_its_own_slot():
    """Two prompts in one step compute and leave behind what each would alone, in another
    slot: the prefill reads and writes every row's slot by its device id."""
    p = _torch_params(CPU)
    qkv, g, beta = _torch_inputs(8, CPU)
    pool, kda = build()
    plan(pool, kda, ["x", "y"], [5, 3], eager(["x", "y"]))
    together = _run(pool, kda, 1, qkv, g, beta, p)
    for rid, rows in (("x", slice(0, 5)), ("y", slice(5, 8))):
        alone, akda = build()
        plan(alone, akda, [rid], [rows.stop - rows.start], eager([rid]))
        out = _run(alone, akda, 1, qkv[rows], g[rows], beta[rows], p)
        torch.testing.assert_close(out, together[rows], rtol=0, atol=0)
        mine, theirs = pool._slots[rid]["main"].index, alone._slots[rid]["main"].index
        for name in ("conv", "state"):
            torch.testing.assert_close(pool.block(name, 1)[mine], alone.block(name, 1)[theirs],
                                       rtol=0, atol=0)
    assert pool.block("state", 0).abs().sum() == 0  # another layer's blocks are untouched


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_the_torch_bundle_never_waits_on_the_host():
    """The reference prefill and decode on CUDA under sync debugging: no step reads a
    device value back."""
    cuda = torch.device("cuda")
    pool, kda = build(device=cuda)
    assert isinstance(kda.kernels, TorchKDAKernels)  # head dim 16: no fused kernels

    @contextlib.contextmanager
    def no_sync():
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            torch.cuda.set_sync_debug_mode(mode)

    got = _prefill_then_decode(pool, kda, ["x", "y"], [70, 3], _torch_params(cuda), cuda, no_sync)
    ref_pool, ref_kda = build()
    want = _prefill_then_decode(ref_pool, ref_kda, ["x", "y"], [70, 3], _torch_params(CPU), CPU)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a.cpu(), b, rtol=2e-2, atol=2e-2)


# --- the Triton bundle's host side ---------------------------------------------


def test_triton_layout():
    """Starts, lengths and first chunks, then (span, chunk) pairs. Under capture the table
    is filled out with chunks at span 0's end, up to the rows any split of the bucket's
    tokens can need."""
    assert varlen_layout([70, 9]) == [0, 70, 70, 9, 0, 2, 0, 0, 0, 1, 1, 0]
    layout = TritonKDAKernels().layout((70, 0), 256, fixed=True)
    n, rows = 2, 256 // 64 + 2
    assert layout[:3 * n] == [0, 70, 70, 0, 0, 2]
    table = layout[3 * n:]
    assert len(table) == 2 * rows
    assert table[:4] == [0, 0, 0, 1]
    assert set(zip(table[4::2], table[5::2], strict=True)) == {(0, 2)}


def test_triton_bundle_reads_one_projection_row():
    h, d = HEADS, DIM
    params = KDAParams(
        conv_weight=torch.zeros(3 * h * d, 4), A_log=torch.zeros(h), dt_bias=torch.zeros(h * d),
        lower_bound=-5.0, num_heads=h, head_dim=d, scale=d ** -0.5,
        f_b=torch.zeros(h * d, d), g_b=torch.zeros(h * d, d), norm_weight=torch.ones(d),
    )
    proj = torch.zeros(4, 3 * h * d + h + 2 * d + 6)  # padded rows, as the model's GEMM
    p3 = 3 * h * d
    qkv, beta = proj[:, :p3], proj[:, p3:p3 + h]
    g, gate = proj[:, p3 + h:p3 + h + d], proj[:, p3 + h + d:p3 + h + 2 * d]
    assert _merged_row(qkv, g, beta, gate, params) is qkv
    with pytest.raises(ValueError, match="column slice"):
        _merged_row(qkv, g, beta.clone(), gate, params)
    with pytest.raises(ValueError, match="column slice"):
        _merged_row(qkv, gate, beta, g, params)
    params.g_b = None
    with pytest.raises(ValueError, match="up-projections"):
        _merged_row(qkv, g, beta, gate, params)
