"""AITER's GDN kernels behind the linear-attention resource, on an AMD GPU.

Everything goes through the resource as the engine drives it (pool plan, then
the backend's plan, then ``GDNManager.run`` per layer) and is checked against
a sequential fp32 torch reference of the gated delta rule:

    S <- exp(g) S;  v' = beta (v - S k);  S <- S + v' k^T;  o = S (scale q)

with q and k L2-normalised, the state K-last ([HV, V, K]) as the pool holds
it, and v-head h reading k-head h // (HV / HK).

The eager chunked prefill, the two prefills a captured bucket can run (the
chunked one on the bucket's bounded schedule, and the sequential one), and both
decode kernels must each match the reference, and so each other. Capture tests
record a bucket against the runner's dummy rows and replay it on layouts it
never saw: fewer rows (padding rows on the sink), slots handed back and reused,
a batch that fills the bucket exactly.
"""

from __future__ import annotations

import pytest
import torch

from mstar.engine.accelerator_graph_config import PackedAcceleratorGraphConfig, decode_rows_then_prompt
from mstar.engine.resources.base import CGSlotSpec, EngineResourceInfo
from mstar.engine.resources.linear_attn import (
    LinearAttnConfig,
    LinearAttnManager,
    LinearAttnSpec,
    LinearAttnStep,
    LinearAttnVariant,
    gdn_kernels_aiter,
)
from mstar.engine.resources.linear_attn.gdn_kernels_aiter import (
    AiterCapturedChunkedPrefill,
    AiterChunkedPrefill,
    AiterGDNKernels,
    AiterSequentialDecode,
    AiterSequentialPrefill,
    FlyDSLDecode,
)
from mstar.engine.resources.linear_attn.wrappers import GDNMixedWrapper
from mstar.engine.resources.recurrent import (
    DeltaNetGeometry,
    RecurrentStateConfig,
    RecurrentStatePool,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import SINK_SLOT
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.platforms import current_platform
from mstar.utils.aiter import imported_aiter_release

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_rocm()),
    reason="AITER's GDN kernels need an AMD GPU",
)

DEV = torch.device("cuda")
POOL, BACKEND = "gdn_state", "linear_attn"
MAX_SLOTS = 12
# K = V = 128: Qwen3.5's head dims, and the HIP hidden-state stage's only shape
GQA = DeltaNetGeometry(num_k_heads=4, num_v_heads=8, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)
MHA = DeltaNetGeometry(num_k_heads=4, num_v_heads=4, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)

# bf16 activations against an fp32 reference
OUT_TOL = dict(atol=2e-2, rtol=2e-2)
STATE_TOL = {torch.float32: dict(atol=1e-2, rtol=1e-2), torch.bfloat16: dict(atol=6e-2, rtol=6e-2)}


# --- the reference -----------------------------------------------------------------


def l2norm(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


@pytest.fixture(autouse=True)
def exact_fp32_matmul():
    """The reference's einsums are fp32 matmuls, which the engine's
    process-wide 'high' precision runs as XF32 on these GPUs (about 1e-2
    relative); keep the reference exact."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(precision)


def reference_row(q, k, v, a, b, a_log, dt_bias, h0, scale):
    """One row: q/k [T, HK, K], v [T, HV, V], a/b [T, HV], h0 [HV, V, K].
    Returns (o [T, HV, V], final state [HV, V, K]), fp32."""
    rep = v.shape[1] // q.shape[1]
    g = -torch.exp(a_log.float()) * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float())
    qn, kn = l2norm(q).repeat_interleave(rep, 1), l2norm(k).repeat_interleave(rep, 1)
    h = h0.float().clone()
    out = torch.empty(v.shape, dtype=torch.float32, device=v.device)
    for t in range(v.shape[0]):
        h = h * torch.exp(g[t])[:, None, None]
        delta = (v[t].float() - torch.einsum("hvk,hk->hv", h, kn[t])) * beta[t][:, None]
        h = h + delta[:, :, None] * kn[t][:, None, :]
        out[t] = torch.einsum("hvk,hk->hv", h, qn[t] * scale)
    return out, h


# --- the resource, driven as the engine drives it ---------------------------------


def build(geometry=GQA, state_dtype=torch.float32, *, max_slots=MAX_SLOTS,
          compute_dtype=torch.bfloat16, max_rows_in_combined=None, **config):
    spec = RecurrentStateSpec(
        POOL, {"llm"},
        RecurrentStateConfig(
            num_layers=1, blocks=geometry.to_blocks(state_dtype=state_dtype),
            max_slots=max_slots,
        ),
    )
    pool = RecurrentStatePool.build(spec, EngineResourceInfo(device=DEV))
    manager = LinearAttnManager.build(
        LinearAttnSpec(
            BACKEND, {"llm"},
            LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN, **config),
        ),
        EngineResourceInfo(
            device=DEV, dependencies={POOL: spec}, compute_dtype=compute_dtype,
            max_rows_in_combined=max_rows_in_combined or {},
        ),
    )
    assert isinstance(manager._kernels, AiterGDNKernels)
    return pool, manager


def plan_step(pool, manager, rows, *, walk, lease=None, capture=False, padding=(),
              padding_span=0, resume=False):
    """``rows`` are (rid, span) for real requests; ``padding`` the rids a
    replay pads with, at the span `pad_inputs` gives them: 0 in a packed
    prefill bucket, the template's 1 in a decode bucket. Each row is ingested
    as a new request, which drops a slot the pool holds for it, unless
    ``resume``: then a row the pool holds keeps its slot and state."""
    real = [rid for rid, _ in rows]
    ctx = StepContext(
        request_ids=real, graph_walk=walk, slot=0, capture=capture, slot_lease=lease,
    )
    if padding:
        ctx.set_padded_rids([*real, *padding])
    segments = (
        *(Segment(rid, "main", span) for rid, span in rows),
        *(Segment(rid, "main", padding_span) for rid in padding),
    )
    rstep = RecurrentStep(segments=segments)
    if not capture:
        for rid in real:
            if not (resume and rid in pool._slots):
                pool.ingest_request(rid)
    assert pool.admit(rstep, ctx).ok
    ctx.plan_results[POOL] = pool.plan(rstep, ctx)
    manager.plan(LinearAttnStep(segments=segments), ctx)
    return rstep, ctx


def inputs(tokens: int, geometry=GQA, seed: int = 0, dtype=torch.bfloat16):
    gen = torch.Generator(device=DEV).manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device=DEV) * scale).to(dtype)

    hk, hv, kd, vd = (
        geometry.num_k_heads, geometry.num_v_heads, geometry.head_k_dim, geometry.head_v_dim,
    )
    return dict(
        q=randn(tokens, hk, kd), k=randn(tokens, hk, kd), v=randn(tokens, hv, vd),
        a=randn(tokens, hv), b=randn(tokens, hv),
    )


def fused_views(x):
    """``x`` with q, k and v as column views of one fused projection, as the
    model hands them over: each token's row strided by the whole width."""
    tokens = x["q"].shape[0]
    fused = torch.cat([x[name].reshape(tokens, -1) for name in ("q", "k", "v")], dim=1)
    views = fused.split([x[name][0].numel() for name in ("q", "k", "v")], dim=1)
    out = dict(x)
    for name, view in zip(("q", "k", "v"), views, strict=True):
        out[name] = view.view(x[name].shape)
    assert not out["v"].is_contiguous()
    return out


def weights(geometry=GQA, seed: int = 1):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    hv = geometry.num_v_heads
    # fp32, as `GatedDeltaNet` keeps them; dt_bias holds bf16 values, as
    # Qwen3.5's checkpoint does
    a_log = torch.randn(hv, generator=gen, device=DEV) * 0.5
    dt_bias = torch.randn(hv, generator=gen, device=DEV).to(torch.bfloat16).float()
    return a_log, dt_bias


def run(manager, pool, x, w):
    a_log, dt_bias = w
    return manager.run(
        x["q"], x["k"], x["v"], x["a"], x["b"],
        state_layer=pool.block("state", 0), a_log=a_log, dt_bias=dt_bias,
    )


def check_rows(out, state, before, rows, slots, carried, x, w, state_dtype, scale):
    """Each real row's output and final state against the reference, from the
    state its slot held before the step (or zeros where it starts fresh)."""
    start = 0
    for (_, span), slot, has in zip(rows, slots, carried, strict=True):
        if span == 0:
            continue
        sl = slice(start, start + span)
        h0 = before[slot] if has else torch.zeros_like(before[slot])
        ref_out, ref_state = reference_row(
            x["q"][sl], x["k"][sl], x["v"][sl], x["a"][sl], x["b"][sl], *w, h0, scale,
        )
        torch.testing.assert_close(out[sl].float(), ref_out, **OUT_TOL)
        torch.testing.assert_close(state[slot].float(), ref_state, **STATE_TOL[state_dtype])
        start += span


def slots_of(pool, rids):
    return [pool._slots[rid]["main"].index for rid in rids]


# --- FlyDSL's decode and a -1 slot ------------------------------------------------


def test_flydsl_decode_zeroes_a_negative_slots_output_and_leaves_the_pool_alone():
    """Settles what the kernel does with -1: AITER v0.1.25's source says it
    zeroes the row's output and skips the state; an older comment said it
    skips no slot. The resource keeps a sink either way."""
    from aiter.ops.flydsl.linear_attention_kernels import flydsl_gdr_decode

    x = inputs(4)
    a_log, dt_bias = weights()
    state = torch.randn(6, 8, 128, 128, device=DEV)
    before = state.clone()
    out = torch.full((4, 1, 8, 128), float("nan"), dtype=torch.bfloat16, device=DEV)
    slots = torch.tensor([3, -1, 5, -1], dtype=torch.int32, device=DEV)
    flydsl_gdr_decode(
        x["q"].unsqueeze(1), x["k"].unsqueeze(1), x["v"].unsqueeze(1),
        x["a"].unsqueeze(1), x["b"].unsqueeze(1), dt_bias.to(torch.bfloat16), a_log,
        slots, state, out, use_qk_l2norm=True, need_shuffle_state=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(out[[1, 3]], torch.zeros_like(out[[1, 3]]))
    untouched = [0, 1, 2, 4]
    assert torch.equal(state[untouched], before[untouched])
    for row, slot in ((0, 3), (2, 5)):
        ref_out, ref_state = reference_row(
            *(x[n][row:row + 1] for n in ("q", "k", "v", "a", "b")), a_log, dt_bias,
            before[slot], 128 ** -0.5,
        )
        torch.testing.assert_close(out[row, 0].float(), ref_out[0], **OUT_TOL)
        torch.testing.assert_close(state[slot], ref_state, **STATE_TOL[torch.float32])


# --- eager prefill ----------------------------------------------------------------


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("geometry", [GQA, MHA], ids=["gqa", "mha"])
def test_eager_prefill_matches_the_reference(geometry, state_dtype):
    """Two prefills of the same requests: the first starts from zeros, the
    second carries the state the first left (chunked prefill's shape)."""
    pool, manager = build(geometry, state_dtype)
    w = weights(geometry)
    rows = [("r0", 37), ("r1", 1), ("r2", 130), ("r3", 64)]
    for step in range(2):
        rstep, ctx = plan_step(pool, manager, rows, walk="prefill", resume=True)
        assert isinstance(manager.current_plan()._kernel, AiterChunkedPrefill)
        x = inputs(sum(s for _, s in rows), geometry, seed=step)
        state = pool.block("state", 0)
        before = state.clone()
        out = run(manager, pool, x, w)
        torch.cuda.synchronize()
        slots = slots_of(pool, [r for r, _ in rows])
        check_rows(out, state, before, rows, slots, [step > 0] * len(rows), x, w,
                   state_dtype, geometry.head_k_dim ** -0.5)
        pool.commit(rstep, ctx)


def test_eager_prefill_reads_zeros_for_a_fresh_row_whatever_its_slot_holds():
    """The in-place kernels read every row's slot; a fresh row must not."""
    pool, manager = build()
    w = weights()
    rows = [("r0", 20), ("r1", 9)]
    plan_step(pool, manager, rows, walk="prefill")
    state = pool.block("state", 0)
    for slot in slots_of(pool, ["r0", "r1"]):
        state[slot].normal_()
    before = state.clone()
    x = inputs(29)
    out = run(manager, pool, x, w)
    torch.cuda.synchronize()
    check_rows(out, state, before, rows, slots_of(pool, ["r0", "r1"]), [False, False],
               x, w, torch.float32, 128 ** -0.5)


def test_eager_prefill_with_a_zero_span_row():
    """A row with nothing to extend gets one borrowed token on the sink; the
    other rows and every other slot are unaffected. Such rows trail the rest,
    as padding rows do: the borrowed tokens sit past the real ones."""
    pool, manager = build()
    w = weights()
    rows = [("r0", 12), ("r2", 7), ("r1", 0)]
    plan_step(pool, manager, rows, walk="prefill")
    state = pool.block("state", 0)
    before = state.clone()
    x = inputs(19)
    out = run(manager, pool, x, w)
    torch.cuda.synchronize()
    assert out.shape[0] == 19
    live = slots_of(pool, ["r0", "r2"])
    check_rows(out, state, before, [("r0", 12), ("r2", 7)], live, [False, False],
               {n: t for n, t in x.items()}, w, torch.float32, 128 ** -0.5)
    others = [s for s in range(MAX_SLOTS) if s not in live and s != SINK_SLOT]
    assert torch.equal(state[others], before[others])


@pytest.mark.parametrize("prepare", ["flydsl", "triton"])
def test_eager_prefill_without_qk_l2norm_reads_the_models_column_views(prepare, monkeypatch):
    """With qk_l2norm off nothing normalises q and k before the kernel, so they
    reach `GDNManager.run` as column views of the fused projection, each
    token's row strided by its whole width. AITER's output stage reads q and k
    as packed rows, and its Triton prepare, where its own check declines
    FlyDSL's (``triton``), reads k that way, so the eager prefill takes no
    strided inputs and the manager packs them. q and k are unit rows already,
    which the reference's own norm leaves as they are."""
    from aiter.ops.flydsl import linear_attention_prefill_kernels as prepare_kernels

    if prepare == "flydsl" and not gdn_kernels_aiter._flydsl_prepares(DEV):
        pytest.skip("AITER's own check declines FlyDSL's prepare on this GPU")
    if prepare == "triton":
        monkeypatch.setattr(prepare_kernels, "_is_cdna_mfma_arch", lambda: False)
    # which prepare AITER ran, and what layout of q and k the kernel was handed
    prepared, handed = [], []
    flydsl_prepare, kernel_run = prepare_kernels.gdn_prepare_fwd_flydsl, AiterChunkedPrefill.run

    def prepare_spy(*args, **kwargs):
        prepared.append(True)
        return flydsl_prepare(*args, **kwargs)

    def run_spy(self, plan, q, k, *rest):
        handed.append((q.is_contiguous(), k.is_contiguous()))
        return kernel_run(self, plan, q, k, *rest)

    monkeypatch.setattr(prepare_kernels, "gdn_prepare_fwd_flydsl", prepare_spy)
    monkeypatch.setattr(AiterChunkedPrefill, "run", run_spy)
    pool, manager = build(qk_l2norm=False)
    w = weights()
    rows = [("r0", 37), ("r1", 130), ("r2", 64)]
    plan_step(pool, manager, rows, walk="prefill")
    assert isinstance(manager.current_plan()._kernel, AiterChunkedPrefill)
    x = inputs(sum(s for _, s in rows))
    x["q"], x["k"] = l2norm(x["q"]).to(torch.bfloat16), l2norm(x["k"]).to(torch.bfloat16)
    x = fused_views(x)
    assert not x["q"].is_contiguous() and not x["k"].is_contiguous()
    state = pool.block("state", 0)
    before = state.clone()
    out = run(manager, pool, x, w)
    torch.cuda.synchronize()
    assert handed == [(True, True)], "q and k reached the kernel as the projection's column views"
    assert bool(prepared) is (prepare == "flydsl")
    check_rows(out, state, before, rows, slots_of(pool, [r for r, _ in rows]), [False] * len(rows),
               x, w, torch.float32, 128 ** -0.5)


# --- the prefills a captured bucket runs -------------------------------------------

CAPTURED = {"chunked": AiterCapturedChunkedPrefill, "sequential": AiterSequentialPrefill}


def test_aiter_is_the_release_the_chunked_capture_was_checked_on():
    """The captured chunked prefill serves only the AITER release whose stages
    its bucket schedule was checked against; on another, every captured bucket
    takes the sequential kernel and the chunked cases here skip. This pins the
    ROCm stack to that release: moving AITER fails here, so the schedule is
    checked against the new stages (and the release bumped) rather than the
    chunked capture going quietly. The package Python imports must be that
    release, and the installed distribution's own copy (`imported_aiter_release`
    raises, saying why, where it isn't)."""
    release = imported_aiter_release()
    assert release.public == gdn_kernels_aiter._CHUNKED_CAPTURE_AITER, (
        f"AITER {release}: the captured chunked GDN prefill is checked against "
        f"{gdn_kernels_aiter._CHUNKED_CAPTURE_AITER}"
    )


def chunked_unsupported(geometry=GQA, compute_dtype=torch.bfloat16):
    """Why production captures the sequential kernel on this GPU, or None."""
    return AiterGDNKernels._chunked_capture_unsupported(geometry, DEV, compute_dtype)


def build_captured(kind, geometry=GQA, state_dtype=torch.float32, **config):
    """`build`, with captured buckets on the ``kind`` prefill: the chunked one
    only where production picks it (skipped elsewhere), the sequential one by
    turning the chunked one off."""
    if kind == "chunked" and (why := chunked_unsupported(geometry)) is not None:
        pytest.skip(f"production captures the sequential kernel here: {why}")
    pool, manager = build(geometry, state_dtype, **config)
    assert manager._kernels.chunked_capture is (chunked_unsupported(geometry) is None)
    if kind == "sequential":
        manager._kernels.chunked_capture = False
    return pool, manager


@pytest.mark.parametrize("kind", list(CAPTURED))
def test_captured_prefill_agrees_with_chunked_and_the_reference(kind):
    rows = [("r0", 100), ("r1", 3), ("r2", 120), ("r3", 13)]
    tokens = sum(s for _, s in rows)  # 236 of the bucket's 256
    w = weights()
    x = inputs(tokens)
    outs, states = [], []
    for captured in (False, True):
        pool, manager = build_captured(kind)
        lease = (
            SlotLease(slot=0, bucket=BucketKey("prefill", bs=4, num_tokens=256))
            if captured else None
        )
        plan_step(pool, manager, rows, walk="prefill", lease=lease)
        kernel = manager.current_plan()._kernel
        assert isinstance(kernel, CAPTURED[kind] if captured else AiterChunkedPrefill)
        state = pool.block("state", 0)
        before = state.clone()
        # a captured bucket's inputs are its whole token width; the tail is
        # stale, and must not reach the output
        xin = dict(x)
        if captured:
            xin = {n: torch.cat((t, torch.full_like(t[:256 - tokens], 1e4))) for n, t in x.items()}
        out = run(manager, pool, xin, w)
        torch.cuda.synchronize()
        slots = slots_of(pool, [r for r, _ in rows])
        check_rows(out, state, before, rows, slots, [False] * 4, x, w, torch.float32, 128 ** -0.5)
        if captured:
            assert torch.equal(out[tokens:], torch.zeros_like(out[tokens:]))
        outs.append(out[:tokens].float())
        states.append(torch.stack([state[s] for s in slots]))
    torch.testing.assert_close(outs[0], outs[1], **OUT_TOL)
    torch.testing.assert_close(states[0], states[1], **STATE_TOL[torch.float32])


def test_a_prefill_bucket_past_the_bound_is_refused():
    pool, manager = build(max_captured_prefill_tokens=64)
    config = PackedAcceleratorGraphConfig(
        capture_graph_walk="prefill", capture_token_lengths=[64, 128], make_node_input=None,
    )
    for tokens, refused in ((64, False), (128, True)):
        spec = CGSlotSpec(BucketKey("prefill", bs=1, num_tokens=tokens), 0, config)
        assert manager.can_capture_step(LinearAttnStep(), spec) is not refused


def test_a_refused_bucket_of_more_rows_than_the_pool_has_warms_up():
    """A refused bucket warms up on the eager kernel (`lease=None`, `capture=True`)
    with all its synthetic rows on the sink. AITER 0.1.25's HIP hidden-state stage
    requires ``initial_state.size(0) >= rows``, so a 16-row bucket on an 8-slot pool
    takes the Triton stage instead of failing startup."""
    pool, manager = build(max_slots=8, max_captured_prefill_tokens=64)
    bucket = BucketKey("prefill", bs=16, num_tokens=128)
    config = PackedAcceleratorGraphConfig(
        capture_graph_walk="prefill", capture_token_lengths=[128], make_node_input=None,
    )
    spec = CGSlotSpec(bucket, 0, config)
    assert not manager.can_capture_step(LinearAttnStep(), spec)
    dummies = [f"__cg_{i}" for i in range(16)]
    for rid in dummies:
        pool.ingest_request(rid)
    plan_step(pool, manager, [(rid, 8) for rid in dummies], walk="prefill",
              lease=None, capture=True)
    assert type(manager.current_plan()._kernel) is AiterChunkedPrefill
    out = run(manager, pool, inputs(128), weights())
    torch.cuda.synchronize()
    assert out.shape[0] == 128 and torch.isfinite(out).all()


# --- capture and replay -------------------------------------------------------------


def capture(fn):
    """Warm up on a side stream, then record, as the runner does."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


REPLAYS = {
    (4, 64): [
        [("a", 20), ("b", 9)],                      # padding rows on the sink
        [("c", 16), ("d", 16), ("e", 16), ("f", 16)],  # fills the bucket exactly
        [("g", 64)],                                 # one row takes it all
        [("h", 5), ("i", 1), ("j", 30)],
    ],
    # rows of many chunks, a chunk's worth of rows past the bucket's, and the
    # most chunks the bucket can hold (three one-token rows and 509 tokens)
    (4, 512): [
        [("a", 300), ("b", 77)],
        [("c", 1), ("d", 1), ("e", 1), ("f", 509)],
        [("g", 512)],
        [("h", 128), ("i", 64), ("j", 200), ("k", 120)],
        [("l", 65)],
    ],
    # (a one-token row alone would plan as decode here; a packed capture forces prefill)
    (1, 256): [[("a", 256)], [("b", 3)], [("c", 129)]],
}


def replay_bucket(pool, manager, bucket, layouts, kernel, *, max_slots=MAX_SLOTS,
                  dtype=torch.bfloat16, strided=False):
    """Capture a packed prefill bucket of (rows, tokens) on its dummy rows, as the
    runner does (warm-up included), check it picked ``kernel``, then replay
    ``layouts`` it never saw, each row against the reference. ``strided``: the
    bucket's inputs are views of one fused projection (`fused_views`)."""
    bs, tokens = bucket
    w = weights()
    lease = SlotLease(slot=0, bucket=BucketKey("prefill", bs=bs, num_tokens=tokens))
    static = inputs(tokens, seed=99, dtype=dtype)
    if strided:
        static = fused_views(static)
    dummies = [f"__cg_{i}" for i in range(bs)]
    for rid in dummies:
        pool.ingest_request(rid)
    plan_step(pool, manager, [(rid, tokens // bs) for rid in dummies],
              walk="prefill", lease=lease, capture=True)
    assert type(manager.current_plan()._kernel) is kernel
    graph, out = capture(lambda: run(manager, pool, static, w))
    torch.cuda.synchronize()

    for step, rows in enumerate(layouts):
        padding = dummies[len(rows):]
        rstep, ctx = plan_step(pool, manager, rows, walk="prefill", lease=lease, padding=padding)
        x = inputs(tokens, seed=step, dtype=dtype)
        for name, t in static.items():
            t.copy_(x[name])
        state = pool.block("state", 0)
        before = state.clone()
        graph.replay()
        torch.cuda.synchronize()
        real = sum(s for _, s in rows)
        live = slots_of(pool, [r for r, _ in rows])
        check_rows(out, state, before, rows, live, [False] * len(rows), x, w,
                   torch.float32, 128 ** -0.5)
        assert torch.equal(out[real:], torch.zeros_like(out[real:])), "tail must be zero"
        others = [s for s in range(max_slots) if s not in live and s != SINK_SLOT]
        assert torch.equal(state[others], before[others])
        pool.commit(rstep, ctx)
        for rid, _ in rows:
            pool.remove_request(rid)


@pytest.mark.parametrize("bucket", list(REPLAYS), ids=lambda b: f"bs{b[0]}x{b[1]}")
@pytest.mark.parametrize("kind", list(CAPTURED))
def test_a_captured_prefill_bucket_replays_layouts_it_never_saw(kind, bucket):
    pool, manager = build_captured(kind)
    replay_bucket(pool, manager, bucket, REPLAYS[bucket], CAPTURED[kind])


LONG_REPLAYS = {
    (4, 4096): [
        [("a", 3000), ("b", 700)],
        [("c", 1), ("d", 1), ("e", 1), ("f", 4093)],
        [("g", 4096)],
        [("h", 1024), ("i", 1024), ("j", 1024), ("k", 1024)],
    ],
    (1, 8192): [[("a", 8192)], [("b", 5000)], [("c", 129)]],
}


@pytest.mark.parametrize("bucket", list(LONG_REPLAYS), ids=lambda b: f"bs{b[0]}x{b[1]}")
def test_a_long_chunked_prefill_bucket_replays_layouts_it_never_saw(bucket):
    """With no bound set, the chunked kernel captures every text-prefill and
    mixed bucket a step fills (`AiterGDNKernels.captured_prefill_bound`): up
    to 8192 tokens on the model's own ladder where a deployment raises the
    step budget or turns chunking off, so its schedule must hold rows of many
    more chunks than 512 tokens make."""
    pool, manager = build_captured("chunked")
    replay_bucket(pool, manager, bucket, LONG_REPLAYS[bucket], AiterCapturedChunkedPrefill)


def test_where_the_chunked_stages_dont_serve_a_captured_bucket_runs_the_sequential_kernel():
    """On a GPU production keeps off the chunked kernel (one without FlyDSL's
    prepare build, or another AITER release), the bucket it picks warms up,
    captures and replays."""
    if chunked_unsupported() is None:
        pytest.skip("the chunked stages serve this GPU")
    pool, manager = build()
    assert not manager._kernels.chunked_capture
    replay_bucket(pool, manager, (4, 64), REPLAYS[(4, 64)], AiterSequentialPrefill)


def test_a_captured_chunked_bucket_reads_v_as_the_models_column_view():
    """The model hands the kernel v as a column view of its fused projection,
    which the captured chunked kernel passes to FlyDSL's prepare as it is."""
    pool, manager = build_captured("chunked")
    replay_bucket(pool, manager, (4, 512), REPLAYS[(4, 512)], AiterCapturedChunkedPrefill, strided=True)


@pytest.fixture
def flydsl_prepare_declined(monkeypatch):
    """AITER's own check declines FlyDSL's prepare from here on, as it does on
    any GPU where its rocminfo probe fails: AITER then runs its Triton prepare
    pair, which reads v as contiguous rows."""
    if chunked_unsupported() is not None:
        pytest.skip(f"production captures the sequential kernel here: {chunked_unsupported()}")
    from aiter.ops.flydsl import linear_attention_prefill_kernels as prepare

    def decline():
        monkeypatch.setattr(prepare, "_is_cdna_mfma_arch", lambda: False)

    return decline


def test_where_aiter_declines_flydsls_prepare_a_captured_bucket_runs_the_sequential_kernel(
    flydsl_prepare_declined,
):
    """The build asks AITER's own check, so a GPU where it declines captures
    the sequential kernel, which takes the model's column view of v."""
    flydsl_prepare_declined()
    assert "AITER's own check declines FlyDSL's prepare" in chunked_unsupported()
    pool, manager = build()
    replay_bucket(pool, manager, (4, 64), REPLAYS[(4, 64)], AiterSequentialPrefill, strided=True)


def test_the_captured_chunked_prefill_never_hands_aiters_triton_prepare_a_column_view(flydsl_prepare_declined):
    """A backstop: where AITER's check declines FlyDSL's prepare although the
    build and the bucket choice expected it to serve, warm-up stops, rather
    than the Triton prepare reading the column view as rows."""
    pool, manager = build_captured("chunked")
    flydsl_prepare_declined()
    with pytest.raises(NotImplementedError, match="declines FlyDSL's prepare for this 64-token GDN prefill bucket"):
        replay_bucket(pool, manager, (4, 64), REPLAYS[(4, 64)], AiterCapturedChunkedPrefill, strided=True)


HEADS48 = DeltaNetGeometry(num_k_heads=4, num_v_heads=48, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)


@pytest.mark.parametrize("geometry", [GQA, HEADS48], ids=["gqa", "48-heads"])
def test_the_chunked_token_limit_is_where_aiters_own_check_stops(geometry):
    """The bucket choice's limit (`AiterGDNKernels.chunked_tokens_limit`) is the
    bucket length at which AITER's own check stops letting FlyDSL's prepare
    serve: asked of a v expanded to that many tokens, so nothing is allocated.
    48 heads don't divide 2**31, so the limit rounds up there."""
    from aiter.ops.flydsl import linear_attention_prefill_kernels as prepare_kernels

    if not gdn_kernels_aiter._flydsl_prepares(DEV):
        pytest.skip("AITER's own check declines FlyDSL's prepare on this GPU")
    _, manager = build(geometry)
    limit = manager._kernels.chunked_tokens_limit()
    hk, hv = geometry.num_k_heads, geometry.num_v_heads
    k = torch.empty(1, 1, hk, 128, dtype=torch.bfloat16, device=DEV)
    for tokens, serves in ((limit - 1, True), (limit, False)):
        v = torch.empty(1, 1, hv, 128, dtype=torch.bfloat16, device=DEV).expand(1, tokens, hv, 128)
        assert prepare_kernels.gdn_prepare_flydsl_supported(k, v) is serves, (tokens, limit)


def test_a_bucket_of_more_rows_than_the_pools_state_runs_the_sequential_kernel():
    """AITER 0.1.25's hidden-state stage requires ``initial_state.size(0) >=
    rows``, padding rows included. On an 8-slot pool (7 for requests) a
    16-row bucket takes the sequential kernel, through warm-up, capture and
    replays padded to 16 rows; an 8-row one keeps the chunked kernel."""
    pool, manager = build(max_slots=8)
    layouts = [
        [("a", 20), ("b", 9), ("c", 1), ("d", 30), ("e", 4)],  # 11 padding rows
        [("f", 64)],
        [("g", 3), ("h", 5), ("i", 7), ("j", 9), ("k", 11), ("l", 13), ("m", 15)],
    ]
    replay_bucket(pool, manager, (16, 64), layouts, AiterSequentialPrefill, max_slots=8)
    if chunked_unsupported() is None:
        pool, manager = build(max_slots=8)
        replay_bucket(pool, manager, (8, 64), layouts, AiterCapturedChunkedPrefill, max_slots=8)


def test_fp16_activations_warm_up_capture_and_replay_on_the_sequential_kernel():
    """The chunked stages are checked against a bucket's schedule for bf16 only;
    an fp16 deployment captures the sequential kernel, which takes both."""
    pool, manager = build(compute_dtype=torch.float16)
    assert not manager._kernels.chunked_capture
    replay_bucket(pool, manager, (4, 64), REPLAYS[(4, 64)], AiterSequentialPrefill,
                  dtype=torch.float16)


@pytest.mark.parametrize("flydsl", [True, False], ids=["flydsl", "sequential"])
def test_captured_decode_replays_with_slot_reuse(flydsl):
    bs = 4
    pool, manager = build()
    manager._kernels.flydsl_decode = flydsl
    w = weights()
    lease = SlotLease(slot=0, bucket=BucketKey("decode", bs=bs, num_tokens=bs))
    static = inputs(bs, seed=99)
    dummies = [f"__cg_{i}" for i in range(bs)]
    for rid in dummies:
        pool.ingest_request(rid)
    plan_step(pool, manager, [(rid, 1) for rid in dummies], walk="decode", lease=lease, capture=True)
    kernel = manager.current_plan()._kernel
    assert isinstance(kernel, FlyDSLDecode if flydsl else AiterSequentialDecode)
    graph, out = capture(lambda: run(manager, pool, static, w))
    torch.cuda.synchronize()

    state = pool.block("state", 0)
    # each request's prefill leaves a state; decode carries it from step to step
    live: list[str] = []
    for step, rows in enumerate([["a", "b"], ["a", "b", "c", "d"], ["d", "e"], ["e", "f", "a"]]):
        for rid in rows:
            if rid not in live:
                pool.ingest_request(rid)
                live.append(rid)
        for rid in list(live):
            if rid not in rows:
                pool.remove_request(rid)  # slot handed back, zeroed, reused
                live.remove(rid)
        rstep, ctx = plan_step(
            pool, manager, [(rid, 1) for rid in rows], walk="decode", lease=lease,
            padding=dummies[len(rows):], padding_span=1, resume=True,
        )
        slots = slots_of(pool, rows)
        for rid, slot in zip(rows, slots, strict=True):
            if not pool._slots[rid]["main"].has_state:
                # what a prefill would have left there
                state[slot].normal_(0, 0.1)
        x = inputs(bs, seed=step)
        for name, t in static.items():
            t.copy_(x[name])
        before = state.clone()
        graph.replay()
        torch.cuda.synchronize()
        check_rows(out, state, before, [(r, 1) for r in rows], slots, [True] * len(rows),
                   x, w, torch.float32, 128 ** -0.5)
        others = [s for s in range(MAX_SLOTS) if s not in slots and s != SINK_SLOT]
        assert torch.equal(state[others], before[others])
        pool.commit(rstep, ctx)


# --- a combined walk's step: decode rows beside prompts ---------------------------


@pytest.mark.parametrize("bucket", [False, True], ids=["eager", "bucket"])
def test_a_split_walks_mixed_step_matches_the_reference(bucket):
    """Decode rows that carry a state beside fresh prompts, in one step of a
    split walk: the decode kernel takes the leading one-token row, the prefill
    kernel the prompts and the one-token rows behind one. Each row matches the
    reference and no other slot moves. The bucket variant pads rows and tokens
    as a replay would."""
    split = CombinedSplit("mixed", prefill_walks=("prefill",))
    pool, manager = build(splits=(split,))
    w = weights()
    # a prefill leaves each decode row a state to carry
    first = [("d0", 5), ("d1", 7), ("d2", 3)]
    rstep, ctx = plan_step(pool, manager, first, walk="prefill")
    run(manager, pool, inputs(15, seed=7), w)
    pool.commit(rstep, ctx)

    rows = [("d0", 1), ("p0", 23), ("d1", 1), ("p1", 9), ("d2", 1)]
    real = sum(s for _, s in rows)
    lease, padding, width = None, (), real
    if bucket:
        lease = SlotLease(slot=0, bucket=BucketKey("mixed", bs=8, num_tokens=64))
        padding, width = tuple(f"__cg_{i}" for i in range(8 - len(rows))), 64
        for rid in padding:
            pool.ingest_request(rid)
    plan_step(pool, manager, rows, walk="mixed", lease=lease, padding=padding, resume=True)
    assert isinstance(manager.current_plan(), GDNMixedWrapper)
    # the decode rows kept their slots and states: the decode kernel takes the leading one, the prefill kernel
    # continues the two behind a prompt from theirs
    assert int(manager.current_plan()._idx["dec_mask"].sum()) == 1
    x = inputs(real, seed=8)
    xin = {n: torch.cat((t, torch.full_like(t[:width - real], 1e4))) for n, t in x.items()}
    state = pool.block("state", 0)
    before = state.clone()
    out = run(manager, pool, xin, w)
    torch.cuda.synchronize()
    slots = slots_of(pool, [r for r, _ in rows])
    carried = [r.startswith("d") for r, _ in rows]
    check_rows(out[:real], state, before, rows, slots, carried, x, w, torch.float32, 128 ** -0.5)
    others = [s for s in range(MAX_SLOTS) if s not in slots and s != SINK_SLOT]
    assert torch.equal(state[others], before[others])


QWEN35 = DeltaNetGeometry(num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)


def decode_run(n: int) -> list[tuple[str, int]]:
    return [(f"d{i}", 1) for i in range(n)]


# Steps of Qwen3.5's mixed bucket, decode rows first, as the engine orders a split walk's rows
MIXED_REPLAYS = [
    [("p0", 700), ("p1", 1), ("p2", 900), ("p3", 447)],  # no run; a one-token prompt among four
    [*decode_run(1), ("p0", 2047)],
    [*decode_run(37), ("p0", 1000), ("p1", 11)],  # 1048 of the bucket's 2048 tokens
    # a run past a chunk, and the most chunks the bucket holds: 5 + (2048 - 5) // 64 = 36
    [*decode_run(65), ("p0", 65), ("p1", 65), ("p2", 65), ("p3", 1788)],
    [*decode_run(123), ("p0", 64), ("p1", 129), ("p2", 1), ("p3", 1731)],
    [*decode_run(127), ("p0", 1921)],  # the capture's own layout, on live rows
]


MIXED_SLOTS, MIXED_ROWS, MIXED_TOKENS = 129, 128, 2048


def capture_mixed_bucket():
    """Qwen3.5's mixed bucket as the runner captures it on the chunked kernel:
    128 rows and 2048 tokens on 129 slots, captured on `decode_rows_then_prompt`
    (127 one-token rows and a 1921-token prompt), its inputs column views of one
    fused projection as the model's are. A step holds at most 4 prompt rows
    (``max_rows_in_combined``), so the chunked half plans 5 rows on one bucket
    schedule: the decode run as one sequence on the sink, then the prompts. The
    bucket captures only because a mixed step fills it (`note_capture_buckets`);
    past 512 tokens it would run eagerly otherwise. Returns the pool, the
    manager, the weights, ``plan(rows)``, which plans ``rows`` on the bucket
    (padded with its dummy rows, each row the pool holds keeping its slot), and
    ``replay(x)``, which replays it on ``x`` and returns the output."""
    if (why := chunked_unsupported(QWEN35)) is not None:
        pytest.skip(f"production captures the sequential kernel here: {why}")
    bs, tokens = MIXED_ROWS, MIXED_TOKENS
    split = CombinedSplit("mixed", prefill_walks=("prefill_text",))
    pool, manager = build(
        QWEN35, max_slots=MIXED_SLOTS, splits=(split,), max_rows_in_combined={"prefill_text": 4},
    )
    bucket = BucketKey("mixed", bs=bs, num_tokens=tokens)
    config = PackedAcceleratorGraphConfig(
        capture_graph_walk="mixed", capture_token_lengths=[tokens], make_node_input=None,
        token_layout=decode_rows_then_prompt,
    )
    spec = CGSlotSpec(bucket, 0, config)
    manager.note_capture_buckets([spec], lambda spec: tokens)
    assert manager.can_capture_step(LinearAttnStep(), spec)
    manager.build_accelerator_graph_buffers([spec], max_bs=bs, max_seq_len=tokens)

    w = weights(QWEN35)
    lease = SlotLease(slot=0, bucket=bucket)
    static = fused_views(inputs(tokens, QWEN35, seed=99))
    dummies = [f"__cg_{i}" for i in range(bs)]
    for rid in dummies:
        pool.ingest_request(rid)
    plan_step(pool, manager, list(zip(dummies, decode_rows_then_prompt(tokens, bs), strict=True)),
              walk="mixed", lease=lease, capture=True)
    wrapper = manager.current_plan()
    assert isinstance(wrapper, GDNMixedWrapper)
    assert type(wrapper.halves[1]._kernel) is AiterCapturedChunkedPrefill
    graph, out = capture(lambda: run(manager, pool, static, w))
    torch.cuda.synchronize()

    def plan(rows):
        return plan_step(pool, manager, rows, walk="mixed", lease=lease, padding=dummies[len(rows):], resume=True)

    def replay(x):
        for name, t in static.items():
            t.copy_(x[name])
        graph.replay()
        return out

    return pool, manager, w, plan, replay


def test_a_captured_mixed_bucket_replays_decode_runs_it_never_saw():
    """Qwen3.5's mixed bucket (`capture_mixed_bucket`): decode runs of 0 to
    127 rows beside up to four prompts, one step at the most chunks the bucket
    holds, replay with an eager prefill between them; each row matches the
    reference, no other slot moves and the tail stays zero."""
    pool, manager, w, plan, replay = capture_mixed_bucket()
    state = pool.block("state", 0)
    for step, rows in enumerate(MIXED_REPLAYS):
        # an eager prefill leaves each decode row a state to carry
        prompts = [(rid, 2 + i % 5) for i, (rid, _) in enumerate(rows) if rid.startswith("d")]
        if prompts:
            rstep, ctx = plan_step(pool, manager, prompts, walk="prefill_text")
            run(manager, pool, inputs(sum(s for _, s in prompts), QWEN35, seed=100 + step), w)
            pool.commit(rstep, ctx)
        rstep, ctx = plan(rows)
        carried = [r.startswith("d") for r, _ in rows]
        # the decode rows carry their states, so they are the run the decode half takes
        assert int(manager.current_plan()._idx["dec_mask"].sum()) == sum(carried)
        x = inputs(MIXED_TOKENS, QWEN35, seed=step)
        before = state.clone()
        out = replay(x)
        torch.cuda.synchronize()
        real = sum(s for _, s in rows)
        live = slots_of(pool, [r for r, _ in rows])
        check_rows(out, state, before, rows, live, carried, x, w, torch.float32, 128 ** -0.5)
        assert torch.equal(out[real:], torch.zeros_like(out[real:])), "tail must be zero"
        others = [s for s in range(MIXED_SLOTS) if s not in live and s != SINK_SLOT]
        assert torch.equal(state[others], before[others])
        pool.commit(rstep, ctx)
        for rid, _ in rows:
            pool.remove_request(rid)


# A prompt prefilled over five steps, as chunked prefill splits a long one: on its own walk's eager kernel and on
# the captured mixed bucket's chunked half, beside decode rows and a fresh prompt
CARRIED_STEPS = [
    ("prefill_text", [("c", 300), ("d0", 3), ("d1", 4), ("d2", 2)]),
    ("mixed", [*decode_run(3), ("c", 700), ("p0", 40)]),
    ("prefill_text", [("c", 129)]),
    ("mixed", [*decode_run(3), ("c", 1500), ("p1", 9)]),
    ("prefill_text", [("c", 64)]),
]


def test_a_prompt_carries_its_state_through_eager_steps_and_captured_mixed_ones():
    """Each step's rows match the reference from the state the step before
    left: the captured chunked half continues a prompt from its slot, and the
    eager kernel continues from what a replay left. No other slot moves."""
    pool, manager, w, plan, replay = capture_mixed_bucket()
    state = pool.block("state", 0)
    held: set[str] = set()
    for step, (walk, rows) in enumerate(CARRIED_STEPS):
        carried = [rid in held for rid, _ in rows]
        if walk == "mixed":
            rstep, ctx = plan(rows)
            assert int(manager.current_plan()._idx["dec_mask"].sum()) == 3
            x = inputs(MIXED_TOKENS, QWEN35, seed=step)
        else:
            rstep, ctx = plan_step(pool, manager, rows, walk=walk, resume=True)
            x = inputs(sum(s for _, s in rows), QWEN35, seed=step)
        before = state.clone()
        out = replay(x) if walk == "mixed" else run(manager, pool, x, w)
        torch.cuda.synchronize()
        live = slots_of(pool, [r for r, _ in rows])
        check_rows(out, state, before, rows, live, carried, x, w, torch.float32, 128 ** -0.5)
        others = [s for s in range(MIXED_SLOTS) if s not in live and s != SINK_SLOT]
        assert torch.equal(state[others], before[others])
        pool.commit(rstep, ctx)
        held.update(rid for rid, _ in rows)
