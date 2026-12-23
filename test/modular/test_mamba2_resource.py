"""The Mamba-2 resource on the recurrent state pool: the plan is a narrow of
the pool's addressing, the step kernel advances each row's slot in place and
agrees with the sequential scan, prefill scatters its final state so a decode
step continues from it, and padding rows leave live slots alone.

The torch reference path runs on CPU; the Triton kernel is checked against it
on a GPU when one is present (Nemotron-H's geometry among the cases).
"""
import pytest
import torch

from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.linear_attn.base import LinearAttnManager
from mstar.engine.resources.linear_attn.config import LinearAttnConfig, LinearAttnSpec, LinearAttnVariant
from mstar.engine.resources.linear_attn.mamba2 import Mamba2Manager, Mamba2Plan
from mstar.engine.resources.linear_attn.mamba2_kernels import (
    PAD_SLOT_ID,
    mamba2_scan,
    mamba2_scan_batched,
    mamba2_scan_chunked_torch,
    mamba2_scan_sequential,
    mamba2_state_update,
    mamba2_state_update_torch,
)
from mstar.engine.resources.recurrent.config import (
    Mamba2Geometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import NO_SLOT, SINK_SLOT, RecurrentStatePool
from mstar.engine.resources.step import Segment, StepContext

POOL, MAMBA = "mamba_state", "mamba"
GEOM = Mamba2Geometry(num_heads=4, head_dim=8, state_size=16, n_groups=2, conv_kernel_size=4)
NUM_LAYERS = 2


def pool_spec(max_slots=8, disable_sink_slot=False) -> RecurrentStateSpec:
    return RecurrentStateSpec(
        POOL, {"llm"},
        RecurrentStateConfig(
            num_layers=NUM_LAYERS, blocks=GEOM.to_blocks(), max_slots=max_slots,
            disable_sink_slot=disable_sink_slot,
        ),
    )


def build(device="cpu", disable_sink_slot=False):
    info = EngineResourceInfo(device=torch.device(device))
    pool = RecurrentStatePool.build(pool_spec(disable_sink_slot=disable_sink_slot), info)
    manager = LinearAttnManager.build(
        LinearAttnSpec(MAMBA, {"llm"}, LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.MAMBA2)),
        EngineResourceInfo(
            device=torch.device(device),
            dependencies={POOL: pool_spec(disable_sink_slot=disable_sink_slot)},
        ),
    )
    return pool, manager


def ctx(rids, walk="decode") -> StepContext:
    return StepContext(request_ids=rids, graph_walk=walk, slot=0, capture=False)


def steps(rids, spans):
    segs = tuple(Segment(rid, "main", span) for rid, span in zip(rids, spans, strict=True))
    return RecurrentStep(segments=segs), segs


def plan(pool, manager, rids, spans, walk="decode", ingest=True):
    """admit + plan both resources for one step, the way the runner does. ``ingest``
    opens the rows' requests first, which the worker does once per request."""
    from mstar.engine.resources.linear_attn.config import LinearAttnStep

    rstep, segs = steps(rids, spans)
    c = ctx(rids, walk)
    if ingest:
        for rid in rids:
            pool.ingest_request(rid)
    assert pool.admit(rstep, c).ok
    c.plan_results[POOL] = pool.plan(rstep, c)
    manager.plan(LinearAttnStep(segments=segs), c)
    return rstep, c


def params(device="cpu", gen=None):
    g = gen or torch.Generator().manual_seed(0)
    h = GEOM.num_heads
    return dict(
        a_log=torch.randn(h, generator=g).to(device),
        d=torch.randn(h, generator=g).to(device),
        dt_bias=torch.randn(h, generator=g).to(device),
    )


def inputs(rows, seq=1, device="cpu", gen=None, dtype=torch.float32):
    g = gen or torch.Generator().manual_seed(1)
    n = rows * seq
    return (
        torch.randn(n, GEOM.num_heads, GEOM.head_dim, generator=g).to(device, dtype),
        torch.randn(n, GEOM.num_heads, generator=g).to(device, dtype),
        torch.randn(n, GEOM.n_groups, GEOM.state_size, generator=g).to(device, dtype),
        torch.randn(n, GEOM.n_groups, GEOM.state_size, generator=g).to(device, dtype),
    )


def test_build_dispatches_on_the_variant_and_reads_the_geometry():
    pool, manager = build()
    assert isinstance(manager, Mamba2Manager)
    assert manager.geometry == GEOM and manager.num_layers == NUM_LAYERS
    assert manager.state_dtype is torch.float32 and manager.depends_on() == {POOL}
    assert pool.block("ssm", 1).shape == (8, 4, 8, 16) and pool.block("conv", 0).shape == (8, GEOM.conv_dim, 3)


def test_a_state_in_the_engine_dtype_reaches_the_manager_as_the_pool_stores_it():
    spec = RecurrentStateSpec(POOL, {"llm"}, RecurrentStateConfig(
        num_layers=NUM_LAYERS, blocks=GEOM.to_blocks(state_dtype=None), max_slots=8,
    ))
    info = EngineResourceInfo(device=torch.device("cpu"), compute_dtype=torch.float16, dependencies={POOL: spec})
    pool = RecurrentStatePool.build(spec, info)
    manager = LinearAttnManager.build(
        LinearAttnSpec(MAMBA, {"llm"}, LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.MAMBA2)),
        info,
    )
    assert manager.state_dtype is pool.block("ssm", 0).dtype is torch.float16


def test_plan_is_a_narrow_of_the_pools_addressing():
    pool, manager = build()
    _, c = plan(pool, manager, ["a", "b", "c"], [1, 1, 1])
    p = manager.current_plan("main")
    assert p.is_decode and p.num_rows == 3 and p.spans == (1, 1, 1)
    assert p.slots.tolist() == c.plan_results[POOL]["main"].slot_indices[:3].tolist()
    assert p.has_state.tolist() == [False, False, False]  # fresh slots read as zeros
    assert len(set(p.slots.tolist())) == 3 and SINK_SLOT not in p.slots.tolist()
    with pytest.raises(KeyError, match="no plan for label"):
        manager.current_plan("other")


def test_step_matches_scan_and_persists_in_the_pool():
    pool, manager = build()
    prm = params()
    rids = ["a", "b"]
    x1, dt1, b1, c1 = inputs(2, gen=torch.Generator().manual_seed(2))
    x2, dt2, b2, c2 = inputs(2, gen=torch.Generator().manual_seed(3))
    rstep, c = plan(pool, manager, rids, [1, 1])
    layer = pool.block("ssm", 0)
    y1 = manager.run(x1, dt1, b1, c1, layer, prm["a_log"], prm["d"], prm["dt_bias"])
    pool.commit(rstep, c)
    rstep, c = plan(pool, manager, rids, [1, 1], ingest=False)
    assert manager.current_plan().has_state.tolist() == [True, True]
    y2 = manager.run(x2, dt2, b2, c2, layer, prm["a_log"], prm["d"], prm["dt_bias"])
    slots = manager.current_plan().slots.tolist()

    a = -torch.exp(prm["a_log"])
    for row in range(2):
        y_ref, s_ref = mamba2_scan(
            torch.stack([x1[row], x2[row]]), torch.stack([dt1[row], dt2[row]]), a,
            torch.stack([b1[row], b2[row]]), torch.stack([c1[row], c2[row]]), None,
            d=prm["d"], dt_bias=prm["dt_bias"],
        )
        torch.testing.assert_close(torch.stack([y1[row], y2[row]]), y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(layer[slots[row]], s_ref, atol=1e-5, rtol=1e-5)
    # the other layer's block was never touched
    assert pool.block("ssm", 1).abs().sum() == 0


def test_prefill_then_decode_continues_from_the_scattered_state():
    pool, manager = build()
    prm = params()
    seq = 5
    x, dt, b, c = inputs(1, seq=seq, gen=torch.Generator().manual_seed(4))
    xd, dtd, bd, cd = inputs(1, gen=torch.Generator().manual_seed(5))
    layer = pool.block("ssm", 0)
    rstep, ctx_ = plan(pool, manager, ["a"], [seq], walk="prefill_text")
    assert not manager.current_plan().is_decode
    y_pre = manager.run(x, dt, b, c, layer, prm["a_log"], prm["d"], prm["dt_bias"])
    pool.commit(rstep, ctx_)
    rstep, ctx_ = plan(pool, manager, ["a"], [1], ingest=False)
    y_dec = manager.run(xd, dtd, bd, cd, layer, prm["a_log"], prm["d"], prm["dt_bias"])

    a = -torch.exp(prm["a_log"])
    y_ref, s_ref = mamba2_scan(
        torch.cat([x, xd]), torch.cat([dt, dtd]), a, torch.cat([b, bd]), torch.cat([c, cd]), None,
        d=prm["d"], dt_bias=prm["dt_bias"],
    )
    torch.testing.assert_close(torch.cat([y_pre, y_dec]), y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(layer[manager.current_plan().slots[0]], s_ref, atol=1e-5, rtol=1e-5)


def test_padding_rows_leave_live_slots_alone():
    """A row addressing the sink absorbs its write; a NO_SLOT row is skipped
    and produces zeros; live rows are unaffected either way."""
    prm = params()
    x, dt, b, c = inputs(3, gen=torch.Generator().manual_seed(6))
    a = -torch.exp(prm["a_log"])
    state = torch.randn(4, GEOM.num_heads, GEOM.head_dim, GEOM.state_size)
    ref_state = state.clone()
    live_only = mamba2_state_update(
        x[:1].clone(), dt[:1], a, b[:1], c[:1], ref_state, torch.tensor([2], dtype=torch.int32),
        d=prm["d"], dt_bias=prm["dt_bias"],
    )
    out = mamba2_state_update(
        x.clone(), dt, a, b, c, state, torch.tensor([2, SINK_SLOT, PAD_SLOT_ID], dtype=torch.int32),
        d=prm["d"], dt_bias=prm["dt_bias"],
    )
    torch.testing.assert_close(out[0], live_only[0])
    torch.testing.assert_close(state[2], ref_state[2])
    torch.testing.assert_close(state[1], ref_state[1])   # untouched slot
    torch.testing.assert_close(state[3], ref_state[3])
    assert out[2].abs().sum() == 0                          # NO_SLOT row: skipped


def test_prefill_no_slot_row_keeps_later_rows_aligned():
    """A NO_SLOT row in a prefill batch is skipped, reads as zeros, and still
    consumes its tokens, so the rows after it read their own."""
    _, manager = build()
    prm = params()
    spans = (3, 2, 4)
    x, dt, b, c = inputs(1, seq=sum(spans), gen=torch.Generator().manual_seed(8))
    layer = torch.zeros(4, GEOM.num_heads, GEOM.head_dim, GEOM.state_size)
    manager._current = {"main": Mamba2Plan(
        slots=torch.tensor([1, NO_SLOT, 2], dtype=torch.int32),
        has_state=torch.zeros(3, dtype=torch.bool),
        spans=spans, num_rows=3,
    )}
    out = manager.run(x, dt, b, c, layer, prm["a_log"], prm["d"], prm["dt_bias"], label="main")

    a = -torch.exp(prm["a_log"])
    y_last, s_last = mamba2_scan(x[5:], dt[5:], a, b[5:], c[5:], None, d=prm["d"], dt_bias=prm["dt_bias"])
    torch.testing.assert_close(out[5:], y_last)
    torch.testing.assert_close(layer[2], s_last)
    assert out[3:5].abs().sum() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="conv kernels need a GPU")
@pytest.mark.parametrize("walk,span", [("decode", 1), ("prefill_text", 3)])
def test_conv_updates_slot_zero_with_the_sink_off(walk, span):
    """With the sink off, slot 0 is a live request's; the conv kernels must not
    take it for the null slot and skip it."""
    pool, manager = build("cuda", disable_sink_slot=True)
    _, c = plan(pool, manager, ["a"], [span], walk=walk)
    assert c.plan_results[POOL]["main"].slot_indices[0].item() == 0
    conv_dim, width = GEOM.conv_dim, GEOM.conv_kernel_size
    x = torch.randn(span, conv_dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(conv_dim, width, device="cuda", dtype=torch.bfloat16)
    conv_layer = pool.block("conv", 0)
    newest = x[-1].clone()  # the decode kernel writes its output over x
    manager.run_conv(x, conv_layer, weight, activation=None, label="main")
    # the window's last tap is the newest token
    torch.testing.assert_close(conv_layer[0, :, -1], newest)


def test_dt_clamp_applies_after_softplus():
    prm = params()
    x, dt, b, c = inputs(1, gen=torch.Generator().manual_seed(7))
    a = -torch.exp(prm["a_log"])
    s1 = torch.zeros(1, GEOM.num_heads, GEOM.head_dim, GEOM.state_size)
    s2 = s1.clone()
    slots = torch.tensor([0], dtype=torch.int32)
    y_open = mamba2_state_update_torch(x, dt, a, b, c, s1, slots, d=prm["d"], dt_bias=prm["dt_bias"])
    y_clamped = mamba2_state_update_torch(
        x, dt, a, b, c, s2, slots, d=prm["d"], dt_bias=prm["dt_bias"], time_step_limit=(0.0, 0.01),
    )
    assert not torch.allclose(y_open, y_clamped)
    tiny = torch.nn.functional.softplus(dt.float() + prm["dt_bias"]).clamp(max=0.01)
    exp = torch.zeros_like(s2)
    exp = exp * torch.exp(tiny * a)[..., None, None] + (tiny[..., None] * x.float())[..., None] * \
        b.float().repeat_interleave(GEOM.num_heads // GEOM.n_groups, dim=1)[:, :, None, :]
    torch.testing.assert_close(s2, exp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs a GPU")
@pytest.mark.parametrize("geom,rows,dtype", [
    (GEOM, 5, torch.float32),
    (GEOM, 3, torch.bfloat16),
    # Nemotron-H: 128 heads x 80, state 128, 8 groups (head_dim is not a power of two)
    (Mamba2Geometry(num_heads=128, head_dim=80, state_size=128, n_groups=8, conv_kernel_size=4), 16, torch.bfloat16),
])
def test_triton_step_matches_torch_reference(geom, rows, dtype):
    torch.manual_seed(0)
    dev = "cuda"
    h, p, n, g = geom.num_heads, geom.head_dim, geom.state_size, geom.n_groups
    x = torch.randn(rows, h, p, device=dev, dtype=dtype)
    dt = torch.randn(rows, h, device=dev, dtype=dtype)
    b = torch.randn(rows, g, n, device=dev, dtype=dtype)
    c = torch.randn(rows, g, n, device=dev, dtype=dtype)
    a_log, d, dt_bias = (torch.randn(h, device=dev) for _ in range(3))
    a = -torch.exp(a_log)
    max_slots = rows + 4
    state = torch.randn(max_slots, h, p, n, device=dev)
    ref_state = state.clone()
    # rows in scrambled slots, one on the sink, one skipped
    slots = torch.randperm(max_slots - 1, device=dev)[:rows].to(torch.int32) + 1
    slots[1] = SINK_SLOT
    slots[-1] = PAD_SLOT_ID
    out = mamba2_state_update(x, dt, a, b, c, state, slots, d=d, dt_bias=dt_bias, time_step_limit=(0.0, 5.0))
    # The oracle's einsums are fp32 matmuls, which the engine's process-wide
    # 'high' matmul precision runs as TF32 (NVIDIA) or XF32 (AMD); keep the
    # oracle exact so the comparison measures the kernel.
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        ref = mamba2_state_update_torch(
            x, dt, a, b, c, ref_state, slots, d=d, dt_bias=dt_bias, time_step_limit=(0.0, 5.0),
        )
    finally:
        torch.set_float32_matmul_precision(precision)
    tol = dict(atol=2e-2, rtol=2e-2) if dtype is torch.bfloat16 else dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, ref, **tol)
    live = [i for i in range(rows) if slots[i] not in (SINK_SLOT, PAD_SLOT_ID)]
    torch.testing.assert_close(state[slots[live].long()], ref_state[slots[live].long()], atol=1e-4, rtol=1e-4)
    untouched = [s for s in range(1, max_slots) if s not in slots.tolist()]
    torch.testing.assert_close(state[untouched], ref_state[untouched])


@pytest.mark.parametrize("seq_len", [0, 1, 17, 64, 130])
@pytest.mark.parametrize("has_init", [False, True])
def test_chunked_torch_scan_matches_sequential(seq_len, has_init):
    torch.manual_seed(seq_len * 10 + int(has_init))
    h, p, g, n = GEOM.num_heads, GEOM.head_dim, GEOM.n_groups, GEOM.state_size
    x = torch.randn(seq_len, h, p) * 0.2
    dt = torch.randn(seq_len, h) * 0.5
    b = torch.randn(seq_len, g, n) * 0.2
    c = torch.randn(seq_len, g, n) * 0.2
    a = -torch.exp(torch.randn(h) * 0.5 - 1.0)
    d = torch.randn(h) * 0.1
    dt_bias = torch.randn(h) * 0.5 - 2.0
    h0 = torch.randn(h, p, n) * 0.1 if has_init else None

    y_ref, s_ref = mamba2_scan_sequential(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)
    y_chk, s_chk = mamba2_scan_chunked_torch(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)
    y_api, s_api = mamba2_scan(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)

    torch.testing.assert_close(y_chk, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_chk, s_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(y_api, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_api, s_ref, atol=1e-4, rtol=1e-4)


def test_mamba2_snapshot_save_and_restore_matches_cold_scan():
    """Saving SSM + conv snapshots at a page boundary and resuming a suffix from the
    snapshot slot reproduces the full cold scan identically."""
    from mstar.engine.resources.recurrent.pool import SnapshotTarget

    torch.manual_seed(42)
    pool, manager = build("cpu")
    manager.bind_dependencies({POOL: pool})
    prm = params("cpu")
    total_len = 40
    snap_offset = 32
    x_full, dt_full, b_full, c_full = inputs(1, seq=total_len)

    # Cold reference over all 40 tokens.
    a = -torch.exp(prm["a_log"].float())
    y_cold, s_cold = mamba2_scan_sequential(
        x_full, dt_full, a, b_full, c_full, None, d=prm["d"], dt_bias=prm["dt_bias"],
    )

    # Run a 40-token step on slot 1 while writing a snapshot at offset 32 into slot 5.
    ssm_layer = pool.block("ssm", 0)
    manager._current["main"] = Mamba2Plan(
        slots=torch.tensor([1], dtype=torch.int32),
        has_state=torch.tensor([False]),
        spans=(total_len,),
        num_rows=1,
        snapshots=(SnapshotTarget(row=0, offset=snap_offset, slot=5),),
    )
    y_pass1 = manager.run(x_full, dt_full, b_full, c_full, ssm_layer, **prm, label="main")
    torch.testing.assert_close(y_pass1, y_cold, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ssm_layer[1], s_cold, atol=1e-4, rtol=1e-4)

    # Restore snapshot slot 5 into slot 2 and run only the remaining 8 suffix tokens.
    ssm_layer[2].copy_(ssm_layer[5])
    manager._current["main"] = Mamba2Plan(
        slots=torch.tensor([2], dtype=torch.int32),
        has_state=torch.tensor([True]),
        spans=(total_len - snap_offset,),
        num_rows=1,
    )
    y_suffix = manager.run(
        x_full[snap_offset:], dt_full[snap_offset:], b_full[snap_offset:], c_full[snap_offset:],
        ssm_layer, **prm, label="main",
    )
    torch.testing.assert_close(y_suffix, y_cold[snap_offset:], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ssm_layer[2], s_cold, atol=1e-4, rtol=1e-4)

    # Verify conv tail snapshot at offset 32 (width = conv_kernel_size - 1 = 3).
    conv_layer = pool.block("conv", 0)
    conv_x = torch.randn(total_len, GEOM.conv_dim)
    manager._save_conv_snapshots(
        conv_x, conv_layer, [0, total_len], (SnapshotTarget(row=0, offset=snap_offset, slot=5),), {},
    )
    expected_tail = conv_x[snap_offset - 3 : snap_offset].transpose(0, 1).to(conv_layer.dtype)
    torch.testing.assert_close(conv_layer[5], expected_tail)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="batched Triton SSD scan needs a GPU")
def test_mamba2_batched_uneven_scan_matches_sequential_cuda():
    torch.manual_seed(0)
    dev, dtype = "cuda", torch.bfloat16
    h, p, g, n = 16, 64, 4, 32
    a = -torch.exp(torch.randn(h, device=dev) * 0.5 - 1.0)
    d = torch.randn(h, device=dev, dtype=dtype) * 0.1
    dt_bias = torch.randn(h, device=dev) * 0.5 - 2.0
    spans = [17, 64, 33, 45]
    max_len = max(spans)

    xb = torch.zeros(len(spans), max_len, h, p, device=dev, dtype=dtype)
    dtb = torch.full((len(spans), max_len, h), -1e4, device=dev, dtype=dtype)
    bb = torch.zeros(len(spans), max_len, g, n, device=dev, dtype=dtype)
    cb = torch.zeros(len(spans), max_len, g, n, device=dev, dtype=dtype)
    h0b = torch.randn(len(spans), h, p, n, device=dev, dtype=torch.float32) * 0.1
    refs = []
    for i, span in enumerate(spans):
        xi = torch.randn(span, h, p, device=dev, dtype=dtype) * 0.2
        dti = torch.randn(span, h, device=dev, dtype=dtype) * 0.5
        bi = torch.randn(span, g, n, device=dev, dtype=dtype) * 0.2
        ci = torch.randn(span, g, n, device=dev, dtype=dtype) * 0.2
        refs.append(mamba2_scan_sequential(xi, dti, a, bi, ci, h0b[i], d=d, dt_bias=dt_bias))
        xb[i, :span], dtb[i, :span], bb[i, :span], cb[i, :span] = xi, dti, bi, ci

    res = mamba2_scan_batched(xb, dtb, a, bb, cb, h0b, d=d, dt_bias=dt_bias)
    if res is None:
        pytest.skip("fused mamba_chunk_scan_combined kernel not installed")
    yb, sb = res
    for i, (span, (y_ref, s_ref)) in enumerate(zip(spans, refs, strict=True)):
        torch.testing.assert_close(yb[i, :span].float(), y_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(sb[i].float(), s_ref.float(), atol=2e-2, rtol=2e-2)


def test_plan_uses_host_addressing_without_device_readback(monkeypatch):
    """Mamba2Plan carries host_slots / host_has_state off RecurrentAddressing so
    prefill scan never calls .tolist() on the device tensors."""
    pool, manager = build()
    prm = params()
    rstep, c = plan(pool, manager, ["a", "b"], [3, 4], walk="prefill_text")
    p = manager.current_plan("main")
    assert p.host_slots == tuple(p.slots.tolist())
    assert p.host_has_state == tuple(p.has_state.tolist())

    # Guard that .tolist() is not touched on p.slots or p.has_state during prefill scan.
    def _forbid_tolist(*args, **kwargs):
        raise AssertionError("Mamba2Manager._scan_rows must not read device slots back via .tolist()")

    x, dt, b, c_in = inputs(1, seq=7, gen=torch.Generator().manual_seed(9))
    layer = pool.block("ssm", 0)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbid_tolist)
    y = manager.run(x, dt, b, c_in, layer, prm["a_log"], prm["d"], prm["dt_bias"])
    assert y.shape == x.shape
    pool.commit(rstep, c)


def test_mamba2_varlen_layout_and_view():
    """mamba2_varlen_layout packs chunk boundaries and snapshots with fixed capture capacity."""
    from mstar.engine.resources.linear_attn.mamba2_kernels import (
        MAMBA2_PREFILL_CHUNK,
        mamba2_static_chunks,
        mamba2_varlen_layout,
        mamba2_varlen_view,
    )

    spans = [150, 0, 128, 17]
    snaps = [(0, 48, 7), (0, 128, 8), (2, 128, 9)]
    raw = mamba2_varlen_layout(
        spans, num_tokens=384, chunk=MAMBA2_PREFILL_CHUNK, snapshots=snaps, null_slot_id=SINK_SLOT,
    )
    cap = mamba2_static_chunks(len(spans), 384, MAMBA2_PREFILL_CHUNK, has_snapshots=True)
    assert len(raw) == (3 * 4 + 2) + 4 * 4 + 2 * cap

    view = mamba2_varlen_view(torch.tensor(raw, dtype=torch.int32), len(spans), has_snapshots=True)
    assert view.num_chunks == cap
    assert view.cu_seqlens.tolist() == [0, 150, 150, 278, 295]
    assert view.last_chunk_indices.tolist() == [2, 2, 3, 4]
    assert view.final_chunk_indices.tolist() == [2, -1, 3, 4]
    # Row 0 splits at 48, 128, 150. Row 2 is [150, 278), row 3 is [278, 295), and tail chunks are 0-len.
    assert view.cu_chunk_seqlens[:6].tolist() == [0, 48, 128, 150, 278, 295]
    assert all(x == 295 for x in view.cu_chunk_seqlens[6:].tolist())
    assert view.seq_idx[:5].tolist() == [0, 0, 0, 2, 3]
    assert view.snap_chunk_idx.tolist() == [0, 1, -1, -1, 3, -1, -1, -1]
    assert view.snap_slot.tolist() == [7, 8, SINK_SLOT, SINK_SLOT, 9, SINK_SLOT, SINK_SLOT, SINK_SLOT]


def test_mamba2_can_capture_step_rejects_small_snapshot_page():
    """Prefill capture declines when prefix caching uses pages smaller than conv_width."""
    from types import SimpleNamespace

    from mstar.engine.resources.linear_attn.config import LinearAttnStep

    geom = Mamba2Geometry(num_heads=4, head_dim=8, state_size=8, n_groups=2, conv_kernel_size=4)
    mgr = Mamba2Manager(
        config=LinearAttnConfig(variant="mamba2", recurrent_state="mamba_state"),
        geometry=geom,
        num_layers=1,
        state_dtype=torch.float32,
        has_sink=True,
        device=torch.device("cuda"),
    )
    prefill = LinearAttnStep(segments=(Segment("r1", "main", 32),))
    decode = LinearAttnStep(segments=(Segment("r1", "main", 1),))

    mgr._pool = SimpleNamespace(
        config=SimpleNamespace(prefix_slots=8),
        keyed_walks=lambda label: frozenset({"predict"}),
        chunk_alignment=2,
    )
    assert mgr.can_capture_step(prefill) is False
    assert mgr.can_capture_step(decode) is True

    mgr._pool = SimpleNamespace(
        config=SimpleNamespace(prefix_slots=8),
        keyed_walks=lambda label: frozenset({"predict"}),
        chunk_alignment=16,
    )
    assert mgr.can_capture_step(prefill) is True

    # Without a sink slot, padded snapshot indices would be negative.
    mgr_no_sink = Mamba2Manager(
        config=LinearAttnConfig(variant="mamba2", recurrent_state="mamba_state"),
        geometry=geom,
        num_layers=1,
        state_dtype=torch.float32,
        has_sink=False,
        device=torch.device("cuda"),
    )
    mgr_no_sink._pool = mgr._pool
    assert mgr_no_sink.can_capture_step(prefill) is False
    assert mgr_no_sink.can_capture_step(decode) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton varlen Mamba-2 prefill needs a GPU")
def test_mamba2_varlen_prefill_matches_sequential_and_captures_cuda_graph():
    """Triton varlen prefill matches sequential reference (with initial states, mid-chunk & chunk-end
    snapshots, and padding rows) and replays accurately inside a captured CUDA graph."""
    from mstar.engine.resources.linear_attn.mamba2_kernels import (
        MAMBA2_PREFILL_CHUNK,
        mamba2_varlen_layout,
        mamba2_varlen_prefill,
        mamba2_varlen_view,
    )

    torch.manual_seed(0)
    dev, dtype = "cuda", torch.bfloat16
    # TLP exact geometry: 96 heads x 80 head_dim (non-power-of-2), 8 groups, state_size=128.
    h, p, g, n = 96, 80, 8, 128
    a = -torch.exp(torch.randn(h, device=dev) * 0.5 - 1.0)
    d = torch.randn(h, device=dev, dtype=dtype) * 0.1
    dt_bias = torch.randn(h, device=dev) * 0.5 - 2.0

    bucket_tokens = 384
    bs = 4
    max_slots = 16
    x_buf = torch.zeros(bucket_tokens, h, p, device=dev, dtype=dtype)
    dt_buf = torch.zeros(bucket_tokens, h, device=dev, dtype=dtype)
    b_buf = torch.zeros(bucket_tokens, g, n, device=dev, dtype=dtype)
    c_buf = torch.zeros(bucket_tokens, g, n, device=dev, dtype=dtype)
    slots_buf = torch.zeros(bs, dtype=torch.int32, device=dev)
    has_state_buf = torch.zeros(bs, dtype=torch.bool, device=dev)
    pool = torch.zeros(max_slots, h, p, n, device=dev, dtype=torch.float32)

    cap_layout = mamba2_varlen_layout(
        [96, 96, 96, 96], num_tokens=bucket_tokens, chunk=MAMBA2_PREFILL_CHUNK, snapshots=(), null_slot_id=SINK_SLOT,
    )
    layout_buf = torch.tensor(cap_layout, dtype=torch.int32, device=dev)
    varlen = mamba2_varlen_view(layout_buf, bs, chunk=MAMBA2_PREFILL_CHUNK, has_snapshots=True)

    # Warmup + capture one CUDA graph over static buffers.
    out_buf = mamba2_varlen_prefill(
        x_buf, dt_buf, a, b_buf, c_buf, pool, slots_buf, has_state_buf, varlen,
        d=d, dt_bias=dt_bias, null_slot_id=SINK_SLOT,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = mamba2_varlen_prefill(
            x_buf, dt_buf, a, b_buf, c_buf, pool, slots_buf, has_state_buf, varlen,
            d=d, dt_bias=dt_bias, null_slot_id=SINK_SLOT,
        )

    # Replay with uneven spans, a 0-span padding row, mixed has_state, and mid-chunk (48, 144) + chunk-end (128) snaps.
    spans = [160, 17, 128, 0]
    row_slots = [1, 2, 3, SINK_SLOT]
    row_has_state = [False, True, True, False]
    snaps = [(0, 48, 10), (0, 144, 11), (2, 128, 12)]

    pool.zero_()
    init_states = [None, torch.randn(h, p, n, device=dev) * 0.1, torch.randn(h, p, n, device=dev) * 0.1, None]
    for r, h0 in enumerate(init_states):
        if h0 is not None:
            pool[row_slots[r]].copy_(h0)

    x_buf.zero_()
    dt_buf.zero_()
    b_buf.zero_()
    c_buf.zero_()
    refs = []
    pos = 0
    for r, span in enumerate(spans):
        if span == 0:
            refs.append(None)
            continue
        xr = torch.randn(span, h, p, device=dev, dtype=dtype) * 0.2
        dtr = torch.randn(span, h, device=dev, dtype=dtype) * 0.5
        br = torch.randn(span, g, n, device=dev, dtype=dtype) * 0.2
        cr = torch.randn(span, g, n, device=dev, dtype=dtype) * 0.2
        x_buf[pos : pos + span].copy_(xr)
        dt_buf[pos : pos + span].copy_(dtr)
        b_buf[pos : pos + span].copy_(br)
        c_buf[pos : pos + span].copy_(cr)
        refs.append(mamba2_scan_sequential(xr, dtr, a, br, cr, init_states[r], d=d, dt_bias=dt_bias))
        pos += span

    # Compute exact reference states at each snapshot offset.
    snap_refs = {}
    row_starts = [0, 160, 177, 305]
    for row_idx, off, snap_slot in snaps:
        s0 = row_starts[row_idx]
        _, s_ref = mamba2_scan_sequential(
            x_buf[s0 : s0 + off], dt_buf[s0 : s0 + off], a,
            b_buf[s0 : s0 + off], c_buf[s0 : s0 + off], init_states[row_idx],
            d=d, dt_bias=dt_bias,
        )
        snap_refs[snap_slot] = s_ref

    slots_buf.copy_(torch.tensor(row_slots, dtype=torch.int32, device=dev))
    has_state_buf.copy_(torch.tensor(row_has_state, dtype=torch.bool, device=dev))
    replay_layout = mamba2_varlen_layout(
        spans, num_tokens=bucket_tokens, chunk=MAMBA2_PREFILL_CHUNK, snapshots=snaps, null_slot_id=SINK_SLOT,
    )
    layout_buf.copy_(torch.tensor(replay_layout, dtype=torch.int32, device=dev))

    graph.replay()
    torch.cuda.synchronize()

    for r, span in enumerate(spans):
        if span == 0:
            continue
        y_ref, s_ref = refs[r]
        s0 = row_starts[r]
        torch.testing.assert_close(out_buf[s0 : s0 + span].float(), y_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(pool[row_slots[r]].float(), s_ref.float(), atol=2e-2, rtol=2e-2)
    for snap_slot, s_ref in snap_refs.items():
        torch.testing.assert_close(pool[snap_slot].float(), s_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.all(out_buf[pos:] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton varlen Mamba-2 prefill needs a GPU")
def test_mamba2_varlen_prefill_cold_autotune_multi_chunk_exact():
    """First-launch autotuning on a multi-chunk non-zero input must not mutate inputs in place."""
    from mstar.engine.resources.linear_attn.mamba2_kernels import (
        MAMBA2_PREFILL_CHUNK,
        mamba2_varlen_layout,
        mamba2_varlen_prefill,
        mamba2_varlen_view,
    )
    from mstar.utils.mamba_ssd.ssd_state_passing import _state_passing_fwd_kernel
    from mstar.utils.mamba_ssd.triton_helpers import _autotuned_configs

    _autotuned_configs.clear()
    _state_passing_fwd_kernel.cache.clear()

    torch.manual_seed(7)
    dev, dtype = "cuda", torch.bfloat16
    h, p, g, n, seqlen = 16, 32, 4, 32, 300
    x = torch.randn(seqlen, h, p, device=dev, dtype=dtype) * 0.2
    dt = torch.randn(seqlen, h, device=dev, dtype=dtype) * 0.5
    b = torch.randn(seqlen, g, n, device=dev, dtype=dtype) * 0.2
    c = torch.randn(seqlen, g, n, device=dev, dtype=dtype) * 0.2
    a = -torch.exp(torch.randn(h, device=dev) * 0.5 - 1.0)
    d = torch.randn(h, device=dev, dtype=dtype) * 0.1
    dt_bias = torch.randn(h, device=dev) * 0.5 - 2.0
    h0 = torch.randn(h, p, n, device=dev, dtype=torch.float32) * 0.2

    y_ref, s_ref = mamba2_scan_sequential(x, dt, a, b, c, h0, d=d, dt_bias=dt_bias)

    pool = torch.zeros(4, h, p, n, device=dev, dtype=torch.float32)
    pool[1].copy_(h0)
    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    has_state = torch.tensor([True], dtype=torch.bool, device=dev)
    layout = torch.tensor(
        mamba2_varlen_layout([seqlen], num_tokens=None, chunk=MAMBA2_PREFILL_CHUNK),
        dtype=torch.int32,
        device=dev,
    )
    varlen = mamba2_varlen_view(layout, 1, chunk=MAMBA2_PREFILL_CHUNK, has_snapshots=False)
    y = mamba2_varlen_prefill(
        x, dt, a, b, c, pool, slots, has_state, varlen,
        d=d, dt_bias=dt_bias, null_slot_id=SINK_SLOT, has_initial_states=True,
    )
    torch.testing.assert_close(y.float(), y_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pool[1].float(), s_ref.float(), atol=2e-2, rtol=2e-2)
