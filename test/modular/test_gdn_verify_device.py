"""GDN verify steps through the resource on a CUDA device: FlashInfer's multi-token kernel (`gated_delta_rule_mtp`),
the multi-token conv with the window left as it was, and the settle that reruns the kept tokens with the rejected
ones' gates closed and rebuilds each window. A settled state must be that of the prompt and the kept tokens alone,
against a float64 reference, at Qwen3.5-9B's geometry too; the kernels must match their torch stand-ins, which the
CPU tests run; and a captured verify step and settle must replay as the eager ones. Skips without CUDA and FlashInfer,
except the cases that run the stand-ins, which check the tests themselves."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.linear_attn import gdn_cpu
from mstar.engine.resources.linear_attn.base import LinearAttnManager
from mstar.engine.resources.linear_attn.config import (
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnStep,
    LinearAttnVariant,
)
from mstar.engine.resources.linear_attn.wrappers import gdn_kernel
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.step import Segment, StepContext

K = 3
POOL, LIN = "gdn_state", "linear_attn"
# one key head and two value heads of 128, and Qwen3.5-9B's GDN layer: 16 key heads and 32 value heads of 128
SMALL = DeltaNetGeometry(num_k_heads=1, num_v_heads=2, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)
QWEN3_5_9B = DeltaNetGeometry(num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)
# A settled state and a verify forward's outputs against the float64 reference: the multi-token kernel computes in
# tf32 (~5e-4 off on the state, ~2e-3 on its bf16 outputs at the checkpoints' shapes); one token too many kept, or
# none undone, lands 0.6-1.4 off.
STATE_REL = 5e-3


def _cuda_reason() -> str | None:
    if not torch.cuda.is_available():
        return "needs CUDA"
    try:
        gdn_kernel("gated_delta_rule_mtp", torch.device("cuda"))
    except ImportError as e:
        return f"needs FlashInfer's gated_delta_rule_mtp ({e})"
    return None


def _needs_cuda():
    if (reason := _cuda_reason()) is not None:
        pytest.skip(reason)


@pytest.fixture
def device(request, monkeypatch):
    """``cuda`` runs FlashInfer's kernels; ``cpu`` the resource's stand-ins, uncompiled."""
    if request.param == "cuda":
        _needs_cuda()
    else:
        from mstar.engine.resources.linear_attn import gdn, gdn_kernels, wrappers

        monkeypatch.setattr(wrappers, "compiled", lambda fn, **options: fn)
        monkeypatch.setattr(gdn, "compiled", lambda fn, **options: fn)
        monkeypatch.setattr(gdn_kernels, "compiled", lambda fn, **options: fn)
    return torch.device(request.param)


def _verifier(device: torch.device, rows: int, geometry: DeltaNetGeometry):
    """A pool and a GDN resource whose Value verifies up to ``K + 1`` tokens a row, holding requests
    ``0 .. rows - 1``."""
    pool_spec = RecurrentStateSpec(POOL, {"LLM"}, RecurrentStateConfig(
        num_layers=1, max_slots=max(4, rows + 1), blocks=geometry.to_blocks(
            state_dtype=torch.float32, conv_dtype=torch.float32 if device.type == "cpu" else torch.bfloat16,
        ),
    ))
    pool = RecurrentStatePool.build(pool_spec, EngineResourceInfo(device=device))
    manager = LinearAttnManager.build(
        LinearAttnSpec(LIN, {"LLM"}, LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN)),
        EngineResourceInfo(device=device, dependencies={POOL: pool_spec}),
    )
    manager.bind_dependencies({POOL: pool})
    manager.bind_verify(K + 1)
    for rid in range(rows):
        pool.ingest_request(rid)
        if pool.ask(rid, "LLM", "prefill") is not None:
            pool.reserve(rid, "LLM", "prefill", None)
    return pool, manager


def _plan(pool, manager, rows: int, span: int, verify: bool):
    ctx = StepContext(request_ids=list(range(rows)), graph_walk="decode" if verify else "prefill", slot=0,
                      capture=False)
    ctx.force_prefill = not verify  # one kernel for every prompt span
    segments = tuple(Segment(rid, "main", span) for rid in range(rows))
    rstep = RecurrentStep(segments=segments)
    assert pool.admit(rstep, ctx).ok
    ctx.plan_results[POOL] = pool.plan(rstep, ctx)
    manager.plan(LinearAttnStep(segments=segments, speculative=verify), ctx)
    return rstep, ctx


def _forward(pool, manager, geometry, x, a, b, weights) -> torch.Tensor:
    """One layer as `GatedDeltaNet` drives it: the conv, then the delta rule on column views of its output and of
    one gate projection, which the kernels read through their strides."""
    conv_w, a_log, dt_bias = weights
    qkv = manager.run_conv(x, pool.block("conv", 0), conv_w, None)
    kd, vd = geometry.num_k_heads * geometry.head_k_dim, geometry.num_v_heads * geometry.head_v_dim
    q, k, v = torch.split(qkv, [kd, kd, vd], dim=-1)
    n = x.shape[0]
    ab = torch.cat([a, b], dim=-1)
    a, b = ab[:, : a.shape[-1]], ab[:, a.shape[-1]:]
    return manager.run(q.reshape(n, geometry.num_k_heads, -1), k.reshape(n, geometry.num_k_heads, -1),
                       v.reshape(n, geometry.num_v_heads, -1), a, b, pool.block("state", 0), a_log, dt_bias)


def _step(pool, manager, geometry, span: int, x, a, b, weights, rows: int = 1, verify: bool = False):
    rstep, ctx = _plan(pool, manager, rows, span, verify)
    out = _forward(pool, manager, geometry, x, a, b, weights)
    pool.commit(rstep, ctx)
    return out


def _fp64_reference(geometry, weights, x, a, b):
    """One GDN layer over ``x``'s tokens from zeros, in float64 on the CPU: the conv (silu), q and k l2-normalised,
    the gates, the delta rule token by token. Returns the state, the conv window and every token's output."""
    conv_w, a_log, dt_bias = (t.detach().double().cpu() for t in weights)
    x, a, b = (t.detach().double().cpu() for t in (x, a, b))
    width = geometry.conv_kernel_size - 1
    seq = torch.cat([torch.zeros(width, x.shape[1], dtype=torch.float64), x])
    y = F.silu(sum(conv_w[:, j] * seq[j: j + x.shape[0]] for j in range(width + 1)))
    kd, vd = geometry.num_k_heads * geometry.head_k_dim, geometry.num_v_heads * geometry.head_v_dim
    q, k, v = torch.split(y, [kd, kd, vd], dim=-1)
    n, hv = x.shape[0], geometry.num_v_heads
    q, k = (gdn_cpu._at_value_heads(F.normalize(t.reshape(n, geometry.num_k_heads, -1), dim=-1), hv) for t in (q, k))
    v = v.reshape(n, hv, -1)
    alpha = torch.exp(-torch.exp(a_log) * F.softplus(a + dt_bias))
    beta = torch.sigmoid(b)
    state = torch.zeros(hv, geometry.head_v_dim, geometry.head_k_dim, dtype=torch.float64)
    outs = []
    for t in range(n):
        out, state = gdn_cpu._step(state, q[t], k[t], v[t], alpha[t], beta[t], geometry.head_k_dim ** -0.5)
        outs.append(out)
    return state, seq[-width:].T, torch.stack(outs)


def _rel(got, want) -> float:
    got = got.detach().double().cpu()
    return float((got - want).norm() / want.norm())


def _draw(gen, device, activations):
    def draw(*shape, scale=1.0, dtype=activations):
        return (torch.randn(*shape, generator=gen, device=device) * scale).to(dtype)
    return draw


def _layer(draw, geometry):
    hv = geometry.num_v_heads
    return (draw(geometry.conv_dim, geometry.conv_kernel_size, scale=0.3), draw(hv, scale=0.3, dtype=torch.float32),
            draw(hv, scale=0.3, dtype=torch.float32))


def _tokens(draw, geometry, n):
    return [draw(n, geometry.conv_dim), draw(n, geometry.num_v_heads), draw(n, geometry.num_v_heads)]


@pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
@pytest.mark.parametrize("accepted", range(K + 1))
def test_the_rerun_leaves_the_state_of_the_kept_tokens_alone(device, accepted):
    """A verify step settled at ``accepted`` leaves the slot's state and conv window those of the prompt and the
    kept tokens alone, against a float64 reference, to `STATE_REL`; its forward's outputs are the reference's for the
    whole block. One token too many kept, or none undone, is far outside it."""
    pool, verifier = _verifier(device, 1, SMALL)
    # the stand-ins compute in their inputs' dtype
    draw = _draw(torch.Generator(device=device).manual_seed(accepted), device,
                 torch.float32 if device.type == "cpu" else torch.bfloat16)
    weights = _layer(draw, SMALL)
    prompt, block = _tokens(draw, SMALL, 5), _tokens(draw, SMALL, K + 1)
    _step(pool, verifier, SMALL, 5, *(t.clone() for t in prompt), weights)
    # copied before the settle, whose rerun writes the same buffer (the model has read it by then)
    out = _step(pool, verifier, SMALL, K + 1, *block, weights, verify=True).clone()
    verifier.settle(torch.tensor([accepted], device=device) + 1)

    def upto(n):
        return _fp64_reference(SMALL, weights, *(torch.cat([p, t[:n]]) for p, t in zip(prompt, block, strict=True)))

    slot = pool._slots[0]["main"].index
    state, window, _ = upto(accepted + 1)
    assert _rel(pool.block("state", 0)[slot], state) <= STATE_REL
    assert _rel(pool.block("conv", 0)[slot], window) <= STATE_REL
    assert _rel(out.reshape(K + 1, SMALL.num_v_heads, -1), upto(K + 1)[2][5:]) <= STATE_REL
    # the bar tells a wrong undo apart: one more token kept, or none undone
    wrong = upto(min(accepted + 2, K + 1))[0] if accepted < K else upto(accepted)[0]
    assert _rel(pool.block("state", 0)[slot], wrong) > 20 * STATE_REL


@pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
@pytest.mark.parametrize("rows", [16, 32, 64])
def test_the_rerun_keeps_finite_states_at_wide_batches(device, rows):
    """The rerun at 16, 32 and 64 rows, each row accepting a different count: every row's state is finite and that
    of its prompt and kept tokens, to `STATE_REL`. On CUDA at Qwen3.5-9B's 32 value heads, so rows x value heads
    pass 128 and the multi-token kernel takes its warp-specialized path, where a gate of -inf gives NaN (see
    `CLOSED_GATE`)."""
    geometry = QWEN3_5_9B if device.type == "cuda" else SMALL
    pool, verifier = _verifier(device, rows, geometry)
    draw = _draw(torch.Generator(device=device).manual_seed(rows), device,
                 torch.float32 if device.type == "cpu" else torch.bfloat16)
    weights = _layer(draw, geometry)
    prompts = [_tokens(draw, geometry, 5) for _ in range(rows)]
    blocks = [_tokens(draw, geometry, K + 1) for _ in range(rows)]
    _step(pool, verifier, geometry, 5, *map(torch.cat, zip(*prompts, strict=True)), weights, rows=rows)
    _step(pool, verifier, geometry, K + 1, *map(torch.cat, zip(*blocks, strict=True)), weights, rows=rows,
          verify=True)
    accepted = torch.arange(rows, device=device) % (K + 1)
    verifier.settle(accepted + 1)
    for row in range(rows):
        kept = int(accepted[row]) + 1
        state, window, _ = _fp64_reference(
            geometry, weights, *(torch.cat([p, t[:kept]]) for p, t in zip(prompts[row], blocks[row], strict=True)),
        )
        slot = pool._slots[row]["main"].index
        assert torch.isfinite(pool.block("state", 0)[slot]).all(), row
        assert _rel(pool.block("state", 0)[slot], state) <= STATE_REL, row
        assert _rel(pool.block("conv", 0)[slot], window) <= STATE_REL, row


@pytest.mark.parametrize("rows", [4, 8, 64])
def test_all_closed_gates_leave_the_state_bit_identical(rows):
    """Every token's gates at `CLOSED_GATE`, at Qwen3.5-9B's 32 value heads: the rerun kernel passes each row's
    state through bit for bit. 4 rows stay on FlashInfer's inline kernel (rows x value heads 128); 8 and 64 take the
    warp-specialized one, where -inf gives NaN. The slot past the rows is untouched."""
    _needs_cuda()
    from flashinfer.gdn_decode import gated_delta_rule_mtp

    from mstar.engine.resources.linear_attn.wrappers import CLOSED_GATE

    g, block = QWEN3_5_9B, K + 1
    gen = torch.Generator(device="cuda").manual_seed(rows)

    def draw(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=gen, device="cuda").to(dtype)

    state = draw(rows + 1, g.num_v_heads, g.head_v_dim, g.head_k_dim, dtype=torch.float32)
    before = state.clone()
    k, v = draw(rows, block, g.num_k_heads, g.head_k_dim), draw(rows, block, g.num_v_heads, g.head_v_dim)
    closed = torch.full((rows, block, g.num_v_heads), CLOSED_GATE, dtype=torch.bfloat16, device="cuda")
    gated_delta_rule_mtp(
        q=k, k=k, v=v, initial_state=state, initial_state_indices=torch.arange(rows, dtype=torch.int32, device="cuda"),
        A_log=draw(g.num_v_heads, dtype=torch.float32), a=closed, dt_bias=draw(g.num_v_heads, dtype=torch.float32),
        b=closed, scale=g.head_k_dim ** -0.5, output=torch.empty_like(v), disable_state_update=False,
        use_qk_l2norm=True,
    )
    assert torch.equal(state, before)


@pytest.mark.parametrize("frozen", [True, False], ids=["forward", "rerun"])
def test_the_multi_token_stand_in_is_flashinfer_s_kernel(frozen):
    """`gdn_cpu.gated_delta_rule_mtp`, which the CPU tests run, against FlashInfer's kernel at Qwen3.5-9B's geometry:
    the outputs, and the final state where the kernel writes it (or the state as it was where it doesn't); a row on
    slot -1 neither reads nor writes."""
    _needs_cuda()
    from flashinfer.gdn_decode import gated_delta_rule_mtp

    g, rows, block = QWEN3_5_9B, 3, K + 1
    gen = torch.Generator(device="cuda").manual_seed(int(frozen))

    def draw(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)

    state = draw(rows + 1, g.num_v_heads, g.head_v_dim, g.head_k_dim, dtype=torch.float32, scale=0.1)
    q, k = draw(rows, block, g.num_k_heads, g.head_k_dim), draw(rows, block, g.num_k_heads, g.head_k_dim)
    v = draw(rows, block, g.num_v_heads, g.head_v_dim)
    a, b = draw(rows, block, g.num_v_heads), draw(rows, block, g.num_v_heads)
    a_log, dt_bias = draw(g.num_v_heads, dtype=torch.float32, scale=0.3), draw(g.num_v_heads, dtype=torch.float32)
    index = torch.tensor([2, -1, 0], dtype=torch.int32, device="cuda")
    args = dict(q=q, k=k, v=v, initial_state_indices=index, A_log=a_log, a=a, dt_bias=dt_bias, b=b,
                scale=g.head_k_dim ** -0.5, disable_state_update=frozen, use_qk_l2norm=True)
    got_state, want_state = state.clone(), state.cpu()
    got = torch.zeros_like(v)
    gated_delta_rule_mtp(initial_state=got_state, output=got, **args)
    want = torch.zeros_like(v).cpu()
    gdn_cpu.gated_delta_rule_mtp(initial_state=want_state, output=want,
                                 **{key: t.cpu() if torch.is_tensor(t) else t for key, t in args.items()})
    for row in (0, 2):
        # two bf16 roundings of the outputs apart, besides the kernel's tf32
        assert _rel(got[row], want[row].double()) <= 2 * STATE_REL, row
    assert not got[1].any() and not want[1].any()
    for slot in range(rows + 1):
        assert _rel(got_state[slot], want_state[slot].double()) <= STATE_REL, slot
    assert torch.equal(got_state[1], state[1]) and torch.equal(got_state[3], state[3])
    assert torch.equal(got_state, state) == frozen


@pytest.mark.parametrize("dim", [96, 8192])
def test_the_verify_conv_outputs_do_not_depend_on_updating_the_window(dim):
    """`causal_conv1d_update(update_state=False)` writes the same outputs, bit for bit, and leaves every window as it
    was; a null-slot row is skipped either way."""
    _needs_cuda()
    from mstar.utils.causal_conv1d import causal_conv1d_update

    gen = torch.Generator(device="cuda").manual_seed(0)
    rows, block, width, slots = 4, K + 1, 4, 6
    conv = torch.randn(slots, dim, width - 1, generator=gen, device="cuda").bfloat16()
    # [rows, block, dim] packed, read as [rows, dim, block], as the verify wrapper passes it
    x = torch.randn(rows, block, dim, generator=gen, device="cuda").bfloat16()
    weight = torch.randn(dim, width, generator=gen, device="cuda").bfloat16()
    bias = torch.randn(dim, generator=gen, device="cuda").bfloat16()
    index = torch.tensor([3, 0, 5, 1], dtype=torch.int32, device="cuda")
    outs, states = [], []
    for update in (True, False):
        state = conv.clone()
        out = torch.zeros(rows, block, dim, dtype=torch.bfloat16, device="cuda")
        causal_conv1d_update(x=x.transpose(1, 2), conv_state=state, weight=weight, bias=bias, activation="silu",
                             conv_state_indices=index, null_block_id=0, out=out.transpose(1, 2), update_state=update)
        outs.append(out)
        states.append(state)
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(states[1], conv)
    assert not torch.equal(states[0][3], conv[3]) and torch.equal(states[0][0], conv[0])
    # the CPU stand-in, which the CPU tests run, computes the same outputs and leaves the window alike
    cpu_state, cpu_out = conv.float().cpu(), torch.zeros(rows, block, dim)
    causal_conv1d_update(x=x.float().cpu().transpose(1, 2), conv_state=cpu_state, weight=weight.float().cpu(),
                         bias=bias.float().cpu(), activation="silu", conv_state_indices=index.cpu(), null_block_id=0,
                         out=cpu_out.transpose(1, 2), update_state=False)
    assert torch.equal(cpu_state, conv.float().cpu())
    torch.testing.assert_close(cpu_out[[0, 2, 3]], outs[1][[0, 2, 3]].float().cpu(), atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kept", range(1, K + 2))
def test_the_settle_kernel_is_its_torch_reference_bit_for_bit(dtype, kept):
    """`settle_conv` on CUDA against `settle_conv_reference`, for every kept count, with a padding row on the sink
    and ``x`` and ``kept`` strided views: the real rows' windows are equal bit for bit and the sink is untouched."""
    _needs_cuda()
    from mstar.engine.resources.linear_attn.settle_conv import settle_conv, settle_conv_reference

    gen = torch.Generator(device="cuda").manual_seed(kept)
    rows, block, dim, width, slots = 5, K + 1, 8192 + 64, 3, 8
    conv = torch.randn(slots, dim, width, generator=gen, device="cuda").to(dtype)
    # x as the projection's column view: strided rows
    wide = torch.randn(rows * block, dim + 128, generator=gen, device="cuda").bfloat16()
    x = wide[:, 64: 64 + dim]
    slot_ids = torch.tensor([4, 2, 0, 7, 1], dtype=torch.int32, device="cuda")
    # a column of a packed result
    packed = torch.zeros(rows, 2, dtype=torch.long, device="cuda")
    packed[:, 1] = torch.tensor([kept, kept % block + 1, 1, block, kept], device="cuda")
    per_row = packed[:, 1]
    want = conv.clone()
    settle_conv_reference(want, slot_ids, per_row, x, block, null_slot_id=0)
    got = conv.clone()
    settle_conv(got, slot_ids, per_row, x, block, null_slot_id=0)
    assert torch.equal(got, want)
    assert torch.equal(got[0], conv[0])


def test_a_captured_verify_step_and_its_settle_replay_as_the_eager_ones():
    """The verify forward and the settle captured as one CUDA graph, then replayed with new blocks and new counts:
    each replay leaves the states, windows and outputs the eager step and settle leave on a twin pool, bit for bit,
    so the settle reads nothing from the host and keeps no shape of the step it was captured in."""
    _needs_cuda()
    device, rows, g = torch.device("cuda"), 3, QWEN3_5_9B
    draw = _draw(torch.Generator(device=device).manual_seed(5), device, torch.bfloat16)
    weights = _layer(draw, g)
    prompt = [t.clone() for t in _tokens(draw, g, rows * 5)]
    twins = [_verifier(device, rows, g) for _ in range(2)]
    for pool, manager in twins:
        _step(pool, manager, g, 5, *(t.clone() for t in prompt), weights, rows=rows)
    (eager_pool, eager), (graph_pool, captured) = twins
    x, a, b = (torch.zeros_like(t[: rows * (K + 1)]) for t in prompt)
    kept = torch.ones(rows, dtype=torch.long, device=device)

    # the step's plan, once: a captured step keeps its rows' slots
    _plan(graph_pool, captured, rows, K + 1, verify=True)

    def body():
        # copied before the settle, whose rerun writes the forward's output buffer
        out = _forward(graph_pool, captured, g, x, a, b, weights).clone()
        captured.settle(kept)
        return out

    saved = [graph_pool.block(name, 0).clone() for name in ("state", "conv")]
    # compiled outside the capture, then the slots put back as the prompt left them
    body()
    for name, tensor in zip(("state", "conv"), saved, strict=True):
        graph_pool.block(name, 0).copy_(tensor)
    _plan(graph_pool, captured, rows, K + 1, verify=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = body()
    for turn, counts in enumerate(([1, 4, 2], [3, 1, 4])):
        block = _tokens(draw, g, rows * (K + 1))
        for buf, new in zip((x, a, b), block, strict=True):
            buf.copy_(new)
        kept.copy_(torch.tensor(counts))
        graph.replay()
        want = _step(eager_pool, eager, g, K + 1, *(t.clone() for t in block), weights, rows=rows, verify=True)
        assert torch.equal(out, want), turn
        eager.settle(torch.tensor(counts, device=device))
        for name in ("state", "conv"):
            for rid in range(rows):
                slots = (pool._slots[rid]["main"].index for pool in (graph_pool, eager_pool))
                got, ref = (pool.block(name, 0)[slot] for pool, slot in zip((graph_pool, eager_pool), slots,
                                                                             strict=True))
                assert torch.equal(got, ref), (turn, name, rid)
