"""Speculative decoding on GDN: a verify step (`LinearAttnStep.speculative`) runs all ``k + 1`` tokens of a row for
their outputs and leaves its recurrent state and conv window as they were; `GDNManager.settle` reruns the kept ones
from the slot with the rejected tokens' gates closed and rebuilds the window from it and the kept inputs. The state
and window at rest must equal a sequential float32 reference that only ever saw the kept tokens, for every accepted
count, across steps, in a batch of rows, and in a slot another request held before.

On the CPU, through the resource's torch stand-ins for the kernels (`gdn_cpu`, `causal_conv1d.cpu`).
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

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
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import RecurrentStatePool
from mstar.engine.resources.step import Segment, StepContext

POOL, LIN = "gdn_state", "linear_attn"
GEOMETRY = DeltaNetGeometry(num_k_heads=1, num_v_heads=2, head_k_dim=8, head_v_dim=8, conv_kernel_size=4)
LAYERS = 2
K = 3
VERIFY, PREFILL = "decode", "prefill"
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _uncompiled(monkeypatch):
    # the resource's compiled helpers as plain calls, which a CPU run doesn't need compiled
    from mstar.engine.resources.linear_attn import gdn, wrappers

    monkeypatch.setattr(wrappers, "compiled", lambda fn, **options: fn)
    monkeypatch.setattr(gdn, "compiled", lambda fn, **options: fn)


def _pool_spec(geometry=GEOMETRY, state_dtype=torch.float32) -> RecurrentStateSpec:
    return RecurrentStateSpec(POOL, {"LLM"}, RecurrentStateConfig(
        num_layers=LAYERS, blocks=geometry.to_blocks(state_dtype=state_dtype, conv_dtype=torch.float32),
        max_slots=8,
    ))


def _build(verifying: bool = True, comm_group=None):
    pool_spec = _pool_spec()
    pool = RecurrentStatePool.build(pool_spec, EngineResourceInfo(device=CPU))
    manager = LinearAttnManager.build(
        LinearAttnSpec(LIN, {"LLM"}, LinearAttnConfig(recurrent_state=POOL, variant=LinearAttnVariant.GDN)),
        EngineResourceInfo(device=CPU, dependencies={POOL: pool_spec}, joint_comm_group=comm_group),
    )
    manager.bind_dependencies({POOL: pool})
    if verifying:
        manager.bind_verify(K + 1)
    return pool, manager


class Weights:
    """One layer's conv and gate parameters, as GatedDeltaNet holds them."""

    def __init__(self, seed: int):
        gen = torch.Generator().manual_seed(seed)
        dim, hv = GEOMETRY.conv_dim, GEOMETRY.num_v_heads
        self.conv_w = torch.randn(dim, GEOMETRY.conv_kernel_size, generator=gen) * 0.5
        self.conv_b = torch.randn(dim, generator=gen) * 0.1
        self.a_log = torch.randn(hv, generator=gen) * 0.3
        self.dt_bias = torch.randn(hv, generator=gen) * 0.3


WEIGHTS = [Weights(10 + layer) for layer in range(LAYERS)]


def _inputs(tokens: int, seed: int):
    """Per layer: the conv's input ``x`` and the raw gate projections ``a``, ``b``."""
    gen = torch.Generator().manual_seed(seed)
    hv = GEOMETRY.num_v_heads
    return [
        (torch.randn(tokens, GEOMETRY.conv_dim, generator=gen), torch.randn(tokens, hv, generator=gen),
         torch.randn(tokens, hv, generator=gen))
        for _ in range(LAYERS)
    ]


def _split(qkv: torch.Tensor):
    g = GEOMETRY
    kd = g.num_k_heads * g.head_k_dim
    q, k, v = torch.split(qkv, [kd, kd, g.num_v_heads * g.head_v_dim], dim=-1)
    n = qkv.shape[0]
    return (q.reshape(n, g.num_k_heads, g.head_k_dim), k.reshape(n, g.num_k_heads, g.head_k_dim),
            v.reshape(n, g.num_v_heads, g.head_v_dim))


def _step(pool, manager, rows: dict[int, int], walk: str, inputs, preplan: bool = False) -> None:
    """One step over ``rows`` (rid -> span), the layers driven as GatedDeltaNet drives them; a step on ``VERIFY``
    verifies. ``preplan``: the manager plans the step ahead, as the async worker's plan thread does, and the step
    takes that plan."""
    rstep, ctx = _plan(pool, manager, rows, walk, preplan=preplan)
    _run(pool, manager, rstep, ctx, inputs)


def _lin_step(segments, walk: str) -> LinearAttnStep:
    return LinearAttnStep(segments=segments, speculative=walk == VERIFY)


def _plan(pool, manager, rows: dict[int, int], walk: str, preplan: bool = False, ahead: bool = False):
    """Admit and plan a step over ``rows``; ``preplan``: plan it ahead first, then take that plan. ``ahead``:
    only plan it ahead, as the plan thread does once the step before commits (`_take` takes it)."""
    rids = list(rows)
    ctx = StepContext(request_ids=rids, graph_walk=walk, slot=0, capture=False, is_preplan=ahead)
    segments = tuple(Segment(rid, "main", span) for rid, span in rows.items())
    rstep = RecurrentStep(segments=segments)
    assert pool.admit(rstep, ctx).ok
    ctx.plan_results[POOL] = pool.plan(rstep, ctx)
    if preplan:
        early = StepContext(request_ids=rids, graph_walk=walk, slot=0, capture=False, is_preplan=True)
        early.plan_results[POOL] = ctx.plan_results[POOL]
        manager.plan(_lin_step(segments, walk), early)
        assert manager._preplanned
    manager.plan(_lin_step(segments, walk), ctx)
    assert manager._preplanned == ahead
    return rstep, ctx


def _take(pool, manager, rstep, ahead):
    """The step planned ``ahead`` runs: it takes its plan."""
    ctx = StepContext(request_ids=ahead.request_ids, graph_walk=ahead.graph_walk, slot=0, capture=False)
    assert pool.admit(rstep, ctx).ok
    ctx.plan_results[POOL] = pool.plan(rstep, ctx)
    manager.plan(_lin_step(rstep.segments, ahead.graph_walk), ctx)
    return ctx


def _run(pool, manager, rstep, ctx, inputs) -> None:
    for layer, (x, a, b) in enumerate(inputs):
        w = WEIGHTS[layer]
        # a copy: a one-token conv writes its outputs over its input, which the reference reads after
        qkv = manager.run_conv(x.clone(), pool.block("conv", layer), w.conv_w, w.conv_b)
        q, k, v = _split(qkv)
        manager.run(q, k, v, a, b, pool.block("state", layer), w.a_log, w.dt_bias)
    pool.commit(rstep, ctx)


def _reference(layer: int, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    """The state and conv window after ``x``'s tokens alone, from zeros, in float32, token by token."""
    w = WEIGHTS[layer]
    width = GEOMETRY.conv_kernel_size - 1
    seq = torch.cat([torch.zeros(width, x.shape[1]), x])
    conv = F.silu(sum(w.conv_w[:, j] * seq[j: j + x.shape[0]] for j in range(width + 1)) + w.conv_b)
    q, k, v = _split(conv)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    alpha = torch.exp(-torch.exp(w.a_log) * F.softplus(a + w.dt_bias))
    beta = torch.sigmoid(b)
    state = torch.zeros(GEOMETRY.num_v_heads, GEOMETRY.head_v_dim, GEOMETRY.head_k_dim)
    group = GEOMETRY.num_v_heads // GEOMETRY.num_k_heads
    q, k = q.repeat_interleave(group, dim=1), k.repeat_interleave(group, dim=1)
    for t in range(x.shape[0]):
        _, state = gdn_cpu._step(state, q[t], k[t], v[t], alpha[t], beta[t], GEOMETRY.head_k_dim ** -0.5)
    return state, seq[-width:].T


def _slot(pool, rid: int) -> int:
    return pool._slots[rid]["main"].index


def _assert_rows(pool, kept_inputs: dict[int, list]) -> None:
    for rid, per_layer in kept_inputs.items():
        for layer, (x, a, b) in enumerate(per_layer):
            state, window = _reference(layer, x, a, b)
            slot = _slot(pool, rid)
            torch.testing.assert_close(pool.block("state", layer)[slot], state, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(pool.block("conv", layer)[slot], window, atol=1e-6, rtol=1e-6)


def _cat(*parts):
    return [tuple(torch.cat(t) for t in zip(*layers, strict=True)) for layers in zip(*parts, strict=True)]


def _head(inputs, n: int):
    return [(x[:n], a[:n], b[:n]) for x, a, b in inputs]


def _add(pool, rid: int):
    pool.ingest_request(rid)
    if pool.ask(rid, "LLM", PREFILL) is not None:
        pool.reserve(rid, "LLM", PREFILL, None)


def test_without_the_settle_the_state_holds_none_of_the_block():
    """The verify step's forward leaves the state and the conv window as they were; only the settle writes them."""
    pool, manager = _build()
    _add(pool, 1)
    prompt, block = _inputs(5, seed=1), _inputs(K + 1, seed=2)
    _step(pool, manager, {1: 5}, PREFILL, prompt)
    slot = _slot(pool, 1)
    before = [(pool.block("state", layer)[slot].clone(), pool.block("conv", layer)[slot].clone())
              for layer in range(LAYERS)]
    _step(pool, manager, {1: K + 1}, VERIFY, block)
    for layer in range(LAYERS):
        assert torch.equal(pool.block("state", layer)[slot], before[layer][0])
        assert torch.equal(pool.block("conv", layer)[slot], before[layer][1])
    _assert_rows(pool, {1: prompt})


@pytest.mark.parametrize("accepted", range(K + 1))
def test_a_settle_keeps_the_state_and_window_of_the_kept_tokens(accepted):
    """Every accepted count, nothing accepted included: only the row's last token (the anchor) and the drafts it
    accepted stay, and the window is rebuilt from the slot's and the kept inputs."""
    pool, manager = _build()
    _add(pool, 1)
    prompt, block = _inputs(2, seed=5), _inputs(K + 1, seed=6)
    _step(pool, manager, {1: 2}, PREFILL, prompt)
    _step(pool, manager, {1: K + 1}, VERIFY, block)
    manager.settle(torch.tensor([accepted]) + 1)
    _assert_rows(pool, {1: _cat(prompt, _head(block, accepted + 1))})


def test_consecutive_steps_and_a_batch_of_rows_settle_each_row():
    """The next verify step starts from the settled state: three rows, two steps, a different accepted count on each
    row and step."""
    pool, manager = _build()
    rids = [1, 2, 3]
    prompts = {rid: _inputs(3 + rid, seed=rid) for rid in rids}
    for rid in rids:
        _add(pool, rid)
        _step(pool, manager, {rid: 3 + rid}, PREFILL, prompts[rid])
    kept = {rid: prompts[rid] for rid in rids}
    for step, accepted in enumerate(([0, 3, 1], [2, 0, 3])):
        blocks = {rid: _inputs(K + 1, seed=100 * step + rid) for rid in rids}
        packed = _cat(*blocks.values())
        _step(pool, manager, dict.fromkeys(rids, K + 1), VERIFY, packed)
        manager.settle(torch.tensor(accepted) + 1)
        for rid, n in zip(rids, accepted, strict=True):
            kept[rid] = _cat(kept[rid], _head(blocks[rid], n + 1))
    _assert_rows(pool, kept)


def test_a_slot_another_request_held_settles_from_its_own_window():
    pool, manager = _build()
    _add(pool, 1)
    _step(pool, manager, {1: 4}, PREFILL, _inputs(4, seed=1))
    _step(pool, manager, {1: K + 1}, VERIFY, _inputs(K + 1, seed=2))
    manager.settle(torch.tensor([K]) + 1)
    slot = _slot(pool, 1)
    pool.remove_request(1)
    _add(pool, 2)
    prompt, block = _inputs(6, seed=3), _inputs(K + 1, seed=4)
    _step(pool, manager, {2: 6}, PREFILL, prompt)
    assert _slot(pool, 2) == slot
    _step(pool, manager, {2: K + 1}, VERIFY, block)
    manager.settle(torch.tensor([1]) + 1)
    _assert_rows(pool, {2: _cat(prompt, _head(block, 2))})


def test_a_settle_on_a_step_that_doesnt_verify_or_ran_no_layer_raises():
    """A prompt step records nothing, so a settle on it raises rather than leave the state as it was; so does a
    verify step whose layers ran nothing, and a second settle in one step."""
    pool, manager = _build()
    _add(pool, 1)
    _step(pool, manager, {1: 5}, PREFILL, _inputs(5, seed=1))
    assert manager._verify_block is None
    before = pool.block("state", 0).clone()
    with pytest.raises(RuntimeError, match="settle on a step that doesn't verify"):
        manager.settle(torch.tensor([0]) + 1)
    assert torch.equal(pool.block("state", 0), before)
    _plan(pool, manager, {1: K + 1}, VERIFY)
    with pytest.raises(RuntimeError, match="on 0 layers and the delta rule on 0"):
        manager.settle(torch.tensor([1]))
    _step(pool, manager, {1: K + 1}, VERIFY, _inputs(K + 1, seed=2))
    manager.settle(torch.tensor([1]))
    with pytest.raises(RuntimeError, match="on 0 layers"):
        manager.settle(torch.tensor([1]))


@pytest.mark.parametrize("preplan", [False, True], ids=["planned", "preplanned"])
@pytest.mark.parametrize("verifying", [False, True], ids=["plain", "verifying"])
def test_only_a_verify_step_keeps_reruns(verifying, preplan):
    """Only a verify step's plan gives the layers lists of their own to keep their reruns in, whether the step took a
    plan made ahead of it or planned when it ran. A node that never verifies writes no verify state at all."""
    pool, manager = _build(verifying)
    _add(pool, 1)
    walks = ((PREFILL, 5), (VERIFY, K + 1)) if verifying else ((PREFILL, 5), (PREFILL, 1))
    for walk, span in walks:
        _step(pool, manager, {1: span}, walk, _inputs(span, seed=span), preplan=preplan)
        kept = walk == VERIFY
        assert ("_kept_conv" in vars(manager)) == kept and ("_kept_delta" in vars(manager)) == kept
        assert ("_verify_block" in vars(manager)) == verifying
    assert len(manager._kept_conv) == len(manager._kept_delta) == (LAYERS if verifying else 0)


@pytest.mark.parametrize("running,next_walk", [(VERIFY, PREFILL), (PREFILL, VERIFY)], ids=[
    "verify-then-prompt", "prompt-then-verify",
])
def test_a_step_planned_ahead_keeps_the_running_steps_reruns_until_it_runs(running, next_walk):
    """The plan thread plans the next step once the running one commits, its kernels still running. That plan only
    caches the next step's verify block: the running step's block and reruns stay until the next step takes its
    plan, which then keeps and settles as its own plan says."""
    pool, manager = _build()
    for rid in (1, 2):
        _add(pool, rid)
    _step(pool, manager, {1: 5}, PREFILL, _inputs(5, seed=5))
    # request 1 verifies, request 2 sends its prompt
    rows, spans = {VERIFY: {1: K + 1}, PREFILL: {2: 5}}, {VERIFY: K + 1, PREFILL: 5}

    def kept_and_settled(walk):
        keeps = walk == VERIFY
        assert manager._verify_block == (K + 1 if keeps else None)
        assert len(manager._kept_conv) == len(manager._kept_delta) == (LAYERS if keeps else 0)
        if keeps:
            manager.settle(torch.tensor([1]) + 1)
        else:
            with pytest.raises(RuntimeError, match="settle on a step that doesn't verify"):
                manager.settle(torch.tensor([1]) + 1)
        assert not manager._kept_conv and not manager._kept_delta

    _run(pool, manager, *_plan(pool, manager, rows[running], running), _inputs(spans[running], seed=7))
    live = manager._verify_block, manager._kept_conv, manager._kept_delta
    later, ahead = _plan(pool, manager, rows[next_walk], next_walk, ahead=True)
    assert manager._verify_block == live[0] and manager._kept_conv is live[1] and manager._kept_delta is live[2]
    kept_and_settled(running)
    _run(pool, manager, later, _take(pool, manager, later, ahead), _inputs(spans[next_walk], seed=8))
    kept_and_settled(next_walk)


@pytest.mark.parametrize("rows, why", [
    ({1: K + 1, 2: K}, "one block of 1 to 4 tokens a row, and its rows run \\[3, 4\\]"),
    ({1: K + 2}, "one block of 1 to 4 tokens a row, and its rows run \\[5\\]"),
])
def test_a_verify_step_runs_one_block_a_row(rows, why):
    pool, manager = _build()
    for rid in rows:
        _add(pool, rid)
        _step(pool, manager, {rid: 5}, PREFILL, _inputs(5, seed=rid))
    with pytest.raises(ValueError, match=why):
        _plan(pool, manager, rows, VERIFY)


def test_a_verify_step_runs_one_label():
    _, manager = _build()
    segments = (Segment(1, "main", K + 1), Segment(1, "aux", K + 1))
    with pytest.raises(ValueError, match=r"runs one label, not \['aux', 'main'\]"):
        manager.plan(LinearAttnStep(segments=segments, speculative=True),
                     StepContext(request_ids=[1], graph_walk=VERIFY, slot=0, capture=False))


def test_a_captured_bucket_keeps_the_verify_block_it_was_built_for():
    """A captured bucket's wrapper is keyed by its slot alone and its graph holds a verify block's buffers: a step of
    another block, or one that doesn't verify, on that bucket is refused, not run on the wrong wrapper."""
    from mstar.engine.resources.step import BucketKey, SlotLease

    _, manager = _build()
    lease = SlotLease(slot=0, bucket=BucketKey(graph_walk=VERIFY, bs=2, num_tokens=2 * (K + 1)))
    wrapper = manager._get_wrapper("main", False, lease, verify_block=K + 1)
    assert manager._get_wrapper("main", False, lease, verify_block=K + 1) is wrapper
    for is_decode, block in ((True, None), (False, None), (False, K)):
        with pytest.raises(ValueError, match=f"captured with verify block {K + 1}, and a step on it runs {block}"):
            manager._get_wrapper("main", is_decode, lease, verify_block=block)
    plain = SlotLease(slot=0, bucket=BucketKey(graph_walk=PREFILL, bs=2, num_tokens=8))
    manager._get_wrapper("main", True, plain)
    with pytest.raises(ValueError, match="captured with verify block None, and a step on it runs 4"):
        manager._get_wrapper("main", False, plain, verify_block=K + 1)


def test_a_verify_step_needs_a_bound_verify_span():
    """A resource whose Value declares no verify span (`bind_verify` never ran) refuses a verify step's plan."""
    _, manager = _build(verifying=False)
    with pytest.raises(ValueError, match="no verify_span above 1"):
        manager.plan(LinearAttnStep(segments=(Segment(1, "main", K + 1),), speculative=True),
                     StepContext(request_ids=[1], graph_walk=VERIFY, slot=0, capture=False))


def test_the_settle_kernel_matches_its_reference_on_the_cpu_path():
    """`settle_conv` off CUDA is its torch reference: a padding row (the null slot) is skipped, and a real row's
    window is rebuilt from its kept inputs."""
    from mstar.engine.resources.linear_attn.settle_conv import settle_conv

    gen = torch.Generator().manual_seed(7)
    dim, width, block = 6, 3, K + 1
    conv = torch.randn(4, dim, width, generator=gen)
    x = torch.randn(3 * block, dim, generator=gen)
    slots, kept = torch.tensor([2, 0, 3]), torch.tensor([2, 4, 1])
    expect = conv.clone()
    for row, (slot, n) in enumerate(zip(slots.tolist(), kept.tolist(), strict=True)):
        if slot == 0:
            continue
        seq = torch.cat([conv[slot], x[row * block: row * block + n].T], dim=1)
        expect[slot] = seq[:, -width:]
    settle_conv(conv, slots, kept, x, block, null_slot_id=0)
    assert torch.equal(conv, expect)
    # two live rows on one slot would race in the kernel's in-place read and write
    with pytest.raises(AssertionError, match="share a slot"):
        settle_conv(conv, torch.tensor([2, 0, 2]), kept, x, block, null_slot_id=0)


def test_the_cpu_conv_update_leaves_the_window_when_told_and_its_outputs_alike():
    """The CPU multi-token conv update: the same outputs with or without ``update_state``, the window shifted by the
    row's tokens only with it, and a null-slot row skipped."""
    from mstar.utils.causal_conv1d import causal_conv1d_update

    gen = torch.Generator().manual_seed(3)
    dim, width, tokens = 5, 3, K + 1
    conv = torch.randn(3, dim, width, generator=gen)
    weight, bias = torch.randn(dim, width + 1, generator=gen), torch.randn(dim, generator=gen)
    x = torch.randn(2, dim, tokens, generator=gen)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    kept, moved = conv.clone(), conv.clone()
    args = dict(x=x, weight=weight, bias=bias, activation="silu", conv_state_indices=slots, null_block_id=0)
    out_kept = causal_conv1d_update(conv_state=kept, out=torch.zeros_like(x), update_state=False, **args)
    out_moved = causal_conv1d_update(conv_state=moved, out=torch.zeros_like(x), **args)
    assert torch.equal(out_kept, out_moved) and torch.equal(kept, conv)
    seq = torch.cat([conv[2], x[0]], dim=1)
    assert torch.equal(moved[2], seq[:, -width:]) and torch.equal(moved[0], conv[0])
    expect = F.silu(F.conv1d(seq[None], weight[:, None], bias, groups=dim)[0])
    torch.testing.assert_close(out_kept[0], expect)
    assert not out_kept[1].any()


def test_a_yaml_state_dtype_other_than_float32_is_refused_at_bind():
    """The multi-token kernel reads a float32 pool: a ``state_dtype`` a deployment's YAML sets refuses the verifying
    Value's bind (a declared one is the binding's refusal)."""
    _, manager = _build(verifying=False)
    manager.state_dtype = torch.bfloat16
    with pytest.raises(ValueError, match="verify_span 4, and the pool stores the state in torch.bfloat16"):
        manager.bind_verify(K + 1)
    assert manager._verify_span == 1
    manager.bind_verify(1)


def test_a_flashinfer_without_the_multi_token_kernel_is_refused_at_bind(monkeypatch):
    """A worker whose FlashInfer has no ``gated_delta_rule_mtp`` refuses at bind, not with an ImportError mid-step."""
    _, manager = _build(verifying=False)
    manager._device = torch.device("cuda")
    monkeypatch.setitem(sys.modules, "flashinfer", sys.modules.get("flashinfer") or types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", types.ModuleType("flashinfer.gdn_decode"))
    monkeypatch.setattr(manager, "_warm_verify", lambda block: pytest.fail("warmed a kernel that doesn't import"))
    with pytest.raises(ValueError, match="gated_delta_rule_mtp, doesn't import"):
        manager.bind_verify(K + 1)


def test_a_flashinfer_exporting_the_multi_token_kernel_whose_kernel_didn_t_import_is_refused_at_bind(monkeypatch):
    """amd-flashinfer 0.6.18 exports ``gated_delta_rule_mtp`` with the CuTe kernel under it not imported (no cutlass),
    and a call raises TypeError: the module's ``_MTP_AVAILABLE`` says so, and the bind refuses."""
    _, manager = _build(verifying=False)
    manager._device = torch.device("cuda")
    gdn_decode = types.ModuleType("flashinfer.gdn_decode")
    gdn_decode._MTP_AVAILABLE = False

    def gated_delta_rule_mtp(**kwargs):
        raise TypeError("'NoneType' object is not callable")

    gdn_decode.gated_delta_rule_mtp = gated_delta_rule_mtp
    monkeypatch.setitem(sys.modules, "flashinfer", sys.modules.get("flashinfer") or types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", gdn_decode)
    monkeypatch.setattr(manager, "_warm_verify", lambda block: pytest.fail("warmed a kernel that didn't import"))
    with pytest.raises(ValueError, match="exports gated_delta_rule_mtp, but the kernel under it didn't import"):
        manager.bind_verify(K + 1)
    assert manager._verify_span == 1


def test_a_node_on_more_than_one_rank_is_refused_at_bind():
    """No test covers the rerun on a lockstep instance of several ranks yet; the refusal reads the instance's size,
    which every rank of it shares (two ranks here, whatever splits them)."""
    one = SimpleNamespace(world_size=1)
    two = SimpleNamespace(world_size=2, tp_group=one, sp_group=one)
    with pytest.raises(ValueError, match="runs on 2 ranks"):
        _build(comm_group=two)


@pytest.mark.parametrize("kept", [True, False])
def test_a_pool_that_keeps_prefix_snapshots_is_refused_at_bind(kept):
    """The pool places its prefix snapshots at each row's token count (`SlotState.tokens`), and its commit moves that
    count by a verify step's whole block, since the settle's kept counts stay on the device: a verifying Value
    refuses a pool that keeps snapshots. The same YAML on an engine that keeps no prefix cache for the pool binds."""
    pool_spec = _pool_spec()
    pool_spec.apply_yaml_overrides(prefix_slots=2)
    pool = RecurrentStatePool.build(pool_spec, EngineResourceInfo(
        device=CPU, prefix_caches=frozenset({POOL}) if kept else frozenset(),
    ))
    _, manager = _build(verifying=False)
    manager.bind_dependencies({POOL: pool})
    if not kept:
        manager.bind_verify(K + 1)
        assert manager._verify_span == K + 1
        return
    with pytest.raises(ValueError, match="verify_span 4, and the pool keeps 2 prefix snapshots"):
        manager.bind_verify(K + 1)
    assert manager._verify_span == 1
