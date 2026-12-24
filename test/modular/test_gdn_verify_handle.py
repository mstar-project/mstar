"""Speculative decoding: a GDN verify step driven through the state contract, as a model on it runs one: the step
expanded by `state_steps` from what it lists (`ArrayStep(verify=...)`), then `calls.causal_conv` and
`calls.gated_delta_net` on model layers 1 and 3, which the pool holds at indices 0 and 1, then `calls.settle`. The
GDN resource learns the step verifies from the step's own flag, the settle reruns the views those layers ran on.

On the CPU, through the resource's torch stand-ins for the kernels."""
from __future__ import annotations

import pytest
import test_gdn_verify as T
import torch

from mstar.engine.resources.recurrent.config import DeltaNetGeometry
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Causal,
    CausalConv,
    Entry,
    GatedDeltaNet,
    KVEntry,
    Read,
    TensorType,
    Value,
)
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs, state_steps
from mstar.engine.state.calls import causal_conv, gated_delta_net, settle

MODEL_LAYERS = (1, 3)

_uncompiled = T._uncompiled


def _arrays(span: int = T.K + 1, state_dtype=torch.float32, g=T.GEOMETRY):
    entry = Entry({
        "state": TensorType((g.num_v_heads, g.head_k_dim, g.head_v_dim), dtype=state_dtype),
        "conv": TensorType((g.conv_dim, g.conv_kernel_size - 1), dtype=None),
    })
    array = Value(T.POOL, nodes={"LLM"}, layers=frozenset(MODEL_LAYERS), entry=entry,
                  updates={"conv": CausalConv(), T.LIN: GatedDeltaNet(qk_l2norm=True)}, verify_span=span)
    holder = Array("kv", nodes={"LLM"}, layers=frozenset(MODEL_LAYERS), entry=KVEntry(heads=1, head_dim=8),
                   max_len=1, reads={"attn": Read(mask=Causal(), op=Attend(q_heads=1))})
    return holder, array


def _handle(pool, manager, span: int = T.K + 1):
    holder, array = _arrays(span)
    return build_handle(array, {T.POOL: pool, T.LIN: manager}, _resolve([holder, array], StateSetup()))


def _hstep(h, pool, manager, rows, walk, inputs, kept=None, verify=None):
    rids = list(rows)
    ctx = StepContext(request_ids=rids, graph_walk=walk, slot=0, capture=False)
    segments = [Segment(rid, "main", span) for rid, span in rows.items()]
    verify = kept is not None if verify is None else verify
    step = state_steps(SubmoduleStep(segments=segments, state={T.POOL: ArrayStep(verify=verify)}), {T.POOL: h},
                       graph_walk=walk)
    step.set_ctx(ctx)
    rstep, lstep = step.steps[T.POOL], step.steps[T.LIN]
    assert lstep.speculative is verify, "the resource's step carries the step's own verify flag"
    assert pool.admit(rstep, ctx).ok
    ctx.plan_results[T.POOL] = pool.plan(rstep, ctx)
    manager.plan(lstep, ctx)
    h.begin_step(step)
    for i, (x, a, b) in enumerate(inputs):
        w = T.WEIGHTS[i]
        # a copy: a one-token conv writes its outputs over its input, which the reference reads after
        qkv = causal_conv(h, MODEL_LAYERS[i], x.clone(), weight=w.conv_w, bias=w.conv_b)
        q, k, v = T._split(qkv)
        gated_delta_net(h, MODEL_LAYERS[i], q, k, v, a, b, w.a_log, w.dt_bias)
    if kept is not None:
        settle(h, kept)
    h.check_step(step)
    h.end_step(step)
    pool.commit(rstep, ctx)


@pytest.mark.parametrize("accepted", range(T.K + 1))
def test_a_verify_step_through_the_handle_settles_each_layer_at_the_kept_tokens(accepted):
    """The conv windows and states of both layers end as the prompt and the kept tokens leave them, on any walk name:
    the step's flag says it verifies."""
    pool, manager = T._build()
    h = _handle(pool, manager)
    T._add(pool, 1)
    prompt = T._inputs(5, seed=1)
    _hstep(h, pool, manager, {1: 5}, T.PREFILL, prompt)
    block = T._inputs(T.K + 1, seed=2)
    _hstep(h, pool, manager, {1: T.K + 1}, "any_walk", block, kept=torch.tensor([accepted + 1]))
    T._assert_rows(pool, {1: T._cat(prompt, T._head(block, accepted + 1))})


def test_a_step_that_doesnt_verify_on_a_verifying_value_runs_as_a_plain_step():
    """The same Value's prompt and one-token steps run the plain kernels and write the state, with no settle."""
    pool, manager = T._build()
    h = _handle(pool, manager)
    T._add(pool, 1)
    prompt, token = T._inputs(5, seed=1), T._inputs(1, seed=2)
    _hstep(h, pool, manager, {1: 5}, T.PREFILL, prompt)
    _hstep(h, pool, manager, {1: 1}, T.VERIFY, token, verify=False)
    assert manager._verify_block is None and not manager._kept_delta
    T._assert_rows(pool, {1: T._cat(prompt, token)})


def test_a_verify_step_whose_calls_dont_settle_is_refused():
    """The state contract's guard: a verify step on a Value that declares a verify span ends with a settle, or its
    state keeps every token the block ran."""
    pool, manager = T._build()
    h = _handle(pool, manager)
    T._add(pool, 1)
    _hstep(h, pool, manager, {1: 5}, T.PREFILL, T._inputs(5, seed=1))
    with pytest.raises(ValueError, match="ends with no settle"):
        _hstep(h, pool, manager, {1: T.K + 1}, T.VERIFY, T._inputs(T.K + 1, seed=2), verify=True)


@pytest.mark.parametrize("kept", [torch.tensor([2.0]), torch.tensor([2, 2]), torch.tensor([[2]])],
                         ids=["float", "two-rows", "two-dims"])
def test_counts_that_aren_t_one_int_per_row_are_refused_before_the_gdn_settle(kept):
    """The rerun would truncate a fractional count, or broadcast or drop counts over rows: the contract refuses them
    before the resource sees them, and the step stays unsettled for its guard."""
    pool, manager = T._build()
    h = _handle(pool, manager)
    T._add(pool, 1)
    _hstep(h, pool, manager, {1: 5}, T.PREFILL, T._inputs(5, seed=1))
    with pytest.raises(ValueError, match=r"settle with .* counts of shape .*, and a verify step of 1 rows takes one "
                                         "int count per row"):
        _hstep(h, pool, manager, {1: T.K + 1}, T.VERIFY, T._inputs(T.K + 1, seed=2), kept=kept)
    assert not h.verify._settled and manager._kept_delta, "the GDN settle never ran its rerun"


def test_a_settle_the_gdn_plan_didnt_prepare_raises_and_leaves_the_step_unsettled():
    """A resource that planned no verify step under a Value step that says it verifies (here: the resource's plan
    given a plain step by hand) raises at the settle, and the step stays unsettled for the contract's guard."""
    pool, manager = T._build()
    h = _handle(pool, manager)
    T._add(pool, 1)
    _hstep(h, pool, manager, {1: 5}, T.PREFILL, T._inputs(5, seed=1))
    ctx = StepContext(request_ids=[1], graph_walk=T.VERIFY, slot=0, capture=False)
    step = state_steps(SubmoduleStep(segments=[Segment(1, "main", T.K + 1)],
                                     state={T.POOL: ArrayStep(verify=True)}), {T.POOL: h}, graph_walk=T.VERIFY)
    step.set_ctx(ctx)
    assert pool.admit(step.steps[T.POOL], ctx).ok
    ctx.plan_results[T.POOL] = pool.plan(step.steps[T.POOL], ctx)
    manager.plan(T._lin_step(step.steps[T.LIN].segments, T.PREFILL), ctx)
    h.begin_step(step)
    for i, (x, a, b) in enumerate(T._inputs(T.K + 1, seed=2)):
        w = T.WEIGHTS[i]
        q, k, v = T._split(causal_conv(h, MODEL_LAYERS[i], x, weight=w.conv_w, bias=w.conv_b))
        gated_delta_net(h, MODEL_LAYERS[i], q, k, v, a, b, w.a_log, w.dt_bias)
    with pytest.raises(RuntimeError, match="settle on a step that doesn't verify"):
        settle(h, torch.tensor([2]))
    assert not h.verify._settled
    with pytest.raises(ValueError, match="ends with no settle"):
        h.check_step(step)


def test_a_verifying_value_reads_whole_before_its_update():
    """GDN keeps no verify blocks, so a read before the layer's update reads the entry the step starts from."""
    pool, manager = T._build()
    h = _handle(pool, manager)
    h.verify.check_read()


def test_a_declared_bf16_state_refuses_a_verify_span():
    """The multi-token kernel reads a float32 state, so a Value declaring a bf16 one that the pool keeps in bf16
    (K = V = 128, `bf16_gdn_state_fits`) refuses a verify span at build, before any resource exists. At span 1 the
    same declaration builds, and so does a bf16 declaration the pool keeps in float32 anyway."""
    wide = DeltaNetGeometry(num_k_heads=1, num_v_heads=2, head_k_dim=128, head_v_dim=128, conv_kernel_size=4)
    with pytest.raises(ValueError, match="verify_span 4 beside a state stored in torch.bfloat16"):
        build_specs(list(_arrays(state_dtype=torch.bfloat16, g=wide)))
    build_specs(list(_arrays(span=1, state_dtype=torch.bfloat16, g=wide)))
    build_specs(list(_arrays(state_dtype=torch.bfloat16)))
