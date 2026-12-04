"""A read that runs the dense kernel on its eager steps and the paged kernel on the steps a graph replays.

Cosmos3 denoises on FlashInfer's paged kernel when a step holds a slot lease, since only that kernel captures, and on
FA3's dense kernel otherwise, which is faster eager. A step planned on one kernel and run on the other attends a plan
it never built. A step that keeps its adds runs the paged kernel too, as main's window commit did: every later step
attends what it keeps, so a commit on the dense kernel changed a kv request's second window from its first step. Each
rule is checked over CPU stand-ins, and each refusal names the array and the cause.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from test_state_calls import (
    DIM,
    HEADS,
    LAYERS,
    SLOTS,
    TOKENS,
    _array,
    _ctx,
    _refused,
    _StubAttn,
    _StubDense,
    _StubKV,
    _tensors,
)
from test_state_kept_reads import _CpuVarlenSdpa

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.resources.attn.base import EagerSlotKey
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttnBackend
from mstar.engine.resources.attn.dense import DenseAttentionManager
from mstar.engine.resources.kv.config import (
    KVReqConfig,
    KVSpec,
    KVStep,
    PagedKVConfig,
    RetentionPolicy,
    Span,
    SpanKind,
)
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import Array, ArrayStep, Attend, Bidirectional, Block, Causal, KeptWindow, Layout, Read
from mstar.engine.state.adapters import (
    PageWindowEagerDense,
    build_specs,
    kv_layouts,
    node_handles,
    state_setup,
    state_steps,
)
from mstar.engine.state.analysis import deployment_problems
from mstar.model.base import LabelLayout

EAGER = {"attn_gen": {"eager_backend": "dense"}}


def _eager(**reads) -> Array:
    """A kept array read as Cosmos3's is: causally on its prefill walk and as a whole on its generation walk."""
    attend = Attend(q_heads=HEADS)
    return _array(reads=reads or {
        "attn": Read(mask=Causal(), op=attend, walks=frozenset({"prefill"})),
        "attn_gen": Read(mask=Bidirectional(), op=attend, walks=frozenset({"gen"})),
    })


def _handle(kv=None, paged=None, dense=None, array=None):
    """Built as a node builds it, with the setup the model's kernel settings give."""
    array = array or _eager()
    setup, problems = state_setup({}, [array], EAGER)
    assert not problems
    model = SimpleNamespace(declare_state=lambda: [array], get_combined_graph_walks=lambda: {})
    resources = {"kv": kv or _StubKV(), "attn": paged or _StubAttn(), "attn_gen": dense or _StubDense()}
    return node_handles(model, "LLM", resources, setup=setup)["kv"]


def _expanded(h, leased: bool, keep: bool = False) -> SubmoduleStep:
    """``h``'s step on the generation walk. A leased one is its capture, since a replay makes no call."""
    step = SubmoduleStep(segments=[Segment(1, "main", TOKENS)], state={"kv": ArrayStep(keep=keep)})
    expanded = state_steps(step, {"kv": h}, graph_walk="gen", leased=leased)
    lease = _ctx(leased=leased).slot_lease
    expanded.set_ctx(StepContext(request_ids=(1,), graph_walk="gen", slot=0, capture=leased, slot_lease=lease))
    return expanded


def test_an_eager_read_builds_the_dense_kernel_under_its_own_key():
    setup, _ = state_setup({}, [_eager()], EAGER)
    specs = {spec.resource_key: spec for spec in build_specs([_eager()], kernel_settings=EAGER, setup=setup)
             if isinstance(spec, AttentionSpec)}
    assert specs.keys() == {"attn", "attn_gen"}, "the two reads would not share the paged spec"
    assert specs["attn_gen"].config.backend is AttnBackend.DENSE, "the eager steps would run the paged kernel"


def test_the_split_checks_take_an_eager_read_for_a_paged_one():
    setup, _ = state_setup({}, [_eager()], EAGER)
    sdpa_reads = [read for read, binding in setup.by_read.items() if not binding.plans]
    assert sdpa_reads == [], "the engine and validate_deployment would raise reading plans on the eager binding"


def test_a_leased_step_plans_the_paged_kernel_and_others_the_dense():
    h = _handle()
    assert {leased: sorted(_expanded(h, leased).steps.keys() - {"kv"}) for leased in (False, True)} == {
        False: ["attn_gen"], True: ["attn"],
    }, "a captured step would replay a plan on the dense kernel, which has no graph"


@pytest.mark.parametrize("leased", [False, True], ids=["eager", "leased"])
def test_the_handle_runs_the_kernel_its_step_planned(leased):
    paged, dense = _StubAttn(), _StubDense()
    h = _handle(paged=paged, dense=dense)
    step = _expanded(h, leased)
    h.begin_step(step)
    q, k, v = _tensors()
    h.add(0, k=k, v=v)
    h.read(0, q)
    ran, idle = (paged, dense) if leased else (dense, paged)
    assert ran.runs and not idle.runs, "the read would attend through a plan its step didn't build"


def test_a_step_that_keeps_its_adds_runs_the_paged_kernel():
    paged, dense = _StubAttn(), _StubDense()
    h = _handle(paged=paged, dense=dense)
    step = _expanded(h, leased=False, keep=True)
    h.begin_step(step)
    q, k, v = _tensors()
    h.add(0, k=k, v=v)
    h.read(0, q)
    assert paged.runs and not dense.runs, "later steps would attend entries the dense kernel computed"


def test_an_eager_read_runs_the_paged_leg_before_its_first_step():
    paged = _StubAttn()
    h = _handle(paged=paged)
    assert h.reads["attn_gen"] is paged and all(h._attn[layer] is paged for layer in range(LAYERS)), (
        "a capture's preparing pass reads the handle before any step opens it"
    )


@pytest.mark.parametrize("kernel", [_StubAttn, _StubDense], ids=["reads_pages", "takes_kv_at_the_read"])
def test_a_kept_add_reaches_the_pages(kernel):
    """Whatever kernel the step's read runs, including one that attends the add's own k and v and writes no page."""
    kv = _StubKV()
    h = _handle(kv=kv, paged=kernel())
    step = _expanded(h, leased=False, keep=True)
    h.begin_step(step)
    q, k, v = _tensors()
    for layer in range(LAYERS):
        h.add(layer, k=k, v=v)
        h.read(layer, q)
    h.check_step(step)
    assert kv.writes == [(layer, "main") for layer in range(LAYERS)], "the commit would keep entries no page holds"


@pytest.mark.parametrize("value", ["dense", "paged"])
def test_an_eager_kernel_pairs_only_with_a_paged_read(value):
    within = _array(max_len=0, reads={"vision": Read(mask=Block(), op=Attend(q_heads=HEADS))})
    _refused(r"kernel_settings\['vision'\] sets \['eager_backend'\]",
             lambda: build_specs([within], kernel_settings={"vision": {"eager_backend": value}}))
    if value != "dense":
        setup, _ = state_setup({}, [_eager()], {"attn_gen": {"eager_backend": value}})
        _refused(r"kernel_settings\['attn_gen'\] sets \['eager_backend'\]",
                 lambda: build_specs([_eager()], kernel_settings={"attn_gen": {"eager_backend": value}}, setup=setup))


def test_an_eager_read_does_not_hold_its_group_s_key():
    attend = Attend(q_heads=HEADS)
    first = _eager(
        attn_gen=Read(mask=Bidirectional(), op=attend, walks=frozenset({"gen"})),
        attn=Read(mask=Causal(), op=attend, walks=frozenset({"prefill"})),
    )
    _refused(r"Array 'kv': no layout yet: reads\['attn_gen'\] builds a second spec under its own key",
             lambda: state_setup({}, [first], EAGER))


def test_an_eager_kernel_runs_only_a_bidirectional_read():
    attend = Attend(q_heads=HEADS)
    causal = _eager(
        attn=Read(mask=Causal(), op=attend, walks=frozenset({"prefill"})),
        attn_gen=Read(mask=Causal(), op=attend, walks=frozenset({"gen"})),
    )
    setup, problems = state_setup({}, [causal], EAGER)
    assert problems == [
        "kernel_settings['attn_gen']: eager_backend dense: Array 'kv': no layout yet: reads['attn_gen'].mask must be "
        "Bidirectional to take eager_backend dense, since the dense kernel has no causal plan and no window"
    ]
    assert "attn_gen" not in setup.by_read, "a causal read would attend past its mask on the dense kernel"


def test_an_eager_kernel_runs_only_a_read_at_the_default_scale():
    attend = Attend(q_heads=HEADS, scale=0.5)
    scaled = _eager(
        attn=Read(mask=Causal(), op=attend, walks=frozenset({"prefill"})),
        attn_gen=Read(mask=Bidirectional(), op=attend, walks=frozenset({"gen"})),
    )
    setup, problems = state_setup({}, [scaled], EAGER)
    assert problems == [
        "kernel_settings['attn_gen']: eager_backend dense: Array 'kv': no layout yet: reads['attn_gen'].op.scale must "
        "be None to take eager_backend dense, since the dense kernel attends at head_dim ** -0.5 and the paged one at "
        "the scale"
    ]
    assert "attn_gen" not in setup.by_read, "the eager steps would attend at another scale than the leased ones"


def _windowed_pool(page_size: int, sink: int, window: int, exact: bool = True) -> KVManager:
    """A CPU pool of one layer of one head of one value, whose entries hold their log positions, with request ``a``
    under a retention of ``sink`` and ``window``, exact or of whole pages."""
    cfg = PagedKVConfig(
        num_layers=1, num_qo_heads=1, num_kv_heads=1, head_dim=1, max_seq_len=64 * page_size, max_num_pages=64,
        page_size=page_size,
    )
    pool = KVManager(
        cfg=cfg, name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")), device=torch.device("cpu"),
        dtype=torch.float32,
    )
    layout = LabelLayout(growth=(("rollout", 1),), retention=RetentionPolicy(window, sink, exact=exact))
    request = KVReqConfig(needed_labels=["main"])
    request.apply_conductor_config(kv_layout={"main": layout.row()}, loop_caps={"rollout": 10_000})
    pool.ingest_request("a", overrides=request)
    return pool


def _commit(pool: KVManager, ctx: StepContext, start: int, span: int) -> None:
    """Keep ``span`` entries holding the log positions from ``start``."""
    step = KVStep(segments=(Segment("a", "main", span),))
    assert pool.admit(step, ctx).ok
    pool.plan(step, ctx)
    pool.write_kv(*([torch.arange(start, start + span, dtype=torch.float32)[:, None, None]] * 2), layer_idx=0,
                  label="main")
    pool.commit(step, ctx)


def _reference_context(sink: int, window: int, page_size: int, committed: int, released: int) -> tuple[list[int], int]:
    """What Cosmos3's block-causal reference attends after a commit, and what it has released by then: the ``sink``
    prompt entries, the frames that share the prompt's last page, and the frames past those it released
    (``Cosmos3Pipeline.windowed_kv``'s ``_release`` and ``_ctx``, mstar/model/cosmos3/tests/pipeline.py)."""
    first = -(-sink // page_size)
    stream = committed - released
    pages = min(max(stream - sink - window, 0) // page_size, stream // page_size - first)
    released += max(pages, 0) * page_size
    keep = first * page_size - sink
    frames = list(range(sink, committed))
    return [*range(sink), *frames[:keep], *frames[keep + released:]], released


@pytest.mark.parametrize("page_size", [16, 128])
def test_a_window_of_whole_pages_attends_what_the_reference_keeps(page_size):
    """After a prompt that ends inside a page and each of 30 window commits, a denoise step on the dense kernel and a
    commit on the paged one both attend every entry the stream holds, which is the reference's context."""
    sink, window, frame = 2 * page_size + 5, 3 * page_size + 7, page_size // 2 + 3
    pool = _windowed_pool(page_size, sink, window, exact=False)
    dense = DenseAttentionManager(
        kv_cache="kv", device=torch.device("cpu"), dtype=torch.float32, kv_config=pool.config,
        wrapper_class=_CpuVarlenSdpa,
    )
    ctx = StepContext(request_ids=("a",), graph_walk="rollout", slot=0, capture=False)
    _commit(pool, ctx, 0, sink)
    start, released = sink, 0
    for commit in range(30):
        _commit(pool, ctx, start, frame)
        start += frame
        expected, released = _reference_context(sink, window, page_size, start, released)
        denoise = KVStep(segments=(Segment("a", "main", 4),), commit=False)
        assert pool.admit(denoise, ctx).ok
        planned = pool.plan(denoise, ctx)["main"]
        plan = dense._build_plan(planned, False, EagerSlotKey(label="main", slot=0))
        k, _ = dense._prefix_kv(plan.segments[0], 0, pool.layer_view(0))
        pool.commit(denoise, ctx)
        (view,) = planned.views
        held = pool.layer_view(0)[view.page_idxs, 0].flatten()[:view.length - view.to_compute]
        assert k.flatten().long().tolist() == expected, f"the denoise after commit {commit} left the reference"
        assert held.long().tolist() == expected, f"the pages after commit {commit} hold other entries than it attends"
    assert released > 2 * window, "the stream never released, so the window was never cut"


# Cosmos3's windowed generation read beside its prefill read


def _windowed(whole_pages: bool = False) -> Array:
    """A windowed array read as Cosmos3's: causally on its prefill walk and through a kept window on its generation
    walk, cut by entry or, as Cosmos3 cuts it, on whole pages."""
    attend = Attend(q_heads=HEADS)
    window = Bidirectional(kept_window=True, whole_pages=whole_pages)
    return _array(reads={
        "attn": Read(mask=Causal(), op=attend, walks=frozenset({"prefill"})),
        "attn_gen": Read(mask=window, op=attend, walks=frozenset({"gen"})),
    })


def _span(walk: str, length: int) -> Span:
    return Span(SpanKind.ROWS, walk, length, length, "rows")


def _laid_out(layout: Layout):
    return kv_layouts([_windowed()], {"kv": {"main": layout}}, {})["kv"]["main"]


@pytest.mark.parametrize("settings", [{}, EAGER])
def test_a_window_cut_by_entry_beside_a_prefill_read_has_no_layout(settings):
    """The gathered kept-window kernel is a spec of its own, over the layers the prefill read's paged spec covers, and
    the dense kernel has no pair for it."""
    _refused(r"Array 'kv': no layout yet: reads\['attn'\] and reads\['attn_gen'\] build different specs and both "
             "cover layer 0", lambda: state_setup({}, [_windowed()], settings))


def test_a_window_of_whole_pages_runs_the_kernels_of_a_read_with_no_window():
    """The paged kernel attends every entry the pages hold, so the read shares the prefill read's paged spec, with or
    without its eager kernel, and its layout keeps a retention that releases whole pages."""
    array = _windowed(whole_pages=True)
    setup, problems = state_setup({}, [array], EAGER)
    assert not problems and type(setup.by_read["attn_gen"]) is PageWindowEagerDense
    assert [type(spec) for spec in build_specs([array])] == [KVSpec, AttentionSpec]
    layout = Layout(spans=(_span("prefill", 4), _span("gen", 20)), kept_windows={"attn_gen": KeptWindow(4, window=8)})
    retention = kv_layouts([array], {"kv": {"main": layout}}, {})["kv"]["main"].retention
    assert retention == RetentionPolicy(8, 4), "an exact retention would release other pages than the reference"


def test_a_neighbour_read_stays_inside_the_sink():
    layout = Layout(spans=(_span("prefill", 10), _span("gen", 20)), kept_windows={"attn_gen": KeptWindow(4, window=8)})
    with pytest.raises(RuntimeError, match=r"a span of walk 'prefill' ends at entry 10, past the 4 entries "
                                           r"reads\['attn_gen'\]'s kept window never releases"):
        _laid_out(layout)


def test_growth_beside_a_released_window_has_no_layout():
    layout = Layout(spans=(_span("prefill", 4),), growth=(("rollout", 8),),
                    kept_windows={"attn_gen": KeptWindow(4, window=8)})
    with pytest.raises(RuntimeError, match=r"\['main'\]\.growth: a loop's entries name no walk"):
        _laid_out(layout)


@pytest.mark.parametrize(("window", "fast"), [(64 * 16, True), (64 * 16 - 1, False)], ids=["never", "releases"])
def test_a_window_that_never_releases_keeps_the_commit_fast_path(monkeypatch, window, fast):
    """Every Cosmos3 request on a windowed deployment keeps a window, the reasoner's of the array's whole length. One
    that releases nothing moves its counts in the arena's one call, as a request with no window does, so a reasoner
    decode step's commit doesn't walk its rows in Python."""
    pool = _windowed_pool(page_size=16, sink=0, window=window, exact=False)
    arena_calls = []

    class _Arena:
        """The pool's arena, counting its one-call commits."""

        def __init__(self, arena):
            self._arena = arena

        def __getattr__(self, name):
            return getattr(self._arena, name)

        def commit_rows(self, *args):
            arena_calls.append(args)
            return self._arena.commit_rows(*args)

    monkeypatch.setattr(pool, "_arena", _Arena(pool._arena))
    _commit(pool, StepContext(request_ids=("a",), graph_walk="rollout", slot=0, capture=False), 0, 20)
    assert bool(arena_calls) is fast, (
        "a window that releases nothing should commit in the arena's call, and one that releases row by row"
    )
    assert pool._streams["a"]["main"].stored_len == 20


def test_a_window_of_max_len_never_releases():
    """Cosmos3 gives a request that isn't kv mode a window of the array's whole length, so the prefill read may reach
    past the empty sink."""
    layout = Layout(spans=(_span("prefill", 10), _span("gen", 20)),
                    kept_windows={"attn_gen": KeptWindow(0, window=SLOTS)})
    retention = _laid_out(layout).retention
    assert retention == RetentionPolicy(SLOTS, 0, exact=True) and not retention.can_release(SLOTS), (
        "a window of the array's length would release entries the prefill read reaches"
    )


def test_a_window_that_never_releases_keeps_the_intake_checks():
    """A request past the pool's length is refused, and its loop's room counted, under a window that never releases as
    with no window; only a window that releases keeps fewer entries than its positions."""
    spec = KVSpec(resource_key="kv", nodes={"dit"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, page_size=16, max_num_pages=64,
    ))
    resolve_spec_dependencies([spec, AttentionSpec(resource_key="attn", nodes={"dit"}, config=AttentionConfig("kv"))])
    never = LabelLayout(growth=(("rollout", 1),), retention=RetentionPolicy(64, 0, exact=True))
    request = KVReqConfig(needed_labels=["main"])
    request.apply_conductor_config(kv_layout={"main": never.row()}, loop_caps={"rollout": 100})
    assert request.loop_room(spec) == {"rollout": 64}, "the loop would run past the pool's length"
    with pytest.raises(ValueError, match="this request needs 100 positions of 'main', past the model's context of 64"):
        request.validate(spec)


def test_a_windowed_array_takes_no_max_seq_len_past_its_max_len():
    """The sink guard reads the array's max_len and the intake the pool's max_seq_len, so the two must agree."""
    model = SimpleNamespace(declare_state=lambda: [_windowed()])
    assert deployment_problems(model, {"kv": {"max_seq_len": 2 * SLOTS}}) == [
        f"Array 'kv': resources.kv.max_seq_len is {2 * SLOTS}, past its max_len of {SLOTS}, which its kept window's "
        "requests are checked against; raise max_len"
    ], "a request past max_len would release entries under a window the guard let through"


@pytest.mark.parametrize("kept", [False, True])
def test_a_max_seq_len_is_held_to_max_len_only_under_a_kept_window(kept):
    """An array with no bound has no ``max_len`` to compare, with a kept window (token2wav's) or without, and one with
    no kept window has no sink guard."""
    unbounded = _windowed() if kept else _eager()
    object.__setattr__(unbounded, "max_len", None)
    model = SimpleNamespace(declare_state=lambda: [unbounded])
    assert deployment_problems(model, {"kv": {"max_seq_len": 2 * SLOTS}}) == [], "validation raised before reporting"


# A capture of the paged leg


class _StubPaged(_StubAttn):
    """Records its runs instead of reading the pool's pages."""

    def run(self, q, label=None, kv_cache_layer=None, k=None, v=None, layer_idx=None):
        self.runs.append((layer_idx, label))
        return q


def test_a_capture_warms_a_kept_window_read_up_on_its_padding_row():
    """A capture runs its step eagerly on padding rows before it records, and a padding row opens with no layout, so
    with no kept window. Refused as a request with no window is, no windowed Cosmos3 config that captures could boot."""
    pool = KVManager(
        cfg=PagedKVConfig(num_layers=LAYERS, num_qo_heads=HEADS, num_kv_heads=HEADS, head_dim=DIM, max_seq_len=SLOTS,
                          max_num_pages=8, page_size=16),
        name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")), device=torch.device("cpu"),
        dtype=torch.float32,
    )
    pool.build_accelerator_graph_buffers([], 1, TOKENS)
    pool.ingest_capture_row(-2)
    paged = _StubPaged()
    h = _handle(kv=pool, paged=paged, array=_windowed(whole_pages=True))
    step = SubmoduleStep(segments=[Segment(-2, "main", TOKENS)], state={"kv": ArrayStep(keep=False)})
    step = state_steps(step, {"kv": h}, graph_walk="gen", leased=True)
    lease = _ctx(leased=True).slot_lease
    ctx = StepContext(request_ids=(-2,), graph_walk="gen", slot=0, capture=True, slot_lease=lease)
    step.set_ctx(ctx)
    assert pool.admit(step.steps["kv"], ctx).ok
    pool.plan(step.steps["kv"], ctx)
    q, k, v = _tensors()
    step.begin_calls()
    for layer in range(LAYERS):
        h.add(layer, k=k, v=v)
        h.read(layer, q)
    step.check_calls()
    step.end_calls()
    assert paged.runs == [(layer, "main") for layer in range(LAYERS)], "the capture would record no paged read"

