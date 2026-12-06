"""Windows a read keeps: a kept window on the bidirectional mask, and a window of frames.

LingBot World keeps a sink and the latest frames of its rollout, at sizes that follow each request's resolution, and
Waypoint keeps a ring of frames per layer. A window planned wrong changes what every later frame sees, with no error of
its own, so each declaration today's resources can't plan is refused when the specs are built, naming the read.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import CommGroup, WorkerParallelGroups
from mstar.engine.engine import Engine
from mstar.engine.precision import NodePrecision
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec, AttentionStep, AttnBackend
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import (
    KVReqConfig,
    KVSpec,
    PagedKVConfig,
    RetentionPolicy,
    RingKVConfig,
    RingKVLayerConfig,
    RingKVStep,
)
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.ring import RingKVManager
from mstar.engine.resources.kv.rolling import RollingKVReqConfig, RollingKVStep, RollingPosition
from mstar.engine.resources.kv.rolling.manager import RollingKVManager, row_layout
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.sequence_shard import SeqShardSpec
from mstar.engine.resources.step import Segment, StepContext, SubmoduleStep
from mstar.engine.state import (
    Array,
    ArrayStep,
    Attend,
    Bidirectional,
    Causal,
    Entry,
    Fork,
    FrameWindow,
    KeptWindow,
    KVEntry,
    Layout,
    Positions,
    Read,
    Rope,
    TensorType,
    Window,
    add_read,
    at_last_token,
    causal_conv,
    host,
    position,
    positions,
    rope,
)
from mstar.engine.state.adapters import (
    ROLLING,
    RingHandle,
    build_specs,
    kv_layouts,
    node_handles,
    state_steps,
    storage_of,
)
from mstar.engine.state.analysis import state_declaration_problems
from mstar.engine.state.calls import kernel_setting
from mstar.graph.base import GraphNode, Loop
from mstar.model.base import KVLabel, LabelLayout, PrefixKeys
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ChunkingPolicy

HEADS, DIM = 2, 8


def _array(name="kv", *, reads, max_len=64, **fields) -> Array:
    return Array(name, **{
        "nodes": {"dit"}, "layers": {0, 1}, "entry": KVEntry(heads=HEADS, head_dim=DIM), "max_len": max_len,
        "reads": reads, **fields,
    })


def _read(mask, **fields) -> Read:
    return Read(mask=mask, op=Attend(q_heads=HEADS), **fields)


@pytest.mark.parametrize(("make", "message"), [
    (lambda: Bidirectional(kept_window=1), "Bidirectional.kept_window must be a bool, got 1"),
    (lambda: Bidirectional(kept_window=True, whole_pages=1), "Bidirectional.whole_pages must be a bool, got 1"),
    (lambda: Bidirectional(whole_pages=True), "Bidirectional.whole_pages cuts a kept window, and kept_window is False"),
    (lambda: KeptWindow(-1, window=4), "KeptWindow.sink must be an int >= 0, got -1"),
    (lambda: KeptWindow(2, window=-1), "KeptWindow.window must be an int >= 0, got -1"),
    (lambda: KeptWindow(0, window=0), "KeptWindow keeps nothing: its sink and its window are both 0"),
    (lambda: KeptWindow(2.0, window=4), "KeptWindow.sink must be an int >= 0, got 2.0"),
    (lambda: KeptWindow(True, window=4), "KeptWindow.sink must be an int >= 0, got True"),
    (lambda: FrameWindow(0, frames=16), "FrameWindow.tokens must be a positive int, got 0"),
    (lambda: FrameWindow(512, frames=0), "FrameWindow.frames must be a positive int, got 0"),
    (lambda: FrameWindow(512, frames=16, stride=0), "FrameWindow.stride must be a positive int, got 0"),
    (lambda: FrameWindow(512, frames=12, stride=8), "FrameWindow.frames must be a multiple of stride 8, got 12"),
    (lambda: Window(4, prompt=1), "Window.prompt must be a bool, got 1"),
], ids=[
    "kept_window_int", "whole_pages_int", "whole_pages_alone", "sink_negative", "window_negative", "window_zero",
    "sink_float", "sink_bool", "tokens_zero", "frames_zero", "stride_zero", "frames_off_stride", "prompt_int",
])
def test_a_window_refuses_its_own_bad_fields(make, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        make()


class _Model:
    """Node ``dit`` prefills from ids, then decodes in loop ``loop``, under the policies and prefix keys given."""

    def __init__(self, *arrays, chunked=(), kv_labels=None, rebuilt=False):
        self.arrays = list(arrays)
        self.chunked = chunked
        self.labels = kv_labels or {}
        self.rebuilt = rebuilt

    def declare_state(self):
        return self.arrays

    def get_graph_walk_graphs(self):
        return {
            "prefill": GraphNode(name="dit", input_names=["ids"], outputs=[]),
            "decode": Loop(section=GraphNode(name="dit", input_names=[], outputs=[]), max_iters=8, outputs=[],
                           name="loop"),
        }

    def get_combined_graph_walks(self):
        return {}

    def get_chunking_policies(self):
        return {"dit": (ChunkingPolicy(walks=self.chunked, chunkable=True),)} if self.chunked else {}

    def kv_labels(self):
        return self.labels

    def rebuild_policies(self):
        if not self.rebuilt:
            return {}
        return {"dit": RebuildPolicy(walks=frozenset({"prefill"}), ids_input="ids", sample_output="token", loop="loop")}


def test_a_rebuild_refuses_a_kept_window_on_its_decode_walks():
    """A rebuild recomputes the decode steps in prefill rows, where a kept window cuts other entries than each step
    saw. Only the kept window takes the loop's walks."""
    kept = _array(reads={"attn": _read(Bidirectional(kept_window=True), walks={"decode"})})
    assert state_declaration_problems(_Model(kept, rebuilt=True, kv_labels={"kv": {"main": KVLabel()}})) == [
        "Array 'kv'.reads['attn']: Bidirectional on walk 'decode', which dit's rebuild policy replaces with its "
        "prefill rows. A kept window cuts other entries from a prefill row than from the steps it replaces, so drop "
        "the rebuild policy"
    ]
    plain = _array(reads={"attn": _read(Bidirectional(), walks={"decode"})})
    assert state_declaration_problems(_Model(plain, rebuilt=True)) == [], (
        "a plain Bidirectional read on decode walks was refused"
    )


def test_a_rebuild_refuses_a_window_beside_the_prompt():
    """A rebuild recomputes the replies in prefill rows of several queries past the prompt, which a window beside the
    prompt can't run (Unlimited-OCR's R-SWA), so its node drops no request."""
    prompted = _array(reads={"attn": _read(Window(4, prompt=True))})
    assert state_declaration_problems(_Model(prompted, rebuilt=True)) == [
        "Array 'kv'.reads['attn']: Window on walk 'decode', which dit's rebuild policy replaces with its prefill rows. "
        "A window beside the prompt runs one query a row past the prompt, and a prefill row of the replies holds "
        "several, so drop the rebuild policy"
    ]
    assert state_declaration_problems(_Model(prompted)) == []
    assert state_declaration_problems(_Model(_array(reads={"attn": _read(Window(4))}), rebuilt=True)) == [], (
        "a plain Window read was refused a rebuild"
    )


@pytest.mark.parametrize(("kwargs", "cause"), [
    ({"chunked": ("prefill",)}, "which a chunking policy splits across steps"),
    ({"kv_labels": {"kv": {"main": KVLabel(keys=PrefixKeys("ids", ("prefill",)))}}}, "keys for prefix reuse"),
    ({"rebuilt": True}, "which dit's rebuild policy runs it again"),
], ids=["chunked", "keyed", "rebuilt"])
def test_a_frame_window_refuses_a_step_that_splits_a_frame(kwargs, cause):
    """A frame's queries see the whole frame, so a step that ends inside a frame would cut what they see."""
    frames = _array(reads={"local": _read(FrameWindow(4, frames=2), packed=False)})
    (problem,) = state_declaration_problems(_Model(frames, **kwargs))
    assert problem.startswith("Array 'kv'.reads['local']: FrameWindow on walk 'prefill'") and cause in problem
    assert "A step boundary inside a frame cuts what the frame's queries see, so " in problem, (
        "the refusal should give a frame window's own cause"
    )


def test_a_frame_window_beside_other_masks_has_no_layout():
    """No paged kernel runs a frame window, and a read within a step takes only Block."""
    mixed = _array(reads={"local": _read(FrameWindow(4, frames=2), layers={0}), "attn": _read(Causal(), layers={1})})
    with pytest.raises(ValueError, match=r"Array 'kv': no layout yet: reads\['local'\].mask must be Causal, Window"):
        build_specs([mixed])
    within = _array(max_len=0, reads={"local": _read(FrameWindow(4, frames=2))})
    with pytest.raises(ValueError, match=r"Array 'kv': no layout yet: reads\['local'\].mask must be Block"):
        build_specs([within])


# The ring

TPF = 128    # the smallest frame a flex block mask takes


class _StubFlex:
    """Attends every slot of the ring, as eager flex does whatever its mask, and records the layers it was asked for."""

    def __init__(self):
        self.layers = []

    def attend(self, q, k, v, *, enable_gqa, layer_idx):
        if not torch.compiler.is_compiling():
            self.layers.append(layer_idx)
        k, v = k.expand(q.size(0), -1, -1, -1), v.expand(q.size(0), -1, -1, -1)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=enable_gqa)


def _ring_array(*, reads=None, max_len=4 * TPF, **fields) -> Array:
    """Two layers, the second at stride 2, so the ring keeps a different window in each."""
    return _array(reads=reads or {
        "local": _read(FrameWindow(TPF, frames=2), layers={0}, packed=False),
        "global": _read(FrameWindow(TPF, frames=4, stride=2), layers={1}, packed=False),
    }, max_len=max_len, **{"positions": Positions(), **fields})


def _ring(array=None) -> tuple[RingHandle, RingKVManager, _StubFlex]:
    """``array``'s handle through `node_handles`, over its real ring and a flex stub."""
    array = array or _ring_array()
    kv_spec, flex_spec = build_specs([array])
    ring = RingKVManager.build(kv_spec, EngineResourceInfo(device=torch.device("cpu"), compute_dtype=torch.float32))
    flex = _StubFlex()
    model = SimpleNamespace(declare_state=lambda: [array])
    handles = node_handles(model, "dit", {"kv": ring, flex_spec.resource_key: flex})
    return handles["kv"], ring, flex


def _ring_step(handle, ring, rids=("a",), walk="rollout", capture=False, **declared) -> SubmoduleStep:
    """A step of one frame per row, admitted and planned on the ring, with its calls open."""
    step = state_steps(
        SubmoduleStep(segments=[Segment(rid, "main", TPF) for rid in rids], state={"kv": ArrayStep(**declared)}),
        {"kv": handle}, graph_walk=walk,
    )
    step.set_ctx(StepContext(request_ids=list(rids), graph_walk=walk, slot=0, capture=capture))
    for rid in rids:
        if rid not in ring._known_rids:
            ring.ingest_request(rid)
    assert ring.admit(step.steps["kv"], step.ctx).ok
    ring.plan(step.steps["kv"], step.ctx)
    step.begin_calls()
    return step


def _end(step, ring) -> None:
    step.check_calls()
    ring.commit(step.steps["kv"], step.ctx)
    step.end_calls()


def _pass(handle, keep, rows=1, value=1.0):
    """Each layer's add then read, as a world model's pass over its frame."""
    for layer in (0, 1):
        k = torch.full((rows, TPF, HEADS, DIM), value)
        handle.add(layer, keep=keep, k=k, v=k)
        handle.read(layer, torch.ones(rows, TPF, HEADS, DIM))


def test_the_ring_handle_builds_through_node_handles():
    handle, ring, flex = _ring()
    assert type(handle) is RingHandle
    assert handle.reads == {"local": flex, "global": flex}, "both reads should share the one flex resource"
    assert handle.flex_key == "local" and handle._ring is ring
    assert handle.positions.position == ring.position, "position() should ask the ring for its count"


def test_prime_then_rollout_drives_the_ring_in_order():
    """A prime is one kept pass per layer, and a rollout four scratch passes and one kept pass. The ring counts a frame
    per step and plans each row's next frame from the count."""
    handle, ring, flex = _ring()
    prime = _ring_step(handle, ring, walk="prime")
    assert (ring._static_session_idx[0].item(), ring._static_frame_pos[0].item()) == (0, 0)
    _pass(handle, keep=True)
    _end(prime, ring)
    assert position(handle, "a", "main") == TPF

    rollout = _ring_step(handle, ring)
    assert ring._static_frame_pos[0].item() == 1, "the rollout's frame should follow the prime's"
    for keep in (False, False, False, False, True):
        _pass(handle, keep=keep)
    assert (handle._kept, handle._scratch, handle._read) == ({0, 1}, {0, 1}, {0, 1})
    _end(rollout, ring)
    assert position(handle, "a", "main") == 2 * TPF
    assert flex.layers == [0, 1] * 6, "each read should run its own layer's mask"


def test_a_compiled_region_traces_the_ring_calls_once():
    """Waypoint compiles its two passes with fullgraph=True. The calls in them trace with no break, the checks skip,
    and the step's checks pass with nothing recorded, at capture too."""
    torch._dynamo.reset()
    counter = CompileCounter()
    eager, eager_ring, _ = _ring()
    handle, ring, _ = _ring()

    def denoise(h, x):
        for layer in (0, 1):
            h.add(layer, keep=False, k=x, v=x)
            x = h.read(layer, x)
        return x

    def cache(h, x):
        for layer in (0, 1):
            h.add(layer, keep=True, k=x, v=x)
            x = h.read(layer, x)
        return x

    regions = (torch.compile(denoise, backend=counter, fullgraph=True),
               torch.compile(cache, backend=counter, fullgraph=True))
    capture = _ring_step(handle, ring, rids=("dummy",), capture=True)
    regions[1](handle, torch.ones(1, TPF, HEADS, DIM))
    capture.check_calls()
    capture.end_calls()
    ring.reset_request("dummy")
    for walk, passes in (("prime", (True,)), ("rollout", (False,) * 4 + (True,)), ("rollout", (False,) * 4 + (True,))):
        steps = [_ring_step(h, r, walk=walk) for h, r in ((handle, ring), (eager, eager_ring))]
        for i, keep in enumerate(passes):
            x = torch.full((1, TPF, HEADS, DIM), float(i + 1))
            regions[keep](handle, x)
            (cache if keep else denoise)(eager, x)
        for step, r in zip(steps, (ring, eager_ring), strict=True):
            _end(step, r)
    assert counter.frame_count == 2, "each region should compile once, for prime and rollout alike"
    for traced, run in zip(ring.layers, eager_ring.layers, strict=True):
        assert torch.equal(traced.kv, run.kv), "the traced writes should leave the ring the eager writes leave"


@pytest.mark.parametrize(("change", "message"), [
    ({"reads": {"local": _read(FrameWindow(TPF, frames=2), layers={0}, packed=False),
                "global": _read(FrameWindow(2 * TPF, frames=2), layers={1}, packed=False)}},
     r"reads take frames of \[128, 256\] entries, and a ring holds one size"),
    ({"reads": {"local": _read(FrameWindow(TPF, frames=2), layers={0}, packed=False)}},
     r"layers \[1\] have no read, and a ring sizes each layer by its read"),
    ({"reads": {"local": _read(FrameWindow(TPF, frames=2), layers={0}, packed=False),
                "global": Read(mask=FrameWindow(TPF, frames=2), op=Attend(q_heads=2 * HEADS), layers={1},
                               packed=False)}},
     r"reads have q_heads \[2, 4\], and RingKVConfig has one num_qo_heads"),
    ({"entry": Entry({"k": TensorType((HEADS, DIM), dtype=torch.bfloat16),
                      "v": TensorType((HEADS, DIM), dtype=torch.bfloat16)})},
     "entry must be a KVEntry"),
    ({"labels": {"main", "cfg"}}, r"labels \['cfg', 'main'\], and a ring holds one session per request"),
    ({"max_len": TPF - 1}, "max_len 127 holds no frame of 128 entries"),
], ids=["frame_sizes", "uncovered_layer", "q_heads", "entry", "labels", "max_len"])
def test_the_ring_refuses_what_it_cannot_size(change, message):
    with pytest.raises(ValueError, match=f"Array 'kv': no layout yet: {message}"):
        build_specs([_ring_array(**change)])


def test_a_ring_takes_no_kernel_settings():
    """A ring's pool is its sessions, which a deployment sizes, and flex attention takes no setting."""
    with pytest.raises(ValueError, match=r"kernel_settings\['kv'\] sets \['max_num_pages'\]; it may set only \[\]"):
        build_specs([_ring_array()], kernel_settings={"kv": {"max_num_pages": 8}})
    with pytest.raises(ValueError, match=r"kernel_settings\['local'\] names no read or update"):
        build_specs([_ring_array()], kernel_settings={"local": {"splits": (1,)}})


class _Submodule:
    """What the engine's build asks of a node's submodule."""

    forward = forward_batched = after_forward = None

    def requires_grad_(self, flag):
        return self

    def bind_node_resources(self, resources):
        self.resources = resources


def _load_on_sp_ranks(specs) -> Engine:
    """The engine's build of ``specs`` on node dit, as rank 0 of its 2 SP ranks."""
    ranks = CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1])
    groups = WorkerParallelGroups(num_workers=2, global_rank=0)
    groups.add("dit", ranks, "sp")
    groups.node_to_instance_comm["dit"] = ranks
    engine = Engine(graph_runtime=None)
    engine.load_model(
        {"dit": _Submodule()}, specs=specs, parallel_groups=groups, device=torch.device("cpu"),
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        node_precisions={"dit": NodePrecision(torch.bfloat16)},
    )
    return engine


def _text_pool(**config) -> KVSpec:
    """A paged pool on the ring's node."""
    return KVSpec(resource_key="text_kv", nodes={"dit"}, config=PagedKVConfig(
        num_layers=1, num_kv_heads=2, head_dim=64, max_seq_len=256, num_qo_heads=4, max_num_pages=8, page_size=16,
        **config,
    ))


def test_the_engine_refuses_a_ring_on_sp_ranks():
    """A ring declares nothing about sequence parallelism and refuses nothing about it. Alone on SP ranks, its node
    is refused as any node that neither splits its steps nor places a pool. Beside a pool whose attention takes
    split steps, a shard splits the node's steps, and the ring's spec refuses them by name."""
    with pytest.raises(ValueError, match="node 'dit' runs on 2 SP ranks but neither splits tokens"):
        _load_on_sp_ranks([build_specs([_ring_array()])[0]])
    attention = AttentionSpec(resource_key="text_attn", nodes={"dit"},
                              config=AttentionConfig("text_kv", backend=AttnBackend.FLASHINFER))
    with pytest.raises(ValueError, match=r"KV 'kv' is a ring, which takes no split steps, so node 'dit' can't split "
                                         r"them"):
        _load_on_sp_ranks([
            build_specs([_ring_array()])[0], _text_pool(), attention, SeqShardSpec("shard", {"dit"}, ("main",), 0),
        ])


def test_a_ring_beside_a_placed_pool_is_whole_on_each_rank():
    """A node whose paged pool is placed over its SP ranks runs every step on each of them, so the ring isn't
    refused and each rank holds all of it."""
    engine = _load_on_sp_ranks([build_specs([_ring_array()])[0], _text_pool(context_parallel=True)])
    ring = engine._resources["kv"]
    assert engine._resources["text_kv"].placement is not None
    assert ring.placement is None and ring.config.num_kv_heads == HEADS, "the ring should keep every head here"


@pytest.mark.parametrize(("read", "message"), [
    (_read(FrameWindow(64, frames=2), packed=False), "mask.tokens is 64, which doesn.t fill whole blocks"),
    (_read(FrameWindow(1, frames=2), packed=False), r"1-entry frames, which sees what Window\(2\) sees; declare that"),
    (_read(FrameWindow(TPF, frames=2)), "takes packed queries, and flex attends rows of one frame"),
    (_read(FrameWindow(TPF, frames=2), packed=False, walks={"rollout"}), "walks must be None"),
], ids=["partial_block", "one_entry_frames", "packed", "walks"])
def test_flex_refuses_partial_blocks_and_packed_queries(read, message):
    with pytest.raises(ValueError, match=rf"Array 'kv': no layout yet: reads\['local'\].*{message}"):
        build_specs([_ring_array(reads={"local": read}, max_len=4 * 64)])


@pytest.mark.parametrize(("segments", "declared", "message"), [
    ([Segment("a", "main", TPF - 1)], {}, "row a adds 127 entries, and a ring step adds one frame of 128 per row"),
    (None, {"forks": (Fork(src="main", dst="main", at="end"),)}, "a step forks a ring"),
    (None, {"keep": False}, "keep=False on a ring"),
    (None, {"eager_add": True}, "a step sets eager_add, and this array's calls run only in the forward"),
], ids=["span", "forks", "scratch", "eager_add"])
def test_a_ring_step_adds_one_frame_per_row(segments, declared, message):
    handle, _, _ = _ring()
    step = SubmoduleStep(segments=segments or [Segment("a", "main", TPF)], state={"kv": ArrayStep(**declared)})
    step.set_ctx(StepContext(request_ids=["a"], graph_walk="rollout", slot=0, capture=False))
    with pytest.raises(ValueError, match=f"Array 'kv': .*{message}"):
        handle.begin_step(step)


@pytest.mark.parametrize("rows", [("b", "a"), ("b",)], ids=["reordered", "subset"])
def test_a_ring_step_lists_the_step_s_rows_in_their_order(rows):
    """The ring stages a session and counts a frame for each of the step's rows, in their order. An array's own
    segments in another order would write each row's frame into the other's session, and a subset would count a frame
    no add wrote."""
    handle, _, _ = _ring()
    step = SubmoduleStep(segments=[Segment(rid, "main", TPF) for rid in "ab"], state={"kv": ArrayStep(
        segments=tuple(Segment(rid, "main", TPF) for rid in rows),
    )})
    step.set_ctx(StepContext(request_ids=["a", "b"], graph_walk="rollout", slot=0, capture=False))
    with pytest.raises(ValueError, match=r"Array 'kv': no layout yet: a step lists rows \[.*\] on a ring, whose plan "
                                         r"and commit take the step's rows \['a', 'b'\], in their order"):
        handle.begin_step(step)


def test_a_ring_answers_position_and_refuses_ids_and_rope():
    handle, ring, _ = _ring()
    step = _ring_step(handle, ring)
    _pass(handle, keep=True)
    _end(step, ring)
    assert position(handle, "a", "main") == TPF, "a request's position is the entries of the frames it committed"
    _ring_step(handle, ring)
    with pytest.raises(ValueError, match="Array 'kv': no layout yet: positions\\(\\), and its positions are a count"):
        positions(handle)
    q = torch.ones(1, TPF, HEADS, DIM)
    with pytest.raises(ValueError, match="Array 'kv': no layout yet: rope\\(\\), and its positions declare no Rope"):
        rope(handle, q, q)


def test_a_ring_array_takes_no_rope():
    with pytest.raises(ValueError, match="Array 'kv': no layout yet: positions.rope, and its storage keeps no"):
        build_specs([_ring_array(positions=Positions(rope=Rope()))])
    assert build_specs([_ring_array(positions=Positions())]), "a counter alone should build"


def test_a_ring_step_sets_no_advance_or_position_ids():
    handle, _, _ = _ring()
    for declared in ({"advance": (1,)}, {"position_ids": torch.arange(TPF)}):
        step = SubmoduleStep(segments=[Segment("a", "main", TPF)], state={"kv": ArrayStep(**declared)})
        with pytest.raises(ValueError, match="Array 'kv': no layout yet: a step sets advance or position_ids"):
            state_steps(step, {"kv": handle}, graph_walk="rollout")


def test_a_ring_of_waypoint_s_geometry_builds_waypoint_s_specs():
    """The reference is Waypoint's hand-written spec, copied. The differences are the declaration's own: the flex
    resource takes its first read's key, and the ring holds a request to the array's ``max_len``."""
    global_layers = frozenset(range(3, 24, 4))
    array = Array("kv", nodes={"dit"}, layers=frozenset(range(24)), entry=KVEntry(heads=16, head_dim=64),
                  max_len=(1 + 512) * 512, positions=Positions(), reads={
        "local_attn": Read(mask=FrameWindow(512, frames=16), op=Attend(q_heads=32),
                           layers=frozenset(range(24)) - global_layers, packed=False),
        "global_attn": Read(mask=FrameWindow(512, frames=128, stride=8), op=Attend(q_heads=32), layers=global_layers,
                            packed=False),
    })
    hand_written_ring = RingKVConfig(
        num_layers=24, num_kv_heads=16, num_qo_heads=32, head_dim=64, tokens_per_frame=512, num_sessions=1,
        layers=tuple(
            RingKVLayerConfig(ring_frames=16, ring_buckets=16, pinned_dilation=8 if i in global_layers else 1)
            for i in range(24)
        ),
    )
    ring_spec, flex_spec = build_specs([array])
    assert (ring_spec.resource_key, ring_spec.nodes) == ("kv", frozenset({"dit"}))
    assert replace(ring_spec.config, max_frames=None) == hand_written_ring and ring_spec.config.max_frames == 513
    assert (flex_spec.resource_key, flex_spec.nodes) == ("local_attn", frozenset({"dit"}))
    assert flex_spec.config == AttentionConfig(kv_cache="kv", backend=AttnBackend.FLEX)


def test_a_ring_step_is_the_hand_written_one_with_its_rows_segments():
    """Waypoint's hand-written steps named each row's frame. A ring step lists its rows' segments instead, and the ring
    counts the frames itself."""
    handle, _, _ = _ring()
    rows = [Segment(rid, "main", TPF) for rid in ("a", "b")]
    step = state_steps(SubmoduleStep(segments=rows, state={"kv": ArrayStep()}), {"kv": handle}, graph_walk="prime")
    assert replace(step.steps["kv"], segments=None) == RingKVStep()
    assert replace(step.steps["local"], segments=None) == AttentionStep()


@pytest.mark.parametrize(("call", "message"), [
    (lambda h, x: h.write(0, k=x), "write on an append-only array"),
    (lambda h, x: h.set_start({}), "no layout yet: set_start on a RingHandle"),
    (lambda h, x: h.block("k", 0), "no layout yet: block on a RingHandle"),
    (at_last_token, "no layout yet: at_last_token on a RingHandle"),
    (lambda h, x: add_read(h, 0, x, k=x, v=x), "no layout yet: add_read on a RingHandle"),
    (lambda h, x: causal_conv(h, 0, x, weight=x), "no layout yet: an update of type CausalConv on a RingHandle"),
    (lambda h, x: host(h, "a", "main", 0), "no layout yet: host on a RingHandle"),
    (lambda h, x: kernel_setting(h, "local", "splits"), "no splits for read 'local', whose binding FlexAttend takes"),
    (lambda h, x: h.read(0), "no layout yet: a read with no op"),
    (lambda h, x: h.read(0, x, top_k=3), r"no layout yet: mask arguments \['top_k'\]"),
], ids=["write", "set_start", "block", "at_last_token", "add_read", "update", "host", "kernel_setting", "no_q",
        "mask_args"])
def test_a_ring_refuses_the_calls_it_cannot_run(call, message):
    handle, ring, _ = _ring()
    _ring_step(handle, ring)
    with pytest.raises(ValueError, match=f"Array 'kv': {message}"):
        call(handle, torch.ones(1, TPF, HEADS, DIM))


# A kept-window read, which the rolling store holds

SINK, WINDOW, CHUNK = 18, 24, 12


def _rolling_array(op=Attend(q_heads=HEADS), **fields) -> Array:
    return _array("dit_kv", reads={"self_attn": Read(mask=Bidirectional(kept_window=True), op=op)}, max_len=4096,
                  **fields)


class _StubRagged:
    """The ragged cross kernel under a rolling read: records the k and v each call is handed, returns q."""

    def __init__(self):
        self.calls, self.plans = [], []

    def plan(self, step, ctx):
        self.plans.append(step)

    def run(self, q, k, v, label=None):
        self.calls.append((k, v))
        return q


def _rolling(op=Attend(q_heads=HEADS), rids=("a",)):
    """The rolling store on the CPU, its handle through `node_handles` and the read's kernel, with each of ``rids``
    opened as intake opens it, from its layout's row."""
    array = _rolling_array(op)
    kv_spec, *attention = build_specs([array], kernel_settings={"dit_kv": {"pool_tokens": 2 * (SINK + WINDOW + CHUNK)}})
    store = RollingKVManager(kv_spec.config, torch.device("cpu"), torch.float32, name="dit_kv")
    kernel = _StubRagged()
    handle = node_handles(SimpleNamespace(declare_state=lambda: [array]), "dit",
                          {"dit_kv": store, **{spec.resource_key: kernel for spec in attention}})["dit_kv"]
    (row,) = kv_layouts([array], {"dit_kv": {"main": Layout(
        growth=(("rollout", CHUNK),), kept_windows={"self_attn": KeptWindow(SINK, window=WINDOW)},
    )}}, {})["dit_kv"].values()
    for rid in rids:
        store.ingest_request(rid, kv_spec.request_config({"kv_layout": {"dit_kv": {"main": row.row()}}}))
        assert store.reserve(rid, "dit", "rollout", None) is None
    return handle, store, kernel


def _rolling_step(handle, rids=("a",), span=CHUNK, **declared) -> SubmoduleStep:
    step = state_steps(SubmoduleStep(segments=[Segment(rid, "main", span) for rid in rids],
                                     state={"dit_kv": ArrayStep(**declared)}), {"dit_kv": handle}, graph_walk="rollout")
    step.set_ctx(StepContext(request_ids=list(rids), graph_walk="rollout", slot=0, capture=False))
    return step


def _rolling_plan(step, store, kernel):
    """Admit and plan ``step`` as the engine does; the store's outcome, with nothing planned where it refused."""
    outcome = store.admit(step.steps["dit_kv"], step.ctx)
    if outcome.ok:
        store.plan(step.steps["dit_kv"], step.ctx)
        if "self_attn" in step.steps:
            kernel.plan(step.steps["self_attn"], step.ctx)
    return outcome


def _rolling_chunk(step, handle, store, start=0) -> None:
    """The step's calls and its commit: every layer's kept add, of keys that count from ``start``."""
    step.begin_calls()
    k = (start + torch.arange(CHUNK, dtype=torch.float32))[:, None, None].expand(CHUNK, HEADS, DIM)
    for layer in (0, 1):
        handle.add(layer, k=k, v=-k)
    step.check_calls()
    store.commit(step.steps["dit_kv"], step.ctx)
    step.end_calls()


def test_an_array_whose_one_read_is_a_kept_window_lands_in_the_rolling_store():
    assert storage_of(_rolling_array()) is ROLLING
    assert storage_of(_rolling_array(op=None)) is ROLLING, "the reference numerics read the store's range"


@pytest.mark.parametrize("arrays", [
    [_rolling_array(labels={"main", "other"})],
    [_rolling_array(op=None, labels={"main", "other"})],
    [_rolling_array(positions=Positions())],
    [_array("dit_kv", reads={"self_attn": _read(Bidirectional(kept_window=True), walks={"rollout"})}, max_len=4096)],
    [_array("q", reads={"own": _read(Causal())}),
     _array("dit_kv", reads={"self_attn": _read(Bidirectional(kept_window=True), queries="q")}, max_len=4096)],
    [_array("dit_kv", reads={"self_attn": _read(Bidirectional(kept_window=True), layers={0}),
                             "attn": _read(Causal(), layers={1})}, max_len=4096)],
    [_array("dit_kv", reads={"self_attn": _read(Bidirectional(kept_window=True), layers={0}),
                             "other": _read(Bidirectional(kept_window=True), layers={1})}, max_len=4096)],
], ids=["two_labels", "two_labels_no_op", "positions", "walks", "queries", "beside_causal", "beside_kept_window"])
def test_a_kept_window_the_rolling_store_cannot_hold_is_refused(arrays):
    """The store holds one region a request, in stream order, and counts no positions. No other storage cuts a window,
    so any other kept-window read would reach every entry the array keeps."""
    with pytest.raises(ValueError, match=r"Array 'dit_kv': no layout yet: reads\['\w+'\] keeps a window, which only "
                                         "the rolling store holds"):
        build_specs(arrays)


def test_a_kept_window_picks_its_binding_only_through_for_mask():
    """The mask's field picks the binding once, in `OpBinding.for_mask`, for a read with an op and for one without. On
    a paged array that binding refuses; a read with no op through any other mask has no binding."""
    from mstar.engine.state.adapters import BINDINGS, PAGED, PAGED_CROSS, PagedKeptWindow, PagedNoOp

    kept, plain = Bidirectional(kept_window=True), Bidirectional()
    assert isinstance(BINDINGS[PAGED, Attend].for_mask(kept), PagedKeptWindow)
    assert isinstance(BINDINGS[PAGED_CROSS, Attend].for_mask(kept), PagedKeptWindow)
    assert type(BINDINGS[PAGED, Attend].for_mask(plain)) is type(BINDINGS[PAGED, Attend])
    assert isinstance(BINDINGS[PAGED, type(None)].for_mask(kept), PagedKeptWindow)
    assert isinstance(BINDINGS[PAGED, type(None)].for_mask(plain), PagedNoOp)


# A window cut on whole pages, which a paged pool keeps (Cosmos3's), not the rolling store


def _whole(**fields) -> Read:
    return _read(Bidirectional(kept_window=True, whole_pages=True), **fields)


def test_a_window_of_whole_pages_stays_in_pages():
    """The rolling store keeps a window by entry, so one cut on pages is a paged pool's, on the paged kernel's spec."""
    pool, attn = build_specs([_array("dit_kv", reads={"self_attn": _whole()}, max_len=4096)])
    assert isinstance(pool, KVSpec) and pool.kept_window and type(attn) is AttentionSpec


def test_a_read_with_no_op_keeps_no_window_of_whole_pages():
    """No binding gathers a window of whole pages for a read that attends nothing itself."""
    reach = Read(mask=Bidirectional(kept_window=True, whole_pages=True))
    with pytest.raises(ValueError, match=r"Array 'dit_kv'.*reads\['reach'\]\.op"):
        build_specs([_array("dit_kv", reads={"reach": reach}, max_len=4096, labels=frozenset({"main", "other"}))])


def test_a_backend_s_binding_keeps_a_window_where_the_default_binding_does(monkeypatch):
    """A request has no setup, so its layout sizes a read's window by the binding `BINDINGS` gives the read. A backend
    whose binding kept no window would run the read over every entry the store holds. The setup leaves such a read on
    its default binding and reports the block."""
    from mstar.engine.state import adapters

    class _Dense(adapters.OpBinding):
        """A backend's binding for a rolling `Attend`, which keeps no window."""

    monkeypatch.setitem(adapters.SDPA, (adapters.ROLLING, Attend), _Dense())
    setup, (problem,) = adapters.state_setup({"resources": {"self_attn": {"backend": "sdpa"}}}, [_rolling_array()])
    assert problem.startswith(
        "resources.self_attn: backend sdpa binds Array 'dit_kv'.reads['self_attn'] through _Dense in place of "
        "RollingAttend, and only one of them keeps a window"
    ), problem
    assert setup.by_read == {}, "the read should stay on the binding its layout is sized by"


def test_a_kept_window_read_takes_packed_queries():
    with pytest.raises(ValueError, match="declares packed=False, and the kept-window kernel takes packed queries"):
        build_specs([_array("dit_kv", reads={"self_attn": _read(Bidirectional(kept_window=True), packed=False)},
                            max_len=4096)])


def test_a_layout_sizes_exactly_its_kept_window_reads():
    """A request's layout gives each kept-window read its sizes, which the label's retention carries to the store."""
    array, growth = _rolling_array(), (("rollout", CHUNK),)
    (layout,) = kv_layouts([array], {"dit_kv": {"main": Layout(growth=growth, kept_windows={
        "self_attn": KeptWindow(SINK, window=WINDOW),
    })}}, {})["dit_kv"].values()
    assert layout.retention == RetentionPolicy(WINDOW, SINK)
    with pytest.raises(RuntimeError, match=r"kept_windows gives no sizes for the kept-window read 'self_attn'"):
        kv_layouts([array], {"dit_kv": {"main": Layout(growth=growth)}}, {})
    with pytest.raises(RuntimeError, match=r"kept_windows: \['other'\] name no kept-window read"):
        kv_layouts([array], {"dit_kv": {"main": Layout(growth=growth, kept_windows={
            "self_attn": KeptWindow(SINK, window=WINDOW), "other": KeptWindow(1, window=1),
        })}}, {})


def test_a_rolling_read_hands_the_kernel_the_store_s_own_range():
    """`main`'s LingBot attends the store's slice in place. A gathered copy holds the same keys, and cost the port 150
    copies of the reach a chunk, so over 6 chunks of 5 passes the kernel must get views of the pool, with the values
    and the strides a store driven by hand gives."""
    handle, store, kernel = _rolling()
    by_hand = RollingKVManager(store.config, torch.device("cpu"), torch.float32)
    by_hand.ingest_request("a", RollingKVReqConfig(tokens=SINK + WINDOW + CHUNK))
    assert by_hand.reserve("a", "dit", "rollout", None) is None
    pool = store._pool.untyped_storage().data_ptr()
    torch.manual_seed(0)
    for index in range(6):
        step = _rolling_step(handle)
        assert _rolling_plan(step, store, kernel).ok
        rolled = RollingKVStep(segments=(Segment("a", "chunk", CHUNK),),
                               positions={"a": RollingPosition(index * CHUNK, SINK, WINDOW + CHUNK)})
        assert by_hand.admit(rolled, step.ctx).ok
        by_hand.plan(rolled, step.ctx)
        queries, reach = kernel.plans[-1].segments
        assert (queries.span, reach.span) == (CHUNK, by_hand.current.rows[0].kept), f"chunk {index}'s ragged plan"
        step.begin_calls()
        for keep in (False, False, False, False, True):
            for layer in (0, 1):
                k, v = torch.randn(CHUNK, HEADS, DIM), torch.randn(CHUNK, HEADS, DIM)
                handle.add(layer, keep=keep, k=k, v=v)
                handle.read(layer, torch.zeros(CHUNK, HEADS, DIM))
                by_hand.write(layer, k[None], v[None])
                (got_k, got_v), (want_k, want_v) = kernel.calls[-1], by_hand.window(layer)
                assert torch.equal(got_k, want_k[0]) and torch.equal(got_v, want_v[0]), f"chunk {index}, layer {layer}"
                assert got_k.stride() == got_v.stride() == (HEADS * DIM, DIM, 1)
                assert got_k.untyped_storage().data_ptr() == got_v.untyped_storage().data_ptr() == pool, \
                    "the read copied the range the store keeps"
        step.check_calls()
        store.commit(step.steps["dit_kv"], step.ctx)
        by_hand.commit(rolled, step.ctx)
        step.end_calls()


def test_a_rolling_read_with_no_op_returns_the_range_as_the_caller_s_own():
    handle, store, kernel = _rolling(op=None)
    for index in range(6):
        start = index * CHUNK
        step = _rolling_step(handle)
        assert _rolling_plan(step, store, kernel).ok
        step.begin_calls()
        k = (start + torch.arange(CHUNK, dtype=torch.float32))[:, None, None].expand(CHUNK, HEADS, DIM)
        for layer in (0, 1):
            handle.add(layer, k=k, v=-k)
        reached = handle.read(0)
        stop = start + CHUNK
        expected = sorted({*range(min(SINK, stop)), *range(max(0, stop - WINDOW - CHUNK), stop)})
        assert reached.fields["k"][:, 0, 0].long().tolist() == expected, f"chunk {index}"
        assert torch.equal(reached.fields["v"], -reached.fields["k"])
        assert reached.row_offsets.tolist() == [0, len(expected)]
        reached.fields["k"].zero_()
        assert store.window(0)[0][0, -1, 0, 0] == stop - 1, "writing what the read returned changed the store"
        step.check_calls()
        store.commit(step.steps["dit_kv"], step.ctx)
        step.end_calls()


@pytest.mark.parametrize(("declared", "rids", "message"), [
    ({"keep": False}, ("a",), "keep=False on the rolling store"),
    ({"forks": (Fork(src="main", dst="main", at="end"),)}, ("a",), "a step forks the rolling store"),
    ({}, ("a", "b"), "a step of 2 rows"),
], ids=["scratch", "forks", "two_rows"])
def test_a_rolling_step_keeps_one_row_s_adds(declared, rids, message):
    handle, _, _ = _rolling(rids=rids)
    with pytest.raises(ValueError, match=f"Array 'dit_kv': no layout yet: {message}"):
        _rolling_step(handle, rids, **declared).begin_calls()


@pytest.mark.parametrize("span", [CHUNK // 2, CHUNK + 6])
def test_a_rolling_step_adds_one_step_of_its_layout_s_growth(span):
    """The region holds the sink, the window and one step of the growth, and the read reaches all of it past the
    step's own. A 6-entry step once the window is full would reach 30 entries behind the sink, where the window is
    24, and an 18-entry one 18."""
    reach = row_layout(RollingPosition(SINK + WINDOW + CHUNK, SINK, WINDOW + CHUNK), CHUNK // 2)[0].kept
    assert reach - SINK - CHUNK // 2 == WINDOW + CHUNK // 2, "the store's own reach, which the refusal guards"
    handle, _, _ = _rolling()
    with pytest.raises(ValueError, match=f"Array 'dit_kv': row a adds {span} entries, and its layout grows {CHUNK} a "
                                         "step, the one step the store holds beside the window"):
        _rolling_step(handle, span=span).begin_calls()


def test_a_rolling_step_that_adds_nothing_is_refused():
    handle, store, kernel = _rolling()
    step = _rolling_step(handle)
    assert _rolling_plan(step, store, kernel).ok
    step.begin_calls()
    with pytest.raises(ValueError, match="Array 'dit_kv': a step adds nothing, and the store's commit keeps"):
        step.check_calls()


def test_a_scratch_add_after_the_kept_add_is_refused_on_the_rolling_store():
    """The store keeps a layer's last write of the step, so a scratch add after the kept one is what later chunks would
    read."""
    handle, store, kernel = _rolling()
    step = _rolling_step(handle)
    assert _rolling_plan(step, store, kernel).ok
    step.begin_calls()
    k = torch.zeros(CHUNK, HEADS, DIM)
    handle.add(0, keep=True, k=k, v=k)
    with pytest.raises(ValueError, match="Array 'dit_kv': an add on layer 0 after its kept add"):
        handle.add(0, keep=False, k=k, v=k)


def test_a_rolling_step_refuses_a_row_whose_request_sized_no_window():
    handle, _, _ = _rolling(rids=())
    with pytest.raises(ValueError, match=r"request a opened with no window, so reads\['self_attn'\] has no sizes"):
        _rolling_step(handle)


def test_a_rolling_layout_grows_in_one_loop():
    with pytest.raises(RuntimeError, match="the rolling store's window holds one step, of one loop's growth"):
        kv_layouts([_rolling_array()], {"dit_kv": {"main": Layout(
            growth=(("rollout", CHUNK), ("refine", CHUNK)), kept_windows={"self_attn": KeptWindow(SINK, window=WINDOW)},
        )}}, {})


def test_chunks_declared_in_engine_order_write_one_range_after_another():
    """A step's position is what the store committed when the step is declared. The engine declares a chunk after the
    last one commits, on the thread that commits it, so each chunk lands behind the last, and behind the window once
    the region is full."""
    handle, store, kernel = _rolling()
    ranges = []
    for index in range(5):
        step = _rolling_step(handle)
        assert _rolling_plan(step, store, kernel).ok
        row = store.current.rows[0]
        ranges.append((row.write_start, row.write_stop))
        _rolling_chunk(step, handle, store, index * CHUNK)
    assert ranges == [(0, 12), (12, 24), (24, 36), (36, 48), (42, 54)], "a chunk was planned over another's range"


def test_a_chunk_declared_before_the_last_one_commits_is_never_planned():
    """Declared early, chunk k + 1 would take chunk k's position from the store and write over chunk k. The store's
    admit refuses it once chunk k commits, so an engine that declared ahead would stop and not serve other frames."""
    handle, store, kernel = _rolling()
    first = _rolling_step(handle)
    assert _rolling_plan(first, store, kernel).ok
    early = _rolling_step(handle)
    _rolling_chunk(first, handle, store)
    planned = store.current
    outcome = _rolling_plan(early, store, kernel)
    assert not outcome.ok and "declares 0 written tokens; 12 were committed" in str(outcome.reason)
    assert store.current is planned, "the early chunk was planned over the last one's range"


# A read with no op


@pytest.mark.parametrize("mask", [Bidirectional(), Causal()], ids=["bidirectional", "causal"])
def test_a_read_with_no_op_on_kept_entries_needs_a_kept_window(mask):
    with pytest.raises(ValueError, match=r"reads\['attn'\].op must be Attend, the reads today's resources run"):
        build_specs([_array(reads={"attn": Read(mask=mask)})])


@pytest.mark.parametrize(("tokens", "fits"), [(128, True), (512, True), (64, False), (200, False)])
def test_a_frame_fits_the_block_mask_by_one_rule(tokens, fits):
    """The read's check at validation and the ring at build ask the same predicate."""
    from mstar.engine.resources.kv.ring.cache import LayerRingCache, fits_block_mask

    assert fits_block_mask(tokens) is fits
    build = lambda: LayerRingCache(num_sessions=1, n_kv_heads=1, ring_frames=2, ring_buckets=2,  # noqa: E731
                                   d_head=8, tokens_per_frame=tokens, pinned_dilation=1, dtype=torch.float32,
                                   device="cpu")
    if fits:
        build()
    else:
        with pytest.raises(ValueError, match="must be a multiple of the sparse block size"):
            build()


# A kept window cut on whole pages, which a paged pool holds (Cosmos3's)
WHOLE = Bidirectional(kept_window=True, whole_pages=True)


@pytest.mark.parametrize(("reads", "message"), [
    ({"self_attn": _read(WHOLE, layers={0}), "attn": _read(Causal(), layers={1})},
     r"reads\['self_attn'\] keeps a window beside reads \['attn'\], which share one of its walks or name none"),
    ({"self_attn": _read(WHOLE, layers={0}, walks={"rollout"}),
      "attn": _read(Causal(), layers={1}, walks={"rollout", "prefill"})},
     r"reads\['self_attn'\] keeps a window beside reads \['attn'\]"),
    ({"self_attn": _read(WHOLE, layers={0}, walks={"rollout"}),
      "other": _read(WHOLE, layers={1}, walks={"prefill"})},
     r"reads \['self_attn', 'other'\] each keep a window, and the pool keeps one a label"),
    ({"self_attn": _read(WHOLE, layers={0}), "reach": Read(mask=Bidirectional(kept_window=True), layers={1})},
     r"reads\['self_attn'\] keeps a window beside reads \['reach'\]"),
], ids=["beside_a_read_on_every_walk", "beside_a_read_on_its_walk", "beside_kept_window", "beside_a_read_with_no_op"])
def test_a_kept_window_read_shares_no_walk_with_a_neighbour(reads, message):
    """The pool releases what one read's window no longer reaches, which a read on one of its walks may reach, and it
    keeps one window a label."""
    with pytest.raises(ValueError, match=f"Array 'dit_kv': no layout yet: {message}"):
        build_specs([_array("dit_kv", reads=reads, max_len=4096)])


def test_a_window_of_whole_pages_may_name_its_walks():
    pool, attn = build_specs([_array("dit_kv", reads={"self_attn": _read(WHOLE, walks={"rollout"})}, max_len=4096)])
    assert pool.kept_window and type(attn) is AttentionSpec, "a read on its own walks would lose its window"


def test_a_kept_window_read_takes_no_queries():
    arrays = [_array("q", reads={"own": _read(Causal())}),
              _array("dit_kv", reads={"self_attn": _read(WHOLE, queries="q")}, max_len=4096)]
    with pytest.raises(ValueError, match=r"Array 'dit_kv': no layout yet: .*reads\['self_attn'\].queries must be None"):
        build_specs(arrays)


def test_a_removed_request_leaves_its_retention_behind():
    """A handle comes back for another request, which would inherit the policy."""
    pool = KVManager(
        cfg=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=1, max_seq_len=512, max_num_pages=64, page_size=8),
        name="kv", joint_comm_group=None, transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
        device=torch.device("cpu"), dtype=torch.float32,
    )
    layout = LabelLayout(growth=(("rollout", 1),), retention=RetentionPolicy(8, 3))
    request = KVReqConfig(needed_labels=["main"])
    request.apply_conductor_config(kv_layout={"main": layout.row()}, loop_caps={"rollout": 10_000})
    pool.ingest_request("a", overrides=request)
    pool.reset_request("a")
    assert "a" in pool._retentions, "a reset keeps the request's layout, and so its policy"
    pool.remove_request("a")
    assert "a" not in pool._retentions


def test_a_request_s_kept_window_still_refuses_no_window():
    """A sink alone is an unbounded array's base; the rolling store keeps a window of at least one entry."""
    with pytest.raises(RuntimeError, match=r"kept_windows\['self_attn'\] keeps no window"):
        kv_layouts([_rolling_array()], {"dit_kv": {"main": Layout(growth=(("rollout", CHUNK),), kept_windows={
            "self_attn": KeptWindow(SINK, window=0),
        })}}, {})


def test_a_request_s_kept_window_refuses_a_growing_base():
    """A request's layout gives its sizes whole, so nothing grows them."""
    with pytest.raises(RuntimeError, match=r"kept_windows\['self_attn'\]\.grows is 'sink'"):
        kv_layouts([_rolling_array()], {"dit_kv": {"main": Layout(growth=(("rollout", CHUNK),), kept_windows={
            "self_attn": KeptWindow(SINK, window=WINDOW, grows="sink"),
        })}}, {})


def test_the_rolling_store_refuses_last_first():
    """The rolling store keeps a step's adds in order, so it can't cut them last-first."""
    with pytest.raises(ValueError, match=r"reads\['self_attn'\]\.mask\.last_first, and the rolling store keeps a "
                                         r"step's adds in order"):
        build_specs([_array("dit_kv", reads={
            "self_attn": _read(Bidirectional(kept_window=True, last_first=True)),
        }, max_len=4096)])
