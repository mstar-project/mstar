"""The image encoder leaves out the images the LLM's prefix cache already holds.

Qwen3.5's two nodes, without their weights, under a real engine, KV pool and position counter. The encoder's readiness
check admits the request on the LLM and looks its prompt up, the encoder prepares only the images past what is cached,
and the LLM takes rows for those alone. What the LLM runs has to be the tail of the prompt it would have run whole.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from test_image_prefix_cache import GRID, HIDDEN, MERGE, PAD, TOKENS, VISION, _model, node  # noqa: F401
from test_worker_rebuild import _step
from torch import nn

from mstar.engine.engine import ExecutingBatch
from mstar.engine.resources import StepContext, StepRunner
from mstar.engine.resources.base import KeyedWalks
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.step import Segment
from mstar.model.base import LabelLayout, Span
from mstar.model.keys import KV_CACHE
from mstar.model.multimodal import (
    MEDIA_EMBEDS,
    MEDIA_LAYOUT,
    MEDIA_MASK,
    MediaRun,
    encoded_media,
    expand_media_pads,
    media_layout,
)
from mstar.model.multimodal_decoder import key_images
from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import EMPTY_INPUT_METADATA, NodeSubmodule
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.worker.host_pool import HostPool
from mstar.worker.rebuild import KeptIds, LayoutRow, Rebuilds

LLM, ENCODER, WALK, POS = "LLM", VISION.node, "prefill_vision", "positions"
PAGE = 8
PATCHES = GRID[0] * GRID[1] * GRID[2]
# Header 0-2, image 0 at 3-17, text 18-20, image 1 at 21-35, text 36-41: the first image ends inside page 2 and the
# second inside page 4, so a hit of 3 pages holds the first whole and 3 tokens of the second.
HEADER, BETWEEN, ASK = [1, 2, 3], [4, 5, 6], [11, 12, 13, 14, 15, 16]
ONE, TWO = len(HEADER) + TOKENS, len(HEADER) + TOKENS + len(BETWEEN) + TOKENS
WHOLE = TWO + len(ASK)


@pytest.fixture(autouse=True)
def _no_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", lambda *args, **kwargs: SimpleNamespace(
        remove_request=lambda rid: None, get_kv_transfer_info=lambda **kw: None, cleanup=lambda: None,
    ))


def _pads(video: bool = False):
    source = [("video", 0) if video else ("image", 0), ("image", 1)]
    ids = torch.tensor([*HEADER, PAD, *BETWEEN, PAD, *ASK])
    return expand_media_pads(ids, {PAD: [MediaRun(TOKENS, VISION.output, GRID, s) for s in source]})


def _encoder() -> VisionEncoderSubmodule:
    """Qwen3.5's vision encoder without its tower: what prepares a row."""
    encoder = object.__new__(VisionEncoderSubmodule)
    nn.Module.__init__(encoder)
    encoder.config = SimpleNamespace(spatial_merge_size=MERGE, num_grid_per_side=4)
    encoder.output = VISION.output
    encoder.get_device = lambda: torch.device("cpu")
    encoder.max_segments_per_step = lambda: 64
    return encoder


class _Serving:
    """The engine of one worker that runs both nodes, with the prompts it has cached and the steps it is given."""

    def __init__(self, llm, pages: int = 64):
        self.kv = KVManager(
            cfg=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=4, max_seq_len=512, max_num_pages=pages,
                              page_size=PAGE),
            name=KV_CACHE, joint_comm_group=None, transfer_engine_info=None, device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.kv.enable_prefix_cache(b"a root", {"main": KeyedWalks((WALK,), ())})
        self.encoder, self.llm = _encoder(), llm
        resources = {KV_CACHE: self.kv, POS: llm.rope}
        self.engine = make_engine(
            _runner=StepRunner(resources, node_resources={LLM: [KV_CACHE, POS], ENCODER: []}),
            _resources=resources,
            _submodules={LLM: make_mgmt(submodule=llm, resources=resources), ENCODER: make_mgmt(self.encoder)},
            _keyed_walks={LLM: {WALK}}, _encoder_readers={ENCODER: {WALK: LLM}},
        )
        self.lookups = 0
        lookup = self.engine._runner.resolve_cached_prefix

        def counted(*args):
            self.lookups += 1
            return lookup(*args)
        self.engine._runner.resolve_cached_prefix = counted

    def arrive(self, rid: int, ids: list[int] | None = None, pads=None) -> SimpleNamespace:
        """``rid`` reaches the worker with the prompt of ``pads``, laid out as the model does it, or a text prompt of
        another length. The keys chain ``ids`` alone, so prompts with the same ids have the same images."""
        pads = _pads() if pads is None else pads
        ids = pads.ids.tolist() if ids is None else ids
        if len(ids) == WHOLE:
            main = key_images(_model().kv_layout(media_layout(pads), len(ids))[KV_CACHE]["main"], pads)
        else:
            main = LabelLayout(spans=(Span("ids", WALK, len(ids), len(ids), "text_inputs"),))
        pages = [ids[at:at + PAGE] for at in range(0, len(ids), PAGE)]
        config = KVReqConfig()
        config.apply_conductor_config(
            kv_layout={"main": main.row()}, loop_caps={"decode_loop": 0},
            # the preprocess worker sends no keys for a layout that keys no span
            prefix_keys={} if main.keyed_spans == 0 else {"main": chain(pages)},
        )
        self.engine.add_request(rid, {KV_CACHE: config})
        metadata = {MEDIA_LAYOUT: media_layout(pads)}
        return SimpleNamespace(rid_handle=rid, graph_walk=WALK, resource_publish_info=None, step_metadata=metadata)

    def write(self, rid: int, tokens: int) -> None:
        step, ctx = KVStep(segments=(Segment(rid, "main", tokens),)), StepContext((rid,), WALK, 0, False)
        assert self.kv.admit(step, ctx).ok
        self.kv.plan(step, ctx)
        self.kv.commit(step, ctx)

    def cache(self, rid: int, tokens: int, prompt: list[int] | None = None) -> None:
        """An earlier request ran a prompt with the first ``tokens`` tokens of ``prompt`` (`_pads`'s), and left."""
        ids = (_pads().ids.tolist() if prompt is None else prompt)[:tokens] + [900 + i for i in range(PAGE)]
        info = self.arrive(rid, ids)
        assert self.engine.check_ready(LLM, rid, info).ready
        self.write(rid, len(ids))
        self.engine.remove_request(rid)

    def ready(self, node_name: str, rid: int, info) -> bool:
        """A readiness check as the worker makes it, after it takes what the pool has since admitted."""
        self.engine.admit_waiting(lambda rid, node_name: None)
        outcome = self.engine.check_ready(node_name, rid, info)
        return outcome.ok and outcome.ready

    def prepare(self, node_name: str, rid: int, info, inputs: dict) -> ExecutingBatch:
        batch = ExecutingBatch(
            node_name=node_name, per_request_info={rid: info}, per_request_input_tensors={rid: inputs},
            final_stream_rids=set(), partition_done_rids=set(),
            step_context=StepContext(request_ids=(rid,), graph_walk=WALK, slot=0, capture=False),
        )
        self.engine.prepare_inputs(batch)
        return batch

    def encode(self, rid: int, info) -> ExecutingBatch:
        """The encoder's step, its images' patches filled with their number."""
        n = len(info.step_metadata[MEDIA_LAYOUT]["tokens"])
        return self.prepare(ENCODER, rid, info, {
            "pixel_values": [torch.full((PATCHES, 2), i, dtype=torch.uint8) for i in range(n)],
        })

    def run(self, rid: int, info) -> tuple[list[int], ExecutingBatch]:
        """Both steps: the images the encoder encoded, and the LLM's step over the rows they gave."""
        encoded = self.encode(rid, info)
        assert not encoded.failed_requests
        patches = torch.cat([row.tensor_inputs["pixel_values"] for row in encoded.inputs] or [torch.zeros(0, 2)])
        images = patches[::PATCHES, 0].tolist()
        # a row of the tower's output says which image and which of its tokens it is
        rows = [torch.arange(TOKENS).repeat(HIDDEN, 1).T.float() + 100 * i for i in images]
        outputs = {VISION.output: [torch.cat(rows)]} if rows else {}
        return images, self.prepare(LLM, rid, info, {"text_inputs": [_pads().ids], **outputs})


@pytest.fixture
def serving(node):  # noqa: F811
    return _Serving(node)


def _uncached(llm) -> object:
    """The row the LLM runs with nothing cached."""
    serving = _Serving(llm)
    info = serving.arrive(50)
    llm.rope._counters[50] = {"main": 0}
    assert serving.ready(ENCODER, 50, info)
    images, batch = serving.run(50, info)
    assert images == [0, 1]
    return batch.inputs[0]


# (tokens an earlier prompt shares, what the cache then serves, the images encoded)
CASES = {
    "nothing cached": (0, 0, [0, 1]),
    "the text before the first image": (3, 0, [0, 1]),
    "the first image in part": (16, 16, [0, 1]),
    "the first image, and the second in part": (24, 24, [1]),
    "the second image but its last tokens": (32, 32, [1]),
    "both images": (40, 40, []),
}


@pytest.mark.parametrize("case", CASES)
def test_only_images_the_cache_lacks_are_encoded_and_the_llm_runs_the_same_tail(serving, case):
    shared, served, images = CASES[case]
    whole = _uncached(serving.llm)
    if shared:
        serving.cache(1, shared)
    info = serving.arrive(2)
    serving.llm.rope._counters[2] = {"main": 0}

    assert serving.ready(ENCODER, 2, info)
    encoded, batch = serving.run(2, info)

    assert encoded == images
    assert not batch.failed_requests
    (row,) = batch.inputs
    assert row.chunk_start == served and torch.equal(row.input_ids, whole.input_ids[served:])
    assert torch.equal(row.custom_pos_ids, whole.custom_pos_ids[:, served:]), "the left out image moved the prompt"
    assert row.resource_step_info == whole.resource_step_info
    # the rows the LLM splices in are those of the tokens it still runs
    mask = whole.tensor_inputs[MEDIA_MASK]
    expected = whole.tensor_inputs[MEDIA_EMBEDS][int(mask[:served].sum()):]
    if len(expected):
        assert torch.equal(row.tensor_inputs[MEDIA_EMBEDS], expected), "an image's tokens got another's rows"
        assert torch.equal(row.tensor_inputs[MEDIA_MASK], mask[served:])
    else:
        assert not row.tensor_inputs


def test_an_encoder_with_nothing_left_runs_nothing_and_its_node_completes(serving):
    serving.cache(1, 40)
    info = serving.arrive(2)
    assert serving.ready(ENCODER, 2, info)

    batch = serving.encode(2, info)

    assert batch.inputs == [] and batch.request_ids == []
    assert batch.no_forward_rids == {2}, "the LLM would wait for an encoder step that never completes"
    outputs = serving.engine.exec_and_postprocess(batch)
    assert not outputs.get(2)
    assert serving.kv._streams[2]["main"].span_cursor.done == 0, "the encoder's step moved the LLM past its prompt"


def test_a_prompt_with_a_video_is_encoded_whole(serving):
    """Its layout keys nothing, so the lookup finds nothing, whatever the pool holds of the same ids."""
    serving.cache(1, 40)
    info = serving.arrive(2, pads=_pads(video=True))

    assert serving.ready(ENCODER, 2, info)
    images, batch = serving.run(2, info)

    assert images == [0, 1] and batch.inputs[0].chunk_start == 0


def test_a_request_the_llm_finds_less_for_than_its_encoder_left_out_fails(serving, caplog):
    """No path at one rank loses the lease, so this drops it by hand."""
    serving.cache(1, 24)
    info = serving.arrive(2)
    assert serving.ready(ENCODER, 2, info)
    lookup = serving.engine._runner.resolve_cached_prefix
    encoded = serving.encode(2, info)
    assert len(encoded.inputs) == 1
    serving.engine._runner.resolve_cached_prefix = lambda *args: lookup(*args)._replace(tokens=8)

    batch = serving.prepare(LLM, 2, info, {
        "text_inputs": [_pads().ids], VISION.output: [torch.zeros(TOKENS, HIDDEN)],
    })

    assert batch.inputs == [] and 2 in batch.failed_requests, "the LLM ran an image's tokens without its rows"
    # the client gets an error id, and the log says why
    assert f"the encoder left out the media in the prompt's first {ONE} tokens" in caplog.text


def test_rows_for_the_wrong_number_of_images_fail_the_request(serving):
    serving.cache(1, 24)
    info = serving.arrive(2)
    assert serving.ready(ENCODER, 2, info)
    serving.encode(2, info)

    batch = serving.prepare(LLM, 2, info, {
        "text_inputs": [_pads().ids], VISION.output: [torch.zeros(2 * TOKENS, HIDDEN)],
    })

    assert "30 rows for the prompt's 15 pads" in batch.failed_requests[2]


def test_the_answer_is_taken_once_and_kept_until_the_request_leaves(serving):
    serving.cache(1, 24)
    info = serving.arrive(2)
    for _ in range(3):
        assert serving.ready(ENCODER, 2, info)
    assert serving.lookups == 1

    # another request files more of the same prompt before the encoder runs
    serving.cache(3, 40)
    assert serving.ready(ENCODER, 2, info)
    assert serving.encode(2, info).inputs[0].input_seq_len == PATCHES, "the answer changed under a waiting request"

    serving.engine.remove_request(2)
    again = serving.arrive(2)
    assert serving.ready(ENCODER, 2, again)
    assert serving.encode(2, again).inputs == [], "the next request under this handle kept the last one's answer"


def test_an_encoder_that_ran_before_the_pool_had_room_keeps_its_answer(serving, monkeypatch):
    """The LLM takes rows for both images, even if the pool admits the request, with the first one cached, next."""
    serving.cache(1, 24)
    info = serving.arrive(2)
    reserve = serving.kv.reserve
    monkeypatch.setattr(serving.kv, "reserve", lambda rid, *args: object() if rid == 2 else reserve(rid, *args))
    monkeypatch.setattr(serving.kv, "grew_since", lambda mark: True)
    assert serving.ready(ENCODER, 2, info), "the encoder waited for the LLM's pool"
    encoded = serving.encode(2, info)
    assert encoded.inputs[0].input_seq_len == 2 * PATCHES and serving.lookups == 0

    monkeypatch.setattr(serving.kv, "reserve", reserve)
    serving.engine.admit_waiting(lambda rid, node_name: None)
    assert serving.ready(ENCODER, 2, info) and serving.ready(LLM, 2, info)
    batch = serving.prepare(LLM, 2, info, {
        "text_inputs": [_pads().ids], VISION.output: [torch.zeros(2 * TOKENS, HIDDEN)],
    })
    assert not batch.failed_requests and batch.inputs[0].chunk_start == 24


def _chat(i: int) -> list[int]:
    """A prompt of the same shape as `_pads`'s, with its own ids."""
    return [1000 * i + at for at in range(WHOLE)]


def test_chats_waiting_in_a_full_pool_all_run(node):  # noqa: F811
    """Each has 5 pages cached and needs one more. A lookup before the pool admits them holds all 15 pages while each
    waits for room for its whole prompt, and none ever runs."""
    serving = _Serving(node, pages=16)
    for i in (1, 2, 3):
        serving.cache(i, 40, _chat(i))
    waiting = {10 + i: serving.arrive(10 + i, _chat(i)) for i in (1, 2, 3)}

    left_out = {}
    for _ in range(4):
        for rid, info in waiting.items():
            if rid not in left_out:
                assert serving.ready(ENCODER, rid, info), "the encoder waited for the LLM's pool"
        running = [rid for rid, info in waiting.items() if serving.ready(LLM, rid, info)]
        for rid in running:
            node.rope._counters[rid] = {"main": 0}
            images, batch = serving.run(rid, waiting.pop(rid))
            left_out[rid] = images
            served = batch.inputs[0].chunk_start
            assert not batch.failed_requests
            serving.write(rid, WHOLE - served)
            serving.engine.remove_request(rid)
    assert not waiting, f"{sorted(waiting)} never ran"
    assert [] in left_out.values(), "no chat left out its cached images"


def test_with_no_room_in_the_pool_every_image_is_encoded_and_nothing_is_held(node):  # noqa: F811
    serving = _Serving(node, pages=17)
    serving.cache(1, 40)
    blocker = serving.arrive(9, [7000 + i for i in range(11 * PAGE)])
    assert serving.ready(LLM, 9, blocker)
    serving.write(9, 11 * PAGE)
    info = serving.arrive(2)

    assert serving.ready(ENCODER, 2, info)

    assert serving.encode(2, info).inputs[0].input_seq_len == 2 * PATCHES
    assert serving.lookups == 0 and serving.kv._streams[2]["main"].lease is None


@pytest.mark.parametrize("cached_end, kept", [(0, True), (ONE, False)])
def test_a_request_with_left_out_images_keeps_no_log_to_rebuild_it_from(cached_end, kept):
    """A drop frees a request's pages only while a rebuild can write them again, and nobody has the left out rows."""
    policy = RebuildPolicy(walks=frozenset({WALK}), ids_input="text_inputs", sample_output="new_token",
                           loop="decode_loop", copy_width={WALK: HIDDEN})
    rebuilds = object.__new__(Rebuilds)
    pool = HostPool(1 << 12, torch.device("cpu"))
    rebuilds._policies, rebuilds._pool, rebuilds._allowance = {LLM: policy}, pool, None
    rebuilds._copied, rebuilds._ids_walks = {LLM: {WALK: frozenset({VISION.output})}}, {LLM: frozenset({WALK})}
    rebuilds._kept, rebuilds._prefilling = {LLM: {2: KeptIds((LayoutRow(WALK, WHOLE),))}}, {LLM: {2}}
    rebuilds._keeps_ids = {LLM: {2: pool.take(1 << 11)}}
    rebuilds._queued = deque()
    batch = _step((2,), WALK, LLM, rebuild=None, per_request_input_tensors={
        2: {"text_inputs": [_pads().ids], VISION.output: [torch.zeros(TOKENS, HIDDEN)]},
    }, per_request_input_metadata={2: EMPTY_INPUT_METADATA._replace(cached_media_end=cached_end)})
    batch.per_request_info[2].step_metadata = {}

    forgot = rebuilds.record(batch)

    assert forgot == ([] if kept else [2]) and (rebuilds.kept(2, LLM) is not None) == kept


class _Graphs:
    """The runtime of a worker that runs (node, walk) pairs in these worker graphs."""

    def __init__(self, graphs: dict):
        self._graphs = graphs

    def get_worker_graph_id_for_node(self, node_name: str, walk: str) -> int:
        if (node_name, walk) not in self._graphs:
            raise ValueError(f"Could not find worker graph for node {node_name!r}")
        return self._graphs[node_name, walk]


PLACEMENTS = {
    "one worker graph": ({(ENCODER, WALK): 0, (LLM, WALK): 0}, {ENCODER: 1, LLM: 1}, True),
    "two worker graphs, which the conductor places apart": (
        {(ENCODER, WALK): 0, (LLM, WALK): 1}, {ENCODER: 1, LLM: 1}, False,
    ),
    "the LLM prefills on another worker": ({(ENCODER, WALK): 0}, {ENCODER: 1, LLM: 1}, False),
    "the LLM on two ranks": ({(ENCODER, WALK): 0, (LLM, WALK): 0}, {ENCODER: 1, LLM: 2}, False),
    "no LLM here": ({(ENCODER, WALK): 0}, {ENCODER: 1}, False),
}


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_an_encoder_is_paired_only_with_an_llm_of_one_rank_in_its_worker_graph(placement):
    graphs, instance, paired = PLACEMENTS[placement]
    engine = make_engine(_graph_runtime=_Graphs(graphs), _keyed_walks={LLM: {WALK}}, _item_encoders={ENCODER},
                         _submodules={ENCODER: make_mgmt(_encoder())})
    walks = {WALK: SimpleNamespace(get_nodes=lambda: [ENCODER, LLM])}

    engine._pair_encoders(SimpleNamespace(get_graph_walk_graphs=lambda: walks), instance)

    assert engine._encoder_readers == ({ENCODER: {WALK: LLM}} if paired else {})


def test_an_encoder_that_cannot_leave_images_out_is_not_paired():
    class _Whole(NodeSubmodule):
        def prepare_inputs(self, *args, **kwargs): ...
        def forward(self, *args, **kwargs): ...

    engine = make_engine(_graph_runtime=_Graphs({(ENCODER, WALK): 0, (LLM, WALK): 0}), _keyed_walks={LLM: {WALK}},
                         _item_encoders={ENCODER}, _submodules={ENCODER: make_mgmt(_Whole())})
    walks = {WALK: SimpleNamespace(get_nodes=lambda: [ENCODER, LLM])}

    engine._pair_encoders(SimpleNamespace(get_graph_walk_graphs=lambda: walks), {ENCODER: 1, LLM: 1})

    assert engine._encoder_readers == {}


def test_the_layout_keeps_an_image_until_its_last_token_is_cached():
    layout = media_layout(_pads())

    kept = [encoded_media(layout, n)["offset"] for n in (0, ONE - 1, ONE, TWO - 1, TWO)]

    assert kept == [layout["offset"], layout["offset"], layout["offset"][1:], layout["offset"][1:], []]
