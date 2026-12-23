"""A media encoder's step speculates into the chunked prefill it feeds only when the whole prompts fit the budget."""

from types import SimpleNamespace

import pytest
import torch
from test_graph_runtime import _MINTER, _build, _finish_node, _fwd_info, _store_outputs
from test_micro_scheduler import _SizedEngine

from mstar.engine.chunking import ChunkRange
from mstar.graph.base import GraphEdge, GraphNode, Sequential
from mstar.graph.runtime.base import ColumnarEdgeSpecs
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import WorkerGraph, _wrap_node_in_loop
from mstar.model.submodule_base import ChunkingPolicy, InputSeqLenInfo, chunk_tick_name
from mstar.testing_utils.worker import make_worker
from mstar.utils.containers import ParallelList
from mstar.worker.chunk_loops import ChunkLoops
from mstar.worker.micro_scheduler import ReadyNodeEntry, ScheduledBatch
from mstar.worker.stream_buffers import StreamBufferManager

WALK = "prefill_vision"
ENCODER = "vision_encoder"
LLM = "LLM"


class _VisionEngine(_SizedEngine):
    """``prompts``: rid -> its prompt's tokens; ``laid_out``: whether they are known before the encoder finishes."""

    def __init__(self, prompts, laid_out=True, **kw):
        super().__init__(unready=(), **kw)
        self.prompts, self.laid_out = prompts, laid_out

    def get_max_batch_tokens(self, node_name, graph_walk):
        return self._max_batch_tokens if node_name == LLM else None

    def supports_chunked_prefill(self, node_name, graph_walk):
        return (node_name, graph_walk) == (LLM, WALK)

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        assert inputs["embeds"]
        return InputSeqLenInfo(len(inputs["text"][0]))

    def next_step_len(self, node_name, graph_walk, request_info, rid):
        return self.prompts[rid] if self.laid_out else None

    def speculative_input_seq_len(self, node_name, graph_walk, request_info, prev_seq_len):
        assert prev_seq_len == -1, "only a row from another node is speculated here"


def _arrive(runtime, rid):
    """``rid``'s encoder is ready to run."""
    ready = ColumnarEdgeSpecs.empty()
    ready.add(rid, "pixels", [], False, ENCODER)
    runtime.ingest_inputs_batch(ready, can_buffer=True)


def _vision_worker(prompts, budget, chunkable=True, arrived=True, **engine_args):
    """One request per length in ``prompts``, each with its encoder ready to run if ``arrived``."""
    section = Sequential([
        GraphNode(name=ENCODER, input_names={"pixels"}, outputs=[GraphEdge(name="embeds", next_node=LLM)]),
        GraphNode(name=LLM, input_names={"text", "embeds"},
                  outputs=[GraphEdge(name="token", next_node=EMIT_TO_CLIENT)]),
    ])
    if chunkable:
        section = _wrap_node_in_loop(section, LLM, WALK, ChunkingPolicy(walks=(WALK,), chunkable=True))
    state, runtime, rid = _build(section, 0, WALK, nodes=section.get_nodes(), loops=section.get_loops())
    rids = [rid]
    for i in range(1, len(prompts)):
        rids.append(runtime.add_request(
            request_id=f"rid{i}", partition="default", graph_walk=WALK, partition_worker_graph_ids=[0],
            worker_graph_to_workers=ParallelList([0], [["worker0"]]), loop_caps={},
        ))
        state.add_request(rids[-1], _fwd_info(WALK))
    ready = ColumnarEdgeSpecs.empty()
    for rid, tokens in zip(rids, prompts, strict=True):
        uuids = _store_outputs(runtime.tensor_store, _MINTER, rid, {"text": [torch.arange(tokens)]})
        ready.add(rid, "text", uuids["text"], False, LLM)
        if chunkable:
            ready.add(rid, chunk_tick_name(LLM, WALK), [], False, LLM)
    runtime.ingest_inputs_batch(ready, can_buffer=True)
    for rid in rids if arrived else ():
        _arrive(runtime, rid)
    wg = WorkerGraph(section=section, graph_walks={WALK}, ranks=[0], worker_graph_id=0)
    engine = _VisionEngine(dict(zip(rids, prompts, strict=True)), max_batch_tokens=budget, **engine_args)
    worker = make_worker(
        graph_runtime=runtime, request_state=state, tensor_manager=runtime.tensor_store,
        streams=StreamBufferManager(state, runtime.tensor_store, []),
        chunk_loops=ChunkLoops.from_graphs([wg]), parallel_leader_nodes={ENCODER, LLM},
        engine_manager=SimpleNamespace(get_engine=lambda node: engine),
    )
    return worker, runtime, rids


def _encoder_step(rids):
    return ScheduledBatch(node_name=ENCODER, graph_walk=WALK, request_to_worker_graph=dict.fromkeys(rids, 0))


def _running(batch):
    """``batch`` as the step in flight."""
    return SimpleNamespace(
        batch=batch, node_batch=SimpleNamespace(per_request_info={}, admit_error=None), node_name=batch.node_name,
        partition="default", graph_walk=WALK, tp_seq=-1,
    )


def _tokens(step, prompts):
    """rid -> the tokens ``step`` writes of its prompt."""
    return {
        rid: cr.end - cr.start if (cr := (step.chunk_ranges or {}).get(rid)) else prompts[rid]
        for rid in step.request_to_worker_graph
    }


@pytest.mark.parametrize("prompts, budget, speculates", [
    ([19], 8, False),
    ([19], 32, True),
    ([19, 13], 32, True),
    ([19, 19], 32, False),
])
def test_an_encoder_speculates_into_chunked_prefill_only_prompts_that_fit_the_budget(prompts, budget, speculates):
    worker, _, rids = _vision_worker(prompts, budget)

    target = worker.speculator._choose_spec_target(_encoder_step(rids))

    assert (target is not None) == speculates
    if speculates:
        assert (target.info.node_name, target.info.graph_walk, target.walk_rids) == (LLM, WALK, rids)


def test_an_encoder_does_not_speculate_a_prompt_whose_length_is_unknown():
    worker, _, rids = _vision_worker([19], 32, laid_out=False)

    assert worker.speculator._choose_spec_target(_encoder_step(rids)) is None


@pytest.mark.parametrize("chunkable, budget", [(False, 8), (True, None)])
def test_a_prompt_with_no_budget_to_keep_speculates_whatever_its_length(chunkable, budget):
    worker, _, rids = _vision_worker([19], budget, chunkable, laid_out=False)

    target = worker.speculator._choose_spec_target(_encoder_step(rids))

    assert target.info.node_name == LLM and target.info.graph_walk == WALK and target.walk_rids == rids


@pytest.mark.parametrize("entering, waiting, budget, runs", [
    (19, [13], 32, [19, 13]),
    (100, [300], 256, [100, 156]),
    # what the entering prompt leaves is under the least a chunk may be, and doesn't hold the waiting ones whole
    (19, [19], 32, [0, 19]),
    (950, [40, 50], 1024, [0, 40, 50]),
])
def test_the_next_step_stays_within_the_budget(entering, waiting, budget, runs):
    prompts = [entering, *waiting]
    worker, runtime, (spec, *ready) = _vision_worker(prompts, budget)
    for rid in ready:
        _finish_node(runtime, rid, ENCODER, walk=WALK)
    runtime.pop_rids(ENCODER, WALK, [spec])

    speculation, _ = worker.speculator.build(_running(_encoder_step([spec])))

    tokens = _tokens(speculation.scheduled_batch, dict(zip([spec, *ready], prompts, strict=True)))
    assert sum(tokens.values()) <= budget, f"the step writes {tokens}"
    assert tokens == {rid: n for rid, n in zip([spec, *ready], runs, strict=True) if n}


@pytest.mark.parametrize("parked", [False, True], ids=["queued", "backlogged"])
def test_newer_prompts_do_not_pass_one_they_would_leave_less_than_a_chunk(parked):
    # each leaves 74 tokens of the budget, and a chunk is at least 128
    prompts = [950, 950, 950, 950]
    worker, runtime, (waiting, *newer) = _vision_worker(prompts, 1024, arrived=False)
    _arrive(runtime, waiting)
    _finish_node(runtime, waiting, ENCODER, walk=WALK)
    scheduler = worker.scheduler
    if parked:
        scheduler.backlog[LLM, WALK] = scheduler._assemble_batch(LLM, WALK, [ReadyNodeEntry(waiting, 0, WALK)])

    steps = []
    for rid in newer:
        _arrive(runtime, rid)
        encoding = scheduler.next_batch(exclude_target=(LLM, WALK))
        assert encoding.node_name == ENCODER and encoding.request_to_worker_graph.keys() == {rid}
        speculation, _ = worker.speculator.build(_running(encoding))
        steps.append(_tokens(speculation.scheduled_batch, dict.fromkeys([waiting, *newer], 950)))
        _finish_node(runtime, rid, ENCODER, walk=WALK)

    assert steps == [{waiting: 950}, {newer[0]: 950}, {newer[1]: 950}]


def test_a_prompt_over_the_budget_is_cut_and_its_next_chunk_is_speculated():
    worker, runtime, (rid,) = _vision_worker([19], 8)
    _finish_node(runtime, rid, ENCODER, walk=WALK)
    first = worker.scheduler.next_batch()
    assert first.node_name == LLM and first.chunk_ranges == {rid: ChunkRange(0, 8, 19, 8)}
    # The executor stamps the chunk walks when submitting the step.
    first.chunk_loop_walks = worker.layout.chunk_loops.walks_by_node[LLM]

    target = worker.speculator._choose_spec_target(first)

    assert target.info.node_name == LLM and target.info.is_new_loop_iter and target.walk_rids == [rid]
