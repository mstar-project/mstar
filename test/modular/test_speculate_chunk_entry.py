"""A media encoder completes before the scheduler measures and cuts the LLM's first chunk."""

from types import SimpleNamespace

import pytest
import torch
from test_graph_runtime import _MINTER, _build, _finish_node, _store_outputs
from test_micro_scheduler import _SizedEngine

from mstar.engine.chunking import ChunkRange
from mstar.graph.base import GraphEdge, GraphNode, Sequential
from mstar.graph.runtime.base import ColumnarEdgeSpecs
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import WorkerGraph, _wrap_node_in_loop
from mstar.model.submodule_base import ChunkingPolicy, InputSeqLenInfo, chunk_tick_name
from mstar.testing_utils.worker import make_worker
from mstar.worker.chunk_loops import ChunkLoops
from mstar.worker.micro_scheduler import ScheduledBatch

WALK = "prefill_vision"
ENCODER = "vision_encoder"
LLM = "LLM"


class _VisionEngine(_SizedEngine):
    def supports_chunked_prefill(self, node_name, graph_walk):
        return (node_name, graph_walk) == (LLM, WALK)

    def input_sequence_len(self, node_name, graph_walk, request_info, inputs, rid=None):
        assert inputs["embeds"]
        return InputSeqLenInfo(len(inputs["text"][0]))


def _vision_worker(chunkable, budget):
    section = Sequential([
        GraphNode(name=ENCODER, input_names={"pixels"}, outputs=[GraphEdge(name="embeds", next_node=LLM)]),
        GraphNode(name=LLM, input_names={"text", "embeds"},
                  outputs=[GraphEdge(name="token", next_node=EMIT_TO_CLIENT)]),
    ])
    if chunkable:
        section = _wrap_node_in_loop(section, LLM, WALK, ChunkingPolicy(walks=(WALK,), chunkable=True))
    state, runtime, rid = _build(section, 0, WALK, nodes=section.get_nodes(), loops=section.get_loops())
    uuids = _store_outputs(runtime.tensor_store, _MINTER, rid, {"text": [torch.arange(19)]})
    ready = ColumnarEdgeSpecs.empty()
    ready.add(rid, "pixels", [], False, ENCODER)
    ready.add(rid, "text", uuids["text"], False, LLM)
    if chunkable:
        ready.add(rid, chunk_tick_name(LLM, WALK), [], False, LLM)
    runtime.ingest_inputs_batch(ready, can_buffer=True)
    wg = WorkerGraph(section=section, graph_walks={WALK}, ranks=[0], worker_graph_id=0)
    engine_cls = _VisionEngine if chunkable else _SizedEngine
    engine = engine_cls(unready=(), max_batch_tokens=budget)
    worker = make_worker(
        graph_runtime=runtime, request_state=state, tensor_manager=runtime.tensor_store,
        chunk_loops=ChunkLoops.from_graphs([wg]), parallel_leader_nodes={ENCODER, LLM},
        engine_manager=SimpleNamespace(get_engine=lambda node: engine),
    )
    return worker, runtime, rid


def test_chunked_prefill_enters_via_scheduler_then_can_speculate_its_next_chunk():
    worker, runtime, rid = _vision_worker(chunkable=True, budget=8)
    # The graph offers a valid target. A speculative continuation would bypass its first cut and run all 19 tokens.
    assert [t.node_name for t in runtime.speculate_node(ENCODER, [WALK], [rid])] == [LLM]
    batch = ScheduledBatch(node_name=ENCODER, graph_walk=WALK, request_to_worker_graph={rid: 0})
    spec_target = worker.speculator._choose_spec_target(batch)
    if spec_target is not None:
        # On main, _choose_spec_target returns LLM with no chunk range, running all 19 tokens past the budget of 8.
        first = worker.speculator._build_spec_batch(spec_target, batch)
    else:
        _finish_node(runtime, rid, ENCODER, walk=WALK)
        first = worker.scheduler.next_batch()
    assert first.node_name == LLM and first.graph_walk == WALK
    cr = (first.chunk_ranges or {}).get(rid)
    assert cr == ChunkRange(0, 8, 19, 8), f"first LLM step bypassed chunk budget (spec_target={spec_target}, cr={cr})"
    assert first.incomplete_node_rids == {rid}
    # The executor stamps the chunk walks when submitting the step.
    first.chunk_loop_walks = worker.layout.chunk_loops.walks_by_node[LLM]
    assert first.loop_strides([rid]) == [8]
    target = worker.speculator._choose_spec_target(first)
    assert target.info.node_name == LLM and target.info.is_new_loop_iter and target.walk_rids == [rid]


@pytest.mark.parametrize("chunkable,budget", [(False, 8), (True, None)])
def test_a_whole_prompt_can_speculate_across_nodes(chunkable, budget):
    worker, _, rid = _vision_worker(chunkable, budget)
    batch = ScheduledBatch(node_name=ENCODER, graph_walk=WALK, request_to_worker_graph={rid: 0})
    target = worker.speculator._choose_spec_target(batch)
    assert target.info.node_name == LLM and target.info.graph_walk == WALK and target.walk_rids == [rid]
