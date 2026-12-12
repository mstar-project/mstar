"""A media encoder completes before the scheduler measures and cuts the LLM's first chunk."""

from types import SimpleNamespace

import pytest
from test_graph_runtime import _build, _finish_node, _ingest

from mstar.engine.chunking import ChunkRange
from mstar.graph.base import GraphEdge, GraphNode, Sequential
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import WorkerGraph, _wrap_node_in_loop
from mstar.model.submodule_base import ChunkingPolicy, chunk_tick_name
from mstar.testing_utils.worker import make_worker
from mstar.worker.chunk_loops import ChunkLoops
from mstar.worker.micro_scheduler import ScheduledBatch

WALK = "prefill_vision"
ENCODER = "vision_encoder"
LLM = "LLM"


def _vision_worker(chunkable, budget):
    section = Sequential([
        GraphNode(name=ENCODER, input_names={"pixels"}, outputs=[GraphEdge(name="embeds", next_node=LLM)]),
        GraphNode(name=LLM, input_names={"text", "embeds"},
                  outputs=[GraphEdge(name="token", next_node=EMIT_TO_CLIENT)]),
    ])
    ready = [GraphEdge(name="pixels", next_node=ENCODER), GraphEdge(name="text", next_node=LLM)]
    if chunkable:
        section = _wrap_node_in_loop(section, LLM, WALK, ChunkingPolicy(walks=(WALK,), chunkable=True))
        ready.append(GraphEdge(name=chunk_tick_name(LLM, WALK), next_node=LLM))
    _, runtime, rid = _build(section, 0, WALK, nodes=section.get_nodes(), loops=section.get_loops())
    _ingest(runtime, rid, ready)
    wg = WorkerGraph(section=section, graph_walks={WALK}, ranks=[0], worker_graph_id=0)
    engine = SimpleNamespace(get_max_batch_tokens=lambda node, walk: budget if (node, walk) == (LLM, WALK) else None)
    worker = make_worker(graph_runtime=runtime, chunk_loops=ChunkLoops.from_graphs([wg]),
                         engine_manager=SimpleNamespace(get_engine=lambda node: engine))
    return worker, runtime, rid


def test_chunked_prefill_enters_via_scheduler_then_can_speculate_its_next_chunk():
    worker, runtime, rid = _vision_worker(chunkable=True, budget=8)
    # The graph offers a valid target. A speculative continuation would bypass its first cut.
    assert [t.node_name for t in runtime.speculate_node(ENCODER, [WALK], [rid])] == [LLM]
    batch = ScheduledBatch(node_name=ENCODER, graph_walk=WALK, request_to_worker_graph={rid: 0})
    assert worker.speculator._choose_spec_target(batch) is None
    _finish_node(runtime, rid, ENCODER, walk=WALK)
    first = ScheduledBatch(
        node_name=LLM, graph_walk=WALK, request_to_worker_graph={rid: 0},
        chunk_loop_walks=frozenset({WALK}), chunk_ranges={rid: ChunkRange(0, 8, 19, 8)}, incomplete_node_rids={rid},
    )
    target = worker.speculator._choose_spec_target(first)
    assert target.info.node_name == LLM and target.info.is_new_loop_iter and target.walk_rids == [rid]


@pytest.mark.parametrize("chunkable,budget", [(False, 8), (True, None)])
def test_a_whole_prompt_can_speculate_across_nodes(chunkable, budget):
    worker, _, rid = _vision_worker(chunkable, budget)
    batch = ScheduledBatch(node_name=ENCODER, graph_walk=WALK, request_to_worker_graph={rid: 0})
    target = worker.speculator._choose_spec_target(batch)
    assert target.info.node_name == LLM and target.info.graph_walk == WALK and target.walk_rids == [rid]
