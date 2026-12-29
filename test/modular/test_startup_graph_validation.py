"""Graph, partition and node_groups declarations the conductor cannot serve
are rejected when it starts, not served wrongly later.

``validate_deployment`` refuses: a walk in no partition or in two, a
partition naming an undefined walk, a node placed by no node_group or by two
for one walk, a node_group naming an undefined walk, a rank no walk runs on,
and the stream-driven
shapes the runtime and conductor can't account for: a self-triggered consumer
(every input streamed) sharing its worker graph with another top-level entity,
and a consumer walk across worker graphs, unless its consumers are gated and
its worker graphs share workers. The sweep at the bottom builds every shipped config
through ``Conductor.__init__`` (workers and sockets stubbed, no weights) so
none of them trips the new checks, and checks that each config's KV pools
hold its cap at full length.
"""
import importlib.util
import json
import logging
import sys
import types
import urllib.error
from pathlib import Path

import pytest
import torch
import yaml
from rust_runtime import Inboxes, build_runtime
from test_graph_runtime import (
    _fwd_info,
    _ingest,
    _sharding_config,
    _store_outputs,
)

import mstar.conductor.conductor as conductor_mod
from mstar.communication.tensor_uuid import TensorUuidMinter
from mstar.conductor.conductor import Conductor
from mstar.conductor.request_info import PartitionDefinition
from mstar.distributed.base import ShardingConfig
from mstar.graph.base import GraphEdge, GraphNode, Loop, Sequential
from mstar.graph.runtime.base import ColumnarEdgeSpecs, RouteInput, SendInput
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION
from mstar.model.registry import MODEL_REGISTRY, get_model_class, model_init_kwargs
from mstar.streaming.chunk_policy import FixedChunkPolicy
from mstar.streaming.topology import Connection, PartitionTopology, StreamingGraphEdge
from mstar.testing_utils.model import StubModel
from mstar.utils.containers import ParallelList
from mstar.validation import DeploymentError, validate_deployment
from mstar.validation.placement import instance_state_placement_problems

ROOT = Path(__file__).resolve().parents[2]


class _ToyModel(StubModel):
    def __init__(self, walks, partitions=None, topology=None, tp_enabled_nodes=()):
        self._walks = walks
        self._partitions = partitions
        self._topology = topology
        self._tp_enabled_nodes = set(tp_enabled_nodes)

    def get_graph_walk_graphs(self):
        return self._walks()

    def get_partitions(self):
        return self._partitions() if self._partitions else super().get_partitions()

    def get_partition_topology(self):
        return self._topology() if self._topology else super().get_partition_topology()

    def get_default_sharding_config(self):
        return ShardingConfig(groups=[], tp_enabled_nodes=self._tp_enabled_nodes, shard_dim={})


def _config(tmp_path, node_groups) -> str:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({"max_seq_len": 64, "node_groups": node_groups}))
    return str(path)


def _validate(model, config_path):
    return validate_deployment(model, yaml.safe_load(Path(config_path).read_text()), config_path)


def _start_conductor(model, config_path, tmp_path, monkeypatch) -> Conductor:
    monkeypatch.setattr(Conductor, "_launch_workers", lambda self: None)
    monkeypatch.setattr(conductor_mod, "make_communicator", lambda **kw: None)
    return Conductor(model, config_path, socket_path_prefix=str(tmp_path / "s"))


def _llm(name="llm"):
    return GraphNode(name=name, input_names=["x"], outputs=[
        GraphEdge(next_node=EMIT_TO_CLIENT, name="y", output_modality="text"),
    ])


def _prefill_decode():
    return {"prefill": _llm(), "decode": _llm()}


# -- partitions ---------------------------------------------------------------


def test_walk_in_no_partition_is_rejected(tmp_path, monkeypatch):
    """On main the walk is filed under 'default', its worker graph is never
    registered on a worker, and the conductor still routes to it: a hang."""
    model = _ToyModel(_prefill_decode, partitions=lambda: [
        PartitionDefinition(name="default", graph_walks={"prefill"}),
    ])
    cfg = _config(tmp_path, [{"node_names": ["llm"], "ranks": [0]}])
    with pytest.raises(ValueError, match=r"Graph walk 'decode' is in 0 partitions \[\]"):
        _start_conductor(model, cfg, tmp_path, monkeypatch)


def test_walk_in_two_partitions_is_rejected(tmp_path):
    model = _ToyModel(_prefill_decode, partitions=lambda: [
        PartitionDefinition(name="A", graph_walks={"prefill", "decode"}),
        PartitionDefinition(name="B", graph_walks={"decode"}),
    ])
    cfg = _config(tmp_path, [{"node_names": ["llm"], "ranks": [0]}])
    with pytest.raises(ValueError, match=r"Graph walk 'decode' is in 2 partitions \['A', 'B'\]"):
        _validate(model, cfg)


def test_partition_naming_an_undefined_walk_is_rejected(tmp_path):
    model = _ToyModel(_prefill_decode, partitions=lambda: [
        PartitionDefinition(name="default", graph_walks={"prefill", "decode", "decod"}),
    ])
    cfg = _config(tmp_path, [{"node_names": ["llm"], "ranks": [0]}])
    with pytest.raises(ValueError, match=r"Partition 'default' lists graph walks \['decod'\]"):
        _validate(model, cfg)


# -- node_groups --------------------------------------------------------------


def test_node_in_two_node_groups_is_rejected(tmp_path, monkeypatch):
    """On main the later group silently wins: worker_0 is never launched."""
    cfg = _config(tmp_path, [
        {"node_names": ["llm"], "ranks": [0]},
        {"node_names": ["llm"], "ranks": [1]},
    ])
    with pytest.raises(ValueError, match=(
        r"node 'llm' of graph walk '(prefill|decode)' is placed by node_groups\[0\], node_groups\[1\]"
    )):
        _start_conductor(_ToyModel(_prefill_decode), cfg, tmp_path, monkeypatch)


def test_node_in_no_node_group_is_rejected(tmp_path):
    cfg = _config(tmp_path, [{"node_names": ["llm"], "ranks": [0], "graph_walks": ["prefill"]}])
    with pytest.raises(ValueError, match=r"node 'llm' of graph walk 'decode' is placed by no node_groups entry"):
        _validate(_ToyModel(_prefill_decode), cfg)


def test_a_rank_no_walk_runs_on_is_rejected(tmp_path):
    cfg = _config(tmp_path, [
        {"node_names": ["llm"], "ranks": [0]},
        {"node_names": ["left_over"], "ranks": [1, 2]},
    ])
    with pytest.raises(ValueError, match=r"names ranks \[1, 2\], but no node of any graph walk runs on them"):
        _validate(_ToyModel(_prefill_decode), cfg)
    # a group whose walks don't hold its node
    cfg = _config(tmp_path, [
        {"node_names": ["llm"], "ranks": [0], "graph_walks": ["prefill", "decode"]},
        {"node_names": ["other"], "ranks": [1], "graph_walks": ["decode"]},
    ])
    with pytest.raises(ValueError, match=r"node_groups names ranks \[1\]"):
        _validate(_ToyModel(_prefill_decode), cfg)


def test_a_left_over_group_on_a_rank_a_walk_uses_is_accepted(tmp_path, monkeypatch):
    cfg = _config(tmp_path, [
        {"node_names": ["llm"], "ranks": [0]},
        {"node_names": ["left_over"], "ranks": [0]},
    ])
    assert _start_conductor(_ToyModel(_prefill_decode), cfg, tmp_path, monkeypatch)._sorted_ranks == [0]


def test_node_group_naming_an_undefined_walk_is_rejected(tmp_path):
    cfg = _config(tmp_path, [
        {"node_names": ["llm"], "ranks": [0], "graph_walks": ["prefill"]},
        {"node_names": ["llm"], "ranks": [1], "graph_walks": ["decode", "deocde"]},
    ])
    with pytest.raises(ValueError, match=r"node_groups\[1\] \(nodes \['llm'\]\) lists graph_walks \['deocde'\]"):
        _validate(_ToyModel(_prefill_decode), cfg)


def test_one_node_on_different_ranks_per_walk_is_accepted(tmp_path, monkeypatch):
    cfg = _config(tmp_path, [
        {"node_names": ["llm"], "ranks": [0], "graph_walks": ["prefill"]},
        {"node_names": ["llm"], "ranks": [1], "graph_walks": ["decode"]},
    ])
    c = _start_conductor(_ToyModel(_prefill_decode), cfg, tmp_path, monkeypatch)
    assert c.node_walk_to_wg[("llm", "prefill")].ranks == [0]
    assert c.node_walk_to_wg[("llm", "decode")].ranks == [1]


# -- stream-driven walks ------------------------------------------------------


def _stream_model(chunk_walk, extra_walks=None, tp_enabled_nodes=(), producer=None):
    """Producer partition P streams ``codes`` into consumer partition C."""
    def walks():
        out = {
            "gen": producer() if producer else GraphNode(name="producer", input_names=["prompt"], outputs=[
                StreamingGraphEdge(next_node="vocoder", name="codes", target_partition="C"),
            ]),
            "chunk": chunk_walk(),
        }
        out.update({k: v() for k, v in (extra_walks or {}).items()})
        return out

    return _ToyModel(
        walks,
        partitions=lambda: [
            PartitionDefinition(name="P", graph_walks={"gen"}),
            PartitionDefinition(name="C", graph_walks={"chunk", *(extra_walks or {})}),
        ],
        topology=lambda: PartitionTopology(partitions=["P", "C"], connections=[
            Connection(from_partition="P", to_partition="C", edge_name="codes",
                       chunk_policy_factory=lambda: FixedChunkPolicy(chunk_size=1)),
        ]),
        tp_enabled_nodes=tp_enabled_nodes,
    )


def _vocoder(outputs=None):
    return GraphNode(name="vocoder", input_names=["codes"], outputs=outputs or [
        GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
    ])


def _vocoder_then_post():
    return Sequential([
        _vocoder([GraphEdge(next_node="post", name="wave")]),
        GraphNode(name="post", input_names=["wave"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
        ]),
    ])


def _gated_vocoder_then_post():
    """The vocoder also waits on a ``trigger`` the conductor sends each pass."""
    walk = _vocoder_then_post()
    walk.sections[0] = GraphNode(name="vocoder", input_names=["codes", "trigger"],
                                 outputs=[GraphEdge(next_node="post", name="wave")])
    return walk


def test_self_triggered_consumer_sharing_its_worker_graph_is_rejected(tmp_path):
    """A consumer and a same-group successor merge into one worker graph. Its
    completion counts entity runs (the re-armed consumer running twice reads
    as done) and the pass-end reset drops the successor's buffered input."""
    cfg = _config(tmp_path, [{"node_names": ["producer", "vocoder", "post"], "ranks": [0]}])
    with pytest.raises(ValueError, match=(
        r"graph walk 'chunk' of consumer partition 'C' has self-triggered consumers \['vocoder'\] "
        r"\(every input streamed\) among 2 top-level entities \['post', 'vocoder'\] in one worker graph"
    )):
        _validate(_stream_model(_vocoder_then_post), cfg)


def _loop_then_post():
    return Sequential([
        Loop(name="chunk_loop", max_iters=4, outputs=[], section=_vocoder([GraphEdge(next_node="post", name="wave")])),
        GraphNode(name="post", input_names=["wave"], outputs=[
            GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
        ]),
    ])


def test_self_triggered_consumer_loop_sharing_its_worker_graph_is_rejected(tmp_path):
    """A finished Loop reseeds the streaming readiness of a member whose every
    input is streamed, so the Loop restarts on the next chunk."""
    cfg = _config(tmp_path, [{"node_names": ["producer", "vocoder", "post"], "ranks": [0]}])
    with pytest.raises(ValueError, match=r"has self-triggered consumers \['chunk_loop'\]"):
        _validate(_stream_model(_loop_then_post), cfg)


class _ChunkWalkRuntime:
    """The graph runtime of worker_0, hosting the 'chunk' walk's worker graphs,
    driven the way the worker drives it."""

    def __init__(self, node_groups, tmp_path):
        wgs = _stream_model(_gated_vocoder_then_post).get_worker_graphs(_config(tmp_path, node_groups))
        for i, wg in enumerate(wgs):
            wg.worker_graph_id = i
        self.wgs = [wg for wg in wgs if "chunk" in wg.graph_walks]
        self.wg_of = {node: wg.worker_graph_id for wg in self.wgs for node in wg.section.get_nodes()}
        ids = [wg.worker_graph_id for wg in self.wgs]
        self.inboxes = Inboxes("worker_0", tmp_path)
        self.rt = build_runtime(
            inboxes=self.inboxes,
            my_worker_id="worker_0", my_worker_graphs=self.wgs,
            all_wg_ids_to_graph_walks={i: {"chunk"} for i in ids},
            all_wg_ids_to_dyn_loops={i: set() for i in ids},
            all_wg_ids_to_nodes={wg.worker_graph_id: set(wg.section.get_nodes()) for wg in self.wgs},
            node_to_partition={"vocoder": "C", "post": "C"}, sharding_config=_sharding_config(),
        )
        self.rid = self.rt.add_request(
            request_id="r", partition="C", graph_walk="chunk", partition_worker_graph_ids=ids,
            worker_graph_to_workers=ParallelList(ids, [["worker_0"]] * len(ids)),
            loop_caps={},
        )
        self.minter = TensorUuidMinter("worker_0")

    def trigger(self):
        _ingest(self.rt, self.rid, [GraphEdge(next_node="vocoder", name="trigger")])

    def feed_chunk(self):
        """What the worker's stream poll does with a popped chunk; returns the refused edges."""
        block = ColumnarEdgeSpecs.empty()
        block.add_edge(self.rid, GraphEdge(name="codes", next_node="vocoder", is_streaming=True))
        return self.rt.ingest_inputs_batch(block, can_buffer=False, is_streaming=True)

    def run(self, node):
        """Run one step of ``node``; returns the worker graphs it completed."""
        rt, rid = self.rt, self.rid
        sig = rt.get_output_signals(node, "chunk")
        uuids = _store_outputs(rt.tensor_store, self.minter, rid, {s: [torch.ones(1)] for s in sig})
        assert rt.pop_rids(node, "chunk", [rid], check_ready=True) is not None, f"{node} not ready"
        out = rt.complete_and_route_batch(RouteInput(
            partition="C", graph_walk="chunk", node_name=node, output_signals=sig,
            wg_ids=ParallelList([rid], [self.wg_of[node]]),
            tensors=[u for s in sig for u in uuids[s]], num_tensors=[1] * len(sig),
        ))
        earlier = len(self.reports())
        rt.send_outputs(SendInput(
            completion_id=out.completion_id, new_token_counts=ParallelList([rid], [{}]),
            per_request_info=ParallelList([rid], [_fwd_info("chunk", "C")]),
        ))
        return [wg for wgs, _ in self.reports()[earlier:] for wg in wgs]

    def reports(self):
        return [(body.worker_graph_ids, body.partition_done) for body in self.inboxes.bodies("conductor")]


def test_gated_consumer_sharing_its_worker_graph_runs_once_per_pass(tmp_path):
    """A consumer that also waits on a conductor input runs once per pass: the
    next chunk is refused until the conductor sends the next pass's input,
    which it does only after the whole worker graph reports done."""
    w = _ChunkWalkRuntime([{"node_names": ["producer", "vocoder", "post"], "ranks": [0]}], tmp_path)
    wg, = w.wgs
    assert set(wg.section.get_nodes()) == {"vocoder", "post"}
    for _ in range(3):  # three passes, one chunk each
        w.trigger()
        assert w.feed_chunk() == []
        assert w.run("vocoder") == []
        assert w.feed_chunk(), "the next chunk is refused until the next pass's trigger"
        assert w.run("post") == [wg.worker_graph_id]


def test_colocated_successor_reports_the_final_stream(tmp_path):
    """Across worker graphs on one worker, the final-stream flag is the
    worker's, so post's report, which closes the pass, carries it."""
    w = _ChunkWalkRuntime([
        {"node_names": ["producer"], "ranks": [0]},
        {"node_names": ["vocoder"], "ranks": [0]},
        {"node_names": ["post"], "ranks": [0]},
    ], tmp_path)
    voc, post = w.wg_of["vocoder"], w.wg_of["post"]
    assert voc != post
    w.trigger()
    w.feed_chunk()
    w.rt.mark_partition_done(w.rid, "C")  # the vocoder step popped the final chunk
    assert w.run("vocoder") == [voc]
    assert w.run("post") == [post]
    assert w.reports() == [([voc], True), ([post], True)]


_ONE = {"ranks": [1]}
_TP2 = {"ranks": [1, 2], "tp_size": 2}


@pytest.mark.parametrize("chunk_walk,vocoder,post,accepted", [
    # post's worker never pops the final chunk, so its report closing the pass
    # lacks the flag; a self-triggered vocoder's passes also overlap post's
    (_vocoder_then_post, _ONE, {"ranks": [2]}, False),
    (_gated_vocoder_then_post, _ONE, {"ranks": [2]}, False),
    # on one worker the flag is shared, but self-triggered passes still overlap
    (_vocoder_then_post, _ONE, _ONE, False),
    (_gated_vocoder_then_post, _ONE, _ONE, True),
    # one TP instance on the same ranks shares the flag too
    (_gated_vocoder_then_post, _TP2, _TP2, True),
    # node_groups on the same ranks, replica for replica, pick one replica together
    (_gated_vocoder_then_post, {"ranks": [1, 2]}, {"ranks": [1, 2]}, True),
], ids=["self_triggered", "gated", "self_triggered_colocated", "gated_colocated", "gated_colocated_tp",
     "gated_dp_replicas"])
def test_consumer_walk_across_worker_graphs(chunk_walk, vocoder, post, accepted, tmp_path, monkeypatch):
    cfg = _config(tmp_path, [
        {"node_names": ["producer"], "ranks": [0]},
        {"node_names": ["vocoder"], **vocoder},
        {"node_names": ["post"], **post},
    ])
    model = _stream_model(chunk_walk, tp_enabled_nodes=["vocoder", "post"])
    if accepted:
        c = _start_conductor(model, cfg, tmp_path, monkeypatch)
        assert c.node_walk_to_wg[("vocoder", "chunk")] is not c.node_walk_to_wg[("post", "chunk")]
        return
    with pytest.raises(ValueError, match=(
        r"graph walk 'chunk' of consumer partition 'C' consumes a stream and spans "
        r"2 worker graphs \[\['vocoder'\], \['post'\]\] on ranks"
    )):
        _start_conductor(model, cfg, tmp_path, monkeypatch)


def test_consumer_loop_spanning_worker_graphs_is_rejected(tmp_path):
    def looped():
        return Loop(name="chunk_loop", section=_vocoder_then_post(), max_iters=4, outputs=[])
    cfg = _config(tmp_path, [
        {"node_names": ["producer", "vocoder"], "ranks": [0]},
        {"node_names": ["post"], "ranks": [1]},
    ])
    with pytest.raises(ValueError, match="consumes a stream and spans 2 worker graphs"):
        _validate(_stream_model(looped), cfg)


def test_single_node_consumer_walks_are_accepted(tmp_path, monkeypatch):
    """The shipped shapes: a lone consumer, a consumer Loop (one top-level
    entity, as Nemotron's nano_llm loop), and a TP consumer, which is one
    worker graph on several ranks."""
    def looped():
        return Loop(name="chunk_loop", section=_vocoder(), max_iters=4, outputs=[])

    for chunk in (_vocoder, looped):
        cfg = _config(tmp_path, [{"node_names": ["producer", "vocoder"], "ranks": [0]}])
        c = _start_conductor(_stream_model(chunk), cfg, tmp_path, monkeypatch)
        assert c.node_walk_to_wg[("vocoder", "chunk")].consumes_stream

    cfg = _config(tmp_path, [
        {"node_names": ["producer"], "ranks": [0]},
        {"node_names": ["vocoder"], "ranks": [1, 2], "tp_size": 2},
    ])
    c = _start_conductor(_stream_model(_vocoder, tp_enabled_nodes=["vocoder"]), cfg, tmp_path, monkeypatch)
    assert c.node_walk_to_wg[("vocoder", "chunk")].ranks == [1, 2]


@pytest.mark.parametrize("producer_tp,vocoder_tp,shard_dim,accepted", [
    # a gathered stream: the consumer emits each chunk under a uuid its
    # StreamBuffer never registered, and no chunk is ever released
    (2, 1, {"codes": 0}, False),
    # a sliced stream: local streaming hands over the whole tensor
    (1, 2, {"codes": 0}, False),
    (2, 2, {"codes": 0}, True),
    (2, 1, {}, True),
], ids=["gathered", "sliced", "same_tp", "replicated"])
def test_sharded_stream_across_tp_sizes_is_rejected(
    producer_tp, vocoder_tp, shard_dim, accepted, tmp_path, monkeypatch,
):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({
        "max_seq_len": 64,
        "node_groups": [
            {"node_names": ["producer"], "ranks": list(range(producer_tp)), "tp_size": producer_tp},
            {"node_names": ["vocoder"], "ranks": list(range(producer_tp, producer_tp + vocoder_tp)),
             "tp_size": vocoder_tp},
        ],
        "sharding_config": {"shard_dim": shard_dim},
    }))
    model = _stream_model(_vocoder, tp_enabled_nodes=["producer", "vocoder"])
    if accepted:
        _start_conductor(model, str(path), tmp_path, monkeypatch)
        return
    with pytest.raises(RuntimeError, match=(
        rf"Streamed signal 'codes' has a shard_dim, but its producer 'producer' in graph walk 'gen' "
        rf"\(TP {producer_tp}\) and consumer 'vocoder' \(TP {vocoder_tp}\) differ in TP size"
    )):
        _start_conductor(model, str(path), tmp_path, monkeypatch)


@pytest.mark.parametrize("accumulated", [False, True], ids=["outputs", "accumulated_outputs"])
def test_a_loop_streaming_a_sharded_signal_across_tp_sizes_is_rejected(accumulated, tmp_path, monkeypatch):
    """The stream leaves through the Loop's own outputs, not the inner node's edge."""
    def generate():
        stream = StreamingGraphEdge(next_node="vocoder", name="codes", target_partition="C")
        return Loop(
            name="generate", max_iters=2,
            section=GraphNode(name="producer", input_names=["prompt"], outputs=[
                GraphEdge(next_node=EMPTY_DESTINATION, name="codes"),
            ]),
            outputs=[] if accumulated else [stream],
            accumulated_outputs=[stream] if accumulated else [],
        )

    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({
        "max_seq_len": 64,
        "node_groups": [
            {"node_names": ["producer"], "ranks": [0, 1], "tp_size": 2},
            {"node_names": ["vocoder"], "ranks": [2]},
        ],
        "sharding_config": {"shard_dim": {"codes": 0}},
    }))
    model = _stream_model(_vocoder, producer=generate, tp_enabled_nodes=["producer", "vocoder"])
    match = r"producer 'producer' in graph walk 'gen' \(TP 2\) and consumer 'vocoder' \(TP 1\)"
    with pytest.raises(RuntimeError, match=match):
        _start_conductor(model, str(path), tmp_path, monkeypatch)


def test_sharded_stream_check_uses_the_walk_that_emits_it():
    """A producer's TP group can be walk-specific: only the emitting walk's
    size counts, whichever way the other walk's size would tip it."""
    from mstar.distributed.base import ShardingGroup

    cfg = ShardingConfig(
        groups=[
            ShardingGroup(nodes={"producer"}, tp_size=2, graph_walks={"warmup"}),
            ShardingGroup(nodes={"vocoder"}, tp_size=2),
        ],
        tp_enabled_nodes={"producer", "vocoder"}, shard_dim={"codes": 0},
    )
    with pytest.raises(RuntimeError, match=r"in graph walk 'gen' \(TP 1\) and consumer 'vocoder' \(TP 2\)"):
        cfg.assert_streams_keep_tp_size([("codes", "producer", "gen", "vocoder")])
    cfg.assert_streams_keep_tp_size([("codes", "producer", "warmup", "vocoder")])


def test_conductor_driven_walk_of_a_consumer_partition_is_accepted(tmp_path, monkeypatch):
    """A consumer partition's walk with no stream-consuming node runs one pass
    per conductor input, so several worker graphs are fine there."""
    def finish():
        return Sequential([
            GraphNode(name="mix", input_names=["trigger"], outputs=[GraphEdge(next_node="post", name="wave")]),
            GraphNode(name="post", input_names=["wave"], outputs=[
                GraphEdge(next_node=EMIT_TO_CLIENT, name="audio", output_modality="audio"),
            ]),
        ])
    cfg = _config(tmp_path, [
        {"node_names": ["producer", "vocoder", "mix"], "ranks": [0]},
        {"node_names": ["post"], "ranks": [1]},
    ])
    c = _start_conductor(_stream_model(_vocoder, extra_walks={"finish": finish}), cfg, tmp_path, monkeypatch)
    assert {wg.worker_graph_id for wg in c.worker_graphs.values() if "finish" in wg.graph_walks} == {
        c.node_walk_to_wg[("mix", "finish")].worker_graph_id,
        c.node_walk_to_wg[("post", "finish")].worker_graph_id,
    }


# -- loops feeding a successor ------------------------------------------------

ITERS = 3


def _loop_feeding_post(accumulate):
    """``step`` runs ITERS times on the conductor input ``x`` and sends ``y`` to
    ``post``: from inside the Loop on every iteration, or once, through
    ``Loop.accumulated_outputs``, when the Loop finishes."""
    if accumulate:
        loop = Loop(name="loop", max_iters=ITERS, outputs=[], section=GraphNode(
            name="step", input_names={"x"}, outputs=[GraphEdge(next_node="step", name="y")]),
            accumulated_outputs=[GraphEdge(next_node="post", name="y")])
    else:
        loop = Loop(name="loop", max_iters=ITERS, outputs=[], section=GraphNode(
            name="step", input_names={"x"}, outputs=[GraphEdge(next_node="post", name="y")]))
    return Sequential([loop, GraphNode(name="post", input_names={"y"}, outputs=[
        GraphEdge(next_node=EMIT_TO_CLIENT, name="out", output_modality="text")])])


def test_loop_member_feeding_a_successor_in_its_worker_graph_is_rejected(tmp_path):
    """``post`` completes once per iteration, so the worker graph's count of
    top-level completions reaches 2 while the Loop is still running, and the
    pass-end reset drops the Loop's state and post's later inputs (#567)."""
    model = _ToyModel(lambda: {"w": _loop_feeding_post(accumulate=False)})
    cfg = _config(tmp_path, [{"node_names": ["step", "post"], "ranks": [0]}])
    with pytest.raises(ValueError, match=(
        r"graph walk 'w': node 'step' of Loop 'loop' sends 'y' to 'post', outside the Loop "
        r"in the same worker graph.*Loop.accumulated_outputs"
    )):
        _validate(model, cfg)


class _LoopWorker:
    """worker_0 hosting walk 'w' as one worker graph, driven as the worker drives it."""

    def __init__(self, tmp_path):
        model = _ToyModel(lambda: {"w": _loop_feeding_post(accumulate=True)})
        wg, = model.get_worker_graphs(_config(tmp_path, [{"node_names": ["step", "post"], "ranks": [0]}]))
        wg.worker_graph_id = 0
        self.rt = build_runtime(
            my_worker_id="worker_0", my_worker_graphs=[wg],
            all_wg_ids_to_graph_walks={0: {"w"}}, all_wg_ids_to_dyn_loops={0: set()},
            all_wg_ids_to_nodes={0: {"step", "post"}},
            node_to_partition={"step": "default", "post": "default"}, sharding_config=_sharding_config(),
        )
        self.rid = self.rt.add_request(
            request_id="r", partition="default", graph_walk="w", partition_worker_graph_ids=[0],
            worker_graph_to_workers=ParallelList([0], [["worker_0"]]),
            loop_caps={},
        )
        self.minter = TensorUuidMinter("worker_0")
        _ingest(self.rt, self.rid, [GraphEdge(next_node="step", name="x")])

    def step_once(self):
        """Run the first ready node; returns (node, reported_done) or None."""
        node = next((n for n in ("post", "step") if self.rt.pop_rids(n, "w", [self.rid], check_ready=True)), None)
        if node is None:
            return None
        rt, rid = self.rt, self.rid
        sig = rt.get_output_signals(node, "w")
        uuids = _store_outputs(rt.tensor_store, self.minter, rid, {s: [torch.ones(1)] for s in sig})
        out = rt.complete_and_route_batch(RouteInput(
            partition="default", graph_walk="w", node_name=node, output_signals=sig,
            wg_ids=ParallelList([rid], [0]), tensors=[u for s in sig for u in uuids[s]],
            num_tensors=[1] * len(sig),
        ))
        plan = rt._rust.take_send_plan(out.completion_id)
        return node, any(r == rid and wgs for r, wgs, *_ in plan.completed)


def test_accumulated_outputs_feed_the_successor_once_after_the_loop(tmp_path):
    """The graph the refusal points to passes startup, and runs ``step`` ITERS
    times, then ``post`` once, reporting done once."""
    w = _LoopWorker(tmp_path)
    trace = []
    while len(trace) < 4 * ITERS and (r := w.step_once()):
        trace.append(r)
    assert trace == [("step", False)] * ITERS + [("post", True)], trace


# -- every shipped config -----------------------------------------------------


def _bare(cls, **attrs):
    """A model whose ``__init__`` needs the checkpoint's files: the graph
    declarations read only ``config`` (defaults here) and a few fields."""
    model = object.__new__(cls)
    model._submodule_cache = {}
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def _constructed(name, model_kwargs, **overrides):
    """A model whose ``__init__`` runs with no checkpoint (dummy mode)."""
    cls = get_model_class(name)
    kwargs = {**model_init_kwargs(name), **model_kwargs, **overrides}
    if "skip_weight_loading" in cls.__init__.__code__.co_varnames:
        kwargs["skip_weight_loading"] = True
    return cls(**kwargs)


def _bagel(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.bagel.bagel_model import BagelModel
    from mstar.model.bagel.config import BagelAutoEncoderConfig, BagelModelConfig, BagelViTConfig
    config = BagelModelConfig(vae_config=BagelAutoEncoderConfig(), vit_config=BagelViTConfig())
    # the placement flags as __init__ leaves them; get_worker_graphs sets them
    return _bare(BagelModel, config=config, _has_cfg_parallel=False,
                 _has_llm_disaggregation=False, _image_gen_remote_handoff=False)


def _chatterbox(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.chatterbox.chatterbox_model import ChatterboxModel
    from mstar.model.chatterbox.config import ChatterboxConfig
    config = ChatterboxConfig.from_variant(name)
    # validate_config_yaml sizes the T3 KV pool against it
    config.max_new_tokens_limit = model_kwargs.get("max_new_tokens_limit", config.max_new_tokens_limit)
    return _bare(ChatterboxModel, config=config, _t3_dtype=torch.bfloat16,
                 voices_dir=None, local_dir="/nonexistent", _shared={})


def _command_a_plus(name, model_kwargs, tmp_path, monkeypatch):
    # Keep the fixture's head dimension while allowing the shipped eight-way TP split.
    fixture = ROOT / "mstar/model/command_a_plus/tests/fixtures/tiny_config.json"
    config = json.loads(fixture.read_text())
    config["text_config"].update(num_attention_heads=8, hidden_size=64)
    (tmp_path / "config.json").write_text(json.dumps(config))
    return _constructed(name, model_kwargs, checkpoint_dir=str(tmp_path), max_seq_len=64)


def _deepseek_ocr(name, model_kwargs, tmp_path, monkeypatch):
    # the checkpoint's config.json as the package's tests ship it, and a stand-in
    # for its tokenizer; nothing is downloaded
    import transformers

    fixture = ROOT / "mstar/model/deepseek_ocr/tests/fixtures/config.json"
    (tmp_path / "config.json").write_text(fixture.read_text())
    tokenizer = types.SimpleNamespace(eos_token_id=1, convert_tokens_to_ids=lambda token: 128815)
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained",
                        classmethod(lambda cls, path: tokenizer))
    return _constructed(name, model_kwargs, model_path_hf=str(tmp_path))


def _cosyvoice3(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.cosyvoice3.config import CosyVoice3Config
    from mstar.model.cosyvoice3.cosyvoice3_model import CosyVoice3Model
    return _bare(CosyVoice3Model, config=CosyVoice3Config())


def _cosmos3(name, model_kwargs, tmp_path, monkeypatch):
    if name in ("cosmos3_edge", "cosmos3_edge_droid"):
        from test_cosmos3_edge_model import _fake_edge_dir
        edge = str(_fake_edge_dir(tmp_path))
        if name == "cosmos3_edge_droid":
            # the policy fine-tune ships no reasoner vision tower
            return _constructed(name, model_kwargs, model_path_hf=edge, reasoner=None)
        return _constructed(name, model_kwargs, model_path_hf=edge)
    if name == "cosmos3_super_i2v_4step":
        # the checkpoint's transformer config has no sound pathway
        return _constructed(name, model_kwargs, sound_gen=False)
    return _constructed(name, model_kwargs)


def _fish_s2_pro(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.fish_s2_pro.config import FishS2ProConfig
    from mstar.model.fish_s2_pro.fish_s2_pro_model import FishS2ProModel
    return _bare(FishS2ProModel, config=FishS2ProConfig())


def _flux2(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinConfig
    model = _constructed(name, model_kwargs)
    model.set_config(Flux2KleinConfig())
    return model


def _z_image(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.z_image.z_image_model import ZImageConfig
    model = _constructed(name, model_kwargs)
    model.set_config(ZImageConfig())
    return model


def _higgs(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.higgs_audio.higgs_audio_model import HiggsAudioModel, HiggsAudioModelConfig, audio_encoder
    from mstar.model.multimodal_decoder import MediaIntake
    config = HiggsAudioModelConfig()
    pad = config.audio_in_token_idx
    return _bare(HiggsAudioModel, config=config, media=(MediaIntake("audio", audio_encoder(), pad, None),))


def _kokoro(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.kokoro.kokoro_model import KokoroModel, KokoroModelConfig
    return _bare(KokoroModel, config=KokoroModelConfig())


def _minicpm_o(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.components.qwen3_lm import Qwen3LMConfig
    from mstar.model.minicpm_o.components.tts import TTSConfig
    from mstar.model.minicpm_o.config import AudioConfig, MiniCPMOConfig, ResamplerConfig, VisionConfig
    from mstar.model.minicpm_o.minicpm_o_model import MiniCPMOModel
    config = MiniCPMOConfig(
        llm=Qwen3LMConfig(), vision=VisionConfig(), resampler=ResamplerConfig(), audio=AudioConfig(),
    )
    # the bundled voice's length, read from the checkpoint's clip in a real boot
    voice = (6.016, 6.016)
    return _bare(MiniCPMOModel, max_seq_len=64, config=config, tts_config=TTSConfig(), _voice_seconds=lambda: voice)


def _orpheus(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.orpheus.orpheus_model import OrpheusModel, OrpheusModelConfig
    return _bare(OrpheusModel, config=OrpheusModelConfig())


def _ltx2_5(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.ltx2_5.config import LTX25Config
    model = _constructed(name, model_kwargs)
    model.set_config(LTX25Config())
    return model


def _minimax_h3(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.minimax_h3.config import H3Config
    model = _constructed(name, model_kwargs)
    model.set_config(H3Config())
    return model


def _phi4mm(name, model_kwargs, tmp_path, monkeypatch):
    """Phi-4-mini's head and rotary geometry with two layers: the resource rules read
    the layer and head counts and the rotary width, not the other sizes."""
    from mstar.model.multimodal_decoder import MediaIntake
    from mstar.model.phi4mm.audio import audio_encoder
    from mstar.model.phi4mm.components.audio import Phi4MMAudioConfig
    from mstar.model.phi4mm.components.vision import Phi4MMVisionConfig
    from mstar.model.phi4mm.config import AUDIO_PAD_ID, IMAGE_PAD_ID, Phi4MMConfig
    from mstar.model.phi4mm.phi4mm_model import Phi4MMModel
    from mstar.model.phi4mm.vision import vision_media_encoder
    config = Phi4MMConfig.from_hf({
        "hidden_size": 3072, "intermediate_size": 8192, "num_hidden_layers": 2,
        "num_attention_heads": 24, "num_key_value_heads": 8, "vocab_size": 1024,
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "partial_rotary_factor": 0.75,
        "max_position_embeddings": 131072, "original_max_position_embeddings": 4096,
        "rope_scaling": {"type": "longrope", "short_factor": [1.0] * 48, "long_factor": [1.0] * 48},
        "tie_word_embeddings": True,
    })
    media = (
        MediaIntake("image", vision_media_encoder(), IMAGE_PAD_ID, None),
        MediaIntake("audio", audio_encoder(), AUDIO_PAD_ID, None),
    )
    return _bare(Phi4MMModel, config=config, vision_config=Phi4MMVisionConfig(),
                 audio_config=Phi4MMAudioConfig(), media=media, local_dir="/nonexistent")


def _qwen3_5(name, model_kwargs, tmp_path, monkeypatch):
    """Small text-only shapes: the resource rules read the layer and head
    counts, not their sizes. A config that drafts with the MTP layer gets a
    text-only model, as `__init__` builds one."""
    from mstar.model.multimodal import vision_encoder
    from mstar.model.multimodal_decoder import MediaIntake
    from mstar.model.qwen3_5.components.mtp import mtp_draft_tokens
    from mstar.model.qwen3_5.config import FULL_ATTENTION, LINEAR_ATTENTION, Qwen3_5Config
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel
    config = Qwen3_5Config(
        num_hidden_layers=4, hidden_size=256, intermediate_size=512,
        layer_types=[LINEAR_ATTENTION] * 3 + [FULL_ATTENTION],
        num_attention_heads=8, num_key_value_heads=2, head_dim=128,
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4,
        vocab_size=1024, rms_norm_eps=1e-6, max_position_embeddings=262144, mtp_num_hidden_layers=1,
    )
    k = config.mtp_num_draft_tokens = mtp_draft_tokens(config, model_kwargs.get("mtp_num_draft_tokens", 0))
    return _bare(
        Qwen3_5DenseModel, config=config, vision_config=None, mtp_k=k,
        media=() if k else (MediaIntake("image", vision_encoder(), 0, None),),
    )


def _muse_configs(text_cls, max_positions):
    """Small Muse text and vision shapes: the resource rules read the layer
    and head counts, not their sizes."""
    from mstar.model.muse.config import (
        FULL_ATTENTION,
        SLIDING_ATTENTION,
        WINDOW_ATTENTION,
        MuseGlimmerVisionConfig,
    )
    text = text_cls(
        num_hidden_layers=4, hidden_size=256, intermediate_size=512, num_attention_heads=8,
        num_key_value_heads=2, head_dim=64, vocab_size=1024,
        layer_types=[SLIDING_ATTENTION] * 3 + [FULL_ATTENTION], layer_rope_theta=[5e5] * 3 + [0.0],
        sliding_window=1024, max_position_embeddings=max_positions, rms_norm_eps=1e-5,
        post_norm_eps=1e-5, image_token_id=0,
    )
    vision = MuseGlimmerVisionConfig(
        hidden_size=64, intermediate_size=128, num_attention_heads=2, num_hidden_layers=2,
        patch_size=14, patch_temporal=2, merge_size=2, pos_emb_height=32, pos_emb_width=32,
        layer_types=[WINDOW_ATTENTION, FULL_ATTENTION], out_hidden_size=256,
        projector_hidden_size=256, text_hidden_size=256,
    )
    return text, vision


def _muse_glimmer(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.multimodal import vision_encoder
    from mstar.model.multimodal_decoder import MediaIntake
    from mstar.model.muse.config import MuseGlimmerConfig
    from mstar.model.muse.glimmer_model import MuseGlimmerModel
    config, vision_config = _muse_configs(MuseGlimmerConfig, 131072)
    return _bare(
        MuseGlimmerModel, config=config, vision_config=vision_config,
        media=(MediaIntake("image", vision_encoder(), 0, None),),
    )


# Inkling-2-Mini's text_config, as much of it as `Inkling2Config.from_hf` reads
_INKLING2_TEXT = {
    "hidden_size": 2304, "num_hidden_layers": 24, "num_attention_heads": 24, "num_key_value_heads": 8,
    "head_dim": 128, "vocab_size": 201024, "unpadded_vocab_size": 200058, "sliding_window_size": 1024,
    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22], "d_rel": 16,
    "rel_extent": 1024, "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
    "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0, "rms_norm_eps": 1e-06,
    "n_layers_per_attn_res_block": 6, "n_routed_experts": 128, "num_experts_per_tok": 8, "intermediate_size": 1152,
    "route_scale": 8.0, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "final_logit_softcapping": 30.0,
    "sconv_kernel_size": 4, "model_max_length": 1048576,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
}
# and its bundled DSpark drafter's mtp_config
_INKLING2_MTP = {
    "hidden_size": 2304, "num_hidden_layers": 3, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
    "intermediate_size": 9216, "max_position_embeddings": 1048576, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
    "local_layer_ids": [0, 2], "sliding_window_size": 1024, "block_size": 8, "markov_rank": 256,
    "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 23, 41, 48],
}


def _inkling2(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.inkling2.inkling2_model import AutoTokenizer
    from mstar.model.inkling2.prompt import FRAMING, InklingPrompt

    # Let the constructor select the walks and draft mode for each deployment. Only the tokenizer
    # stands in for a download, with one token per byte of ordinary text.
    vision = {
        "text_hidden_size": 2304, "native_patch_size": 20, "adapter_merge_size": 2,
        "hidden_size": 1024, "num_attention_heads": 16, "num_hidden_layers": 23,
    }
    (tmp_path / "config.json").write_text(json.dumps(
        {"text_config": _INKLING2_TEXT, "mtp_config": _INKLING2_MTP, "vision_config": vision, "eos_token_id": 200006}
    ))
    prompt = InklingPrompt({t: 256 + i for i, t in enumerate(FRAMING)}, lambda texts: [list(t.encode()) for t in texts])
    vocab = {"<|content_image|>": 200005, "<|unused_200054|>": 200054}
    tokenizer = types.SimpleNamespace(eos_token_id=200006, convert_tokens_to_ids=vocab.get)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(InklingPrompt, "from_tokenizer", lambda *a: prompt)
    return _constructed(name, model_kwargs, model_path_hf=str(tmp_path))


def _ripple(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.ripple.config import RippleConfig
    from mstar.model.ripple.ripple_model import RippleModel
    config = RippleConfig(
        vocab_size=100352, hidden_size=5120, intermediate_size=40960, num_hidden_layers=80,
        num_attention_heads=80, num_key_value_heads=8, head_dim=128,
        layer_types=(("sliding_attention",) * 4 + ("full_attention",)) * 16,
        sliding_window=1024, max_position_embeddings=2097152, rope_theta=10000.0, rms_norm_eps=1e-6,
        embed_scale=71.55, ffn_clamp_threshold=20.0, stop_token_ids=(100265, 100257),
    )
    return _bare(RippleModel, config=config)


def _qwen3_omni(name, model_kwargs, tmp_path, monkeypatch):
    # The talker imports flashinfer at module level; none of it runs here.
    if importlib.util.find_spec("flashinfer") is None:
        monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
        _STUBBED_IMPORTS.append(set(sys.modules))
    from mstar.model.qwen3_omni.config import Qwen3OmniModelConfig
    from mstar.model.qwen3_omni.qwen3_omni_model import Qwen3OmniModel
    return _bare(Qwen3OmniModel, config=Qwen3OmniModelConfig())


_QWEN3_TTS_VARIANTS = {
    "qwen3_tts": ("custom_voice", "0b6"),
    "qwen3_tts_1p7b": ("custom_voice", "1b7"),
    "qwen3_tts_voicedesign": ("voice_design", "1b7"),
    "qwen3_tts_base": ("base", "1b7"),
}


def _qwen3_tts(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.qwen3_tts.config import Qwen3TTSModelConfig
    from mstar.model.qwen3_tts.qwen3_tts_model import Qwen3TTSModel, codec_dtype
    kind, size = _QWEN3_TTS_VARIANTS[name]
    return _bare(
        Qwen3TTSModel, config=Qwen3TTSModelConfig(tts_model_type=kind, tts_model_size=size),
        # the declaration sizes the codec state pool in this dtype
        codec_dtype=codec_dtype(model_kwargs.get("codec_dtype", "float32")),
    )


def _qwen3_asr(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.multimodal_decoder import MediaIntake
    from mstar.model.qwen3_asr.config import Qwen3ASRModelConfig
    from mstar.model.qwen3_asr.qwen3_asr_model import Qwen3ASRModel, audio_encoder
    config = Qwen3ASRModelConfig()
    pad = config.audio_token_id
    return _bare(Qwen3ASRModel, config=config, media=(MediaIntake("audio", audio_encoder(), pad, None),))


def _tlp(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.tlp.config import TLPConfig
    from mstar.model.tlp.tlp_model import TLPModel

    config = TLPConfig(
        layers_block_type=(
            ("linear_attention",) * 21 + ("full_attention",) * 4 + ("mlp",) * 17
        ),
    )
    return _bare(
        TLPModel,
        config=config,
        enable_encoder=bool(model_kwargs.get("enable_encoder", True)),
        max_batch_size=int(model_kwargs.get("max_batch_size", 128)),
        model_path_hf="local-stub",
        cache_dir=None,
        revision=None,
        local_dir="/nonexistent",
    )


def _voxcpm2(name, model_kwargs, tmp_path, monkeypatch):
    # __init__ reads only config.json and the tokenizer; the config defaults are the published geometry
    import transformers

    from mstar.model.voxcpm2 import voxcpm2_model
    from mstar.model.voxcpm2.config import VoxCPM2Config
    monkeypatch.setattr(voxcpm2_model, "_resolve_metadata", lambda repo_id, cache_dir: str(tmp_path))
    monkeypatch.setattr(VoxCPM2Config, "from_pretrained", classmethod(lambda cls, path: cls()))
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained",
                        classmethod(lambda cls, path: types.SimpleNamespace(get_vocab=dict)))
    return _constructed(name, model_kwargs)


def _whisper(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.whisper.whisper_model import WhisperModel, WhisperModelConfig
    return _bare(WhisperModel, config=WhisperModelConfig(), sampling_defaults={})


def _canary(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.canary.canary_model import CanaryModel
    from mstar.model.canary.config import CanaryModelConfig
    from mstar.model.components.fastconformer import FastConformerConfig
    config = CanaryModelConfig(encoder=FastConformerConfig())
    return _bare(CanaryModel, config=config)


def _canary_qwen(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.canary_qwen.canary_qwen_model import CanaryQwenModel
    from mstar.model.canary_qwen.config import CanaryQwenModelConfig
    from mstar.model.components.fastconformer import FastConformerConfig
    from mstar.model.components.qwen3_lm import Qwen3LMConfig
    return _bare(CanaryQwenModel, config=CanaryQwenModelConfig(
        encoder=FastConformerConfig(), llm=Qwen3LMConfig(), llm_repo="Qwen/Qwen3-1.7B",
    ))


def _parakeet(name, model_kwargs, tmp_path, monkeypatch):
    from mstar.model.components.fastconformer import FastConformerConfig
    from mstar.model.components.transducer import TransducerConfig
    from mstar.model.parakeet.config import ParakeetModelConfig
    from mstar.model.parakeet.parakeet_model import ParakeetModel
    # Nemotron ASR conditions the transducer on a language prompt
    transducer = TransducerConfig(num_prompts=128 if name == "nemotron_asr" else 0)
    return _bare(ParakeetModel, config=ParakeetModelConfig(name, FastConformerConfig(), transducer))


# config.json of each repo a shipped Qwen3-8B config names, the keys that matter
_QWEN3_REPOS = {
    "Qwen/Qwen3-8B": {
        "model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288, "vocab_size": 151936,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000, "max_position_embeddings": 40960,
        "tie_word_embeddings": False, "eos_token_id": 151645, "torch_dtype": "bfloat16",
    },
    "deepseek-ai/dspark_qwen3_8b_block7": {
        "model_type": "qwen3", "block_size": 7, "markov_rank": 256, "mask_token_id": 151669,
        "target_layer_ids": [1, 9, 17, 25, 33], "hidden_size": 4096, "num_hidden_layers": 5,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288,
        "vocab_size": 151936, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "max_position_embeddings": 40960, "tie_word_embeddings": False, "dtype": "bfloat16",
        "markov_head_type": "vanilla", "enable_confidence_head": True,
    },
    "RedHatAI/Qwen3-8B-speculator.eagle3": {
        "architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3", "draft_vocab_size": 32000,
        "norm_before_residual": True, "target_hidden_size": None, "torch_dtype": "bfloat16",
        "speculators_config": {"algorithm": "eagle3", "proposal_methods": [
            {"proposal_type": "greedy", "speculative_tokens": 3, "accept_tolerance": 0.0, "verifier_accept_k": 1},
        ]},
        "transformer_layer_config": {
            "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 1, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288, "vocab_size": 151936,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000, "rope_scaling": None, "max_position_embeddings": 40960,
            "attention_bias": False, "mlp_bias": False, "hidden_act": "silu",
        },
    },
}


def _qwen3(name, model_kwargs, tmp_path, monkeypatch):
    # through the model's own __init__ with the config's model_kwargs, as serving builds it
    # (entrypoint), from a config-only snapshot of each repo it names: no Hub on CI
    import huggingface_hub

    def snapshot(repo_id, cache_dir=None, allow_patterns=None, **kwargs):
        path = tmp_path / repo_id.replace("/", "--")
        path.mkdir(exist_ok=True)
        (path / "config.json").write_text(json.dumps(_QWEN3_REPOS[repo_id]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    return _constructed(name, model_kwargs)


def _default(name, model_kwargs, tmp_path, monkeypatch):
    return _constructed(name, model_kwargs)


_FACTORIES = {
    "BagelModel": _bagel,
    "CanaryModel": _canary,
    "CanaryQwenModel": _canary_qwen,
    "ChatterboxModel": _chatterbox,
    "CommandAPlusModel": _command_a_plus,
    "Cosmos3Model": _cosmos3,
    "FishS2ProModel": _fish_s2_pro,
    "CosyVoice3Model": _cosyvoice3,
    "DeepseekOCRModel": _deepseek_ocr,
    "Flux2KleinModel": _flux2,
    "ZImageModel": _z_image,
    "HiggsAudioModel": _higgs,
    "KokoroModel": _kokoro,
    "MiniCPMOModel": _minicpm_o,
    "LTX25Model": _ltx2_5,
    "H3Model": _minimax_h3,
    "MuseGlimmerModel": _muse_glimmer,
    "Inkling2Model": _inkling2,
    "RippleModel": _ripple,
    "OrpheusModel": _orpheus,
    "ParakeetModel": _parakeet,
    "Phi4MMModel": _phi4mm,
    "Qwen3Model": _qwen3,
    "Qwen3_5DenseModel": _qwen3_5,
    "Qwen3OmniModel": _qwen3_omni,
    "Qwen3TTSModel": _qwen3_tts,
    "Qwen3ASRModel": _qwen3_asr,
    "TLPModel": _tlp,
    "VoxCPM2Model": _voxcpm2,
    "WhisperModel": _whisper,
    # constructed directly: NemotronDuplexModel, OmniVoiceModel, Pi05Model,
    # VJepa2Model, VJepa2ACModel, Wan22Model, WaypointModel
}

_STUBBED_IMPORTS: list[set[str]] = []

SHIPPED_CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


@pytest.fixture
def _drop_stubbed_imports():
    """Modules imported against the flashinfer stub must not outlive it."""
    yield
    while _STUBBED_IMPORTS:
        before = _STUBBED_IMPORTS.pop()
        for mod in set(sys.modules) - before:
            if mod.startswith("mstar.model.qwen3_omni"):
                del sys.modules[mod]


def test_qwen3_5s_prefix_caches_open_beside_its_sequence_shard(tmp_path, monkeypatch):
    """Its recurrent layers depend on the LLM's sequence shard, which plans from the step a prefix
    hit trimmed and holds nothing to restore: at one rank the KV cache and the recurrent pool's
    snapshots open as without it (the shipped configs' startup validation, above, refuses
    otherwise)."""
    from mstar.engine.resources.kv.config import opening_prefix_caches
    from mstar.engine.resources.spec import apply_yaml_overrides, resolve_spec_dependencies
    from mstar.engine.state.adapters import StateSetup
    from mstar.model.base import enabled_resources
    from mstar.model.qwen3_5.config import GDN_STATE, KV_CACHE, LINEAR_ATTN, LLM_SHARD

    specs = enabled_resources(_qwen3_5("qwen3_5_9b", {}, tmp_path, monkeypatch), {}, StateSetup())
    # FlashInfer's GDN kernels keep the state checkpoints these caches open over. AITER's (AUTO on
    # a ROCm torch build) refuse them, so the node's caches stay shut there
    apply_yaml_overrides(specs, {"resources": {
        GDN_STATE: {"prefix_slots": 8}, LINEAR_ATTN: {"backend": "flashinfer"},
    }})
    assert LLM_SHARD in resolve_spec_dependencies(specs)[LINEAR_ATTN].depends_on()
    assert {KV_CACHE, GDN_STATE} <= opening_prefix_caches(specs, {"LLM": 1}, checkpoint_named=True)


def _shipped_model(config_path: Path, tmp_path, monkeypatch):
    """The parsed config at ``config_path`` and the model it serves, built as `_FACTORIES` builds it."""
    config = yaml.safe_load(config_path.read_text())
    name = config["model"]
    if name not in MODEL_REGISTRY:
        pytest.skip(f"model {name!r} is not in MODEL_REGISTRY")
    factory = _FACTORIES.get(MODEL_REGISTRY[name][1], _default)
    try:
        return config, factory(name, config.get("model_kwargs") or {}, tmp_path, monkeypatch)
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        # A model that downloads a small file when built (Omnilingual ASR's tokenizer, from Meta's
        # CDN) can't be checked while that host is down or its certificate has lapsed; that is the
        # host's outage, not this config's.
        pytest.skip(f"model {name!r} could not download what it is built from: {e}")


@pytest.mark.parametrize("config_path", SHIPPED_CONFIGS, ids=lambda p: p.name)
def test_shipped_config_passes_startup_validation(config_path, tmp_path, monkeypatch, _drop_stubbed_imports):
    _, model = _shipped_model(config_path, tmp_path, monkeypatch)
    conductor = _start_conductor(model, str(config_path), tmp_path, monkeypatch)
    assert conductor.worker_graphs
    # the workers the API server places from the config are the ones the walks run on
    assert conductor._sorted_ranks == sorted({rank for wg in conductor.worker_graphs.values() for rank in wg.ranks})
    # each instance-local state's walks run on one instance (SPLITTABLE_VALUE_CONFIGS checks the rule refuses a split)
    assert instance_state_placement_problems(model, list(conductor.worker_graphs.values())) == []


# Shipped configs whose KV pools hold fewer than max_concurrent_requests requests at full length, on purpose, each
# with why. Startup passes them since each request reserves its footprint at admission and the rest wait there.
# (The GLM long-context override's are in test_glm_configs.py.)
OVERSUBSCRIBED: dict[str, str] = {}


def test_oversubscribed_names_shipped_configs():
    """An entry outlives its config only by mistake, which no other test would see."""
    assert set(OVERSUBSCRIBED) <= {path.name for path in SHIPPED_CONFIGS}


@pytest.mark.parametrize("config_path", SHIPPED_CONFIGS, ids=lambda p: p.name)
def test_shipped_config_holds_its_cap_at_full_length(config_path, tmp_path, monkeypatch, caplog, _drop_stubbed_imports):
    """Startup passes a pool that holds one request at full length where admission reserves each request's footprint,
    so a pool shrunk by accident would still start, with requests waiting at admission. Every shipped config's pools
    hold its cap at full length, then, unless `OVERSUBSCRIBED` names it with why."""
    config, model = _shipped_model(config_path, tmp_path, monkeypatch)
    caplog.set_level(logging.INFO)
    model.validate_config_yaml(config, str(config_path))
    waits = [record.getMessage() for record in caplog.records if "wait there for pages" in record.getMessage()]
    if config_path.name in OVERSUBSCRIBED:
        assert waits, f"{config_path.name} holds its cap at full length; take it out of OVERSUBSCRIBED"
    else:
        assert not waits, f"{waits[0] if waits else ''}; size the pool for the cap, or add the config to OVERSUBSCRIBED"


CAPPED_CONFIGS = [path for path in SHIPPED_CONFIGS if yaml.safe_load(path.read_text()).get("max_concurrent_requests")]


@pytest.mark.parametrize("config_path", CAPPED_CONFIGS, ids=lambda p: p.name)
def test_shipped_slot_pools_hold_the_cap_and_no_more(config_path, tmp_path, monkeypatch, _drop_stubbed_imports):
    """A pool with fewer slots than the cap makes admitted requests wait, and one with more leaves memory unused."""
    from mstar.engine.resources.kv.bounded.config import BoundedKVSpec
    from mstar.engine.resources.kv.config import KVSpec, RingKVConfig
    from mstar.engine.resources.recurrent.config import RecurrentStateSpec
    from mstar.model.base import serving_resources

    config, model = _shipped_model(config_path, tmp_path, monkeypatch)
    holds = {}
    for spec in serving_resources(model, config):
        if isinstance(spec, RecurrentStateSpec):
            holds[spec.resource_key] = spec.config.usable_slots / len(spec.config.labels)
        elif isinstance(spec, BoundedKVSpec):
            holds[spec.resource_key] = spec.config.max_slots
        elif isinstance(spec, KVSpec) and isinstance(spec.config, RingKVConfig):
            holds[spec.resource_key] = spec.config.num_sessions
    assert holds == dict.fromkeys(holds, config["max_concurrent_requests"])


_INKLING2_CONFIGS = [p.name for p in SHIPPED_CONFIGS if p.name.startswith("inkling2_mini")]


@pytest.mark.parametrize("config_name", _INKLING2_CONFIGS)
def test_inkling2_window_groups_hold_a_prompt_chunk_past_the_window(config_name, tmp_path, monkeypatch,
                                                                     _drop_stubbed_imports):
    """Inkling 2's sliding visits keep ~1,100 tokens of a 1M-token prompt that fills in chunks: its pools count one
    chunk past each window (`PagedKVConfig.max_chunk_tokens`), so the shipped pools hold one such prompt, where counting
    the whole prompt in every window group would refuse it."""
    from mstar.model.base import declared_resources
    from mstar.model.inkling2.submodules import LLMSubmodule

    config, model = _shipped_model(ROOT / "configs" / config_name, tmp_path, monkeypatch)
    pools = {spec.resource_key: spec.config for spec in declared_resources(model, config)
             if spec.resource_key in ("kv_cache", "draft_kv")}
    assert set(pools) == ({"kv_cache", "draft_kv"} if model._k else {"kv_cache"})
    walks = {LLMSubmodule.PREFILL_WALK}
    if config.get("model_kwargs", {}).get("vision"):
        walks.add("prefill_vision")
    for key, pool in pools.items():
        assert pool.max_chunk_tokens == dict.fromkeys(walks, LLMSubmodule.MAX_BATCH_TOKENS), key


@pytest.mark.parametrize("config_name", _INKLING2_CONFIGS)
def test_inkling2_shipped_configs_open_the_prefix_cache(config_name, tmp_path, monkeypatch, _drop_stubbed_imports):
    """Each Inkling 2 deployment serves a shared text prefix from the cache: its KV pools and the SCONV snapshots
    open, and nothing on the node refuses a hit. Without ``sconv.prefix_slots`` the pool keeps no snapshots and every
    cache on the node stays shut, with no error."""
    from mstar.engine.resources.kv.config import opening_prefix_caches
    from mstar.model.base import declared_resources
    from mstar.validation.resources import _unskippable_resources

    config, model = _shipped_model(ROOT / "configs" / config_name, tmp_path, monkeypatch)
    specs = declared_resources(model, config)
    opened = opening_prefix_caches(specs, {"LLM": 1}, checkpoint_named=True)
    assert opened >= ({"kv_cache", "draft_kv", "sconv"} if model._k else {"kv_cache", "sconv"}), sorted(opened)
    assert not list(_unskippable_resources(specs, model))
    # its snapshots sit where the drafter's pages end too, as a hit skips its tokens there
    sconv = next(spec for spec in specs if spec.resource_key == "sconv")
    assert sconv.config.kv_peers == (("draft_kv",) if model._k else ())


@pytest.mark.parametrize("mode,scratch", [("auto", 15), ("synchronous", 7)])
@pytest.mark.parametrize("spare,budget", [(0, 2), (-1, 2), (0, 1), (-1, 1), (0, 4)])
def test_inkling2_dspark_full_context(mode, scratch, spare, budget, tmp_path, monkeypatch, _drop_stubbed_imports):
    """A drafting request leaves its verify scratch inside the context, 7 tokens, or 15 where a second block may be in
    flight, and one token more is refused. Both pools hold the reply and those writes."""
    from mstar.engine.resources.kv.config import KVReqConfig
    from mstar.engine.state.adapters import kv_layouts
    from mstar.model.base import serving_resources, state_layouts

    config, model = _shipped_model(ROOT / "configs" / "inkling2_mini_dspark.yaml", tmp_path, monkeypatch)
    model.asynchronous = mode == "auto"
    limit = config["max_seq_len"]
    # The first token comes from prefill, and a reply of one runs no verify step.
    room = spare + (budget - 1 + scratch if budget > 1 else 1)
    prompt = limit - room
    specs = {s.resource_key: s for s in serving_resources(model, config)}
    layouts = kv_layouts(model.declare_state(), *state_layouts(model.kv_layout({}, prompt)))
    caps = model.get_loop_caps(max_output_tokens=budget)
    for key in ("kv_cache", "draft_kv"):
        spec = specs[key]
        request = KVReqConfig()
        request.apply_conductor_config(kv_layout={"main": layouts[key]["main"].row()}, loop_caps=caps)
        if spare < 0:
            with pytest.raises(ValueError, match=f"past the model's context of {limit}"):
                request.validate(spec)
            continue
        request.validate(spec)
        page = spec.config.tokens_per_page
        assert spec.config.block_table_width(page) * page >= limit
        if budget > 1:
            end = prompt + (2 if model.asynchronous else 1) * (model._k + 1)
            assert request.kv_layout["main"].pages(caps, page) * page >= end
        # Leave no room for the sink page beside the request's footprint.
        spec.config.max_num_pages = spec.config.pages_of(request.pages(spec.nodes, caps, spec.config))
        with pytest.raises(ValueError, match="pages"):
            request.validate(spec)


@pytest.mark.parametrize("draft_kv", [{"prefix_cache": False}, {"cpu_offload_pages": 64}], ids=["off", "host_tier"])
def test_inkling2_dspark_opens_no_cache_where_its_drafter_keeps_none(draft_kv, tmp_path, monkeypatch,
                                                                    _drop_stubbed_imports):
    """A hit skips its tokens for every pool the walk writes. Where the drafter's KV keeps no cache, turned off or off
    for its window beside a host tier, the target's would leave the drafter a resend's suffix alone: no cache on the
    node opens."""
    from mstar.engine.resources.kv.config import opening_prefix_caches
    from mstar.model.base import declared_resources

    config, model = _shipped_model(ROOT / "configs" / "inkling2_mini_dspark.yaml", tmp_path, monkeypatch)
    config.setdefault("resources", {}).setdefault("draft_kv", {}).update(draft_kv)
    specs = declared_resources(model, config)
    assert not opening_prefix_caches(specs, {"LLM": 1}, checkpoint_named=True)


# shipped configs whose model keeps a Value on a node with more than one walk: recurrent state and EAGLE-3 draft seed
SPLITTABLE_VALUE_CONFIGS = ["qwen3_5_9b.yaml", "qwen3_8b_eagle3.yaml"]


def _split_a_values_walks(model, config: dict) -> tuple[dict, str]:
    """``config`` with the walks of a node that keeps a Value split over two instances, as a prefill/decode
    deployment places them: the node's first walk where it ran, its others on as many ranks past the deployment's.
    Returns the config and that Value's name."""
    from mstar.engine.state.contract import Array, is_value

    walks = model.get_graph_walk_graphs()
    groups = config["node_groups"]
    for array in model.declare_state():
        if not (isinstance(array, Array) and is_value(array)):
            continue
        for node in sorted(array.nodes):
            ran = sorted(walk for walk, graph in walks.items() if node in graph.get_nodes())
            placed = [i for i, group in enumerate(groups) if node in group["node_names"]]
            if len(ran) > 1 and len(placed) == 1:
                [i] = placed
                entry = groups[i]
                past = 1 + max(rank for group in groups for rank in group["ranks"])
                rest = [name for name in entry["node_names"] if name != node]
                split = [
                    *([{**entry, "node_names": rest}] if rest else []),
                    {**entry, "node_names": [node], "graph_walks": ran[:1]},
                    {**entry, "node_names": [node], "graph_walks": ran[1:],
                     "ranks": [past + j for j in range(len(entry["ranks"]))]},
                ]
                return {**config, "node_groups": [*groups[:i], *split, *groups[i + 1:]]}, array.name
    raise AssertionError("no Value's node runs in more than one walk of one node_groups entry")


@pytest.mark.parametrize("name", SPLITTABLE_VALUE_CONFIGS)
def test_a_deployment_that_runs_a_values_walks_on_two_instances_is_refused(
    name, tmp_path, monkeypatch, _drop_stubbed_imports,
):
    config, model = _shipped_model(ROOT / "configs" / name, tmp_path, monkeypatch)
    split, value = _split_a_values_walks(model, config)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(split, sort_keys=False))
    with pytest.raises(DeploymentError) as refused:
        validate_deployment(model, split, str(path))
    matching = [p for p in refused.value.problems if value in p and "cannot split across instances" in p]
    assert len(matching) == 1, refused.value.problems
