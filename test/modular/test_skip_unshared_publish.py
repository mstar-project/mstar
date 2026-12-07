"""Publication is skipped for a request whose every node declaring a
resource runs on this worker's lockstep instance: only another instance's
``admit_retrieve`` reads published state, so nothing would ever read it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_resource_runner import _Stub

from mstar.distributed.communication import GlobalParallelConfig
from mstar.engine.resources import StepRunner
from mstar.model.base import WorkerGraph
from mstar.testing_utils.worker import make_worker


def _runner():
    kv = _Stub("kv", published="kv-info", final_published="kv-final")
    pos = _Stub("pos", published="pos-info")
    runner = StepRunner(
        {"kv": kv, "pos": pos},
        node_resources={"LLM": ["kv", "pos"], "enc": ["pos"]},
    )
    return runner, kv, pos


def test_a_skipped_key_is_neither_published_nor_snapshotted_for_that_rid():
    runner, kv, pos = _runner()
    runner.skip_publish(1, ["kv"])
    assert runner.publish([1, 2], node_name="LLM") == {
        1: {"pos": "pos-info"}, 2: {"kv": "kv-info", "pos": "pos-info"},
    }
    assert "publish:1" not in kv.calls and "publish:2" in kv.calls
    snaps = runner.publish_snapshot([1, 2], node_name="LLM", graph_walk="decode")
    assert {rid: set(s) for rid, s in snaps.items()} == {1: {"pos"}, 2: {"kv", "pos"}}
    assert runner.publish_after_stop([1, 2], node_name="LLM", graph_walk="decode") == {
        1: {}, 2: {"kv": "kv-final"},
    }
    # a batch skipping every publisher never reaches the resources
    runner.skip_publish(1, ["pos"])
    runner.skip_publish(2, ["kv", "pos"])
    kv.calls.clear()
    pos.calls.clear()
    assert runner.publish_snapshot([1, 2], node_name="LLM", graph_walk="decode") == {}
    assert runner.publish([1, 2], node_name="LLM") == {1: {}, 2: {}}
    assert kv.calls == [] and pos.calls == []


def test_a_key_never_published_leaves_every_step():
    runner, kv, _ = _runner()
    runner.never_publish(["kv"])
    assert runner.publisher_nodes == {"pos": frozenset({"LLM", "enc"})}
    assert runner.publish([1, 2], node_name="LLM") == {1: {"pos": "pos-info"}, 2: {"pos": "pos-info"}}
    assert runner.publish_after_stop([1], node_name="LLM", graph_walk="decode") == {1: {}}
    assert set(runner.publish_snapshot([1], node_name="LLM", graph_walk="decode")[1]) == {"pos"}
    assert not any(c.startswith("publish") for c in kv.calls)


def test_a_publisher_counts_the_nodes_that_declare_it_on_other_workers():
    """BAGEL's CFG branches declare the main LLM's KV under their own node
    names, on other workers, and read it through ``admit_retrieve``."""
    runner = StepRunner(
        {"kv": _Stub("kv", published="kv-info")}, node_resources={"LLM": ["kv"]},
        declared_by={"kv": {"LLM", "LLM_cfg_text", "LLM_cfg_img"}},
    )
    assert runner.publisher_nodes == {"kv": frozenset({"LLM", "LLM_cfg_text", "LLM_cfg_img"})}


def test_removal_purges_the_handle_so_a_recycled_one_publishes_again():
    runner, _, _ = _runner()
    runner.skip_publish(1, ["kv"])
    runner.remove_request(1)
    assert runner.publish([1], node_name="LLM") == {1: {"kv": "kv-info", "pos": "pos-info"}}


class _Engine:
    def __init__(self, publisher_nodes):
        self.publisher_nodes = publisher_nodes
        self.skipped = {}
        self.never = []

    def skip_publish(self, rid, keys):
        self.skipped[rid] = list(keys)

    def never_publish(self, keys):
        self.never = list(keys)


def _worker(worker_id, wg_nodes, publisher_nodes, placements=None):
    """``placements``: worker graph id -> (its ranks, its TP size), for the
    deployment's parallel groups; without it the worker has none."""
    engine = _Engine(publisher_nodes)
    deployment = {}
    if placements is not None:
        graphs = {
            wg_id: WorkerGraph(
                section=SimpleNamespace(get_nodes=lambda wg_id=wg_id: dict.fromkeys(wg_nodes[wg_id])),
                graph_walks=set(), ranks=ranks, tp_size=tp_size,
            )
            for wg_id, (ranks, tp_size) in placements.items()
        }
        workers = [f"worker_{rank}" for rank in sorted({r for ranks, _ in placements.values() for r in ranks})]
        deployment = {
            "parallel_groups": GlobalParallelConfig(graphs, workers).per_worker_config[worker_id],
            "node_names": frozenset(
                node for wg_id, (ranks, _) in placements.items()
                if worker_id in [f"worker_{rank}" for rank in ranks] for node in wg_nodes[wg_id]
            ),
        }
    worker = make_worker(
        worker_id=worker_id, all_wg_nodes=wg_nodes,
        engine_manager=type("EM", (), {"engine": engine})(), **deployment,
    )
    return worker, engine


PUBLISHERS = {"kv": frozenset({"LLM"}), "vision_kv": frozenset({"vision_encoder"})}
# prefill and decode walks each have a worker graph holding the LLM
WG_NODES = {0: {"LLM", "vision_encoder"}, 1: {"LLM"}, 2: {"vision_encoder"}}


ME, PEER = ["worker_0"], ["worker_1"]
TP = ["worker_0", "worker_1"]


@pytest.mark.parametrize("worker_id, wg_to_workers, skipped", [
    ("worker_0", {0: ME, 1: ME, 2: ME}, ["kv", "vision_kv"]),
    # the decode walk's LLM runs elsewhere (e.g. disaggregated decode)
    ("worker_0", {0: ME, 1: PEER, 2: ME}, ["vision_kv"]),
    # one TP instance, whatever order its ranks are listed in
    ("worker_1", {0: TP, 1: list(reversed(TP)), 2: TP}, ["kv", "vision_kv"]),
])
def test_a_request_skips_what_only_its_own_instance_declares(worker_id, wg_to_workers, skipped):
    worker, engine = _worker(worker_id, WG_NODES, PUBLISHERS)
    worker.ingest._skip_unshared_publish(7, wg_to_workers)
    assert engine.skipped == {7: skipped}


@pytest.mark.parametrize("worker_id, placements, never", [
    ("worker_0", {0: ([0], 1), 1: ([0], 1), 2: ([0], 1)}, ["kv", "vision_kv"]),
    # the vision encoder also has a replica per rank, apart from the TP pair's: a request may run it on either
    ("worker_1", {0: ([0, 1], 2), 1: ([0, 1], 2), 2: ([0, 1], 1)}, ["kv"]),
    # data-parallel replicas of one unit: a request runs its every walk on one of them
    ("worker_1", {0: ([0, 1], 1), 1: ([0, 1], 1), 2: ([0, 1], 1)}, ["kv", "vision_kv"]),
    ("worker_2", {0: ([0, 1, 2, 3], 2), 1: ([0, 1, 2, 3], 2), 2: ([0, 1, 2, 3], 2)}, ["kv", "vision_kv"]),
    # the decode walk's LLM is placed on another rank
    ("worker_0", {0: ([0], 1), 1: ([1], 1), 2: ([0], 1)}, ["vision_kv"]),
], ids=["one_worker", "encoder_replicas", "dp", "dp_tp2", "pd"])
def test_a_resource_no_other_instance_reads_is_never_published(worker_id, placements, never):
    """A pool the engine builds without a remote transfer
    (``resource_needs_remote_transfer``) is in no step's publish order."""
    worker, engine = _worker(worker_id, WG_NODES, PUBLISHERS, placements)
    worker._never_publish_unshared()
    assert engine.never == never


# BAGEL CFG-parallel: the CFG branches run as their own nodes on other workers
CFG_PUBLISHERS = {"kv": frozenset({"LLM", "LLM_cfg_text", "LLM_cfg_img"})}
CFG_WG_NODES = {0: {"LLM"}, 1: {"LLM_cfg_text"}, 2: {"LLM_cfg_img"}}
CFG_WORKERS = {0: ["worker_0"], 1: ["worker_1"], 2: ["worker_2"]}


def test_a_resource_another_worker_declares_under_another_name_is_published():
    worker, engine = _worker(
        "worker_0", CFG_WG_NODES, CFG_PUBLISHERS, {wg: ([wg], 1) for wg in CFG_WG_NODES},
    )
    worker._never_publish_unshared()
    worker.ingest._skip_unshared_publish(7, CFG_WORKERS)
    assert engine.never == [] and engine.skipped == {}
