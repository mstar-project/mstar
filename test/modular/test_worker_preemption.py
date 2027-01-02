"""On a KV shortage in a pool that decides admission, the worker moves newer requests to the host when the host
takes them whole, drops the others if they can be rebuilt from their kept ids, and holds nothing. Everywhere else it
offloads the least recently active request and holds it for 50 ms, or, when nothing can be offloaded, holds the
request that ran short.
"""

from __future__ import annotations

import logging
import sys
from array import array
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import test_kv_host_index as host
import torch
from test_kv_admission import _RUNNERS, _remove, _runner
from test_kv_preemption import (  # noqa: F401
    PAGE_SIZE,
    _admitted,
    _ctx,
    _drop,
    _offload,
    _pool,
    _preempt,
    _queue,
    _ready,
    _request,
    _returns,
    _running,
    _short,
    _step,
    _stub_transfer,
)
from test_kv_prefix_lease import WALK, _manager
from test_runner_admission import _StubPool

from mstar.engine.engine import Engine, PagedKVCache
from mstar.engine.resources import Residency
from mstar.engine.resources.admission import Admission
from mstar.engine.resources.base import Resource
from mstar.engine.resources.kv.admission import Victims
from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PrefixSpan, StreamLayout
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.step import ASKS, Segment
from mstar.graph.base import GraphEdge, GraphNode, Loop
from mstar.model.base import KVLabel
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ARNodeInputs
from mstar.observability.recorders import EdgeTransfers
from mstar.testing_utils.worker import make_scheduler, make_worker, preempting
from mstar.worker.host_pool import HostPool
from mstar.worker.micro_scheduler import MicroScheduler, ScheduledBatch
from mstar.worker.preemption import Preemption
from mstar.worker.rebuild import KeptIds, LayoutRow, Prefilling, Rebuilds, RowRecord, policies_run_here
from mstar.worker.stream_buffers import StreamBufferManager
from mstar.worker.worker_metrics import PreemptionCounts

NODE = "LLM"
POLICY = RebuildPolicy(walks=frozenset({"prefill"}), ids_input="text_inputs", sample_output="new_token", loop="decode")


def _graphs(node_name: str = NODE) -> dict:
    """The node prefills in ``prefill`` and grows its KV in loop ``decode`` of walk ``decode``."""
    def node():
        return GraphNode(name=node_name, input_names={"text_inputs"}, outputs=[GraphEdge("out", "new_token")])
    return {"prefill": node(), "decode": Loop(section=node(), max_iters=8, outputs=[], name="decode")}


class _Engine(SimpleNamespace):
    """An engine stub the scheduler can collect in a set, as it does real engines. Its nodes verify no drafts, so a
    refused admit has no held correction to apply."""
    __hash__ = object.__hash__

    def apply_held_corrections(self, node_name):
        del node_name
        return frozenset()


def _kept(tokens: int) -> KeptIds:
    """A request's prompt of ``tokens`` ids, recorded in its one prefill step, and one sample."""
    record = RowRecord({"text_inputs": [torch.arange(tokens)]}, {})
    return KeptIds((LayoutRow("prefill", tokens),), [record], array("i", [0]))


def _worker(kv):
    """The real handlers over one pool, with the engine's drop going straight to the pool and its runner."""
    def drop_request(node, rid, tokens):
        freed = kv.drop(rid, tokens)
        _runner(kv).readmit(rid, node)
        return freed

    engine = _Engine(
        drop_refusal=lambda node, rid, tokens: kv.check_drop(rid, tokens), drop_request=drop_request,
        offload_request=lambda node, rid: _offload(kv, rid),
        readmit_request=lambda node, rid: _runner(kv).readmit(rid, node),
        newer_than=lambda rid: _runner(kv).newer_than(rid), older_than=lambda rid: _runner(kv).older_than(rid),
        refusals=lambda: _runner(kv).refusals(),
        paged_kv_caches=lambda: [PagedKVCache("kv", frozenset({NODE}), kv)],
        admit_request=lambda node, rid, info: _runner(kv).admit_request(rid, node, info.graph_walk),
        admit_waiting=lambda published_of: _runner(kv).admit_waiting(published_of),
    )
    w = make_worker(
        worker_id="w",
        rebuilds=Rebuilds({NODE: POLICY}, _graphs(), HostPool(1 << 20, torch.device("cpu"))),
        graph_runtime=SimpleNamespace(push_back_node=lambda node, rids, wgs: None, get_rid_string=str),
        scheduler=SimpleNamespace(
            backlog={}, return_backlogged=lambda rid: None, could_refill=lambda *args: False,
            last_in_line=lambda node, walk, rids: rids[-1], prefilling=lambda node, rid, walk: None,
        ),
        request_state=SimpleNamespace(
            get_partition_for_node=lambda node: "p",
            get_fwd_info=lambda rid, p: SimpleNamespace(
                graph_walk="decode", dynamic_loop_iter_counts={"decode": 0}, resource_publish_info=None,
            ),
        ),
        engine_manager=SimpleNamespace(get_engine=lambda node: engine, engine=engine),
    )
    w._rebuilds._kept[NODE] = {rid: _kept(5 * PAGE_SIZE) for rid in "rv"}
    w.tried, w.failed = [], {}
    w.pipeline._fail_requests = w.failed.update
    w.admission._evict = lambda node, batch_ids, arrivals, last_in_line, affected_resources=None, inside_only=False: (
        w.tried.append(node)
    )
    preempting(w)
    return w


def _held(w) -> list:
    return list(w.admission.held_until)


def _refused(batch, reason, failed_resource="kv"):
    """The step of ``batch``'s rows that ``reason`` refused, with every row prepared."""
    return SimpleNamespace(
        node_name=batch.node_name, admit_error=reason, failed_resource=failed_resource,
        request_ids=list(batch.request_to_worker_graph), cached_rids=set(), no_forward_rids=set(),
        step_context=SimpleNamespace(graph_walk=batch.graph_walk),
    )


def _preempting(case: str = "deciding kv pool", in_flight: tuple[str, ...] = ()):
    """Call `_handle_admit_failure` once r runs short beside newer v, both 5 pages on the 10-page pool."""
    kv = _pool()
    _running(kv, "r", 5, arrival=None if case == "no arrival" else 1)
    _running(kv, "v", 5, arrival=2)
    kv.admission.decides = case != "a pool that doesn't decide"
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    w.pipeline.in_flight_rids.update(in_flight)
    if case == "a node that keeps no ids":
        w._rebuilds = Rebuilds({}, {})
        preempting(w)
    elif case == "a node where no request keeps ids":
        w._rebuilds._kept[NODE] = {}
    elif case == "nothing to drop":
        w.engine_manager.get_engine(NODE).drop_refusal = lambda node, rid, tokens: "refused"
    rows = dict.fromkeys(("r", *in_flight), 0)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph=rows)
    resource = "recurrent" if case == "another resource" else "kv"
    w.pipeline._handle_admit_failure(batch, _refused(batch, reason, resource))
    return kv, w


@pytest.mark.parametrize("case", [
    "deciding kv pool", "another resource", "a pool that doesn't decide", "no arrival", "a node that keeps no ids",
    "a node where no request keeps ids",
])
def test_only_a_deciding_kv_pool_preempts(case):
    kv, w = _preempting(case)

    if case == "deciding kv pool":
        assert not w.tried, "a pool that decides chose its victim by recency"
        assert kv.residency("v") is Residency.DROPPED and not _held(w), "r's shortage didn't drop v"
        assert _step(kv, "r", 1).ok, "r didn't get the page v's drop freed"
        assert w.preemption.counts[NODE] == PreemptionCounts(victims=1, drops=1), "the drop went uncounted"
    elif case == "a node where no request keeps ids":
        # the node's policy decides how it preempts, whichever requests keep ids now
        assert not w.tried and not _held(w) and _returns(kv) == ["r"] and kv.residency("v") is Residency.RESIDENT, (
            "a node that rebuilds requests switched to the offload and the hold while none kept ids"
        )
    else:
        resident = kv.residency("v") is Residency.RESIDENT
        assert w.tried and _held(w) == ["r"] and resident, f"{case} lost the offload and the hold"


@pytest.mark.parametrize("my_walks, rebuilds", [
    pytest.param({(NODE, "prefill"), (NODE, "decode")}, True, id="a node whose walks all run here"),
    pytest.param({(NODE, "decode")}, False, id="a node whose prefill walk runs on another worker"),
])
def test_a_policy_runs_here_only_where_the_worker_runs_its_prefill_and_loop_walks(my_walks, rebuilds):
    assert bool(policies_run_here({NODE: POLICY}, _graphs(), my_walks, ())) == rebuilds


def test_a_victim_the_host_takes_whole_goes_there_and_its_pages_to_the_request_that_ran_short():
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert kv.residency("v") is Residency.ON_HOST and not _held(w), "v wasn't moved to the host"
    assert not kv.can_reload("v"), "v could reload into the page r ran short of"
    assert _step(kv, "r", 1).ok


def test_a_victim_the_host_takes_keeps_its_log_for_a_later_drop():
    """A request moved to the host comes back preemptible, so a later drop rebuilds it from its log."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert kv.residency("v") is Residency.ON_HOST
    assert w._rebuilds.kept("v", NODE) is not None, "a drop after its return would find no log to rebuild it from"


@pytest.mark.parametrize("sampled", [False, True], ids=["moved again before it samples", "samples between moves"])
def test_a_request_moved_to_the_host_again_before_it_samples_is_counted(sampled):
    """The count read the samples a request had kept when its rebuild landed, so a request moved to the host and
    sent back before it sampled was never counted, and with drops held back until a rebuilt request writes a token
    the count stayed 0."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    w = _worker(kv)

    def run_short(rid):
        batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={rid: 0})
        while (outcome := _step(kv, rid, PAGE_SIZE)).ok:
            pass
        w.pipeline._handle_admit_failure(batch, _refused(batch, outcome.reason))

    run_short("r")
    assert kv.residency("v") is Residency.ON_HOST
    _remove(kv, "r")
    assert _ready(kv, "v")
    if sampled:
        w._rebuilds._kept[NODE]["v"].sampled.append(1)
    _running(kv, "q", 3, arrival=0)
    run_short("q")

    assert kv.residency("v") is Residency.ON_HOST
    assert w.preemption.counts[NODE].returns_preempted == (not sampled), (
        "a request sent back to the host before it sampled went uncounted, or one that sampled was counted"
    )


def test_a_move_in_a_pool_whose_nodes_keep_no_log_still_lets_the_next_move_again_count():
    """A move in a host-only pool read no samples and reset the request's record, so on a worker with a pool that
    keeps a log beside it, the next move in the logged pool of a request that never sampled went uncounted."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    w = _worker(kv)
    engine = w.engine_manager.engine
    talker = _Engine(offload_request=lambda node, rid: 0)
    w.engine_manager.get_engine = lambda node: talker if node == "TALKER" else engine

    def run_short(rid):
        batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={rid: 0})
        while (outcome := _step(kv, rid, PAGE_SIZE)).ok:
            pass
        w.pipeline._handle_admit_failure(batch, _refused(batch, outcome.reason))

    run_short("r")
    host_only = PagedKVCache("talker", frozenset({"TALKER"}), SimpleNamespace())
    w.preemption._move(host_only, w.preemption.counts["TALKER"], Victims(["v"], [], []), "r")
    _remove(kv, "r")
    assert _ready(kv, "v")
    _running(kv, "q", 3, arrival=0)
    run_short("q")

    assert kv.residency("v") is Residency.ON_HOST
    assert w.preemption.counts[NODE].returns_preempted == 1, (
        "a move in a pool that keeps no log hid the next move of a request that never sampled"
    )


def test_a_pool_where_no_move_can_take_back_lends_nothing():
    """NODE rebuilds nothing and the pool isn't its only one, so the worker moves nothing for it. A guaranteed request
    short of a page it lent then fell to offload-and-hold, and its stream waited for the borrower to finish."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    cross = PagedKVCache("cross", frozenset({NODE}), _pool())
    engine = _Engine(paged_kv_caches=lambda: [PagedKVCache("kv", frozenset({NODE}), kv), cross])
    Preemption(SimpleNamespace(engine=engine), Rebuilds({}, _graphs()), None, None, None, str)
    _running(kv, "g", 1, arrival=0, guaranteed=True)
    _running(kv, "o", 3, arrival=1, decodes=8 * PAGE_SIZE)
    _request(kv, "g2", 1, arrival=2, guaranteed=True)

    assert not _step(kv, "o", 5 * PAGE_SIZE).ok, "o borrowed what g lent, which no move can take back"
    assert not _ready(kv, "g2"), "g2 was admitted against what moving o would free, which no move can"


def test_a_request_no_move_can_take_reserves_its_footprint_though_the_pool_has_host_pages():
    """NODE rebuilds nothing and has another pool, as Whisper's decoder does. r was admitted on its prompt, and ran
    short with no move that could free it."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    cross = PagedKVCache("cross", frozenset({NODE}), _pool())
    engine = _Engine(paged_kv_caches=lambda: [PagedKVCache("kv", frozenset({NODE}), kv), cross])
    Preemption(SimpleNamespace(engine=engine), Rebuilds({}, _graphs()), None, None, None, str)
    _request(kv, "r", 1, arrival=0, rebuildable=False, decodes=4 * PAGE_SIZE)

    assert _ready(kv, "r")

    assert "r" in kv.pool.guaranteed and kv.pool.allotments["r"].pages == 1 + 4


def test_whether_a_pool_moves_requests_cant_change_once_one_is_admitted():
    """g's allotment lends by whether the pool moves requests. Changing that after g was admitted left the count of
    what guaranteed requests lend at the old answer."""
    kv = _pool()
    _running(kv, "g", 1, arrival=0, guaranteed=True)

    with pytest.raises(AssertionError, match="whether the worker moves requests changed after guaranteed"):
        kv.moves = False


def test_a_request_that_can_only_wait_waits_and_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="mstar.worker.admission"):
        kv, w = _preempting("nothing to drop")

    assert _returns(kv) == ["r"] and "r" in kv.pool.allotments and not _held(w)
    assert "r waits for" in caplog.text, "a request that can only wait left no line"


def test_a_wait_for_no_page_is_logged_as_a_wait_to_turn_guaranteed(caplog, monkeypatch):
    """`KVAdmission.preempt` has a request that ran short turning guaranteed wait for 0 pages while borrowers hold the
    room it needs, and tries no move for it. Its line said it waited because no move would cover its shortage."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    monkeypatch.setattr(kv.admission, "preempt", lambda *args: Victims([], [], [], waits=0, queued=True))
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    with caplog.at_level(logging.WARNING, logger="mstar.worker.admission"):
        w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert "r waits to turn guaranteed until borrowers give back the room" in caplog.text
    assert "shortage" not in caplog.text, "the line named a shortage no move was tried for"


@pytest.mark.parametrize("waits", [(0, 3), (3, 0)], ids=["no_page_first", "pages_first"])
def test_a_wait_to_turn_guaranteed_and_a_wait_for_pages_dont_hide_each_other(caplog, monkeypatch, waits):
    """The two lines are throttled apart: whichever is logged first, the other right after it on the same node and
    walk is still logged."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    w.engine_manager.get_engine(NODE).readmit_request = lambda node, rid: None
    answers = iter([Victims([], [], [], waits=n, queued=True) for n in waits])
    monkeypatch.setattr(kv.admission, "preempt", lambda *args: next(answers))
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    with caplog.at_level(logging.WARNING, logger="mstar.worker.admission"):
        for _ in waits:
            assert w.preemption.preempt(_refused(batch, reason))

    assert "r waits to turn guaranteed until borrowers give back the room" in caplog.text, (
        "the wait for pages hid the wait to turn guaranteed"
    )
    assert "r waits for 3 pages past its allotment" in caplog.text, "the wait to turn guaranteed hid the wait for pages"


def test_a_victim_in_the_refused_step_drops_in_the_same_call():
    kv, w = _preempting(in_flight=("r", "v"))

    dropped = kv.residency("v") is Residency.DROPPED
    assert dropped and _step(kv, "r", 1).ok, "v waited for a step that never ran to clear"


def test_a_newer_request_that_wrote_nothing_gives_back_its_allotment_before_an_older_one_drops():
    """Without a host pool, a newer request admitted but not yet prefilled holds an allotment and no pages. It
    keeps no ids, so it can't be dropped, and the older decode dropped itself for a page the newer one could give
    back by asking again."""
    kv = _pool(growth_room=False)
    _running(kv, "r", 5, arrival=1)
    _request(kv, "n", 5, arrival=2)
    assert _ready(kv, "n") and kv.pool.allotments["n"].remaining == 5
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert kv.residency("r") is Residency.RESIDENT and "n" not in kv.pool.allotments, (
        "the older decode dropped itself while a newer request that hadn't prefilled kept its allotment")


def test_an_older_decode_short_by_a_page_drops_the_newest_request_mid_prefill_not_itself():
    """A newer request between two chunks of its prompt keeps no ids from a sample yet. It was refused as a victim,
    so the older decode dropped itself and paid a rebuild of its whole history, where the newer one reruns only
    the chunks it ran."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    w._rebuilds._kept[NODE]["v"].sampled = array("i")
    w.scheduler.prefilling = lambda node, rid, walk: Prefilling("prefill", 5 * PAGE_SIZE, 8 * PAGE_SIZE) if (
        rid == "v") else None
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert kv.residency("v") is Residency.DROPPED and kv.residency("r") is Residency.RESIDENT, (
        "the older decode dropped itself while the newest request kept its pages")
    assert _step(kv, "r", 1).ok


@pytest.mark.parametrize("why", ["kept ids", "mid-prefill"])
def test_a_victim_whose_rebuild_wouldnt_write_what_its_kv_holds_isnt_chosen(why):
    """v's KV holds 5 pages, but its kept ids, or the chunks its prompt ran, rebuild a token less. Chosen anyway,
    v either fails its drop in the move or comes back one token short."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    if why == "kept ids":
        w._rebuilds._kept[NODE]["v"] = _kept(5 * PAGE_SIZE - 1)
    else:
        del w._rebuilds._kept[NODE]["v"]
        w.scheduler.prefilling = lambda node, rid, walk: Prefilling("prefill", 5 * PAGE_SIZE - 1, 8 * PAGE_SIZE) if (
            rid == "v") else None
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert kv.residency("v") is Residency.RESIDENT, "v was chosen though its rebuild doesn't write what its KV holds"
    assert kv.residency("r") is Residency.RESIDENT and _returns(kv) == ["r"], "r didn't wait for room beside v"


def test_an_older_request_that_asks_after_a_newer_one_parks_moves_it():
    """z ran short with nothing newer to move and, the host too full to take it, waits holding its pages. p, older,
    asks only afterwards, as a request held in an encoder does, and doesn't fit. z runs no step that could run short
    again, so nothing moved it and both waited for good."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(8)
    _running(kv, "x", 3, arrival=0)
    assert kv.offload("x") == 3
    _running(kv, "o", 4, arrival=1)
    _running(kv, "z", 6, arrival=3)
    assert _preempt(kv, "z", _short(kv, "z"), droppable=lambda rid: False).waits
    _runner(kv).readmit("z", NODE)
    _request(kv, "p", 5, arrival=2)
    assert not _ready(kv, "p") and not _admitted(kv, "z")
    _remove(kv, "x")
    w = _worker(kv)

    w.preemption.make_room()

    assert kv.is_offloaded("z") and _ready(kv, "p"), "z, newer and waiting, kept the pages p needs"


def test_an_older_guaranteed_request_that_asks_after_a_newer_one_parks_takes_back_its_pages():
    """z ran short with nothing newer to move and, the host too full to take it, waits holding its pages. p, older
    and guaranteed, asks only afterwards, as a request held in an encoder does. It is admitted against what moving
    z frees, and its first grant moves z, so it doesn't wait for z, which runs no step that could run short."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(8)
    _running(kv, "x", 3, arrival=0)
    assert kv.offload("x") == 3
    _running(kv, "o", 4, arrival=1)
    _running(kv, "z", 6, arrival=3)
    assert _preempt(kv, "z", _short(kv, "z"), droppable=lambda rid: False).waits
    _runner(kv).readmit("z", NODE)
    _request(kv, "p", 1, arrival=2, guaranteed=True)
    assert _ready(kv, "p") and not _admitted(kv, "z")
    _remove(kv, "x")
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"p": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, _step(kv, "p", PAGE_SIZE).reason))

    assert kv.is_offloaded("z") and _step(kv, "p", PAGE_SIZE).ok, "z, newer and waiting, kept the pages p needs"


def test_a_request_whose_kept_ids_dont_rebuild_its_kv_waits_rather_than_dropping_itself():
    """v keeps no ids, so only r could move, and r's kept ids rebuild a token less than its KV holds. Dropping
    itself, r would fail its own drop in the move."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    w._rebuilds._kept[NODE] = {"r": _kept(5 * PAGE_SIZE - 1)}
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert kv.residency("r") is Residency.RESIDENT and _returns(kv) == ["r"], (
        "r dropped itself with ids short of its KV"
    )


def test_make_room_helps_the_oldest_refused_request_moves_can_let_in():
    """o, the oldest, waits for 9 pages, which y and p, the newer requests that wait holding pages, can't free
    together. Looking only at the oldest refusal, nothing moved for anyone, though dropping p lets y in."""
    kv = _pool()
    _running(kv, "x", 4, arrival=0)
    _running(kv, "y", 3, arrival=2)
    _running(kv, "p", 3, arrival=3)
    kv._streams["p"]["main"].step_in_flight = True
    assert _preempt(kv, "y", _short(kv, "y"), droppable=lambda rid: False).waits
    kv._streams["p"]["main"].step_in_flight = False
    assert _preempt(kv, "p", _short(kv, "p"), droppable=lambda rid: False).waits
    for rid in ("y", "p"):
        _runner(kv).readmit(rid, NODE)
    _request(kv, "o", 9, arrival=1)
    assert not _ready(kv, "o") and not _admitted(kv, "y")
    w = _worker(kv)
    w._rebuilds._kept[NODE]["p"] = _kept(3 * PAGE_SIZE)

    w.preemption.make_room()

    assert kv.residency("p") is Residency.DROPPED and _admitted(kv, "y"), "y waited behind o, which no move lets in"


def test_make_room_asks_nothing_while_no_request_waits_holding_its_allotment():
    """make_room runs every pass. With no request waiting holding its allotment there is nothing it could move."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _request(kv, "c", 6, arrival=2)
    assert not _ready(kv, "c")
    w = _worker(kv)
    read = []
    w.engine_manager.engine.refusals = lambda: read.append(True) or []
    # a locked section raises
    kv._lock = None

    w.preemption.make_room()

    assert not read, "make_room read the refusals with no request it could move"


def test_make_room_moves_a_request_that_holds_its_allotment_on_the_host():
    """v is admitted back from the host, and before it is reloaded, o, older, asks for more than is left. No request
    waits for a shortage, so make_room returned before it looked, and o waited for v's whole reply. o fits only once
    v's next page isn't left free for it either."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "x", 4, arrival=0)
    _running(kv, "r", 3, arrival=1)
    _running(kv, "v", 3, arrival=3)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).to_host == ["v"]
    _offload(kv, "v")
    _remove(kv, "r")
    w = _worker(kv)
    moves = kv.admission.stalled_moves(lambda rid: False)
    assert _admitted(kv, "v") and kv.is_offloaded("v")
    _request(kv, "o", 5, arrival=2)
    assert not _ready(kv, "o") and not kv.admission._stalled
    assert kv.admission.stalled_moves(lambda rid: False) != moves, "a walk made before v was admitted isn't made again"

    w.preemption.make_room()

    assert "v" not in kv.pool.allotments and _ready(kv, "o"), "o waited behind v, which is newer and holds no page"


def test_make_room_moves_nothing_once_the_oldest_refused_request_fits():
    """x and y wait to return from their drops, and t's removal makes room for x. The walk passed over x, which fit
    and so needed no move, and dropped p for y, which then took the room x fit in."""
    kv = _manager(max_num_pages=21)
    for arrival, (rid, pages) in enumerate((("s", 10), ("t", 3), ("x", 2), ("y", 3), ("p", 2))):
        _running(kv, rid, pages, arrival)
    kv._streams["p"]["main"].step_in_flight = True
    short = _step(kv, "s", 4 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "s", short, droppable=lambda rid: True).to_drop == ["y", "x"]
    kv._streams["p"]["main"].step_in_flight = False
    for rid in ("y", "x"):
        _drop(kv, rid)
    assert _step(kv, "s", 4 * PAGE_SIZE).ok
    assert _preempt(kv, "p", _step(kv, "p", PAGE_SIZE + 1).reason.pages_short, droppable=lambda rid: True).waits
    _runner(kv).readmit("p", NODE)
    assert not _admitted(kv, "x") and not _admitted(kv, "y")
    _remove(kv, "t")
    w = _worker(kv)
    w._rebuilds._kept[NODE]["p"] = _kept(2 * PAGE_SIZE)

    w.preemption.make_room()

    assert kv.residency("p") is Residency.RESIDENT, "p was dropped for y, though x, older, fit"
    assert _admitted(kv, "x") and not _admitted(kv, "y"), "y took the room x fit in"


def test_an_older_return_takes_the_room_make_room_kept_for_a_request_that_waits_for_another_resource():
    """make_room dropped w for b. a, older than b, was dropped after that and waits to return into the pages kept for b.
    b waits at the LoRA pool behind f, and a holds f back at the KV pool. While b held those pages as its allotment,
    nothing ran with pages free."""
    kv = _pool(growth_room=False)
    _RUNNERS[id(kv)] = (kv, StepRunner({"kv": kv, "lora": _StubPool(8)}, node_resources={NODE: ["kv", "lora"]}))
    _running(kv, "x", 1, arrival=0)
    _running(kv, "a", 6, arrival=1)
    _running(kv, "w", 3, arrival=4)
    assert _preempt(kv, "w", _short(kv, "w"), droppable=lambda rid: True).waits
    _runner(kv).readmit("w", NODE)
    _request(kv, "b", 3, arrival=3)
    assert not _admitted(kv, "b")
    w = _worker(kv)
    w._rebuilds._kept[NODE]["w"] = _kept(3 * PAGE_SIZE)
    w.preemption.make_room()
    assert kv.residency("w") is Residency.DROPPED and kv.admission._kept == {"b": 3}
    _drop(kv, "a")
    _remove(kv, "x")
    _remove(kv, "w")
    _request(kv, "f", 1, arrival=2)
    assert _runner(kv).admit_request("f", NODE, WALK).queued

    started = _runner(kv).admit_waiting(lambda rid, node: None)

    assert (NODE, "a") in started and (NODE, "f") in started, "a waited for b's pages, b for f, and f for a"


def test_make_room_walks_again_only_once_a_refusal_or_a_request_it_could_move_changes():
    """o waits to return into pages r holds, and r, waiting for its shortage, can't be dropped until its ids cover its
    KV. Each pass walked every refusal again, about 2 ms with 32 requests waiting. Walking only once a refusal's room
    grew would miss r's ids reaching the host, which grows nothing, and o would wait for good."""
    kv = _pool()
    _running(kv, "x", 2, arrival=0)
    _running(kv, "o", 3, arrival=1)
    _running(kv, "r", 5, arrival=2)
    kv._streams["r"]["main"].step_in_flight = True
    assert _preempt(kv, "x", _short(kv, "x"), droppable=lambda rid: True).to_drop == ["o"]
    kv._streams["r"]["main"].step_in_flight = False
    _drop(kv, "o")
    assert _step(kv, "r", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: True).waits
    _runner(kv).readmit("r", NODE)
    assert not _admitted(kv, "o")
    w = _worker(kv)
    walked, make_room = [], kv.admission.make_room
    kv.admission.make_room = lambda *args: walked.append(args[0].rid) or make_room(*args)
    w.preemption.make_room()
    assert walked == ["o", "r"] and kv.residency("r") is Residency.RESIDENT
    walked.clear()

    w.preemption.make_room()
    assert not walked, "make_room walked the refusals again with nothing changed"
    w._rebuilds._kept[NODE]["r"] = _kept(7 * PAGE_SIZE)
    w.preemption.make_room()

    assert kv.residency("r") is Residency.DROPPED and _admitted(kv, "o"), "o waited after r could be dropped"


def test_make_room_walks_again_once_a_running_request_lets_go_of_a_page_a_waiting_one_shares():
    """o waits to return, and s, waiting for its shortage, shares its prompt's pages with h. Moving s frees too little
    while h holds them. h's removal leaves the room as it was, since s still holds every page h held, but moving s
    now frees them. The walk read only the refusals, the requests it could move and the host's room, none of which
    changed, so o waited until something else did."""
    kv = _pool(growth_room=False)
    shared = list(range(3 * PAGE_SIZE))
    _running(kv, "x", 2, arrival=0)
    _running(kv, "o", 3, arrival=1)
    _request(kv, "h", 3, arrival=2, keyed=shared)
    assert _ready(kv, "h") and _step(kv, "h", 3 * PAGE_SIZE).ok
    _request(kv, "s", 4, arrival=3, keyed=shared + list(range(100, 100 + PAGE_SIZE)))
    assert _ready(kv, "s")
    inputs = ARNodeInputs(input_seq_len=4 * PAGE_SIZE)
    kv.apply_cached_prefix("s", NODE, WALK, inputs, kv.resolve_cached_prefix("s", NODE, WALK, inputs))
    assert _step(kv, "s", PAGE_SIZE).ok
    for rid in ("h", "s"):
        kv._streams[rid]["main"].step_in_flight = True
    short = _step(kv, "x", 2 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "x", short, droppable=lambda rid: True).to_drop == ["o"]
    for rid in ("h", "s"):
        kv._streams[rid]["main"].step_in_flight = False
    _drop(kv, "o")
    assert _step(kv, "x", 2 * PAGE_SIZE).ok
    assert _preempt(kv, "s", _step(kv, "s", 3 * PAGE_SIZE).reason.pages_short, droppable=lambda rid: True).waits
    _runner(kv).readmit("s", NODE)
    assert not _admitted(kv, "o")
    w = _worker(kv)
    w._rebuilds._kept[NODE]["s"] = _kept(4 * PAGE_SIZE)
    w.preemption.make_room()
    assert kv.residency("s") is Residency.RESIDENT and not _admitted(kv, "o")
    room = kv.pool.room()

    _remove(kv, "h")
    assert kv.pool.room() == room
    w.preemption.make_room()

    assert kv.residency("s") is Residency.DROPPED, "o waited though moving s would now let it in"


def test_make_room_walks_again_once_a_refused_request_has_more_room_than_the_last_walk_found():
    """o was refused with 4 pages free. z and p took 3 of those, and dropping p then freed too little for o. Once z is
    done, dropping p lets o in, but with 4 pages free again, no more than when o was refused. Nothing the walk compared
    had changed, so o and p waited for good."""
    kv = _pool(growth_room=False)
    _running(kv, "x", 2, arrival=0)
    _running(kv, "z", 1, arrival=2)
    _running(kv, "p", 3, arrival=3, decodes=8 * PAGE_SIZE)
    _request(kv, "o", 7, arrival=1)
    assert not _ready(kv, "o")
    assert _step(kv, "z", 2 * PAGE_SIZE).ok and _step(kv, "p", PAGE_SIZE).ok
    short = _step(kv, "p", 5 * PAGE_SIZE).reason.pages_short
    assert _preempt(kv, "p", short, droppable=lambda rid: False).waits
    _runner(kv).readmit("p", NODE)
    w = _worker(kv)
    w._rebuilds._kept[NODE]["p"] = _kept(4 * PAGE_SIZE)
    assert not _admitted(kv, "o")
    refusals = _runner(kv).refusals()
    w.preemption.make_room()
    assert kv.residency("p") is Residency.RESIDENT

    _remove(kv, "z")
    assert not _admitted(kv, "o") and _runner(kv).refusals() == refusals
    w.preemption.make_room()

    assert kv.residency("p") is Residency.DROPPED and _admitted(kv, "o")


class _Pool(Resource):
    """A pool that asks for every request and fits it."""

    @classmethod
    def build(cls, spec, info):
        raise NotImplementedError

    def ask(self, rid, node_name, graph_walk):
        return ASKS

    def reserve(self, rid, node_name, graph_walk, published):
        return None


def test_a_request_admitted_on_a_node_it_never_parked_on_is_unparked():
    """Bagel's CFG nodes share one pool, so a move asks each of them again for the request, and its admission starts
    all of them. The request parked only on the node whose readiness check ran, and unparking it raised a KeyError
    on the others."""
    admission = Admission({"kv": _Pool()}, ["kv"])
    nodes = ("LLM", "LLM_cfg")
    assert all(admission.admit("q", node, "decode", None, ["kv"]) is None for node in nodes)
    for node in nodes:
        admission.readmit("q", node, ["kv"])
    engine = _Engine(admit_waiting=admission.admit_waiting)
    request_state = SimpleNamespace(
        get_partition_for_node=lambda node: "p",
        get_fwd_info=lambda rid, p: SimpleNamespace(resource_publish_info=None),
    )
    parking = make_scheduler(SimpleNamespace(get_engine=lambda node: engine), request_state=request_state).admission
    parking.parked = {"LLM": {"q"}}

    parking.let_rows_back()

    assert parking.parked == {"LLM": set()}, "q stayed parked on the node its check waited on"


def test_a_dropped_request_that_waits_for_room_is_unparked_and_rebuilt():
    """A dropped request asks again at its drop, so its next readiness check parks it in the queue. Once the pool
    admits it, the check starts its rebuild, and the rebuild's landing lets it run. A second path that readmitted
    dropped requests left the admitted request parked, and it never ran again."""
    kv, w = _preempting()
    assert kv.residency("v") is Residency.DROPPED and _step(kv, "r", 1).ok
    engine = w.engine_manager.get_engine(NODE)
    engine._runner, engine.residency = _runner(kv), lambda node, rid: kv.residency(rid)
    engine.prepare_rebuild = lambda node, rid, rebuild: None
    engine.check_ready = lambda node, rid, info, allow_reload=True: Engine.check_ready(engine, node, rid, info)
    admission = w.admission
    info = w.request_state.get_fwd_info("v", "p")

    assert not admission.check_ready(NODE, "v", info) and "v" in admission.parked[NODE], "v wasn't parked"
    _remove(kv, "r")
    admission.let_rows_back()
    assert not admission.check_ready(NODE, "v", info) and w._rebuilds.rebuilding("v", NODE), "v was never rebuilt"
    w._rebuilds.land_chunk("v", NODE, None)

    assert "v" not in admission.parked[NODE], "v's rebuild landed, but v stays parked and never runs again"


def test_a_rebuild_that_runs_short_leaves_the_steps_until_it_fits():
    """A request came back from a drop with the pages it had held, while its rebuild writes its whole prompt in one step
    and a window needs more of them until that commits. The refused rebuild was offered to every next step, which failed
    whole, so no request on the server got another token."""
    kv, w = _preempting()
    engine = w.engine_manager.get_engine(NODE)
    engine._runner, engine.residency = _runner(kv), lambda node, rid: kv.residency(rid)
    engine.prepare_rebuild = lambda node, rid, rebuild: None
    engine.check_ready = lambda node, rid, info, allow_reload=True: Engine.check_ready(engine, node, rid, info)
    admission = w.scheduler.admission = w.admission
    info = w.request_state.get_fwd_info("v", "p")
    admission.check_ready(NODE, "v", info)
    _remove(kv, "r")
    admission.let_rows_back()
    admission.check_ready(NODE, "v", info)
    assert w._rebuilds.rebuilding("v", NODE)
    _running(kv, "o", 3, arrival=0)
    short = _step(kv, "v", 8 * PAGE_SIZE).reason
    batch = ScheduledBatch(node_name=NODE, graph_walk="prefill", request_to_worker_graph={"v": 0, "o": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, short))
    admission.let_rows_back()
    assert admission.parked[NODE] == {"v"}, "the next step takes v's rebuild again, and fails for o too"
    _remove(kv, "o")
    admission.let_rows_back()

    assert not admission.parked[NODE] and _step(kv, "v", 8 * PAGE_SIZE).ok, "v's rebuild never runs"


def test_a_request_on_the_host_without_a_step_of_its_own_holds_back_no_newer_request():
    """A request on the host may have no next step left on its node. It is admitted from the queue once it fits,
    so a newer request waits for that and not for the request's REMOVE."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(16)
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})
    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))
    _remove(kv, "r")
    _request(kv, "x", 2, arrival=3)

    assert _ready(kv, "x"), "x waited behind v on the host"
    assert kv.is_offloaded("v") and "v" in kv.pool.allotments, "v wasn't admitted ahead of x"


def test_a_request_back_from_the_host_that_gives_back_its_allotment_waits_as_a_return():
    """v, admitted to return from the host but not yet reloaded, holds an allotment and no device page, so r's
    shortage has it give the allotment back. It then waited in the queue at its arrival, holding back every newer
    prompt while it waited for its reload and a page, where every other request on the host waits outside it."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    _running(kv, "o", 4, arrival=0)
    _running(kv, "r", 3, arrival=1)
    _running(kv, "v", 3, arrival=2)
    assert _preempt(kv, "r", _short(kv, "r"), droppable=lambda rid: False).to_host == ["v"]
    _offload(kv, "v")
    _remove(kv, "o")
    assert _admitted(kv, "v") and kv.is_offloaded("v")
    reason = _step(kv, "r", 4 * PAGE_SIZE).reason
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))

    assert "v" not in kv.pool.allotments, "v kept the allotment r's shortage asked it to give back"
    assert _returns(kv) == ["v"] and not _queue(kv), "v waits in the queue, though it is on the host"


def test_a_backlogged_victim_goes_back_to_the_runtime():
    runtime = SimpleNamespace(pushed=[], in_flight={})
    runtime.push_back_node = lambda node, rids, wgs: runtime.pushed.extend(rids)
    runtime.set_in_flight = lambda node, rids, wgs, flag: runtime.in_flight.update(dict.fromkeys(rids, flag))
    scheduler = MicroScheduler.__new__(MicroScheduler)
    scheduler.runtime = runtime
    scheduler.backlog = {(NODE, "decode"): ScheduledBatch(NODE, "decode", request_to_worker_graph={"v": 0, "x": 0})}

    scheduler.return_backlogged("v")

    assert runtime.pushed == ["v"] and runtime.in_flight == {"v": False}, "v's row never runs again"
    assert list(scheduler.backlog[(NODE, "decode")].request_to_worker_graph) == ["x"]


def test_preemptions_after_metrics_start_are_reported():
    """The worker hands the metrics its counts before anything is preempted."""
    w = _worker(_pool())
    w.layout, w.scheduler.pending_rows = replace(w.layout, parallel_leader_nodes=frozenset({NODE})), dict
    w.engine_manager.engine = SimpleNamespace(paged_kv_caches=list, spec_counts=dict, prefix_tokens=dict)
    w.communicator = SimpleNamespace(send=lambda peer, message: None)
    w.tensor_manager = SimpleNamespace(enable_transfer_metrics=lambda: EdgeTransfers("SHM"))
    metrics = w._start_metrics(3600.0)
    metrics.start_counting()

    w.preemption.counts[NODE].victims += 1

    (snapshot,) = [s for s in metrics.snapshot() if s.name == "mstar_kv_preemptions_total"]
    reported = dict(zip(map(tuple, snapshot.label_values), snapshot.values, strict=True))
    assert reported == {(NODE,): 1}, "the preemption went unreported"


@pytest.mark.parametrize("walks, loops", [
    ({(NODE, "prefill")}, set()), ({(NODE, "prefill"), (NODE, "decode")}, {"decode"}),
], ids=["prefill worker", "worker that runs every walk"])
def test_a_pool_reserves_growth_only_for_the_loops_its_worker_runs(walks, loops):
    kv = _pool()
    model = SimpleNamespace(kv_labels=lambda: {"kv": {"main": KVLabel(growth=(("decode", "decode"),))}})
    _worker(kv)._set_kv_writes(model, walks)
    assert kv.admission.local_loops == loops, "a guaranteed request would reserve growth its worker never runs"


def test_a_node_that_writes_none_of_a_requests_labels_leaves_it_preemptible():
    """Bagel's CFG nodes share the LLM's pool and declare no rebuild policy. A text chat writes only the LLM's
    main label, in the policy's walks, so placing the CFG nodes on the LLM's rank must not change its class."""
    kv = _pool()
    w = _worker(kv)
    w.engine_manager.engine = SimpleNamespace(
        paged_kv_caches=lambda: [PagedKVCache("kv", frozenset({NODE, "LLM_cfg_text"}), kv)],
    )
    model = SimpleNamespace(kv_labels=lambda: {"kv": {"main": KVLabel(growth=(("decode", "decode"),))}})
    w._set_kv_writes(model, {(NODE, "prefill"), (NODE, "decode"), ("LLM_cfg_text", "cfg_text")})
    layout = StreamLayout(spans=(PrefixSpan(4 * PAGE_SIZE, 4 * PAGE_SIZE, "prefill"),), growth=(("decode", 1),))
    configs = {"kv": KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode": 64})}

    w._set_rebuildable(1, configs)

    assert configs["kv"].rebuildable, "a node that writes nothing for the request made it guaranteed"


@pytest.mark.parametrize("unpausable", [False, True])
def test_the_worker_keeps_ids_only_for_a_request_whose_output_can_pause(unpausable):
    kv = _pool()
    w = _worker(kv)
    model = SimpleNamespace(kv_labels=lambda: {"kv": {"main": KVLabel(growth=(("decode", "decode"),))}})
    w._set_kv_writes(model, {(NODE, "prefill"), (NODE, "decode")})
    layout = StreamLayout(spans=(PrefixSpan(4 * PAGE_SIZE, 4 * PAGE_SIZE, "prefill"),), growth=(("decode", 1),))
    configs = {"kv": KVReqConfig(kv_layout={"main": layout}, loop_caps={"decode": 64}, unpausable=unpausable)}

    w._set_rebuildable(1, configs)

    assert (1 in w._rebuilds._keeps_ids[NODE]) is not unpausable, "the conductor's mark didn't reach the kept ids"


def _rebuildable_keyed_over_part(**conductor) -> bool:
    """Whether a drop can free a request whose text is two spans of one step, keyed over the first, once the
    conductor has applied ``conductor`` with the layout."""
    kv = _pool()
    w = _worker(kv)
    model = SimpleNamespace(kv_labels=lambda: {"kv": {"main": KVLabel(growth=(("decode", "decode"),))}})
    w._set_kv_writes(model, {(NODE, "prefill"), (NODE, "decode")})
    text = [4 * PAGE_SIZE, 4 * PAGE_SIZE, "prefill", 0, None, None]
    # as the conductor sends a layout
    layout = [[[*text, True, "ids"], [*text, False, "ids"]], [["decode", 1]], 0, None, 1]
    config = KVReqConfig()
    config.apply_conductor_config(kv_layout={"main": layout}, loop_caps={"decode": 64}, **conductor)
    configs = {"kv": config}

    w._set_rebuildable(1, configs)

    return configs["kv"].rebuildable


@pytest.mark.parametrize("prefix_cache", [True, False])
def test_a_request_keyed_over_part_of_its_prompt_is_rebuildable_only_with_its_prefix_cache_off(prefix_cache):
    """With the cache off a request keys nothing, so the keys a model lays out for part of its prompt don't stand in
    the way of a rebuild."""
    rebuildable = _rebuildable_keyed_over_part(prefix_keys={"main": [b"k"]}, prefix_cache=prefix_cache)

    assert rebuildable is not prefix_cache, "a request would be refused a drop for keys nothing reads"


def test_a_request_sent_no_keys_is_rebuildable_though_its_layout_keys_part_of_its_prompt():
    """With the cache off for the whole server, the conductor sends no keys and leaves the request's ``prefix_cache``
    on. The layout still said the request keyed part of its prompt, so no Qwen3-Omni video or Bagel edit could be
    dropped."""
    assert _rebuildable_keyed_over_part(), "a request would be refused a drop for keys it was never sent"


@pytest.mark.parametrize("layout", ["two labels", "two loops"])
def test_a_pool_whose_layout_its_rebuild_rows_cant_write_again_isnt_rebuildable(layout):
    """A drop lays the pool's one label out again, grown by one loop. In the two labels case, the second label is
    written in a walk and a loop this worker doesn't run, so only the pool's own layout refuses the request."""
    kv = _pool()
    w = _worker(kv)
    model = SimpleNamespace(kv_labels=lambda: {"kv": {"main": KVLabel(growth=(("decode", "decode"),))}})
    w._set_kv_writes(model, {(NODE, "prefill"), (NODE, "decode")})
    span, growth = PrefixSpan(4 * PAGE_SIZE, 4 * PAGE_SIZE, "prefill"), (("decode", 1),)
    layouts = {"main": StreamLayout(spans=(span,), growth=growth)}
    if layout == "two labels":
        layouts["uncond"] = StreamLayout(spans=(PrefixSpan(4, 4, "cfg_text"),), growth=(("cfg_loop", 1),))
    else:
        layouts["main"] = StreamLayout(spans=(span,), growth=(*growth, ("other_loop", 1)))
    configs = {"kv": KVReqConfig(kv_layout=layouts, loop_caps={"decode": 64, "cfg_loop": 4, "other_loop": 4})}

    w._set_rebuildable(1, configs)

    assert not configs["kv"].rebuildable, "a request its rebuild couldn't bring back could be dropped"


def test_an_older_request_waits_rather_than_moving_a_newer_guaranteed_one():
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2, guaranteed=True)
    w = _worker(kv)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, _step(kv, "r", 1).reason))

    assert kv.residency("v") is Residency.RESIDENT and _returns(kv) == ["r"], (
        "a guaranteed request was dropped for an older page"
    )


@pytest.mark.parametrize("r", ["moves", "can't move yet"])
def test_a_take_back_is_counted_and_a_wait_to_take_back_is_logged_as_one(r, caplog):
    """r, older, borrowed what g hasn't written. Nothing counted g taking it back, and when r couldn't move, g's wait
    was logged as one for pages past its allotment, which g's pages aren't."""
    kv = _pool()
    _running(kv, "r", 3, arrival=1, decodes=8 * PAGE_SIZE)
    _running(kv, "g", 1, arrival=2, guaranteed=True)
    assert _step(kv, "r", 4 * PAGE_SIZE).ok
    w = _worker(kv)
    w._rebuilds._kept[NODE]["r"] = _kept(7 * PAGE_SIZE)
    kv._streams["r"]["main"].step_in_flight = r == "can't move yet"
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"g": 0})

    with caplog.at_level(logging.WARNING, logger="mstar.worker.admission"):
        w.pipeline._handle_admit_failure(batch, _refused(batch, _step(kv, "g", 4 * PAGE_SIZE).reason))

    counts = w.preemption.counts[NODE]
    if r == "moves":
        assert kv.residency("r") is Residency.DROPPED and (counts.take_backs, counts.take_back_waits) == (1, 0)
    else:
        assert (counts.take_backs, counts.take_back_waits) == (0, 1) and "g waits for 4 pages it lent" in caplog.text


def test_a_tp_nodes_victim_drops_in_the_call_that_chose_it_and_a_pass_without_a_step_still_sends_the_drop():
    """Rank 0 drops a TP node's victim in the call that chose it, as at one rank, and journals the drop. A pass
    that builds no step for the node still sends one with no rows, so the followers replay the drop."""
    kv = _pool()
    _running(kv, "r", 5, arrival=1)
    _running(kv, "v", 5, arrival=2)
    reason = _step(kv, "r", 1).reason
    w = _worker(kv)
    w.lockstep._led = frozenset({NODE})
    owed = []
    w.engine_manager.get_engine(NODE).owes_moves = lambda: bool(owed)
    batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph={"r": 0})

    w.pipeline._handle_admit_failure(batch, _refused(batch, reason))
    assert kv.residency("v") is Residency.DROPPED, "rank 0 left the victim for a later step"

    sent = []
    w.lockstep.broadcast, w.lockstep._streams = sent.append, StreamBufferManager(w.request_state, None, [])
    w.lockstep._followers = {NODE: ["rank1"]}
    owed.append(NODE)
    w.lockstep.flush_moves()
    assert [(step.node_name, step.request_ids) for step in sent] == [(NODE, ())], (
        "the drop waits for a step that never comes"
    )


def test_rank_0_sends_its_journal_unless_a_step_of_the_instance_waits_for_its_decision():
    """At the top of a pass, the step in flight may be the instance's own, whose speculation decision hasn't gone
    out: a follower would read a step with no rows sent first as no speculation. A step of a node outside the
    instance waits for no decision, so the journal goes out at once, and the removals held for it don't wait out
    that node's chain."""
    w = _worker(_pool())
    w.lockstep._led, w.lockstep._followers = frozenset({NODE}), {NODE: ["rank1"]}
    w.engine_manager.get_engine(NODE).owes_moves = lambda: True
    sent = []
    w.lockstep.broadcast, w.lockstep._streams = sent.append, StreamBufferManager(w.request_state, None, [])

    w.lockstep.flush_moves(SimpleNamespace(node_name=NODE))
    assert not sent, "a step of moves alone went out ahead of the instance's speculation decision"
    w.lockstep.flush_moves(SimpleNamespace(node_name="SNAC"))
    assert [(step.node_name, step.request_ids) for step in sent] == [(NODE, ())], "the journal waits out SNAC's chain"


def test_requests_short_of_pages_all_finish_and_each_goes_to_the_host_at_most_twice():
    """Six requests decode 4 pages each on a 10-page pool with a host pool, one step a pass. Moving the least
    recently active request to the host, and reloading it as soon as it fit, sent one request back and forth every
    pass, and none finished."""
    kv = _pool()
    kv._cpu_pool = host._HostPool(64)
    w = _worker(kv)
    # the real offload of the least recently active request, which the worker runs when `_preempt` returns False
    w._last_active = {}
    engine = w.engine_manager.get_engine(NODE)
    engine.evictable, engine.is_offloaded = lambda node: True, lambda node, rid: kv.is_offloaded(rid)
    engine.reclaimable = lambda node, rid, affected_resources=None: kv.reclaimable(rid)
    del w.admission._evict
    rids = [f"r{i}" for i in range(6)]
    for arrival, rid in enumerate(rids):
        _request(kv, rid, 2, arrival)
    moves, tokens, offload = Counter(), Counter(), kv.offload
    kv.offload = lambda rid: moves.update([rid]) or offload(rid)
    for i in range(300):
        ready = [rid for rid in rids if rid in kv._streams and _ready(kv, rid)]
        if not ready:
            continue
        ctx = _ctx(*ready)
        step = KVStep(tuple(Segment(rid, "main", 1 if tokens[rid] else 2 * PAGE_SIZE) for rid in ready))
        outcome = kv.admit(step, ctx)
        if not outcome.ok:
            kv.rollback_admit(step, ctx)
            batch = ScheduledBatch(node_name=NODE, graph_walk="decode", request_to_worker_graph=dict.fromkeys(ready, 0))
            w.pipeline._handle_admit_failure(batch, _refused(batch, outcome.reason))
            continue
        kv.plan(step, ctx)
        kv.commit(step, ctx)
        for rid in ready:
            w._last_active[(rid, NODE)] = float(i)
            tokens[rid] += 1
            if tokens[rid] == 3 * PAGE_SIZE:
                _remove(kv, rid)

    assert not kv._streams, "a request never finished"
    assert max(moves.values()) <= 2, f"a request went to the host more than twice: {dict(moves)}"
