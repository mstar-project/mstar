"""The TP-follow FIFO must never be popped by a speculation chain's step.

A ScheduleTPNode is a mandate from the TP group leader: rank 0 has already
committed to the batch and will sit on the collective inside the forward
until every follower joins it (see the note in MicroScheduler.next_batch).
Once the message is popped from the FIFO, nothing on a follower worker will
ever reschedule that batch — followers cannot initiate scheduling for
parallel nodes — so whoever pops it must submit it unconditionally.

The chain's step (``pick_chain_step`` / ``take_chain_step``, which
``Speculator._try_speculate_next`` merges) is a discretionary consumer: it may
reject rids from the batch it is handed (the "in-flight rid wins" branch).
Handing it a TP-follow batch therefore risks stranding a popped
ScheduleTPNode with no re-queue path, hanging the whole TP group at the next
collective. The guard under test: the chain's step leaves the FIFO
untouched; ``next_batch`` still serves it, in order.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mstar.engine.resources import Residency  # noqa: E402
from mstar.engine.resources.step import FULL_ADMIT_OK  # noqa: E402
from mstar.graph.base import GraphNode  # noqa: E402
from mstar.graph.runtime.base import (
    ColumnarEdgeSpecs,
    PopRidsOutput,
    RequestWalks,
)
from mstar.testing_utils.worker import bound, make_scheduler
from mstar.utils.containers import ParallelList
from mstar.utils.ipc_format import ScheduleTPNode  # noqa: E402


def _edge_block(rids) -> ColumnarEdgeSpecs:
    """One ready input per rid, so the split / drop paths that re-slice the
    columns have something to re-slice."""
    block = ColumnarEdgeSpecs.empty()
    for i, rid in enumerate(rids):
        block.add(rid, "token", [i + 1], False)
    return block


class _FakeEngine:
    def check_ready(self, node_name, rid, fwd_info, allow_reload=True):
        del allow_reload
        return FULL_ADMIT_OK

    def batch_cap_varies(self, node_name, graph_walk):
        del node_name, graph_walk
        return False

    def get_max_batch_size(self, node_name, graph_walk):
        """None is no cap: these tests are about the TP-follow FIFO, not caps."""
        del node_name, graph_walk

    def step_capacity(self, node_name, graph_walk):
        return None

    def splits_by_capture_key(self, node_name, graph_walk):
        return False

    def residency(self, node_name, rid):
        return Residency.RESIDENT


class _FakeEngineManager:
    def get_engine(self, node_name):
        return _FakeEngine()


class _FakeRequestGraph:
    def __init__(self, ready_node_names):
        self.ready_node_names = set(ready_node_names)


class _FakeQueue:
    """Just enough of RequestQueues for the TP-follow path."""

    def __init__(self, rids, node_name):
        self.per_request_queues = {
            rid: _FakeRequestGraph({node_name}) for rid in rids
        }

    def pop_ready_nodes(self, rid, node_names):
        wg = self.per_request_queues[rid]
        popped = [
            GraphNode(name=name, input_names=set(), outputs=[])
            for name in node_names if name in wg.ready_node_names
        ]
        wg.ready_node_names -= set(node_names)
        return popped

    def get_ready_node_names(self):
        # No locally-initiated work: this worker is a pure TP follower.
        return {}


class _FakeRuntime:
    """The runtime owns the (walk, node) -> worker graph index, the
    graph-level ready scan and the pop now."""

    def __init__(self, queue=None):
        self._queue = queue

    def get_rid_string(self, handle):
        # Only ``_check_resident_set_matches`` needs this, to compare page state
        # in wire ids; these tests drive the scheduling path, not that check.
        return f"wire-{handle}"

    def get_rid_handle(self, wire_rid):
        return wire_rid

    def get_worker_graph_id_for_node(self, node_name, graph_walk):
        return "wg0"
    def pop_rids(self, node_name, graph_walk, request_ids, check_ready=False):
        return self.pop_walk_rids(
            node_name, RequestWalks(request_ids, [graph_walk], [0] * len(request_ids)),
            check_ready,
        )

    def pop_walk_rids(self, node_name, rows, check_ready=False):
        request_ids = rows.rids
        queue = self._queue
        if check_ready:
            for rid in request_ids:
                wg = queue.per_request_queues.get(rid)
                if wg is None or node_name not in wg.ready_node_names:
                    return None
        rids = [
            rid for rid in request_ids
            if queue.pop_ready_nodes(rid, [node_name])
        ]
        return PopRidsOutput(
            wg_ids=ParallelList(rids, ["wg0"] * len(rids)),
            input_edges=_edge_block(rids),
        )

    def get_nodes(self, node_name, rids, wg_ids):
        del wg_ids
        return [
            GraphNode(name=node_name, input_names=set(), outputs=[])
            for _ in rids
        ]


    def has_ready_excluding(self, exclude_rids, exclude_target=None):
        # Pure TP follower: no locally-initiated work, matching _FakeQueue.
        return False

    def get_ready_nodes(self, exclude_rids, target=None, exclude_target=None):
        return []


class _FakeRequestStateManager:
    def __init__(self, queue):
        self.queues = {"wg0": queue}
        # The real runtime owns the queues and the manager shares them; bind
        # the fake pair the same way.
        self.runtime = _FakeRuntime(queue)
        self.per_request_info = {}

    def get_partition_for_node(self, node_name):
        return "p0"

    def get_fwd_info(self, rid, partition):
        return None


NODE = "LLM"
WALK = "decode"


def _setup(rids=("r0", "r1")):
    sched = make_scheduler(
        engine_manager=_FakeEngineManager(),
        # Follower role: NODE is parallel here but this rank does not lead it.
        parallel_leader_nodes=set(),
    )
    queue = _FakeQueue(rids, NODE)
    manager = _FakeRequestStateManager(queue)
    bound(sched, runtime=manager.runtime)
    return sched, manager


def _msg(rids=("r0", "r1")):
    return ScheduleTPNode(node_name=NODE, graph_walk=WALK, request_ids=list(rids))


def _chain_step(sched, manager):
    """What a speculation chain on (NODE, WALK) asks of the scheduler."""
    chain = bound(sched, manager).pick_chain_step((NODE, WALK), ["r9"])
    return bound(sched, manager).take_chain_step(chain)


def test_the_chains_step_never_pops_tp_follow():
    sched, manager = _setup()
    sched.lockstep.enqueue_follow(_msg())

    # Even at a matching target: the chain may reject the batch, and a popped
    # message has no re-queue path.
    assert _chain_step(sched, manager) is None
    assert len(sched.lockstep._follow_fifo) == 1

    # The refusals consumed nothing: an untargeted call still builds the
    # full batch afterwards.
    batch = bound(sched, manager).next_batch()
    assert batch is not None
    assert batch.node_name == NODE
    assert set(batch.request_to_worker_graph) == {"r0", "r1"}


def test_untargeted_call_serves_and_drains():
    sched, manager = _setup()
    sched.lockstep.enqueue_follow(_msg())

    batch = bound(sched, manager).next_batch()
    assert batch is not None
    assert batch.node_name == NODE
    assert batch.graph_walk == WALK
    assert set(batch.request_to_worker_graph) == {"r0", "r1"}
    assert len(sched.lockstep._follow_fifo) == 0


def test_exclude_target_skips_head_but_keeps_it_queued():
    sched, manager = _setup()
    sched.lockstep.enqueue_follow(_msg())

    assert bound(sched, manager).next_batch(exclude_target=(NODE, WALK)) is None
    assert len(sched.lockstep._follow_fifo) == 1

    batch = bound(sched, manager).next_batch()
    assert batch is not None
    assert set(batch.request_to_worker_graph) == {"r0", "r1"}


def test_fifo_order_survives_the_chains_steps():
    sched, manager = _setup(rids=("r0", "r1", "r2", "r3"))
    sched.lockstep.enqueue_follow(_msg(("r0", "r1")))
    sched.lockstep.enqueue_follow(_msg(("r2", "r3")))

    assert _chain_step(sched, manager) is None

    first = bound(sched, manager).next_batch()
    assert set(first.request_to_worker_graph) == {"r0", "r1"}
    second = bound(sched, manager).next_batch()
    assert set(second.request_to_worker_graph) == {"r2", "r3"}
    assert len(sched.lockstep._follow_fifo) == 0
