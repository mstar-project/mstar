"""What a deployment needs to read off a running cache.

Three numbers decide which of the follow-ups is worth building, and none of them
can be recovered afterwards: how much of each prompt was already here, whether
whole inputs recur (which is what would make skipping an encoder worth it), and
which copy of the node each request landed on (which is what would make routing
by prefix worth it). They are per request, so they are logged where a request is
admitted, once, however many times it is admitted, at DEBUG on the request logger:
the admit runs before its step launches, on every rank, so the line is off unless
``MSTAR_LOG_REQUESTS=1`` turns it on.

A request that reaches a declared node with no keys is never reported, so a
break between the preprocess worker and the node leaves an empty cache and a
quiet log. The node says so once, not once a request.
"""

from __future__ import annotations

import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch
from mstar_rust import ZmqCommunicator
from rust_runtime import Inboxes, build_runtime

from mstar.distributed.base import ShardingConfig
from mstar.engine.engine import Engine
from mstar.engine.resources.base import KeyedWalks
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import (
    KVReqConfig,
    KVSpec,
    KVStep,
    PagedKVConfig,
    PrefixSpan,
    StreamLayout,
)
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.recurrent.config import (
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
)
from mstar.engine.resources.spec import NodeResourceSpec
from mstar.engine.resources.step import Segment, StepContext
from mstar.graph.base import GraphEdge, GraphNode, Loop
from mstar.graph.runtime.base import ColumnarEdgeSpecs, InlineColumn, PostprocessNeed, PostprocessRequest
from mstar.graph.runtime.rust import RustGraphRuntime
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import WorkerGraph
from mstar.model.submodule_base import ARNodeInputs, NodeSubmodule
from mstar.testing_utils.model import make_model
from mstar.utils.containers import ParallelList
from mstar.utils.logging_config import REQUEST_LOGGER, configure_request_log
from mstar.worker.rid_table import RidTable

PAGE_SIZE = 16
ROOT = b"a root"
NODE = "LLM"
WALK = "prefill"
REPLICA = "worker-3"


class _StubTransfer:
    """No engine, no bytes moved."""

    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del kwargs
        return transfer_info == self.get_kv_transfer_info()

    def remove_request(self, request_id):
        del request_id

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager(prefix_cache: bool = True, walks=None) -> KVManager:
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096,
            max_num_pages=64, page_size=PAGE_SIZE, prefix_cache=prefix_cache,
        ),
        name="kv", joint_comm_group=None,
        transfer_engine_info=TransferEngineInfo(
            my_entity_id=REPLICA, my_session_id="s", transfer_engine=None,
        ),
        device=torch.device("cpu"), dtype=torch.float32,
    )
    if prefix_cache:  # as the engine opens only the caches that open
        kv.enable_prefix_cache(ROOT, walks)
    return kv


def _ingest(kv: KVManager, rid: str, tokens: list[int], keyed: bool = True, decode: int = 0) -> None:
    if not keyed:
        kv.ingest_request(rid, KVReqConfig())
        return
    whole = len(tokens) // PAGE_SIZE
    kv.ingest_request(rid, KVReqConfig(
        prefix_keys={"main": chain([
            tokens[at:at + PAGE_SIZE] for at in range(0, len(tokens), PAGE_SIZE)
        ])},
        prefix_tail={"main": tokens[whole * PAGE_SIZE:]},
        kv_layout={"main": StreamLayout(
            spans=(PrefixSpan(len(tokens), len(tokens), WALK),), growth=(("decode_loop", 1),), keyed_spans=1,
        )},
        loop_caps={"decode_loop": decode},
    ))


def _run(kv: KVManager, rid: str, span: int):
    step = KVStep(segments=(Segment(rid, "main", span),))
    ctx = StepContext(
        request_ids=(rid,), graph_walk=WALK, slot=0, capture=False,
    )
    outcome = kv.admit(step, ctx)
    if outcome.ok:
        kv.plan(step, ctx)
        kv.commit(step, ctx)
    return outcome


def _lines(caplog) -> list[str]:
    return [
        record.getMessage() for record in caplog.records
        if record.name == REQUEST_LOGGER and "matched" in record.getMessage()
    ]


def _requests(caplog):
    """The admission lines captured, at DEBUG on the request logger, as ``MSTAR_LOG_REQUESTS=1`` has them."""
    return caplog.at_level(logging.DEBUG, logger=REQUEST_LOGGER)


# ── what the line says ──────────────────────────────────────────────────


def test_a_miss_is_reported_as_a_miss(caplog):
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "r0", tokens)

    with _requests(caplog):
        _run(kv, "r0", len(tokens))

    assert len(_lines(caplog)) == 1, "a declared request was not reported once"
    line = _lines(caplog)[0]
    assert "matched 0 of its 4 pages" in line, line
    assert "whole prompt already cached False" in line, line
    assert f"replica {REPLICA}" in line, (
        f"the line names no replica, so nothing says which copy served it: {line}"
    )


def test_a_hit_reports_how_much_of_the_prompt_was_already_here(caplog):
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", len(tokens))
    kv.remove_request("a")
    _ingest(kv, "b", tokens)
    hit = kv.resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=len(tokens))).tokens

    with _requests(caplog):
        _run(kv, "b", len(tokens) - hit)

    line = _lines(caplog)[0]
    assert "matched 3 of its 4 pages" in line, line
    assert "whole prompt already cached False" in line, (
        "three of four pages is not the whole prompt"
    )


def test_a_server_at_info_writes_no_line(caplog, monkeypatch):
    """Written in the admit, before the step launches and on every rank, the line is DEBUG on the request logger: off
    at a server's INFO, on with ``MSTAR_LOG_REQUESTS=1``, which every process, the workers too, applies at start."""
    tokens = list(range(64))
    request_logger = logging.getLogger(REQUEST_LOGGER)
    level = request_logger.level
    try:
        request_logger.setLevel(logging.INFO)  # as a server at INFO has it
        with caplog.at_level(logging.DEBUG):  # the capture takes whatever the logger passes
            kv = _manager()
            _ingest(kv, "r0", tokens)
            _run(kv, "r0", len(tokens))
            assert _lines(caplog) == [], "a server at INFO wrote a request's admission line"

            monkeypatch.setenv("MSTAR_LOG_REQUESTS", "1")
            configure_request_log()
            kv = _manager()
            _ingest(kv, "r0", tokens)
            _run(kv, "r0", len(tokens))
    finally:
        request_logger.setLevel(level)
    assert len(_lines(caplog)) == 1, "MSTAR_LOG_REQUESTS=1 didn't turn the line on"


def test_a_whole_prompt_that_came_back_says_so(caplog):
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "a", tokens)
    _run(kv, "a", len(tokens))
    kv.remove_request("a")
    # the same prompt with a few tokens more: those do not finish a page, so
    # every whole page this request has is one the first request left behind
    longer = tokens + list(range(9000, 9004))
    _ingest(kv, "b", longer)
    hit = kv.resolve_cached_prefix("b", NODE, WALK, ARNodeInputs(input_seq_len=len(longer))).tokens

    with _requests(caplog):
        _run(kv, "b", len(longer) - hit)

    assert "whole prompt already cached True" in _lines(caplog)[0], _lines(caplog)[0]


# ── who is reported, and how often ──────────────────────────────────────


def test_an_undeclared_request_is_not_reported(caplog):
    kv = _manager()
    _ingest(kv, "r0", list(range(64)), keyed=False)
    _ingest(kv, "r1", list(range(64)))

    with _requests(caplog):
        _run(kv, "r0", 64)
        undeclared = _lines(caplog)
        _run(kv, "r1", 64)

    assert undeclared == [], "a request nobody keyed was reported anyway"
    assert len(_lines(caplog)) == 1, "the keyed request beside it was not reported"


def test_a_deployment_that_turned_the_cache_off_reports_nothing(caplog):
    closed = _manager(prefix_cache=False)
    _ingest(closed, "r0", list(range(64)))
    open_cache = _manager()
    _ingest(open_cache, "r0", list(range(64)))

    with _requests(caplog):
        _run(closed, "r0", 64)
        shut = _lines(caplog)
        _run(open_cache, "r0", 64)

    assert shut == [], (
        "a closed cache logged a miss for a request that could never hit"
    )
    assert len(_lines(caplog)) == 1, "the same request on an open cache was silent too"


def test_a_request_admitted_twice_is_still_one_line(caplog):
    kv = _manager()
    tokens = list(range(64))
    _ingest(kv, "r0", tokens, decode=PAGE_SIZE)

    with _requests(caplog):
        _run(kv, "r0", len(tokens))
        _run(kv, "r0", PAGE_SIZE)

    assert len(_lines(caplog)) == 1, (
        "every step of a request would be a line, not every request"
    )


# ── a declared node that its keys never reach ───────────────────────────

DECLARED = {"main": KeyedWalks((WALK,), ("decode",))}


def _serve(kv: KVManager, count: int, keyed: bool) -> None:
    for n in range(count):
        rid = f"r{n}"
        _ingest(kv, rid, list(range(64)), keyed=keyed)
        hit = kv.resolve_cached_prefix(rid, NODE, WALK, ARNodeInputs(input_seq_len=64))
        _run(kv, rid, 64 - (hit.tokens if hit is not None else 0))
        kv.remove_request(rid)


def _warnings(caplog) -> list[str]:
    return [
        record.getMessage() for record in caplog.records
        if record.levelno == logging.WARNING
    ]


def test_a_declared_node_its_keys_never_reach_warns_once(caplog):
    kv = _manager(walks=DECLARED)

    with caplog.at_level(logging.INFO, logger=manager_mod.__name__):
        _serve(kv, 10, keyed=False)

    warnings = _warnings(caplog)
    assert len(warnings) == 1, f"ten unkeyed requests gave {len(warnings)} warnings, not one"
    assert NODE in warnings[0] and "main" in warnings[0], (
        f"the warning does not name the node and the label that went unkeyed: {warnings[0]}"
    )


def test_a_declared_node_whose_requests_lost_their_keys_warns_once(caplog):
    """The layout keys the prompt, but the keys never arrived. Intake took that for a request keyed over none of its
    spans on purpose, so the cache stayed empty and the log quiet."""
    kv = _manager(walks=DECLARED)

    with caplog.at_level(logging.INFO, logger=manager_mod.__name__):
        for n in range(10):
            rid, config = f"r{n}", KVReqConfig()
            # as the conductor sends a layout, here without the keys that go with it
            layout = [[[64, 64, WALK]], [["decode_loop", 1]], 0, None, 1]
            config.apply_conductor_config(kv_layout={"main": layout}, loop_caps={"decode_loop": 0})
            kv.ingest_request(rid, config)
            kv.resolve_cached_prefix(rid, NODE, WALK, ARNodeInputs(input_seq_len=64))
            _run(kv, rid, 64)
            kv.remove_request(rid)

    warnings = _warnings(caplog)
    assert len(warnings) == 1 and "no keys for main" in warnings[0], (
        f"ten requests that lost their keys gave these warnings, not one about the keys: {warnings}"
    )


def test_a_declared_node_that_receives_its_keys_never_warns(caplog):
    kv = _manager(walks=DECLARED)

    with caplog.at_level(logging.INFO, logger=manager_mod.__name__):
        _serve(kv, 10, keyed=True)

    assert _warnings(caplog) == [], "a node receiving its keys was warned it had none"


def test_an_undeclared_node_never_warns(caplog):
    kv = _manager()

    with caplog.at_level(logging.INFO, logger=manager_mod.__name__):
        _serve(kv, 10, keyed=False)

    assert _warnings(caplog) == [], (
        "a node the model never declared was warned about keys it was never owed"
    )


# ── wire request ids vs worker-local handles (#826) ─────────────────────


class _DummySubmodule(NodeSubmodule):
    def prepare_inputs(self, *args, **kwargs):
        del args, kwargs

    def bind_node_resources(self, resources):
        del resources

    def forward(self, *args, **kwargs):
        del args, kwargs
        return {}


def _loaded_rank(
    rank: int, world_size: int = 2, *extra: NodeResourceSpec, graph_runtime=None,
) -> tuple[Engine, KVManager, RidTable]:
    rids = RidTable()
    group = SimpleNamespace(
        rank=rank,
        world_size=world_size,
        tp_group=SimpleNamespace(rank=rank, world_size=world_size),
        sp_group=SimpleNamespace(rank=0, world_size=1),
    )
    parallel_groups = SimpleNamespace(
        get_joint_group_for_node=lambda _node: group,
        get_instance_world_size_for_node=lambda _node: world_size,
        get_instance_rank_for_node=lambda _node: rank,
        resource_needs_remote_transfer=lambda _all_nodes, _local_nodes: False,
    )
    spec = KVSpec(
        resource_key="kv",
        nodes={NODE},
        config=PagedKVConfig(
            num_layers=1,
            num_kv_heads=world_size,
            head_dim=8,
            max_seq_len=4096,
            max_num_pages=64,
            page_size=PAGE_SIZE,
            dtype=torch.float32,
            prefix_cache=True,
            prefix_cache_tp=True,
            prefix_cache_salt="salt",
        ),
    )
    transfer_info = TransferEngineInfo(
        my_entity_id=f"{REPLICA}-r{rank}", my_session_id="s", transfer_engine=None,
    )
    engine = Engine(
        graph_runtime=graph_runtime or SimpleNamespace(get_rid_string=rids.name, get_rid_handle=rids.handle),
    )
    engine.load_model(
        {NODE: _DummySubmodule()},
        [spec, *extra],
        parallel_groups,
        torch.device("cpu"),
        transfer_info,
        model=make_model(),
    )
    return engine, engine._resources["kv"], rids


def test_the_line_prints_the_wire_request_id_across_recycled_handles(caplog):
    """Inside a worker, requests run under recycled integer handles from RidTable;
    the admission log line must print each request's wire id, not the handle."""
    rids = RidTable()
    kv = _manager()
    kv.rid_str = rids.name
    tokens = list(range(64))

    with _requests(caplog):
        first = rids.intern("req-alpha")
        assert first == 0
        _ingest(kv, first, tokens)
        _run(kv, first, len(tokens))
        kv.remove_request(first)
        rids.release(first)

        second = rids.intern("req-beta")
        assert second == 0, "handle 0 was not recycled"
        _ingest(kv, second, tokens)
        hit = kv.resolve_cached_prefix(second, NODE, WALK, ARNodeInputs(input_seq_len=len(tokens))).tokens
        _run(kv, second, len(tokens) - hit)

    lines = _lines(caplog)
    assert len(lines) == 2, lines
    assert "KV kv: req-alpha/main matched 0 of its 4 pages" in lines[0], lines[0]
    assert "KV kv: req-beta/main matched 3 of its 4 pages" in lines[1], lines[1]


def test_a_disabled_request_logger_does_not_call_rid_str(monkeypatch):
    """_report_admission runs under the lock before every step on every rank, so a
    server at INFO must not invoke the handle translator while still latching chain.reported."""
    calls: list[int] = []
    kv = _manager()
    kv.rid_str = lambda handle: calls.append(handle) or f"req-{handle}"
    tokens = list(range(64))
    request_logger = logging.getLogger(REQUEST_LOGGER)
    saved_level = request_logger.level
    try:
        monkeypatch.delenv("MSTAR_LOG_REQUESTS", raising=False)
        configure_request_log()
        request_logger.setLevel(logging.INFO)
        _ingest(kv, 0, tokens, decode=PAGE_SIZE)
        _run(kv, 0, len(tokens))
        assert calls == [], f"rid_str ran while REQUEST_LOGGER was at INFO: {calls}"
        assert kv._streams[0]["main"].chain.reported is True
    finally:
        request_logger.setLevel(saved_level)


def test_load_model_wires_wire_rid_logging_on_tp_leader_and_follower(caplog):
    """Rank 0 and a TP follower can assign different local handles to the same
    client request; load_model wires get_rid_string onto every rank's KVManager."""
    _, leader_kv, leader_rids = _loaded_rank(rank=0, world_size=2)
    _, follower_kv, follower_rids = _loaded_rank(rank=1, world_size=2)
    assert leader_kv.journal is not None
    assert follower_kv.journal is None

    # Diverge the two workers' local handle tables before the shared request arrives.
    leader_rids.intern("earlier-local-only")
    leader_handle = leader_rids.intern("client-req-42")
    follower_handle = follower_rids.intern("client-req-42")
    assert (leader_handle, follower_handle) == (1, 0)

    tokens = list(range(64))
    with _requests(caplog):
        _ingest(leader_kv, leader_handle, tokens)
        _ingest(follower_kv, follower_handle, tokens)
        _run(leader_kv, leader_handle, len(tokens))
        _run(follower_kv, follower_handle, len(tokens))

    lines = _lines(caplog)
    assert len(lines) == 2, lines
    assert "KV kv: client-req-42/main matched 0 of its 4 pages" in lines[0], lines[0]
    assert "KV kv: client-req-42/main matched 0 of its 4 pages" in lines[1], lines[1]


def _sending_runtime(inboxes: Inboxes) -> RustGraphRuntime:
    """One node that loops on its own token and streams it to the client."""
    section = Loop(
        name="decode_loop",
        section=GraphNode(
            name=NODE, input_names=["token"],
            outputs=[
                GraphEdge(next_node=NODE, name="token"),
                GraphEdge(next_node=EMIT_TO_CLIENT, name="token", output_modality="text"),
            ],
        ),
        max_iters=4, outputs=[],
    )
    return build_runtime(
        my_worker_id=REPLICA, inboxes=inboxes,
        my_worker_graphs=[WorkerGraph(section=section, graph_walks={WALK}, ranks=[0], worker_graph_id=0)],
        all_wg_ids_to_graph_walks={0: {WALK}}, all_wg_ids_to_dyn_loops={0: {"decode_loop"}},
        all_wg_ids_to_nodes={0: {NODE}}, node_to_partition={NODE: "default"},
        sharding_config=ShardingConfig(groups=[], tp_enabled_nodes=set(), shard_dim={}),
    )


def test_a_step_admits_while_the_graph_runtime_sends(tmp_path, caplog):
    """The GPU thread admits a step while the main thread postprocesses the one before, and the
    graph runtime raises on any other caller until that postprocess has sent its frames."""
    inboxes = Inboxes(REPLICA, tmp_path, peers=())
    runtime = _sending_runtime(inboxes)
    _, kv, _ = _loaded_rank(rank=0, world_size=1, graph_runtime=runtime)
    tokens = list(range(64))
    running, admitted = (
        runtime.add_request(wire_rid, "default", WALK, [0], ParallelList([0], [[REPLICA]]), {})
        for wire_rid in ("client-running", "client-admitted")
    )
    edges = ColumnarEdgeSpecs.empty()
    edges.add(running, "token", [], False, next_node=NODE)
    runtime.ingest_inputs_batch(edges)
    assert runtime.pop_rids(NODE, WALK, [running]) is not None
    column = torch.tensor([5])

    # no API server is up to read, so once its queue is full the next send waits for one
    while inboxes.communicator._inner.try_send("api_server", b""):
        pass
    with ThreadPoolExecutor(1) as main_thread, _requests(caplog):
        _ingest(kv, admitted, tokens)
        sending = main_thread.submit(runtime.begin_postprocess, PostprocessRequest(
            partition="default", node_name=NODE, graph_walk=WALK, output_signals=["token"],
            wg_ids=ParallelList([running], [0]), stops={}, tokens=column, row_rids=[running],
            inline=InlineColumn(("token",), column),
        ))
        try:
            with pytest.raises(RuntimeError, match="Already mutably borrowed"):
                while not sending.done():
                    runtime.get_rid_handle("client-running")
                    time.sleep(0.001)
            assert _run(kv, admitted, len(tokens)).ok
            assert not sending.done(), "the send ended before the step was admitted"
        finally:
            api_server = ZmqCommunicator("api_server", str(tmp_path))
            while not sending.done():
                api_server.recv_timeout(100)
        assert sending.result().need is PostprocessNeed.DONE

    lines = _lines(caplog)
    assert len(lines) == 1, lines
    assert "KV kv: client-admitted/main matched 0 of its 4 pages" in lines[0], lines[0]


def test_rank_0_journals_for_every_resource_of_its_node_and_a_follower_asks_none():
    """Only the KV pool journaled, so no other rank knew of a slot rank 0 kept back in the recurrent pool."""
    blocks = {"s": RecurrentBlockConfig(shape=(4, 2), dtype=torch.float32, shard_dims=(0,))}
    state = RecurrentStateSpec("state", {NODE}, RecurrentStateConfig(num_layers=1, blocks=blocks, max_slots=2))
    (leader, _, _), (follower, _, _) = _loaded_rank(0, 2, state), _loaded_rank(1, 2, state)

    assert leader._resources["state"].journal is not None and follower._resources["state"].journal is None

    slots = follower._resources["state"].num_free_slots
    waits = [follower._runner.admit_request(rid, NODE, WALK) for rid in range(slots + 1)]
    assert waits == [None] * (slots + 1), "a follower held back a request rank 0 may run"
