"""Prefix reuse over a recurrent pool: the state a prompt reached at a page boundary, restored
for a later prompt that shares the pages before it.

A recurrent layer can't skip tokens the way attention can: its state after token n is all it
keeps of tokens 0..n. So a KV hit serves a recurrent layer only where a snapshot of that state
exists, keyed by the KV chain's key at the boundary. A hit the pool can't restore would skip
tokens the recurrent layers never saw, and the request would decode from the wrong state.

CPU-only: nothing here launches a kernel.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from mstar.distributed.communication import CommGroup, JointGroups
from mstar.engine.engine import Engine
from mstar.engine.resources.base import CachedPrefix, EngineResourceInfo
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig, opening_prefix_caches
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.linear_attn.config import (
    LinearAttnBackend,
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnVariant,
)
from mstar.engine.resources.linear_attn.gdn import GDNManager
from mstar.engine.resources.linear_attn.gdn_kernels import FlashInferGDNKernels
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
    RecurrentStep,
)
from mstar.engine.resources.recurrent.pool import RecurrentAddressing, RecurrentStatePool, SnapshotTarget
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.runner import StepRunner
from mstar.engine.resources.spec import CombinedSplit, NodeResourceSpec
from mstar.engine.resources.step import Segment, StepContext
from mstar.graph.base import GraphNode
from mstar.model.base import KVLabel, PrefixKeys
from mstar.testing_utils.engine import make_engine
from mstar.testing_utils.model import StubModel
from mstar.testing_utils.resource import StubResource
from mstar.validation.resources import _unskippable_resources

NODE, WALK, PAGE = "llm", "prefill", 4


class _StubChains:
    """Keys each request's whole pages of ids, as the KV cache's chains do. A hit ends where every group's pages do,
    every ``unit`` tokens (`KVManager.hit_unit`): its page unless it keeps windows in pages of other sizes."""

    def __init__(self, page: int = PAGE, unit: int | None = None):
        self.config = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4 * page, page_size=page)
        self.hit_unit = unit or page
        self.keys: dict[str, list[bytes]] = {}

    def add(self, rid: str, tokens: list[int]) -> None:
        page = self.config.tokens_per_page
        whole = len(tokens) // page * page
        self.keys[rid] = chain([tokens[at:at + page] for at in range(0, whole, page)])

    def keyed_label(self, rid, node_name, graph_walk):
        return "main" if rid in self.keys else None

    def chain_key(self, rid, label, pages):
        keys = self.keys.get(rid, [])
        return keys[pages - 1] if 0 < pages <= len(keys) else None

    def chain_keys(self, rid, label, pages):
        return self.keys.get(rid, [])[:pages]

    def keyed_walks(self, label):
        return frozenset({WALK})

    def bind_snapshots(self, pool):
        del pool


def _build(
    config: RecurrentStateConfig, world_size: int = 1, prefix_cache: bool = True, prefix_cache_tp: bool = True,
) -> RecurrentStatePool:
    """The pool as the engine builds it, over a KV cache whose `prefix_cache` is ``prefix_cache``."""
    kv = _specs(0)["kv"]
    kv.config.prefix_cache = prefix_cache
    kv.config.prefix_cache_tp = prefix_cache_tp
    tp = CommGroup(my_global_rank=0, my_group_rank=0, group_members=list(range(world_size)))
    group = JointGroups(tp_group=tp, sp_group=CommGroup.trivial(), instance=tp) if world_size > 1 else None
    spec = RecurrentStateSpec(resource_key="state", nodes=set(kv.nodes), config=config)
    return RecurrentStatePool.build(spec, EngineResourceInfo(
        device=torch.device("cpu"), joint_comm_group=group, dependencies={"kv": kv},
        # as the engine decides it for a node with the pool and its cache
        prefix_caches=opening_prefix_caches([spec, kv], dict.fromkeys(kv.nodes, world_size), checkpoint_named=True),
    ))


def _pool(
    prefix_slots: int = 2, world_size: int = 1, prefix_cache: bool = True, prefix_cache_tp: bool = True,
    caller: bool = False,
) -> RecurrentStatePool:
    config = RecurrentStateConfig(
        num_layers=2, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
        max_slots=4, prefix_slots=prefix_slots, kv_cache="kv", caller_snapshots=caller,
    )
    pool = _build(config, world_size, prefix_cache, prefix_cache_tp)
    pool.bind_kv(_StubChains())
    return pool


def _ctx(rid: str, after: int = 0) -> StepContext:
    """``after`` tokens of the row's prompt run after this step, as for a chunk mid-prefill."""
    return StepContext(
        request_ids=(rid,), graph_walk=WALK, slot=0, capture=False,
        chunk_tokens_after={rid: after} if after else {},
    )


def _step(rid: str, span: int) -> RecurrentStep:
    return RecurrentStep(segments=(Segment(rid, "main", span),))


def _snapshot(pool: RecurrentStatePool, rid: str, tokens: list[int], at: int, value: float) -> int:
    """File a snapshot of ``value`` under the chain key of ``tokens`` at boundary ``at``."""
    pool._kv.add(rid, tokens)
    snap = pool._reserve_snapshot()
    pool._blocks["state"][:, snap].fill_(value)
    assert pool._index(snap, pool._kv.chain_key(rid, "main", at // PAGE))
    return snap


def _probe(pool: RecurrentStatePool, rid: str, tokens: list[int], hit: int) -> CachedPrefix:
    """Probe with a KV cache that holds ``hit`` tokens, and return the pool's cap of that answer."""
    pool.ingest_request(rid)
    pool._kv.add(rid, tokens)
    assert pool.resolve_cached_prefix(rid, NODE, WALK, None) is None
    prefix = pool.cap_cached_prefix(rid, NODE, WALK, CachedPrefix("main", hit, hit + 100))
    pool.apply_cached_prefix(rid, NODE, WALK, None, prefix)
    return prefix


def _state(pool: RecurrentStatePool, rid: str) -> torch.Tensor:
    return pool._blocks["state"][:, pool._slots[rid]["main"].index]


A = list(range(20))


def test_a_later_prompt_restores_the_snapshot_at_its_kv_hit():
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _snapshot(pool, "a", A, 16, 2.0)

    assert _probe(pool, "b", A[:16] + [99, 98, 97], hit=16) == CachedPrefix("main", 16, 116)
    step, ctx = _step("b", 3), _ctx("b")
    assert pool.admit(step, ctx).ok
    pool.plan(step, ctx)
    assert pool._slots["b"]["main"].has_state
    assert bool((_state(pool, "b") == 2.0).all()), "the restore copied another state"
    pool.commit(step, ctx)
    assert not pool._snap_refs, "a restored snapshot is still held, so it can never be evicted"


def test_a_stream_that_holds_state_restores_nothing():
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    pool.ingest_request("b")
    step, ctx = _step("b", 4), _ctx("b")
    assert pool.admit(step, ctx).ok
    pool.commit(step, ctx)
    pool._kv.add("b", A)
    prefix = pool.cap_cached_prefix("b", NODE, WALK, CachedPrefix("main", 8, 8))
    assert prefix.tokens == 0, "a restore would overwrite the state the stream already built"


def test_apply_raises_for_a_length_the_pool_does_not_hold():
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _probe(pool, "b", A[:12], hit=8)
    with pytest.raises(RuntimeError, match="holds a snapshot of 8 tokens"):
        pool.apply_cached_prefix("b", NODE, WALK, None, CachedPrefix("main", 4, 4))


def test_a_declined_hit_gives_its_snapshot_back_and_restores_nothing():
    """A chunked row measured with no hit can find one at its first chunk; its
    chunks are cut from 0, so it applies a zero-token prefix."""
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _probe(pool, "b", A[:12], hit=8)

    pool.apply_cached_prefix("b", NODE, WALK, None, CachedPrefix("main", 0, 0))

    assert not pool._snap_refs, "the declined snapshot is still held"
    step, ctx = _step("b", 4), _ctx("b")
    assert pool.admit(step, ctx).ok
    assert not pool._restores, "a row running from token 0 restored a snapshot"


def test_a_full_set_evicts_the_oldest_snapshot_nothing_holds():
    pool = _pool(prefix_slots=2)
    held = _snapshot(pool, "a", A, 8, 1.0)
    _snapshot(pool, "c", [5] * 20, 8, 2.0)
    # b leases a@8, the oldest, so the next save takes c@8
    assert _probe(pool, "b", A[:12], hit=8).tokens == 8
    assert pool._reserve_snapshot() != held
    assert pool._snap_meta[held][0] in pool._snap_by_key
    assert len(pool._snap_by_key) == 1



@pytest.mark.parametrize("closed", [
    {"world_size": 2, "prefix_cache_tp": False}, {"prefix_cache": False}, {"prefix_slots": 0},
])
def test_snapshots_stay_off_and_unallocated_where_the_cache_cant_open(closed):
    pool = _pool(**closed)
    assert pool._kv is None, "a pool that can't restore keys snapshots"
    assert pool.block("state", 0).shape[0] == pool.config.max_slots, "allocated snapshot slots nothing can use"
    assert _pool()._kv is not None


def test_snapshots_open_above_one_rank_where_rank_0_decides_the_hits():
    pool = _pool(world_size=2)
    assert pool._kv is not None, "prefix_cache_tp leases each hit's snapshot from rank 0"
    assert pool.block("state", 0).shape[0] == pool.config.max_slots + 2


@pytest.mark.parametrize("placed", [False, True], ids=["unplaced", "placed"])
def test_a_pool_keeps_its_snapshots_beside_a_kv_pool_placed_over_its_ranks(placed, monkeypatch):
    """Placing the KV cache's positions over the ranks doesn't split a step, and here, over TP ranks alone, none
    splits. Only a node whose steps split refuses snapshots, at startup (`LinearAttnSpec.split_step_refusals`), so
    the pool keys its snapshots by a placed cache as by any other."""
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    tp = CommGroup(my_global_rank=0, my_group_rank=0, group_members=[0, 1])
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4 * PAGE, num_qo_heads=2, max_num_pages=8,
        page_size=PAGE, prefix_cache_tp=True, context_parallel=placed,
    )
    # what `KVManager.build` does first: TP placement shards heads over the TP ranks
    cfg.shard(2)
    kv = KVManager(
        cfg=cfg, name="kv", joint_comm_group=JointGroups(tp_group=tp, sp_group=CommGroup.trivial(), instance=tp),
        transfer_engine_info=None, device=torch.device("cpu"), dtype=torch.float32,
    )
    assert (kv.placement is not None) == placed
    pool = _build(RecurrentStateConfig(
        num_layers=2, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
        max_slots=4, prefix_slots=2, kv_cache="kv",
    ), world_size=2)
    pool.bind_kv(kv)
    assert pool._kv is kv and kv._snapshots == [pool], "the pool keys no snapshots by a placed cache"


def test_a_pool_keeps_snapshot_slots_only_for_a_cache_the_engine_opens():
    # its own cache would open, but the engine shuts it, as for a node whose other pool keeps no snapshots
    kv = _specs(0)["kv"]
    pool = RecurrentStatePool.build(
        RecurrentStateSpec(resource_key="state", nodes=set(kv.nodes), config=RecurrentStateConfig(
            num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
            max_slots=4, prefix_slots=2, kv_cache="kv",
        )),
        EngineResourceInfo(device=torch.device("cpu"), dependencies={"kv": kv}, prefix_caches=frozenset({"kv"})),
    )
    assert pool.block("state", 0).shape[0] == pool.config.max_slots, (
        "allocated snapshot slots for a pool the engine keeps shut"
    )


@pytest.mark.parametrize("override, refusal", [
    ({"prefix_slots": -1}, "prefix_slots must be an integer >= 0; got -1"),
    # the sink takes one slot, so no request would ever be admitted
    ({"max_slots": 1}, "max_slots=1"),
])
def test_a_slot_override_that_cannot_work_is_refused(override, refusal):
    with pytest.raises(ValueError, match=refusal):
        _specs(0)["state"].apply_yaml_overrides(**override)


def test_a_pool_too_small_for_one_requests_labels_is_refused():
    """A request holds a slot per label, so one usable slot never admits two."""
    with pytest.raises(ValueError, match="max_slots=2"):
        RecurrentStateConfig(
            num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
            max_slots=2, labels=("main", "fork"),
        )


@pytest.mark.parametrize("admitted", [False, True])
def test_removal_gives_back_the_lease_or_the_restore_its_plan_never_ran(admitted):
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _probe(pool, "b", A[:12], hit=8)
    if admitted:
        assert pool.admit(_step("b", 4), _ctx("b")).ok
    pool.remove_request("b")
    held = pool._leases or pool._restores or pool._admit_restores or pool._snap_refs or pool._keyed
    assert not held, "the snapshot is held for good"


def test_a_refused_admit_turns_the_restore_back_into_a_lease():
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _probe(pool, "b", A[:12], hit=8)
    step, ctx = _step("b", 4), _ctx("b")
    assert pool.admit(step, ctx).ok
    pool.rollback_admit(step, ctx)
    assert pool._leases["b"].tokens == 8 and not pool._restores
    assert pool.cap_cached_prefix("b", NODE, WALK, CachedPrefix("main", 8, 8)).tokens == 8
    assert pool._snap_refs == {pool._leases["b"].slot: 1}, "the re-probe took a second reference"


class _StubHit(StubResource):
    """A KV cache that holds the first ``length`` tokens of every prompt."""

    def __init__(self, length: int | None):
        self.length = length

    def resolve_cached_prefix(self, rid, node_name, graph_walk, inputs):
        return None if self.length is None else CachedPrefix("main", self.length, self.length)


def _runner(pool: RecurrentStatePool, hit: int | None) -> StepRunner:
    resources = {"kv": _StubHit(hit), "state": pool}
    return StepRunner(resources, node_resources={NODE: list(resources)})


@pytest.mark.parametrize("hit, agreed", [(19, 16), (15, 8), (7, 0)])
def test_the_agreed_prefix_is_the_longest_snapshot_under_the_kv_hit(hit, agreed):
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _snapshot(pool, "a", A, 16, 2.0)
    pool.ingest_request("b")
    pool._kv.add("b", A)
    prefix = _runner(pool, hit).resolve_cached_prefix("b", NODE, WALK, None)
    assert prefix == CachedPrefix("main", agreed, agreed), "a hit past every snapshot skips unrestored tokens"


def test_a_node_without_a_kv_answer_restores_nothing():
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    pool.ingest_request("b")
    pool._kv.add("b", A)
    assert _runner(pool, None).resolve_cached_prefix("b", NODE, WALK, None) is None
    assert "b" not in pool._leases


class _StubTransfer:
    """No transfer engine on CPU."""

    def __init__(self, *args, **kwargs):
        pass

    def remove_request(self, request_id):
        pass


class _Keyed(StubModel):
    """Keys ``main`` on ``kv`` from the prompt walk, decode extending it."""

    def preprocess_fingerprint(self):
        return "_Keyed"

    def kv_labels(self):
        return {"kv": {"main": KVLabel(
            growth=(("decode", "decode_loop"),), keys=PrefixKeys("text_inputs", (WALK,), growth=True),
        )}}

    def get_graph_walk_graphs(self):
        return {WALK: GraphNode(name="LLM", input_names=["text_inputs"], outputs=[])}


class _StubGDN(StubResource):
    """A linear-attention resource over the pool, which can't skip a prefix itself."""


def _specs(prefix_slots: int) -> dict[str, NodeResourceSpec]:
    state = RecurrentStateConfig(
        num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
        max_slots=4, prefix_slots=prefix_slots, kv_cache="kv",
    )
    return {
        # prefix_cache_tp, so the cache and its snapshots open above one rank too
        "kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=8,
            page_size=PAGE, prefix_cache_salt="a salt", prefix_cache_tp=True,
        )),
        "state": RecurrentStateSpec(resource_key="state", nodes={"LLM"}, config=state),
        # FlashInfer's kernels keep the state checkpoints these cases open caches over.
        # Under AUTO an AMD GPU picks AITER's, which refuse them, so the node stays shut
        # (test_the_engine_keeps_a_node_shut_over_a_resource_that_refuses_to_restore).
        "gdn": LinearAttnSpec(resource_key="gdn", nodes={"LLM"}, config=LinearAttnConfig(
            recurrent_state="state", variant=LinearAttnVariant.GDN, backend=LinearAttnBackend.FLASHINFER,
        )),
    }


def _open(monkeypatch, prefix_slots: int = 2, world_size: int = 1) -> Engine:
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    specs = _specs(prefix_slots)
    engine = make_engine(
        _resources={
            "kv": KVManager(cfg=specs["kv"].config, name="kv", joint_comm_group=None,
                            transfer_engine_info=None, device=torch.device("cpu")),
            "state": _build(specs["state"].config, world_size),
            "gdn": _StubGDN(),
        },
    )
    instance = {"LLM": world_size}
    opened = opening_prefix_caches(specs.values(), instance, checkpoint_named=False)
    engine._open_prefix_caches(specs, _Keyed(), instance, opened, None)
    return engine


@pytest.mark.parametrize("world_size", [1, 2])
def test_a_node_whose_pool_keeps_snapshots_opens_its_caches(monkeypatch, world_size):
    engine = _open(monkeypatch, world_size=world_size)
    assert engine._resources["kv"]._index is not None
    assert engine._resources["state"]._kv is engine._resources["kv"]
    assert WALK in engine._keyed_walks["LLM"]


def test_a_node_whose_pool_keeps_no_snapshots_opens_no_cache(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        engine = _open(monkeypatch, prefix_slots=0)
    assert engine._resources["kv"]._index is None, "a KV hit would skip tokens the GDN state never saw"
    assert "LLM" not in engine._keyed_walks
    assert "state on LLM" in caplog.text


def _kv_spec(key: str, nodes: set[str], **overrides) -> KVSpec:
    return KVSpec(resource_key=key, nodes=nodes, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=8,
        page_size=PAGE, prefix_cache_salt="a salt", **overrides,
    ))


def _pool_specs(
    nodes: set[str], kv_cache: str = "kv", prefix_slots: int = 2, suffix: str = "",
) -> list[NodeResourceSpec]:
    """A pool and the GDN resource over it, keyed ``state`` and ``gdn`` with ``suffix``."""
    return [
        RecurrentStateSpec(resource_key=f"state{suffix}", nodes=nodes, config=RecurrentStateConfig(
            num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
            max_slots=4, prefix_slots=prefix_slots, kv_cache=kv_cache,
        )),
        # pinned as in _specs: AUTO on an AMD GPU refuses the checkpoints
        LinearAttnSpec(resource_key=f"gdn{suffix}", nodes=nodes, config=LinearAttnConfig(
            recurrent_state=f"state{suffix}", variant=LinearAttnVariant.GDN, backend=LinearAttnBackend.FLASHINFER,
        )),
    ]


class _KeyedOn(_Keyed):
    def __init__(self, keys):
        self._keys = keys

    def kv_labels(self):
        return {key: super(_KeyedOn, self).kv_labels()["kv"] for key in self._keys}


# specs, the keyed caches, each local node's lockstep instance, and the caches that open here
_SHAPES = {
    "snapshots": ([_kv_spec("kv", {"LLM"}), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 1}, {"kv", "state"}),
    "no_prefix_slots": ([_kv_spec("kv", {"LLM"}), *_pool_specs({"LLM"}, prefix_slots=0)], {"kv"}, {"LLM": 1}, set()),
    "two_ranks": (
        [_kv_spec("kv", {"LLM"}, prefix_cache_tp=True), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 2}, {"kv", "state"},
    ),
    "two_ranks_without_prefix_cache_tp": (
        [_kv_spec("kv", {"LLM"}), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 2}, set(),
    ),
    "kv_not_opening": (
        [_kv_spec("kv", {"LLM"}, prefix_cache=False), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 1}, set(),
    ),
    "node_shared_by_two_caches": (
        [_kv_spec("kv", {"LLM"}), _kv_spec("kv2", {"LLM"}), *_pool_specs({"LLM"}, prefix_slots=0)],
        {"kv", "kv2"}, {"LLM": 1}, set(),
    ),
    "kv_cache_names_another_key": (
        [_kv_spec("kv", {"LLM"}), _kv_spec("kv2", {"LLM"}), *_pool_specs({"LLM"}, kv_cache="kv2")],
        {"kv", "kv2"}, {"LLM": 1}, {"kv", "kv2", "state"},
    ),
    # a drafter's pool beside the target's keeps no cache, so a hit would skip tokens it never saw: none opens
    "a_kv_pool_shut_beside_an_open_one": (
        [_kv_spec("kv", {"LLM"}), _kv_spec("draft", {"LLM"}, prefix_cache=False), *_pool_specs({"LLM"})],
        {"kv", "draft"}, {"LLM": 1}, set(),
    ),
    # the same with no recurrent pool to name the drafter as its peer: the shut pool alone shuts the node
    "a_kv_pool_shut_beside_an_open_one_and_no_pool": (
        [_kv_spec("kv", {"LLM"}), _kv_spec("draft", {"LLM"}, prefix_cache=False)],
        {"kv", "draft"}, {"LLM": 1}, set(),
    ),
    # the pool's cache is on a node another engine holds, so nothing here keys its snapshots
    "cross_engine_pool": (
        [_kv_spec("kv", {"Y"}), _kv_spec("kv2", {"X"}), *_pool_specs({"X"})], {"kv2"}, {"X": 1}, set(),
    ),
    # B's pool keeps no snapshots, which shuts kv, so A's pool keeps none either, and kv2 beside it stays shut
    "a_cache_shut_beside_a_pool_its_cache_closed": (
        [_kv_spec("kv", {"A", "B"}), _kv_spec("kv2", {"A"}), *_pool_specs({"A"}),
         *_pool_specs({"B"}, prefix_slots=0, suffix="_b")],
        {"kv", "kv2"}, {"A": 1, "B": 1}, set(),
    ),
}


@pytest.mark.parametrize(("specs", "keyed", "instance", "opens"), _SHAPES.values(), ids=_SHAPES.keys())
def test_the_engine_opens_the_caches_the_startup_rule_opens(monkeypatch, specs, keyed, instance, opens):
    """The conductor's routing and the data worker read the rule, so a cache the
    engine kept shut would be mirrored and hashed for hits nothing serves."""
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    by_key = {spec.resource_key: spec for spec in specs}
    local = [spec for spec in specs if not spec.nodes.isdisjoint(instance)]
    # as Engine.load_model evaluates it, once, for the builds and for opening
    rule = opening_prefix_caches(specs, instance, checkpoint_named=False)
    engine = make_engine()
    for spec in local:
        size = min(instance[node] for node in spec.nodes & instance.keys())
        if isinstance(spec, KVSpec):
            engine._resources[spec.resource_key] = KVManager(
                cfg=spec.config, name=spec.resource_key, joint_comm_group=None,
                transfer_engine_info=None, device=torch.device("cpu"),
            )
        elif isinstance(spec, RecurrentStateSpec):
            tp = CommGroup(my_global_rank=0, my_group_rank=0, group_members=list(range(size)))
            group = JointGroups(tp_group=tp, sp_group=CommGroup.trivial(), instance=tp) if size > 1 else None
            engine._resources[spec.resource_key] = RecurrentStatePool.build(spec, EngineResourceInfo(
                device=torch.device("cpu"), joint_comm_group=group,
                dependencies={dep: by_key[dep] for dep in spec.depends_on()},
                prefix_caches=rule,
            ))
        else:
            engine._resources[spec.resource_key] = _StubGDN()
    engine._open_prefix_caches(by_key, _KeyedOn(keyed), instance, rule, None)
    opened = {
        key for key, resource in engine._resources.items()
        if (isinstance(resource, KVManager) and resource._index is not None)
        or (isinstance(resource, RecurrentStatePool) and resource._kv is not None)
    }
    assert opened == rule & engine._resources.keys()
    assert opened == opens


def test_a_keyed_node_loads_with_a_recurrent_pool_and_the_resource_over_it():
    specs = _specs(prefix_slots=0)
    assert not list(_unskippable_resources(list(specs.values()), _Keyed())), (
        "a recurrent pool and the resource over it were refused, though the pool restores from snapshots"
    )


def _seed(prefill_rewrites: bool) -> RecurrentStateSpec:
    """The pool the contract builds for a Value beside `_specs`'s, which nothing updates (MTP's draft seed): with
    ``prefill_rewrites`` each prompt's last step writes it whole, so a hit restores nothing of it."""
    from mstar.engine.state import Entry, TensorType, Value
    from mstar.engine.state.adapters import build_specs

    seed = Value("seed", nodes={"LLM"}, layers=frozenset({0}), prefill_rewrites=prefill_rewrites,
                 entry=Entry(tensors={"token": TensorType((), dtype=torch.long)}))
    (spec,) = build_specs([seed])
    assert isinstance(spec, RecurrentStateSpec) and spec.config.prefill_rewrites == prefill_rewrites
    return spec


@pytest.mark.parametrize("prefill_rewrites", [True, False])
def test_a_value_each_prompt_rewrites_keeps_no_cache_shut(prefill_rewrites):
    """A pool without snapshots keeps every cache on its node shut and refuses a keyed node at load: a hit would skip
    tokens its state saw. A Value that declares ``prefill_rewrites`` needs nothing restored, so the node's caches
    open beside it and the node loads."""
    specs = {**_specs(prefix_slots=2), "seed": _seed(prefill_rewrites)}
    assert specs["seed"].restores_prefix is not prefill_rewrites
    opened = opening_prefix_caches(specs.values(), {"LLM": 1}, checkpoint_named=False)
    problems = list(_unskippable_resources(list(specs.values()), _Keyed()))
    if prefill_rewrites:
        assert opened == {"kv", "state"}
        assert not problems
    else:
        assert opened == set(), "a hit would skip the steps that wrote the seed"
        assert len(problems) == 1 and "'seed' cannot serve a request" in problems[0], problems


def test_a_short_conv_value_keeps_its_own_snapshots_keyed_by_the_array_over_its_layers():
    """A `ShortConv`'s caller writes the Value's blocks, so its kernels write the snapshots too (Inkling 2's SCONV):
    the pool keys them by the paged array over its own layers, not a drafter's beside it, whose pages it still places
    its snapshots on, its cache opens, and the keyed node loads with no resource over the pool."""
    from mstar.engine.state import Array, Attend, Causal, Entry, KVEntry, Read, ShortConv, TensorType, Value
    from mstar.engine.state.adapters import build_specs

    def paged(name: str, layers: set[int]) -> Array:
        return Array(name, nodes={"LLM"}, layers=frozenset(layers), entry=KVEntry(heads=1, head_dim=8), max_len=64,
                     reads={f"{name}_attn": Read(mask=Causal(), op=Attend(q_heads=1))})

    conv = Value("conv", nodes={"LLM"}, layers=frozenset({0, 1}),
                 updates={"short": ShortConv(kernel=4, writes_snapshots=True)},
                 entry=Entry({"conv": TensorType((1, 4, 8), dtype=torch.bfloat16)}))
    specs = {spec.resource_key: spec for spec in build_specs([paged("kv", {0, 1}), paged("draft", {0}), conv])}
    assert specs["conv"].config.kv_cache == "kv" and specs["conv"].writes_prefix_snapshots
    assert specs["conv"].config.kv_peers == ("draft",)
    specs["conv"].config.prefix_slots = 2
    assert {"kv", "draft", "conv"} <= opening_prefix_caches(specs.values(), {"LLM": 1}, checkpoint_named=True)
    assert not list(_unskippable_resources(list(specs.values()), _Keyed()))


@pytest.mark.parametrize("fields, cause", [
    ({"max_len": 4, "rewritable": False}, "only a Value"),
    ({"updates": "conv"}, "an update reads the version before it"),
    ({"largest": {"n": 2}}, "a sized Value"),
])
def test_prefill_rewrites_is_refused_where_a_hit_would_need_the_skipped_steps(fields, cause):
    from mstar.engine.state import Array, CausalConv, Entry, Size, TensorType

    tensors = {"conv": TensorType((4, 3), dtype=torch.float32)}
    if "largest" in fields:
        tensors = {"conv": TensorType((Size("n"), 3), dtype=torch.float32)}
    if "updates" in fields:
        fields = {**fields, "updates": {"conv": CausalConv()}}
    declared = {"max_len": 1, "rewritable": True, **fields}
    with pytest.raises(ValueError, match=cause):
        Array("seed", nodes={"LLM"}, layers=frozenset({0}), entry=Entry(tensors=tensors), prefill_rewrites=True,
              **declared)


def test_prefill_rewrites_value_refuses_mid_prefill_read():
    """A prefill_rewrites Value is written by a prompt's last step, so a read on a row still mid-prefill
    (in ``chunk_tokens_after``) is refused rather than reading stale or zeroed state."""
    from mstar.engine.state import ArrayStep, Entry, TensorType, Value
    from mstar.engine.state.adapters import build_specs, node_handles
    from mstar.model.submodule_base import SubmoduleStep

    seed = Value("seed", nodes={"LLM"}, layers=frozenset({0}), prefill_rewrites=True,
                 entry=Entry(tensors={"token": TensorType((), dtype=torch.long)}))
    (spec,) = build_specs([seed])
    pool = RecurrentStatePool(torch.device("cpu"), spec.config, name="seed")
    handle = node_handles(SimpleNamespace(declare_state=lambda: [seed]), "LLM", {"seed": pool})["seed"]

    step = SubmoduleStep(segments=[Segment("r", "main", 2)], state={"seed": ArrayStep()})
    step.set_ctx(StepContext(request_ids=("r",), graph_walk="prefill_text", slot=0, capture=False,
                             chunk_tokens_after={"r": 4}))
    handle.begin_step(step)
    with pytest.raises(ValueError, match="mid-prefill"):
        handle.read(0)
    handle.end_step(step)

    step2 = SubmoduleStep(segments=[Segment("r", "main", 1)], state={"seed": ArrayStep()})
    step2.set_ctx(StepContext(request_ids=("r",), graph_walk="decode", slot=0, capture=False))
    pool.ingest_request("r", None)
    rstep = RecurrentStep(segments=(Segment("r", "main", 1),))
    pool.admit(rstep, step2.ctx)
    pool.plan(rstep, step2.ctx)
    handle.begin_step(step2)
    assert handle.read(0).fields["token"].shape == (1,)
    handle.end_step(step2)


def test_a_keyed_node_refuses_a_pool_whose_backend_writes_no_snapshots():
    class _NoSnapshotsLinearAttnSpec(LinearAttnSpec):
        @property
        def writes_prefix_snapshots(self) -> bool:
            return False

    specs = _specs(prefix_slots=2)
    specs["gdn"] = _NoSnapshotsLinearAttnSpec(resource_key="gdn", nodes={"LLM"}, config=LinearAttnConfig(
        recurrent_state="state", variant=LinearAttnVariant.MAMBA2,
    ))
    problems = list(_unskippable_resources(list(specs.values()), _Keyed()))
    assert problems and "'state' cannot serve a request" in problems[0], problems

    mamba_specs = _specs(prefix_slots=2)
    mamba_specs["gdn"] = LinearAttnSpec(resource_key="gdn", nodes={"LLM"}, config=LinearAttnConfig(
        recurrent_state="state", variant=LinearAttnVariant.MAMBA2,
    ))
    assert list(_unskippable_resources(list(mamba_specs.values()), _Keyed())) == []


# an undeclared dependency is reported by `spec_dependency_problems`, and mustn't crash this check
@pytest.mark.parametrize("depends_on", [set(), {"kv"}, {"undeclared"}])
def test_a_keyed_node_still_refuses_a_resource_that_cant_skip_a_prefix(depends_on):
    class _Unskippable(NodeResourceSpec):
        @property
        def resource_class(self):
            return _StubGDN

        def depends_on(self):
            return depends_on

    specs = [*_specs(prefix_slots=2).values(), _Unskippable(resource_key="other", nodes={"LLM"})]
    problems = list(_unskippable_resources(specs, _Keyed()))
    assert problems and "'other' cannot serve a request" in problems[0], problems


def _prefill(pool: RecurrentStatePool, rid: str, tokens: list[int], hit: int | None) -> RecurrentStep:
    """Probe and admit a prompt's prefill: a KV cache holding ``hit`` tokens, or none."""
    if hit is None:
        pool.ingest_request(rid)
        pool._kv.add(rid, tokens)
        pool.resolve_cached_prefix(rid, NODE, WALK, None)
        restored = 0
    else:
        restored = _probe(pool, rid, tokens, hit).tokens
    step = _step(rid, len(tokens) - restored)
    assert pool.admit(step, _ctx(rid)).ok
    return step


def _kept(pool: RecurrentStatePool) -> dict[int, int]:
    """Boundary -> offset into the row, for every snapshot slot admit reserved."""
    return {key[2]: write.offset for key, write in pool._snap_writes.items()}


@pytest.mark.parametrize("length, kept", [(19, {16: 16}), (16, {12: 12}), (8, {4: 4}), (4, {})])
def test_a_prefill_from_token_0_keeps_its_last_boundary(length, kept):
    """A page-aligned prompt keeps the page before its end: a resend's KV hit stops there."""
    pool = _pool()
    _prefill(pool, "a", A[:length], hit=None)
    assert _kept(pool) == kept


def test_a_prefill_from_a_restored_boundary_keeps_its_last():
    pool = _pool(prefix_slots=3)
    _snapshot(pool, "a", A, 8, 1.0)
    _prefill(pool, "b", A[:19], hit=8)
    assert _kept(pool) == {16: 8}


@pytest.mark.parametrize("hit", [12, 14])
def test_a_prefill_whose_kv_hit_runs_past_its_snapshot_keeps_the_hit_end_too(hit):
    """Without the KV hit's end, a prefix that many prompts share is never restored, since
    each prompt's last boundary lies past the shared prefix. A hit can end inside a page, at
    an image's end, where no page's key names the state, so the prefill keeps the page boundary
    under the hit's end."""
    pool = _pool(prefix_slots=3)
    _snapshot(pool, "a", A, 4, 1.0)
    _prefill(pool, "b", A[:19], hit=hit)
    assert _kept(pool) == {12: 8, 16: 12}


def test_a_prefill_past_the_largest_bucket_keeps_its_boundaries_on_a_wider_checkpoint_interval():
    """An eager step writes the checkpoint buffer the captured steps share, and one checkpoint per
    page would outgrow it (512 MiB at 32K tokens on Qwen3.5-9B)."""
    pool = _pool(prefix_slots=3)
    pool.build_accelerator_graph_buffers([], max_bs=1, max_seq_len=8)
    _snapshot(pool, "a", list(range(30)), 4, 1.0)
    step = _prefill(pool, "b", list(range(30)), hit=26)
    pool.plan(step, _ctx("b"))
    assert pool.addressing().snapshot_every == 8, "the step checkpoints more often than the shared buffer holds"
    assert _kept(pool) == {20: 16, 28: 24}


def test_a_prefill_keeps_no_boundary_a_snapshot_already_holds():
    pool = _pool(prefix_slots=3)
    _snapshot(pool, "a", A, 16, 1.0)
    free = len(pool._snap_free)
    _prefill(pool, "b", A[:19], hit=None)
    assert not pool._snap_writes and len(pool._snap_free) == free, "a duplicate evicted a snapshot"


@pytest.mark.parametrize("caller", [False, True], ids=["backend", "caller"])
def test_a_prefill_hands_its_kept_states_to_the_backend_and_commit_files_them(caller):
    """Where the model's own kernels write the snapshots (`caller_snapshots`, a `ShortConv`'s), the targets also go to
    the device, two a row, the rest (0, 0, the sink)."""
    pool = _pool(caller=caller)
    step = _prefill(pool, "a", A[:19], hit=None)
    pool.plan(step, _ctx("a"))
    slot = pool._snap_writes[("a", "main", 16)].slot
    assert pool.addressing().snapshots == (SnapshotTarget(0, 16, slot),)
    assert pool.addressing().snapshot_every == PAGE
    rows = pool.addressing().snapshot_rows
    assert (rows.tolist() == [[0, 16, slot], [0, 0, pool.pad_index]]) if caller else rows is None
    pool.commit(step, _ctx("a"))
    assert pool._snap_by_key[pool._kv.chain_key("a", "main", 4)] == slot
    assert pool._slots["a"]["main"].tokens == 19, "later boundaries would be placed from the wrong length"


def _chunks(pool: RecurrentStatePool, rid: str, tokens: list[int], spans: list[int]) -> None:
    """Prefill ``tokens`` from token 0 in chunks of ``spans``, each its own step."""
    pool.ingest_request(rid)
    pool._kv.add(rid, tokens)
    pool.resolve_cached_prefix(rid, NODE, WALK, None)
    left = sum(spans)
    for span in spans:
        left -= span
        step, ctx = _step(rid, span), _ctx(rid, left)
        assert pool.admit(step, ctx).ok
        pool.plan(step, ctx)
        pool.commit(step, ctx)


def test_a_chunked_prompt_keeps_its_last_boundary_so_a_resend_restores_past_its_first_chunk():
    """A step budget cuts a long prompt into chunks. With only the first chunk's boundary kept,
    every resend restores there and runs the rest of the prompt again."""
    pool = _pool(prefix_slots=3)
    _chunks(pool, "a", A[:19], [8, 11])
    assert _probe(pool, "b", A[:19], hit=16).tokens == 16
    assert pool.chunk_alignment == PAGE, "the scheduler would cut chunks off the page grid"
    # a request the KV cache doesn't key keeps no snapshot at its chunk ends, so they can fall anywhere
    pool.ingest_request("plain")
    pool.resolve_cached_prefix("plain", NODE, WALK, None)
    assert pool.aligns_chunks("b") and not pool.aligns_chunks("plain")


def test_a_later_chunk_makes_the_earlier_chunks_snapshot_the_first_to_evict():
    """Two snapshots a chunked prompt would hold half as many prompts as slots, and a resend
    cycle longer than the slots then restores nothing."""
    pool = _pool(prefix_slots=4)
    prompts = {"x": (A[:19], [8, 11]), "y": (list(range(100, 119)), [8, 11]),
               "z1": (list(range(200, 219)), [19]), "z2": (list(range(300, 319)), [19])}
    for rid, (tokens, spans) in prompts.items():
        _chunks(pool, rid, tokens, spans)
        pool.remove_request(rid)
    assert _probe(pool, "b", A[:19], hit=16).tokens == 16


def test_an_earlier_chunks_snapshot_still_serves_a_prompt_that_shares_only_that_chunk():
    """A later chunk makes the earlier chunk's snapshot the first to evict once it files, not as it
    reserves: with every slot a prompt's, the earlier one would be the only candidate, and a prompt
    sharing just the first chunk (a long system prompt) would restore nothing."""
    pool = _pool(prefix_slots=3)
    for rid, tokens in {"p": range(100, 119), "q": range(200, 219), "r": range(300, 319)}.items():
        _chunks(pool, rid, list(tokens), [19])
        pool.remove_request(rid)
    _chunks(pool, "x", A[:19], [8, 11])
    pool.remove_request("x")
    assert _probe(pool, "b", A[:12] + [99] * 7, hit=12).tokens == 8


def test_a_chunk_of_one_page_keeps_its_end_so_a_budget_of_a_page_still_keeps_snapshots():
    """A chunk with more of its prompt to come keeps the boundary at its end; the page before
    its last token, which a resend of the whole prompt runs again, is what a prompt's last chunk keeps."""
    pool = _pool(prefix_slots=4)
    _chunks(pool, "a", A[:19], [PAGE] * 4 + [3])
    assert _probe(pool, "b", A[:19], hit=16).tokens == 16
    assert [reply for _, reply in pool._snap_meta.values()] == [True, True, True, False], (
        "each chunk's snapshot should make the one before it the first to evict"
    )


@pytest.mark.parametrize("caller", [False, True], ids=["backend", "caller"])
def test_snapshots_sit_where_every_kv_pool_on_the_node_ends_a_page(caller):
    """Inkling 2's shipped pages: 320 tokens for the target's KV, 128 for the drafter's beside it. A hit skips its
    tokens in both, so the length they agree on ends a page of each only every 640 tokens. Snapshots on the target's
    pages alone would keep a 1000-token prompt at 960, past the 896 the drafter holds, and its resend would restore
    nothing."""
    config = RecurrentStateConfig(
        num_layers=2, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
        max_slots=4, prefix_slots=2, kv_cache="kv", kv_peers=("draft",), caller_snapshots=caller,
    )
    assert RecurrentStateSpec(resource_key="state", nodes={NODE}, config=config).depends_on() == {"kv", "draft"}
    pool = RecurrentStatePool(torch.device("cpu"), config, name="state")
    pool.bind_dependencies({"kv": _StubChains(320), "draft": _StubChains(128)})
    tokens = list(range(1000))
    step = _prefill(pool, "a", tokens, hit=None)
    assert _kept(pool) == {640: 640}
    pool.plan(step, _ctx("a"))
    assert pool.addressing().snapshot_every == 640
    pool.commit(step, _ctx("a"))
    pool.ingest_request("b")
    pool._kv.add("b", tokens)
    resources = {"kv": _StubHit(960), "draft": _StubHit(896), "state": pool}
    agreed = StepRunner(resources, node_resources={NODE: list(resources)}).resolve_cached_prefix("b", NODE, WALK, None)
    assert agreed.tokens == 640, "the resend restores no snapshot both KV pools can serve"
    assert pool.chunk_alignment == 640, "the scheduler would cut chunks off the grid both pools' pages share"


def test_snapshots_sit_where_a_hit_on_every_group_of_each_kv_pool_ends():
    """A KV pool that keeps windows in 64-token pages beside its 184-token ones serves a hit only where both end,
    every 1,472 tokens (`KVManager.hit_unit`). Snapshots on the 184-token pages kept a 1,800-token prompt at 1,656,
    and its first resend, which both pools could serve to 1,472, restored nothing."""
    config = RecurrentStateConfig(
        num_layers=2, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
        max_slots=4, prefix_slots=2, kv_cache="kv", kv_peers=("draft",),
    )
    pool = RecurrentStatePool(torch.device("cpu"), config, name="state")
    pool.bind_dependencies({"kv": _StubChains(184, unit=1472), "draft": _StubChains(184, unit=1472)})
    tokens = list(range(1800))
    step = _prefill(pool, "a", tokens, hit=None)
    assert _kept(pool) == {1472: 1472}
    pool.plan(step, _ctx("a"))
    pool.commit(step, _ctx("a"))
    pool.ingest_request("b")
    pool._kv.add("b", tokens)
    resources = {"kv": _StubHit(1472), "draft": _StubHit(1472), "state": pool}
    agreed = StepRunner(resources, node_resources={NODE: list(resources)}).resolve_cached_prefix("b", NODE, WALK, None)
    assert agreed.tokens == 1472, "the first resend restores no snapshot the KV pools can serve"


def test_a_chunk_that_starts_off_the_page_grid_keeps_no_boundary():
    """Its checkpoints fall a page apart from where it starts, so none is on a page."""
    pool = _pool(prefix_slots=3)
    _chunks(pool, "a", A[:19], [7])
    step = _step("a", 12)
    assert pool.admit(step, _ctx("a")).ok
    assert not pool._snap_writes


@pytest.mark.parametrize("release", ["rollback", "removal"])
def test_a_prefill_that_never_commits_gives_its_snapshot_slots_back(release):
    """A forward that raises gets neither commit nor rollback, only the request's removal.
    Each path returns what admit reserved, or prefix reuse stops once every slot is gone."""
    pool = _pool()
    pool.ingest_request("a")
    pool._kv.add("a", A[:19])
    pool.resolve_cached_prefix("a", NODE, WALK, None)
    step, ctx = _step("a", 19), _ctx("a")
    assert pool.admit(step, ctx).ok
    if release == "rollback":
        pool.rollback_admit(step, ctx)
    else:
        pool.plan(step, ctx)
        pool.remove_request("a")
    assert not pool._snap_writes and len(pool._snap_free) == 2


def _decode(pool: RecurrentStatePool, rid: str, steps: int, value: float = 0.0) -> None:
    """Run ``steps`` one-token steps, each leaving ``value`` in the request's state."""
    for _ in range(steps):
        step, ctx = _step(rid, 1), _ctx(rid)
        assert pool.admit(step, ctx).ok
        pool.plan(step, ctx)
        _state(pool, rid).fill_(value)
        pool.commit(step, ctx)


def _reply(pool: RecurrentStatePool, rid: str = "a") -> None:
    """Prefill a 3-token prompt, then have the KV chain key the reply's ids up to token 16."""
    step = _prefill(pool, rid, A[:3], hit=None)
    pool.commit(step, _ctx(rid))
    pool._kv.add(rid, A[:16])


def test_a_decode_step_onto_a_page_boundary_saves_its_state():
    pool = _pool()
    _reply(pool)
    _decode(pool, "a", 1, value=3.0)
    decode = pool._decode[("a", "main")]
    assert decode.tokens == 4 and decode.key == pool._kv.chain_key("a", "main", 1)
    assert pool._snap_by_key[decode.key] == decode.slot
    assert bool((pool._blocks["state"][:, decode.slot] == 3.0).all()), "the snapshot is not the state at 4"


def test_a_decode_on_a_walk_the_kv_cache_doesnt_key_saves_no_snapshot():
    """Above one rank, or under MTP, the KV cache keys no reply: a decode snapshot would never be
    filed, and would only push a prompt's out of the pool."""
    pool = _pool()
    _reply(pool)
    step = _step("a", 1)
    ctx = StepContext(request_ids=("a",), graph_walk="decode", slot=0, capture=False)
    assert pool.admit(step, ctx).ok
    pool.plan(step, ctx)
    pool.commit(step, ctx)
    assert not pool._decode and len(pool._snap_free) == 2


def test_a_step_that_repeats_snapshots_the_length_its_replays_reach():
    """One host step stands for five decode iterations: the state it leaves covers
    3 + 5 tokens, so its snapshot is the second page's, not the first's."""
    pool = _pool()
    _reply(pool)
    step, ctx = _step("a", 1), _ctx("a")
    ctx.repeats = 5
    assert pool.admit(step, ctx).ok
    pool.plan(step, ctx)
    pool.commit(step, ctx)
    decode = pool._decode[("a", "main")]
    assert decode.tokens == 8 and decode.key == pool._kv.chain_key("a", "main", 2)


def test_a_run_ends_on_the_next_page_boundary_while_snapshots_are_on():
    """A replay can't stop to copy the state mid-run, so a run that crossed a
    boundary would skip that page's snapshot. A walk the KV cache doesn't key
    (a verify step's, whose keys stop at the prompt) snapshots nothing, so its
    runs aren't cut."""
    pool = _pool()
    _reply(pool)
    assert pool.max_repeats(_step("a", 1), _ctx("a")) == 1  # at 3 of a 4-token page
    unkeyed = StepContext(request_ids=("a",), graph_walk="decode", slot=0, capture=False)
    assert pool.max_repeats(_step("a", 1), unkeyed) == ANY_REPEATS
    _decode(pool, "a", 1)
    assert pool.max_repeats(_step("a", 1), _ctx("a")) == PAGE


def test_a_decode_snapshot_is_filed_once_the_chain_keys_its_page():
    pool = _pool()
    _reply(pool)
    pool._kv.add("a", A[:3])  # the reply's ids haven't reached the chain
    _decode(pool, "a", 1)
    assert ("a", "main") in pool._unkeyed and not pool._snap_by_key
    pool._kv.add("a", A[:16])
    _decode(pool, "a", 1)
    assert not pool._unkeyed and pool._decode[("a", "main")].key in pool._snap_by_key


def test_a_decode_that_crosses_a_boundary_replaces_the_previous_decode_snapshot():
    pool = _pool()
    _reply(pool)
    _decode(pool, "a", 1)
    previous = pool._decode[("a", "main")]
    _decode(pool, "a", 4)
    assert previous.key not in pool._snap_by_key, "a reply keeps a snapshot per page and fills the pool"
    assert pool._decode[("a", "main")].tokens == 8
    assert len(pool._snap_free) == 1


def test_a_replaced_decode_snapshot_a_probe_holds_stays_filed():
    pool = _pool()
    _reply(pool)
    _decode(pool, "a", 1)
    previous = pool._decode[("a", "main")]
    assert _probe(pool, "b", A[:8], hit=4).tokens == 4
    _decode(pool, "a", 4)
    assert pool._snap_by_key[previous.key] == previous.slot, "a lease lost the snapshot it holds"


def test_removal_frees_an_unfiled_decode_snapshot_and_keeps_a_filed_one():
    pool = _pool()
    for rid in ("a", "b"):
        _reply(pool, rid)
    pool._kv.add("b", A[:3])
    _decode(pool, "a", 1)
    _decode(pool, "b", 1)
    filed = pool._decode[("a", "main")].key
    pool.remove_request("a")
    pool.remove_request("b")
    assert pool._snap_by_key.keys() == {filed}, "a finished reply left no snapshot for its next turn"
    assert not pool._decode and not pool._unkeyed and len(pool._snap_free) == 1


def test_a_decode_snapshot_the_chain_never_keys_leaves_the_one_it_replaces_filed():
    """The step speculated past a reply's last token can end a page, and its token never
    reaches the chain."""
    pool = _pool()
    _reply(pool)
    _decode(pool, "a", 1)
    previous = pool._decode[("a", "main")]
    pool._kv.add("a", A[:7])
    _decode(pool, "a", 4)
    pool.remove_request("a")
    assert pool._snap_by_key.get(previous.key) == previous.slot, "the reply's snapshot went with the wasted step"
    assert len(pool._snap_free) == 1


def test_a_restored_request_places_its_decode_boundaries_from_the_restored_length():
    pool = _pool(prefix_slots=3)
    _snapshot(pool, "a", A, 8, 1.0)
    step = _prefill(pool, "b", A[:10], hit=8)
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    _decode(pool, "b", 2)
    decode = pool._decode[("b", "main")]
    assert decode.tokens == 12 and decode.key == pool._kv.chain_key("b", "main", 3), "keyed by a page it never reached"


def test_a_restore_makes_its_snapshot_the_newest_to_evict():
    pool = _pool(prefix_slots=3)
    restored = _snapshot(pool, "a", A, 8, 1.0)
    older = _snapshot(pool, "c", [5] * 20, 8, 2.0)
    _snapshot(pool, "d", [6] * 20, 8, 3.0)
    step = _prefill(pool, "b", A[:10], hit=8)
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    assert pool._reserve_snapshot() == older, "eviction took a snapshot a request just restored"


def test_a_decode_never_evicts_the_snapshot_a_prompt_restored_in_the_same_step():
    pool = _pool(prefix_slots=2)
    _reply(pool, "r")
    restored = _snapshot(pool, "a", A, 8, 1.0)
    _snapshot(pool, "c", [5] * 20, 8, 2.0)
    _probe(pool, "b", A[:10], hit=8)
    step = RecurrentStep(segments=(Segment("b", "main", 2), Segment("r", "main", 1)))
    ctx = StepContext(request_ids=("b", "r"), graph_walk=WALK, slot=0, capture=False)
    assert pool.admit(step, ctx).ok
    pool.plan(step, ctx)
    pool.commit(step, ctx)
    filed = (pool._kv.chain_key("a", "main", 2), False)
    assert pool._snap_meta.get(restored) == filed, "r's decode evicted b's restore"


def test_a_commit_above_one_rank_takes_no_snapshot_slot_so_a_lease_beside_it_cant_split_the_ranks():
    """Rank 0 leases the next step's snapshot while a step commits, and a follower adopts it later.
    A commit that evicted for a short keyed row ending a page would pass over rank 0's leased
    snapshot and take the follower's, whose adopt would then find it gone."""
    ranks = [_pool(world_size=2), _pool(world_size=2)]
    for pool in ranks:
        _reply(pool, "r")
        _snapshot(pool, "a", A, 8, 1.0)
        _snapshot(pool, "c", [5] * 20, 8, 2.0)
    leased = ranks[0]._snap_by_key[ranks[0]._kv.chain_key("a", "main", 2)]
    for rank, pool in enumerate(ranks):
        step, ctx = _step("r", 1), _ctx("r")  # 3 + 1 tokens, onto the first page's end
        assert pool.admit(step, ctx).ok
        pool.plan(step, ctx)
        if rank == 0:
            with pool._lock:
                pool._take_snapshot("b", "main", [pool._kv.chain_key("a", "main", 2)], 8)
        pool.commit(step, ctx)
    assert ranks[0]._snap_by_key == ranks[1]._snap_by_key, "the ranks' commits filed apart"
    assert ranks[0]._snap_free == ranks[1]._snap_free
    assert ranks[0]._snap_by_key[ranks[0]._kv.chain_key("a", "main", 2)] == leased


def _answered(pool: RecurrentStatePool, rid: str, prompt: list[int], reply: list[int]) -> None:
    """Prefill ``prompt``, decode ``reply`` with the KV chain keying it, and finish the request."""
    step = _prefill(pool, rid, prompt, hit=None)
    pool.plan(step, _ctx(rid))
    pool.commit(step, _ctx(rid))
    pool._kv.add(rid, prompt + reply)
    _decode(pool, rid, len(reply))
    pool.remove_request(rid)


def test_a_full_pool_keeps_a_prompt_per_slot_though_every_reply_files_a_snapshot():
    """Three answered requests file six snapshots into four slots; every prompt still resends
    from its snapshot."""
    pool = _pool(prefix_slots=4)
    prompts = [[100 * i + j for j in range(12)] for i in range(3)]
    for i, prompt in enumerate(prompts):
        _answered(pool, f"p{i}", prompt, [100 * i + 50 + j for j in range(4)])
    for i, prompt in enumerate(prompts):
        assert _probe(pool, f"again{i}", prompt, hit=8).tokens == 8, f"prompt {i}'s snapshot was evicted for a reply's"


def test_a_prompt_filed_where_a_replaced_reply_snapshot_was_is_evicted_after_the_newer_reply():
    """A reply's snapshot that a newer one replaced leaves nothing marking its
    slot a reply's for a prompt's snapshot filed there next."""
    pool = _pool(prefix_slots=2)
    _reply(pool, "r")
    _decode(pool, "r", 5)  # files a snapshot at 4, then one at 8 that replaces it
    newer = pool._decode[("r", "main")].slot
    _snapshot(pool, "a", [5] * 20, 8, 1.0)
    assert pool._reserve_snapshot() == newer, "eviction took a prompt's snapshot for a reply's"


def test_a_reply_snapshot_that_served_a_prompt_is_kept_like_a_prompts():
    pool = _pool(prefix_slots=2)
    _reply(pool, "r")
    _decode(pool, "r", 1)
    served = pool._decode[("r", "main")]
    pool.remove_request("r")
    step = _prefill(pool, "b", A[:6], hit=4)
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    pool.remove_request("b")
    # a newer reply crosses two pages, so the full pool evicts once
    _answered(pool, "s", [7, 7, 7], [8] * 5)
    assert pool._snap_by_key.get(served.key) == served.slot, "a reply's snapshot that a prompt restored went first"


class _StubKeyedWalks:
    """The pool's answer for the walks its KV cache keys."""

    def __init__(self, walks):
        self.walks = frozenset(walks)

    def keyed_walks(self, label):
        return self.walks


def _gdn() -> tuple[GDNManager, list[tuple]]:
    """A GDN backend over a pool whose KV cache keys `WALK`, recording each wrapper plan."""
    gdn = GDNManager(
        config=LinearAttnConfig(
            recurrent_state="state", variant=LinearAttnVariant.GDN, splits=(CombinedSplit("mixed", (WALK,)),),
        ),
        geometry=DeltaNetGeometry(num_k_heads=1, num_v_heads=1, head_k_dim=2, head_v_dim=2, conv_kernel_size=2),
        num_layers=1, state_dtype=torch.float32, has_sink=True, device=torch.device("cpu"),
        kernels=FlashInferGDNKernels(sm_scale=None, qk_l2norm=True, has_sink=True),
    )
    gdn.bind_dependencies({"state": _StubKeyedWalks({WALK})})
    gdn.build_accelerator_graph_buffers([], max_bs=1, max_seq_len=8 * PAGE)
    plans: list[tuple] = []
    gdn._get_wrapper = lambda *args, **kwargs: SimpleNamespace(plan=lambda *plan: plans.append(plan))
    return gdn, plans


def _plan_gdn(gdn: GDNManager, walk: str, span: int, snapshots=(), captured: bool = False) -> None:
    addressing = RecurrentAddressing(
        slot_indices=torch.zeros(1, dtype=torch.int32), has_state=torch.zeros(1, dtype=torch.bool), num_rows=1,
        host_slot_indices=(0,), host_has_state=(False,), snapshots=snapshots, snapshot_every=PAGE,
    )
    lease = SimpleNamespace(bucket=SimpleNamespace(graph_walk=walk)) if captured else None
    ctx = SimpleNamespace(force_prefill=False, slot_lease=lease, graph_walk=walk)
    gdn._build_plan("main", [Segment("a", "main", span)], addressing, ctx)


def test_a_graph_for_a_walk_the_kv_cache_doesnt_key_writes_no_checkpoints():
    """Such a walk keeps no snapshots (Qwen3.5's `prefill_vision`), so checkpointing every row's
    state there writes a buffer nothing reads."""
    gdn, plans = _gdn()
    _plan_gdn(gdn, "vision", 2 * PAGE, captured=True)
    (_, _, _, _, every, checkpoints), = plans
    assert every == 0 and checkpoints is None, "the graph checkpoints states nothing restores"


@pytest.mark.parametrize("walk", [WALK, "mixed"])
def test_a_graph_for_a_keyed_walk_writes_checkpoints(walk):
    gdn, plans = _gdn()
    _plan_gdn(gdn, walk, 2 * PAGE, captured=True)
    (_, _, _, _, every, checkpoints), = plans
    assert every == PAGE and checkpoints is not None, "the graph can never save a snapshot of this walk"


def test_an_eager_prefill_writes_the_checkpoint_buffer_the_graphs_share():
    """A buffer of its own per GDN layer would allocate the step's checkpoints again on every layer."""
    gdn, plans = _gdn()
    _plan_gdn(gdn, WALK, 2 * PAGE, captured=True)
    _plan_gdn(gdn, WALK, 6 * PAGE, snapshots=(SnapshotTarget(0, 5 * PAGE, 1),))
    assert plans[1][5] is plans[0][5], "the eager step allocated checkpoints of its own"


@pytest.mark.parametrize("refusal", [None, "the kernels keep no state checkpoints"])
def test_the_engine_keeps_a_node_shut_over_a_resource_that_refuses_to_restore(monkeypatch, refusal):
    """The same refusal from the spec, before any resource is built: the GDN layer over the pool
    can't restore a hit, so the pool and the KV cache on its node both stay shut."""
    specs = _specs(2)
    monkeypatch.setattr(LinearAttnSpec, "restore_refusal", lambda self: refusal)
    opened = opening_prefix_caches(specs.values(), {"LLM": 1}, checkpoint_named=True)
    assert opened == (set() if refusal else {"kv", "state"})
