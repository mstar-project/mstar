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
from dataclasses import replace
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
from mstar.engine.resources.kv.prefix_cache import PrefixCache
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
from mstar.engine.resources.recurrent.pool import (
    DecodeSnapshot,
    RecurrentAddressing,
    RecurrentStatePool,
    SnapshotTarget,
)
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
# the KV pages a state of `_config`'s pool fills
PAGES_EACH = 2


@pytest.fixture(autouse=True)
def _no_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass


def _group(world_size: int) -> JointGroups | None:
    tp = CommGroup(my_global_rank=0, my_group_rank=0, group_members=list(range(world_size)))
    return JointGroups(tp_group=tp, sp_group=CommGroup.trivial(), instance=tp) if world_size > 1 else None


class _Keys(PrefixCache):
    """Answers for the prompts given to `_Chains.add`."""

    def keyed_label(self, rid, node_name, graph_walk):
        return "main" if rid in self._kv.keys else None

    def chain_key(self, rid, label, pages):
        keys = self._kv.keys.get(rid, [])
        return keys[pages - 1] if 0 < pages <= len(keys) else None

    def chain_keys(self, rid, label, pages):
        return self._kv.keys.get(rid, [])[:pages]

    def keyed_walks(self, label):
        return frozenset({WALK})


class _Chains(KVManager):
    """A KV cache that holds every whole page of each prompt given to `add`, and has room for ``states`` saved
    states beside them. A hit ends where every group's pages do, every ``unit`` tokens (`PrefixCache.hit_unit`): its
    page unless it keeps windows in pages of other sizes."""

    NUM_KEYED = 64

    def __init__(self, states: int, world_size: int = 1, page: int = PAGE, unit: int | None = None):
        super().__init__(
            cfg=PagedKVConfig(
                num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4 * page, page_size=page, num_qo_heads=2,
                max_num_pages=1 + self.NUM_KEYED + states * PAGES_EACH,
            ),
            name="kv", joint_comm_group=_group(world_size), transfer_engine_info=None, device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.prefix_cache = _Keys(self)
        self.prefix_cache.hit_unit = unit or page
        self.enable_prefix_cache(b"root")
        self.own = self._arena.acquire(self.NUM_KEYED)
        self.keys: dict[str, list[bytes]] = {}

    def add(self, rid: str, tokens: list[int]) -> None:
        page = self.config.tokens_per_page
        whole = len(tokens) // page * page
        self.keys[rid] = chain([tokens[at:at + page] for at in range(0, whole, page)])
        parent = None
        for key in self.keys[rid]:
            if self._index.page_for(key) is None:
                self._index.insert(key, self.own.pop(), parent)
            parent = self._index.page_for(key)


def _config(**overrides) -> RecurrentStateConfig:
    """A state of two of `_Chains`'s pages."""
    return RecurrentStateConfig(**{
        "num_layers": 2, "blocks": {"state": RecurrentBlockConfig(shape=(40,), dtype=torch.float32)},
        "max_slots": 4, "kv_cache": "kv", **overrides,
    })


def _build(
    config: RecurrentStateConfig, world_size: int = 1, kv_prefix_cache: bool = True, prefix_cache_tp: bool = True,
) -> RecurrentStatePool:
    """The pool as the engine builds it, over a KV cache whose `prefix_cache` is ``kv_prefix_cache``."""
    kv = _specs(False)["kv"]
    kv.config.prefix_cache = kv_prefix_cache
    kv.config.prefix_cache_tp = prefix_cache_tp
    spec = RecurrentStateSpec(resource_key="state", nodes=set(kv.nodes), config=config)
    return RecurrentStatePool.build(spec, EngineResourceInfo(
        device=torch.device("cpu"), joint_comm_group=_group(world_size), dependencies={"kv": kv},
        # as the engine decides it for a node with the pool and its cache
        prefix_caches=opening_prefix_caches([spec, kv], dict.fromkeys(kv.nodes, world_size), checkpoint_named=True),
    ))


def _pool(states: int = 2, world_size: int = 1, caller: bool = False, **kv) -> RecurrentStatePool:
    pool = _build(replace(_config(), caller_snapshots=caller), world_size, **kv)
    pool.bind_dependencies({"kv": _Chains(states, world_size)})
    return pool


def _free(pool: RecurrentStatePool) -> int:
    """How many more states fit without evicting one."""
    return pool._kv._arena.num_free // PAGES_EACH


def _filed(pool: RecurrentStatePool) -> dict[bytes, list[int]]:
    """The pages of every filed state, by the KV page key each is filed at, oldest first."""
    suffix, index = pool._states._suffix, pool._kv._index
    return {key.removesuffix(suffix): index.entry(key) for key in index._by_key if key.endswith(suffix)}


def _next(pool: RecurrentStatePool) -> list[int]:
    """The pages the next state saved takes, in order of page id."""
    return sorted(pool._states.reserve(b"next"))


def _ctx(rid: str, after: int = 0) -> StepContext:
    """``after`` tokens of the row's prompt run after this step, as for a chunk mid-prefill."""
    return StepContext(
        request_ids=(rid,), graph_walk=WALK, slot=0, capture=False,
        chunk_tokens_after={rid: after} if after else {},
    )


def _step(rid: str, span: int) -> RecurrentStep:
    return RecurrentStep(segments=(Segment(rid, "main", span),))


def _snapshot(pool: RecurrentStatePool, rid: str, tokens: list[int], at: int, value: float) -> list[int]:
    """File a state of ``value`` under the chain key of ``tokens`` at boundary ``at``."""
    pool._kv.add(rid, tokens)
    key = pool._kv.prefix_cache.chain_key(rid, "main", at // PAGE)
    name = pool._states.unfiled(key)
    pages = pool._states.reserve(name)
    pool._states.save(name, pages, [torch.full((2, 40), value)])
    assert pool._states.file(name, pages, key)
    return pages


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
    assert not pool._states.held, "a restored state is still held, so it can never be evicted"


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

    assert not pool._states.held, "the declined state is still held"
    step, ctx = _step("b", 4), _ctx("b")
    assert pool.admit(step, ctx).ok
    assert not pool._restores, "a row running from token 0 restored a snapshot"


def test_a_full_pool_evicts_the_oldest_state_nothing_holds():
    pool = _pool(states=2)
    held = _snapshot(pool, "a", A, 8, 1.0)
    older = _snapshot(pool, "c", [5] * 20, 8, 2.0)
    # b leases a@8, the oldest, so the next save takes c@8's pages
    assert _probe(pool, "b", A[:12], hit=8).tokens == 8
    assert _next(pool) == sorted(older)
    assert list(_filed(pool).values()) == [held], "a state that lost its pages is still found"


@pytest.mark.parametrize("closed", [
    {"world_size": 2, "prefix_cache_tp": False}, {"kv_prefix_cache": False},
])
def test_states_stay_off_and_unallocated_where_the_cache_cant_open(closed):
    pool = _pool(**closed)
    assert pool._kv is None, "a pool that can't restore saves states"
    assert pool.block("state", 0).shape[0] == pool.config.max_slots, "allocated staging slots nothing can use"
    assert _pool()._kv is not None


def test_snapshots_open_above_one_rank_where_rank_0_decides_the_hits():
    pool = _pool(world_size=2)
    assert pool._kv is not None, "prefix_cache_tp leases each hit's snapshot from rank 0"
    assert pool.block("state", 0).shape[0] == pool.config.max_slots + 2


@pytest.mark.parametrize("placed", [False, True], ids=["unplaced", "placed"])
def test_a_pool_keeps_its_snapshots_beside_a_kv_pool_placed_over_its_ranks(placed):
    """Placing the KV cache's positions over the ranks doesn't split a step, and here, over TP ranks alone, none
    splits. Only a node whose steps split refuses snapshots, at startup (`LinearAttnSpec.split_step_refusals`), so
    the pool keys its snapshots by a placed cache as by any other."""
    cfg = PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4 * PAGE, num_qo_heads=2, max_num_pages=8,
        page_size=PAGE, prefix_cache_tp=True, context_parallel=placed,
    )
    # what `KVManager.build` does first: TP placement shards heads over the TP ranks
    cfg.shard(2)
    kv = KVManager(
        cfg=cfg, name="kv", joint_comm_group=_group(2),
        transfer_engine_info=None, device=torch.device("cpu"), dtype=torch.float32,
    )
    assert (kv.placement is not None) == placed
    pool = _build(_config(), world_size=2)
    pool.bind_kv(kv)
    assert pool._kv is kv and kv.prefix_cache.states == {"state": pool._states}, (
        "the pool saves no states in a placed cache"
    )


def test_a_pool_has_slots_to_lend_only_for_a_cache_the_engine_opens():
    # its own cache would open, but the engine shuts it, as for a node whose other pool saves no states
    kv = _specs(False)["kv"]
    pool = RecurrentStatePool.build(
        RecurrentStateSpec(resource_key="state", nodes=set(kv.nodes), config=_config()),
        EngineResourceInfo(device=torch.device("cpu"), dependencies={"kv": kv}, prefix_caches=frozenset({"kv"})),
    )
    assert pool.block("state", 0).shape[0] == pool.config.max_slots, (
        "allocated spare slots for a pool the engine keeps shut"
    )


def test_a_slot_override_that_cannot_work_is_refused():
    # the sink takes one slot, so no request would ever be admitted
    with pytest.raises(ValueError, match="max_slots=1"):
        _specs(False)["state"].apply_yaml_overrides(max_slots=1)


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
    held = pool._leases or pool._restores or pool._admit_restores or pool._states.held or pool._keyed
    assert not held, "the snapshot is held for good"


def test_a_restore_whose_copy_fails_holds_its_state_until_the_request_is_removed(monkeypatch):
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _probe(pool, "b", A[:12], hit=8)
    step, ctx = _step("b", 4), _ctx("b")
    assert pool.admit(step, ctx).ok

    def fails(rows, pages):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(pool._states, "load", fails)
    with pytest.raises(RuntimeError, match="copy failed"):
        pool.plan(step, ctx)
    assert pool._states.holds("b"), "the state could be evicted under a copy that did launch"
    pool.remove_request("b")
    assert not pool._states.held and not pool._restores, "the state is held for good"


def test_a_refused_admit_turns_the_restore_back_into_a_lease():
    pool = _pool()
    _snapshot(pool, "a", A, 8, 1.0)
    _probe(pool, "b", A[:12], hit=8)
    step, ctx = _step("b", 4), _ctx("b")
    assert pool.admit(step, ctx).ok
    pool.rollback_admit(step, ctx)
    assert pool._leases["b"].tokens == 8 and not pool._restores
    assert pool.cap_cached_prefix("b", NODE, WALK, CachedPrefix("main", 8, 8)).tokens == 8
    page = pool._leases["b"].pages[0]
    assert list(pool._states.held) == [("b", page)] and pool._kv._arena.owners(page) == 2, (
        "the re-probe took a second reference")


class _StubHit(StubResource):
    """A KV cache that holds the first ``length`` tokens of every prompt."""

    supports_preplan = True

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


def _specs(saves: bool) -> dict[str, NodeResourceSpec]:
    """``saves`` is whether the kernels can write the states the pool would save."""
    state = RecurrentStateConfig(
        num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
        max_slots=4, kv_cache="kv" if saves else None,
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


def _open(monkeypatch, saves: bool = True, world_size: int = 1) -> Engine:
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)
    specs = _specs(saves)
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
        engine = _open(monkeypatch, saves=False)
    assert engine._resources["kv"]._index is None, "a KV hit would skip tokens the GDN state never saw"
    assert "LLM" not in engine._keyed_walks
    assert "state on LLM" in caplog.text


def _kv_spec(key: str, nodes: set[str], **overrides) -> KVSpec:
    return KVSpec(resource_key=key, nodes=nodes, config=PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64, max_num_pages=8,
        page_size=PAGE, prefix_cache_salt="a salt", **overrides,
    ))


def _pool_specs(
    nodes: set[str], kv_cache: str | None = "kv", suffix: str = "",
) -> list[NodeResourceSpec]:
    """A pool and the GDN resource over it, keyed ``state`` and ``gdn`` with ``suffix``."""
    return [
        RecurrentStateSpec(resource_key=f"state{suffix}", nodes=nodes, config=RecurrentStateConfig(
            num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(3,), dtype=torch.float32)},
            max_slots=4, kv_cache=kv_cache,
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
    "no_states": ([_kv_spec("kv", {"LLM"}), *_pool_specs({"LLM"}, kv_cache=None)], {"kv"}, {"LLM": 1}, set()),
    "two_ranks": (
        [_kv_spec("kv", {"LLM"}, prefix_cache_tp=True), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 2}, {"kv", "state"},
    ),
    "two_ranks_turned_off": (
        [_kv_spec("kv", {"LLM"}, prefix_cache_tp=False), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 2}, set(),
    ),
    "kv_not_opening": (
        [_kv_spec("kv", {"LLM"}, prefix_cache=False), *_pool_specs({"LLM"})], {"kv"}, {"LLM": 1}, set(),
    ),
    "node_shared_by_two_caches": (
        [_kv_spec("kv", {"LLM"}), _kv_spec("kv2", {"LLM"}), *_pool_specs({"LLM"}, kv_cache=None)],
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
         *_pool_specs({"B"}, kv_cache=None, suffix="_b")],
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
    specs = _specs(saves=False)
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
    specs = {**_specs(saves=True), "seed": _seed(prefill_rewrites)}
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

    specs = _specs(saves=True)
    specs["gdn"] = _NoSnapshotsLinearAttnSpec(resource_key="gdn", nodes={"LLM"}, config=LinearAttnConfig(
        recurrent_state="state", variant=LinearAttnVariant.MAMBA2,
    ))
    problems = list(_unskippable_resources(list(specs.values()), _Keyed()))
    assert problems and "'state' cannot serve a request" in problems[0], problems

    mamba_specs = _specs(saves=True)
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

    specs = [*_specs(saves=True).values(), _Unskippable(resource_key="other", nodes={"LLM"})]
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
    """Boundary -> offset into the row, for every state admit made room for."""
    return {key[2]: write.offset for key, write in pool._snap_writes.items()}


@pytest.mark.parametrize("length, kept", [(19, {16: 16}), (16, {12: 12}), (8, {4: 4}), (4, {})])
def test_a_prefill_from_token_0_keeps_its_last_boundary(length, kept):
    """A page-aligned prompt keeps the page before its end: a resend's KV hit stops there."""
    pool = _pool()
    _prefill(pool, "a", A[:length], hit=None)
    assert _kept(pool) == kept


def test_a_prefill_from_a_restored_boundary_keeps_its_last():
    pool = _pool(states=3)
    _snapshot(pool, "a", A, 8, 1.0)
    _prefill(pool, "b", A[:19], hit=8)
    assert _kept(pool) == {16: 8}


@pytest.mark.parametrize("hit", [12, 14])
def test_a_prefill_whose_kv_hit_runs_past_its_snapshot_keeps_the_hit_end_too(hit):
    """Without the KV hit's end, a prefix that many prompts share is never restored, since
    each prompt's last boundary lies past the shared prefix. A hit can end inside a page, at
    an image's end, where no page's key names the state, so the prefill keeps the page boundary
    under the hit's end."""
    pool = _pool(states=3)
    _snapshot(pool, "a", A, 4, 1.0)
    step = _prefill(pool, "b", A[:19], hit=hit)
    assert _kept(pool) == {12: 8, 16: 12}
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    assert pool._reached["b", "main"][0] == pool._kv.prefix_cache.chain_key("b", "main", 4), (
        "b's next chunk would send the shared prefix's state to the front of the line, not b's own")


def test_a_prefill_past_the_largest_bucket_keeps_its_boundaries_on_a_wider_checkpoint_interval():
    """An eager step writes the checkpoint buffer the captured steps share, and one checkpoint per
    page would outgrow it (512 MiB at 32K tokens on Qwen3.5-9B)."""
    pool = _pool(states=3)
    pool.build_accelerator_graph_buffers([], max_bs=1, max_seq_len=8)
    _snapshot(pool, "a", list(range(30)), 4, 1.0)
    step = _prefill(pool, "b", list(range(30)), hit=26)
    pool.plan(step, _ctx("b"))
    assert pool.addressing().snapshot_every == 8, "the step checkpoints more often than the shared buffer holds"
    assert _kept(pool) == {20: 16, 28: 24}


def test_a_prefill_keeps_no_boundary_a_snapshot_already_holds():
    pool = _pool(states=3)
    _snapshot(pool, "a", A, 16, 1.0)
    free = _free(pool)
    _prefill(pool, "b", A[:19], hit=None)
    assert not pool._snap_writes and _free(pool) == free, "a duplicate took another state's room"


@pytest.mark.parametrize("caller", [False, True], ids=["backend", "caller"])
def test_a_prefill_hands_its_kept_states_to_the_backend_and_commit_files_them(caller):
    """Where the model's own kernels write the snapshots (`caller_snapshots`, a `ShortConv`'s), the targets also go to
    the device, two a row, the rest (0, 0, the sink)."""
    pool = _pool(caller=caller)
    step = _prefill(pool, "a", A[:19], hit=None)
    pool.plan(step, _ctx("a"))
    write = pool._snap_writes[("a", "main", 16)]
    assert write.slot not in {slot.index for slot in pool._slots["a"].values()}, "the kernel would write a live state"
    assert write.slot not in pool._free, "another request could take the slot the kernel writes"
    assert pool.addressing().snapshots == (SnapshotTarget(0, 16, write.slot),)
    assert pool.addressing().snapshot_every == PAGE
    rows = pool.addressing().snapshot_rows
    assert (rows.tolist() == [[0, 16, write.slot], [0, 0, pool.pad_index]]) if caller else rows is None
    pool.block("state", 1)[write.slot] = 5.0
    pool.commit(step, _ctx("a"))
    assert _filed(pool)[pool._kv.prefix_cache.chain_key("a", "main", 4)] == write.pages
    assert write.slot in pool._free, "the slot is lost to the requests after this one"
    assert not pool.block("state", 1)[write.slot].any(), "the next request in the slot starts from another's state"
    kept = torch.empty(2, 40)
    pool._states.load([kept], write.pages)
    assert kept[0].eq(0).all() and kept[1].eq(5).all(), "the filed state isn't the one the kernel wrote"
    assert pool._slots["a"]["main"].tokens == 19, "later boundaries would be placed from the wrong length"


@pytest.mark.parametrize(("prompts", "saved"), [(4, 4), (7, 2)])
def test_a_step_saves_states_in_every_slot_no_request_holds(prompts, saved):
    """The kernels write a state to save in a free slot, borrowed until commit. A step of many prompts needs one for
    each, and a full pool still has the spare ones."""
    pool = _build(_config(max_slots=8))
    pool.bind_kv(_Chains(states=prompts))
    rids = [f"r{i}" for i in range(prompts)]
    for i, rid in enumerate(rids):
        pool.ingest_request(rid)
        pool._kv.add(rid, list(range(100 * i, 100 * i + 6)))
        pool.resolve_cached_prefix(rid, NODE, WALK, None)
    step = RecurrentStep(segments=tuple(Segment(rid, "main", 6) for rid in rids))
    ctx = StepContext(request_ids=tuple(rids), graph_walk=WALK, slot=0, capture=False)
    assert pool.admit(step, ctx).ok
    slots = [write.slot for write in pool._snap_writes.values()]
    assert len(slots) == saved and not {*slots} & {pool._slots[rid]["main"].index for rid in rids}
    assert pool.num_free_slots == pool.config.usable_slots - prompts, "a slot lent for the step is lost to requests"
    pool.plan(step, ctx)
    for slot in slots:
        pool._blocks["state"][:, slot] = 1.0
    pool.commit(step, ctx)
    assert len(_filed(pool)) == saved
    assert not pool._blocks["state"][:, slots].any(), "the next request in the slot starts from another's state"


def test_a_step_short_of_slots_saves_every_prompts_end_before_any_prompts_second_state():
    """A prompt whose KV hit has no state under it saves one at the hit's end too, for the next prompt that shares
    it. Its own end serves its next turn, and skips more."""
    pool = _build(_config(max_slots=3))
    pool.bind_kv(_Chains(states=4))
    prompts = {rid: list(range(at, at + 14)) for rid, at in (("a", 0), ("b", 100))}
    for rid, tokens in prompts.items():
        assert _probe(pool, rid, tokens, hit=8).tokens == 0
    step = RecurrentStep(segments=tuple(Segment(rid, "main", 14) for rid in prompts))
    assert pool.admit(step, StepContext(request_ids=tuple(prompts), graph_walk=WALK, slot=0, capture=False)).ok
    assert not pool._free, "every state got a slot, so the test checks nothing"
    assert pool._snap_writes.keys() == {("a", "main", 12), ("b", "main", 12)}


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
    pool = _pool(states=3)
    _chunks(pool, "a", A[:19], [8, 11])
    assert _probe(pool, "b", A[:19], hit=16).tokens == 16
    assert pool.chunk_alignment == PAGE, "the scheduler would cut chunks off the page grid"
    # a request the KV cache doesn't key keeps no snapshot at its chunk ends, so they can fall anywhere
    pool.ingest_request("plain")
    pool.resolve_cached_prefix("plain", NODE, WALK, None)
    assert pool.unaligned_rows(["b", "plain"]) == ["plain"]


def test_an_earlier_chunks_snapshot_still_serves_a_prompt_that_shares_only_that_chunk():
    """In a pool full of other prompts' states. A long system prompt can be all of the first chunk."""
    pool = _pool(states=3)
    for rid, tokens in {"p": range(100, 119), "q": range(200, 219), "r": range(300, 319)}.items():
        _chunks(pool, rid, list(tokens), [19])
        pool.remove_request(rid)
    _chunks(pool, "x", A[:19], [8, 11])
    pool.remove_request("x")
    assert _probe(pool, "b", A[:12] + [99] * 7, hit=12).tokens == 8


def test_a_chunk_leaves_the_state_before_it_to_go_ahead_of_other_prompts():
    """A long prompt saves a state per chunk, and a resend needs only the last. The others would take as much of the
    pool as the prompt's KV."""
    pool = _pool(states=3)
    _snapshot(pool, "p", list(range(100, 119)), 8, 1.0)
    _chunks(pool, "x", A[:19], [8, 11])
    first = _filed(pool)[pool._kv.prefix_cache.chain_key("x", "main", 2)]
    assert _next(pool) == sorted(first), "an older prompt's only state goes before one no resend needs"


def test_a_chunk_of_one_page_keeps_its_end_so_a_budget_of_a_page_still_keeps_snapshots():
    """A chunk with more of its prompt to come keeps the boundary at its end; the page before
    its last token, which a resend of the whole prompt runs again, is what a prompt's last chunk keeps."""
    pool = _pool(states=4)
    _chunks(pool, "a", A[:19], [PAGE] * 4 + [3])
    assert _probe(pool, "b", A[:19], hit=16).tokens == 16


@pytest.mark.parametrize("caller", [False, True], ids=["backend", "caller"])
def test_snapshots_sit_where_every_kv_pool_on_the_node_ends_a_page(caller):
    """Inkling 2's shipped pages: 320 tokens for the target's KV, 128 for the drafter's beside it. A hit skips its
    tokens in both, so the length they agree on ends a page of each only every 640 tokens. Snapshots on the target's
    pages alone would keep a 1000-token prompt at 960, past the 896 the drafter holds, and its resend would restore
    nothing."""
    config = _config(kv_peers=("draft",), caller_snapshots=caller)
    assert RecurrentStateSpec(resource_key="state", nodes={NODE}, config=config).depends_on() == {"kv", "draft"}
    pool = RecurrentStatePool(torch.device("cpu"), config, name="state")
    pool.bind_dependencies({"kv": _Chains(states=2, page=320), "draft": _Chains(states=0, page=128)})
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
    every 1,472 tokens (`PrefixCache.hit_unit`). Snapshots on the 184-token pages kept a 1,800-token prompt at 1,656,
    and its first resend, which both pools could serve to 1,472, restored nothing."""
    pool = RecurrentStatePool(torch.device("cpu"), _config(kv_peers=("draft",)), name="state")
    pool.bind_dependencies({"kv": _Chains(states=2, page=184, unit=1472), "draft": _Chains(0, page=184, unit=1472)})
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
    pool = _pool(states=3)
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
    assert not pool._snap_writes and not pool._states.held and not pool._lent
    assert pool.num_free_slots == pool.config.usable_slots
    assert _next(pool), "the pages the state reserved can't be reserved again"


def _key(pool: RecurrentStatePool, decode: DecodeSnapshot) -> bytes:
    """The KV page key a reply's state is filed at."""
    return decode.name.removesuffix(pool._states._suffix)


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
    assert decode.tokens == 4 and _key(pool, decode) == pool._kv.prefix_cache.chain_key("a", "main", 1)
    assert _filed(pool)[_key(pool, decode)] == decode.pages
    kept = torch.empty(2, 40)
    pool._states.load([kept], decode.pages)
    assert bool((kept == 3.0).all()), "the filed state is not the state at 4"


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
    assert not pool._decode and _free(pool) == 2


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
    assert decode.tokens == 8 and _key(pool, decode) == pool._kv.prefix_cache.chain_key("a", "main", 2)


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
    assert ("a", "main") in pool._unkeyed and not _filed(pool)
    pool._kv.add("a", A[:16])
    _decode(pool, "a", 1)
    assert not pool._unkeyed and _key(pool, pool._decode[("a", "main")]) in _filed(pool)


def test_a_decode_that_crosses_a_boundary_replaces_the_previous_decode_snapshot():
    pool = _pool()
    _reply(pool)
    _decode(pool, "a", 1)
    previous = pool._decode[("a", "main")]
    _decode(pool, "a", 4)
    assert _key(pool, previous) not in _filed(pool), "a reply keeps a snapshot per page and fills the pool"
    assert pool._decode[("a", "main")].tokens == 8
    assert _free(pool) == 1


def test_a_replaced_decode_snapshot_a_probe_holds_stays_filed():
    pool = _pool()
    _reply(pool)
    _decode(pool, "a", 1)
    previous = pool._decode[("a", "main")]
    assert _probe(pool, "b", A[:8], hit=4).tokens == 4
    _decode(pool, "a", 4)
    assert _filed(pool)[_key(pool, previous)] == previous.pages, "a lease lost the state it holds"


def test_removal_frees_an_unfiled_decode_snapshot_and_keeps_a_filed_one():
    pool = _pool()
    for rid in ("a", "b"):
        _reply(pool, rid)
    pool._kv.add("b", A[:3])
    _decode(pool, "a", 1)
    _decode(pool, "b", 1)
    filed = _key(pool, pool._decode[("a", "main")])
    pool.remove_request("a")
    pool.remove_request("b")
    assert _filed(pool).keys() == {filed}, "a finished reply left no snapshot for its next turn"
    assert not pool._decode and not pool._unkeyed and _free(pool) == 1


@pytest.mark.parametrize("wasted_step", [False, True])
def test_removal_sends_the_states_a_next_turn_can_start_from_to_the_host(monkeypatch, wasted_step):
    """The one at the prompt's end, for a client that edits the reply, and the last one of the reply."""
    pool, sent = _pool(states=3), []
    monkeypatch.setattr(pool._states, "copy_to_host", sent.append)
    step = _prefill(pool, "a", A[:10], hit=None)
    pool.plan(step, _ctx("a"))
    pool.commit(step, _ctx("a"))
    pool._kv.add("a", A[:15] if wasted_step else A[:16])
    _decode(pool, "a", 2)
    if wasted_step:
        # ends a page the chain never keys, whose state is dropped
        _decode(pool, "a", 4)
    assert not sent, "a state went to the host while its request could still save one further on"

    pool.remove_request("a")

    assert sent == [pool._states.filed(pool._kv.prefix_cache.chain_key("a", "main", at)) for at in (2, 3)]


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
    assert _filed(pool).get(_key(pool, previous)) == previous.pages, "the reply's snapshot went with the wasted step"
    assert _free(pool) == 1


def test_a_restored_request_places_its_decode_boundaries_from_the_restored_length():
    pool = _pool(states=3)
    _snapshot(pool, "a", A, 8, 1.0)
    step = _prefill(pool, "b", A[:10], hit=8)
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    pool._kv.add("b", A[:16])
    _decode(pool, "b", 2)
    decode = pool._decode[("b", "main")]
    assert decode.tokens == 12, "the boundary was counted from the restored state's end"
    assert _key(pool, decode) == pool._kv.prefix_cache.chain_key("b", "main", 3), "keyed by a page it never reached"


def test_a_restore_makes_its_snapshot_the_newest_to_evict():
    pool = _pool(states=3)
    _snapshot(pool, "a", A, 8, 1.0)
    older = _snapshot(pool, "c", [5] * 20, 8, 2.0)
    _snapshot(pool, "d", [6] * 20, 8, 3.0)
    step = _prefill(pool, "b", A[:10], hit=8)
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    assert _next(pool) == sorted(older), "eviction took a state a request just restored"


def test_a_decode_never_evicts_the_snapshot_a_prompt_restored_in_the_same_step():
    pool = _pool(states=2)
    _reply(pool, "r")
    restored = _snapshot(pool, "a", A, 8, 1.0)
    _snapshot(pool, "c", [5] * 20, 8, 2.0)
    _probe(pool, "b", A[:10], hit=8)
    step = RecurrentStep(segments=(Segment("b", "main", 2), Segment("r", "main", 1)))
    ctx = StepContext(request_ids=("b", "r"), graph_walk=WALK, slot=0, capture=False)
    assert pool.admit(step, ctx).ok
    pool.plan(step, ctx)
    pool.commit(step, ctx)
    assert _filed(pool).get(pool._kv.prefix_cache.chain_key("a", "main", 2)) == restored, (
        "r's decode evicted b's restore"
    )


def test_the_next_turn_of_a_chat_leaves_the_state_it_restored_to_go_first():
    pool = _pool(states=3)
    _snapshot(pool, "other", [5] * 20, 8, 2.0)
    restored = _snapshot(pool, "a", A, 8, 1.0)
    step = _prefill(pool, "b", A[:19], hit=8)
    pool.plan(step, _ctx("b"))
    pool.commit(step, _ctx("b"))
    assert pool._kv.prefix_cache.chain_key("b", "main", 4) in _filed(pool)
    pool.remove_request("b")
    assert not pool._reached, "every finished request leaves an entry"
    assert _next(pool) == sorted(restored), "another chat's only state goes before one b's next turn won't need"


def test_a_commit_above_one_rank_takes_no_snapshot_slot_so_a_lease_beside_it_cant_split_the_ranks():
    """Rank 0 leases the next step's snapshot while a step commits, and a follower adopts it later.
    A commit that evicted for a short keyed row ending a page would pass over rank 0's leased
    snapshot and take the follower's, whose adopt would then find it gone."""
    ranks = [_pool(world_size=2), _pool(world_size=2)]
    for pool in ranks:
        _reply(pool, "r")
        _snapshot(pool, "a", A, 8, 1.0)
        _snapshot(pool, "c", [5] * 20, 8, 2.0)
    leased = _filed(ranks[0])[ranks[0]._kv.prefix_cache.chain_key("a", "main", 2)]
    for rank, pool in enumerate(ranks):
        step, ctx = _step("r", 1), _ctx("r")  # 3 + 1 tokens, onto the first page's end
        assert pool.admit(step, ctx).ok
        pool.plan(step, ctx)
        if rank == 0:
            with pool._lock:
                pool._take_snapshot("b", "main", [pool._kv.prefix_cache.chain_key("a", "main", 2)], 8)
        pool.commit(step, ctx)
    assert _filed(ranks[0]) == _filed(ranks[1]), "the ranks' commits filed apart"
    assert ranks[0]._kv._arena.free_pages() == ranks[1]._kv._arena.free_pages()
    assert _filed(ranks[0])[ranks[0]._kv.prefix_cache.chain_key("a", "main", 2)] == leased


def test_a_full_pool_evicts_an_older_prompts_state_before_a_new_replys():
    """A pool sized at boot is full most of the time. If a reply's state went first there, whatever its age, the
    chat's next turn would never find it."""
    pool = _pool(states=2)
    older = _snapshot(pool, "a", [5] * 20, 8, 1.0)
    _reply(pool, "r")
    _decode(pool, "r", 1)
    pool.remove_request("r")
    assert _next(pool) == sorted(older)


class _StubKeyedWalks:
    """The pool's answer for the walks its KV cache keys."""

    def __init__(self, walks):
        self.walks = frozenset(walks)

    def keyed_walks(self, label):
        return self.walks

    def bind_snapshot_writer(self, *, buffered, chunk):
        assert buffered and chunk == 64, "a page inside a chunk would only be refused at capture"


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
    specs = _specs(True)
    monkeypatch.setattr(LinearAttnSpec, "restore_refusal", lambda self: refusal)
    opened = opening_prefix_caches(specs.values(), {"LLM": 1}, checkpoint_named=True)
    assert opened == (set() if refusal else {"kv", "state"})
