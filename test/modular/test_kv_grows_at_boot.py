"""A pool with ``max_num_pages: auto`` opens with one sequence's pages and grows once, into what the graph plan leaves.

What was built over the opening pool has to follow it. A state handle that kept its first view of a layer read the old
pages with page ids of the new pool, and the kernel faulted."""

from __future__ import annotations

import gc
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

import mstar.conductor.conductor as conductor_mod
from mstar.communication import tensors
from mstar.conductor.conductor import Conductor
from mstar.engine.accelerator_graph_runner import CaptureCost, plan_captures
from mstar.engine.engine import Engine
from mstar.engine.resources.attn.config import AttentionConfig, AttentionSpec
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.attn.wrappers import FlashInferPrefillWrapper
from mstar.engine.resources.kv.config import KVReqConfig, KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.engine.resources.recurrent.config import RecurrentBlockConfig, RecurrentStateConfig, RecurrentStateSpec
from mstar.engine.resources.spec import apply_yaml_overrides
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.graph.base import GraphNode
from mstar.model.base import KVLabel
from mstar.model.submodule_base import ChunkingPolicy
from mstar.testing_utils.model import StubModel
from mstar.testing_utils.worker import make_worker
from mstar.utils.ipc_format import ConductorMessage, ConductorMessageType, SetupDone
from mstar.worker.engine_manager import EngineManager

CPU = torch.device("cpu")
AUTO = {"gpu_memory_fraction": 0.9, "resources": {"kv": {"max_num_pages": "auto"}}}


def _spec(key: str = "kv", num_layers: int = 2, **config) -> KVSpec:
    config = dict(num_kv_heads=1, head_dim=4, max_seq_len=1024) | config
    return KVSpec(resource_key=key, nodes={"LLM"}, config=PagedKVConfig(num_layers=num_layers, **config))


def _pool(key: str = "kv", window: int | None = None, **config) -> KVManager:
    spec = _spec(key, **config)
    layers = range(spec.config.num_layers)
    # with a window, all but every fourth layer keep only that many tokens
    reads = [] if window is None else [
        AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig(kv_cache=key)),
        AttentionSpec(resource_key="sliding", nodes={"LLM"}, config=AttentionConfig(
            kv_cache=key, sliding_window=window, layers=tuple(i for i in layers if i % 4),
        )),
    ]
    apply_yaml_overrides([spec, *reads], {**AUTO, "resources": {key: AUTO["resources"]["kv"]}})
    return KVManager(
        cfg=spec.config, name=key, joint_comm_group=None, device=CPU, dtype=torch.float32,
        transfer_engine_info=TransferEngineInfo("h", "h", tensors.LocalTransferEngine("h")),
    )


def _write(kv: KVManager, rid: str, tokens: int) -> None:
    kv.ingest_request(rid, KVReqConfig())
    step, ctx = KVStep(segments=(Segment(rid, "main", tokens),)), StepContext((rid,), "walk", 0, False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)


def test_a_pool_opens_with_one_sequence_and_the_sink_page():
    spec = _spec()
    apply_yaml_overrides([spec], AUTO)
    assert spec.config.max_num_pages == 1024 // 128 + 1


def test_a_grown_pool_serves_requests_through_the_views_taken_before():
    kv = _pool()
    views = [kv.layer_view(i) for i in range(2)]
    kv.grow(3.9)
    assert kv.config.request_pages == kv._arena.num_free == 8 + 31, "less than a page of the room can be left"
    for i, view in enumerate(views):
        assert view.shape[0] == 40 and view.data_ptr() == kv.kv_cache.tensor[i].data_ptr(), (
            "a handle's reads would go to the pages the pool opened with"
        )
    _write(kv, "r", 30 * 128)
    assert kv._arena.num_free == 9


def test_a_grown_pool_keeps_its_prefix_cache_open():
    kv = _pool()
    kv.enable_prefix_cache(b"root")
    kv.grow(4)
    assert kv._index is not None and kv._arena.index is kv._index, "a hit would lease pages of the old arena"


def test_a_pool_with_pages_in_use_does_not_move():
    kv = _pool()
    _write(kv, "r", 128)
    with pytest.raises(AssertionError, match="grown with pages in use"):
        kv.grow(4)


def _engine(*pools: KVManager) -> Engine:
    engine = Engine(graph_runtime=None)
    engine._device = CPU
    engine._resources = {kv.name: kv for kv in pools}
    engine._resource_nodes = {kv.name: frozenset({"LLM"}) for kv in pools}
    return engine


def test_pools_share_the_room_by_sequences():
    """A request holds a sequence in each pool it uses, so pools of different page sizes get the same number of them."""
    thinker, talker = _pool("thinker", num_layers=6), _pool("talker", num_layers=1, max_seq_len=512)
    engine = _engine(thinker, talker)
    room = 10 * (thinker.sequence_bytes + talker.sequence_bytes)
    engine._grow_pools(SimpleNamespace(room=room, sized={"LLM"}))
    # the one each opened with, and ten more
    assert thinker.config.request_pages == 11 * 8
    assert talker.config.request_pages == 11 * 4
    assert engine.grown_pools() == {"thinker": 11 * 8 + 1, "talker": 11 * 4 + 1}


def test_a_windowed_pool_is_counted_at_its_window_beside_another_pool():
    """Counted at every token, a window group would take the memory of requests the other pool then has no room for."""
    kv, other = _pool(window=512, num_layers=8, max_seq_len=8192), _pool("other", max_seq_len=8192)
    kv.config.max_chunk_tokens = {"prefill": 1024}
    full, window = kv.config.groups
    running = [-(-8192 // full.page_size) + window.retention.max_pages(window.page_size, 1024), 8192 // 128]
    assert running[0] < kv.config.sequence_units / 2
    opened = [pool.config.request_pages for pool in (kv, other)]

    _engine(kv, other)._grow_pools(SimpleNamespace(room=10 * (kv.sequence_bytes + other.sequence_bytes), sized={"LLM"}))

    more = [pool.config.request_pages - pages for pool, pages in zip((kv, other), opened, strict=True)]
    assert [round(pages / each, 1) for pages, each in zip(more, running, strict=True)] == [10, 10]


@pytest.mark.parametrize("plan", [None, SimpleNamespace(room=2**30, sized={"vocoder"})], ids=["cpu", "no captures"])
def test_a_pool_whose_steps_were_never_sized_is_refused(plan):
    """The pool would take the memory of a step boot knows nothing about."""
    with pytest.raises(RuntimeError, match=r"boot measured no step of \['LLM'\]"):
        _engine(_pool())._grow_pools(plan)


def test_a_pool_with_no_room_still_holds_a_full_length_request():
    """A pool with window layers opens with a page count rounded up, and rounding its units back down lost a page."""
    kv = _pool(window=512, num_layers=8, max_seq_len=2048)
    kv.grow(0)
    assert kv.config.request_pages >= kv.config.sequence_units


def test_the_ranks_of_a_pool_take_the_smallest_size_any_has_room_for():
    kv = _pool()
    kv._comm_group = SimpleNamespace(agree=lambda pages: [min(*pages, 20)])
    kv._arena.trail = (0, 0)
    kv.grow(4)
    assert kv.config.max_num_pages == 20, "the ranks would admit different steps"
    assert kv._arena.trail is not None, "the ranks would stop checking each other's pages"


def test_a_capture_row_opened_before_the_pool_grew_writes_the_new_pages():
    kv = _pool()
    _write(kv, "row", 128)
    kv.reset_request("row", free=True)
    kv._planner.extend_sink(3)
    kv.grow(4)
    assert len(kv._planner._sink_pages) == 3, "a padded step points its spare rows at these"
    step, ctx = KVStep(segments=(Segment("row", "main", 128),)), StepContext(("row",), "walk", 0, False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)
    assert kv._arena.num_free == kv.config.request_pages - 1, "its page would come out of the arena that was dropped"


def test_the_plan_leaves_the_pools_what_the_graphs_and_the_largest_step_do_not_take():
    mib = 2**20
    costs = {name: CaptureCost(peak=peak * mib, graph=graph * mib, kept=0, slots=1)
             for name, peak, graph in (("a", 10, 20), ("b", 30, 40))}
    # the larger graph's scratch holds the smaller's, and the largest step stays free beside them
    plan = plan_captures({"LLM": costs, "vocoder": {}}, 100 * mib)
    assert plan.room == (100 - 40 - 30) * mib and plan.sized == {"LLM"}


def test_a_state_pool_sized_by_a_growing_pool_is_refused():
    kv, seed = _spec(), RecurrentStateSpec(resource_key="seed", nodes={"LLM"}, config=RecurrentStateConfig(
        num_layers=1, blocks={"state": RecurrentBlockConfig(shape=(4,), dtype=torch.float32)}, max_slots_of="kv",
    ))
    with pytest.raises(ValueError, match="sizes itself at boot"):
        apply_yaml_overrides([kv, seed], AUTO)


def _captured(attn: FlashInferManager, bs: int, slot: int = 0) -> FlashInferPrefillWrapper:
    bucket = BucketKey(graph_walk="prefill", cg_key_info=None, bs=bs, num_tokens=16 * bs)
    return attn._cg_wrapper(SlotLease(slot=slot, bucket=bucket), "main", bs, force_prefill=True)


def test_the_buckets_of_a_slot_share_a_page_list_that_follows_the_pool(monkeypatch):
    """Rows with one cached prefix each name its pages, so a list holds the pool's pages once per row. The buckets are
    sized before the pool grows."""
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        BatchPrefillWithPagedKVCacheWrapper=lambda *args, **kwargs: SimpleNamespace(plan=lambda *args, **kwargs: None),
    ))
    kv = _pool(num_kv_heads=2, head_dim=64)
    attn = FlashInferManager("kv", CPU, torch.float32, kv.config)
    small, large, other = _captured(attn, 1), _captured(attn, 4), _captured(attn, 1, slot=1)
    assert small._paged_kv_indices_buf is large._paged_kv_indices_buf
    assert other._paged_kv_indices_buf is not small._paged_kv_indices_buf, "a step on the other slot may be running"
    assert attn.sequence_bytes == 4 * (4 + 1) * 8, "an id a row for each of a sequence's 8 pages"
    kv.grow(4)
    attn.seal_capture_buffers()
    assert small._paged_kv_indices_buf.numel() >= 4 * 40
    with pytest.raises(AssertionError, match="can't move"):
        _captured(attn, 8)


def test_a_worker_reports_the_sizes_its_pools_grew_to(monkeypatch):
    engine, sent = _engine(_pool()), []
    engine.warmup = lambda: engine._grow_pools(SimpleNamespace(room=0, sized={"LLM"}))
    worker = make_worker(
        parallel_groups=SimpleNamespace(barrier_all=lambda: None, restore_default_timeout=lambda: None),
        engine_manager=EngineManager(engine=engine),
        communicator=SimpleNamespace(send=lambda to, message: sent.append(message)),
    )
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(worker.pipeline, "run", lambda: None)
    worker.run()
    assert [message.body.pool_pages for message in sent] == [{"kv": 9}]


class _MooncakeEngine(tensors.MooncakeTransferEngine):
    """Records the memory it is told of."""

    def __init__(self):
        self.registered = []

    def register_memory(self, ptr, size):
        self.registered.append((ptr, size))


def test_a_pool_that_moves_is_never_registered():
    """Mooncake kept the address the pool opened at, and refused the audio features the allocator later put there."""
    engine = _MooncakeEngine()
    spec = _spec()
    apply_yaml_overrides([spec], AUTO)
    KVManager(
        cfg=spec.config, name="kv", joint_comm_group=None, device=CPU, dtype=torch.float32,
        transfer_engine_info=TransferEngineInfo("h", "h", engine),
    )
    assert not engine.registered


class _OneNode(StubModel):
    """One node over one pool, whose prompts prefill 64 tokens a step."""

    def node_specs(self):
        return [_spec()]

    def kv_labels(self):
        return {"kv": {"main": KVLabel()}}

    def get_chunking_policies(self):
        return {"LLM": (ChunkingPolicy(walks=("prefill",), max_batch_tokens=64),)}

    def get_graph_walk_graphs(self):
        return {"prefill": GraphNode(name="LLM", input_names=["ids"], outputs=[])}


@pytest.fixture
def conductor(tmp_path, monkeypatch):
    """A deployment of two replicas, whose workers are never launched."""
    path = tmp_path / "config.yaml"
    config = {"max_seq_len": 1024, "node_groups": [{"node_names": ["LLM"], "ranks": [0]}], **AUTO}
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(Conductor, "_launch_workers", lambda self: None)
    monkeypatch.setattr(conductor_mod, "make_communicator", lambda **kw: SimpleNamespace())
    conductor = Conductor(_OneNode(), str(path), socket_path_prefix=str(tmp_path / "s"))
    conductor.worker_ids = ["worker_0", "worker_1"]
    return conductor


def test_the_conductor_checks_requests_against_the_smallest_pool_the_workers_grew(conductor):
    ready = [
        ConductorMessage(ConductorMessageType.SETUP_DONE, SetupDone(worker, {"kv": pages}))
        for worker, pages in (("worker_0", 70), ("worker_1", 90))
    ]
    conductor.communicator.get_all_new_messages = lambda: ready
    (specs,) = conductor._resource_specs()
    assert specs["kv"].config.max_num_pages == 9
    router = conductor._router
    conductor._wait_for_workers_ready()
    (specs,) = conductor._resource_specs()
    assert specs["kv"].config.max_num_pages == 70, "a request that fits one replica alone would fail on the other"
    assert conductor._router is not router, "requests would be placed by the pools' opening sizes"


def test_pools_too_small_for_the_deployment_say_what_to_raise(conductor, monkeypatch):
    def too_few(self, config, config_path):
        raise ValueError(f"needs 128 pages, and it has {config['resources']['kv']['max_num_pages']}")

    monkeypatch.setattr(_OneNode, "validate_config_yaml", too_few)
    with pytest.raises(RuntimeError, match=r"grew to \{'kv': 70\} pages.* raise gpu_memory_fraction.* it has 70"):
        conductor._adopt_pool_pages({"kv": 70})
