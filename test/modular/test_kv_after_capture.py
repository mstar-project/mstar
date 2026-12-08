"""The KV pool is zeroed once every node has captured (`Resource.after_capture`).

A capture's rows run on SINK_PAGE and hold no pages (`test_kv_capture_sink.py`), so the
pages a request is handed later were never written by a capture. SINK_PAGE itself is:
the capture's rows write it, with whatever K/V their stand-in inputs produce, and every
replay's padding rows read it. A kernel that loads a whole page and masks arithmetically
(AITER's paged decode) turns a non-finite value anywhere in that page into a NaN row.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine import engine as engine_mod
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import AuxPlanes, KVReqConfig, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.plan import SINK_PAGE
from mstar.engine.resources.step import BucketKey, Segment, SlotLease, StepContext
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.resource import StubResource

PAGE = 4
POOL = 8
BUCKET = BucketKey(graph_walk="mixed", bs=2, num_tokens=12)


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def get_kv_transfer_info(self, **kwargs):
        return None

    def cleanup(self):
        pass


@pytest.fixture(autouse=True)
def _stub_transfer(monkeypatch):
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransfer)


def _manager() -> KVManager:
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64,
            max_num_pages=POOL, page_size=PAGE,
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv._cg_max_seq_len = BUCKET.num_tokens
    return kv


def _pages_with(kv: KVManager, bad) -> set[int]:
    pages = kv.kv_cache.tensor[0]
    return {int(p) for p in torch.nonzero(bad(pages).flatten(1).any(1)).flatten()}


def test_a_capture_that_writes_nan_leaves_it_on_the_sink_page_until_after_capture():
    kv = _manager()
    rids = (-1, -2)
    for rid in rids:
        kv.ingest_capture_row(rid)
    step = KVStep(segments=(Segment(-1, "main", 1), Segment(-2, "main", 11)))
    ctx = StepContext(
        request_ids=rids, graph_walk=BUCKET.graph_walk, slot=0, capture=True,
        slot_lease=SlotLease(slot=0, bucket=BUCKET), force_prefill=True,
    )
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    nan = torch.full((BUCKET.num_tokens, 1, 8), float("nan"))
    kv.write_kv(nan, nan, layer_idx=0, label="main")
    for rid in rids:
        kv.reset_request(rid, free=True)

    assert _pages_with(kv, lambda t: ~torch.isfinite(t)) == {SINK_PAGE}, "a capture writes no page but the sink"

    kv.after_capture()

    assert not _pages_with(kv, lambda t: t != 0), "after capture every page, the sink's included, reads zero"
    # what a replay's padding row reads, and a request's first page
    kv.ingest_request("r", KVReqConfig())
    real = KVStep(segments=(Segment("r", "main", PAGE),))
    real_ctx = StepContext(request_ids=("r",), graph_walk="prefill", slot=0, capture=False)
    assert kv.admit(real, real_ctx).ok
    kv.plan(real, real_ctx)
    (page,) = kv._streams["r"]["main"].page_indices
    assert torch.equal(kv.kv_cache.tensor[0, page], torch.zeros_like(kv.kv_cache.tensor[0, page]))


def test_the_engine_clears_each_resource_once_after_every_node_has_captured(monkeypatch):
    """Two nodes share a pool: it is cleared once, after both captured and before the
    warmup's checks, which read the pool as requests will find it. A resource with
    nothing to clear takes ``Resource``'s default."""
    events = []

    class _Runner:
        any_graphs = False
        dropped_buckets = ()
        recompile_limit = None
        capture_configs = ()

        def __init__(self, submodule_name, **kwargs):
            self.node = submodule_name

        def prepare_for_capture(self):
            pass

        def warmup_and_capture(self, planned):
            events.append(f"capture {self.node}")

    class _Pool(StubResource):
        def after_capture(self):
            events.append("clear")

        def post_warmup_validate(self):
            events.append("validate")

    pool = _Pool()
    submodule = SimpleNamespace(warmup_compiles=lambda: events.append("warm compiles"), resident_walks=frozenset)
    nodes = {}
    for node in ("thinker", "talker"):
        nodes[node] = make_mgmt(submodule, resources={"kv": pool})
        nodes[node]._slots.num_slots = 1
    engine = make_engine(_resources={"kv": pool, "plain": StubResource()}, _submodules=nodes)
    monkeypatch.setattr(engine_mod, "AcceleratorGraphRunner", _Runner)
    monkeypatch.setattr(engine, "_compile_regions", lambda: None, raising=False)
    monkeypatch.setattr(engine, "_build_piecewise_runners", lambda *args: {}, raising=False)
    monkeypatch.setattr(engine, "_plan_captures", lambda *args: None, raising=False)
    monkeypatch.setattr(engine, "_compile_submodules", lambda limits: None, raising=False)

    engine.warmup()

    assert events == [
        "capture thinker", "capture talker", "clear", "warm compiles", "warm compiles", "validate",
    ]


def test_after_capture_clears_aux_planes_too():
    kv = KVManager(
        cfg=PagedKVConfig(
            num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=64,
            max_num_pages=POOL, page_size=PAGE,
            aux_planes={"indexer": AuxPlanes(num_layers=1, width=4)},
        ),
        name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    kv.kv_cache.aux["indexer"][0, SINK_PAGE].fill_(float("nan"))

    kv.after_capture()

    assert torch.equal(kv.kv_cache.aux["indexer"], torch.zeros_like(kv.kv_cache.aux["indexer"]))
