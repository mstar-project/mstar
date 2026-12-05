"""A lagged layer set's writes in a paged pool (`KVStep.lag`): a draft model's layers, joined to the target's
pool, write a verify block one position behind the target's, one pass at a time (`KVManager.select_pass`), and its
row 0 goes to the sink page unless the step keeps it (`KVManager.sink_lagged_rows`).
"""
from __future__ import annotations

import pytest
import torch

from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import (
    KVLayerSet,
    KVReqConfig,
    KVStep,
    PagedKVConfig,
    PrefixSpan,
    StreamLayout,
)
from mstar.engine.resources.kv.keys import chain
from mstar.engine.resources.kv.manager import KVManager, LaggedKey
from mstar.engine.resources.step import Lag, Segment, StepContext

PAGE = 8
# the target's two layers of 2 KV heads of 8, and a draft model's one layer of the same geometry
DRAFT = KVLayerSet("kv", "draft", 1, 2, 8)


class _StubTransfer:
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


def _config(*sets: KVLayerSet, **kw) -> PagedKVConfig:
    config = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=8, max_seq_len=512, max_num_pages=32,
                           page_size=PAGE, **kw)
    for layer_set in sets:
        config.join(layer_set)
    return config


def _manager(*sets: KVLayerSet) -> KVManager:
    return KVManager(cfg=_config(*sets), name="kv", joint_comm_group=None, transfer_engine_info=None,
                     device=torch.device("cpu"), dtype=torch.float32)


def _keys(n: int) -> list[bytes]:
    tokens = list(range(n))
    return chain([tokens[at:at + PAGE] for at in range(0, n, PAGE)])


def _step(kv: KVManager, rid: str, span: int) -> None:
    step = KVStep(segments=(Segment(rid, "main", span),))
    ctx = StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    kv.commit(step, ctx)


def _plan(kv: KVManager, rid: str, span: int, lag: dict | None = None) -> KVStep:
    step = KVStep(segments=(Segment(rid, "main", span),), lag=lag or {})
    ctx = StepContext(request_ids=(rid,), graph_walk="verify", slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, ctx)
    return step, ctx


def _written(kv: KVManager, rid: str, layer: int, p: int | None = None) -> list[int | None]:
    """The stream positions layer ``layer`` writes this step, in pass ``p`` (None: the sink page)."""
    kv.select_pass(p)
    state = kv._write_state("main", layer)
    n = state.total_tokens
    pages = list(kv._streams[rid]["main"].page_indices)
    return [None if page == manager_mod.SINK_PAGE else pages.index(page) * PAGE + offset
            for page, offset in zip(state.token_to_page[:n].tolist(), state.token_to_cache[:n].tolist(), strict=True)]


LAG = Lag(1, (2, 1, 1))


def test_a_lagged_set_writes_each_token_one_position_back_one_pass_at_a_time():
    """`KVStep.lag`: a draft model's layers write a verify block one position behind the target's, in its
    passes (``[prev, bonus]``, then a row each), row 0 (the token before the block) to the sink unless the
    step keeps it; the next unlagged step is unlagged."""
    drafter = DRAFT
    kv = _manager(drafter)
    kv.ingest_request("r0")
    _step(kv, "r0", 2 * PAGE)  # L = 16: the lagged row 0 is the last slot of the previous page
    draft = kv.layer_set(drafter.name).first
    step, ctx = _plan(kv, "r0", 4, lag={drafter.name: LAG})
    assert _written(kv, "r0", 0) == [16, 17, 18, 19]
    assert [_written(kv, "r0", draft, p) for p in range(3)] == [[15, 16], [17], [18]]
    kv.sink_lagged_rows(torch.tensor([False]))
    assert [_written(kv, "r0", draft, p) for p in range(3)] == [[None, 16], [17], [18]]
    with pytest.raises(RuntimeError, match="outside a pass"):
        _written(kv, "r0", draft)

    # the write itself lands at the pass's lagged slots
    k = torch.randn(1, drafter.num_kv_heads, drafter.head_dim)
    kv.select_pass(1)
    kv.write_kv(k, k + 1, layer_idx=draft, label="main")
    pages = list(kv._streams["r0"]["main"].page_indices)
    assert torch.equal(kv.kv_cache.layer_view(draft)[torch.tensor([pages[2]]), :, torch.tensor([1])][:, 0], k)
    kv.select_pass(None)
    kv.commit(step, ctx)

    _plan(kv, "r0", 4, lag={drafter.name: LAG})
    kv.sink_lagged_rows(torch.tensor([True]))
    assert [_written(kv, "r0", draft, p) for p in range(3)] == [[19, 20], [21], [22]]
    # an unlagged step after a lagged one: no lagged addressing is left behind
    _plan(kv, "r0", 2)
    assert _written(kv, "r0", draft) == _written(kv, "r0", 0) == [20, 21]


def test_a_lag_names_a_set_of_the_pool_and_its_passes_cover_the_block():
    kv = _manager(DRAFT)
    kv.ingest_request("r0")
    _step(kv, "r0", PAGE)
    with pytest.raises(KeyError, match="doesn't hold"):
        _plan(kv, "r0", 4, lag={"nope": LAG})
    with pytest.raises(ValueError, match="cover 4 rows"):
        _plan(kv, "r0", 4, lag={"draft": Lag(1, (2, 1))})


def test_a_lagged_row_0_never_rewrites_a_sealed_prompt_page():
    """A prompt of whole pages ends on a keyed (sealed, published) page, whose last slot is a request's first
    lagged row 0 (L - 1): the step's keep flag is its default 0 there (the prompt step wrote that token), so
    the row goes to the sink and the page's bytes stay as the prompt step left them."""
    kv = _manager(DRAFT)
    kv.enable_prefix_cache(b"a root")
    layout = {"main": StreamLayout(spans=(PrefixSpan(2 * PAGE, 2 * PAGE, "prefill"),), keyed_spans=1)}
    kv.ingest_request("r0", KVReqConfig(prefix_keys={"main": _keys(2 * PAGE)}, kv_layout=layout))
    _step(kv, "r0", 2 * PAGE)
    draft = kv.layer_set("draft").first
    pages = list(kv._streams["r0"]["main"].page_indices)
    kv.kv_cache.tensor[:, pages[1]] = torch.randn_like(kv.kv_cache.tensor[:, pages[1]])
    sealed = kv.kv_cache.tensor[:, pages[1]].clone()
    _plan(kv, "r0", 4, lag={"draft": LAG})
    kv.sink_lagged_rows(torch.tensor([False]))
    assert _written(kv, "r0", draft, 0) == [None, 2 * PAGE]
    k = torch.randn(2, DRAFT.num_kv_heads, DRAFT.head_dim)
    kv.select_pass(0)
    kv.write_kv(k, k + 1, layer_idx=draft, label="main")
    kv.select_pass(None)
    assert torch.equal(kv.kv_cache.tensor[:, pages[1]], sealed)


def test_lagged_states_live_apart_and_swap_with_a_promoted_pre_plan():
    """A lagged set's addressing is kept under `LaggedKey`, apart from the per-group states: a pre-plan stages it
    beside the pre-plan's own states, the step that promotes it takes both, and a cleared pre-plan leaves the
    current step's alone."""
    kv = _manager(DRAFT)
    kv.ingest_request("r0")
    _step(kv, "r0", 2 * PAGE)
    keys = {LaggedKey("main", "draft", p) for p in range(len(LAG.passes))}
    step = KVStep(segments=(Segment("r0", "main", 4),), lag={"draft": LAG})
    ctx = StepContext(request_ids=("r0",), graph_walk="verify", slot=0, capture=False)
    assert kv.admit(step, ctx).ok
    kv.plan(step, StepContext(request_ids=("r0",), graph_walk="verify", slot=0, capture=False, is_preplan=True))
    assert set(kv._preplan_lagged) == keys and not kv._current_lagged
    assert all(isinstance(group, int) for _, group in kv._preplan_states)
    kv.plan(step, ctx)
    assert set(kv._current_lagged) == keys and not kv._preplan_lagged
    assert _written(kv, "r0", kv.layer_set("draft").first, 1) == [17]
    kv.select_pass(None)
    kv.commit(step, ctx)

    # a pre-plan that never runs: clearing it leaves the current step's states
    nxt = KVStep(segments=(Segment("r0", "main", 4),), lag={"draft": LAG})
    assert kv.admit(nxt, ctx).ok
    kv.plan(nxt, StepContext(request_ids=("r0",), graph_walk="verify", slot=0, capture=False, is_preplan=True))
    current = dict(kv._current_lagged)
    kv.clear_preplan()
    assert not kv._preplan_lagged and kv._current_lagged == current
