"""The paged DSA resource for a k-pool indexer (dsa/manager.py ``KPoolDSA``, dsa/paged.py) on CPU: its selection and
pool keys against the reference indexer (transformers' Glm5NextTextIndexer, ported below), its build refusals, and its
step planned off the KV plan, eager, pre-planned and under a capture lease.
"""
from __future__ import annotations

import sys
import types

sys.path.insert(0, ".")

import pytest
import torch

from mstar.engine.resources.dsa import paged as dsa
from mstar.engine.resources.dsa import sparse_mla
from mstar.engine.resources.dsa.manager import KPoolDSA
from mstar.engine.resources.kv.config import AuxPlanes
from mstar.engine.resources.step import StepContext

# -- the reference indexer (transformers modeling_glm5_next.Glm5NextTextIndexer), unpadded ----


def _ref_pools(k, gate, ape, kpool):
    """get_pooled_states for one unpadded sequence: pool keys (P, D), member indices (P, KP)."""
    s = k.shape[0]
    n = (s + kpool - 1) // kpool
    idx = torch.arange(n * kpool).view(n, kpool)
    valid = idx < s
    safe = idx.clamp(0, s - 1)
    logits = gate[safe].float() + ape.float()[None]
    logits = logits.masked_fill(~valid[..., None], float("-inf"))
    prob = torch.nan_to_num(logits.softmax(dim=1)).to(k.dtype)
    keys = (prob * k[safe]).sum(dim=1)
    pool_valid = valid.all(-1)
    return keys[pool_valid], idx[pool_valid]


def _ref_select(q, w, k, gate, ape, topk, kpool, positions):
    """Per query row (at ``positions`` over keys ``k``): the set of token indices it attends."""
    keys, members = _ref_pools(k, gate, ape, kpool)
    out = []
    for r, p in enumerate(positions):
        visible = members[:, -1] <= p
        scores = torch.einsum("hd,jd->hj", q[r].float(), keys.float()).relu()
        scores = torch.einsum("h,hj->j", w[r].float(), scores)
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        sel = scores.topk(min(topk // kpool, scores.shape[0])).indices
        tokens = {int(t) for j in sel if visible[j] for t in members[j]}
        n = p + 1
        tokens |= set(range(n - n % kpool, n))  # append_visible_tail
        out.append(tokens)
    return out


# -- a paged plane the helpers write and read, standing in for the KV manager -----------------


class _Planes:
    def __init__(self, num_planes, pages, page_size, width, dtype=torch.float32):
        self.cache = torch.zeros(num_planes, pages, page_size, width, dtype=dtype)
        self.slots = None  # this step's (page, offset) per row

    def layer_view(self, plane):
        return self.cache[plane]

    def aux_view(self, name, plane):
        return self.cache[plane]

    def write_aux(self, name, rows, layer_idx, label):
        page, off = self.slots
        self.cache[layer_idx][page, off] = rows.to(self.cache.dtype)


def _ctx(page_table, positions, page_size, topk, kpool, spans=None):
    """A one-request context over ``page_table`` for rows at ``positions``."""
    n = len(positions)
    return dsa.KPoolContext(
        pos=torch.tensor(positions, dtype=torch.int32),
        row_req=torch.zeros(n, dtype=torch.int32),
        pages=torch.tensor(page_table, dtype=torch.int32),
        page_start=torch.zeros(1, dtype=torch.int32),
        host_pos=list(positions), spans=spans or [(0, n, 0)], host_page_start=[0],
        max_pools=(max(positions) + 1) // kpool, page_size=page_size, topk=topk, kpool=kpool)


def _slots_to_positions(slots, page_table, page_size):
    where = {page * page_size + o: i * page_size + o
             for i, page in enumerate(page_table) for o in range(page_size)}
    return {where[int(s)] for s in slots}


@pytest.mark.parametrize("seq,chunks", [(150, [150]), (150, [100, 1, 49]), (40, [40]),
                                        (67, [67]), (68, [65, 3])])
def test_selection_matches_reference(seq, chunks):
    torch.manual_seed(seq)
    nh, d, kpool, topk, page = 16, 16, 4, 64, 16
    k = torch.randn(seq, d).bfloat16().float()
    gate = torch.randn(seq, d)
    ape = torch.randn(kpool, d)
    q = torch.randn(seq, nh, d)
    w = torch.randn(seq, nh)
    pages = torch.randperm(40)[: -(-seq // page)].tolist()
    planes = _Planes(1, 40, page, 3 * d + 5)
    got = []
    start = 0
    for c in chunks:  # prefill steps that each write their tokens, then select
        positions = list(range(start, start + c))
        planes.slots = (torch.tensor([pages[p // page] for p in positions]),
                        torch.tensor([p % page for p in positions]))
        ctx = _ctx(pages, positions, page, topk, kpool)
        dsa.write_index(planes, 0, "main", k[start:start + c], gate[start:start + c], ape, ctx)
        slots = dsa.select(q[start:start + c], w[start:start + c], planes.layer_view(0), ctx)
        for r, p in enumerate(positions):
            n = dsa.attn_lens([p], topk, kpool)[0]
            got.append(_slots_to_positions(slots[r, :n].tolist(), pages, page))
        start += c
    ref = _ref_select(q, w, k, gate, ape, topk, kpool, list(range(seq)))
    assert got == ref
    # past the identity regime a row keeps exactly topk tokens plus its tail
    assert all(len(s) == min(p + 1, topk + (p + 1) % kpool) for p, s in enumerate(got))


class _FakeGroup:
    """A TP group of ``world`` ranks run one after another: each select call is one rank's,
    and all_gather returns the blocks every rank produced for that call."""

    def __init__(self, world):
        self.world_size, self.rank, self.blocks = world, 0, {}

    def all_gather(self, t, dim=0):
        self.blocks.setdefault(self.call, {})[self.rank] = t
        got = self.blocks[self.call]
        filler = torch.full_like(t, -7)
        return torch.cat([got.get(r, filler) for r in range(self.world_size)], dim=0)


def test_sharded_prefill_selection_equals_unsharded():
    """Each rank's block, gathered rank-major, is the unsharded selection."""
    torch.manual_seed(9)
    nh, d, kpool, topk, page, seq = 16, 16, 4, 32, 16, 333
    k, gate = torch.randn(seq, d), torch.randn(seq, d)
    ape, q, w = torch.randn(kpool, d), torch.randn(seq, nh, d), torch.randn(seq, nh)
    pages = list(range(-(-seq // page)))
    planes = _Planes(1, len(pages), page, 3 * d)
    planes.slots = (torch.tensor([p // page for p in range(seq)]),
                    torch.tensor([p % page for p in range(seq)]))
    ctx = _ctx(pages, list(range(seq)), page, topk, kpool)
    dsa.write_index(planes, 0, "main", k, gate, ape, ctx)
    want = dsa.select(q, w, planes.layer_view(0), ctx)
    group = _FakeGroup(4)
    group.call = 0
    outs = []
    for rank in range(4):  # the last rank's call sees every block
        group.rank = rank
        outs.append(dsa.select(q, w, planes.layer_view(0), ctx, group))
    assert torch.equal(outs[-1], want)


def test_pool_keys_match_reference_bf16():
    torch.manual_seed(0)
    d, kpool, page, seq = 16, 4, 8, 37
    k = torch.randn(seq, d).bfloat16()
    gate = torch.randn(seq, d).bfloat16()
    ape = torch.randn(kpool, d)
    pages = [3, 1, 4, 0, 2]
    planes = _Planes(1, 5, page, 3 * d, dtype=torch.bfloat16)
    positions = list(range(seq))
    planes.slots = (torch.tensor([pages[p // page] for p in positions]),
                    torch.tensor([p % page for p in positions]))
    ctx = _ctx(pages, positions, page, 64, kpool)
    dsa.write_index(planes, 0, "main", k, gate, ape, ctx)
    ref, members = _ref_pools(k, gate, ape, kpool)
    flat = planes.cache[0].view(-1, 3 * d)
    for j, last in enumerate(members[:, -1].tolist()):
        slot = pages[last // page] * page + last % page
        assert torch.equal(flat[slot, 2 * d:], ref[j])


def test_a_node_with_dsa_double_buffers_its_captures_without_pre_plan(monkeypatch):
    """A replay reads its slot's sparse plan, which ``plan`` re-plans through FlashInfer's
    pinned staging: the node keeps two capture slots and fences their reuse even when no
    pre-plan asks for them."""
    from mstar.engine import engine as engine_mod
    from mstar.engine.resources.dsa.config import DSAConfig

    monkeypatch.setattr(engine_mod.knobs, "pre_plan_enabled", lambda: False)
    kv_config = types.SimpleNamespace(tokens_per_page=8, max_seq_len=64, num_qo_heads=4,
                                      kv_lora_rank=16, qk_rope_head_dim=0)
    resource = KPoolDSA(DSAConfig(kv_cache="kv", topk=16, kpool=4, sm_scale=0.1),
                        kv_config, torch.device("cpu"))
    mgmt = engine_mod.SubmoduleManagement(
        submodule=None, forward=None, forward_batched=None, joint_comm_group=None,
        resources={"dsa": resource}, head_shards=1)
    assert mgmt.num_slots == 2 and mgmt.needs_slot_fence


# -- the resource: a declared step, planned off the KV plan ------------------------------------

_KV, _PAGE, _D = "kv", 4, 16


def _kv_spec(planes=None, page_size=_PAGE):
    from mstar.engine.resources.kv.config import AuxPlanes, KVLayout, KVSpec, PagedKVConfig

    planes = {dsa.INDEX_PLANES: AuxPlanes(num_layers=2, width=3 * _D)} if planes is None else planes
    return KVSpec(resource_key=_KV, nodes={"LLM"}, config=PagedKVConfig(
        num_layers=2, num_kv_heads=1, head_dim=48, max_seq_len=64, max_num_pages=32,
        page_size=page_size, num_qo_heads=16, layout=KVLayout.MLA, kv_lora_rank=32,
        qk_rope_head_dim=16, aux_planes=planes))


def _resource(planes=None, index_head_dim=_D, page_size=_PAGE, device="cpu",
              kv_dtype=torch.bfloat16, shard_prefill=False, groups=None):
    from mstar.engine.resources.base import EngineResourceInfo, build_resource
    from mstar.engine.resources.dsa.config import DSAConfig, DSASpec

    spec = DSASpec(resource_key="dsa", nodes={"LLM"}, config=DSAConfig(
        kv_cache=_KV, topk=8, kpool=4, sm_scale=0.1, index_head_dim=index_head_dim,
        shard_prefill=shard_prefill))
    # the cache declares no dtype, so it takes its nodes'
    return build_resource(spec, EngineResourceInfo(
        device=torch.device(device), compute_dtype=kv_dtype, joint_comm_group=groups,
        dependencies={_KV: _kv_spec(planes, page_size)}))


def _kv_step(walk, pages, lengths, to_compute, lease=None, is_preplan=False) -> StepContext:
    """A step whose KV plan holds one view per request: request i has ``lengths[i]`` tokens
    after it, its last ``to_compute[i]`` new."""
    from mstar.engine.resources.kv.plan import PagedIndptrs, SequenceView

    views = [SequenceView(f"r{i}", "main", p, length=n, to_compute=c)
             for i, (p, n, c) in enumerate(zip(pages, lengths, to_compute, strict=True))]
    indptr = torch.tensor([0, *torch.tensor([len(p) for p in pages]).cumsum(0).tolist()])
    flat = torch.tensor([page for p in pages for page in p], dtype=torch.int32)
    plan = types.SimpleNamespace(views=views, cpu_indptrs=PagedIndptrs(
        qo_indptr=None, paged_kv_indptr=indptr, paged_kv_indices=flat,
        paged_kv_last_page_len=None))
    ctx = StepContext(request_ids=tuple(f"r{i}" for i in range(len(pages))), graph_walk=walk,
                      slot=0 if lease is None else lease.slot, capture=False,
                      plan_results={_KV: {"main": plan}}, slot_lease=lease)
    ctx.is_preplan = is_preplan
    return ctx


@pytest.mark.parametrize("planes, head_dim, match", [
    ({}, _D, "aux_planes"),
    (None, _D + 1, "3 x index_head_dim"),
    (None, None, "3 x index_head_dim"),
])
def test_a_kpool_dsa_over_planes_it_cannot_hold_is_refused_at_build(planes, head_dim, match):
    """A missing or mis-sized INDEX_PLANES booted, then failed on the first prefill."""
    with pytest.raises(ValueError, match=match):
        _resource(planes, head_dim)


@pytest.mark.parametrize("page_size, match", [
    (18, "multiple of index_kpool"),  # kpool is 4: pools would straddle pages
    (12, "power of two"),  # 3 pools a page, which flashinfer's page-table transform cannot take
])
def test_a_page_size_the_pools_cannot_take_is_refused_at_build(page_size, match):
    with pytest.raises(ValueError, match=match):
        _resource(page_size=page_size)


def test_a_non_bf16_cache_on_cuda_is_refused_at_build():
    """The DSA kernels take a bf16 cache; on another the torch paths sync with the host and
    nothing captures, so the resource refuses it at load rather than serving slow."""
    with pytest.raises(ValueError, match="bf16"):
        _resource(device="cuda", kv_dtype=torch.float16)
    _resource(kv_dtype=torch.float16)  # CPU runs the torch paths on any dtype


@pytest.mark.parametrize("version, refused", [("0.6.17", True), ("0.6.18", False)])
def test_a_flashinfer_without_page_size_is_refused_at_build_on_cuda(monkeypatch, version, refused):
    """FlashInfer's top-k transform takes ``page_size`` from 0.6.18. Only the CUDA paths call
    it, so a CPU build never asks."""
    from mstar.engine.resources.attn import flashinfer_mla

    monkeypatch.setitem(sys.modules, "flashinfer", types.SimpleNamespace(__version__=version))
    flashinfer_mla._flashinfer_at_least.cache_clear()  # it remembers the installed version
    try:
        _resource()
        if refused:
            with pytest.raises(ValueError, match="FlashInfer >= 0.6.18"):
                _resource(device="cuda")
        else:
            _resource(device="cuda")
    finally:
        flashinfer_mla._flashinfer_at_least.cache_clear()


def test_shard_prefill_splits_the_selection_over_the_node_s_tp_group():
    """The model's switch sets the resource's group, which a prefill's selection all-gathers over; off, or with no
    group, every rank selects every row."""
    tp = types.SimpleNamespace(world_size=1, rank=0)
    groups = types.SimpleNamespace(tp_group=tp, sp_group=types.SimpleNamespace(world_size=1), world_size=1)
    assert _resource(shard_prefill=True, groups=groups)._shard_group is tp
    assert _resource(groups=groups)._shard_group is None
    assert _resource(shard_prefill=True)._shard_group is None


def test_the_resource_shards_the_pool_s_heads_as_the_kv_resource_does():
    """Under CFG parallel a node's instance holds more ranks than split its heads: TP 2 x CFG 2 shards them two ways,
    as the KV resource has already sharded the pool's config, and a four-way shard would refuse the pool."""
    groups = types.SimpleNamespace(tp_group=types.SimpleNamespace(world_size=2, rank=0),
                                   sp_group=types.SimpleNamespace(world_size=1), world_size=4)
    from mstar.engine.resources.base import EngineResourceInfo, build_resource
    from mstar.engine.resources.dsa.config import DSAConfig, DSASpec

    kv = _kv_spec()
    info = EngineResourceInfo(device=torch.device("cpu"), compute_dtype=torch.bfloat16, joint_comm_group=groups,
                              dependencies={_KV: kv})
    kv.config.shard(info.head_shards)  # the KV resource's build, first
    dsa = build_resource(DSASpec(resource_key="dsa", nodes={"LLM"}, config=DSAConfig(
        kv_cache=_KV, topk=8, kpool=4, sm_scale=0.1, index_head_dim=_D)), info)
    assert dsa.num_heads == 16 // 2


def test_a_key_width_the_kernels_cannot_lay_out_is_refused_at_build_on_cuda():
    """The kernels lay a key out with tl.arange, which takes a power of two; the CPU's torch paths take any width."""
    with pytest.raises(ValueError, match="power of two, not 24"):
        _resource(planes={dsa.INDEX_PLANES: AuxPlanes(num_layers=2, width=3 * 24)}, index_head_dim=24, device="cuda")
    _resource(planes={dsa.INDEX_PLANES: AuxPlanes(num_layers=2, width=3 * 24)}, index_head_dim=24)


def test_a_declared_step_plans_its_rows_from_the_kv_plan():
    """``plan`` takes each request's rows off the KV plan; the layers read them from the
    resource, with nothing from preprocess."""
    from mstar.engine.resources.dsa.config import DSAStep

    res = _resource()
    out = res.plan(DSAStep(), _kv_step("prefill", [[0], [5, 6, 7]], [3, 9], [3, 4]))
    ctx = res.current()
    assert out == {"main": ctx}
    assert ctx.pos.tolist() == ctx.host_pos == [0, 1, 2, 5, 6, 7, 8]
    assert ctx.row_req.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert ctx.pages.tolist() == [0, 5, 6, 7] and ctx.page_start.tolist() == [0, 1]
    assert ctx.spans == [(0, 3, 0), (3, 4, 1)] and ctx.max_pools == 2


def test_a_pre_plan_is_promoted_not_redone():
    from mstar.engine.resources.dsa.config import DSAStep

    res = _resource()
    assert res.supports_preplan
    res.plan(DSAStep(), _kv_step("decode", [[1, 2]], [7], [1]))
    ahead = res.plan(DSAStep(), _kv_step("decode", [[1, 2]], [8], [1], is_preplan=True))
    assert res.current().host_pos == [6]  # the live plan stays until the step runs
    promoted = res.plan(DSAStep(), _kv_step("decode", [[3]], [2], [1]))
    assert promoted is ahead and res.current().host_pos == [7]


def test_plans_under_one_capture_lease_fill_the_same_buffers():
    """A captured graph reads a slot's rows where the capture saw them: every later plan under
    that lease refills them, padding included, and a bucket past one sparse plan is refused
    when the buffers are sized."""
    from mstar.engine.resources.base import CGSlotSpec
    from mstar.engine.resources.dsa.config import DSAStep
    from mstar.engine.resources.step import BucketKey, SlotLease

    res = _resource()
    bucket = BucketKey("decode", bs=2, num_tokens=2)
    res.build_accelerator_graph_buffers([CGSlotSpec(bucket=bucket, slot=1, config=None)], 2, 2)
    lease = SlotLease(slot=1, bucket=bucket)
    first = res.plan(DSAStep(), _kv_step("decode", [[1, 2], [4]], [7, 3], [1, 1], lease))["main"]
    second = res.plan(DSAStep(), _kv_step("decode", [[3, 5], [6]], [8, 2], [1, 1], lease))["main"]
    assert second.pos.data_ptr() == first.pos.data_ptr()
    assert second.pages.data_ptr() == first.pages.data_ptr()
    assert second.pos.tolist() == [7, 1] and second.pages[:3].tolist() == [3, 5, 6]
    assert second.host_pos is None and second.max_pools == 64 // 4  # the serving window's
    with pytest.raises(ValueError, match="sparse plan"):
        res.build_accelerator_graph_buffers(
            [CGSlotSpec(bucket=BucketKey("prefill", 1, 2 * sparse_mla.MAX_ROWS), slot=0,
                        config=None)], 1, 2 * sparse_mla.MAX_ROWS)


def test_a_captured_prefill_refuses_rows_past_its_bucket():
    """A captured prefill scores pools within its bucket's tokens, so rows past them (a later chunk of a long prompt)
    must run eager, where the score is as wide as the rows reach."""
    from mstar.engine.resources.base import CGSlotSpec
    from mstar.engine.resources.dsa.config import DSAStep
    from mstar.engine.resources.step import BucketKey, SlotLease

    res = _resource()
    bucket = BucketKey("prefill", bs=1, num_tokens=8)
    res.build_accelerator_graph_buffers([CGSlotSpec(bucket=bucket, slot=0, config=None)], 1, 8)
    lease = SlotLease(slot=0, bucket=bucket)
    res.plan(DSAStep(), _kv_step("prefill", [[1, 2]], [8], [8], lease))
    with pytest.raises(RuntimeError, match="past its"):
        res.plan(DSAStep(), _kv_step("prefill", [[1, 2, 3]], [12], [4], lease))
