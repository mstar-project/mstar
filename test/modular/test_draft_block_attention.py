"""`DraftBlock`: a block drafter's rows see the row's kept entries and this step's adds both ways, less the step's last
``hide_last`` adds, which only pad the block to the step's span.

On a paged array it binds to FlashInfer's non-causal paged kernel as ``AttentionConfig.hide_last``, and the manager
cuts each row's keys off its host plan (`PagedIndptrs.hide_last`). A spec field and not a step's, so every backend
that plans otherwise (the rest, a resident step's graph, a split step's per-rank plans, a placed pool's partners)
refuses it at startup instead of attending to the hidden keys. The cut is checked on the CPU, the kernel against a
dense reference on CUDA.
"""

from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from test_attn_backend_auto import attention_spec, kv_info, paged

from mstar import platforms
from mstar.engine.resources import Segment, StepContext, SubmoduleStep
from mstar.engine.resources.attn import aiter as rocm_attn
from mstar.engine.resources.attn.base import AttentionManager, aiter_paged_refusal
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    BlockCausalAttentionSpec,
    VerifyBackend,
)
from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper, fa3_paged_unavailable_reason
from mstar.engine.resources.attn.flashinfer import FlashInferManager
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.format import PlainKV
from mstar.engine.resources.kv.plan import KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.state import Array, ArrayStep, Attend, Bidirectional, DraftBlock, KVEntry, Read
from mstar.engine.state.adapters import StateSetup, _resolve, build_handle, build_specs, state_steps
from mstar.platforms import CpuPlatform, RocmPlatform

PAGE = 4


@pytest.fixture(autouse=True)
def cpu_process(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)


def _views(stored, span, pages_of):
    return [
        SequenceView(request_id=i, label="main", page_idxs=pages_of[i], length=n + span, to_compute=span)
        for i, n in enumerate(stored)
    ]


# The mask


def test_a_draft_block_hides_at_least_one_row():
    for hidden in (0, -1, True, 1.0):
        with pytest.raises(ValueError, match="hide_last must be a positive int"):
            DraftBlock(hide_last=hidden)
    mask = DraftBlock(hide_last=1)
    assert not mask.uses_query_position and mask.sees_step_whole


# The cut


def test_the_cut_drops_each_row_s_last_keys_and_keeps_its_queries():
    views = _views([5, 7], 4, {0: [3, 4, 5], 1: [8, 9, 10]})
    cut = build_paged_indptrs(views, PAGE).hide_last(PAGE, 1)
    assert cut.qo_indptr.tolist() == [0, 4, 8], "every row keeps its queries"
    # 9 and 11 keys less one: row 0 loses its third page
    assert cut.paged_kv_indptr.tolist() == [0, 2, 5] and cut.paged_kv_indices.tolist() == [3, 4, 8, 9, 10]
    assert cut.paged_kv_last_page_len.tolist() == [4, 2] and cut.kv_lens.tolist() == [8, 10]
    # what a plan of the shorter rows would hold, but the queries
    shorter = build_paged_indptrs([v._replace(length=v.length - 1, page_idxs=v.page_idxs[:2] if v.request_id == 0
                                              else v.page_idxs) for v in views], PAGE)
    for field in ("paged_kv_indptr", "paged_kv_indices", "paged_kv_last_page_len", "kv_lens"):
        assert getattr(cut, field).tolist() == getattr(shorter, field).tolist(), field


def test_the_cut_refuses_a_row_that_appends_fewer_or_would_see_nothing():
    views = _views([5, 7], 4, {0: [3, 4, 5], 1: [8, 9, 10]})
    with pytest.raises(ValueError, match="row 0 appends 4 keys, and the step hides the last 5"):
        build_paged_indptrs(views, PAGE).hide_last(PAGE, 5)
    fresh = [SequenceView("a", "main", [3], length=1, to_compute=1)]
    with pytest.raises(ValueError, match="row 0 holds 1 keys, and with the last 1 hidden its queries would see none"):
        build_paged_indptrs(fresh, PAGE).hide_last(PAGE, 1)


def test_the_cut_leaves_a_packed_capture_s_empty_padding_row():
    """A packed replay pads with rows of no queries and no keys, which attend nothing."""
    views = [*_views([5], 4, {0: [3, 4, 5]}), SequenceView(-1, "main", [], length=0, to_compute=0)]
    plain = build_paged_indptrs(views, PAGE)
    cut = plain.hide_last(PAGE, 1)
    assert cut.qo_indptr.tolist() == [0, 4, 4] and cut.paged_kv_indptr.tolist() == [0, 2, 2]
    assert cut.kv_lens.tolist() == [8, plain.kv_lens.tolist()[1]], "the padding row's plan stays as it was"


# The binding


def _array(mask) -> Array:
    return Array("kv", nodes={"LLM"}, layers={0}, entry=KVEntry(heads=2, head_dim=8), max_len=64,
                 reads={"draft": Read(mask=mask, op=Attend(q_heads=4))})


def test_a_draft_block_read_plans_a_non_causal_spec_that_hides_its_rows():
    (_, spec) = build_specs([_array(DraftBlock(hide_last=2))])
    assert isinstance(spec, AttentionSpec) and spec.config.hide_last == 2
    (_, plain) = build_specs([_array(Bidirectional())])
    assert plain.config.hide_last == 0, "Bidirectional sees the whole step"
    array = _array(DraftBlock(hide_last=2))
    kv = SimpleNamespace(layer_view=lambda i: None)
    handle = build_handle(array, {"kv": kv, "draft": object()}, _resolve([array], StateSetup()))
    step = SubmoduleStep(segments=[Segment(1, "main", 4)], state={"kv": ArrayStep(keep=False)})
    step.set_ctx(StepContext(request_ids=(1,), graph_walk="decode", slot=0, capture=False))
    attention = state_steps(step, {"kv": handle}).steps["draft"]
    assert isinstance(attention, AttentionStep) and attention.causal is False


# The manager


class _Recorder:
    """A FlashInfer wrapper that records what it is planned with."""

    def plan(self, **kwargs):
        self.planned = kwargs


def _manager(monkeypatch, hide_last=1):
    manager = AttentionManager.build(attention_spec(hide_last=hide_last), kv_info(paged(PAGE)))
    wrapper = _Recorder()
    monkeypatch.setattr(manager, "_eager_wrapper", lambda *a: wrapper)
    return manager, wrapper


def _ctx(views):
    ctx = StepContext(request_ids=tuple(v.request_id for v in views), graph_walk="decode", slot=0, capture=False)
    ctx.plan_results["kv"] = KVPlanOutputs({"main": KVPlanOutput(build_paged_indptrs(views, PAGE), views)})
    return ctx


def test_flashinfer_plans_the_cut_non_causally(monkeypatch):
    views = _views([5, 7], 4, {0: [3, 4, 5], 1: [8, 9, 10]})
    manager, wrapper = _manager(monkeypatch)
    manager.plan(AttentionStep(causal=False), _ctx(views))
    assert wrapper.planned["causal"] is False
    assert wrapper.planned["kv_lens"].tolist() == [8, 10], "each row's last key is hidden"
    assert wrapper.planned["paged_kv_indices"].tolist() == [3, 4, 8, 9, 10]
    assert wrapper.planned["qo_indptr"].tolist() == [0, 4, 8]
    with pytest.raises(ValueError, match="this step is causal"):
        manager.plan(AttentionStep(causal=True), _ctx(views))
    plain, wrapper = _manager(monkeypatch, hide_last=0)
    plain.plan(AttentionStep(causal=False), _ctx(views))
    assert wrapper.planned["kv_lens"].tolist() == [9, 11], "no hide_last plans every key"


def test_a_hidden_row_is_a_spec_of_its_own():
    manager = AttentionManager.build(attention_spec(hide_last=1), kv_info(paged(PAGE)))
    plain = AttentionManager.build(attention_spec(), kv_info(paged(PAGE)))
    assert manager.fingerprint() != plain.fingerprint(), "the hidden keys shape every later layer's K/V"


# Refusals: what plans a step's keys elsewhere


@pytest.mark.parametrize("backend", [
    AttnBackend.DENSE, AttnBackend.XPU_PAGED, AttnBackend.FLEX, AttnBackend.FLASHINFER_MLA, AttnBackend.AITER,
])
def test_the_other_backends_refuse_a_hidden_row(backend):
    with pytest.raises(ValueError, match="ignores hide_last; only 'flashinfer' read it"):
        AttentionManager.build(attention_spec(hide_last=1, backend=backend), kv_info(paged(PAGE)))


def test_rocm_auto_runs_a_hidden_row_on_flashinfer(monkeypatch):
    """At pages of 128 AUTO is AITER on ROCm, which reads no hide_last."""
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    # both of AMD's installs import
    monkeypatch.setattr(rocm_attn, "aiter_paged_unavailable_reason", lambda: None)
    monkeypatch.setattr(rocm_attn, "flashinfer_rocm_unavailable_reason", lambda: None)
    info = kv_info(paged(128))
    assert aiter_paged_refusal(attention_spec(hide_last=1), paged(128), info) == "a hide_last"
    assert aiter_paged_refusal(attention_spec(), paged(128), info) is None
    manager = AttentionManager.build(attention_spec(hide_last=1), info)
    assert type(manager) is FlashInferManager and manager._hide_last == 1
    with pytest.raises(ValueError, match="ignores hide_last"):
        AttentionManager.build(attention_spec(hide_last=1, backend=AttnBackend.AITER), info)


def test_a_resident_step_refuses_a_hidden_row():
    manager = AttentionManager.build(attention_spec(hide_last=1), kv_info(paged(PAGE)))
    assert "hide_last" in manager.resident_refusal()
    assert AttentionManager.build(attention_spec(), kv_info(paged(PAGE))).resident_refusal() is None


def test_a_split_step_refuses_a_hidden_row():
    manager = AttentionManager.build(attention_spec(hide_last=1), kv_info(paged(PAGE)))
    assert manager.supports_split_steps is False
    assert AttentionManager.build(attention_spec(), kv_info(paged(PAGE))).supports_split_steps is True
    shard = SimpleNamespace(stripe_pool=None)
    refusals = attention_spec(hide_last=1).split_step_refusals("node", shard, 1, 2, {})
    assert len(refusals) == 1 and "so node 'node' can't split its steps" in refusals[0]
    assert attention_spec().split_step_refusals("node", shard, 1, 2, {}) == []


def test_a_placed_pool_refuses_a_hidden_row():
    placed = PagedKVConfig(num_layers=2, num_kv_heads=2, head_dim=64, num_qo_heads=4, max_seq_len=1024,
                           max_num_pages=16, page_size=PAGE, context_parallel=True)
    with pytest.raises(ValueError, match="hide_last is unsupported over KV pool"):
        AttentionManager.build(attention_spec(hide_last=1), kv_info(placed))


def test_a_hidden_row_needs_a_non_causal_attention_of_whole_blocks():
    for hidden in (-1, True):
        with pytest.raises(ValueError, match="hide_last must be an int >= 0"):
            AttentionConfig(kv_cache="kv", hide_last=hidden)
    with pytest.raises(ValueError, match="a sliding_window attends causally"):
        AttentionConfig(kv_cache="kv", hide_last=1, sliding_window=8)
    with pytest.raises(ValueError, match="takes no hide_last"):
        BlockCausalAttentionSpec(resource_key="bc", nodes={"node"}, config=AttentionConfig(kv_cache="kv", hide_last=1),
                                 block_size=4)


# The kernel


def _dense(q, k_rows, v_rows, stored, span, hidden):
    """Each row's block of queries over its keys but the last ``hidden``, unmasked."""
    out, at = [], 0
    for i, n in enumerate(stored):
        keys = n + span - hidden
        qi = q[at:at + span].float()
        k, v = k_rows[i][:keys].float(), v_rows[i][:keys].float()
        group = qi.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        scores = torch.einsum("qhd,khd->hqk", qi, k) / qi.shape[-1] ** 0.5
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
        at += span
    return torch.cat(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("heads, kv_heads, page, stored, span, dim, hidden", [
    (8, 2, 16, [37, 130, 5], 8, 128, 1),
    # DSpark on Qwen3-8B: 32 query and 8 KV heads of 128, pages of 128, k = 7
    (32, 8, 128, [37, 300, 5, 1021], 8, 128, 1),
    (16, 4, 16, [37, 300, 5, 1021], 4, 256, 2),
], ids=["toy", "qwen3_8b_dspark", "head_dim_256_two_hidden"])
# a step that doesn't verify, and a verify step on each `verify_backend` (FA3 reads the lengths the host plan cut)
@pytest.mark.parametrize("verify", [None, "flashinfer", "fa3"])
def test_the_manager_s_plan_attends_as_the_mask_says(
    monkeypatch, heads, kv_heads, page, stored, span, dim, hidden, verify,
):
    monkeypatch.setattr(platforms, "resolve_platform", platforms.CudaPlatform)
    pytest.importorskip("flashinfer")
    device = torch.device("cuda", torch.cuda.current_device())
    if verify == "fa3" and (reason := fa3_paged_unavailable_reason(device, dim, torch.bfloat16)) is not None:
        pytest.skip(reason)
    torch.manual_seed(0)
    pages_per = [-(-(n + span) // page) for n in stored]
    total = sum(pages_per) + 1
    cache = torch.randn(total, 2, page, kv_heads, dim, device=device, dtype=torch.bfloat16)
    order = (torch.randperm(total - 1) + 1).tolist()
    pages_of, at = {}, 0
    for i, count in enumerate(pages_per):
        pages_of[i], at = order[at:at + count], at + count
    k_rows = [cache[pages_of[i], 0].reshape(-1, kv_heads, dim) for i in range(len(stored))]
    v_rows = [cache[pages_of[i], 1].reshape(-1, kv_heads, dim) for i in range(len(stored))]
    q = torch.randn(len(stored) * span, heads, dim, device=device, dtype=torch.bfloat16)
    config = PagedKVConfig(num_layers=1, num_kv_heads=kv_heads, head_dim=dim, num_qo_heads=heads,
                           max_seq_len=2048, max_num_pages=total, page_size=page)
    info = dataclasses.replace(kv_info(config), device=device)
    verifying = {} if verify is None else dict(verify_span=span, verify_backend=VerifyBackend.parse(verify))
    manager = AttentionManager.build(attention_spec(hide_last=hidden, **verifying), info)
    kv = SimpleNamespace(placement=None, kv_cache=SimpleNamespace(format=PlainKV(torch.bfloat16)))
    manager.bind_dependencies({"kv": kv})
    views = [SequenceView(i, "main", pages_of[i], length=n + span, to_compute=span) for i, n in enumerate(stored)]
    ctx = StepContext(request_ids=tuple(range(len(stored))), graph_walk="decode", slot=0, capture=False)
    ctx.plan_results["kv"] = KVPlanOutputs({"main": KVPlanOutput(build_paged_indptrs(views, page), views)})
    manager.plan(AttentionStep(causal=False, verify=verify is not None), ctx)
    assert isinstance(manager._current_plan_states["main"], FA3PagedWrapper) is (verify == "fa3")
    out = manager.run(q, label="main", kv_cache_layer=cache)
    torch.testing.assert_close(out.float(), _dense(q, k_rows, v_rows, stored, span, hidden), rtol=2e-2, atol=2e-2)
