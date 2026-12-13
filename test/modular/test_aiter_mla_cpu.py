"""CPU checks of the AITER MLA manager (``attn/aiter_mla.py``) and of how ``AUTO`` picks the
MLA kernels per platform.

The kernels only run on ROCm (``test/rocm/test_aiter_mla.py``). Here a stand-in for AITER's
Triton MLA module computes what its kernels compute, from the block table, ``cu_seqlens_q``
and ``seqused_k`` the manager staged, so a wrong sub-page, length or row shows up as a wrong
output against MLA over each request's own latents.
"""

import sys
import types

import numpy as np
import pytest
import torch

from mstar import platforms
from mstar.engine.resources.attn import aiter_mla
from mstar.engine.resources.attn.aiter_mla import (
    MAX_DECODE_QUERIES,
    AiterMLAManager,
    subpage_rows,
    subpage_size,
    uniform_rows,
)
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    mla_backend,
    mla_rope_slot,
)
from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv.config import KVLayout, KVSpec, PagedKVConfig
from mstar.engine.resources.kv.plan import (
    SINK_PAGE,
    KVPlanOutput,
    KVPlanOutputs,
    SequenceView,
    build_paged_indptrs,
)
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform

CPU = torch.device("cpu")
PAGE = 64
POOL = 16
RANK, ROPE, HEADS = 32, 16, 4
SCALE = 0.125


@pytest.fixture(autouse=True)
def cpu_process(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)
    monkeypatch.setattr(aiter_mla, "aiter_mla_unavailable_reason", lambda: None)


def mla_config(rope=ROPE, page=PAGE, **kw) -> PagedKVConfig:
    return PagedKVConfig(
        num_layers=1, num_kv_heads=1, head_dim=RANK + rope, num_qo_heads=HEADS,
        max_seq_len=512, max_num_pages=POOL, page_size=page, layout=KVLayout.MLA,
        kv_lora_rank=RANK, qk_rope_head_dim=rope, **kw,
    )


def manager(**kw) -> AiterMLAManager:
    return AiterMLAManager("kv", CPU, torch.bfloat16, mla_config(**kw), sm_scale=SCALE)


def view(rid, pages, length, to_compute) -> SequenceView:
    return SequenceView(request_id=rid, label="main", page_idxs=pages, length=length, to_compute=to_compute)


def context(views, lease=None, preplan=False, slot=0) -> StepContext:
    ctx = StepContext(
        request_ids=[v.request_id for v in views], graph_walk="w", slot=slot, capture=False,
        is_preplan=preplan, slot_lease=lease,
    )
    ctx.plan_results = {"kv": KVPlanOutputs(
        {"main": KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, PAGE), views=views)},
    )}
    return ctx


def lease(bs, tokens, slot=0) -> SlotLease:
    return SlotLease(slot=slot, bucket=BucketKey(graph_walk="w", bs=bs, num_tokens=tokens))


# --- the stand-in kernels: what AITER's compute, from the staged plan -------------


def _rows_attention(q, kv, cu, used, table, scale, rank, rope):
    """``q [T, H, rank + rope]`` over ``kv [blocks, tile, 1, rank + rope]`` through the block
    table, causal from each row's end: what both of AITER's MLA kernels return."""
    tile = kv.shape[1]
    out = torch.zeros(q.shape[0], q.shape[1], rank, dtype=torch.float32)
    for i in range(len(used)):
        lo, hi, n = int(cu[i]), int(cu[i + 1]), int(used[i])
        if hi == lo:
            continue
        blocks = table[i, : -(-n // tile)].long()
        keys = kv[blocks].reshape(-1, kv.shape[-1])[:n].float()
        s = torch.einsum("qhd,kd->hqk", q[lo:hi].float(), keys) * scale
        allowed = torch.arange(n)[None, :] <= torch.arange(hi - lo)[:, None] + (n - (hi - lo))
        p = torch.softmax(s.masked_fill(~allowed[None], float("-inf")), dim=-1)
        out[lo:hi] = torch.einsum("hqk,kd->qhd", p, keys[:, :rank])
    return out


@pytest.fixture
def kernels(monkeypatch):
    calls = []

    def prefill(q, kv, out, cu, used, max_k, table, scale, rank, rope, causal, qd, kd):
        assert causal and q.shape[-1] == rank + rope and kv.shape[2] == 1
        calls.append(("prefill", max_k))
        out.copy_(_rows_attention(q, kv, cu, used, table, scale, rank, rope))
        return out

    def decode(q, kv, out, cu, used, max_k, table, scale, rank, rope, causal, qd, kd):
        assert causal and q.shape[0] % len(used) == 0, "the decode kernel takes the same count a row"
        calls.append(("decode", max_k))
        out.copy_(_rows_attention(q, kv, cu, used, table, scale, rank, rope))
        return out

    module = types.ModuleType("aiter.ops.triton.attention.mla")
    module.mla_prefill_fwd, module.mla_decode_fwd = prefill, decode
    for name in ("aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton.attention"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.attention.mla", module)
    return calls


def _reference(q_nope, q_pe, layer, requests):
    """MLA over each request's own latents, gathered page by page from the pool:
    ``requests`` are ``(pages, length, queries)``, the queries the row's last."""
    res, start = [], 0
    for pages, length, n in requests:
        keys = layer[torch.tensor(pages)].reshape(-1, layer.shape[-1])[:length].float()
        q = torch.cat((q_nope[start:start + n], q_pe[start:start + n]), dim=-1).float()
        s = torch.einsum("qhd,kd->hqk", q, keys) * SCALE
        allowed = torch.arange(length)[None, :] <= torch.arange(n)[:, None] + (length - n)
        p = torch.softmax(s.masked_fill(~allowed[None], float("-inf")), dim=-1)
        res.append(torch.einsum("hqk,kd->qhd", p, keys[:, :RANK]))
        start += n
    return torch.cat(res)


def _layer():
    torch.manual_seed(0)
    return torch.randn(POOL, PAGE, RANK + ROPE, dtype=torch.bfloat16)


# --- staging ---------------------------------------------------------------------


def test_subpages_split_each_page_in_order():
    rows = aiter_mla._Rows(
        qo_indptr=np.array([0, 3, 4], np.int32), kv_lens=np.array([70, 5], np.int32),
        kv_indptr=np.array([0, 2, 3], np.int32), kv_indices=np.array([5, 2, 9], np.int32),
    )
    sub = subpage_rows(rows, 2)
    assert sub.kv_indptr.tolist() == [0, 4, 6]
    assert sub.kv_indices.tolist() == [10, 11, 4, 5, 18, 19]
    assert sub.kv_lens.tolist() == [70, 5] and sub.qo_indptr.tolist() == [0, 3, 4]
    assert subpage_rows(rows, 1) is rows


def test_tiles_are_subpages_of_a_long_page():
    assert subpage_size(128) == 32 and subpage_size(64) == 32 and subpage_size(16) == 16


@pytest.mark.parametrize("qo, uniform", [([0, 1, 2, 3], True), ([0, 3, 6], True), ([0, 2, 3], False), ([0], False)])
def test_uniform_rows(qo, uniform):
    assert uniform_rows(np.array(qo)) is uniform


def test_an_eager_step_names_subpages_and_runs_the_prefill_kernel(kernels):
    m = manager()
    layer = _layer()
    requests = [([3, 5], 100, 100), ([7], 40, 1), ([2, 4, 6], 150, 22)]
    m.plan(AttentionStep(), context([view(r, *req) for r, req in zip("abc", requests, strict=True)]))
    plan, decode = m._current_plans["main"]
    assert not decode
    assert plan.cu_seqlens_q.tolist() == [0, 100, 101, 123]
    assert plan.seqused_k.tolist() == [100, 40, 150]
    ratio = PAGE // subpage_size(PAGE)
    assert plan.block_table[0, : 2 * ratio].tolist() == [6, 7, 10, 11]
    assert plan.block_table[2, : 3 * ratio].tolist() == [4, 5, 8, 9, 12, 13]
    tokens = sum(r[2] for r in requests)
    q_nope, q_pe = torch.randn(tokens, HEADS, RANK), torch.randn(tokens, HEADS, ROPE)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    assert kernels == [("prefill", 150)]
    assert out.shape == (tokens, HEADS, RANK) and out.dtype == q_nope.dtype
    torch.testing.assert_close(out, _reference(q_nope, q_pe, layer, requests), atol=3e-2, rtol=3e-2)


def test_an_eager_decode_step_runs_the_decode_kernel(kernels):
    m = manager()
    layer = _layer()
    requests = [([3, 5], 100, 1), ([7], 40, 1)]
    m.plan(AttentionStep(), context([view(r, *req) for r, req in zip("ab", requests, strict=True)]))
    assert m._current_plans["main"].decode
    q_nope, q_pe = torch.randn(2, HEADS, RANK), torch.randn(2, HEADS, ROPE)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    assert kernels == [("decode", 100)]
    torch.testing.assert_close(out, _reference(q_nope, q_pe, layer, requests), atol=3e-2, rtol=3e-2)


def test_an_mtp_block_takes_the_decode_kernel_with_its_causal_tail(kernels):
    m = manager()
    layer = _layer()
    k = 3
    requests = [([3, 5], 90, k), ([7], 12, k)]
    m.plan(AttentionStep(), context([view(r, *req) for r, req in zip("ab", requests, strict=True)]))
    assert m._current_plans["main"].decode
    q_nope, q_pe = torch.randn(2 * k, HEADS, RANK), torch.randn(2 * k, HEADS, ROPE)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    assert kernels == [("decode", 90)]
    torch.testing.assert_close(out, _reference(q_nope, q_pe, layer, requests), atol=3e-2, rtol=3e-2)


def test_a_captured_decode_bucket_pins_its_kernel_and_buffers(kernels):
    m = manager()
    first = [view("a", [3], 5, 1), view("pad", [SINK_PAGE], 1, 1)]
    m.plan(AttentionStep(), context(first, lease(2, 2)))
    plan, decode = m._current_plans["main"]
    ratio = PAGE // subpage_size(PAGE)
    assert decode and (plan.max_seqlen_q, plan.max_seqlen_k) == (1, 512)
    # a row can name every sub-page of a max_seq_len stream, plus the sink column
    assert plan.block_table.shape == (2, (512 // PAGE) * ratio + 1)
    address = plan.block_table.data_ptr()
    second = [view("a", [3, 4], 70, 1), view("b", [6], 9, 1)]
    m.plan(AttentionStep(), context(second, lease(2, 2)))
    plan, _ = m._current_plans["main"]
    assert plan.block_table.data_ptr() == address, "a replay reads the captured address"
    assert plan.seqused_k.tolist() == [70, 9]
    layer = _layer()
    q_nope, q_pe = torch.randn(2, HEADS, RANK), torch.randn(2, HEADS, ROPE)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    assert kernels == [("decode", 512)]
    torch.testing.assert_close(
        out, _reference(q_nope, q_pe, layer, [([3, 4], 70, 1), ([6], 9, 1)]), atol=3e-2, rtol=3e-2)


def test_a_packed_bucket_runs_the_prefill_kernel_whatever_its_rows_hold(kernels):
    """A packed bucket is the prefill kernel even when its rows happen to be alike, so every
    replay runs the kernel its capture recorded."""
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 32, 32), view("b", [4], 32, 32)], lease(2, 64)))
    assert not m._current_plans["main"].decode
    m.plan(AttentionStep(), context([view("a", [3], 50, 50), view("b", [4], 14, 14)], lease(2, 64)))
    plan, decode = m._current_plans["main"]
    assert not decode and plan.max_seqlen_q == 64


def test_packed_replay_changes_lengths_on_the_same_pages(kernels):
    m = manager()
    layer = _layer()
    bucket = lease(2, 16)
    q, pe = torch.randn(16, HEADS, RANK), torch.randn(16, HEADS, ROPE)
    for requests in ([([3], 8, 8), ([4], 8, 8)], [([3], 12, 1), ([4], 9, 7)]):
        ctx = context([view(str(i), *row) for i, row in enumerate(requests)], bucket)
        ctx.force_prefill = True
        m.plan(AttentionStep(), ctx)
        out = m.run(q, kv_cache_layer=layer, q_pe=pe)
        expected = _reference(q, pe, layer, requests)
        torch.testing.assert_close(out[:len(expected)], expected, atol=3e-2, rtol=3e-2)
    assert kernels == [("prefill", 512), ("prefill", 512)]


def test_a_decode_bucket_refuses_rows_of_different_counts():
    m = manager()
    with pytest.raises(RuntimeError, match="expects 2 queries per row"):
        m.plan(AttentionStep(), context([view("a", [3], 5, 3), view("b", [4], 3, 1)], lease(2, 4)))


def test_a_decode_bucket_refuses_undersized_uniform_spans():
    """Uniform spans shorter than the bucket's captured per-row max_q would replay the decode
    kernel over mismatched rows."""
    m = manager()
    with pytest.raises(RuntimeError, match="expects 8 queries per row.*\\[4, 4\\]"):
        m.plan(AttentionStep(), context([view("a", [3], 10, 4), view("b", [4], 10, 4)], lease(2, 16)))


def test_a_padded_q_keeps_its_rows_and_attends_only_the_plans(kernels):
    m = manager()
    layer = _layer()
    m.plan(AttentionStep(), context([view("a", [3], 20, 1)]))
    q_nope, q_pe = torch.randn(4, HEADS, RANK), torch.randn(4, HEADS, ROPE)
    out = m.run(q_nope, kv_cache_layer=layer, q_pe=q_pe)
    assert out.shape[0] == 4
    torch.testing.assert_close(
        out[:1], _reference(q_nope[:1], q_pe[:1], layer, [([3], 20, 1)]), atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("q_rows, rope_rows", [(1, 2), (2, 1)])
def test_a_short_query_cannot_be_read_past_its_end(kernels, q_rows, rope_rows):
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 20, 2)]))
    with pytest.raises(ValueError, match="plan covers 2 tokens"):
        m.run(torch.zeros(q_rows, HEADS, RANK), kv_cache_layer=_layer(), q_pe=torch.zeros(rope_rows, HEADS, ROPE))


def test_preplan_is_promoted():
    m = manager()
    m.plan(AttentionStep(), context([view("a", [3], 5, 1)], lease(1, 1), preplan=True, slot=1))
    assert m._preplanned and not m._current_plans
    m.plan(AttentionStep(), context([view("a", [3], 5, 1)], lease(1, 1), slot=1))
    assert not m._preplanned and m._current_plans["main"].decode


def test_what_the_kernels_cannot_do_is_refused():
    m = manager()
    with pytest.raises(ValueError, match="context_only"):
        m.plan(AttentionStep(context_only=True), context([view("a", [3], 5, 1)]))
    with pytest.raises(ValueError, match="causal"):
        m.plan(AttentionStep(causal=False), context([view("a", [3], 5, 4)]))
    m.plan(AttentionStep(causal=False), context([view("a", [3], 5, 1)]))
    with pytest.raises(NotImplementedError, match="log-sum-exp"):
        m.run(torch.zeros(1, HEADS, RANK), kv_cache_layer=_layer(), q_pe=torch.zeros(1, HEADS, ROPE),
              return_lse=True)


@pytest.mark.parametrize("kw, match", [
    (dict(rope=0), "qk_rope_head_dim 0"),
    (dict(rope=8), "qk_rope_head_dim 8"),
    (dict(page=8), "page_size 8"),
    (dict(page=24), "page_size 24"),
    (dict(page=48), "page_size 48"),
])
def test_a_cache_the_kernels_cannot_read_is_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        manager(**kw)


def test_a_missing_aiter_is_a_build_error(monkeypatch):
    monkeypatch.setattr(aiter_mla, "aiter_mla_unavailable_reason", lambda: "ImportError: no aiter")
    with pytest.raises(RuntimeError, match="no aiter"):
        manager()


def test_decode_queries_bound():
    assert MAX_DECODE_QUERIES >= 4, "an MTP verify block of 3 drafts is a decode step"


# --- AUTO over an MLA cache ------------------------------------------------------


def info(config: PagedKVConfig, device: torch.device = CPU) -> EngineResourceInfo:
    spec = KVSpec(resource_key="kv", nodes={"node"}, config=config)
    return EngineResourceInfo(device=device, compute_dtype=torch.bfloat16, dependencies={"kv": spec})


def mla_spec(backend=AttnBackend.AUTO) -> AttentionSpec:
    return AttentionSpec(resource_key="attn", nodes={"node"},
                         config=AttentionConfig(kv_cache="kv", backend=backend, sm_scale=SCALE))


@pytest.mark.parametrize("platform, expected", [
    (CpuPlatform, AttnBackend.FLASHINFER_MLA),
    (CudaPlatform, AttnBackend.FLASHINFER_MLA),
    (RocmPlatform, AttnBackend.AITER_MLA),
])
def test_auto_over_an_mla_cache_is_the_platforms_mla_kernel(monkeypatch, platform, expected):
    monkeypatch.setattr(platforms, "resolve_platform", platform)
    assert mla_backend(torch.device("cuda")) is expected
    assert mla_backend(CPU) is AttnBackend.FLASHINFER_MLA


@pytest.mark.parametrize("hip, expected_backend, expected_slot", [
    (None, AttnBackend.FLASHINFER_MLA, 0),
    ("6.4", AttnBackend.AITER_MLA, 16),
])
def test_mla_spec_helpers_use_torch_build_without_discovering_gpus(
    monkeypatch, hip, expected_backend, expected_slot,
):
    """Conductor and data worker lower specs without a GPU: device=None reads built_for_platform(),
    never resolve_platform() / torch.cuda.is_available()."""
    def fail_resolve():
        raise AssertionError("device=None must not trigger device discovery")

    monkeypatch.setattr(platforms, "resolve_platform", fail_resolve)
    monkeypatch.setattr(torch.version, "hip", hip)
    assert mla_backend() is expected_backend
    assert mla_rope_slot(0) == expected_slot
    assert mla_rope_slot(64) == 64


def test_auto_builds_flashinfer_mla_off_rocm():
    assert type(AttentionManager.build(mla_spec(), info(mla_config()))) is FlashInferMLAManager


def test_auto_builds_aiter_mla_on_rocm(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    monkeypatch.setattr(aiter_mla, "aiter_mla_unavailable_reason", lambda: None)
    # CPU resources keep FlashInfer's torch fallback even on a ROCm host
    assert type(AttentionManager.build(mla_spec(), info(mla_config(), CPU))) is FlashInferMLAManager
    manager = AttentionManager.build(mla_spec(), info(mla_config(), torch.device("cuda")))
    assert type(manager) is AiterMLAManager and manager.uses_kernel


def test_flashinfer_mla_named_on_rocm_is_refused(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    with pytest.raises(RuntimeError, match="'auto' or 'aiter_mla'"):
        AttentionManager.build(mla_spec(AttnBackend.FLASHINFER_MLA), info(mla_config(), torch.device("cuda")))


def test_aiter_mla_named_off_rocm_is_refused(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    with pytest.raises(RuntimeError, match="runs on AMD GPUs"):
        AttentionManager.build(mla_spec(AttnBackend.AITER_MLA), info(mla_config(), torch.device("cuda")))


def test_aiter_mla_refuses_a_context_parallel_pool(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    with pytest.raises(ValueError, match="context-parallel"):
        AttentionManager.build(mla_spec(), info(mla_config(context_parallel=True), torch.device("cuda")))


@pytest.mark.parametrize("platform, device, rope, slot", [
    (CpuPlatform, torch.device("cuda"), 0, 0),
    (CudaPlatform, torch.device("cuda"), 0, 0),
    (RocmPlatform, torch.device("cuda"), 0, 16),
    (RocmPlatform, CPU, 0, 0),
    (CudaPlatform, torch.device("cuda"), 64, 64),
    (RocmPlatform, torch.device("cuda"), 64, 64),
])
def test_a_nope_cache_keeps_a_rope_slot_on_rocm(monkeypatch, platform, device, rope, slot):
    monkeypatch.setattr(platforms, "resolve_platform", platform)
    assert mla_rope_slot(rope, device) == slot


def test_cpu_fallback_with_zero_rope_slot_matches_nope(monkeypatch):
    """A CPU stand-in under a ROCm build lowers a 16-wide zero rope slot and runs FlashInfer's
    torch fallback; the zero rope dot leaves NoPE outputs identical to rope_slot=0."""
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    torch.manual_seed(0)
    ckv = torch.randn(POOL, PAGE, RANK, dtype=torch.bfloat16)
    padded = torch.cat((ckv, torch.zeros(POOL, PAGE, 16, dtype=torch.bfloat16)), dim=-1)
    q = torch.randn(3, HEADS, RANK, dtype=torch.bfloat16)
    views = [view("a", [2], 10, 2), view("b", [5], 6, 1)]

    m_nope = AttentionManager.build(mla_spec(), info(mla_config(rope=0), CPU))
    m_pad = AttentionManager.build(mla_spec(), info(mla_config(rope=16), CPU))
    assert type(m_nope) is FlashInferMLAManager and type(m_pad) is FlashInferMLAManager
    m_nope.plan(AttentionStep(), context(views))
    m_pad.plan(AttentionStep(), context(views))
    out_nope = m_nope.run(q, kv_cache_layer=ckv, q_pe=q.new_empty(*q.shape[:2], 0))
    out_pad = m_pad.run(q, kv_cache_layer=padded, q_pe=q.new_zeros(*q.shape[:2], 16))
    assert torch.equal(out_pad, out_nope)


def test_glm53_flash_state_keeps_a_zero_rope_slot_on_rocm(monkeypatch):
    from mstar.engine.resources.kv.config import KVSpec
    from mstar.engine.state.adapters import build_specs
    from mstar.model.glm5_next.glm5_next_model import KV_CACHE, Glm5NextModel

    def fail_resolve():
        raise AssertionError("build_specs must not trigger GPU discovery")

    monkeypatch.setattr(platforms, "resolve_platform", fail_resolve)
    monkeypatch.setattr(torch.version, "hip", None)
    model = Glm5NextModel("x", config_variant="reduced")
    specs = {s.resource_key: s for s in build_specs(model.declare_state())}
    assert isinstance(specs[KV_CACHE], KVSpec) and specs[KV_CACHE].config.qk_rope_head_dim == 0

    monkeypatch.setattr(torch.version, "hip", "6.4")
    specs_rocm = {s.resource_key: s for s in build_specs(model.declare_state())}
    assert specs_rocm[KV_CACHE].config.qk_rope_head_dim == 16
    assert specs_rocm[KV_CACHE].config.head_dim == model.config.kv_lora_rank + 16
