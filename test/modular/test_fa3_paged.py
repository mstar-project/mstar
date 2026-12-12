"""FlashAttention-3's paged kernel for verify steps (`FA3PagedWrapper`), and the choice of it
(`AttentionConfig.verify_backend`): the host plan's page table and lengths, the resident gather,
the install hint, the refusals, and the manager's routing are checked on the CPU; the kernel
against a dense reference and against FlashInfer needs CUDA and ``flash_attn_3`` (Hopper).
`test_fa3_paged_spans.py` checks every span the kernel is allowed for reads past a row's length.
"""
from __future__ import annotations

import logging
import re
import types
from pathlib import Path

import pytest
import torch

from mstar.engine.resources import BucketKey, SlotLease
from mstar.engine.resources.attn import fa3_paged
from mstar.engine.resources.attn import flashinfer as fi_mod
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    FA3_VERIFY_MAX_SPAN,
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    AttnBackend,
    VerifyBackend,
)
from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper, fa3_install_hint, fa3_paged_unavailable_reason
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.format import Fp8KV, KVFormatName, KVQuant, PlainKV
from mstar.engine.resources.kv.plan import SequenceView, build_paged_indptrs

PAGE = 4
CPU = torch.device("cpu")
REPO = Path(__file__).resolve().parents[2]


def _views(lengths, span, pages_of):
    return [
        SequenceView(request_id=i, label="main", page_idxs=pages_of[i], length=n + span, to_compute=span)
        for i, n in enumerate(lengths)
    ]


# ---- the wrapper (CPU) ----

@pytest.mark.parametrize("causal", [True, False])
def test_the_host_plan_stages_the_block_lengths(causal):
    span, lengths = 4, [5, 9, 2]
    pages_of = {0: [3, 4, 5], 1: [6, 7, 8, 11], 2: [12, 13]}
    indptrs = build_paged_indptrs(_views(lengths, span, pages_of), PAGE)
    wrapper = FA3PagedWrapper(page_size=PAGE, table_width=16, device=CPU, span=span, causal=causal)
    wrapper.plan(**indptrs.to_kwargs_dict())
    assert wrapper._seqused.tolist() == [n + span for n in lengths]
    assert wrapper._qo_indptr_buf.tolist() == [0, 4, 8, 12]
    for row, pages in pages_of.items():
        assert wrapper._page_table[row, : len(pages)].tolist() == pages
    with pytest.raises(ValueError, match=r"rows of at most 4 queries; got \[5\]"):
        bad = build_paged_indptrs(_views([3], 5, {0: [1, 2]}), PAGE)
        wrapper.plan(**bad.to_kwargs_dict())


@pytest.mark.parametrize("captured", [False, True])
def test_a_plan_takes_rows_of_any_span_up_to_its_own(captured):
    """A verify row adds a block of 1 to verify_span entries, and a packed capture pads with empty rows."""
    lengths, spans = [5, 9, 2, 0], [4, 1, 3, 0]
    views = [SequenceView(request_id=i, label="main", page_idxs=list(range(1 + 4 * i, 1 + 4 * i + -(-(n + s) // PAGE))),
                          length=n + s, to_compute=s) for i, (n, s) in enumerate(zip(lengths, spans, strict=True))]
    wrapper = FA3PagedWrapper(page_size=PAGE, table_width=16, device=CPU, span=4, batch_size=4,
                              accelerator_graph=captured)
    wrapper.plan(**build_paged_indptrs(views, PAGE).to_kwargs_dict())
    assert wrapper._seqused.tolist() == [9, 10, 5, 0]
    assert wrapper._qo_indptr_buf.tolist() == [0, 4, 5, 8, 8]
    # the kernel reads the plan's 8 queries, and a captured bucket's padding past them
    for tokens in (7, 9)[: 1 if captured else 2]:
        with pytest.raises(ValueError, match=f"planned 8 queries, got {tokens}"):
            wrapper.run(torch.zeros(tokens, 2, 8), torch.zeros(1, 2, PAGE, 1, 8))


def test_a_resident_step_reads_lengths_and_pages_off_the_tables():
    span, width = 4, 5
    stride, col = 1 + width, 1
    # three slots plus the trash row: [kv_len, block table...]
    store = torch.zeros(4 * stride, dtype=torch.long)
    table = store.view(4, stride)
    table[1, 0], table[1, 1:4] = 6, torch.tensor([7, 8, 9])
    table[2, 0], table[2, 1:3] = 3, torch.tensor([10, 11])
    wrapper = FA3PagedWrapper(page_size=PAGE, table_width=width, device=CPU, span=span, batch_size=3,
                              accelerator_graph=True)
    slots = torch.tensor([2, 1, 0])  # the last a padding row on the trash row
    wrapper._qo_indptr_buf.zero_()  # as a host plan of other rows left it
    wrapper.gather_resident(store, slots, table[slots, 0], stride, col)
    assert wrapper._seqused.tolist() == [3 + span, 6 + span, span]
    assert wrapper._page_table[0, :2].tolist() == [10, 11]
    assert wrapper._page_table[1, :3].tolist() == [7, 8, 9]
    assert wrapper._page_table[2].eq(0).all()
    assert wrapper._qo_indptr_buf.tolist() == [0, 4, 8, 12]


def test_fa3_is_refused_off_hopper_with_a_reason():
    reason = fa3_paged_unavailable_reason(CPU, 128, torch.bfloat16)
    if torch.cuda.is_available() and reason is None:
        pytest.skip("this machine runs paged FA3")
    assert isinstance(reason, str) and reason


# ---- installing it ----

@pytest.mark.parametrize("torch_cuda, tag", [("12.6", "cu126"), ("12.9", "cu129"), ("13.0", "cu130"),
                                             ("13.2", "cu132")])
def test_the_install_hint_names_the_wheel_for_torchs_cuda(torch_cuda, tag):
    """A wheel built for another CUDA than torch's fails to import, so the tag comes from torch, not the driver, and
    the install replaces a wheel of the same version built for another CUDA."""
    hint = fa3_install_hint(torch_cuda)
    assert f"--reinstall-package flash-attn-3 flash_attn_3=={fa3_paged.FA3_VERSION}" in hint
    assert hint.endswith(f"--index-url https://download.pytorch.org/whl/{tag}")
    assert fa3_install_hint(None) == "flash_attn_3 needs a CUDA build of torch"


def test_the_install_docs_run_the_command_the_hint_names():
    """No extra installs flash_attn_3, so the docs' command is the install path."""
    text = (REPO / "docs/mintlify/installation.mdx").read_text()
    assert f"--reinstall-package flash-attn-3 flash_attn_3=={fa3_paged.FA3_VERSION}" in text
    assert "torch.version.cuda" in text


# ---- choosing it ----

def test_verify_backend_takes_auto_fa3_or_flashinfer():
    assert AttentionConfig(kv_cache="kv").verify_backend is VerifyBackend.AUTO
    assert AttentionConfig(kv_cache="kv", verify_backend="fa3").verify_backend is VerifyBackend.FA3
    with pytest.raises(ValueError, match="verify_backend must be auto, fa3 or flashinfer, not 'fa2'"):
        AttentionConfig(kv_cache="kv", verify_backend="fa2")
    with pytest.raises(ValueError, match="verify_span must be a positive int"):
        AttentionConfig(kv_cache="kv", verify_span=0)


def test_fa3_named_past_its_widest_span_is_refused_before_anything_builds():
    """In the config and in the deployment's YAML, before a worker spawns."""
    wide = FA3_VERIFY_MAX_SPAN + 1
    AttentionConfig(kv_cache="kv", verify_span=FA3_VERIFY_MAX_SPAN, verify_backend="fa3")
    with pytest.raises(ValueError, match=f"up to {FA3_VERIFY_MAX_SPAN}, and KV 'kv' verifies spans of {wide}"):
        AttentionConfig(kv_cache="kv", verify_span=wide, verify_backend="fa3")
    spec = AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(kv_cache="kv", verify_span=wide))
    spec.apply_yaml_overrides(verify_backend="flashinfer")
    with pytest.raises(ValueError, match="name auto or flashinfer"):
        spec.apply_yaml_overrides(verify_backend="fa3")


@pytest.mark.parametrize("backend", [AttnBackend.AITER, AttnBackend.DENSE, AttnBackend.XPU_PAGED])
def test_a_backend_that_ignores_verify_backend_refuses_it(backend):
    spec = AttentionSpec(resource_key="attn", nodes={"LLM"},
                         config=AttentionConfig(kv_cache="kv", verify_span=4, verify_backend="fa3"))
    with pytest.raises(ValueError, match="ignores verify_backend; only 'flashinfer' read it"):
        AttentionManager._refuse_unread(spec, backend)
    AttentionManager._refuse_unread(spec, AttnBackend.FLASHINFER)


def _manager(monkeypatch, fa3_reason=None, verify_backend="fa3", span=4, heads=(2, 1), fmt=None, **kwargs):
    """A CPU FlashInferManager bound to a pool in ``fmt`` (bf16 by default), whose FlashInfer wrappers are stand-ins,
    FA3 reported runnable over 16-bit pages unless ``fa3_reason``."""
    def reason(device, head_dim, dtype):
        return fa3_reason if dtype.itemsize == 2 else f"paged FA3 reads 16-bit pages, not {dtype}"

    monkeypatch.setattr(fa3_paged, "fa3_paged_unavailable_reason", reason)
    monkeypatch.setattr(fi_mod, "FlashInferPrefillWrapper", _Planned)
    monkeypatch.setattr(fi_mod, "FlashInferDecodeWrapper", _Planned)
    kv_config = PagedKVConfig(
        num_layers=1, head_dim=8, num_qo_heads=heads[0], num_kv_heads=heads[1], page_size=PAGE, max_num_pages=40,
        max_seq_len=64,
    )
    manager = fi_mod.FlashInferManager("kv", CPU, torch.bfloat16, kv_config, verify_span=span,
                                       verify_backend=VerifyBackend.parse(verify_backend), **kwargs)
    pool = types.SimpleNamespace(placement=None, kv_cache=types.SimpleNamespace(format=fmt or PlainKV(torch.bfloat16)))
    manager.bind_dependencies({"kv": pool})
    manager._workspaces = types.SimpleNamespace(get=lambda label, slot: None)
    return manager


class _Planned:
    def __init__(self, **kwargs):
        pass

    def plan(self, **kwargs):
        self.planned = kwargs


def _plan(manager, step, span=4, lengths=(5, 9), lease=None, resident=None):
    """Plans a step whose rows hold ``lengths`` and add ``span`` each (or a span per row)."""
    spans = span if isinstance(span, tuple) else (span,) * len(lengths)
    views = [
        SequenceView(request_id=i, label="main", page_idxs=list(range(1 + 8 * i, 1 + 8 * i + -(-(n + s) // PAGE))),
                     length=n + s, to_compute=s)
        for i, (n, s) in enumerate(zip(lengths, spans, strict=True))
    ]
    ctx = types.SimpleNamespace(
        resident=resident, slot_lease=lease, is_preplan=False, force_prefill=False, slot=0, plan_phase="res.plan",
        plan_results={"kv": {"main": types.SimpleNamespace(cpu_indptrs=build_paged_indptrs(views, PAGE))}},
    )
    manager.plan(step, ctx)
    return manager._current_plan_states["main"]


LEASE = SlotLease(slot=1, bucket=BucketKey(graph_walk="decode", cg_key_info=None, bs=2, num_tokens=8))


@pytest.mark.parametrize("lease", [None, LEASE], ids=["eager", "captured"])
def test_fa3_named_runs_the_causal_verify_steps_and_nothing_else(monkeypatch, lease):
    manager = _manager(monkeypatch)
    wrapper = _plan(manager, AttentionStep(verify=True), lease=lease)
    assert isinstance(wrapper, FA3PagedWrapper) and wrapper.causal and wrapper.span == 4
    assert wrapper.accelerator_graph is (lease is not None)
    assert wrapper.width == manager._kv_config.block_table_width(PAGE)
    assert wrapper._seqused.tolist() == [9, 13]
    # the query offsets `select_last_hidden` reads
    assert manager.qo_indptr_buf("main").tolist() == [0, 4, 8]
    assert _plan(manager, AttentionStep(verify=True), lease=lease) is wrapper, "one wrapper per slot"
    assert isinstance(_plan(manager, AttentionStep(), lease=None), _Planned), "a step that doesn't verify"
    # a non-causal verify step that hides no keys keeps to FlashInfer
    assert isinstance(_plan(manager, AttentionStep(verify=True, causal=False), lease=None), _Planned)


@pytest.mark.parametrize("lease", [None, LEASE], ids=["eager", "captured"])
def test_fa3_runs_a_draft_blocks_verify_steps_over_the_keys_the_plan_cut(monkeypatch, lease):
    """A `DraftBlock` read's verify step, non-causal with each row's last ``hide_last`` keys hidden, runs FA3's
    non-causal kernel over the lengths FlashInfer's host plan cut."""
    manager = _manager(monkeypatch, hide_last=1)
    wrapper = _plan(manager, AttentionStep(verify=True, causal=False), lease=lease)
    assert isinstance(wrapper, FA3PagedWrapper) and not wrapper.causal
    # rows of 5 and 9 keys add 4 each, the last of them hidden
    assert wrapper._seqused.tolist() == [8, 12]
    assert isinstance(_plan(manager, AttentionStep(causal=False), lease=None), _Planned), "a step that doesn't verify"


@pytest.mark.parametrize("lease", [None, LEASE], ids=["eager", "captured"])
def test_fa3_plans_verify_rows_of_any_span_up_to_the_pools(monkeypatch, lease):
    """A row verifies a block of 1 to verify_span; one past it is refused."""
    manager = _manager(monkeypatch)
    wrapper = _plan(manager, AttentionStep(verify=True), span=(4, 2), lease=lease)
    assert isinstance(wrapper, FA3PagedWrapper) and wrapper.span == 4
    assert wrapper._seqused.tolist() == [9, 11] and wrapper._qo_indptr_buf.tolist() == [0, 4, 6]
    assert _plan(manager, AttentionStep(verify=True), span=(1, 3), lease=lease) is wrapper
    with pytest.raises(ValueError, match=re.escape("rows of at most 4 queries; got [5, 1]")):
        _plan(manager, AttentionStep(verify=True), span=(5, 1), lease=lease)


@pytest.mark.parametrize("first, then", [
    (AttentionStep(verify=True), AttentionStep()),
    (AttentionStep(verify=True), AttentionStep(verify=True, causal=False)),
    (AttentionStep(), AttentionStep(verify=True)),
], ids=["verify_then_plain", "verify_then_non_causal", "plain_then_verify"])
def test_a_captured_bucket_replays_only_the_kind_of_step_it_captured(monkeypatch, first, then):
    """Replay runs the kernel its graph recorded, so a bucket captured on FA3's verify kernel and one captured on
    FlashInfer's can't take each other's steps."""
    manager = _manager(monkeypatch)
    _plan(manager, first, lease=LEASE)
    with pytest.raises(ValueError, match="captured bucket"):
        _plan(manager, then, lease=LEASE)


def test_a_resident_step_whose_pool_is_read_lengths_only_stages_no_fa3_plan(monkeypatch):
    """FA3 took the resident step's tables and lengths in the graph; another attention reading the pool lengths-only
    leaves the plan no page ids."""
    manager = _manager(monkeypatch)
    wrapper = _plan(manager, AttentionStep(verify=True), lease=LEASE)

    def refuse(**kwargs):
        raise AssertionError("planned on the host")

    monkeypatch.setattr(wrapper, "plan", refuse)
    for lengths_only in ({(LEASE.bucket, "kv")}, set()):
        resident = types.SimpleNamespace(host_plan_free=set(), lengths_only=lengths_only)
        if lengths_only:
            assert _plan(manager, AttentionStep(verify=True), lease=LEASE, resident=resident) is wrapper
        else:
            with pytest.raises(AssertionError, match="planned on the host"):
                _plan(manager, AttentionStep(verify=True), lease=LEASE, resident=resident)


def test_flashinfer_named_verifies_on_flashinfer(monkeypatch):
    manager = _manager(monkeypatch, verify_backend="flashinfer")
    assert isinstance(_plan(manager, AttentionStep(verify=True)), _Planned)


@pytest.mark.parametrize("reason, kwargs, fa3", [
    (None, {}, True),
    ("paged FA3 runs on SM90, not compute capability (8, 0)", {}, False),
    (None, {"sm_scale": 0.1}, False),
    (None, {"heads": (66, 2)}, False),
    (None, {"span": FA3_VERIFY_MAX_SPAN + 1}, False),
], ids=["runs", "no_kernel", "sm_scale", "gqa", "span"])
def test_auto_verifies_on_fa3_where_it_runs_and_on_flashinfer_elsewhere(monkeypatch, caplog, reason, kwargs, fa3):
    """Where it runs, FA3's kernel measured faster than FlashInfer's default on every verify cell an H200 timed;
    where it can't, ``auto`` builds on FlashInfer and says why."""
    with caplog.at_level(logging.INFO, logger=fi_mod.logger.name):
        manager = _manager(monkeypatch, fa3_reason=reason, verify_backend="auto", **kwargs)
    wrapper = _plan(manager, AttentionStep(verify=True), span=kwargs.get("span", 4))
    assert isinstance(wrapper, FA3PagedWrapper if fa3 else _Planned)
    assert ("verify steps run on FlashInfer" in caplog.text) is not fa3


@pytest.mark.parametrize("reason, kwargs, says", [
    ("paged FA3 runs on SM90, not compute capability (8, 0)", {}, "paged FA3 runs on SM90"),
    (None, {"sm_scale": 0.1}, "the kernel's default scale, not sm_scale 0.1"),
    (None, {"heads": (66, 2)}, "verify span 4 x group 33 is 132"),
], ids=["no_kernel", "sm_scale", "gqa"])
def test_fa3_named_where_it_cant_run_is_refused_at_load(monkeypatch, reason, kwargs, says):
    with pytest.raises(ValueError, match=f"attention over KV 'kv': verify_backend fa3, but .*{re.escape(says)}"):
        _manager(monkeypatch, fa3_reason=reason, **kwargs)
    # a node that runs no verify step never asks
    _manager(monkeypatch, fa3_reason=reason, span=1, **kwargs)


def _fp8(heads=(2, 1)):
    return Fp8KV(KVQuant.unit(KVFormatName.FP8_E4M3FN, 1, heads[1]), 1, 0, CPU, heads[0])


def test_auto_verifies_an_fp8_pool_on_flashinfer_and_fa3_named_over_one_is_refused(monkeypatch):
    """FA3's paged kernel reads 16-bit pages, so over e4m3 pages verify steps stay on FlashInfer, which folds the
    scales."""
    assert not _manager(monkeypatch, verify_backend="auto", fmt=_fp8())._verify_fa3, "an fp8 pool verifies on FA3"
    with pytest.raises(ValueError, match="verify_backend fa3, but paged FA3 reads 16-bit pages"):
        _manager(monkeypatch, verify_backend="fa3", fmt=_fp8())


def test_fa3_runs_a_span_whose_rows_per_kv_head_reach_the_cap(monkeypatch):
    assert _manager(monkeypatch, heads=(64, 2))._verify_fa3, "span 4 x group 32 is 128, the cap"


# ---- the kernel (GPU) ----

requires_fa3 = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _need_fa3(dim):
    reason = fa3_paged_unavailable_reason(torch.device("cuda"), dim, torch.bfloat16)
    if reason is not None:
        pytest.skip(reason)


def _dense(q, k_ctx, v_ctx, lengths, span, causal):
    """Each row's block of queries over its context, explicitly masked."""
    out = []
    at = 0
    for i, n in enumerate(lengths):
        keys = n + span
        qi = q[at: at + span].float()
        k, v = k_ctx[i][:keys].float(), v_ctx[i][:keys].float()
        heads = qi.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(heads, 1), v.repeat_interleave(heads, 1)
        scores = torch.einsum("qhd,khd->hqk", qi, k) / qi.shape[-1] ** 0.5
        if causal:
            # bottom-right aligned: query j sees keys up to keys - span + j
            allowed = torch.arange(keys)[None, :] <= (keys - span + torch.arange(span))[:, None]
            scores = scores.masked_fill(~allowed.to(scores.device), float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
        at += span
    return torch.cat(out)


def _paged_case(lengths, span, heads=8, kv_heads=2, dim=128, page=16):
    torch.manual_seed(0)
    pages_per = [-(-(n + span) // page) for n in lengths]
    total = sum(pages_per) + 1
    cache = torch.randn(total, 2, page, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    perm = torch.randperm(total - 1).tolist()
    pages_of, at = {}, 0
    for i, count in enumerate(pages_per):
        pages_of[i] = [p + 1 for p in perm[at: at + count]]
        at += count
    k_ctx = [cache[pages_of[i], 0].reshape(-1, kv_heads, dim) for i in range(len(lengths))]
    v_ctx = [cache[pages_of[i], 1].reshape(-1, kv_heads, dim) for i in range(len(lengths))]
    q = torch.randn(len(lengths) * span, heads, dim, device="cuda", dtype=torch.bfloat16)
    return cache, q, k_ctx, v_ctx, _views(lengths, span, pages_of)


@requires_fa3
def test_a_captured_plan_stages_the_tables_an_eager_plan_builds():
    # rows of different page counts, so a transposed or offset write shows
    span, lengths = 4, [5, 9, 2, 30]
    pages_of = {0: [3, 4, 5], 1: [6, 7, 8, 11], 2: [12, 13], 3: [20, 21, 22, 23, 24, 25, 26, 27, 28]}
    indptrs = build_paged_indptrs(_views(lengths, span, pages_of), PAGE).to_kwargs_dict()
    device = torch.device("cuda", torch.cuda.current_device())
    common = dict(page_size=PAGE, table_width=16, device=device, span=span)
    eager = FA3PagedWrapper(**common)
    eager.plan(**indptrs)
    captured = FA3PagedWrapper(**common, batch_size=len(lengths), accelerator_graph=True)
    captured.plan(**indptrs)
    torch.cuda.synchronize()
    assert torch.equal(captured._page_table.cpu(), eager._page_table.cpu())
    assert captured._seqused.tolist() == eager._seqused.tolist() == [n + span for n in lengths]


@requires_fa3
@pytest.mark.parametrize("causal", [True, False])
# 128: Qwen3; 256: Qwen3.5's full-attention layers
@pytest.mark.parametrize("dim", [128, 256])
def test_fa3_paged_attention_matches_a_dense_reference(causal, dim):
    _need_fa3(dim)
    lengths, span = [37, 130, 5], 8
    cache, q, k_ctx, v_ctx, views = _paged_case(lengths, span, dim=dim)
    wrapper = FA3PagedWrapper(page_size=16, table_width=512 // 16, device=torch.device("cuda"), span=span,
                              causal=causal)
    wrapper.plan(dtype=torch.bfloat16, **build_paged_indptrs(views, 16).to_kwargs_dict())
    torch.testing.assert_close(
        wrapper.run(q, cache).float(), _dense(q, k_ctx, v_ctx, lengths, span, causal), rtol=2e-2, atol=2e-2,
    )


@requires_fa3
@pytest.mark.parametrize("heads, kv_heads, page, lengths, span, dim", [
    # Qwen3-8B's 32 query and 8 KV heads of 128 at 128-token pages, k = 7
    (32, 8, 128, [37, 300, 5, 1021], 8, 128),
    # at the 32-token pages of #1321's DSpark config, k = 3
    (32, 8, 32, [37, 300, 5, 1021], 4, 128),
    # 16 query and 4 KV heads of 256 (Qwen3.5-9B's full-attention shape), k = 3
    (16, 4, 16, [37, 300, 5, 1021], 4, 256),
], ids=["qwen3_8b_128", "qwen3_8b_32", "head_dim_256"])
def test_fa3_and_flashinfer_agree_on_a_causal_verify_step(heads, kv_heads, page, lengths, span, dim):
    """What `verify_backend` switches between: the same causal verify step on FA3 and on FlashInfer."""
    _need_fa3(dim)
    flashinfer = pytest.importorskip("flashinfer")
    cache, q, k_ctx, v_ctx, views = _paged_case(lengths, span, heads=heads, kv_heads=kv_heads, dim=dim, page=page)
    indptrs = build_paged_indptrs(views, page)
    fa3 = FA3PagedWrapper(page_size=page, table_width=2048 // page, device=torch.device("cuda"), span=span)
    fa3.plan(dtype=torch.bfloat16, **indptrs.to_kwargs_dict())
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    fi = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
    fi.plan(
        indptrs.qo_indptr.cuda(), indptrs.paged_kv_indptr.cuda(), indptrs.paged_kv_indices.cuda(),
        indptrs.paged_kv_last_page_len.cuda(), heads, kv_heads, dim, page, causal=True, q_data_type=torch.bfloat16,
    )
    a = fa3.run(q, cache).float()
    torch.testing.assert_close(a, fi.run(q, (cache[:, 0], cache[:, 1])).float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a, _dense(q, k_ctx, v_ctx, lengths, span, True), rtol=2e-2, atol=2e-2)
