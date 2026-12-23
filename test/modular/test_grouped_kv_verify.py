"""Grouped KV rewind, the verify margin a window keeps, and the windowed DraftBlock."""

from __future__ import annotations

import math
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "test/modular")

import pytest
import torch
from flashinfer_reference import reference_flashinfer

from mstar import platforms
from mstar.engine.resources import Segment, StepContext
from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import (
    AttentionConfig,
    AttentionSpec,
    AttentionStep,
    derive_kv_groups,
)
from mstar.engine.resources.attn.wrappers import FmhaBlockWrapper
from mstar.engine.resources.base import EngineResourceInfo
from mstar.engine.resources.kv import manager as manager_mod
from mstar.engine.resources.kv.config import KVLayout, KVReqConfig, KVSpec, KVStep, PagedKVConfig
from mstar.engine.resources.kv.manager import KVManager
from mstar.engine.resources.kv.plan import SINK_PAGE, KVPlanOutput, KVPlanOutputs, SequenceView, build_paged_indptrs
from mstar.engine.resources.spec import resolve_spec_dependencies
from mstar.engine.resources.step import BucketKey, SlotLease
from mstar.engine.state import Array, Attend, Causal, DraftBlock, KVEntry, Positions, Read, Window
from mstar.engine.state.adapters import build_specs
from mstar.platforms import CpuPlatform


class _StubTransferManager:
    def __init__(self, transfer_engine_info, kv_cache, **kwargs):
        del transfer_engine_info, kv_cache, kwargs

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del transfer_info, kwargs
        return False

    def remove_request(self, request_id):
        del request_id


# the platform of the devices this process sees, which the fixture below swaps for the CPU's
_REAL_PLATFORM = platforms.resolve_platform


@pytest.fixture(autouse=True)
def _cpu_and_stub_transfer(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", CpuPlatform)
    monkeypatch.setattr(manager_mod, "KVTransferManager", _StubTransferManager)


def _ctx(rid: str = "r") -> StepContext:
    return StepContext(request_ids=(rid,), graph_walk="decode", slot=0, capture=False)


def _step(mgr: KVManager, span: int, rid: str = "r") -> KVPlanOutputs:
    step = KVStep(segments=(Segment(rid, "main", span),))
    ctx = _ctx(rid)
    assert mgr.admit(step, ctx).ok
    out = mgr.plan(step, ctx)
    mgr.commit(step, ctx)
    return out


def _grouped_manager(*, window: int, page_size: int, verify_span: int, max_num_pages: int = 80) -> KVManager:
    # 2 layers (1 full, 1 sliding) so both groups share `page_size` tokens per arena page
    cfg = PagedKVConfig(
        num_layers=2, num_kv_heads=1, head_dim=4,
        max_seq_len=max_num_pages * page_size, max_num_pages=max_num_pages,
        page_size=page_size,
    )
    cfg.keep_window(window, (1,), verify_span=verify_span)
    mgr = KVManager(
        cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    mgr.ingest_request("r")
    return mgr


def test_grouped_correct_len_rewinds_every_group_and_keeps_pages():
    mgr = _grouped_manager(window=32, page_size=8, verify_span=4, max_num_pages=32)
    _step(mgr, 20)
    stream = mgr._streams["r"]["main"]
    full_pages = list(stream.group(0).page_indices)
    swa_pages = list(stream.group(1).page_indices)
    gens = [part.generation for part in stream.groups]

    mgr.correct_len("r", "main", -3)

    assert [part.stored_len for part in stream.groups] == [17, 17]
    assert [part.generation for part in stream.groups] == [g + 1 for g in gens]
    assert list(stream.group(0).page_indices) == full_pages
    assert list(stream.group(1).page_indices) == swa_pages
    mgr.assert_pages_conserved()

    out = _step(mgr, 2)
    assert out.groups[0]["main"].views[0].length == 19
    assert out.groups[1]["main"].views[0].length == 19
    assert [part.stored_len for part in stream.groups] == [19, 19]


def test_sliding_window_verify_margin_prevents_premature_eviction_at_boundary():
    """Reproduces the 1082 + 8 -> 1090 -> rewind -7 boundary case (window=1024, page=64, verify_span=8).

    Without the verify margin, context_budget=1024 evicts page 0 at commit (1090 - 1024 = 66 >= 64),
    leaving 1026 tokens, which after a -7 rewind drops to 1019 < 1024 (losing visible window keys).
    With verify_span=8, context_budget=ceil((1024 + 2 * 7) / 64) * 64 = 1088 keeps page 0 at 1090,
    and even when eviction later triggers at 1144 + 8 = 1152, rewinding -7 leaves 1081 >= 1024.
    """
    window, page, verify_span = 1024, 64, 8
    mgr = _grouped_manager(window=window, page_size=page, verify_span=verify_span, max_num_pages=80)
    assert mgr.config.groups[1].retention.context_budget == 1088

    _step(mgr, 1082)
    stream = mgr._streams["r"]["main"]
    swa = stream.group(1)
    assert swa.stored_len == 1082 and swa.released == 0

    # Verify step adds 8 -> 1090, then only 1 token is accepted (rewind -7)
    _step(mgr, verify_span)
    assert swa.stored_len == 1090 and swa.released == 0, "must not evict page 0 before rewind settles"
    mgr.correct_len("r", "main", -(verify_span - 1))
    assert stream.stored_len == 1083 and swa.stored_len == 1083 and swa.released == 0
    assert swa.stored_len >= window

    # Advance to 1144 (just below 1088 + 64 = 1152), then verify +8 -> 1152 triggers one-page eviction
    _step(mgr, 1144 - 1083)
    assert swa.stored_len == 1144 and swa.released == 0
    _step(mgr, verify_span)
    assert swa.released == page and swa.stored_len == 1088
    mgr.correct_len("r", "main", -(verify_span - 1))
    assert swa.stored_len == 1081 >= window
    assert stream.stored_len == 1145
    mgr.assert_pages_conserved()


def test_keep_window_without_verify_margin_reproduces_underflow_and_validates_span():
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=1, head_dim=4, max_seq_len=4096, max_num_pages=80, page_size=64)
    cfg.keep_window(1024, (1,), verify_span=1)
    assert cfg.groups[1].retention.context_budget == 1024
    cfg.keep_window(1024, (1,), verify_span=8)
    assert cfg.groups[1].retention.context_budget == 1088
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="verify_span must be a positive int"):
            cfg.keep_window(1024, (1,), verify_span=bad)


def test_draft_block_window_validation():
    assert DraftBlock(hide_last=0, window=1032) == DraftBlock(hide_last=0, window=1032)
    assert DraftBlock(hide_last=0, window=1024).window == 1024
    assert DraftBlock(hide_last=1, window=1024).hide_last == 1
    assert DraftBlock(hide_last=1).window is None

    for bad_window in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="DraftBlock.window must be None or a positive int"):
            DraftBlock(hide_last=0, window=bad_window)
    with pytest.raises(ValueError, match="DraftBlock.hide_last must be a positive int"):
        DraftBlock(hide_last=0)
    for bad_hide in (-1, True, 1.0):
        with pytest.raises(ValueError, match="DraftBlock.hide_last must be an int >= 0"):
            DraftBlock(hide_last=bad_hide, window=1032)
    with pytest.raises(ValueError, match="DraftBlock.window .* must be greater than hide_last"):
        DraftBlock(hide_last=8, window=8)


def test_windowed_draft_block_specs_and_derive_kv_groups():
    attend = Attend(q_heads=4)
    array = Array(
        "kv", nodes={"LLM"}, layers={0, 1}, entry=KVEntry(heads=2, head_dim=64),
        max_len=4096, positions=Positions(), verify_span=8,
        reads={
            "full": Read(mask=Causal(), op=attend, layers={0}),
            "draft": Read(mask=DraftBlock(hide_last=0, window=1032), op=attend, layers={1},
                          walks={"decode"}, scratch_only=True),
        },
    )
    specs = build_specs([array])
    by_key = {s.resource_key: s for s in specs}
    draft_spec = by_key["draft"]
    assert isinstance(draft_spec, AttentionSpec)
    assert draft_spec.config.sliding_window == 1032
    assert draft_spec.config.hide_last == 0
    assert draft_spec.config.layers == (1,)
    assert draft_spec.config.verify_span == 8

    kv_spec = by_key["kv"]
    assert isinstance(kv_spec, KVSpec)
    kv_spec.config.page_size = 64
    resolve_spec_dependencies(specs)
    assert len(kv_spec.config.groups) == 2
    assert kv_spec.config.groups[0].layers == (0,)
    assert kv_spec.config.groups[1].layers == (1,)
    # 1032 + (8 - 1) = 1039 -> ceil(1039 / 64) * 64 = 1088
    assert kv_spec.config.groups[1].retention.context_budget == 1088


def test_windowed_draft_block_shares_swa_group_with_window_read():
    attend = Attend(q_heads=4)
    array = Array(
        "kv", nodes={"LLM"}, layers={0, 1, 2}, entry=KVEntry(heads=2, head_dim=64),
        max_len=4096, positions=Positions(), verify_span=8,
        reads={
            "full": Read(mask=Causal(), op=attend, layers={0}),
            "swa": Read(mask=Window(1024), op=attend, layers={1}),
            "draft": Read(mask=DraftBlock(hide_last=0, window=1024), op=attend, layers={2},
                          walks={"decode"}, scratch_only=True),
        },
    )
    specs = build_specs([array])
    by_key = {s.resource_key: s for s in specs}
    kv_cfg = by_key["kv"].config
    kv_cfg.page_size = 64
    assert derive_kv_groups("kv", kv_cfg, by_key) == []
    assert kv_cfg.groups[0].layers == (0,)
    assert kv_cfg.groups[1].layers == (1, 2)
    # 1 full layer, 2 sliding layers -> sliding page_size = 64 * 1 // 2 = 32
    # 1024 + 2 * (8 - 1) = 1038 -> ceil(1038 / 32) * 32 = 1056
    assert kv_cfg.groups[1].page_size == 32
    assert kv_cfg.groups[1].retention.context_budget == 1056


def _dense_windowed_draft(q, k, v, *, window: int, hide_last: int) -> torch.Tensor:
    """Reference attention for DraftBlock(hide_last, window): every query sees {k : n - hide_last - window <= k <
    n - hide_last}, the same keys whatever its position."""
    group = q.shape[1] // k.shape[1]
    kf, vf = k.float().repeat_interleave(group, dim=1), v.float().repeat_interleave(group, dim=1)
    q_len, total_kv = q.shape[0], k.shape[0]
    visible_end = total_kv - hide_last
    kf, vf = kf[:visible_end], vf[:visible_end]
    k_pos = torch.arange(visible_end)[None, :].expand(q_len, -1)
    seen = k_pos >= visible_end - window
    scores = torch.einsum("qhd,khd->hqk", q.float(), kf) * (q.shape[-1] ** -0.5)
    scores = scores.masked_fill(~seen, -math.inf)
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vf)


def test_per_query_rows_sit_at_their_rows_end_over_the_windows_pages():
    """`PagedIndptrs.per_query`: each query a row of its own, over its row's pages from the one holding the first of
    the row's last ``window`` keys; then rows of no query on the sink page up to the rows asked for (a capture's
    tokens), and a row with no queries (a packed capture's padding) gives none of its own."""
    page = 8
    views = [
        SequenceView("r0", "main", [2, 5, 7, 11, 13], 33, 4),       # 33 keys: the last 16 start on page 2 of 5
        SequenceView("r1", "main", [3, 6], 10, 2),                   # all keys in the window
        SequenceView("pad", "main", [4], 3, 0),                      # no queries
    ]
    got = build_paged_indptrs(views, page).per_query(page, 16, 8)
    assert got.qo_indptr.tolist() == [0, 1, 2, 3, 4, 5, 6, 6, 6]
    assert got.paged_kv_indptr.tolist() == [0, 3, 6, 9, 12, 14, 16, 17, 18]
    assert got.paged_kv_indices.tolist() == [7, 11, 13] * 4 + [3, 6] * 2 + [SINK_PAGE] * 2
    assert got.paged_kv_last_page_len.tolist() == [1] * 4 + [2] * 2 + [1] * 2
    assert got.kv_lens.tolist() == [17] * 4 + [10] * 2 + [1] * 2
    assert build_paged_indptrs(views, page).per_query(page, 16).qo_indptr.tolist() == list(range(7))
    with pytest.raises(ValueError, match="a step of 6 queries, more than the 5 rows of one query"):
        build_paged_indptrs(views, page).per_query(page, 16, 5)


def _windowed_draft_block(
    device: str, dtype: torch.dtype, hide_last: int, window: int, adds: tuple[int, int], verify: bool = True,
    captured_as: tuple[int, int] | None = None, combined: bool = False, layout: KVLayout = KVLayout.NHD,
):
    """A FlashInferManager's verify step over a windowed DraftBlock, two rows appending ``adds`` keys, and the dense
    reference: (got, want). Eager, every query a one-query row of the decode kernel; with ``captured_as``, the replay
    of a capture of the bucket whose rows appended those (the bucket's tokens its rows, the prefill kernel's), whose
    last-token select reads its rows' offsets from where the capture's did. Without ``verify``, a step of an array
    that verifies nothing. With ``combined``, the rows are one request's two streams, as a combined label plans them,
    in a bucket of one row. Checks each row's last token is selected by its row, not by the plan's query rows."""
    page, head_dim, q_heads, kv_heads, span = 8, 64, 4, 2, 8 if verify else 1
    kv_cfg = PagedKVConfig(
        num_layers=2, num_kv_heads=kv_heads, head_dim=head_dim, num_qo_heads=q_heads,
        max_seq_len=256, max_num_pages=64, page_size=page, layout=layout,
    )
    kv_cfg.keep_window(window, (1,), verify_span=span)
    spec = AttentionSpec(
        resource_key="draft", nodes={"LLM"},
        config=AttentionConfig(kv_cache="kv", sliding_window=window, layers=(1,), hide_last=hide_last,
                               verify_span=span, block_queries=True),
    )
    kv_spec = KVSpec(resource_key="kv", nodes={"LLM"}, config=kv_cfg)
    info = EngineResourceInfo(device=torch.device(device), compute_dtype=dtype, dependencies={"kv": kv_spec})
    manager = AttentionManager.build(spec, info)

    g = torch.Generator().manual_seed(42)
    stored = [25, 10]
    pages = [[2, 5, 7, 11, 13], [3, 6, 9]]
    empty = KVPlanOutput(build_paged_indptrs([], page), [])
    rids = ("r0",) if combined else ("r0", "r1")
    lease = None if captured_as is None else SlotLease(slot=0, bucket=BucketKey("decode", len(rids), sum(captured_as)))

    def plan(adds: tuple[int, int], capture: bool) -> list[SequenceView]:
        views = [
            SequenceView(rids[i % len(rids)], ("main", "uncond")[i] if combined else "main",
                         pages[i][: -(-(stored[i] + adds[i]) // page)], stored[i] + adds[i], adds[i])
            for i in range(2)
        ]
        out = KVPlanOutput(build_paged_indptrs(views, page), views)
        manager.plan(AttentionStep(causal=False, verify=verify), StepContext(
            request_ids=rids, graph_walk="decode", slot=0, capture=capture, slot_lease=lease,
            plan_results={"kv": KVPlanOutputs({"main": empty}, later_groups=({"main": out},))},
        ))
        return views

    if captured_as is not None:
        plan(captured_as, True)
        captured = manager.qo_indptr_buf()
    views = plan(adds, False)
    if captured_as is not None:
        assert manager.qo_indptr_buf() is captured
    manager.set_default_layer_idx(1)

    layer = torch.randn(16, 2, page, kv_heads, head_dim, generator=g).to(dtype)
    q = torch.randn(sum(adds), q_heads, head_dim, generator=g).to(dtype)
    cache = layer.movedim(1, 3).contiguous() if layout is KVLayout.INTERLEAVED else layer
    got = manager.run(q.to(device), kv_cache_layer=cache.to(device))
    last = torch.tensor(adds).cumsum(0) - 1
    torch.testing.assert_close(manager.select_last_hidden(got), got[last.to(got.device)])

    wants, at = [], 0
    for view, n in zip(views, adds, strict=True):
        k = layer[view.page_idxs, 0].flatten(0, 1)[: view.length]
        v = layer[view.page_idxs, 1].flatten(0, 1)[: view.length]
        wants.append(_dense_windowed_draft(q[at : at + n], k, v, window=window, hide_last=hide_last))
        at += n
    return got.float().cpu(), torch.cat(wants)


@pytest.mark.parametrize("hide_last,window,verify", [(0, 20, True), (2, 9, True), (2, 9, False)])
def test_flashinfer_windowed_draft_block_matches_dense_reference(monkeypatch, hide_last, window, verify):
    """FlashInferManager plans a non-causal windowed DraftBlock as the contract's mask: every query of a row sees the
    row's last ``window`` keys (less the hidden ones), to the token, rows of unequal blocks, a window longer than a
    row and one cutting both, on a verify step and on a step of an array that verifies nothing, whose rows are as
    wide as the step's."""
    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    got, want = _windowed_draft_block("cpu", torch.float32, hide_last, window, (8, 5), verify)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("capture", [None, (4, 4)])
def test_interleaved_draft_pages_also_serve_variable_steps(monkeypatch, capture):
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod

    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    monkeypatch.setattr(flashinfer_mod, "FlashInferPrefillWrapper", _CapturedPrefill)
    got, want = _windowed_draft_block("cpu", torch.float32, 0, 20, (5, 3), captured_as=capture,
                                      layout=KVLayout.INTERLEAVED)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


class _BlockKernel:
    """trtllm-gen's block wrapper (`FmhaBlockWrapper`) on a CPU without its kernel: built, planned, never run."""

    def __init__(self, *, batch_size: int, span: int, **kwargs):
        self.batch_size, self.span = batch_size, span

    def has_kernel(self, head_dim: int, num_qo_heads: int) -> bool:
        return True

    def plan(self, **kwargs) -> None:
        pass


class _CapturedPrefill:
    """FlashInfer's captured prefill wrapper on a CPU, which can't page-lock its staging: the buffers its graph reads
    hold its batch size of rows, and it plans and runs the reference kernel."""

    def __init__(self, *, batch_size: int, page_size: int, **kwargs):
        import flashinfer

        self.batch_size, self.page_size = batch_size, page_size
        self._kernel = flashinfer.BatchPrefillWithPagedKVCacheWrapper()

    def plan(self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, causal=True, kv_lens=None,
             window_left=-1, **kwargs) -> None:
        if len(qo_indptr) - 1 != self.batch_size:
            raise ValueError(f"{len(qo_indptr) - 1} rows planned on buffers captured for {self.batch_size}")
        self._kernel.plan(qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
                          page_size=self.page_size, seq_lens=kv_lens, causal=causal, window_left=window_left)

    def run(self, q, kv_cache_layer):
        return self._kernel.run(q, kv_cache_layer)


@pytest.mark.parametrize("verify,combined", [(False, False), (True, False), (False, True)])
def test_a_captured_draft_blocks_window_replays_another_layout_of_its_bucket(monkeypatch, verify, combined):
    """A bucket of 2 rows and 8 tokens captured at (4, 4) and replayed at (5, 3), as the contract lets a step that
    declares no fixed layout: the window's rows are the bucket's tokens whatever the layout, and a verify step stays
    off trtllm-gen's block kernel, whose rows are all blocks of one span. The replay is the dense reference's. Also
    one request's two streams of a combined label, in a bucket of one row."""
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod

    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    # SM100, where a verify step's draft block may take the block kernel (`_block_fmha`)
    monkeypatch.setattr(flashinfer_mod, "fmha_decode_applies", lambda device: True)
    monkeypatch.setattr(flashinfer_mod, "FmhaBlockWrapper", _BlockKernel)
    monkeypatch.setattr(flashinfer_mod, "FlashInferPrefillWrapper", _CapturedPrefill)
    got, want = _windowed_draft_block("cpu", torch.bfloat16, 0, 20, (5, 3), verify, captured_as=(4, 4),
                                      combined=combined)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer's own kernels")
@pytest.mark.parametrize(("hide_last", "window", "adds", "captured_as"),
                         [(2, 9, (8, 5), None), (0, 20, (5, 3), (4, 4))], ids=["decode", "captured_prefill"])
def test_flashinfer_kernels_see_a_draft_blocks_window_from_its_rows_end(hide_last, window, adds, captured_as):
    """The same on FlashInfer's own kernels, in bfloat16: an eager step's one-query rows on the decode kernel, and the
    replay of a capture at another layout of its bucket on the prefill kernel."""
    got, want = _windowed_draft_block("cuda", torch.bfloat16, hide_last, window, adds, captured_as=captured_as)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("backend", ["auto", "fa3"])
def test_a_full_draft_block_hiding_no_keys_never_verifies_on_fa3(monkeypatch, backend):
    """On Hopper with FA3 installed, a full read at head_dim 64 fits FA3's geometry but hides no keys.
    Neither block kernel takes it, so its verify steps need the pages on the host."""
    from mstar.engine.resources.attn import fa3_paged

    monkeypatch.setattr(CpuPlatform, "cuda_capability", lambda self, device=None: (9, 0))
    monkeypatch.setattr(fa3_paged, "fa3_paged_unavailable_reason", lambda *args: None)
    cfg = PagedKVConfig(num_layers=1, num_kv_heads=8, head_dim=64, num_qo_heads=24, max_seq_len=4096,
                        max_num_pages=64)
    info = EngineResourceInfo(device=torch.device("cuda"), compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)})
    spec = AttentionSpec(resource_key="draft", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", verify_span=8, block_queries=True, verify_backend=backend,
    ))
    if backend == "fa3":
        with pytest.raises(ValueError, match="verify_backend fa3, but .*non-causal block.*hides no keys"):
            AttentionManager.build(spec, info)
    else:
        refusal = AttentionManager.build(spec, info).resident_refusal()
        assert refusal and "verify steps of 8 entries a row" in refusal and "FlashInfer's host plan" in refusal


@pytest.mark.skipif(not torch.cuda.is_available(), reason="trtllm-gen's block kernel")
@pytest.mark.parametrize("window", [None, 200])
def test_a_captured_draft_block_replays_off_the_resident_tables_as_dense_attention(monkeypatch, window):
    """FlashInferManager's draft block on trtllm-gen. The host plan and two replays off
    the group's table, a window group's a ring, against dense attention. Different accepted counts move the long
    row's window from mid-page across a page boundary. The padding row adds a block on the sink page."""
    from mstar.engine.resources.base import CGSlotKey
    from mstar.engine.resources.kv.resident import GroupTable
    from mstar.engine.resources.resident import CapturedResidentStep, ResidentBuffers, ResidentStream, ResidentTable

    monkeypatch.setattr(platforms, "resolve_platform", _REAL_PLATFORM)
    dev, head_dim, q_heads, kv_heads, span, page = torch.device("cuda"), 128, 24, 8, 8, 64
    capability = platforms.current_platform.cuda_capability(dev)
    if capability is None or capability[0] != 10:
        pytest.skip("trtllm-gen's block kernel runs on SM10x")
    kv_cfg = PagedKVConfig(num_layers=2 if window else 1, num_kv_heads=kv_heads, head_dim=head_dim,
                           num_qo_heads=q_heads, max_seq_len=4096, max_num_pages=64, page_size=page)
    if window:
        kv_cfg.keep_window(window, (1,), verify_span=span)
    group = kv_cfg.groups[1 if window else 0]
    layers = group.layers if window else None
    spec = AttentionSpec(resource_key="draft", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", sliding_window=window, layers=layers, verify_span=span, block_queries=True,
    ))
    info = EngineResourceInfo(device=dev, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=kv_cfg)})
    manager = AttentionManager.build(spec, info)

    # Logical page p at column p or p % ring.
    g = torch.Generator().manual_seed(0)
    pages = {2: (torch.randperm(24, generator=g) + 1).tolist(), 1: [27, 25, 26]}
    ring, stride = (math.ceil(window / page) + 2 if window else 0), 32
    first = 1406
    store = torch.zeros(3 * stride, dtype=torch.long, device=dev)
    for slot, row in pages.items():
        for p, physical in enumerate(row):
            store[slot * stride + (p % ring if ring else p)] = physical
    table = ResidentTable(ring or stride)
    table.stride = stride
    slots, kv_len = torch.tensor([2, 1, 0], device=dev), torch.tensor([first, 70, 0], device=dev)

    # the capture's host plan, at the first step's lengths
    bucket = BucketKey(graph_walk="decode", bs=3, num_tokens=3 * span)
    views = [SequenceView(f"r{i}", "main", pages[s][: -(-(n + span) // page)], n + span, span)
             for i, (s, n) in enumerate(((2, first), (1, 70)))]
    views.append(SequenceView("pad", "main", [SINK_PAGE], span, span))
    out = KVPlanOutput(build_paged_indptrs(views, page), views)
    results = KVPlanOutputs({"main": out}) if window is None else KVPlanOutputs(
        {"main": KVPlanOutput(build_paged_indptrs([], page), [])}, later_groups=({"main": out},))
    ctx = StepContext(request_ids=("r0", "r1", "pad"), graph_walk="decode", slot=0, capture=True,
                      slot_lease=SlotLease(slot=0, bucket=bucket), plan_results={"kv": results})
    manager.plan(AttentionStep(causal=False, verify=True, fixed_layout=True), ctx)
    wrapper = manager._cg_plan_states[CGSlotKey(bucket=bucket, slot=0, label="main")]
    assert isinstance(wrapper, FmhaBlockWrapper)
    manager.set_default_layer_idx(group.layers[0])

    # A sliding layer shares its page with the other sliding layers. The query is a view into a QKV projection.
    pool = (torch.randn(32, len(group.layers), 2, page, kv_heads, head_dim, generator=g) * 0.5).bfloat16()
    layer = pool[:, 0]
    layer[SINK_PAGE].zero_()
    if window:
        # Make even a one-key error at the left edge visible above the rounding tolerance.
        p, offset = divmod(first + span - window, page)
        layer[pages[2][p], 1, offset - 1:offset + 1] = 64
    layer_dev = pool.to(dev)[:, 0]
    q = torch.zeros(3 * span, q_heads + 2 * kv_heads, head_dim, dtype=torch.bfloat16, device=dev)[:, :q_heads]

    def check(got, stored):
        for i, (slot, n) in enumerate(zip((2, 1), stored, strict=True)):
            row = pages[slot][: -(-(n + span) // page)]
            k, v = (layer[row, kv].flatten(0, 1)[: n + span] for kv in (0, 1))
            want = _dense_windowed_draft(q[i * span: (i + 1) * span].cpu(), k, v, window=window or n + span,
                                         hide_last=0)
            torch.testing.assert_close(got[i * span: (i + 1) * span].float().cpu(), want, atol=2e-2, rtol=2e-2)

    q.copy_((torch.randn(q.shape, generator=g) * 0.5).bfloat16())
    check(manager.run(q, kv_cache_layer=layer_dev), (first, 70))
    tables = (GroupTable(table, page, ring),)
    if window:
        tables = (GroupTable(ResidentTable(1), kv_cfg.groups[0].page_size), *tables)
    step = CapturedResidentStep(
        bucket, 0, slots, ResidentBuffers(slots, torch.empty(0, device=dev), {"kv": kv_len}), store,
        {"kv": ResidentStream("main", False, span)}, group_tables={"kv": tables},
    )
    # Gather over the host plan at the same lengths. Clear what the graph writes so a missed row shows up.
    offsets = manager.qo_indptr_buf()
    assert torch.equal(offsets.cpu(), out.cpu_indptrs.qo_indptr)
    # trtllm-gen takes one row per query. Its query offsets by request are fixed at capture.
    blocks, lengths = wrapper._table, wrapper._lens
    live = torch.arange(blocks.shape[1], device=dev) * page < lengths[:, None]
    host_pages, host_lengths = blocks[live], lengths.clone()
    blocks[live] = -1
    lengths.fill_(-1)
    manager.resident_gather(step)
    assert step.reads_tables and not step.host_planned
    assert torch.equal(lengths, host_lengths)
    assert torch.equal(blocks[live], host_pages)
    assert torch.equal(offsets.cpu(), out.cpu_indptrs.qo_indptr)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        manager.resident_gather(step)
        got = manager.run(q, kv_cache_layer=layer_dev)
    for stored in ((first, 70), (first + 4, 78)):
        kv_len[:2] = torch.tensor(stored)
        q.copy_((torch.randn(q.shape, generator=g) * 0.5).bfloat16())
        graph.replay()
        check(got, stored)
        assert not got[2 * span:].count_nonzero()


class _GatheringDecode:
    """The first group's captured decode wrapper on the path that builds its paged arrays in the graph
    (`FlashInferDecodeWrapper.supports_gather_resident`), recording what the host planned of it."""

    plans_in_graph, supports_gather_resident = False, True

    def __init__(self):
        self.planned = []

    def gather_resident(self, *args):
        pass

    def plan_schedule(self, indptr, kv_lens):
        self.planned.append("lengths")

    def plan(self, **kwargs):
        self.planned.append("pages")


def test_a_pool_keeps_its_page_ids_where_a_draft_block_plans_on_the_host(monkeypatch):
    """A resident one-token capture over a pool of two groups, whose first group's decode builds its page arrays in the
    graph. A block-window attention over the window group plans a step that isn't a verify block on the host, off the
    pool's page ids, so the pool's plan keeps them and every group."""
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod
    from mstar.engine.resources.base import CGSlotKey
    from mstar.engine.resources.resident import build_planner
    from mstar.engine.resources.step import SubmoduleStep

    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    # SM100's trtllm-gen, so the block window may read verify blocks off the tables (`_block_fmha`)
    monkeypatch.setattr(flashinfer_mod, "fmha_decode_applies", lambda device: True)
    cpu, page, window, span = torch.device("cpu"), 16, 64, 4
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=64, num_qo_heads=24, max_seq_len=512,
                        max_num_pages=64, page_size=page)
    cfg.keep_window(window, (1,), verify_span=span)
    info = EngineResourceInfo(device=cpu, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)})
    # over the first group, the layers no window is kept for
    full = AttentionManager.build(AttentionSpec(resource_key="full", nodes={"LLM"}, config=AttentionConfig("kv")), info)
    attn = AttentionManager.build(AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", sliding_window=window, layers=(1,), verify_span=span, block_queries=True,
    )), info)
    kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None, device=cpu,
                   dtype=torch.bfloat16)
    kv._cg_max_seq_len = 64
    planner, why = build_planner("n", {"decode"}, {"kv": kv, "full": full, "attn": attn}, {}, cpu, max_bs=2)
    assert planner is not None, why
    for rid, n in ((1, 40), (2, 20)):
        kv.ingest_request(rid, KVReqConfig())
        prompt = KVStep(segments=(Segment(rid, "main", n),))
        ctx = StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False)
        assert kv.admit(prompt, ctx).ok
        kv.plan(prompt, ctx)
        kv.commit(prompt, ctx)

    bucket = BucketKey("decode", bs=2, num_tokens=2)
    lease = SlotLease(slot=0, bucket=bucket)
    segments = (Segment(1, "main", 1), Segment(2, "main", 1))
    steps = {"kv": KVStep(segments=segments), "full": AttentionStep(causal=True),
             "attn": AttentionStep(causal=False)}
    step = SubmoduleStep(steps=steps, segments=list(segments))
    ctx = StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=False, slot_lease=lease)
    ctx.set_padded_rids((1, 2))
    assert kv.admit(steps["kv"], ctx).ok
    # the capture's first plan, on the host, then its recording
    first = StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=True, slot_lease=lease)
    first.plan_results["kv"] = kv.plan(steps["kv"], first)
    full.plan(steps["full"], first)
    attn.plan(steps["attn"], first)
    decode = full._cg_plan_states[CGSlotKey(bucket=bucket, slot=0, label="main")] = _GatheringDecode()
    with planner.recording(planner.capture_step(bucket, 0, step)):
        pass

    # a replay's plan
    ctx.resident = planner
    planned = attn._current_plan_states
    planned.clear()
    planner.plan(step, ctx)
    ctx.plan_results["kv"] = kv.plan(steps["kv"], ctx)
    full.plan(steps["full"], ctx)
    attn.plan(steps["attn"], ctx)
    assert decode.planned == ["pages"] and "main" in planned


class _GatheringBlockKernel(_BlockKernel):
    """trtllm-gen's block wrapper whose rows a resident capture's graph gathers off the tables (`gather_block`)."""

    def gather_block(self, *args) -> None:
        pass


def test_each_slot_of_a_resident_bucket_plans_as_its_own_capture_decided(monkeypatch):
    """Two captures of one verify bucket: slot 0's first plan a block of 4 a row, so its draft window runs the
    block kernel off the tables, and slot 1's rows of 4 and 3, so it keeps FlashInfer's paged kernel, planned on the
    host off the pool's pages. A replay of slot 1 plans them, whatever slot 0's graph fills, and the walk's steps
    can't all be planned ahead."""
    from mstar.engine.resources.attn import flashinfer as flashinfer_mod
    from mstar.engine.resources.resident import build_planner
    from mstar.engine.resources.step import SubmoduleStep

    monkeypatch.setitem(sys.modules, "flashinfer", reference_flashinfer())
    monkeypatch.setattr(flashinfer_mod, "fmha_decode_applies", lambda device: True)
    monkeypatch.setattr(flashinfer_mod, "FmhaBlockWrapper", _GatheringBlockKernel)
    paged = []

    class _RecordingPrefill(_CapturedPrefill):
        def plan(self, *args, **kwargs):
            paged.append(len(kwargs.get("paged_kv_indices", args[2] if len(args) > 2 else ())))
            super().plan(*args, **kwargs)

    monkeypatch.setattr(flashinfer_mod, "FlashInferPrefillWrapper", _RecordingPrefill)
    cpu, page, window, span = torch.device("cpu"), 16, 64, 4
    cfg = PagedKVConfig(num_layers=2, num_kv_heads=8, head_dim=64, num_qo_heads=24, max_seq_len=512,
                        max_num_pages=64, page_size=page)
    cfg.keep_window(window, (1,), verify_span=span)
    info = EngineResourceInfo(device=cpu, compute_dtype=torch.bfloat16,
                              dependencies={"kv": KVSpec(resource_key="kv", nodes={"LLM"}, config=cfg)})
    attn = AttentionManager.build(AttentionSpec(resource_key="attn", nodes={"LLM"}, config=AttentionConfig(
        kv_cache="kv", sliding_window=window, layers=(1,), verify_span=span, block_queries=True,
    )), info)
    kv = KVManager(cfg=cfg, name="kv", joint_comm_group=None, transfer_engine_info=None, device=cpu,
                   dtype=torch.bfloat16)
    kv._cg_max_seq_len = 64
    planner, why = build_planner("n", {"decode"}, {"kv": kv, "attn": attn}, {}, cpu, max_bs=2)
    assert planner is not None, why
    for rid, n in ((1, 40), (2, 20)):
        kv.ingest_request(rid, KVReqConfig())
        prompt = KVStep(segments=(Segment(rid, "main", n),))
        ctx = StepContext(request_ids=(rid,), graph_walk="prefill", slot=0, capture=False)
        assert kv.admit(prompt, ctx).ok
        kv.plan(prompt, ctx)
        kv.commit(prompt, ctx)

    bucket = BucketKey("decode", bs=2, num_tokens=2 * span)
    segments = (Segment(1, "main", span), Segment(2, "main", span))
    steps = {"kv": KVStep(segments=segments), "attn": AttentionStep(causal=False, verify=True, fixed_layout=True)}
    step = SubmoduleStep(steps=steps, segments=list(segments))
    assert kv.admit(steps["kv"], StepContext(request_ids=(1, 2), graph_walk="decode", slot=0, capture=False)).ok
    for slot, adds in ((0, (span, span)), (1, (span, span - 1))):
        lease = SlotLease(slot=slot, bucket=bucket)
        first = StepContext(request_ids=(1, 2), graph_walk="decode", slot=slot, capture=True, slot_lease=lease)
        first.plan_results["kv"] = kv.plan(steps["kv"], first)
        if adds != (span, span):
            # the slot's first plan: rows that aren't all blocks of the bucket's span
            views = [SequenceView(f"r{i}", "main", [3 + i], 8, n) for i, n in enumerate(adds)]
            out = KVPlanOutput(build_paged_indptrs(views, page), views)
            empty = KVPlanOutput(build_paged_indptrs([], page), [])
            first.plan_results["kv"] = KVPlanOutputs({"main": empty}, later_groups=({"main": out},))
        attn.plan(steps["attn"], first)
        # each row's last token, by its request
        assert attn.select_last_hidden(torch.arange(8.0)[:, None]).flatten().tolist() == [3.0, 3.0 + adds[1]]
        with planner.recording(planner.capture_step(bucket, slot, step)):
            kv.resident_settle(torch.full((2,), span))
    assert planner.host_planned("decode") == [(bucket, 1)]

    # a replay of slot 1
    paged.clear()
    lease = SlotLease(slot=1, bucket=bucket)
    ctx = StepContext(request_ids=(1, 2), graph_walk="decode", slot=1, capture=False, slot_lease=lease)
    ctx.set_padded_rids((1, 2))
    ctx.resident = planner
    planner.plan(step, ctx)
    ctx.plan_results["kv"] = kv.plan(steps["kv"], ctx)
    attn.plan(steps["attn"], ctx)
    assert paged and paged[0] > 2 * span, "slot 1's paged kernel planned off the pool's pages"
