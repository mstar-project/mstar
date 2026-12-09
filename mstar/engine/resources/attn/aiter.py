"""Paged attention on AMD GPUs with AITER's Triton unified attention.

One launch per layer covers a mixed batch (prefill, extend, decode) and reads
the paged cache in place. The kernel wants a dense block table instead of
FlashInfer's CSR, so ``plan`` converts the KV plan's indptrs and stages them
through one ``PinnedStager`` copy per label.

The kernel is causal only. A single query sees its whole row under the causal
mask, so non-causal steps with one query per row run here too, and so does
cross-attention (one kernel row per query token). Non-causal steps with longer
rows (DiT denoise, prefix-LM) go to AMD's FlashInfer build (fa2), because
AITER 0.1.25's paged CK varlen kernel fails to generate its module
(ROCm/aiter#4456).

A combined walk's step (decode rows beside a prompt) is one launch too, so this
backend ignores ``AttentionConfig.splits``, and a packed capture plans for its
whole token count whatever its rows hold.

AITER and FlashInfer are imported on first use. Nothing here runs on NVIDIA.
"""

import functools
import importlib
import inspect
import logging
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from mstar.engine.resources.attn.base import AttentionManager, EagerSlotKey, flashinfer_kwargs
from mstar.engine.resources.attn.config import (
    AttentionStep,
    refuse_context_only,
    validate_decode_max_seqlen_k_pin,
)
from mstar.engine.resources.attn.cross import CrossAttentionManager
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import SINK_PAGE, KVPlanOutputs, PagedIndptrs
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.utils.h2d import PinnedStager

if TYPE_CHECKING:
    from mstar.engine.resources.resident import CapturedResidentStep

logger = logging.getLogger(__name__)

# The kernel reads the block table one KV tile at a time, so a row's table must
# cover its last tile even past the row's last page. AITER's tiles are at most
# this many tokens.
_TILE_TOKENS = 128
# in int32s, so each section of a staged plan starts 64-byte aligned
_ALIGN = 16
# dtypes and head dims checked against a torch reference
_DTYPES = (torch.bfloat16, torch.float16)
_MIN_HEAD_DIM, _MAX_HEAD_DIM = 32, 256
# GQA groups FlashInfer-ROCm's fa2 decode dispatches without tensor cores
FLASHINFER_ROCM_DECODE_GROUPS = frozenset({1, 2, 3, 4, 8})


@functools.cache
def aiter_paged_unavailable_reason() -> str | None:
    """Why AITER's unified attention can't be imported, or None."""
    try:
        from aiter.ops.triton.attention.unified_attention import (  # noqa: F401
            unified_attention,
        )
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


@functools.cache
def flashinfer_rocm_unavailable_reason() -> str | None:
    """Why AMD's FlashInfer build can't be imported, or None.

    Upstream FlashInfer imports on ROCm and then fails on its first JIT build,
    so this also imports ``flashinfer.rocm``, which only the AMD fork has.
    """
    try:
        importlib.import_module("flashinfer")
        importlib.import_module("flashinfer.rocm")
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def nan_safe_page_size(page_size: int) -> bool:
    """Whether the kernel masks K/V loads past a row's length at this page size.

    The kernel skips that mask when its KV tile equals the page size. Its tiles
    are 16 to 64 tokens, so at a power-of-two page size up to 64, a NaN left in
    the tail of a row's last page reaches P·V (0 * NaN = NaN).
    """
    return not (page_size <= 64 and page_size & (page_size - 1) == 0)


@functools.cache
def _unified_attention():
    """AITER's unified attention, on its Triton kernel wherever it takes a ``backend``.

    From AITER 0.1.25 the default is its Gluon kernel wherever that one builds (gfx950
    and gfx1250, ``_GLUON_SUPPORTED_ARCHS``). On gfx950 that kernel copies whole K/V
    tiles with no length mask and masks only the scores, so a non-finite V past a row's
    length reaches the output at any page size. ``nan_safe_page_size`` and the ROCm
    tests describe the Triton kernel, which gfx942 (MI300X, MI325X) runs by default
    anyway. Until those tests pass on an MI355X, every GPU runs the Triton kernel."""
    from aiter.ops.triton.attention.unified_attention import unified_attention

    if "backend" in inspect.signature(unified_attention).parameters:
        return functools.partial(unified_attention, backend="triton")
    return unified_attention


def _aiter_unified_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
) -> None:
    """Causal paged attention of ``q`` [tokens, Hq, D] into ``out``.

    ``max_seqlen_q`` and ``max_seqlen_k`` only pick the kernel variant and grid
    on the host. The kernel reads the real lengths from ``cu_seqlens_q`` and
    ``seqused_k``.
    """
    _unified_attention()(
        q=q, k=k_cache, v=v_cache, out=out,
        cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k, max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale, causal=True, window_size=(-1, -1),
        block_table=block_table, softcap=0.0,
        q_descale=None, k_descale=None, v_descale=None,
    )


def check_aiter_paged(kv_config: PagedKVConfig, dtype: torch.dtype) -> None:
    """Refuse at build time a cache the kernel wasn't checked for."""
    reason = aiter_paged_unavailable_reason()
    if reason is not None:
        raise RuntimeError(
            f"attention backend 'aiter' needs AITER's unified attention ({reason})"
        )
    if dtype not in _DTYPES:
        raise ValueError(
            f"attention backend 'aiter': KV dtype {dtype} is not supported; "
            f"use one of {[str(d) for d in _DTYPES]}"
        )
    if not _MIN_HEAD_DIM <= kv_config.head_dim <= _MAX_HEAD_DIM:
        raise ValueError(
            f"attention backend 'aiter': head_dim {kv_config.head_dim} is outside "
            f"[{_MIN_HEAD_DIM}, {_MAX_HEAD_DIM}]"
        )
    if not nan_safe_page_size(kv_config.tokens_per_page):
        logger.warning(
            "attention backend 'aiter' at page_size %d: the kernel does not mask "
            "the tail of a row's last page, so the KV pages must stay finite; "
            "page_size 128 or the 'flashinfer' backend does not need that.",
            kv_config.tokens_per_page,
        )


def _round(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


def _row_pages(kv_config: PagedKVConfig, num_tokens: int = 0) -> int:
    """Pages one row of a captured block table can name, in a bucket of ``num_tokens``.

    A request's stream holds at most ``max_seq_len`` tokens, and none more than the
    pool. A capture's own rows are sink rows of their span, one ``SINK_PAGE`` entry a
    page and none of them from the pool (``KVManager._plan_label``), and one row of a
    packed bucket can hold all of its tokens. The token ladder is trimmed by the step's
    token budget, not by ``max_seq_len`` or the pool, so that row can be the longer one.
    ``stage_plan`` refuses a row that doesn't fit, so this is a width the copy can trust."""
    page = kv_config.tokens_per_page
    stream = min(kv_config.max_num_pages, -(-kv_config.max_seq_len // page))
    return max(stream, -(-num_tokens // page))


class _Staged(NamedTuple):
    """One plan label's kernel inputs, device views plus the host ints that
    pick the kernel variant. Built per label per step, hence a NamedTuple."""
    cu_seqlens_q: torch.Tensor  # [rows + 1]
    seqused_k: torch.Tensor  # [rows]
    block_table: torch.Tensor  # [rows, width]
    max_seqlen_q: int
    max_seqlen_k: int
    num_tokens: int  # query tokens the kernel reads (q can be longer, padded to a bucket)


class _PlanImage:
    """One plan's int32 inputs, ``[cu_seqlens_q | seqused_k | block_table]``: a host
    image, and the device buffer it goes to in one ``PinnedStager`` copy (the stager
    owns the pinned memory and fences its reuse).

    Every plan for the same key rewrites the host image in place. Table entries past
    a row's pages and tail tile keep stale values from earlier plans, which is fine
    because the kernel never reads them.
    """

    def __init__(self, numel: int, device: torch.device, stager: PinnedStager):
        self.numel = numel
        self.np = np.zeros(numel, dtype=np.int32)
        self.dev = torch.zeros(numel, dtype=torch.int32, device=device)
        self._stager = stager

    def send(self, n: int) -> None:
        self._stager.copy_(self.dev, self.np[:n])


def _image_numel(rows: int, width: int) -> int:
    return _round(rows + 1) + _round(rows) + rows * width


class _Rows(NamedTuple):
    """Kernel rows on the host: FlashInfer's CSR plus each row's KV length."""
    qo_indptr: np.ndarray
    kv_lens: np.ndarray
    kv_indptr: np.ndarray
    kv_indices: np.ndarray


def row_kv_lens(kv_indptr: np.ndarray, last_page_len: np.ndarray, page_size: int) -> np.ndarray:
    """Each row's KV length from FlashInfer's CSR. At least 1, since a row with
    no pages still points at ``SINK_PAGE``."""
    counts = kv_indptr[1:] - kv_indptr[:-1]
    lens = (counts - 1) * page_size + last_page_len
    return np.where(counts > 0, lens, 1).astype(np.int32)


def kernel_rows(ip: PagedIndptrs, page_size: int) -> _Rows:
    kv_indptr = ip.paged_kv_indptr.numpy()
    return _Rows(
        qo_indptr=ip.qo_indptr.numpy(),
        kv_lens=row_kv_lens(kv_indptr, ip.paged_kv_last_page_len.numpy(), page_size),
        kv_indptr=kv_indptr,
        kv_indices=ip.paged_kv_indices.numpy(),
    )


def per_query_rows(rows: _Rows, num_rows: int | None = None) -> _Rows:
    """One kernel row per query token, over its request's pages.

    A single query attends every key of its row even under the causal mask, so
    this computes non-causal attention. ``num_rows`` pads to a captured
    bucket's row count with rows that point at ``SINK_PAGE``.
    """
    spans = np.diff(rows.qo_indptr)
    tokens = int(rows.qo_indptr[-1])
    counts = np.repeat(np.diff(rows.kv_indptr), spans)
    kv_lens = np.repeat(rows.kv_lens, spans)
    starts = np.repeat(rows.kv_indptr[:-1], spans)
    kv_indptr = np.zeros(tokens + 1, dtype=np.int64)
    np.cumsum(counts, out=kv_indptr[1:])
    nnz = int(kv_indptr[-1])
    kv_indices = rows.kv_indices[np.repeat(starts - kv_indptr[:-1], counts) + np.arange(nnz)]
    if num_rows is not None:
        if num_rows < tokens:
            raise RuntimeError(
                f"{tokens} query tokens do not fit the {num_rows} kernel rows a "
                "captured cross-attention step was sized for"
            )
        pad = num_rows - tokens
        kv_indptr = np.concatenate((kv_indptr, np.full(pad, nnz, dtype=np.int64)))
        kv_lens = np.concatenate((kv_lens, np.ones(pad, dtype=np.int32)))
        tokens = num_rows
    return _Rows(
        qo_indptr=np.arange(tokens + 1, dtype=np.int32),
        kv_lens=kv_lens, kv_indptr=kv_indptr, kv_indices=kv_indices,
    )


def stage_plan(
    image: _PlanImage, rows: _Rows, width: int, pad_cols: int,
    max_seqlen_q: int, max_seqlen_k: int,
) -> _Staged:
    """Write one plan into ``image``, send it, and return its device views.

    Each block table row holds the row's pages, then ``pad_cols`` entries of
    ``SINK_PAGE`` so its tail tile reads a valid page.
    """
    num_rows = rows.qo_indptr.shape[0] - 1
    kv_indptr = rows.kv_indptr
    counts = kv_indptr[1:] - kv_indptr[:-1]
    if num_rows and int(counts.max()) + pad_cols > width:
        raise RuntimeError(
            f"a row of {int(counts.max())} pages does not fit a block table "
            f"{width} wide"
        )
    k_off = _round(num_rows + 1)
    bt_off = k_off + _round(num_rows)
    host = image.np
    host[:num_rows + 1] = rows.qo_indptr
    host[k_off:k_off + num_rows] = rows.kv_lens
    starts = bt_off + np.arange(num_rows, dtype=np.int64) * width
    nnz = int(kv_indptr[-1])
    if nnz:
        host[np.repeat(starts - kv_indptr[:-1], counts) + np.arange(nnz)] = rows.kv_indices
    tails = starts + counts
    host[(tails[:, None] + np.arange(pad_cols)).ravel()] = SINK_PAGE
    image.send(int(tails[-1]) + pad_cols if num_rows else bt_off)
    dev = image.dev
    return _Staged(
        cu_seqlens_q=dev[:num_rows + 1],
        seqused_k=dev[k_off:k_off + num_rows],
        block_table=dev[bt_off:bt_off + num_rows * width].view(num_rows, width),
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_tokens=int(rows.qo_indptr[-1]),
    )


def single_query_rows(qo_indptr: np.ndarray) -> bool:
    """Whether every row of a plan has one query token."""
    return bool(
        qo_indptr[-1] == qo_indptr.shape[0] - 1 and (np.diff(qo_indptr) == 1).all()
    )


class _UnifiedPlans:
    """Staging and the kernel call, shared by both AITER managers."""

    _device: torch.device
    _dtype: torch.dtype
    _kv_config: PagedKVConfig
    _scale: float
    _cg_images: dict
    _eager_images: dict
    _stager: PinnedStager
    _resident_qo: dict[tuple[int, int], torch.Tensor]
    _resident_cols: dict[int, torch.Tensor]

    def _gather_resident_staged(
        self,
        staged: _Staged,
        step: "CapturedResidentStep",
        pool: str,
        seqused_k: torch.Tensor,
        span: int,
    ) -> None:
        table = step.block_tables[pool]
        assert table.view is not None and table.width <= staged.block_table.shape[1], (
            f"resident block table width {table.width} exceeds staged table width {staged.block_table.shape[1]}"
        )
        page_size = self._kv_config.tokens_per_page
        gathered = table.view.index_select(0, step.slots)
        num_pages = (seqused_k + (page_size - 1)) // page_size
        cols = self._resident_cols.get(table.width)
        if cols is None:
            cols = self._resident_cols[table.width] = torch.arange(
                table.width, dtype=torch.int32, device=self._device,
            )
        masked = torch.where(cols.unsqueeze(0) < num_pages.unsqueeze(1), gathered, SINK_PAGE)
        staged.block_table[:, :table.width].copy_(masked)
        staged.seqused_k.copy_(seqused_k)
        rows = staged.seqused_k.shape[0]
        qo_key = (rows, span)
        full_qo = self._resident_qo.get(qo_key)
        if full_qo is None:
            full_qo = self._resident_qo[qo_key] = torch.arange(
                0, (rows + 1) * span, span, dtype=torch.int32, device=self._device,
            )
        staged.cu_seqlens_q.copy_(full_qo)
        step.reads_tables = True

    def _eager_image(self, label: str, slot: int, numel: int) -> _PlanImage:
        key = EagerSlotKey(label=label, slot=slot)
        image = self._eager_images.get(key)
        if image is None or image.numel < numel:
            image = self._eager_images[key] = _PlanImage(max(numel, 4096), self._device, self._stager)
        return image

    def _cg_image(self, lease: SlotLease, label: str, numel: int) -> _PlanImage:
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        image = self._cg_images.get(key)
        if image is None:
            image = self._cg_images[key] = _PlanImage(numel, self._device, self._stager)
        elif image.numel != numel:
            raise RuntimeError(
                f"AITER attention: bucket {lease.bucket} label {label!r} now "
                "plans a different number of kernel rows than it was captured with"
            )
        return image

    def _unified(
        self, q: torch.Tensor, plan: _Staged, kv_cache_layer: torch.Tensor,
    ) -> torch.Tensor:
        # a q shorter than the plan is read past its end, which shows up
        # later as an async memory fault
        assert q.shape[0] >= plan.num_tokens, (
            f"AITER attention: q has {q.shape[0]} tokens, the plan covers "
            f"{plan.num_tokens}"
        )
        qk = q if q.dtype == self._dtype else q.to(self._dtype)
        out = torch.empty(qk.shape, dtype=self._dtype, device=qk.device)
        # a plain call: both managers' `_attend` is compiler-disabled, so nothing traced reaches it
        _aiter_unified_attention(
            qk, kv_cache_layer[:, 0], kv_cache_layer[:, 1], out,
            plan.cu_seqlens_q, plan.seqused_k, plan.block_table,
            plan.max_seqlen_q, plan.max_seqlen_k, self._scale,
        )
        return out if out.dtype == q.dtype else out.to(q.dtype)


# marks a plan label that the non-causal fallback runs this step
_DELEGATED = object()

# Opt-in ``max_seqlen_k`` pin note (``AttentionConfig.decode_max_seqlen_k_pin``,
# default ``None`` = disabled):
#
# On AITER 0.1.25 gfx942 at page size 128, passing e.g. 4096 instead of a 32768
# pool context lowers ``compute_segment_params``'s ``NUM_SEGMENTS`` cap from 128
# to 64 when ``rows * kv_heads <= 75`` (above that batch size it changes nothing,
# and at page size <= 32 it has no effect). It does not select a 1-segment kernel
# variant and does not truncate rows longer than the pin: ``kernel_unified_attention_3d``
# and ``reduce_segments`` compute each row's ``tiles_per_segment`` from ``seqused_k``,
# widening segments to read every key. Must stay > 512 (<= 512 switches to the 2D
# kernel) and >= 2048 on tuning tables keyed by ``SKLT`` (< 2048).


class AiterPagedAttentionManager(_UnifiedPlans, AttentionManager):
    """Paged attention on AITER's unified attention (see the module docstring).

    A captured step stages into static buffers per (bucket, slot, label). The
    block table is as wide as a row of the bucket can be (``_row_pages``), and
    ``max_seqlen_q`` is pinned to the bucket's static query upper bound while
    ``max_seqlen_k`` defaults to ``max_seq_len`` (or ``min(max_seq_len,
    decode_max_seqlen_k_pin)`` on single-query decode buckets when opted in),
    so every replay uses the kernel variant its capture recorded. An eager step
    stages into per-(label, slot) buffers sized to the step, with the batch's
    own maxima.
    """

    # it keeps nothing per request (the pages are the KV resource's), so a rebuild
    # never runs over stale state here, as for `FlashInferManager`
    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
        verify_span: int = 1,
        decode_max_seqlen_k_pin: int | None = None,
    ):
        check_aiter_paged(kv_config, dtype)
        self._kv_cache_name = kv_cache
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._verify_span = verify_span
        self._decode_max_seqlen_k_pin = validate_decode_max_seqlen_k_pin(decode_max_seqlen_k_pin)
        self._scale = kv_config.head_dim ** -0.5
        self._pad_cols = -(-_TILE_TOKENS // kv_config.tokens_per_page)

        self._cg_images: dict[CGSlotKey, _PlanImage] = {}
        self._eager_images: dict[EagerSlotKey, _PlanImage] = {}
        self._stager = PinnedStager(torch.int32)
        # the (kernel rows, max_seqlen_q) or fallback each captured key was
        # first planned with, since a replay must run what its capture recorded
        self._cg_kinds: dict[CGSlotKey, object] = {}
        # captured staged views per (bucket, slot, label) for resident gather
        self._cg_staged: dict[CGSlotKey, _Staged] = {}
        self._resident_qo: dict[tuple[int, int], torch.Tensor] = {}
        self._resident_cols: dict[int, torch.Tensor] = {}
        # cached per graph walk: whether every capture on the walk can repeat
        self._repeat_walks: dict[str, bool] = {}

        self._current_plans: dict[str, object] = {}
        self._preplan_plans: dict[str, object] = {}
        self._preplanned = False
        self._preplan_delegated = False
        # FlashInfer manager for non-causal steps with multi-query rows
        self._fallback: AttentionManager | None = None

    def resident_refusal(self) -> str | None:
        return None

    def resident_span(self) -> int:
        return self._verify_span

    def verify_ahead_refusal(self) -> str | None:
        """Unconditional refusal across the planner until AITER lag-2 is validated.

        Collected over every owner in ``ResidentPlanner`` regardless of which
        walk this resource serves.
        """
        return "AITER verify has not been validated for asynchronous lag-2 plan-ahead"

    def max_repeats(self, step, ctx) -> int:
        if not step.causal or step.verify:
            return 1
        walk = ctx.graph_walk
        allowed = self._repeat_walks.get(walk)
        if allowed is None:
            kinds = [kind for key, kind in self._cg_kinds.items() if key.bucket.graph_walk == walk]
            allowed = self._repeat_walks[walk] = bool(kinds) and all(
                kind != "flashinfer fa2" and not (isinstance(kind, tuple) and kind[1] > 1)
                for kind in kinds
            )
        return ANY_REPEATS if allowed else 1

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        pool, stream = self._kv_cache_name, step.streams[self._kv_cache_name]
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label)
        staged = self._cg_staged.get(key)
        if staged is None or stream.reads:
            step.host_planned = True
            return
        self._gather_resident_staged(staged, step, pool, step.buffers.kv_len[pool] + stream.span, stream.span)

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # plan copies into device buffers that a replay reads
        return True

    def _noncausal_fallback(self) -> AttentionManager:
        if self._fallback is None:
            reason = flashinfer_rocm_unavailable_reason()
            if reason is not None:
                raise RuntimeError(
                    "attention backend 'aiter': a non-causal step with more than "
                    "one query per row needs AMD's FlashInfer build, which is not "
                    f"importable ({reason}); AITER's unified attention is causal only"
                )
            from mstar.engine.resources.attn.flashinfer import FlashInferManager

            self._fallback = FlashInferManager(
                kv_cache=self._kv_cache_name, device=self._device,
                dtype=self._dtype, kv_config=self._kv_config,
                **flashinfer_kwargs(self._kv_config, "auto"),
            )
        return self._fallback

    def plan(self, step: AttentionStep, ctx: StepContext):
        lease = ctx.slot_lease
        if ctx.resident is not None and lease is not None and lease.bucket in ctx.resident.host_plan_free:
            return
        refuse_context_only(step, type(self).__name__)
        self.reset_default_cursors()
        assert not ctx.is_preplan or lease is not None, (
            "preplan requires a cuda graph step: eager buffers are per slot, "
            "like the captured ones"
        )
        assert not (self._preplanned and ctx.is_preplan), (
            "attention preplan is already pending; clear_preplan before "
            "planning a different step ahead"
        )
        if self._preplanned:
            # this step was preplanned, so promote it
            if self._preplan_delegated:
                self._fallback.plan(step, ctx)
            self._current_plans = self._preplan_plans
            self._preplan_plans = {}
            self._preplanned = False
            self._preplan_delegated = False
            return

        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, (
            f"AITER attention expected plan result from {self._kv_cache_name}"
        )
        page_size = self._kv_config.tokens_per_page
        rows = {
            label: kernel_rows(out.cpu_indptrs, page_size)
            for label, out in plan_outputs.items()
        }
        delegate = not step.causal and not all(
            single_query_rows(r.qo_indptr) for r in rows.values()
        )
        if delegate:
            if lease is not None:
                for label in rows:
                    self._check_kind(lease, label, "flashinfer fa2")
            self._noncausal_fallback().plan(step, ctx)
            plans = dict.fromkeys(rows, _DELEGATED)
        elif lease is not None:
            plans = {
                label: self._stage_captured(label, r, lease, ctx.force_prefill)
                for label, r in rows.items()
            }
        else:
            plans = {label: self._stage_eager(label, r, ctx.slot) for label, r in rows.items()}

        if ctx.is_preplan:
            self._preplan_plans = plans
            self._preplan_delegated = delegate
            self._preplanned = True
        else:
            self._current_plans = plans

    def _check_kind(self, lease: SlotLease, label: str, kind: object) -> None:
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        first = self._cg_kinds.get(key)
        if first is None:
            self._cg_kinds[key] = kind
            self._repeat_walks.pop(lease.bucket.graph_walk, None)
        elif first != kind:
            raise RuntimeError(
                f"AITER attention: bucket {lease.bucket} label {label!r} was "
                f"captured as {first} and is now planned as {kind}; the graph "
                "would replay the wrong kernel"
            )

    def _stage_captured(
        self, label: str, rows: _Rows, lease: SlotLease, force_prefill: bool,
    ) -> _Staged:
        num_rows = rows.qo_indptr.shape[0] - 1
        # a decode bucket always has one token per row, while one row of a
        # packed bucket can hold all of its tokens, even when the bucket has
        # as many rows as tokens and replays mixed steps (`force_prefill`);
        # non-decode buckets keep the static bucket upper bound so every replay
        # layout under the same key selects the same kernel variant
        num_tokens = lease.bucket.num_tokens
        max_q = 1 if num_rows == num_tokens and not force_prefill else num_tokens
        if max_q == 1 and not single_query_rows(rows.qo_indptr):
            raise RuntimeError(
                f"AITER attention: decode bucket {lease.bucket} planned a row "
                "with more than one query token"
            )
        self._check_kind(lease, label, (num_rows, max_q))
        # per bucket, so its image keeps one size (`_cg_image`)
        width = _row_pages(self._kv_config, num_tokens) + self._pad_cols
        image = self._cg_image(lease, label, _image_numel(num_rows, width))
        # The decode pin only applies to decode-mode buckets (never packed prefills,
        # including singleton 1-row/1-token packed buckets where force_prefill is True),
        # and only caps AITER's host-side split count; longer rows are covered in full
        # via per-row ``seqused_k`` tiles per segment.
        max_k = self._kv_config.max_seq_len
        pin = self._decode_max_seqlen_k_pin
        if max_q == 1 and not force_prefill and pin is not None:
            max_k = min(max_k, pin)
        staged = stage_plan(
            image, rows, width, self._pad_cols,
            max_q, max_k,
        )
        self._cg_staged[CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)] = staged
        return staged

    def _stage_eager(self, label: str, rows: _Rows, slot: int) -> _Staged:
        num_rows = rows.qo_indptr.shape[0] - 1
        counts = np.diff(rows.kv_indptr)
        width = (int(counts.max()) if num_rows else 0) + self._pad_cols
        image = self._eager_image(label, slot, _image_numel(num_rows, width))
        return stage_plan(
            image, rows, width, self._pad_cols,
            int(np.diff(rows.qo_indptr).max()) if num_rows else 1,
            int(rows.kv_lens.max()) if num_rows else 1,
        )

    def clear_preplan(self):
        if self._preplan_delegated and self._fallback is not None:
            self._fallback.clear_preplan()
        # rebind instead of clear, since a consumed preplan dict is the live one
        self._preplanned = False
        self._preplan_delegated = False
        self._preplan_plans = {}

    ### Submodule-level functionality
    @torch.compiler.disable
    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        plan = self._current_plans.get(label)
        if plan is None:
            return None
        if plan is _DELEGATED:
            return self._fallback.qo_indptr_buf(label)
        return plan.cu_seqlens_q

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        # the layer already wrote this step's K/V to the pages (requires_kv_write)
        del k, v, layer_idx
        if label is None:
            label = self._default_label
        return self._attend(q, label, kv_cache_layer)

    @torch.compiler.disable
    def _attend(
        self, q: torch.Tensor, label: str, kv_cache_layer: torch.Tensor,
    ) -> torch.Tensor:
        plan = self._current_plans[label]
        if plan is _DELEGATED:
            return self._fallback.run(q, label, kv_cache_layer)
        return self._unified(q, plan, kv_cache_layer)


class AiterCrossManager(_UnifiedPlans, CrossAttentionManager):
    """Non-causal attention over a write-once context, on AITER's unified
    attention with one kernel row per query token (see ``per_query_rows``).

    The block table grows with the query span, which cross-attention keeps
    short (one token per request at decode). A captured step has one row per
    bucket token, the padding rows pointing at ``SINK_PAGE``.
    """

    def __init__(
        self,
        kv_cache: str,
        query_kv_cache: str | None,
        context_label: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
    ):
        super().__init__()
        check_aiter_paged(kv_config, dtype)
        self._kv_cache_name = kv_cache
        self._query_kv_cache_name = query_kv_cache
        self._context_label = context_label
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._scale = kv_config.head_dim ** -0.5
        self._pad_cols = -(-_TILE_TOKENS // kv_config.tokens_per_page)
        # a row reads one request's context, never the bucket's tokens. A capture's
        # context rows are sink rows of the template's context span, which models
        # set to the context array's max_len (Whisper's max_source_positions,
        # Canary's max_context), so a stream-wide table holds them
        self._cg_width = _row_pages(kv_config) + self._pad_cols

        self._cg_images: dict[CGSlotKey, _PlanImage] = {}
        self._cg_staged: dict[CGSlotKey, _Staged] = {}
        self._resident_qo: dict[tuple[int, int], torch.Tensor] = {}
        self._resident_cols: dict[int, torch.Tensor] = {}
        self._host_planned_buckets: set[BucketKey] = set()
        self._eager_images: dict[EagerSlotKey, _PlanImage] = {}
        self._stager = PinnedStager(torch.int32)
        self._current_plans: dict[str, _Staged] = {}
        self._preplan_plans: dict[str, _Staged] = {}
        self._preplanned = False

    def resident_refusal(self) -> str | None:
        if self._query_kv_cache_name == self._kv_cache_name:
            return "a context in the query's own pool would be a second stream on one resident row"
        return None

    def max_repeats(self, step, ctx) -> int:
        # a read-only context doesn't grow and a replay's queries pack as its step's,
        # so one plan serves every replay unless this manager fell back to host planning
        # (e.g. an appending context stream, multi-token query span, or cacheless queries)
        if self._query_kv_cache_name is None:
            return 1
        lease = ctx.slot_lease
        if lease is not None and lease.bucket is not None and lease.bucket in self._host_planned_buckets:
            return 1
        if any(b.graph_walk == ctx.graph_walk for b in self._host_planned_buckets):
            return 1
        return ANY_REPEATS

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        if self._query_kv_cache_name is None:
            step.host_planned = True
            self._host_planned_buckets.add(step.bucket)
            return
        pool, query = self._kv_cache_name, step.streams[self._query_kv_cache_name]
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=query.label)
        staged = self._cg_staged.get(key)
        if staged is None or query.span != 1 or not step.streams[pool].reads:
            step.host_planned = True
            self._host_planned_buckets.add(step.bucket)
            return
        self._gather_resident_staged(staged, step, pool, step.buffers.kv_len[pool].clamp(min=1), span=1)

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        return True

    def plan(self, step: AttentionStep, ctx: StepContext):
        lease = ctx.slot_lease
        if ctx.resident is not None and lease is not None and lease.bucket in ctx.resident.host_plan_free:
            return
        refuse_context_only(step, type(self).__name__)
        self.reset_default_cursors()
        assert not ctx.is_preplan or lease is not None, (
            "preplan requires a cuda graph step: eager buffers are per slot"
        )
        assert not (self._preplanned and ctx.is_preplan), (
            "cross attention preplan is already pending; clear_preplan before "
            "planning a different step ahead"
        )
        if self._preplanned:
            self._current_plans = self._preplan_plans
            self._preplan_plans = {}
            self._preplanned = False
            return

        context_views = self._context_views(ctx)
        page_size = self._kv_config.tokens_per_page
        plans = {}
        for plan_label, packing in self._query_packings(step, ctx).items():
            request_rows = kernel_rows(
                self._build_indptrs(packing, context_views), page_size,
            )
            if lease is not None:
                num_rows = lease.bucket.num_tokens
                image = self._cg_image(
                    lease, plan_label, _image_numel(num_rows, self._cg_width),
                )
                staged = stage_plan(
                    image, per_query_rows(request_rows, num_rows),
                    self._cg_width, self._pad_cols, 1, self._kv_config.max_seq_len,
                )
                plans[plan_label] = staged
                self._cg_staged[CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=plan_label)] = staged
                continue
            rows = per_query_rows(request_rows)
            num_rows = rows.qo_indptr.shape[0] - 1
            width = (int(np.diff(rows.kv_indptr).max()) if num_rows else 0) + self._pad_cols
            image = self._eager_image(plan_label, ctx.slot, _image_numel(num_rows, width))
            plans[plan_label] = stage_plan(
                image, rows, width, self._pad_cols,
                1, int(rows.kv_lens.max()) if num_rows else 1,
            )
        if ctx.is_preplan:
            self._preplan_plans = plans
            self._preplanned = True
        else:
            self._current_plans = plans

    def clear_preplan(self):
        self._preplanned = False
        self._preplan_plans = {}

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One layer's cross attention. ``kv_cache_layer`` is a layer of the
        context cache, and is only read."""
        if label is None:
            label = self._default_label
        return self._attend(q, label, kv_cache_layer)

    @torch.compiler.disable
    def _attend(
        self, q: torch.Tensor, label: str, kv_cache_layer: torch.Tensor,
    ) -> torch.Tensor:
        return self._unified(q, self._current_plans[label], kv_cache_layer)
