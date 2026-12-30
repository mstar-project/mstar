"""Sparse MLA on TRT-LLM's token-sparse kernel, for Blackwell (SM100, SM103).

FlashInfer's own kernel, which ``sparse_mla`` runs, plans each step's lengths on the host and reads the rows' slots
end to end, so every layer packs them first. TRT-LLM's (``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla``) has no
plan: it takes the slots as the matrix a DSA selection writes, and each row's length. ``TrtllmGraphPlan`` and
``TrtllmEagerPlans`` answer the calls of ``sparse_mla``'s plans, so a resource picks one pair where it is built, the
same on every rank of its node (`usable`).

Over an fp8 (e4m3) cache the kernel takes an fp8 query as well, which ``attend`` rounds, at a scale of 1 like the
cache's: the query is bf16 up to there. It rounds the softmax's weights to e4m3 too, to 1/448 of the largest so far.
The three together put its output about 4% of its norm from fp32, where bf16 is within 0.3%.

The kernel attends each row's first ``lens`` slots and skips ``-1`` entries past ``lens`` without loading KV. Entries
past ``lens`` must be ``-1`` (a non-negative tail index within the row's final 16-slot tile still loads KV and can
propagate NaN from uninitialized or recycled pages). Both DSA selection and ``window_slots(packed=False)`` pad with
``-1``. A row of length 0 comes back as NaN with an arbitrary log-sum-exp, so a plan refuses one. Each DSA row
attends itself, and so does each window's.
"""
from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

from mstar.distributed.agreement import GpuFaultError, node_refusal
from mstar.engine.resources.attn.workspace import Workspace
from mstar.platforms import current_platform
from mstar.utils.fp8_block import FP8_DTYPE
from mstar.utils.h2d import PinnedStager
from mstar.utils.low_row_gemm import device_fault
from mstar.utils.quant_fp8 import to_e4m3

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mstar.distributed.communication import JointGroups
    from mstar.engine.resources.kv.config import PagedKVConfig

logger = logging.getLogger(__name__)

# the latent split the kernel is built for, and the entries of a page of the cache as it views one, which its slots
# don't depend on
RANK, ROPE, PAGE = 512, 64, 32
# The entries of a cache, by its dtype, that the kernels load from its start whatever a row attends. They use none of
# them, but over a smaller cache they read past its end, which faults where nothing is mapped there. Measured, at 8 to
# 64 heads and from one row on. ``_probe_pages`` bounds the load probe's cache to at most ``max(MIN_ENTRIES, width)``.
# Upstream: flashinfer-ai/flashinfer#6484, fixed on FlashInfer main by #10669 (not yet in v0.7.6.post1..v0.7.8.post1).
# Drop MIN_ENTRIES / too_small once a FlashInfer release ships #10669 and the guard-page test passes without it.
MIN_ENTRIES = {torch.bfloat16: 128, FP8_DTYPE: 256}
# rows exercised during preflight kernel loading (1 through 768)
_PROBE_ROWS = (1, *(n * 2 ** power for power in range(9) for n in (2, 3)))
# rows of one launch, as ``sparse_mla.MAX_ROWS``
MAX_ROWS = 8192
# What a launch takes of its workspace, which it doesn't check. For the log-sum-exp, 256 float2 a row and head and a
# guard after them (FlashInfer's launcher). For split-KV partials, match TensorRT-LLM's bound from
# ``FmhaDecodeWrapper``: ``sm_count * 256 * (2 * 4 + 2 * RANK)`` (40.3 MiB at 160 SMs), floored at 48 MiB (up to
# 190 SMs; ``_partial_bytes`` scales above that by the device SM count).
_LSE_BYTES, _GUARD_BYTES, _PARTIAL_BYTES = 256 * 8, 1 << 20, 48 << 20
# Floor held by eager LSE plans (`TrtllmEagerPlans(..., lse=True)`): beside the 49 MiB of partials and guard, the
# remaining 79 MiB holds 5,056 rows at 8 heads (2,528 at 16, 632 at 64). `Workspace` starts with what FlashInfer's own
# kernels take (~22 MiB), and non-LSE plans hold only one row's LSE scratch (50 MiB).
_EAGER_BYTES = 128 << 20


def _partial_bytes(device: torch.device) -> int:
    """Split-KV partial scratch on ``device``: TensorRT-LLM's ``sm_count * 256 * (8 + 2 * RANK)`` bound, floored at
    ``_PARTIAL_BYTES`` (48 MiB)."""
    if device.type != "cuda":
        return _PARTIAL_BYTES
    from flashinfer.utils import get_device_sm_count

    return max(_PARTIAL_BYTES, get_device_sm_count(device) * 256 * (2 * 4 + 2 * RANK))


def _probe_pages(pool: PagedKVConfig, width: int, dtype: torch.dtype) -> int:
    """Bounded probe cache size (in 32-entry pages) whose effective capacity ``min(probe_entries, width)`` matches
    ``min(pool_entries, width)`` for FlashInfer's query-tile and split-KV kernel selection while respecting
    ``MIN_ENTRIES[dtype]``."""
    pool_entries = pool.max_num_pages * pool.tokens_per_page
    probe_entries = max(MIN_ENTRIES[dtype], min(pool_entries, width))
    return -(-probe_entries // PAGE)


def refusal(device: torch.device, heads: int, rank: int, rope: int, page_size: int) -> str | None:
    """Why the kernel can't attend a cache of ``page_size`` pages on ``device``, or None."""
    if torch.device(device).type != "cuda" or current_platform.cuda_capability(device) not in ((10, 0), (10, 3)):
        return "it runs on SM100 and SM103"
    if (rank, rope) != (RANK, ROPE):
        return f"it takes latents of {RANK} + {ROPE} channels, not {rank} + {rope}"
    if heads > 64:
        return f"it is checked up to 64 query heads, not {heads}"
    if page_size % PAGE:
        return f"it views the cache in pages of {PAGE} entries, which don't fill one of {page_size}"
    from mstar.engine.resources.attn.flashinfer_mla import _flashinfer_at_least

    return None if _flashinfer_at_least("0.7.6") else "it needs FlashInfer 0.7.6"


@functools.cache
def _load_error(device: torch.device, heads: int, width: int, dtype: torch.dtype, probe_pages: int,
                lse: bool = False) -> str | None:
    """Launch every kernel a plan of ``width`` slots a row over a cache of ``dtype`` and effective capacity
    ``probe_pages * PAGE`` may take (with or without LSE), or say why one doesn't run. FlashInfer picks kernels by the
    row count and ``min(max_seq_len, sparse_mla_top_k)``, and gets them from ``flashinfer-cubin`` or downloads them at
    first launch, which can't wait for a request or a capture. A transient OOM or GPU fault re-raises without
    caching."""
    error, queued = None, False
    try:
        counters = _counters(1024, heads, device)
        queued = True
        ws_bytes = _GUARD_BYTES + _partial_bytes(device) + _LSE_BYTES * heads * (max(_PROBE_ROWS) if lse else 1)
        workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
        latent = torch.zeros(probe_pages, PAGE, RANK + ROPE, dtype=dtype, device=device)
        for rows in _PROBE_ROWS:
            query = torch.zeros(rows, heads, RANK + ROPE, dtype=dtype, device=device)
            slots = torch.full((rows, width), -1, dtype=torch.int32, device=device)
            slots[:, 0] = 0
            lens = torch.ones((rows,), dtype=torch.int32, device=device)
            out = torch.empty(rows, heads, RANK, dtype=torch.bfloat16, device=device)
            lse_buf = torch.empty(rows, heads, dtype=torch.float32, device=device) if lse else None
            _launch(query, latent, slots, lens, workspace, counters, 1.0, out, lse=lse_buf)
    except torch.OutOfMemoryError:
        raise
    except torch.AcceleratorError as exc:
        raise GpuFaultError(f"{device} failed as TRT-LLM's sparse MLA was loaded: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - no compiler, no network for the kernels, or a FlashInfer without them
        error = f"{type(exc).__name__}: {exc}"
    # Tensor fills and launches run asynchronously on the GPU, so wait for any queued work before returning a fallback.
    if queued and (fault := device_fault(device)) is not None:
        raise GpuFaultError(f"{device} failed as TRT-LLM's sparse MLA was loaded: {fault}") from fault
    return error


def too_small(pool: PagedKVConfig, dtype: torch.dtype) -> str | None:
    """Why the kernels can't run over ``pool``'s cache in ``dtype``, however few entries its rows attend, or None."""
    if dtype not in MIN_ENTRIES:
        return f"it attends {torch.bfloat16} or {FP8_DTYPE} latents, not {dtype}"
    held, least = pool.max_num_pages * pool.tokens_per_page, MIN_ENTRIES[dtype]
    if held >= least:
        return None
    return (f"it loads the first {least} entries of a cache in {dtype}, and this pool's {pool.max_num_pages} pages of "
            f"{pool.tokens_per_page} hold {held} (max_num_pages: {-(-least // pool.tokens_per_page)} is enough)")


def _probe_capacities(pool: PagedKVConfig, width: int, dtype: torch.dtype) -> tuple[int, ...]:
    """Bounded probe cache sizes (in 32-entry pages) to preflight.

    Covers the pool's current effective capacity ``min(pool_entries, width)`` and, when the pool starts smaller than
    ``width`` (for example before ``KVManager.grow`` expands an ``auto`` pool), also covers every power-of-two
    effective-capacity threshold up to ``width`` so post-growth launches cannot hit an unloaded kernel."""
    now = _probe_pages(pool, width, dtype)
    full = -(-max(MIN_ENTRIES[dtype], width) // PAGE)
    if now >= full:
        return (now,)
    pages = [now]
    cap = 1 << (now * PAGE).bit_length()
    while cap < full * PAGE:
        p = -(-cap // PAGE)
        if p > pages[-1]:
            pages.append(p)
        cap <<= 1
    if full > pages[-1]:
        pages.append(full)
    return tuple(pages)


def _preflight_load(device: torch.device, heads: int, width: int, dtype: torch.dtype,
                    capacities: tuple[int, ...], lse: bool) -> str | None:
    """Run ``_load_error`` across every required capacity and LSE mode (non-LSE always, plus LSE when ``lse`` is
    true)."""
    modes = (False, True) if lse else (False,)
    for pages in capacities:
        for with_lse in modes:
            err = _load_error(device, heads, width, dtype, pages, lse=with_lse)
            if err is not None:
                return err
    return None


def usable(pool: PagedKVConfig, device: torch.device, width: int, owner: str, group: JointGroups | None = None,
           dtype: torch.dtype = torch.bfloat16, lse: bool = False) -> bool:
    """Whether ``owner``'s plans of ``width`` slots a row over ``pool``'s cache, in ``dtype``, run here and on every
    other rank of ``group``, with every kernel they may take loaded (non-LSE launches always, plus LSE launches when
    ``lse`` is true). Preflights ``min(pool_entries, width)`` and power-of-two capacity thresholds up to ``width``;
    when ``pool`` grows later via ``KVManager.grow`` to a final capacity below ``width``, callers must re-call
    ``usable`` at the final grown capacity before capture. The ranks all call this at the same point, before one builds
    what only one of the two kernels needs. Safe both standalone and inside ``raises_together(group)``: GPU faults and
    OOMs cast a failure vote on ``group`` before raising so peers never hang. Where the GPUs should run them and one
    can't, or the pool is too small for them, it says so, and FlashInfer's kernel serves on all. That one reads no fp8
    cache, so there this raises instead."""
    heads = pool.num_qo_heads
    why = node_refusal(
        group, lambda: refusal(device, heads, pool.kv_lora_rank, pool.qk_rope_head_dim, pool.tokens_per_page))
    small = None if why is not None else too_small(pool, dtype)
    # the device with its index
    error = why or node_refusal(
        group,
        lambda: small or _preflight_load(
            torch.empty(0, device=device).device, heads, width, dtype, _probe_capacities(pool, width, dtype), lse=lse,
        ),
    )
    if error is not None and dtype == FP8_DTYPE:
        raise ValueError(f"{owner}: only TRT-LLM's sparse MLA attends fp8 latents, and {error}. Leave the latent "
                         "pool's `quant` out")
    if why is not None:
        return False
    if error is not None:
        hint = "" if small else "Install the flashinfer-cubin wheel of this FlashInfer if the node has no network. "
        logger.warning("%s: TRT-LLM's sparse MLA doesn't run, so FlashInfer's slower kernel does. %s%s", owner, hint,
                       error)
    return error is None


def keep_readable(pool: PagedKVConfig, device: torch.device, dtype: torch.dtype, name: str,
                  group: JointGroups | None) -> None:
    """Take ``quant`` off ``pool``, whose pages hold latents, where the node's GPUs have no kernel that attends
    quantized ones: it stores ``dtype`` there, as without the setting. The pool, its attention and the resource of the
    picks share this config and are built in any order, so each asks before it reads ``quant``. All ranks of ``group``
    build in one order, so they ask together, and take it off together. Safe both standalone and inside
    ``raises_together(group)``."""
    if pool.quant is None or device.type != "cuda":
        return
    why = node_refusal(group, lambda: refusal(
        device, pool.num_qo_heads, pool.kv_lora_rank, pool.qk_rope_head_dim, pool.tokens_per_page))
    if why is not None:
        logger.warning(
            "KV %s: only TRT-LLM's sparse MLA attends latents in %s, and %s. They stay in %s, on %d times the memory",
            name, pool.quant.format, why, dtype, dtype.itemsize)
        pool.quant = None


def _counters(rows: int, heads: int, device: torch.device) -> torch.Tensor:
    """The semaphores of a launch of up to ``rows`` rows, which each launch leaves at zero again. FlashInfer would make
    them at each call, and a graph would then clear them in a kernel of its own at every layer."""
    from flashinfer.utils import get_device_sm_count, get_trtllm_gen_multi_ctas_kv_counter_bytes

    return torch.zeros(get_trtllm_gen_multi_ctas_kv_counter_bytes(rows, heads, get_device_sm_count(device)),
                       dtype=torch.uint8, device=device)


def _launch(query, latent, slots, lens, workspace, counters, sm_scale, out, lse=None) -> torch.Tensor:
    """``query [T, H, RANK + ROPE]``, in ``latent``'s dtype, over each row's first ``lens`` of ``slots [T, width]``:
    ``out [T, H, RANK]`` bf16, and with ``lse [T, H]`` fp32 the scores' natural log-sum-exp in it."""
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    rows, heads, width = *query.shape[:2], slots.shape[1]
    result = trtllm_batch_decode_with_kv_cache_mla(
        query.view(rows, 1, heads, -1), latent.view(-1, 1, PAGE, latent.shape[-1]), workspace,
        qk_nope_head_dim=64, kv_lora_rank=RANK, qk_rope_head_dim=ROPE,
        block_tables=slots.view(rows, 1, width), seq_lens=lens, max_seq_len=latent.shape[0] * latent.shape[1],
        sparse_mla_top_k=width, out=out.view(rows, 1, heads, RANK),
        bmm1_scale=sm_scale, bmm2_scale=1.0, backend="trtllm-gen", lse=lse,
        return_lse=lse is not None, return_lse_base=None if lse is None else "basee",
        multi_ctas_kv_counter_buffer=counters,
    )
    return result if lse is None else result[0]


class TrtllmPlan:
    """A step's rows: their lengths on the device, a window's slots, and what a launch scratches in. ``attend`` is
    ``sparse_mla.SparseGraphPlan.attend``."""

    def __init__(self, lens: torch.Tensor, heads: int, workspace: Workspace, counters: torch.Tensor, sm_scale: float,
                 slots: torch.Tensor | None = None, rows: int = 1, lse: bool = False,
                 _lse_split_warned: list[bool] | None = None, width: int | None = None):
        """``rows``: how many a launch should hold with their log-sum-exps when ``lse`` is true and the workspace can
        still grow."""
        self._lens, self._heads, self._width = lens, heads, width
        self._workspace, self._counters = workspace, counters
        self._sm_scale, self._slots = sm_scale, slots
        self._empty_rows: torch.Tensor | None = None
        self._has_gathered = False
        self._lse_split_warned = [False] if _lse_split_warned is None else _lse_split_warned
        # the rows whose log-sum-exps fit one launch's workspace beside the partials
        lse_row = _LSE_BYTES * heads
        rest = _GUARD_BYTES + _partial_bytes(workspace.tensor.device)
        want_rows = max(1, min(rows, MAX_ROWS)) if lse and not workspace.sealed else 1
        workspace.reserve(rest + lse_row * want_rows)
        self._lse_rows = min((workspace.tensor.numel() - rest) // lse_row, MAX_ROWS)

    @torch.compiler.disable
    def attend(self, q_nope, q_pe, latent, slots=None, return_lse: bool = False):
        slots = self._slots if slots is None else slots
        if q_nope.shape[-1] != RANK or q_pe.shape[-1] != ROPE:
            raise ValueError(
                f"TRT-LLM sparse MLA requires q_nope[..., {RANK}] and q_pe[..., {ROPE}], got "
                f"{tuple(q_nope.shape)} and {tuple(q_pe.shape)}"
            )
        query = torch.cat([q_nope, q_pe], dim=-1).to(torch.bfloat16)
        rows, heads = query.shape[:2]
        if heads != self._heads:
            raise ValueError(f"TRT-LLM sparse MLA plan was built for {self._heads} heads, got {heads}")
        if (
            slots is None
            or slots.ndim != 2
            or slots.shape[0] != rows
            or (self._width is not None and slots.shape[1] != self._width)
            or slots.dtype != torch.int32
            or not slots.is_contiguous()
        ):
            want_w = self._width if self._width is not None else "width"
            raise ValueError(
                f"TRT-LLM sparse MLA requires contiguous int32 slots [{rows}, {want_w}], got "
                f"{None if slots is None else (tuple(slots.shape), slots.dtype, slots.is_contiguous())}"
            )
        if self._lens.shape != (rows,) or self._lens.dtype != torch.int32:
            raise ValueError(
                f"TRT-LLM sparse MLA requires int32 lens [{rows}], got "
                f"shape={tuple(self._lens.shape)} dtype={self._lens.dtype}"
            )
        out = query.new_empty(rows, heads, RANK)
        lse = query.new_empty(rows, heads, dtype=torch.float32) if return_lse else None
        if self._has_gathered and self._empty_rows is not None and slots is not self._slots:
            # External slots for a gathered plan may hold -1 or stale indices on zero-length rows whose length was
            # clamped to 1; point column 0 at sink slot 0 without mutating the caller's buffer (capture-safe).
            slots = slots.clone()
            slots[:, 0].copy_(torch.where(self._empty_rows, 0, slots[:, 0]))
        if latent.dtype == FP8_DTYPE:
            query = to_e4m3(query)
        step = self._lse_rows if return_lse else MAX_ROWS
        if return_lse and self._lse_rows < min(rows, MAX_ROWS) and not self._lse_split_warned[0]:
            self._lse_split_warned[0] = True
            logger.warning(
                "TRT-LLM sparse MLA workspace %s (%d MiB%s) fits %d of %d rows with LSE at %d heads; "
                "splitting into %d launches",
                self._workspace.name,
                self._workspace.tensor.numel() >> 20,
                ", sealed" if self._workspace.sealed else "",
                self._lse_rows,
                rows,
                heads,
                -(-rows // self._lse_rows),
            )
        for start in range(0, rows, step):
            part = slice(start, start + step)
            _launch(query[part], latent, slots[part], self._lens[part], self._workspace.tensor, self._counters,
                    self._sm_scale, out[part], None if lse is None else lse[part])
        if lse is not None and self._has_gathered and self._empty_rows is not None:
            # Rows whose gathered length was <= 0 attended sink slot 0; mask their LSE to -inf so bank merges
            # (`merge_mla_banks`) assign them zero weight rather than a finite score from sink slot 0.
            lse.masked_fill_(self._empty_rows[:, None], float("-inf"))
        return (out, lse) if return_lse else out


def _checked(lens: Sequence[int], width: int) -> np.ndarray:
    lens = np.minimum(np.asarray(lens, dtype=np.int32), width)
    bad = lens <= 0
    if bad.any():
        idx = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"row {idx} attends {int(lens[idx])} slots, which TRT-LLM's sparse MLA answers with NaN"
        )
    return lens


class TrtllmGraphPlan(TrtllmPlan):
    """``rows`` query rows of up to ``width`` slots under a CUDA graph: their lengths and a window's slots in buffers of
    its own, which ``plan`` refills outside the graph and the replay reads. Its counters are its own too, so the graphs
    of two capture slots may overlap."""

    # a window's slots come a row of ``width`` after another, not end to end
    packs = False

    def __init__(self, rows: int, width: int, heads: int, sm_scale: float, workspace: Workspace, stager: PinnedStager,
                 slots: torch.Tensor | None = None, lse: bool = False):
        """``slots``: room for a window's, which other buckets' plans on the capture slot may share. ``lse``: whether
        this resource reads log-sum-exps, reserving room for all ``rows`` in one launch before the workspace is
        sealed."""
        device = workspace.tensor.device
        super().__init__(torch.ones(rows, dtype=torch.int32, device=device), heads, workspace,
                         _counters(min(rows, MAX_ROWS), heads, device), sm_scale,
                         None if slots is None else slots[:rows * width].view(rows, width), rows, lse=lse,
                         width=width)
        self._empty_rows = torch.zeros(rows, dtype=torch.bool, device=device)
        self.rows, self.width, self._stager = rows, width, stager
        self._planned_as = (heads, RANK, ROPE, sm_scale)

    def plan(self, lens: Sequence[int], heads: int, kv_lora_rank: int, kpe: int, sm_scale: float,
             packed: np.ndarray | None = None) -> None:
        """The step's row lengths, and with ``packed`` a window's rows of ``width`` slots (padded with ``-1`` past
        each row's length). Both are staged through this plan's ``PinnedStager`` (do not pass a buffer held by
        ``self._stager.lend``)."""
        assert len(lens) == self.rows and (heads, kv_lora_rank, kpe, sm_scale) == self._planned_as
        self._has_gathered = False
        self._stager.copy_(self._lens, _checked(lens, self.width))
        if packed is not None:
            if self._slots is None:
                raise ValueError("TrtllmGraphPlan received packed slots without a slots buffer")
            arr = np.ascontiguousarray(packed, dtype=np.int32).reshape(-1)
            if arr.size != self.rows * self.width:
                raise ValueError(f"expected {self.rows * self.width} packed slots, got {arr.size}")
            self._stager.copy_(self._slots, arr)

    def gather(self, lens: torch.Tensor, slots: torch.Tensor | None = None) -> None:
        """What ``plan`` sets, from tensors on the device: each row's length, clamped to ``[1, width]`` so a
        zero-length row never produces NaN, and a window's slots. For any row with ``lens <= 0``, overwrites owned
        slot 0 with sink slot 0 (callers reusing the owned buffer on a later non-empty step must refill ``slots``)
        and records it so ``attend(..., return_lse=True)`` masks its LSE to ``-inf``. A resident step's graph records
        it, so its replays need no plan."""
        empty = lens <= 0
        self._has_gathered = True
        self._empty_rows.copy_(empty)
        self._lens.copy_(lens.clamp(1, self.width))
        if slots is not None:
            self._slots.copy_(slots)
        if self._slots is not None:
            self._slots[:, 0].copy_(torch.where(empty, 0, self._slots[:, 0]))


class TrtllmEagerPlans:
    """The eager steps' plans, on one workspace and one set of counters: eager forwards run one after another."""

    packs = False

    def __init__(self, workspace: Workspace, stager: PinnedStager, heads: int = 1, lse: bool = False):
        device = workspace.tensor.device
        self._workspace, self._stager, self._heads, self._lse = workspace, stager, heads, lse
        # Allocate counters before Workspace.seal() and serving so an allocation failure cannot happen on one TP rank
        # mid-step or undersize counters for later head counts.
        self._counters = _counters(MAX_ROWS, heads, device)
        self._lse_split_warned = [False]
        # Reserve eager scratch before Workspace.seal() freezes sizes after graph capture. Only resources that request
        # log-sum-exps hold the larger `_EAGER_BYTES` floor; non-LSE callers stay at one row's scratch (50 MiB).
        floor = _GUARD_BYTES + _partial_bytes(device) + _LSE_BYTES * heads
        workspace.reserve(max(_EAGER_BYTES, floor) if lse else floor)

    def plan(self, lens: Sequence[int], width: int, heads: int, kv_lora_rank: int, kpe: int, sm_scale: float,
             packed: np.ndarray | None = None) -> TrtllmPlan:
        """``packed``: a window's rows of ``width`` slots, staged through this plan's ``PinnedStager``."""
        if heads != self._heads or (kv_lora_rank, kpe) != (RANK, ROPE):
            raise ValueError(
                f"TrtllmEagerPlans was built for heads={self._heads}, rank={RANK}, kpe={ROPE}; "
                f"got heads={heads}, rank={kv_lora_rank}, kpe={kpe}"
            )
        workspace = self._workspace
        device = workspace.tensor.device
        held = torch.empty(len(lens), dtype=torch.int32, device=device)
        self._stager.copy_(held, _checked(lens, width))
        slots = None
        if packed is not None:
            arr = np.ascontiguousarray(packed, dtype=np.int32).reshape(-1)
            if arr.size != len(lens) * width:
                raise ValueError(f"expected {len(lens) * width} packed slots, got {arr.size}")
            slots = torch.empty((len(lens), width), dtype=torch.int32, device=device)
            self._stager.copy_(slots, arr)
        return TrtllmPlan(held, heads, workspace, self._counters, sm_scale, slots, rows=len(lens), lse=self._lse,
                          _lse_split_warned=self._lse_split_warned, width=width)
