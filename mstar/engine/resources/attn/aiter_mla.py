"""Multi-head latent attention on AMD GPUs with AITER's Triton MLA kernels.

The ROCm counterpart of ``FlashInferMLAManager``: the same ``KVLayout.MLA`` cache, one
``[ckv | kpe]`` latent per token, and the same call (the absorbed ``q_nope`` and the rope
query ``q_pe`` in, ``[tokens, heads, kv_lora_rank]`` out, which the layer takes through
``W_UV``). A step whose rows all hold the same number of queries (decode, an MTP verify
block) runs ``mla_decode_fwd``, which splits each row's keys over segments; any other step
(prefill) runs ``mla_prefill_fwd``. Both are causal from each row's end and read the paged
cache in place through a dense block table, staged as ``AiterPagedAttentionManager``
stages its own.

The kernels read one block-table entry per KV tile, a tile as long as a block. A page of
128 tokens as one tile is a ``[128, kv_lora_rank]`` load, past what a gfx942 CU holds, so
the cache is read as sub-pages of ``SUBPAGE`` tokens (its pages are contiguous, so the
view is free) and the block table names sub-pages.

The kernels load whole tiles and mask only the scores, so a non-finite latent past a row's
length would reach the output (0 * NaN). A tile here never leaves the row's own pages (no
tile is longer than a page), so the sink page that capture's dummy rows write is never read
for a real row, and past a row's length its last page holds only what a request wrote there
or the pool's zeros.

The kernels take a rope part of at least 16 columns; a cache without one (a NoPE model)
keeps a zero slot ``mla_rope_slot`` wide on ROCm. They return no log-sum-exp, so a
context-parallel pool and steps split over SP ranks are refused, as is
``AttentionStep.context_only``.

AITER is imported on first use. Nothing here runs on NVIDIA.
"""

import functools
import logging
from typing import NamedTuple

import numpy as np
import torch

from mstar.engine.resources.attn.aiter import (
    _image_numel,
    _PlanImage,
    _row_pages,
    _Rows,
    _Staged,
    kernel_rows,
    stage_plan,
)
from mstar.engine.resources.attn.base import AttentionManager, EagerSlotKey
from mstar.engine.resources.attn.config import (
    AITER_MLA_MIN_ROPE_DIM as MIN_ROPE_DIM,
)
from mstar.engine.resources.attn.config import (
    AttentionStep,
    refuse_context_only,
)
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.step import SlotLease, StepContext
from mstar.utils.h2d import PinnedStager

logger = logging.getLogger(__name__)

# tokens per kernel tile: a [SUBPAGE, kv_lora_rank] latent load per step of the key loop
SUBPAGE = 32
# Rows of up to this many queries each, all alike (decode, an MTP verify block), take the
# decode kernel, which splits a row's keys over segments; others take the prefill kernel.
MAX_DECODE_QUERIES = 8
_DTYPES = (torch.bfloat16,)
# one table column of SINK_PAGE past each row's pages, as `AiterPagedAttentionManager` pads
_PAD_COLS = 1


@functools.cache
def aiter_mla_unavailable_reason() -> str | None:
    """Why AITER's Triton MLA kernels can't be imported, or None."""
    try:
        from aiter.ops.triton.attention.mla import (  # noqa: F401
            mla_decode_fwd,
            mla_prefill_fwd,
        )
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def subpage_size(page_size: int) -> int:
    """Tokens per kernel tile for a cache of ``page_size``-token pages: ``SUBPAGE``, or the
    page itself where it is smaller."""
    return min(SUBPAGE, page_size)


def check_aiter_mla(kv_config: PagedKVConfig, dtype: torch.dtype) -> None:
    """Refuse at build time a cache the kernels can't read."""
    reason = aiter_mla_unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"attention backend 'aiter_mla' needs AITER's Triton MLA kernels ({reason})")
    if kv_config.layout != KVLayout.MLA:
        raise ValueError(f"attention backend 'aiter_mla' reads a KVLayout.MLA cache, not {kv_config.layout}")
    if dtype not in _DTYPES:
        raise ValueError(f"attention backend 'aiter_mla': KV dtype {dtype} is not supported; use bfloat16")
    rank, rope = kv_config.kv_lora_rank, kv_config.qk_rope_head_dim
    for name, dim, low in (("kv_lora_rank", rank, 16), ("qk_rope_head_dim", rope, MIN_ROPE_DIM)):
        if dim < low or dim & (dim - 1):
            raise ValueError(
                f"attention backend 'aiter_mla': {name} {dim} must be a power of two of at least {low} "
                "(a NoPE model keeps a rope slot of mla_rope_slot(0) columns)"
            )
    page = kv_config.tokens_per_page
    if page % subpage_size(page):
        raise ValueError(
            f"attention backend 'aiter_mla': page_size {page} is not a multiple of the {SUBPAGE}-token tile"
        )
    if not kv_config.qo_heads_given:
        raise ValueError("attention backend 'aiter_mla' needs the cache's num_qo_heads, the model's query heads")


def subpage_rows(rows: _Rows, ratio: int) -> _Rows:
    """``rows`` over sub-pages: page ``p`` becomes sub-pages ``p * ratio`` to ``p * ratio + ratio - 1``.
    A row's lengths are unchanged; the kernels read only the sub-pages its length covers."""
    if ratio == 1:
        return rows
    pages = rows.kv_indices.astype(np.int64)
    sub = (pages[:, None] * ratio + np.arange(ratio, dtype=np.int64)).reshape(-1)
    return _Rows(
        qo_indptr=rows.qo_indptr,
        kv_lens=rows.kv_lens,
        kv_indptr=rows.kv_indptr.astype(np.int64) * ratio,
        kv_indices=sub.astype(np.int32),
    )


def uniform_rows(qo_indptr: np.ndarray) -> bool:
    """Whether every row of a plan has the same number of query tokens (at least one)."""
    spans = np.diff(qo_indptr)
    return spans.size > 0 and int(spans.min()) == int(spans.max()) > 0


class _MLAPlan(NamedTuple):
    staged: _Staged
    # every row holds `queries` tokens: the decode kernel; else the prefill kernel
    decode: bool


class AiterMLAManager(AttentionManager):
    """Absorbed MLA on AITER's Triton kernels (see the module docstring).

    A captured step stages into static buffers per (bucket, slot, label), with
    ``max_seqlen_k`` pinned to the cache's ``max_seq_len`` and the kernel (decode or prefill)
    fixed per bucket, so a replay runs the variant its capture recorded. An eager step stages
    into per-(label, slot) buffers sized to the step.
    """

    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
        sm_scale: float | None = None,
    ):
        if sm_scale is None:
            raise ValueError(
                "AttentionConfig.sm_scale must be set for MLA: the kernel scores the absorbed "
                "latent, so it needs the original qk head dim's scale"
            )
        check_aiter_mla(kv_config, dtype)
        self._kv_cache_name = kv_cache
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._scale = float(sm_scale)
        self._rank = kv_config.kv_lora_rank
        self._rope = kv_config.qk_rope_head_dim
        self._sub = subpage_size(kv_config.tokens_per_page)
        self._ratio = kv_config.tokens_per_page // self._sub

        self._cg_images: dict[CGSlotKey, _PlanImage] = {}
        self._eager_images: dict[EagerSlotKey, _PlanImage] = {}
        self._stager = PinnedStager(torch.int32)
        # the (rows, max_seqlen_q, decode) each captured key was first planned with
        self._cg_kinds: dict[CGSlotKey, tuple] = {}
        self._current_plans: dict[str, _MLAPlan] = {}
        self._preplan_plans: dict[str, _MLAPlan] = {}
        self._preplanned = False

    @property
    def uses_kernel(self) -> bool:
        return True

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # plan copies into device buffers that a replay reads
        return True

    def plan(self, step: AttentionStep, ctx: StepContext):
        refuse_context_only(step, type(self).__name__)
        self.reset_default_cursors()
        lease = ctx.slot_lease
        assert not ctx.is_preplan or lease is not None, "preplan requires a cuda graph step"
        assert not (self._preplanned and ctx.is_preplan), "MLA preplan already pending"
        if self._preplanned:
            self._current_plans = self._preplan_plans
            self._preplan_plans = {}
            self._preplanned = False
            return
        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"AITER MLA expected plan result from {self._kv_cache_name}"
        page_size = self._kv_config.tokens_per_page
        plans = {}
        for label, kv_out in plan_outputs.items():
            rows = kernel_rows(kv_out.cpu_indptrs, page_size)
            if not step.causal and int(np.diff(rows.qo_indptr).max(initial=1)) > 1:
                # one query per row sees its whole row under the causal mask too
                raise ValueError(
                    "attention backend 'aiter_mla' is causal; a non-causal step with more than one "
                    "query per row has no kernel here"
                )
            if lease is not None:
                plans[label] = self._stage_captured(label, rows, lease, ctx.force_prefill)
            else:
                plans[label] = self._stage_eager(label, rows, ctx.slot)
        if ctx.is_preplan:
            self._preplan_plans = plans
            self._preplanned = True
        else:
            self._current_plans = plans

    def _stage_captured(self, label: str, rows: _Rows, lease: SlotLease, force_prefill: bool) -> _MLAPlan:
        num_rows = rows.qo_indptr.shape[0] - 1
        num_tokens = lease.bucket.num_tokens
        # A decode bucket holds the same few queries in every row (one, or an MTP block). A
        # packed bucket's rows vary, one of them can hold all of its tokens, and its rows hold
        # more than MAX_DECODE_QUERIES each on average. Decided by the bucket alone, so every
        # replay of it runs the kernel its capture recorded.
        decode = (not force_prefill and num_rows > 0 and num_tokens % num_rows == 0
                  and num_tokens // num_rows <= MAX_DECODE_QUERIES)
        max_q = num_tokens // num_rows if decode else num_tokens
        if decode:
            spans = np.diff(rows.qo_indptr)
            if spans.size == 0 or int(spans.min()) != max_q or int(spans.max()) != max_q:
                raise RuntimeError(
                    f"AITER MLA: decode bucket {lease.bucket} expects {max_q} queries per row "
                    f"across {num_rows} rows, got spans {spans.tolist()}"
                )
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        kind = (num_rows, max_q, decode)
        first = self._cg_kinds.setdefault(key, kind)
        if first != kind:
            raise RuntimeError(
                f"AITER MLA: bucket {lease.bucket} label {label!r} was captured as (rows, max_q, "
                f"decode) {first} and is now planned as {kind}; the graph would replay the wrong kernel"
            )
        width = (_row_pages(self._kv_config, num_tokens) * self._ratio) + _PAD_COLS
        image = self._cg_image(key, _image_numel(num_rows, width))
        staged = stage_plan(
            image, subpage_rows(rows, self._ratio), width, _PAD_COLS, max_q, self._kv_config.max_seq_len,
        )
        return _MLAPlan(staged, decode)

    def _stage_eager(self, label: str, rows: _Rows, slot: int) -> _MLAPlan:
        num_rows = rows.qo_indptr.shape[0] - 1
        sub = subpage_rows(rows, self._ratio)
        counts = np.diff(sub.kv_indptr)
        width = (int(counts.max()) if num_rows else 0) + _PAD_COLS
        image = self._eager_image(label, slot, _image_numel(num_rows, width))
        decode = uniform_rows(rows.qo_indptr) and int(np.diff(rows.qo_indptr)[0]) <= MAX_DECODE_QUERIES
        staged = stage_plan(
            image, sub, width, _PAD_COLS,
            int(np.diff(rows.qo_indptr).max()) if num_rows else 1,
            int(rows.kv_lens.max()) if num_rows else 1,
        )
        return _MLAPlan(staged, decode)

    def _eager_image(self, label: str, slot: int, numel: int) -> _PlanImage:
        key = EagerSlotKey(label=label, slot=slot)
        image = self._eager_images.get(key)
        if image is None or image.numel < numel:
            image = self._eager_images[key] = _PlanImage(max(numel, 4096), self._device, self._stager)
        return image

    def _cg_image(self, key: CGSlotKey, numel: int) -> _PlanImage:
        image = self._cg_images.get(key)
        if image is None:
            image = self._cg_images[key] = _PlanImage(numel, self._device, self._stager)
        elif image.numel != numel:
            raise RuntimeError(
                f"AITER MLA: bucket {key.bucket} label {key.label!r} now plans a different number "
                "of kernel rows than it was captured with"
            )
        return image

    def clear_preplan(self):
        self._preplanned = False
        self._preplan_plans = {}

    @torch.compiler.disable
    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        plan = self._current_plans.get(label)
        return None if plan is None else plan.staged.cu_seqlens_q

    @torch.compiler.disable
    def kv_len_buf(self, label: str = "main") -> torch.Tensor:
        """The rows' planned KV lengths (this step's tokens included), int32 on device."""
        return self._current_plans[label].staged.seqused_k

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None, v: torch.Tensor | None = None,
        layer_idx: int | None = None, q_pe: torch.Tensor | None = None,
        return_lse: bool = False,
    ):
        """``q`` is the absorbed ``q_nope`` (``[T, H, kv_lora_rank]``), ``q_pe`` the rope-part
        query (``[T, H, qk_rope_head_dim]``); out ``[T, H, kv_lora_rank]``."""
        del k, v, layer_idx
        if return_lse:
            raise NotImplementedError("attention backend 'aiter_mla' returns no log-sum-exp")
        if label is None:
            label = self._default_label
        assert q_pe is not None, "MLA needs the rope-part query"
        return self._attend(q, q_pe, label, kv_cache_layer)

    @torch.compiler.disable
    def _attend(self, q_nope, q_pe, label, kv_cache_layer):
        from aiter.ops.triton.attention.mla import mla_decode_fwd, mla_prefill_fwd

        plan, decode = self._current_plans[label]
        n = plan.num_tokens
        # a q shorter than the plan is read past its end, which shows up later as an async fault
        assert q_nope.shape[0] >= n, f"AITER MLA: q has {q_nope.shape[0]} tokens, the plan covers {n}"
        q = torch.cat((q_nope[:n].to(self._dtype), q_pe[:n].to(self._dtype)), dim=-1)
        # [pages, page_size, latent] -> [sub-pages, SUBPAGE, 1 kv head, latent]: a view
        kv = kv_cache_layer.view(-1, self._sub, 1, kv_cache_layer.shape[-1])
        out = torch.empty(q_nope.shape[0], q_nope.shape[1], self._rank, dtype=self._dtype, device=q.device)
        args = (plan.cu_seqlens_q, plan.seqused_k, plan.max_seqlen_k, plan.block_table, self._scale,
                self._rank, self._rope, True, None, None)
        if decode:
            # writes out[:n] whole: one segment stores straight into it, more reduce into it
            mla_decode_fwd(q, kv, out[:n], *args)
        else:
            mla_prefill_fwd(q, kv, out[:n], *args)
        return out if out.dtype == q_nope.dtype else out.to(q_nope.dtype)
