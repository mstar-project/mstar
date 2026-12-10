"""Paged attention with a low-rank per-query distance bias and per-query sinks (`AttnBackend.REL_BIAS`).

The paged kernels FlashInfer has take neither: a bias that each query gives per distance, as a
learned relative position does, nor a softmax sink each query gives itself. This backend runs
the Triton kernel in `rel_bias_kernels` over the same pages, causal or through a sliding
window, and over the pages of a pool group that keeps a window as over any other. A model asks
for it by declaring an `Attend` with ``position_bias`` or ``sinks``.

``plan`` stages each label's rows as a dense block table, the query offsets and each row's key
count, through one ``PinnedStager`` copy (`aiter.stage_plan`, whose layout this shares). Under a
window each row's table starts at the page of its first visible key (`window_rows`), so it is as
wide as the window and the step. A captured step stages into static buffers per (bucket, slot,
label), as wide as a row of the bucket can be, and every replay runs the tiling its capture
recorded.
"""

import logging

import numpy as np
import torch

from mstar.engine.resources.attn.aiter import (
    _image_numel,
    _PlanImage,
    _Rows,
    _Staged,
    kernel_rows,
    single_query_rows,
    stage_plan,
)
from mstar.engine.resources.attn.base import AttentionManager, EagerSlotKey
from mstar.engine.resources.attn.config import AttentionStep, refuse_context_only
from mstar.engine.resources.attn.rel_bias_kernels import decode_splits, rel_paged_attention, window_first_page
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.step import SlotLease, StepContext
from mstar.utils.h2d import PinnedStager

logger = logging.getLogger(__name__)


def window_rows(rows: _Rows, window: int, page: int) -> _Rows:
    """``rows`` with each row's pages from that of its first visible key under ``window``
    (`window_first_page`); the key counts stay the rows' own, which positions count from."""
    q_lens = np.diff(rows.qo_indptr)
    counts = np.diff(rows.kv_indptr)
    first = np.minimum(window_first_page(rows.kv_lens.astype(np.int64), q_lens, window, page), counts)
    kept = counts - first
    kv_indptr = np.zeros_like(rows.kv_indptr)
    np.cumsum(kept, out=kv_indptr[1:])
    starts = np.repeat(rows.kv_indptr[:-1] + first - kv_indptr[:-1], kept)
    kv_indices = rows.kv_indices[starts + np.arange(int(kv_indptr[-1]))]
    return rows._replace(kv_indptr=kv_indptr, kv_indices=kv_indices)


class RelBiasAttentionManager(AttentionManager):
    """See the module docstring. ``position_bias`` is the (rank, distances) of the bias each read
    passes, ``sinks`` whether it passes sinks; a read that passes something else is refused."""

    # it keeps nothing per request (the pages are the KV resource's)
    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
        *,
        position_bias: tuple[int, int] | None,
        sinks: bool,
        sliding_window: int | None = None,
        layers: tuple[int, ...] | None = None,
        sm_scale: float | None = None,
    ):
        self._kv_cache_name = kv_cache
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._scale = kv_config.head_dim ** -0.5 if sm_scale is None else sm_scale
        self._window = 0 if sliding_window is None else sliding_window
        self._position_bias = position_bias
        self._sinks = sinks
        # the group of the pool's layers it reads: the group of the layers it declares, else
        # the first, the layers no window is kept for (as `FlashInferManager` picks it)
        groups = kv_config.groups
        self._group_idx = next(g for g, group in enumerate(groups) if layers[0] in group.layers) if layers else 0

        self._cg_images: dict[CGSlotKey, _PlanImage] = {}
        self._eager_images: dict[EagerSlotKey, _PlanImage] = {}
        self._stager = PinnedStager(torch.int32)
        # whether each captured key planned (single_query_rows, split_k), which its replays must too
        self._cg_kinds: dict[CGSlotKey, tuple[bool, bool]] = {}
        self._current_plans: dict[str, tuple[_Staged, bool, bool]] = {}
        self._preplan_plans: dict[str, tuple[_Staged, bool, bool]] = {}
        self._preplanned = False

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # plan copies into device buffers that a replay reads
        return True

    @property
    def _page_size(self) -> int:
        # the pool, built, may have re-paged its groups (`PagedKVConfig.placed_groups`)
        return self._kv_config.groups[self._group_idx].page_size

    def _row_width(self, num_tokens: int) -> int:
        """Pages one row of a captured block table can name: a stream at its longest, or one row
        holding all of a packed bucket's tokens (`aiter._row_pages`, at this group's page). Under a
        window, the pages its first query's window and the bucket's tokens span, one more for where
        they start in a page."""
        page = self._page_size
        width = max(-(-self._kv_config.max_seq_len // page), -(-num_tokens // page))
        if self._window:
            width = min(width, -(-(self._window - 1 + num_tokens) // page) + 1)
        return width

    def plan(self, step: AttentionStep, ctx: StepContext):
        refuse_context_only(step, type(self).__name__)
        if not step.causal:
            raise ValueError("attention backend 'rel_bias' attends causally or through a window; the step is not "
                             "causal")
        self.reset_default_cursors()
        lease = ctx.slot_lease
        assert not ctx.is_preplan or lease is not None, (
            "preplan requires a captured step: eager buffers are per slot, like the captured ones"
        )
        assert not (self._preplanned and ctx.is_preplan), (
            "attention preplan is already pending; clear_preplan before planning a different step ahead"
        )
        if self._preplanned:
            self._current_plans = self._preplan_plans
            self._preplan_plans = {}
            self._preplanned = False
            return

        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"rel_bias attention expected a plan from {self._kv_cache_name}"
        if self._group_idx:
            plan_outputs = plan_outputs.groups[self._group_idx]
        page = self._page_size
        plans = {}
        for label, out in plan_outputs.items():
            rows = kernel_rows(out.cpu_indptrs, page)
            if self._window:
                rows = window_rows(rows, self._window, page)
            if lease is not None:
                plans[label] = self._stage_captured(label, rows, lease, ctx.force_prefill, step.verify)
            else:
                plans[label] = self._stage_eager(label, rows, ctx.slot, step.verify)
        if ctx.is_preplan:
            self._preplan_plans = plans
            self._preplanned = True
        else:
            self._current_plans = plans

    def _stage_captured(
        self, label: str, rows, lease: SlotLease, force_prefill: bool, verify: bool = False,
    ) -> tuple[_Staged, bool, bool]:
        num_rows = rows.qo_indptr.shape[0] - 1
        num_tokens = lease.bucket.num_tokens
        # a decode bucket has one token a row; a packed bucket's row can hold all of its tokens,
        # even when it has as many rows as tokens and replays mixed steps (`force_prefill`)
        single = num_rows == num_tokens and not force_prefill
        if single and not single_query_rows(rows.qo_indptr):
            raise RuntimeError(f"rel_bias attention: decode bucket {lease.bucket} planned a row with more than one "
                               "query token")
        split_k = single or verify
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        kind = (single, split_k)
        first = self._cg_kinds.setdefault(key, kind)
        if first != kind:
            raise RuntimeError(f"rel_bias attention: bucket {lease.bucket} label {label!r} was captured with "
                               f"(single_query_rows, split_k)={first} and is now planned with {kind}")
        width = self._row_width(num_tokens)
        numel = _image_numel(num_rows, width)
        image = self._cg_images.get(key)
        if image is None:
            image = self._cg_images[key] = _PlanImage(numel, self._device, self._stager)
        elif image.numel != numel:
            raise RuntimeError(f"rel_bias attention: bucket {lease.bucket} label {label!r} now plans a different "
                               "number of rows than it was captured with")
        return stage_plan(image, rows, width, 0, 1, 1), single, split_k

    def _stage_eager(self, label: str, rows, slot: int, verify: bool = False) -> tuple[_Staged, bool, bool]:
        num_rows = rows.qo_indptr.shape[0] - 1
        width = int(np.diff(rows.kv_indptr).max()) if num_rows else 1
        numel = _image_numel(num_rows, width)
        key = EagerSlotKey(label=label, slot=slot)
        image = self._eager_images.get(key)
        if image is None or image.numel < numel:
            image = self._eager_images[key] = _PlanImage(max(numel, 4096), self._device, self._stager)
        single = single_query_rows(rows.qo_indptr)
        return stage_plan(image, rows, width, 0, 1, 1), single, single or verify

    def clear_preplan(self):
        # rebind instead of clear, since a consumed preplan dict is the live one
        self._preplanned = False
        self._preplan_plans = {}

    @torch.compiler.disable
    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        plan = self._current_plans.get(label)
        return None if plan is None else plan[0].cu_seqlens_q

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        layer_idx: int | None = None,
        bias_query: torch.Tensor | None = None,
        bias_table: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # the layer already wrote this step's K/V to the pages (requires_kv_write)
        del k, v, layer_idx
        if label is None:
            label = self._default_label
        declared = self._position_bias
        if (bias_query is None or bias_table is None) != (declared is None):
            raise ValueError(f"attention {self._resource_key!r} declares position_bias={declared}, and the read "
                             f"passes bias_query {'none' if bias_query is None else 'given'} and bias_table "
                             f"{'none' if bias_table is None else 'given'}")
        if declared is not None and (bias_query.shape[-1], *bias_table.shape) != (declared[0], *declared):
            raise ValueError(f"attention {self._resource_key!r} declares position_bias={declared} (rank, distances), "
                             f"and the read passes bias_query {tuple(bias_query.shape)} and bias_table "
                             f"{tuple(bias_table.shape)}")
        if (sinks is None) == self._sinks:
            raise ValueError(f"attention {self._resource_key!r} declares sinks={self._sinks}, and the read "
                             f"{'passes none' if sinks is None else 'passes them'}")
        return self._attend(q, label, kv_cache_layer, bias_query, bias_table, sinks)

    @torch.compiler.disable
    def _attend(self, q, label, kv_cache_layer, bias_query, bias_table, sinks) -> torch.Tensor:
        plan, single, split_k = self._current_plans[label]
        assert q.shape[0] >= plan.num_tokens, (
            f"rel_bias attention: q has {q.shape[0]} tokens, the plan covers {plan.num_tokens}"
        )
        qk = q if q.dtype == self._dtype else q.to(self._dtype)
        splits = decode_splits(plan.block_table.shape[0], kv_cache_layer.shape[3], qk.device) if split_k else 1
        return rel_paged_attention(
            qk, kv_cache_layer[:, 0], kv_cache_layer[:, 1], plan.block_table, plan.cu_seqlens_q, plan.seqused_k,
            scale=self._scale, window=self._window, bias_query=bias_query, bias_table=bias_table, sinks=sinks,
            single_query_rows=single, splits=splits,
        ).to(q.dtype)
