"""Multi-head Latent Attention through FlashInfer's ``BatchMLAPagedAttentionWrapper``.

The cache (``KVLayout.MLA``) holds one ``[ckv | kpe]`` latent per token; the layer writes
it through the KV resource and attends with the *absorbed* query
(``q_nope @ W_UK`` -> ``kv_lora_rank`` wide, plus the un-rotated ``q_pe``). The kernel's
output is in the latent space (``[tokens, heads, kv_lora_rank]``); the layer applies
``W_UV``. One wrapper class serves prefill and decode (query lengths come from
``qo_indptr``), so the slot/label bookkeeping is the same as ``FlashInferManager``'s.
"""
from __future__ import annotations

import functools
import logging

import numpy as np
import torch

from mstar.engine.resources.attn.base import (
    AttentionManager,
    EagerSlotKey,
    captured_page_capacity,
)
from mstar.engine.resources.attn.config import AttentionStep
from mstar.engine.resources.attn.workspace import Workspace, Workspaces
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import KVConfig, KVLayout
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.step import SlotLease, StepContext

logger = logging.getLogger(__name__)


def flashinfer_mla_supports(kv_lora_rank: int, qk_rope_head_dim: int) -> bool:
    """FlashInfer's Hopper MLA kernel is specialised for the DeepSeek/Kimi latent shape
    (``ckv`` 512, ``kpe`` 0 or 64); other shapes are JIT-compiled but read out of bounds.
    Anything else runs the torch fallback (eager, not CUDA-graph safe): small test
    checkpoints, not production models."""
    if kv_lora_rank != 512:
        return False
    if qk_rope_head_dim == 64:
        return True
    # kpe 0 (a NoPE cache with no rope slot) plans from FlashInfer 0.6.18 on
    return qk_rope_head_dim == 0 and _flashinfer_at_least("0.6.18")


@functools.cache
def _flashinfer_at_least(version: str) -> bool:
    try:
        import flashinfer
        from packaging.version import Version
    except ImportError:
        return False
    return Version(flashinfer.__version__) >= Version(version)


class FlashInferMLAWrapper:
    """Thin wrapper over ``flashinfer.mla.BatchMLAPagedAttentionWrapper``.

    Args:
        workspace_buffer: FlashInfer float workspace.
        num_qo_heads: local query heads.
        kv_lora_rank / qk_rope_head_dim: latent split (``ckv`` / ``kpe`` widths).
        page_size, max_num_pages: cache geometry.
        batch_size: rows (requests) for CUDA-graph mode; fixed for the wrapper's life.
        sm_scale: softmax scale of the original ``qk_head_dim`` (e.g. ``192 ** -0.5``).
    """

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        page_size: int,
        sm_scale: float,
        batch_size: int | None = None,
        max_num_pages: int | None = None,
        page_list: torch.Tensor | None = None,
        device: torch.device = torch.device("cuda"),
        use_cuda_graph: bool = False,
        backend: str = "auto",
    ):
        self.device = device
        self.use_cuda_graph = use_cuda_graph
        self.batch_size = batch_size
        self.num_qo_heads = num_qo_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.page_size = page_size
        self.sm_scale = sm_scale
        self.dtype = None
        self.kv_dtype = None
        self._qo_indptr_buf: torch.Tensor | None = None
        self._kv_len_buf: torch.Tensor | None = None  # the rows' planned kv lengths, on device
        # a captured wrapper's query tokens and FlashInfer's grid for them, from its first plan,
        # the capture's (`_with_tail_row`, `_check_grid`)
        self._captured_tokens: int | None = None
        self._captured_grid: tuple[int, ...] | None = None
        on_gpu = torch.device(device).type == "cuda"
        self.fallback = not on_gpu or not flashinfer_mla_supports(kv_lora_rank, qk_rope_head_dim)
        if self.fallback:
            logger.warning(
                "MLA latent shape (%d, %d) is outside FlashInfer's kernel; using the torch fallback",
                kv_lora_rank, qk_rope_head_dim,
            )
            self._fb: tuple | None = None
            self.attn_wrapper = None
            return
        import flashinfer

        self._workspace = workspace_buffer
        if use_cuda_graph:
            assert batch_size is not None and max_num_pages is not None
            # FlashInfer plans the rows and a tail row after them (`_with_tail_row`); the views
            # here hold the rows'
            qo_indptr = torch.zeros(batch_size + 2, dtype=torch.int32, device=device)
            kv_len = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
            self._qo_indptr_buf = qo_indptr[: batch_size + 1]
            self._kv_len_buf = kv_len[:batch_size]
            self._kv_indptr_buf = torch.zeros(batch_size + 2, dtype=torch.int32, device=device)
            # every page a request can hold, plus the sink page each padding row repeats
            self._kv_indices_buf = torch.zeros(
                max_num_pages + batch_size, dtype=torch.int32, device=device,
            ) if page_list is None else page_list
            self.attn_wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self._workspace.tensor, use_cuda_graph=True,
                qo_indptr=qo_indptr, kv_indptr=self._kv_indptr_buf,
                kv_indices=self._kv_indices_buf, kv_len_arr=kv_len,
                backend=backend,
            )
        else:
            self.attn_wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self._workspace.tensor, backend=backend,
            )

    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        causal: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        kv_dtype: torch.dtype | None = None,
        **kwargs,
    ):
        """Inputs may be CPU tensors (the KV plan builds them on the host)."""
        num_pages = paged_kv_indptr[1:] - paged_kv_indptr[:-1]
        kv_len_arr = (num_pages - 1).clamp_min(0) * self.page_size + paged_kv_last_page_len
        kv_len_arr = torch.where(num_pages > 0, kv_len_arr, torch.zeros_like(kv_len_arr)).to(torch.int32)
        if not self.use_cuda_graph or self.fallback:
            # eager: keep the qo_indptr on device for select_last_hidden
            self._qo_indptr_buf = qo_indptr.to(self.device, dtype=torch.int32, non_blocking=True)
            self._kv_len_buf = kv_len_arr.to(self.device, dtype=torch.int32, non_blocking=True)
        elif not self.fallback:
            self._kv_len_buf[: kv_len_arr.numel()].copy_(kv_len_arr.to(torch.int32), non_blocking=True)
        self.dtype = dtype
        self.kv_dtype = kv_dtype or dtype
        if self.fallback:
            self._fb = (
                qo_indptr.tolist(), paged_kv_indptr.tolist(), paged_kv_indices.to(self.device, dtype=torch.long),
                kv_len_arr.tolist(), bool(causal),
            )
            return
        qo_indptr, paged_kv_indptr = qo_indptr.to(torch.int32), paged_kv_indptr.to(torch.int32)
        if self.use_cuda_graph:
            qo_indptr, paged_kv_indptr, kv_len_arr = self._with_tail_row(qo_indptr, paged_kv_indptr, kv_len_arr)
        self._workspace.plan(
            self.attn_wrapper.plan,
            qo_indptr=qo_indptr,
            kv_indptr=paged_kv_indptr,
            kv_indices=paged_kv_indices.to(torch.int32),
            kv_len_arr=kv_len_arr,
            num_heads=self.num_qo_heads,
            head_dim_ckv=self.kv_lora_rank,
            head_dim_kpe=self.qk_rope_head_dim,
            page_size=self.page_size,
            causal=causal,
            sm_scale=self.sm_scale,
            q_data_type=dtype,
            kv_data_type=kv_dtype or dtype,
        )
        if self.use_cuda_graph:
            self._check_grid()
        self.dtype = dtype
        self.kv_dtype = kv_dtype or dtype

    def _with_tail_row(
        self, qo_indptr: torch.Tensor, kv_indptr: torch.Tensor, kv_len_arr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A captured wrapper's plan: the rows, then a tail row of the queries past theirs up to
        the capture's, over no keys.

        FlashInfer's MLA planner picks the kernel's grid from the queries a row averages: pairs
        of CTAs past 64 (tokens x heads), single CTAs up to it. A replay launches the grid its
        graph was captured on, and work laid out for the other grid leaves rows unwritten (at 8
        heads a rank, 128 tokens or fewer in a 16-row bucket captured on 256). Planned on the
        capture's tokens and rows, each plan gets the capture's grid.
        """
        tokens = int(qo_indptr[-1])
        if self._captured_tokens is None:
            self._captured_tokens = tokens
        elif tokens > self._captured_tokens:
            raise ValueError(f"a plan of {tokens} query tokens on a wrapper captured on {self._captured_tokens}")
        return (
            torch.cat([qo_indptr, qo_indptr.new_tensor([self._captured_tokens])]),
            torch.cat([kv_indptr, kv_indptr[-1:]]),
            torch.cat([kv_len_arr, kv_len_arr.new_zeros(1)]),
        )

    def _check_grid(self) -> None:
        """Refuse a plan whose grid isn't the capture's, which a replay would launch over it.
        FlashInfer's FA planners (fa2, fa3) report the grid first in their plan info."""
        if self.attn_wrapper._backend not in ("fa2", "fa3"):
            return
        grid = tuple(self.attn_wrapper._plan_info[:2])
        if self._captured_grid is None:
            self._captured_grid = grid
        elif grid != self._captured_grid:
            raise RuntimeError(
                f"FlashInfer planned an MLA grid of {grid} blocks on a wrapper captured on "
                f"{self._captured_grid}; a replay would run the captured grid over this plan"
            )

    @torch.compiler.disable
    def run(self, q_nope: torch.Tensor, q_pe: torch.Tensor, kv_cache_layer: torch.Tensor, return_lse: bool = False):
        """``q_nope [T, H, kv_lora_rank]`` (absorbed), ``q_pe [T, H, qk_rope_head_dim]``,
        ``kv_cache_layer [pages, page_size, latent]`` -> ``[T, H, kv_lora_rank]`` (and, with
        ``return_lse``, the natural log-sum-exp of the scores ``[T, H]`` fp32)."""
        ckv = kv_cache_layer[..., : self.kv_lora_rank]
        kpe = kv_cache_layer[..., self.kv_lora_rank :]
        if self.fallback:
            return self._run_fallback(q_nope, q_pe, kv_cache_layer, return_lse)
        # the plan's tail row reads and writes query rows up to the capture's tokens
        assert not self.use_cuda_graph or q_nope.shape[0] >= self._captured_tokens, (
            f"{q_nope.shape[0]} query rows on a plan of {self._captured_tokens}")
        return self.attn_wrapper.run(q_nope.to(self.dtype), q_pe.to(self.dtype), ckv, kpe,
                                     return_lse=return_lse, return_lse_base_on_e=return_lse)

    def _run_fallback(self, q_nope: torch.Tensor, q_pe: torch.Tensor, kv_cache_layer: torch.Tensor,
                      return_lse: bool = False):
        """Per-request gather of the paged latents and a dense fp32 softmax attention:
        the reference semantics of the kernel, for latent shapes it does not support."""
        assert self._fb is not None, "plan() before run()"
        qo, kv_indptr, kv_indices, kv_len, causal = self._fb
        out = torch.empty(q_nope.shape[0], q_nope.shape[1], self.kv_lora_rank, dtype=q_nope.dtype, device=q_nope.device)
        lse = torch.full(q_nope.shape[:2], float("-inf"), dtype=torch.float32, device=q_nope.device)
        for i in range(len(qo) - 1):
            n = qo[i + 1] - qo[i]
            m = kv_len[i]
            if n == 0:
                continue
            if m == 0:
                out[qo[i]:qo[i + 1]] = 0
                continue
            pages = kv_indices[kv_indptr[i]:kv_indptr[i + 1]]
            kv = kv_cache_layer.index_select(0, pages).reshape(-1, kv_cache_layer.shape[-1])[:m].float()
            ckv, kpe = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            qn = q_nope[qo[i]:qo[i + 1]].float()
            qp = q_pe[qo[i]:qo[i + 1]].float()
            scores = (torch.einsum("qhl,kl->hqk", qn, ckv) + torch.einsum("qhr,kr->hqk", qp, kpe)) * self.sm_scale
            if causal:
                allowed = torch.arange(m, device=kv.device)[None, :] <= (
                    torch.arange(n, device=kv.device)[:, None] + (m - n)
                )
                scores = scores.masked_fill(~allowed[None], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[qo[i]:qo[i + 1]] = torch.einsum("hqk,kl->qhl", probs, ckv).to(out.dtype)
            lse[qo[i]:qo[i + 1]] = torch.logsumexp(scores, dim=-1).transpose(0, 1)
        return (out, lse) if return_lse else out


class FlashInferMLAManager(AttentionManager):
    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: KVConfig,
        backend: str = "auto",
        sm_scale: float | None = None,
    ):
        assert kv_config.layout == KVLayout.MLA, (
            f"FlashInferMLAManager needs a KVLayout.MLA cache; {kv_cache!r} is {kv_config.layout}"
        )
        if not kv_config.qo_heads_given:
            # it defaulted to the one latent KV head, and the kernel planned a single head
            raise ValueError(f"MLA attention over {kv_cache!r} needs the cache's num_qo_heads, "
                             "the model's query heads")
        self._kv_cache_name = kv_cache
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._current_plan_states: dict[str, FlashInferMLAWrapper] = {}
        self._eager_plan_states: dict[EagerSlotKey, FlashInferMLAWrapper] = {}
        self._cg_plan_states: dict[CGSlotKey, FlashInferMLAWrapper] = {}
        self._preplan_states: dict[str, FlashInferMLAWrapper] = {}
        self._preplanned = False
        if sm_scale is None:
            raise ValueError(
                "AttentionConfig.sm_scale must be set for MLA: the kernel scores the absorbed "
                "latent, so it needs the original qk head dim's scale"
            )
        self._wrapper_kwargs = dict(
            num_qo_heads=kv_config.num_qo_heads,
            kv_lora_rank=kv_config.kv_lora_rank,
            qk_rope_head_dim=kv_config.qk_rope_head_dim,
            page_size=kv_config.tokens_per_page,
            max_num_pages=kv_config.max_num_pages,
            sm_scale=sm_scale,
            device=device,
            backend=backend,
        )
        self._workspaces = Workspaces(device, owner=kv_cache)

    @property
    def uses_kernel(self) -> bool:
        """False when the torch fallback serves the plans, which cannot be captured."""
        return torch.device(self._device).type == "cuda" and flashinfer_mla_supports(
            self._kv_config.kv_lora_rank, self._kv_config.qk_rope_head_dim)

    def can_capture(self) -> bool:
        return self.uses_kernel

    def _cg_wrapper(self, lease: SlotLease, label: str, num_rows: int):
        if not self.uses_kernel:
            # the fallback reads its plan from host lists, so a replay would
            # attend the capture's pages
            raise RuntimeError(
                "MLA torch fallback cannot run under a CUDA graph; declare no "
                "capture configs when uses_kernel is False"
            )
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        wrapper = self._cg_plan_states.get(key)
        if wrapper is None:
            capacity = functools.partial(captured_page_capacity, num_rows, lease.bucket.num_tokens, self._kv_config)
            kwargs = {**self._wrapper_kwargs, "max_num_pages": capacity()}
            wrapper = FlashInferMLAWrapper(
                workspace_buffer=self._workspaces.graph,
                page_list=self._workspaces.page_list((label, lease.slot), num_rows, capacity),
                batch_size=num_rows, use_cuda_graph=True, **kwargs,
            )
            self._cg_plan_states[key] = wrapper
        return wrapper

    def _eager_wrapper(self, label: str, slot: int):
        """The persistent eager wrapper for one (label, slot): its plan stages into a
        pinned buffer the wrapper holds, so one per slot keeps plan(N+1) off step N's
        queued copy."""
        key = EagerSlotKey(label=label, slot=slot)
        wrapper = self._eager_plan_states.get(key)
        if wrapper is None:
            wrapper = FlashInferMLAWrapper(workspace_buffer=self._workspaces.eager, **self._wrapper_kwargs)
            self._eager_plan_states[key] = wrapper
        return wrapper

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # FlashInfer's MLA plan stages into pinned buffers per wrapper and copies
        # them to the device without blocking
        return True

    def plan(self, step: AttentionStep, ctx: StepContext):
        self.reset_default_cursors()
        lease = ctx.slot_lease
        assert not ctx.is_preplan or lease is not None, "preplan requires a cuda graph step"
        assert not (self._preplanned and ctx.is_preplan), "MLA preplan already pending"
        if self._preplanned:
            self._current_plan_states = self._preplan_states
            self._preplan_states = {}
            self._preplanned = False
            return
        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"expected plan result from {self._kv_cache_name}"
        plan_states = self._preplan_states if ctx.is_preplan else self._current_plan_states
        plan_states.clear()
        for label, kv_out in plan_outputs.items():
            indptrs = kv_out.cpu_indptrs
            if step.context_only:
                # the rows' query counts come from this step's own segments, the kv from the
                # stored context (the cache's segments describe what the step appends)
                spans = [int(seg.span) for seg in (step.segments or ()) if seg.label == label]
                indptrs = indptrs.context_only(
                    self._kv_config.tokens_per_page, torch.from_numpy(np.cumsum([0, *spans], dtype=np.int32)),
                )
            if lease is not None:
                wrapper = self._cg_wrapper(lease, label, indptrs.qo_indptr.shape[0] - 1)
            else:
                wrapper = self._eager_wrapper(label, ctx.slot)
            wrapper.plan(causal=step.causal, dtype=self._dtype, **indptrs.to_kwargs_dict())
            plan_states[label] = wrapper
        self._preplanned = ctx.is_preplan

    def clear_preplan(self):
        self._preplanned = False
        self._preplan_states = {}

    @torch.compiler.disable
    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        wrapper = self._current_plan_states.get(label)
        return None if wrapper is None else wrapper._qo_indptr_buf

    @torch.compiler.disable
    def kv_len_buf(self, label: str = "main") -> torch.Tensor:
        """The rows' planned kv lengths, int32 on device (static under a lease): for a
        ``context_only`` plan the length of each row's stored context, which is where the row's
        queries (and the entries the step appends) start."""
        return self._current_plan_states[label]._kv_len_buf

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None, v: torch.Tensor | None = None,
        layer_idx: int | None = None, q_pe: torch.Tensor | None = None,
        return_lse: bool = False,
    ):
        """``q`` is the absorbed ``q_nope`` (``[T, H, kv_lora_rank]``); ``q_pe`` the
        rope-part query (``[T, H, qk_rope_head_dim]``). With ``return_lse`` also the natural
        log-sum-exp of the scores ``[T, H]`` fp32, for merging with another key segment."""
        del k, v, layer_idx
        if label is None:
            label = self._default_label
        assert q_pe is not None, "MLA needs the rope-part query"
        return self._attend(q, q_pe, label, kv_cache_layer, return_lse)

    @torch.compiler.disable
    def _attend(self, q_nope, q_pe, label, kv_cache_layer, return_lse=False):
        out = self._current_plan_states[label].run(q_nope, q_pe, kv_cache_layer, return_lse=return_lse)
        o, lse = out if return_lse else (out, None)
        if o.dtype != q_nope.dtype:
            o = o.to(q_nope.dtype)
        return (o, lse) if return_lse else o
