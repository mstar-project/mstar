"""FlashInfer utility wrappers for batched paged attention.

Provides:
- FlashInferPrefillWrapper: batched prefill with paged KV cache, optional CUDA graph mode
- FlashInferDecodeWrapper: batched decode with paged KV cache, optional CUDA graph mode

CUDA graph mode requires:
- Static buffer pointers passed at construction (qo_indptr_buf, paged_kv_indptr_buf, etc.)
- plan() updates values via .copy_() without reallocating
- The same wrapper object must be used during both capture and replay

Adapted from VoxServe's flashinfer_utils.py for our KV cache layout:
  [num_layers, max_pages, 2, page_size, num_kv_heads, head_dim]
(VoxServe uses [n_pages, 2, page_size, n_heads, head_dim] without layer dim.)
"""

import functools
import logging
import math
import sys
from abc import ABC, abstractmethod

import numpy as np
import torch
import triton
import triton.language as tl

from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.kv.cache import kv_planes
from mstar.engine.resources.kv.config import KVLayout
from mstar.engine.resources.kv.resident import gather_rows
from mstar.platforms import current_platform

logger = logging.getLogger(__name__)

# A captured wrapper's later plans call FlashInfer's planner module directly
# (``_plan_direct``): most of FlashInfer's ``plan()`` is Python that gives the
# same answer every step of a captured bucket. vLLM and SGLang do the same
# (vLLM's fast_plan_decode over FlashInfer's fast_decode_plan, SGLang's
# fast_prefill_plan) with FlashInfer pinned to one version, because the
# direct call restates FlashInfer's planner arguments and per-plan state.
# So it runs only on the versions here, which test_flashinfer_direct_plan.py
# and test_attn_mixed_split.py have compared with ``plan()`` on a GPU. Other
# versions use ``plan()``, except captured cuDNN and TRT-LLM Gen prefill,
# which require the pinned version for stable block tables.
DIRECT_PLAN_FLASHINFER_VERSIONS = frozenset({"0.7.6.post1"})


def _direct_plan_supported(wrapper) -> bool:
    """Whether FlashInfer ``wrapper`` comes from a version the direct planner calls were
    checked against. It asks the package the wrapper's class is defined in, not the
    ``flashinfer`` the process imported first, so a stand-in's wrapper (CPU tests) and a real
    one in the same process each get their own answer."""
    package = sys.modules.get(type(wrapper).__module__.partition(".")[0])
    if getattr(package, "__name__", None) != "flashinfer":
        return False  # a stand-in's wrapper
    version = getattr(package, "__version__", None)
    if version in DIRECT_PLAN_FLASHINFER_VERSIONS:
        return True
    _warn_unchecked(version)
    return False


@functools.cache  # once per version
def _warn_unchecked(version: str | None) -> None:
    checked = ", ".join(sorted(DIRECT_PLAN_FLASHINFER_VERSIONS))
    logger.warning(
        "FlashInfer %s is not a version the attention wrappers' direct planner calls were "
        "checked against (%s). Direct planning is disabled. Captured cuDNN and TRT-LLM Gen "
        "prefill require the pinned version (pip install flashinfer-python==%s).",
        version, checked, max(
            DIRECT_PLAN_FLASHINFER_VERSIONS,
            key=lambda v: tuple(int(p) for p in v.split(".") if p.isdigit()),
        ),
    )


# The head dims FlashInfer instantiates its paged prefill/decode kernels (and
# the split-KV merge, DISPATCH_HEAD_DIM) for. Other sizes raise inside
# FlashInfer (32, 48), crash with an illegal memory access (80, 96, 112) or --
# worst -- run and return wrong values: head_dim 72 gives max |diff| 2.25
# against a torch reference where 128 gives 0.004 (FlashInfer 0.6.18, H100,
# 2026-09-20; 192 computes exactly but has no merge kernel). Refuse them up front.
FLASHINFER_HEAD_DIMS = frozenset({64, 128, 256})


def check_flashinfer_head_dim(head_dim: int, device: torch.device | None = None) -> None:
    """Raise unless FlashInfer's paged attention computes ``head_dim`` exactly.
    Only CUDA runs FlashInfer, so a non-CUDA ``device`` (CPU tests driving the
    wrappers with a stand-in module and toy head dims) is not checked."""
    if device is not None and device.type != "cuda":
        return
    if head_dim not in FLASHINFER_HEAD_DIMS:
        raise ValueError(
            f"FlashInfer paged attention: head_dim {head_dim} is not one of "
            f"{sorted(FLASHINFER_HEAD_DIMS)}. FlashInfer builds its paged prefill/decode and "
            "split-KV merge kernels for these sizes only; other head dims fail inside FlashInfer "
            "or run and return wrong values (72 does). Zero-pad the model's q/k/v to the next "
            "supported size (exact: the padded dims add nothing to the scores, the padded output "
            "dims are zeros to drop) and declare that size as the KV cache's head_dim."
        )


def _prefill_plan_is_direct(w) -> bool:
    """Whether FlashInfer prefill wrapper ``w``'s plan resolved to the one
    path ``_plan_direct`` reproduces, on a checked FlashInfer version: fa2 or
    fa3 under a graph, no custom mask, prefix items, window, soft cap or
    position encoding, a 16-bit KV."""
    return (
        _direct_plan_supported(w)
        and w._backend in ("fa2", "fa3") and w.is_cuda_graph_enabled and w._jit_module is None
        and w._cached_module is not None and w._custom_mask_buf is None
        and w._prefix_len_ptr is None and w._window_left == -1
        and w._logits_soft_cap == 0.0 and w._pos_encoding_mode == "NONE"
        and w._cached_kv_data_type in (torch.bfloat16, torch.float16)
        and w._max_total_num_rows is not None
    )


# The two FlashInfer decode planners ``_plan_direct`` reproduces: the batch
# prefill module's (tensor-core decode) and the batch decode module's (CUDA-core
# decode, which an MHA model such as Whisper takes: the tensor-core kernel pads
# one query head per KV head to a tile).
_TENSOR_CORE_DECODE, _CUDA_CORE_DECODE = "tensor_cores", "cuda_cores"


def _decode_direct_variant(w) -> str | None:
    """Which planner FlashInfer decode wrapper ``w``'s plan resolved to, when
    ``_plan_direct`` reproduces it on a checked FlashInfer version: fa2
    tensor-core or generic CUDA-core decode, under a graph, one query token per
    row, no window, no soft cap. None otherwise. CUDA-core decode takes the
    generic module under "auto" (unless it resolved to cuDNN) and "fa2" alike."""
    if not (
        _direct_plan_supported(w) and w.is_cuda_graph_enabled
        and not getattr(w, "_uses_cudnn", False) and w._jit_module is None
        and getattr(w, "_q_len_per_req", 1) in (None, 1) and w._window_left == -1
    ):
        return None
    if w.use_tensor_cores:
        return _TENSOR_CORE_DECODE if w._backend == "fa2" else None
    if w._backend in ("auto", "fa2") and not w._logits_soft_cap:
        return _CUDA_CORE_DECODE
    return None


class PagedKernel(ABC):
    """A paged attention kernel as attention over a context-parallel pool plans and runs it
    (``PlacedAttention.paged_kernel``): over this rank's slots of the pool, or over pages of one
    slot (``context_parallel.OneSlotPages``)."""

    # the plan's query layout on the device, where a kernel keeps one (``select_last_hidden``)
    _qo_indptr_buf: torch.Tensor | None = None

    @abstractmethod
    def plan(
        self, *, paged_kv_indptr: torch.Tensor, paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor, dtype: torch.dtype, **indptrs,
    ) -> None:
        """Plans the rows a ``PagedIndptrs`` lays out (``to_kwargs_dict``: ``qo_indptr`` and
        ``kv_lens`` too, which a decode kernel, one query a row, takes and ignores) and
        ``causal``."""

    @abstractmethod
    def run(
        self, q: torch.Tensor, kv_cache_layer: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        return_lse: bool = False,
    ):
        """The planned attention of ``q`` ``[N, H, D]`` over the paged layer ``kv_cache_layer``, one
        tensor or its ``(k, v)``. Returns ``out``, and with ``return_lse`` also the natural-log lse
        ``[N, H]`` fp32."""


class _CapturedPagedPlan:
    """TRT and cuDNN bake length bounds and the block table address into a graph.

    Plan for the bucket's largest row even if the capture itself has no prefix.
    Each replay reads current lengths and page IDs from the same device buffers.
    """

    def __init__(self, wrapper, batch_size: int, width: int, device: torch.device, max_tokens: int):
        # The table builder and TRT's counter buffer are private to the checked FlashInfer versions.
        if not _direct_plan_supported(wrapper):
            raise ValueError("captured cuDNN and trtllm-gen prefill require M*'s pinned FlashInfer")
        from flashinfer.prefill import _build_block_tables_from_paged_kv_indices

        self._fill = _build_block_tables_from_paged_kv_indices
        self.wrapper = wrapper
        self.max_tokens = max_tokens
        self.table = torch.empty((batch_size, width), dtype=torch.int32, device=device)
        self._counter = None

    def __call__(self, *, paged_kv_indptr, paged_kv_indices, page_size, **kwargs):
        rows, width = self.table.shape
        if paged_kv_indptr.device.type != "cpu" or len(paged_kv_indptr) != rows + 1:
            raise ValueError(f"captured prefill needs host page offsets for {rows} rows")
        if np.diff(paged_kv_indptr.numpy()).max() > width:
            raise ValueError(f"captured prefill allows at most {width} KV pages per row")
        self._fill(paged_kv_indptr, paged_kv_indices, rows, self.table.device, out=self.table)
        self.wrapper.plan(
            paged_kv_indptr=paged_kv_indptr, paged_kv_indices=paged_kv_indices, page_size=page_size,
            block_tables=self.table, max_token_per_sequence=self.max_tokens, max_sequence_kv=width * page_size,
            **kwargs,
        )
        if self.wrapper._backend == "trtllm-gen":
            # FlashInfer allocates fresh launch counters per plan. Keep the graph's
            # allocation alive and reuse it, as the kernel resets it on each run.
            if self._counter is None:
                self._counter = self.wrapper._trtllm_gen_multi_ctas_kv_counter_buffer
            else:
                self.wrapper._trtllm_gen_multi_ctas_kv_counter_buffer = self._counter


class FlashInferPrefillWrapper(PagedKernel):
    """Batched prefill attention with paged KV cache.

    Wraps flashinfer.BatchPrefillWithPagedKVCacheWrapper with optional
    CUDA graph mode using static buffers. KV writes are the KVManager's job.

    Args:
        workspace_buffer: the `Workspace` it plans through, which grows to what a plan asks for
        num_qo_heads: number of query/output heads
        num_kv_heads: number of key/value heads
        head_dim: dimension per head
        page_size: KV cache page size
        batch_size: required for CUDA graph mode (max requests in batch)
        max_total_tokens: required for CUDA graph mode (max total new tokens across batch)
        max_num_pages: required for CUDA graph mode (max pages across all requests)
        device: torch device
        accelerator_graph: if True, pre-allocate static buffers for graph capture
    """

    # planned on the host: a resident step fills nothing of it in its graph
    plans_in_graph = False
    supports_gather_resident = False
    # a replay's lengths are fixed by the host plan
    supports_repeats = False

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int | None = None,
        max_total_tokens: int | None = None,
        max_num_pages: int | None = None,
        device: torch.device = torch.device("cuda"),
        accelerator_graph: bool = False,
        enable_nvtx: bool = False,
        backend: str = "auto",
        sm_scale: float | None = None,
        max_pages_per_row: int | None = None,
    ):
        check_flashinfer_head_dim(head_dim, device)
        self.device = device
        self.accelerator_graph = accelerator_graph
        self.enable_nvtx = enable_nvtx
        self.batch_size = batch_size
        self.max_total_tokens = max_total_tokens
        self.sm_scale = sm_scale
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = None
        self._workspace = workspace_buffer

        import flashinfer

        self._qo_indptr_buf = None
        if self.accelerator_graph:
            assert batch_size is not None, "batch_size required for accelerator graph mode"
            assert max_total_tokens is not None, "max_total_tokens required for accelerator graph mode"
            assert max_num_pages is not None, "max_num_pages required for accelerator graph mode"

            # Pre-allocate static index buffers
            self._qo_indptr_buf = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=device
            )
            self._paged_kv_indptr_buf = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=device
            )
            self._paged_kv_indices_buf = torch.zeros(
                max_num_pages + batch_size, dtype=torch.int32, device=device
            )
            self._paged_kv_last_page_len_buf = torch.ones(
                batch_size, dtype=torch.int32, device=device
            )

            self.attn_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._workspace.tensor,
                "NHD",
                use_cuda_graph=True,
                qo_indptr_buf=self._qo_indptr_buf,
                paged_kv_indptr_buf=self._paged_kv_indptr_buf,
                paged_kv_indices_buf=self._paged_kv_indices_buf,
                paged_kv_last_page_len_buf=self._paged_kv_last_page_len_buf,
                backend=backend,
            )

            # Static buffers for vectorized KV cache writes
            self.token_to_page = torch.zeros(
                max_total_tokens, dtype=torch.long, device=device
            )
            self.token_to_cache = torch.zeros(
                max_total_tokens, dtype=torch.long, device=device
            )
        else:
            self.attn_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._workspace.tensor, "NHD", backend=backend
            )
            self.token_to_page = None
            self.token_to_cache = None

        self._captured_plan = None
        if accelerator_graph and backend in ("trtllm-gen", "cudnn"):
            # A capture's own padding can span more pages than a live row.
            width = max(max_pages_per_row or max_num_pages, -(-max_total_tokens // page_size))
            self._captured_plan = _CapturedPagedPlan(self.attn_wrapper, batch_size, width, device, max_total_tokens)
        self._total_tokens = 0
        # page-locked staging for an inline plan's host arrays (`_stage_pinned`)
        self._pinned: dict[str, torch.Tensor] = {}
        self._pinned_done = None
        # set by the first staged plan when ``_plan_direct`` may take the later
        # ones, for the (dtype, causal) it was built for
        self._planner_args: list | None = None
        self._planner_key = None

    def _stage_pinned(self, qo_indptr, kv_indptr, last_page_len, kv_lens, indices):
        """Copy the plan's host arrays into this wrapper's page-locked buffers,
        once the previous plan's copies out of them have landed."""
        if self._pinned_done is None:
            self._pinned_done = torch.cuda.Event()
        else:
            # a plan or more back on this wrapper's slot: long since done
            self._pinned_done.synchronize()
        if kv_lens is None:
            # FlashInfer's `get_seq_lens`, here so it is staged with the rest
            kv_lens = (kv_indptr[1:] - kv_indptr[:-1] - 1).clamp_min(0) * self.page_size \
                + last_page_len
        out = []
        for name, t in (
            ("qo", qo_indptr), ("kv", kv_indptr), ("last", last_page_len),
            ("lens", kv_lens), ("indices", indices),
        ):
            n = t.shape[0]
            buf = self._pinned.get(name)
            if buf is None or buf.shape[0] < n:
                buf = self._pinned[name] = torch.empty(
                    max(n, 2 * (buf.shape[0] if buf is not None else 0), 256),
                    dtype=torch.int32, pin_memory=True,
                )
            view = buf[:n]
            view.copy_(t)
            out.append(view)
        qo, kv, last, lens, idx = out
        # keep the fast row iteration FlashInfer's `max(seq_lens)` relies on
        from mstar.engine.resources.kv.plan import HostLens
        return qo, kv, last, lens.as_subclass(HostLens), idx.shape[0]

    @torch.compiler.disable
    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        causal: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs
    ):
        """Plan attention and compute KV write indices.

        ``window_left`` is the number of preceding positions each query sees;
        -1 is unbounded.

        In CUDA graph mode, updates static buffers via .copy_() so that
        the same GPU addresses are used during graph replay.

        Inputs may be on CPU — that's preferred because FlashInfer's
        ``BatchPrefillWithPagedKVCacheWrapper.plan`` does ``indptr.to("cpu")``
        / ``last_page_len.to("cpu")`` internally; passing GPU tensors there
        triggers a synchronous default-stream sync that drains the
        speculatively-queued next decode step. We let the inner plan
        consume them as CPU and async-H2D copy to the device for our own
        per-token bookkeeping below.
        """
        if self.accelerator_graph and paged_kv_indices.device.type != "cuda":
            # planned inline behind the step in flight, which a pageable copy
            # would wait for: stage page-locked, copy the indices in ourselves
            qo_indptr, paged_kv_indptr, paged_kv_last_page_len, kv_lens, n = (
                self._stage_pinned(
                    qo_indptr, paged_kv_indptr, paged_kv_last_page_len,
                    kv_lens, paged_kv_indices,
                )
            )
            try:
                self._plan_staged(
                    qo_indptr, paged_kv_indptr, self._pinned["indices"][:n],
                    paged_kv_last_page_len, kv_lens, causal, dtype, window_left,
                )
            finally:
                # also on a raise: copies already issued still read the pinned buffers
                self._pinned_done.record()
            self._pin_row_count()
            return
        self.dtype = dtype
        self._workspace.plan(
            self._captured_plan or self.attn_wrapper.plan,
            qo_indptr=qo_indptr,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=paged_kv_last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=self.page_size,
            causal=causal,
            q_data_type=dtype,
            sm_scale=self.sm_scale,
            # host lengths, so plan neither rebuilds them nor copies pageable ones
            seq_lens=kv_lens,
            window_left=window_left,
        )
        self._pin_row_count()

        # Allow the qo_indptr to be accessible by BatchedCacheManager.get_qo_indptr_buf,
        # even if we're not in a cuda graph
        if not self.accelerator_graph:
            # TODO: take the cuda version as a kwarg
            if qo_indptr.device.type != "cuda":
                qo_indptr = qo_indptr.to(self.device, non_blocking=True)
            self._qo_indptr_buf = qo_indptr

    def _pin_row_count(self) -> None:
        # AMD's FlashInfer keeps a captured wrapper's row count as a view of the
        # qo_indptr its first plan was given, and the staging buffer is rewritten
        # every plan. Later plans would then be partitioned for their own row
        # count, not the captured one.
        rows = getattr(self.attn_wrapper, "_max_total_num_rows", None)
        if isinstance(rows, torch.Tensor):
            self.attn_wrapper._max_total_num_rows = int(rows)

    def _plan_staged(
        self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
        kv_lens, causal: bool, dtype: torch.dtype, window_left: int = -1,
    ) -> None:
        """Plan a captured wrapper from page-locked int32 host arrays, which
        the caller keeps unchanged until this plan's copies have landed."""
        n = paged_kv_indices.shape[0]
        self.dtype = dtype
        key = (dtype, causal, window_left)
        if self._planner_key == key:
            self._plan_direct(
                qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, kv_lens,
            )
            return
        self._paged_kv_indices_buf[:n].copy_(paged_kv_indices, non_blocking=True)
        self._workspace.plan(
            self._captured_plan or self.attn_wrapper.plan,
            qo_indptr=qo_indptr,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=self._paged_kv_indices_buf[:n],
            paged_kv_last_page_len=paged_kv_last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=self.page_size,
            causal=causal,
            q_data_type=dtype,
            sm_scale=self.sm_scale,
            seq_lens=kv_lens,
            window_left=window_left,
        )
        self._planner_args = self._direct_planner_args(causal)
        self._planner_key = None if self._planner_args is None else key

    def _direct_planner_args(self, causal: bool) -> list | None:
        """FlashInfer's planner arguments for this wrapper, fixed but for the
        host indptrs and lengths, when its plan resolved to the one path
        ``_plan_direct`` reproduces (``_prefill_plan_is_direct``); else None.
        Restating them is what vLLM and SGLang do too, on a pinned FlashInfer
        (see ``DIRECT_PLAN_FLASHINFER_VERSIONS``)."""
        w = self.attn_wrapper
        if not _prefill_plan_is_direct(w):
            return None
        args = [
            w._float_workspace_buffer, w._int_workspace_buffer,
            None,  # the page-locked staging buffer, one of two in turn (``_plan_direct``)
            None, None, None,
            w._max_total_num_rows, w._fixed_batch_size,
            self.num_qo_heads, self.num_kv_heads, self.page_size, True,
            self.head_dim, self.head_dim,
            causal,
            -1,  # window_left
        ]
        if w._backend == "fa2":
            args += [
                -1,  # fixed_split_size
                False,  # disable_split_kv (FlashInfer sets it for an NVFP4 KV only)
                0,  # num_colocated_ctas
                0,  # uniform_q_len
                False,  # fixed_uniform_q_len
            ]
        return args

    def _plan_direct(self, qo_indptr, kv_indptr, indices, last_page_len, kv_lens) -> None:
        """What FlashInfer's ``plan`` does per step on the path
        ``_direct_planner_args`` checked: its checks, the four index copies
        into the captured buffers, the per-step lengths it keeps, then its
        planner, staged through the page-locked buffer whose last upload has
        landed. Not its ``_kv_lens_buffer`` copy, which fa2/fa3 do not read."""
        w = self.attn_wrapper
        n = indices.shape[0]
        qo = qo_indptr.numpy()
        total = int(qo[-1])
        if n > w._paged_kv_indices_buf.shape[0]:
            raise ValueError("more page indices than the captured buffer holds")
        if total > w._max_total_num_rows:
            raise ValueError(
                f"{total} query rows in a wrapper captured for {w._max_total_num_rows}"
            )
        w._qo_indptr_buf.copy_(qo_indptr, non_blocking=True)
        w._paged_kv_indptr_buf.copy_(kv_indptr, non_blocking=True)
        w._paged_kv_last_page_len_buf.copy_(last_page_len, non_blocking=True)
        w._paged_kv_indices_buf[:n].copy_(indices, non_blocking=True)
        w._qo_indptr_last = total
        w._max_q_len = int((qo[1:] - qo[:-1]).max())
        w._max_kv_len = int(kv_lens.numpy().max())
        # The planner writes the schedule into a page-locked buffer and uploads it on the
        # stream. Planning ahead of the GPU, it must not rewrite a buffer whose upload is
        # still queued, so FlashInfer alternates two and waits for the one it takes; the
        # turn is shared with its own plan().
        turn = w._pin_buffer_idx % 2
        uploaded = w._pin_memory_copy_events[turn]
        if not uploaded.query():
            uploaded.synchronize()
        args = self._planner_args
        args[2] = w._pin_memory_int_workspace_buffer = w._pin_memory_int_workspace_buffers[turn]
        args[3] = qo_indptr
        args[4] = kv_indptr
        args[5] = kv_lens
        w._plan_info = w._cached_module.plan(*args)
        uploaded.record(torch.cuda.current_stream(w.device))
        w._pin_buffer_idx += 1

    @torch.compiler.disable
    def run(
        self, q: torch.Tensor, kv_cache_layer: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run planned batched prefill attention.

        Args:
            q: [total_tokens, num_qo_heads, head_dim]
            kv_cache_layer: [max_pages, 2, page_size, num_kv_heads, head_dim]
                (single layer slice of the full KV cache), or its ``(k, v)``
            return_lse: also return each query row's log-sum-exp of its scaled scores
        Returns:
            output: [total_tokens, num_qo_heads, head_dim], and with ``return_lse``
            the log-sum-exp [total_tokens, num_qo_heads], fp32, natural log
        """
        if not return_lse:
            return self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer)
        return self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer, return_lse=True, lse_base="ln")


class FlashInferDecodeWrapper(PagedKernel):
    """Batched decode attention with paged KV cache.

    Optimized for the common decode case where each request appends
    exactly 1 new token. Uses BatchDecodeWithPagedKVCacheWrapper.

    Args:
        workspace_buffer: FlashInfer workspace
        num_qo_heads: number of query/output heads
        num_kv_heads: number of key/value heads
        head_dim: dimension per head
        page_size: KV cache page size
        batch_size: required for CUDA graph mode (max requests in batch)
        max_num_pages: required for CUDA graph mode (max pages across all requests)
        device: torch device
        accelerator_graph: if True, pre-allocate static buffers for graph capture
        use_tensor_cores: run decode on the prefill kernel's tensor-core path
    """

    # the host still plans FlashInfer's schedule (`supports_gather_resident`)
    plans_in_graph = False

    @property
    def supports_repeats(self) -> bool:
        """Whether the captured kernels see each replay's lengths: the tensor-core
        kernel with paged arrays its graph builds, its schedule planned for the
        step's last replay (`resident_gather`)."""
        return self.supports_gather_resident and self.lengths_move

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int | None = None,
        max_num_pages: int | None = None,
        device: torch.device = torch.device("cuda"),
        accelerator_graph: bool = False,
        enable_nvtx: bool = False,
        backend: str = "auto",
        use_tensor_cores: bool = True,
        sm_scale: float | None = None,
    ):
        check_flashinfer_head_dim(head_dim, device)
        self.device = device
        self.accelerator_graph = accelerator_graph
        self.enable_nvtx = enable_nvtx
        self.batch_size = batch_size
        self.sm_scale = sm_scale
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = None
        # set by the first plan when ``_plan_direct`` may take the later ones,
        # with where in them the per-step indptr and lengths go
        self._planner_args: list | None = None
        self._planner_slots: tuple[int, int | None] = (4, 5)
        self._workspace = workspace_buffer

        import flashinfer

        if self.accelerator_graph:
            assert batch_size is not None, "batch_size required for accelerator graph mode"
            assert max_num_pages is not None, "max_num_pages required for accelerator graph mode"

            self._paged_kv_indptr_buf = torch.zeros(
                batch_size + 1, dtype=torch.int32, device=device
            )
            # one index per resident page, plus one SINK_PAGE per padding row
            # (a full arena under a wide bucket needs the extra `batch_size`)
            self._paged_kv_indices_buf = torch.zeros(
                max_num_pages + batch_size, dtype=torch.int32, device=device
            )
            self._paged_kv_last_page_len_buf = torch.ones(
                batch_size, dtype=torch.int32, device=device
            )

            self.attn_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace.tensor,
                "NHD",
                use_cuda_graph=True,
                use_tensor_cores=use_tensor_cores,
                paged_kv_indptr_buffer=self._paged_kv_indptr_buf,
                paged_kv_indices_buffer=self._paged_kv_indices_buf,
                paged_kv_last_page_len_buffer=self._paged_kv_last_page_len_buf,
                backend=backend,
            )
        else:
            self.attn_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace.tensor, "NHD",
                use_tensor_cores=use_tensor_cores,
                backend=backend,
            )

    def plan(
        self,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs
    ):
        """Plan decode attention and compute KV write locations.

        For decode, each request appends exactly 1 token. The write
        location is the last page at position = last_page_len (before
        the append; after append it becomes last_page_len).
        ``window_left`` is as in the prefill wrapper's ``plan``.

        Inputs may be on CPU; see prefill wrapper's plan docstring.
        """
        n_req = paged_kv_indptr.shape[0] - 1
        if (
            self.accelerator_graph and paged_kv_indices.device.type != "cuda"
            and paged_kv_indices.is_pinned()
        ):
            # FlashInfer copies host indices with a blocking copy; page-locked
            # indices (the KV plan's ring, MSTAR_KV_PINNED_INDPTRS) go in one
            # non-blocking copy into its own buffer instead, and its copy_ of
            # that buffer onto itself is a no-op. Pageable indices keep
            # FlashInfer's path, so the knob is a full toggle.
            n = paged_kv_indices.shape[0]
            self._paged_kv_indices_buf[:n].copy_(paged_kv_indices, non_blocking=True)
            paged_kv_indices = self._paged_kv_indices_buf[:n]

        if (
            self._planner_args is not None and dtype is self.dtype and kv_lens is not None
            and window_left == -1
            # the planner reads host int32 by raw pointer; plan() converts anything else
            and kv_lens.dtype == torch.int32 and kv_lens.device.type == "cpu"
        ):
            self._plan_direct(paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, kv_lens)
            return

        if self.enable_nvtx:
            from mstar.utils.profiler import range_pop, range_push

            range_push("flashinfer.decode.plan_inner", synchronize=False)
        try:
            self._workspace.plan(
                self.attn_wrapper.plan,
                indptr=paged_kv_indptr,
                indices=paged_kv_indices,
                last_page_len=paged_kv_last_page_len,
                num_qo_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                page_size=self.page_size,
                q_data_type=dtype,
                sm_scale=self.sm_scale,
                # host lengths, so plan skips rebuilding them (`get_seq_lens`)
                seq_lens=kv_lens,
                window_left=window_left,
            )
        finally:
            if self.enable_nvtx:
                range_pop(synchronize=False)

        self._n_req = n_req
        self.dtype = dtype
        if self.accelerator_graph and kv_lens is not None:
            self._planner_args = self._direct_planner_args(n_req)

    @property
    def lengths_move(self) -> bool:
        """Whether a plan for longer rows still serves shorter ones, the lengths
        moving between replays: the tensor-core kernel takes a row's length off
        ``last_page_len`` at run time and clamps each planned chunk to it. A plan
        fixes only pages and chunks. The CUDA-core kernel's chunk size underflows
        on a chunk past the row's end."""
        return _decode_direct_variant(self.attn_wrapper) == _TENSOR_CORE_DECODE

    def _direct_planner_args(self, n_req: int) -> list | None:
        """FlashInfer's planner arguments for this wrapper, fixed but for the
        indptr (and, for tensor-core decode, the lengths), when its plan
        resolved to a path ``_plan_direct`` reproduces
        (``_decode_direct_variant``); else None. Restating them is what vLLM
        and SGLang do too, on a pinned FlashInfer (see
        ``DIRECT_PLAN_FLASHINFER_VERSIONS``). As FlashInfer's own
        ``fast_decode_plan``, the direct path sets no per-step state but the
        plan."""
        w = self.attn_wrapper
        variant = _decode_direct_variant(w)
        if variant is None:
            return None
        if variant == _CUDA_CORE_DECODE:
            self._planner_slots = (3, None)
            return [
                w._float_workspace_buffer, w._int_workspace_buffer, w._pin_memory_int_workspace_buffer,
                None,  # indptr
                n_req, self.num_qo_heads, self.num_kv_heads, self.page_size, True,
                -1,  # window_left
                0.0,  # logits_soft_cap
                self.head_dim, self.head_dim,
                torch.empty(0, dtype=w._cached_q_data_type),
                torch.empty(0, dtype=w._cached_kv_data_type),
            ]
        from flashinfer.utils import _get_range_buf

        self._planner_slots = (4, 5)
        return [
            w._float_workspace_buffer, w._int_workspace_buffer, w._pin_memory_int_workspace_buffer,
            _get_range_buf(n_req + 1, "cpu"), None, None,
            n_req, n_req, self.num_qo_heads, self.num_kv_heads, self.page_size, True,
            self.head_dim, self.head_dim,
            False,  # causal
            -1,  # window_left
            -1,  # fixed_split_size
            False,  # disable_split_kv
            0,  # num_colocated_ctas
            1,  # uniform_q_len: one query row per request
            True,  # fixed_uniform_q_len
        ]

    def _plan_direct(self, indptr, indices, last_page_len, kv_lens) -> None:
        """What FlashInfer's ``plan`` does per step on the path
        ``_direct_planner_args`` checked: the three index copies into the
        captured buffers, then its planner."""
        w = self.attn_wrapper
        n = indices.shape[0]
        if n > w._paged_kv_indices_buf.shape[0]:
            raise ValueError("more page indices than the captured buffer holds")
        w._paged_kv_indptr_buf.copy_(indptr, non_blocking=True)
        w._paged_kv_last_page_len_buf.copy_(last_page_len, non_blocking=True)
        dst = w._paged_kv_indices_buf[:n]
        if indices.data_ptr() != dst.data_ptr():
            dst.copy_(indices, non_blocking=indices.device == dst.device)
        self.plan_schedule(indptr, kv_lens)

    @property
    def supports_gather_resident(self) -> bool:
        """Whether a resident step can fill this wrapper's paged arrays in its
        graph (``gather_resident``) and leave the host only the schedule:
        ``plan_schedule`` stands for a full plan once the first plan took the
        path ``_plan_direct`` reproduces."""
        return self._planner_args is not None

    def plan_schedule(self, indptr: torch.Tensor, kv_lens: torch.Tensor) -> None:
        """FlashInfer's planner alone, from the host indptr and lengths, for a
        captured wrapper whose paged arrays its graph writes (``gather_resident``)."""
        w = self.attn_wrapper
        if int(indptr[-1]) > w._paged_kv_indices_buf.shape[0]:
            raise ValueError("more page indices than the captured buffer holds")
        args = self._planner_args
        at_indptr, at_lens = self._planner_slots
        args[at_indptr] = indptr
        if at_lens is not None:
            args[at_lens] = kv_lens
        w._plan_info = w._cached_module.plan(*args)

    def gather_resident(
        self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, stride: int, block_col: int,
        appends: bool = True,
    ) -> None:
        """Inside a resident step's capture: the paged arrays of this step's
        rows, off the tables, into the buffers the captured kernel reads. Each
        row reads its stored length, plus the step's token if ``appends``."""
        w = self.attn_wrapper
        bs = slots.numel()
        _resident_decode_arrays_kernel[(bs,)](
            slots, kv_len, store,
            w._paged_kv_indptr_buf, w._paged_kv_indices_buf, w._paged_kv_last_page_len_buf,
            w._paged_kv_indices_buf.shape[0], bs,
            STRIDE=stride, BLOCK=block_col, PAGE=self.page_size,
            ROWS_P2=triton.next_power_of_2(bs), APPENDS=int(appends), num_warps=1,
        )

    @torch.compiler.disable
    def run(
        self, q: torch.Tensor, kv_cache_layer: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run planned batched decode attention.

        Args:
            q: [n_req, num_qo_heads, head_dim]
            kv_cache_layer: [max_pages, 2, page_size, num_kv_heads, head_dim], or its ``(k, v)``
            return_lse: as for the prefill wrapper's ``run``
        Returns:
            output: [n_req, num_qo_heads, head_dim], and with ``return_lse`` the
            log-sum-exp [n_req, num_qo_heads], fp32, natural log
        """
        if not return_lse:
            return self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer)
        out, lse = self.attn_wrapper.run(q.to(self.dtype), kv_cache_layer, return_lse=True)
        # the decode wrapper has no lse_base: its kernels (fa2, on either core type) report base 2
        return out, lse * math.log(2)


@triton.jit
def _gather_block_rows_kernel(
    slots_ptr, kv_len_ptr, store_ptr, table_ptr, lens_ptr,
    STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr, WIDTH: tl.constexpr,
):
    i = tl.program_id(0)
    n = tl.load(kv_len_ptr + i) + 1
    tl.store(lens_ptr + i, n.to(tl.int32))
    row = tl.load(slots_ptr + i) * STRIDE + BLOCK
    pages = (n + PAGE - 1) // PAGE
    for start in tl.range(0, pages, 32):
        cols = start + tl.arange(0, 32)
        keep = cols < pages
        values = tl.load(store_ptr + row + cols, mask=keep, other=0)
        tl.store(table_ptr + i * WIDTH + cols, values.to(tl.int32), mask=keep)


@triton.jit
def _resident_decode_arrays_kernel(
    slots_ptr, kv_len_ptr, store_ptr, indptr_ptr, indices_ptr, last_page_len_ptr, capacity, num_rows,
    STRIDE: tl.constexpr, BLOCK: tl.constexpr, PAGE: tl.constexpr, ROWS_P2: tl.constexpr, APPENDS: tl.constexpr,
):
    # one program a row; its first index is the page count of the rows before it.
    # A row reads its stored length, plus the step's token if it appends one, and
    # at least the one token of its sink page.
    i = tl.program_id(0)
    rows = tl.arange(0, ROWS_P2)
    lens = tl.maximum(tl.load(kv_len_ptr + rows, mask=rows < num_rows, other=0) + APPENDS, 1)
    counts = (lens - 1) // PAGE + 1
    start = tl.sum(tl.where(rows < i, counts, 0))
    n = tl.maximum(tl.load(kv_len_ptr + i) + APPENDS, 1)
    pages = (n - 1) // PAGE + 1
    if i == 0:
        tl.store(indptr_ptr, 0)
    tl.store(indptr_ptr + i + 1, (start + pages).to(tl.int32))
    tl.store(last_page_len_ptr + i, (n - (pages - 1) * PAGE).to(tl.int32))
    row = tl.load(slots_ptr + i) * STRIDE + BLOCK
    for at in tl.range(0, pages, 32):
        cols = at + tl.arange(0, 32)
        keep = (cols < pages) & (start + cols < capacity)
        values = tl.load(store_ptr + row + cols, mask=keep, other=0)
        tl.store(indices_ptr + start + cols, values.to(tl.int32), mask=keep)


class FmhaDecodeWrapper:
    """Captured decode attention on FlashInfer's trtllm-gen fmha kernel.

    Runs the paged pages as they are (NHD, through strided views) from a block
    table this wrapper owns, so a replay reads whatever the last plan staged:
    a capture holds the table's and the lengths' addresses, and its batch size
    and ``max_seq_len`` pick the kernel. There is no per-step FlashInfer plan.
    """

    # a resident step fills its table and lengths in its graph (`gather_resident`), with no
    # host plan at all; `supports_gather_resident` is the paged wrappers' half-way case
    plans_in_graph = True
    supports_gather_resident = False
    # its graph plans it whole, so a replay sees its own lengths
    supports_repeats = True

    def __init__(
        self,
        workspace_buffer: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        sm_scale: float | None = None,
    ):
        from flashinfer.utils import (
            _get_trtllm_gen_multi_ctas_kv_counter_buffer,
            get_device_sm_count,
        )

        check_flashinfer_head_dim(head_dim, device)
        self.batch_size = batch_size
        self.dtype = torch.bfloat16
        self._workspace = workspace_buffer.tensor
        self._num_kv_heads = num_kv_heads
        self._page_size = page_size
        self._scale = head_dim ** -0.5 if sm_scale is None else sm_scale
        self._window_left = -1
        # a row's pages sit at [row, 0..], stride the widest row a request can reach
        self._max_seq_len = -(-max_seq_len // page_size) * page_size
        width = self._max_seq_len // page_size + 1
        self._table = torch.zeros((batch_size, width), dtype=torch.int32, device=device)
        self._lens = torch.ones(batch_size, dtype=torch.int32, device=device)
        # the kernel resets these itself at the end of every launch
        self._counters = _get_trtllm_gen_multi_ctas_kv_counter_buffer(
            batch_size, num_qo_heads, get_device_sm_count(device), device,
        )
        on_gpu = device.type == "cuda"
        self._pinned_table = torch.zeros_like(self._table, device="cpu", pin_memory=on_gpu)
        self._pinned_lens = torch.ones_like(self._lens, device="cpu", pin_memory=on_gpu)
        self._table_np = self._pinned_table.numpy()
        self._lens_np = self._pinned_lens.numpy()
        self._rows = np.arange(batch_size, dtype=np.int64)
        # set once the previous plan's copies out of the staging buffers are issued
        self._done = torch.cuda.Event() if on_gpu else None
        self._planned = False

    def plan(
        self,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs,
    ):
        n_req = paged_kv_indptr.shape[0] - 1
        if n_req != self.batch_size:
            raise ValueError(
                f"FmhaDecodeWrapper: {n_req} rows planned, captured for {self.batch_size}"
            )
        if self._done is not None and self._planned:
            # this wrapper's previous plan, a step or more back: long since done
            self._done.synchronize()
        indptr = paged_kv_indptr.numpy()
        pages = np.diff(indptr)
        row = np.repeat(self._rows, pages)
        self._table_np[row, np.arange(len(row)) - indptr[row]] = paged_kv_indices.numpy()
        self._lens_np[:] = (
            np.asarray(kv_lens) if kv_lens is not None
            else np.maximum(pages - 1, 0) * self._page_size + paged_kv_last_page_len.numpy()
        )
        self._table.copy_(self._pinned_table, non_blocking=True)
        self._lens.copy_(self._pinned_lens, non_blocking=True)
        if self._done is not None:
            self._done.record()
        self._planned = True
        self.dtype = dtype
        self._window_left = window_left

    def gather_resident(
        self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, stride: int, block_col: int,
    ) -> None:
        """Inside a resident step's capture: this step's rows off the tables,
        into the table and lengths the kernel holds the addresses of. Only the
        columns a row reads; the rest of the table is never looked at."""
        _gather_block_rows_kernel[(self.batch_size,)](
            slots, kv_len, store, self._table, self._lens,
            STRIDE=stride, BLOCK=block_col, PAGE=self._page_size, WIDTH=self._table.shape[1], num_warps=1,
        )

    @torch.compiler.disable
    def run(self, q: torch.Tensor, kv_cache_layer: torch.Tensor) -> torch.Tensor:
        """``q`` is ``[batch, num_qo_heads, head_dim]``, ``kv_cache_layer``
        ``[max_pages, 2, page_size, num_kv_heads, head_dim]``."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        return trtllm_batch_decode_with_kv_cache(
            query=q.to(self.dtype),
            kv_cache=tuple(plane.transpose(1, 2) for plane in kv_planes(kv_cache_layer, KVLayout.NHD)),
            workspace_buffer=self._workspace,
            block_tables=self._table,
            seq_lens=self._lens,
            max_seq_len=self._max_seq_len,
            bmm1_scale=self._scale,
            bmm2_scale=1.0,
            window_left=self._window_left,
            out_dtype=self.dtype,
            multi_ctas_kv_counter_buffer=self._counters,
        )

    def has_kernel(self, head_dim: int, num_qo_heads: int) -> bool:
        """One launch over one sink-sized page, on this wrapper's own settings:
        trtllm-gen ships a kernel per geometry and fetches it at first use, so
        a missing or unreachable one surfaces here rather than mid-capture."""
        device = self._table.device
        q = torch.zeros(
            (self.batch_size, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device,
        )
        page = torch.zeros(
            (1, 2, self._page_size, self._num_kv_heads, head_dim),
            dtype=torch.bfloat16, device=device,
        )
        try:
            self.run(q, page)
        except (RuntimeError, ValueError, AssertionError) as exc:
            logger.warning(
                "no trtllm-gen fmha decode kernel for head_dim %d, %d q heads, %d kv "
                "heads, page %d, batch %d (%s); this bucket keeps the paged decode kernel",
                head_dim, num_qo_heads, self._num_kv_heads, self._page_size,
                self.batch_size, str(exc)[:200],
            )
            return False
        return True


class FmhaBlockWrapper(FmhaDecodeWrapper):
    """trtllm-gen's decode kernel over a block whose queries all see the same keys, each query a row of its own (the
    kernel's multi-query form masks causally). Picked on Blackwell for captures of uniform blocks (`_block_wrapper`)."""

    def __init__(
        self, workspace_buffer: Workspace, num_qo_heads: int, num_kv_heads: int, head_dim: int, page_size: int,
        batch_size: int, max_seq_len: int, device: torch.device, span: int, window: int = 0,
        sm_scale: float | None = None,
    ):
        # a windowed query's keys start in its window's first page, so its row spans the window and a page more
        reach = min(max_seq_len, window + page_size - 1) if window else max_seq_len
        super().__init__(workspace_buffer, num_qo_heads, num_kv_heads, head_dim, page_size, batch_size * span, reach,
                         device, sm_scale)
        self.span = span
        self._window = window
        self._window_left = window - 1

    def plan(self, *args, window_left: int = -1, **kwargs):
        if window_left != self._window_left:
            raise ValueError(f"FmhaBlockWrapper: planned with window_left {window_left}, built for "
                             f"{self._window_left}")
        super().plan(*args, window_left=window_left, **kwargs)

    def gather_block(self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, group) -> None:
        """Inside a resident step's capture: each query's row off ``group``'s table (`kv.resident.GroupTable`), and
        its key count."""
        gather_rows(store, slots, kv_len, group.table, group.ring, self._page_size, self.span, self._window, True,
                    self._table, self._lens)


def fmha_decode_applies(device: torch.device) -> bool:
    """trtllm-gen's fmha kernels are built for Blackwell's compute capability
    10.x; everything else keeps the paged decode kernel."""
    capability = current_platform.cuda_capability(device) if device.type == "cuda" else None
    return capability is not None and capability[0] == 10


class FlashInferMixedWrapper:
    """A step mixing one-token rows (decode) with prompt rows, on two plans.

    The engine orders a split walk's rows decode first (``CombinedSplit``),
    so the step's leading run of one-token rows is its first tokens, row i
    token i. The decode half plans the bucket's ``batch_size`` rows: a row of
    the run attends its own pages, and any other reads the sink page and its
    output is dropped (with tensor cores those rows get no query, except the
    last, which takes the rest of the half's ``batch_size`` tokens). The
    prefill wrapper takes every token: the run as one row on the sink page,
    at most ``max_prefill_rows`` prompt rows, and a sink-page tail row over
    the bucket's padding. Both read the step's queries in place, at static
    shapes, and the decode outputs overwrite the run's.

    A mixed step plans inline on the gpu thread, behind the step in flight,
    so every host array is staged page-locked: this wrapper's own and the
    CUDA-core decode half's in its buffers, the prefill wrapper's and the
    tensor-core half's in theirs (``_stage_pinned``).
    """

    # planned on the host: a resident step fills nothing of it in its graph
    plans_in_graph = False
    supports_gather_resident = False
    # a replay's lengths are fixed by the host plan
    supports_repeats = False

    def __init__(
        self,
        decode_workspace: Workspace,
        prefill_workspace: Workspace,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        batch_size: int,
        max_total_tokens: int,
        max_num_pages: int,
        max_prefill_rows: int,
        device: torch.device,
        backend: str = "auto",
        # the decode half's; see `FlashInferDecodeWrapper`
        use_tensor_cores: bool = True,
        decode_wrapper: "FmhaDecodeWrapper | None" = None,
        sm_scale: float | None = None,
        max_pages_per_row: int | None = None,
    ):
        from mstar.engine.resources.kv.plan import SINK_PAGE

        self._sink_page = SINK_PAGE
        self._page_size = page_size
        self._bs = batch_size
        self._tokens = max_total_tokens
        self._max_prefill_rows = max_prefill_rows
        self._device = device
        kv = dict(
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads,
            head_dim=head_dim, page_size=page_size, device=device, backend=backend,
            sm_scale=sm_scale,
        )
        self._tensor_cores = use_tensor_cores and decode_wrapper is None
        if decode_wrapper is not None:
            # every row of the bucket gets a query, the ones outside the run on
            # the sink page
            self._decode = decode_wrapper
        elif use_tensor_cores:
            # The kernel FlashInfer's tensor-core decode runs (FA2 paged
            # prefill), planned with this step's qo_indptr: its KV split budget
            # (2 CTAs per SM over the KV heads) charges each row with a query,
            # so the rows outside the run take none, where the decode wrapper
            # gives each one token. One row carries the outside rows' tokens.
            self._decode = FlashInferPrefillWrapper(
                workspace_buffer=decode_workspace, batch_size=batch_size,
                max_total_tokens=batch_size, max_num_pages=max_num_pages, max_pages_per_row=max_pages_per_row,
                accelerator_graph=True,
                **{**kv, "backend": "fa2" if backend == "auto" else backend},
            )
        else:
            self._decode = FlashInferDecodeWrapper(
                workspace_buffer=decode_workspace, batch_size=batch_size,
                max_num_pages=max_num_pages, accelerator_graph=True,
                use_tensor_cores=False, **kv,
            )
        # a row ahead of the prompt rows takes the decode run's tokens, and one
        # behind them the bucket's padding (see `plan`)
        self._prefill = FlashInferPrefillWrapper(
            workspace_buffer=prefill_workspace, batch_size=max_prefill_rows + 2,
            max_total_tokens=max_total_tokens, max_num_pages=max_num_pages,
            max_pages_per_row=max_pages_per_row, accelerator_graph=True, **kv,
        )
        self._dec_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        # the whole step's qo_indptr, which `select_last_hidden` reads
        self._qo_indptr_buf = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        self._pinned: dict[str, torch.Tensor] = {}
        self._done = None
        self.dtype = torch.bfloat16

    def _pin(self, name: str, values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        """``values`` in this wrapper's page-locked buffer ``name``."""
        n = len(values)
        buf = self._pinned.get(name)
        if buf is None or buf.shape[0] < n:
            buf = self._pinned[name] = torch.empty(
                max(n, 256, 2 * (buf.shape[0] if buf is not None else 0)),
                dtype=dtype, pin_memory=True,
            )
        view = buf[:n]
        view.numpy()[:] = values
        return view

    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        causal: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        kv_lens: torch.Tensor | None = None,
        window_left: int = -1,
        **kwargs,
    ):
        from mstar.engine.resources.kv.plan import HostLens

        self.dtype = dtype
        if self._done is None:
            self._done = torch.cuda.Event()
        else:
            # this wrapper's previous plan, a step or more back: long since done
            self._done.synchronize()

        qo = qo_indptr.numpy().astype(np.int64)
        kvp = paged_kv_indptr.numpy().astype(np.int64)
        idx = paged_kv_indices.numpy()
        last = paged_kv_last_page_len.numpy()
        npages = np.diff(kvp)
        lens = (
            np.asarray(kv_lens, dtype=np.int64) if kv_lens is not None
            # FlashInfer's `get_seq_lens`
            else np.maximum(npages - 1, 0) * self._page_size + last
        )
        spans = np.diff(qo)
        rows = len(spans)
        tokens = max(self._tokens, int(qo[-1]))
        one = spans == 1  # a one-token row is a decode query, state or not
        run = rows if one.all() else int(np.argmin(one))
        prompt = run + np.flatnonzero(spans[run:] > 0)
        if len(prompt) > self._max_prefill_rows:
            raise RuntimeError(
                f"FlashInferMixedWrapper: {len(prompt)} prompt rows in a step "
                f"captured for {self._max_prefill_rows}. Possible causes: the "
                "scheduler let in more than max_rows_in_combined allows, a decode "
                "row behind a prompt row (a broken row order), or a CombinedSplit "
                "that leaves out a multi-token walk"
            )
        dec = np.arange(rows) < run

        # decode: every row of the bucket; a row outside the run reads one
        # token of the sink page, and its output is dropped
        cnt = np.where(dec, npages, 1)
        d_indptr = np.zeros(rows + 1, dtype=np.int32)
        np.cumsum(cnt, out=d_indptr[1:])
        d_indices = np.full(int(d_indptr[-1]), self._sink_page, dtype=np.int32)
        page_row = np.repeat(np.arange(rows), npages)
        keep = dec[page_row]
        within = np.arange(len(idx)) - kvp[page_row]
        d_indices[d_indptr[page_row[keep]] + within[keep]] = idx[keep]
        d_last = np.where(dec, last, 1).astype(np.int32)
        d_lens = np.where(dec, lens, 1).astype(np.int32)

        # prefill: a sink-page row over the run's tokens, the prompt rows,
        # empty padding rows, then a sink-page row over the bucket's padding,
        # so qo_indptr ends at the token count FlashInfer checks
        pad = self._max_prefill_rows - len(prompt)
        tail = tokens - run - int(spans[prompt].sum())

        def sink_row(n):
            n = max(n, 1)
            pages = -(-n // self._page_size)
            return pages, n - (pages - 1) * self._page_size, n

        lead_pages, lead_last, lead_kv = sink_row(run)
        tail_pages, tail_last, tail_kv = sink_row(tail)
        p_spans = np.concatenate([[run], spans[prompt], np.zeros(pad, dtype=np.int64), [tail]])
        p_qo = np.zeros(self._max_prefill_rows + 3, dtype=np.int32)
        np.cumsum(p_spans, out=p_qo[1:])
        p_cnt = np.concatenate([[lead_pages], npages[prompt], np.ones(pad, dtype=np.int64), [tail_pages]])
        p_kvp = np.zeros(self._max_prefill_rows + 3, dtype=np.int32)
        np.cumsum(p_cnt, out=p_kvp[1:])
        p_idx = np.concatenate(
            [np.full(lead_pages, self._sink_page, dtype=idx.dtype)]
            + [idx[kvp[r]:kvp[r + 1]] for r in prompt]
            + [np.full(pad + tail_pages, self._sink_page, dtype=idx.dtype)]
        ).astype(np.int32)
        p_last = np.concatenate([[lead_last], last[prompt], np.ones(pad), [tail_last]]).astype(np.int32)
        p_lens = np.concatenate([[lead_kv], lens[prompt], np.ones(pad), [tail_kv]]).astype(np.int32)

        try:
            self._dec_mask[:rows].copy_(self._pin("dec_mask", dec, torch.bool), non_blocking=True)
            self._qo_indptr_buf[: rows + 1].copy_(
                self._pin("qo", qo.astype(np.int32), torch.int32), non_blocking=True,
            )
            self._num_rows = rows

            if self._tensor_cores:
                # the run's rows one token each, and the last row the rest, so
                # qo_indptr ends at the row count FlashInfer checks
                d_qo = np.zeros(rows + 1, dtype=np.int32)
                d_qo[1 : run + 1] = np.arange(1, run + 1)
                d_qo[run + 1 :] = run
                d_qo[-1] = rows
                self._decode.plan(
                    qo_indptr=torch.from_numpy(d_qo),
                    paged_kv_indptr=torch.from_numpy(d_indptr),
                    paged_kv_indices=torch.from_numpy(d_indices),
                    paged_kv_last_page_len=torch.from_numpy(d_last),
                    kv_lens=torch.from_numpy(d_lens).as_subclass(HostLens),
                    causal=False, dtype=dtype, window_left=window_left,
                )
            else:
                self._decode.plan(
                    paged_kv_indptr=self._pin("d_indptr", d_indptr, torch.int32),
                    paged_kv_indices=self._pin("d_indices", d_indices, torch.int32),
                    paged_kv_last_page_len=self._pin("d_last", d_last, torch.int32),
                    kv_lens=self._pin("d_lens", d_lens, torch.int32).as_subclass(HostLens),
                    dtype=dtype, window_left=window_left,
                )
            self._prefill.plan(
                qo_indptr=torch.from_numpy(p_qo),
                paged_kv_indptr=torch.from_numpy(p_kvp),
                paged_kv_indices=torch.from_numpy(p_idx),
                paged_kv_last_page_len=torch.from_numpy(p_last),
                kv_lens=torch.from_numpy(p_lens).as_subclass(HostLens),
                causal=causal, dtype=dtype, window_left=window_left,
            )
        finally:
            # also on a raise: copies already issued still read the pinned buffers
            self._done.record()

    @torch.compiler.disable
    def run(self, q: torch.Tensor, kv_cache_layer: torch.Tensor) -> torch.Tensor:
        n = self._num_rows
        rows = q[:n] if q.shape[0] >= n else torch.cat((q, q.new_zeros((n - q.shape[0], *q.shape[1:]))))
        out = self._prefill.run(q, kv_cache_layer)
        out_rows = self._decode.run(rows, kv_cache_layer)
        m = min(n, out.shape[0])
        out[:m] = torch.where(
            self._dec_mask[:m].view(-1, 1, 1), out_rows[:m].to(out.dtype), out[:m],
        )
        return out[: q.shape[0]]
