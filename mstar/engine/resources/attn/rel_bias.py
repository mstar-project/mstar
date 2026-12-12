"""Paged attention with a per-query distance bias and per-query sinks (`AttnBackend.REL_BIAS`).

The paged kernels FlashInfer has take neither: a bias that each query gives per distance, as a
learned relative position does, nor a softmax sink each query gives itself. This backend runs
vLLM's kernels for Inkling 2 over the same pages, causal or through a sliding window, and over
the pages of a pool group that keeps a window as over any other, on NVIDIA GPUs. A model asks
for it by declaring an `Attend` with ``position_bias`` or ``sinks``.

A read passes its bias sheared as tml-fa4 reads it (`rel_bias_reference.bias_columns`), which the
model writes from the rows the read attends (`read_rows`), as vLLM's attention prologue does.

The kernels run where vLLM runs them. On SM100 and SM103 prompt and mixed steps run tml-fa4
(`AttentionConfig.prefill_backend`): the FlashAttention-4 fork that vLLM prefills Inkling 2
with, which adds the sheared bias on the key tiles at the diagonal. Upstream FlashAttention-4
has no bias input: through its generic ``score_mod``, which runs on every score in the softmax
warps, it is about 3 times as slow as tml-fa4. tml-fa4 returns the log-sum-exp, from which the
sinks join after the kernel. vLLM's plan picks its split (`rel_bias_vllm.plan_attention`).
Decode and verify steps run vLLM's decode and verify kernel (`rel_bias_vllm.rel_decode_attention`,
`decode_refusal`), which loads a slot's key and value of a head as one row: the pool lays its
pages out so for this backend (`KVLayout.INTERLEAVED`, `derive_kv_groups`). On other NVIDIA GPUs
vLLM's Triton kernel (`rel_bias_vllm_sm90.rel_attention`) runs both in their place; it reads a
bias on every row (`triton_refusal`), so an attention without one runs on SM100 and SM103 only.

What the decode kernel can't take runs as a prompt step does, as in vLLM. A mixed step's rows
all run as a prompt step's, its decode rows too, where vLLM sends them to its decode kernel:
vLLM orders a mixed step's decode rows first, and M*'s steps keep the scheduler's order.

``plan`` stages each label's rows as a dense block table, the query offsets and each row's key
count, through one ``PinnedStager`` copy (`aiter.stage_plan`, whose layout this shares). Under a
window each row's table and key count start at the page of its first visible key (`window_rows`),
as every kernel here reads them, so it is as wide as the window and the step. In pages shorter
than the decode kernel's 128-key block, a row's table runs on in sink pages to its last block's
end, which the kernel reads whole, as vLLM's tables are 128 keys wide. A captured step
stages into static buffers per (bucket, slot, label), as wide as a row of the bucket can be, and
every replay runs the kernel and the tiling its capture recorded.

On resident tables (`resident.py`) a captured step's graph fills the same buffers off the KV
pool's tables instead (`kv.resident.gather_rows`), and the host plans nothing.
"""

import inspect
import logging
from enum import Enum
from typing import NamedTuple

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
    staged_views,
)
from mstar.engine.resources.attn.base import AttentionManager, EagerSlotKey, vllm_decode_geometry_refusal
from mstar.engine.resources.attn.config import (
    REL_BIAS_KEY_BLOCK,
    AttentionStep,
    PrefillBackend,
    refuse_context_only,
)
from mstar.engine.resources.attn.rel_bias_vllm import (
    block_decode_attention,
    gate_sink,
    plan_attention,
    plan_decode_attention,
    rel_decode_attention,
    use_sm100_kernels,
)
from mstar.engine.resources.attn.rel_bias_vllm_sm90 import MODE_OUT_LSE, rel_attention
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.cache import kv_planes
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.plan import KVPlanOutputs, PagedIndptrs
from mstar.engine.resources.kv.resident import gather_rows
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.platforms import current_platform
from mstar.utils.h2d import PinnedStager

logger = logging.getLogger(__name__)

# tml-fa4 at the commit vLLM 01aeb8a builds (cmake/external_projects/tml_fa4.cmake), with the quack-kernels it is
# checked with; its other dependencies (nvidia-cutlass-dsl, apache-tvm-ffi, einops) come with flashinfer. It installs
# as ``flash_attn.cute``, the module upstream FlashAttention-4 installs as too, so one environment holds one of them.
FA4_INSTALL = ('uv pip install --no-deps "quack-kernels==0.6.5" "flash-attn-4-forward @ '
               'git+https://github.com/vllm-project/tml-fa4@2133206ae50288d266dd2b82edfc7cf0cca01006"')


def window_first_page(kv_len, q_len, window: int, page: int):
    """The page of a row's block table that a windowed table starts at: that of the first key its first query sees.
    Works on ints, numpy arrays and tensors alike."""
    first = kv_len - q_len - window + 1
    return (first * (first > 0)) // page


def window_rows(rows: _Rows, window: int, page: int) -> _Rows:
    """``rows`` with each row's pages and keys from the page of its first visible key under ``window``
    (`window_first_page`), as `kv.resident.gather_rows` gathers them off resident tables. Every kernel here aligns
    a row's queries to the end of its keys, so no query-key distance changes."""
    q_lens = np.diff(rows.qo_indptr)
    counts = np.diff(rows.kv_indptr)
    first = np.minimum(window_first_page(rows.kv_lens.astype(np.int64), q_lens, window, page), counts)
    kept = counts - first
    kv_indptr = np.zeros_like(rows.kv_indptr)
    np.cumsum(kept, out=kv_indptr[1:])
    starts = np.repeat(rows.kv_indptr[:-1] + first - kv_indptr[:-1], kept)
    kv_indices = rows.kv_indices[starts + np.arange(int(kv_indptr[-1]))]
    kv_lens = (rows.kv_lens - first * page).astype(np.int32)
    return rows._replace(kv_indptr=kv_indptr, kv_indices=kv_indices, kv_lens=kv_lens)


def fa4_forward():
    """tml-fa4's forward, or why it can't be had: not installed, or upstream FlashAttention-4 in its place."""
    try:
        from flash_attn.cute.interface import _flash_attn_fwd
    except ImportError as e:
        return None, f"tml-fa4 is not installed ({e})"
    if "rel_bias" not in inspect.signature(_flash_attn_fwd).parameters:
        return None, "flash_attn.cute is upstream FlashAttention-4, which takes no relative bias, not tml-fa4"
    return _flash_attn_fwd, None


def fa4_refusal(
    device: torch.device, head_dim: int, dtype: torch.dtype, position_bias: int | None, window: int | None,
) -> str | None:
    """Why tml-fa4 can't run an attention's prompt steps, or None: the GPUs, page dtypes and geometry it is checked
    at. Its bias tiles are 128 keys, and under a window it needs the bias to span exactly the window."""
    capability = current_platform.cuda_capability(device)
    if capability is None or capability[0] != 10:
        return "tml-fa4 runs on NVIDIA SM100 and SM103"
    if dtype not in (torch.bfloat16, torch.float16):
        return f"tml-fa4 reads bf16 or fp16 pages, not {dtype}"
    if head_dim != 128:
        return f"tml-fa4 is checked at head_dim 128, not {head_dim}"
    if position_bias is not None:
        if position_bias % 128:
            return f"the bias spans {position_bias} distances, which tml-fa4's 128-key tiles don't divide"
        if window and position_bias != window:
            return (f"the bias spans {position_bias} distances and the window {window} keys, which tml-fa4 needs "
                    "equal")
    return None


def triton_refusal(
    device: torch.device, head_dim: int, dtype: torch.dtype, position_bias: int | None, group: int,
) -> str | None:
    """Why vLLM's Triton kernel (`rel_bias_vllm_sm90.rel_attention`) can't run an attention's prompt steps, or None:
    an NVIDIA GPU, bf16 or fp16 pages, head_dim 128 as vLLM runs it, a bias, which the kernel reads on every row
    (without one it attends as DSpark's draft block does, each query of a row at its row's last key), and a ``group``
    of query heads per KV head that its tile of at most 128 rows (tokens x heads) holds."""
    if current_platform.cuda_capability(device) is None:
        return "vLLM's Triton kernel for the rel_bias backend runs on NVIDIA GPUs"
    if dtype not in (torch.bfloat16, torch.float16):
        return f"vLLM's Triton kernel reads bf16 or fp16 pages, not {dtype}"
    if head_dim != 128:
        return f"vLLM's Triton kernel is checked at head_dim 128, not {head_dim}"
    if position_bias is None:
        return "vLLM's Triton kernel reads a distance bias on every row, and the attention declares none"
    if group > 128:
        return f"vLLM's Triton kernel holds a token's query heads in a tile of 128 rows, not {group} of them"
    return None


def resolve_prefill_backend(
    backend: PrefillBackend, key: str, device: torch.device, head_dim: int, dtype: torch.dtype,
    position_bias: int | None, window: int | None, group: int,
):
    """tml-fa4's forward if attention ``key``'s prompt steps run on it, else None for vLLM's Triton kernel, logged
    once; an attention neither can run is refused. AUTO is tml-fa4 wherever it can run the attention, and on SM100
    and SM103 refuses to start without it rather than prefill on the Triton kernel, which vLLM runs elsewhere.
    ``group``: the query heads per KV head."""
    triton = triton_refusal(device, head_dim, dtype, position_bias, group)
    if backend is PrefillBackend.TRITON:
        if triton is not None:
            raise ValueError(f"attention {key!r}: prefill_backend triton, but {triton}")
        logger.info("attention %r: prompt steps run on vLLM's Triton kernel (prefill_backend triton)", key)
        return None
    refusal = fa4_refusal(device, head_dim, dtype, position_bias, window)
    if refusal is not None:
        if backend is PrefillBackend.FA4:
            raise ValueError(f"attention {key!r}: prefill_backend fa4, but {refusal}: name auto or triton")
        if triton is not None:
            raise ValueError(f"attention {key!r}: no kernel of the rel_bias backend runs its prompt steps: {refusal}, "
                             f"and {triton}")
        logger.info("attention %r: prompt steps run on vLLM's Triton kernel, since %s", key, refusal)
        return None
    fwd, missing = fa4_forward()
    if missing is not None:
        raise RuntimeError(
            f"attention {key!r}: prompt steps on this GPU run on tml-fa4, and {missing}. Install it with\n"
            f"  {FA4_INSTALL}\nor set prefill_backend: triton on the attention's resources block, the kernel vLLM "
            "prefills with on other GPUs"
        )
    logger.info("attention %r: prompt steps run on tml-fa4", key)
    return fwd


def decode_refusal(
    device: torch.device, head_dim: int, dtype: torch.dtype, position_bias: int | None, window: int | None,
    sinks: bool, gate: bool,
) -> str | None:
    """Why vLLM's decode and verify launch (`rel_bias_vllm.rel_decode_attention`: its tcgen05 kernel on SM100 and
    SM103, its Triton kernel on other NVIDIA GPUs) can't run an attention's decode and verify steps, or None: bf16
    pages, checked at head_dim 128, a sheared bias of 128-key tiles (its window is the bias's span), and sinks and a
    gate, which it applies on every row."""
    reason = vllm_decode_geometry_refusal(device, head_dim, dtype)
    if reason is not None:
        return reason
    if position_bias is None or not sinks or not gate:
        return "vLLM's decode kernels read a distance bias, sinks and an output gate on every row"
    if position_bias % 128 or (window and position_bias != window):
        return (f"vLLM's decode kernels read a bias of 128-key tiles that spans the window, and the attention's "
                f"spans {position_bias} distances{f' with a window of {window} keys' if window else ''}")
    return None


def resolve_decode_kernel(
    key: str, device: torch.device, head_dim: int, dtype: torch.dtype, position_bias: int | None,
    window: int | None, sinks: bool, gate: bool,
) -> bool:
    """Whether attention ``key``'s decode and verify steps run on vLLM's decode launch (`decode_refusal`), logged
    once."""
    refusal = decode_refusal(device, head_dim, dtype, position_bias, window, sinks, gate)
    if refusal is None:
        logger.info("attention %r: decode and verify steps run on vLLM's decode and verify kernel", key)
    else:
        logger.info("attention %r: decode and verify steps run as prompt steps do, since %s", key, refusal)
    return refusal is None


class TritonBlockWrapper:
    """A captured verify block whose queries see the same keys, one row per request. FlashInfer's manager runs
    vLLM's draft launch on interleaved pages on SM10x and strided NHD pages on other NVIDIA GPUs."""

    plans_in_graph = True
    supports_repeats = True

    def __init__(
        self, kv: PagedKVConfig, device: torch.device, page: int, batch_size: int, span: int, window: int,
        stager: PinnedStager,
    ):
        self.span, self._page, self._window = span, page, window
        self._layout = kv.layout
        self._shape = (batch_size * span, kv.num_qo_heads, kv.head_dim)
        # The plan's zero for a large batch means one split for a draft, whose tile we checked at load.
        self._splits = max(1, plan_decode_attention(bool(window), batch_size, span, kv.num_qo_heads,
                                                    kv.num_kv_heads, window, device))
        # window_rows and gather_rows count from the first query. Counting back window - span + 1 reaches the
        # block's first visible key, end - window. For a shorter window keep the block and let the kernel mask it.
        self._first_window = max(1, window - span + 1) if window else 0
        reach = min(kv.max_seq_len, max(window, span) + page - 1) if window else kv.max_seq_len
        # SM10x loads whole 128-key blocks, even for a padding row with no pages and one sink key.
        self._pad_cols = max(1, REL_BIAS_KEY_BLOCK // page) if use_sm100_kernels(device) else 1
        self._width = -(-reach // page) + self._pad_cols
        self._image = _PlanImage(_image_numel(batch_size, self._width), device, stager)
        self._offsets = np.arange(batch_size + 1, dtype=np.int32) * span

    def plan(self, indptrs: PagedIndptrs) -> torch.Tensor:
        """Stage the bucket's rows, padding rows too. Return their query offsets for select_last_hidden."""
        rows = kernel_rows(indptrs, self._page)._replace(qo_indptr=self._offsets)
        if self._window:
            # As in gather_rows, start at the first visible key's page. An odd 64-token page regroups vLLM's
            # 128-key blocks, changing the summation order and bf16 rounding of P before P @ V for the same
            # visible keys, scale and split count (H200: one bf16 ulp in 5% to 22% of elements, at most 4.9e-4).
            rows = window_rows(rows, self._first_window, self._page)
        self._plan = stage_plan(self._image, rows, self._width, self._pad_cols, self.span, self._width * self._page)
        return self._plan.cu_seqlens_q

    def gather_block(self, store: torch.Tensor, slots: torch.Tensor, kv_len: torch.Tensor, group) -> None:
        """Fill the same rows in a resident step's graph, off this group's table."""
        plan = self._plan
        gather_rows(store, slots, kv_len, group.table, group.ring, self._page, self.span, self._first_window,
                    False, plan.block_table, plan.seqused_k, plan.cu_seqlens_q, pad=self._pad_cols - 1)

    def run(self, q: torch.Tensor, kv_cache_layer: torch.Tensor) -> torch.Tensor:
        if q.shape != self._shape:
            raise ValueError(f"TritonBlockWrapper: query of shape {tuple(q.shape)}, planned for {self._shape}")
        plan = self._plan
        # The SM10x kernel takes a token stride only. A view into a fused QKV projection already fits.
        if q.stride(-1) != 1 or (use_sm100_kernels(q.device) and q.stride(1) != q.shape[2]):
            q = q.contiguous()
        out = q.new_empty(q.shape)
        block_decode_attention(
            q.to(kv_cache_layer.dtype), *kv_planes(kv_cache_layer, self._layout), out,
            block_table=plan.block_table, cache_seqlens=plan.seqused_k, cu_seqlens_q=plan.cu_seqlens_q,
            block=self.span, window=self._window, num_splits=self._splits,
        )
        return out


def _sink_gate(
    out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor | None, gate: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """A prompt kernel's fp32 ``out`` (tokens, heads, D) with its natural-log ``lse`` (heads, tokens) taken through
    the sinks and the gate: with a gate, vLLM's `gate_sink`, which rounds the gated output once, to ``out_dtype``, the
    caller's."""
    if sinks is None:
        return out.to(out_dtype)
    if gate is not None:
        gated = torch.empty(out.shape, dtype=out_dtype, device=out.device)
        gate_sink(out, gate, lse.t(), sinks, gated.view(out.shape[0], -1))
        return gated
    # a sink joins the softmax as one more logit that weighs no value: out * sum / (sum + e^sink)
    return out.mul_(torch.sigmoid(lse.t() - sinks.float()).unsqueeze(-1)).to(out_dtype)


def fa4_prefill(
    fwd, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, plan: _Staged, splits: tuple[int, bool],
    scale: float, window: int, bias_logits: torch.Tensor | None, sinks: torch.Tensor | None,
    gate: torch.Tensor | None, out_dtype: torch.dtype,
) -> torch.Tensor:
    """A prompt or mixed step's rows on tml-fa4's paged forward, as vLLM 01aeb8a calls it
    (vllm/models/inkling2/nvidia/ops/attention.py): the bias already sheared, with ``bias_ex2_emu``, ``splits`` from
    vLLM's plan (`plan_attention`: the split count and whether its scheduler runs), fp32 output and log-sum-exp, then
    the sinks and the gate (`_sink_gate`). ``k_cache`` and ``v_cache`` are a layer's pages' keys and values, strided as
    the pool lays them out (`kv.cache.kv_planes`). A window row's keys start at its table's first page
    (`window_rows`), which the bias was sheared for (`read_rows`). ``q`` is in the pages' dtype, which tml-fa4 takes
    the bias in too."""
    num_splits, use_scheduler = splits
    if bias_logits is not None:
        bias_logits = bias_logits.to(q.dtype)
    out = None if sinks is None else torch.empty(q.shape, dtype=torch.float32, device=q.device)
    out, lse, *_ = fwd(
        q, k_cache, v_cache, bias=bias_logits, bias_ex2_emu=bias_logits is not None,
        cu_seqlens_q=plan.cu_seqlens_q, seqused_k=plan.seqused_k, max_seqlen_q=plan.max_seqlen_q,
        page_table=plan.block_table, softmax_scale=scale, causal=True,
        window_size_left=window - 1 if window else None, window_size_right=0 if window else None,
        pack_gqa=False, num_splits=num_splits, disable_scheduler_metadata=not use_scheduler,
        return_lse=sinks is not None, out=out,
    )
    return _sink_gate(out, lse, sinks, gate, out_dtype)


def triton_prefill(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, plan: _Staged, max_query_len: int, scale: float,
    window: int, bias_logits: torch.Tensor, sinks: torch.Tensor | None, gate: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """A prompt or mixed step's rows on vLLM's Triton kernel, as vLLM 01aeb8a runs it where tml-fa4 doesn't
    (vllm/models/inkling2/nvidia/attention.py ``_fa4_attention``): one split, fp32 output and log-sum-exp
    (``MODE_OUT_LSE``), then the sinks and the gate (`_sink_gate`). Its grid covers ``max_query_len`` queries a row.
    The pages and rows as for `fa4_prefill`; rows that span no tokens launch nothing."""
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
    if max_query_len and plan.seqused_k.shape[0]:
        rel_attention(
            q, k_cache, v_cache, out, lse, bias_logits, block_table=plan.block_table, cache_seqlens=plan.seqused_k,
            cu_seqlens_q=plan.cu_seqlens_q, max_query_len=max_query_len, softmax_scale=scale, window=window,
            num_splits=1, mode=MODE_OUT_LSE,
        )
    return _sink_gate(out, lse, sinks, gate, out_dtype)


class _Kernel(Enum):
    """The kernel a label's rows run on in a step."""
    # tml-fa4 (`fa4_prefill`)
    FA4 = "fa4"
    # vLLM's decode and verify launch (`rel_bias_vllm.rel_decode_attention`)
    DECODE = "decode"
    # vLLM's Triton kernel for prompt steps (`triton_prefill`)
    TRITON = "triton"


class _Plan(NamedTuple):
    """A label's plan of a step: its staged rows, whether each row holds one query, the kernel the rows run on, its
    split (tml-fa4's count and whether its scheduler runs, the others' count), and the most queries a row holds."""
    staged: _Staged
    single: bool
    kernel: _Kernel
    splits: int | tuple[int, bool]
    max_query_len: int


class RelBiasAttentionManager(AttentionManager):
    """See the module docstring. ``position_bias`` is the distances of the bias each read passes,
    ``sinks`` whether it passes sinks, ``output_gate`` whether it passes a gate, which the output
    takes before its one rounding (`rel_bias_vllm`); a read that passes something else is
    refused."""

    # it keeps nothing per request (the pages are the KV resource's)
    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
        *,
        position_bias: int | None,
        sinks: bool,
        output_gate: bool = False,
        sliding_window: int | None = None,
        layers: tuple[int, ...] | None = None,
        sm_scale: float | None = None,
        verify_span: int = 1,
        fa4=None,
        decode: bool = False,
    ):
        """``fa4``: tml-fa4's forward for prompt and mixed steps (`resolve_prefill_backend`), None to run them on
        vLLM's Triton kernel. ``decode``: whether decode and verify steps run on vLLM's decode launch
        (`resolve_decode_kernel`), over a pool of interleaved keys and values."""
        self._fa4 = fa4
        self._decode = decode
        self._kv_cache_name = kv_cache
        # the most queries a row of a verify step holds, its block, which the kernel reads whole off a resident table
        self._verify_span = verify_span
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._scale = kv_config.head_dim ** -0.5 if sm_scale is None else sm_scale
        self._window = 0 if sliding_window is None else sliding_window
        self._position_bias = position_bias
        self._sinks = sinks
        self._gate = output_gate
        # the group of the pool's layers it reads: the group of the layers it declares, else
        # the first, the layers no window is kept for (as `FlashInferManager` picks it)
        groups = kv_config.groups
        self._group_idx = next(g for g, group in enumerate(groups) if layers[0] in group.layers) if layers else 0

        self._cg_images: dict[CGSlotKey, _PlanImage] = {}
        self._eager_images: dict[EagerSlotKey, _PlanImage] = {}
        self._stager = PinnedStager(torch.int32)
        # whether each captured key planned single_query_rows, its kernel and its split, which its replays must plan
        # too, and the most queries a row of its launch covers (`_stage_captured`)
        self._cg_kinds: dict[CGSlotKey, tuple[bool, _Kernel, int | tuple[int, bool], int]] = {}
        # the resident captures (bucket, slot) whose graph fills this attention's plan image (`resident_gather`)
        self._graph_planned: set[tuple[BucketKey, int]] = set()
        self._current_plans: dict[str, _Plan] = {}
        self._preplan_plans: dict[str, _Plan] = {}
        self._preplanned = False

    def resident_refusal(self) -> str | None:
        return None

    def resident_span(self) -> int:
        # the kernel reads a verify block a row off the tables (`resident_gather`)
        return self._verify_span

    def resident_gather(self, step) -> None:
        """Record the fill of the capture's plan image off the KV pool's table of this attention's group; the host
        plans nothing of this attention for the step after, even where another resource's plan stays on the host and
        the pool's plan holds lengths alone. A step that only reads the pool keeps its host plan."""
        pool, stream = self._kv_cache_name, step.streams[self._kv_cache_name]
        if stream.reads:
            step.host_planned = True
            step.host_pages.add(pool)
            return
        key = CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label)
        image, kind = self._cg_images.get(key), self._cg_kinds.get(key)
        if image is None:
            raise ValueError(f"rel_bias attention: resident capture {step.bucket} slot {step.slot} at "
                             f"{stream.label!r} has no plan image; its warm-up plans it first")
        single = kind[0]
        bs, span = step.bucket.bs, stream.span
        if step.bucket.num_tokens != bs * span or (span == 1) != single:
            raise ValueError(f"rel_bias attention: resident capture {step.bucket} appends {span} entries a row, and "
                             f"its plan was captured with single_query_rows={single}")
        group = step.group_tables[pool][self._group_idx]
        if group.page_size != self._page_size:
            raise ValueError(f"rel_bias attention over KV {pool!r}: its group's resident table has {group.page_size}"
                             f"-token pages, and the attention reads {self._page_size}")
        # the views the capture's own plan staged (`stage_plan`), which its forward reads
        staged = staged_views(image, bs, self._row_width(step.bucket.num_tokens), 1, 1, bs * span)
        gather_rows(step.store, step.slots, step.buffers.kv_len[pool], group.table, group.ring, group.page_size, span,
                    self._window, False, staged.block_table, staged.seqused_k, staged.cu_seqlens_q,
                    pad=self._pad_cols)
        step.reads_tables = True
        self._graph_planned.add((step.bucket, step.slot))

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

    @property
    def _pad_cols(self) -> int:
        """The sink pages a row's table holds past its last page: vLLM's decode kernel loads a row's keys a 128-key
        block at a time, which in shorter pages reads the table on to its last block's end."""
        return max(REL_BIAS_KEY_BLOCK // self._page_size - 1, 0)

    def _row_width(self, num_tokens: int) -> int:
        """Columns one row of a captured block table holds: the pages of a stream at its longest, or of
        one row holding all of a packed bucket's tokens (`aiter._row_pages`, at this group's page);
        under a window, the pages its first query's window and the bucket's tokens span, one more for
        where they start in a page; then the sink pages of its last key block (`_pad_cols`)."""
        page = self._page_size
        width = max(-(-self._kv_config.max_seq_len // page), -(-num_tokens // page))
        if self._window:
            width = min(width, -(-(self._window - 1 + num_tokens) // page) + 1)
        return width + self._pad_cols

    def plan(self, step: AttentionStep, ctx: StepContext):
        if ctx.resident is not None and (ctx.slot_lease.bucket, ctx.slot_lease.slot) in self._graph_planned:
            # a replay of its graph, which fills the image off the tables (`resident_gather`)
            return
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
            # a row with no pages (a bucket's padding) holds no keys, as vLLM pads its rows, so no kernel reads its
            # table; `row_kv_lens` gives it a key of the sink page, past which a 128-key block reads on
            rows = rows._replace(kv_lens=np.where(np.diff(rows.kv_indptr) > 0, rows.kv_lens, 0).astype(np.int32))
            if lease is not None:
                single = self._captured_single(rows, lease, ctx.force_prefill)
            else:
                single = single_query_rows(rows.qo_indptr)
            max_q = self._max_query_len(rows, lease, single, step.verify)
            kernel, splits = self._kernel(rows, lease, single or step.verify, max_q)
            if self._window:
                rows = window_rows(rows, self._window, page)
            if lease is not None:
                staged = self._stage_captured(label, rows, lease, (single, kernel, splits, max_q), step.verify)
            else:
                staged = self._stage_eager(label, rows, ctx.slot)
            plans[label] = _Plan(staged, single, kernel, splits, max_q)
        if ctx.is_preplan:
            self._preplan_plans = plans
            self._preplanned = True
        else:
            self._current_plans = plans

    @staticmethod
    def _captured_single(rows: _Rows, lease: SlotLease, force_prefill: bool) -> bool:
        """Whether a captured step plans one query a row: a decode bucket has one token a row; a packed
        bucket's row can hold all of its tokens, even when it has as many rows as tokens and replays mixed
        steps (`force_prefill`)."""
        single = rows.qo_indptr.shape[0] - 1 == lease.bucket.num_tokens and not force_prefill
        if single and not single_query_rows(rows.qo_indptr):
            raise RuntimeError(f"rel_bias attention: decode bucket {lease.bucket} planned a row with more than one "
                               "query token")
        return single

    def _max_query_len(self, rows: _Rows, lease: SlotLease | None, single: bool, verify: bool) -> int:
        """The most queries a row of the step holds: for a captured step, any of its replays' (a verify block, or a
        packed bucket's tokens)."""
        if single:
            return 1
        if lease is not None:
            return self._verify_span if verify else lease.bucket.num_tokens
        return int(np.diff(rows.qo_indptr).max()) if rows.qo_indptr.shape[0] > 1 else 0

    def _kernel(
        self, rows: _Rows, lease: SlotLease | None, decode: bool, max_query_len: int,
    ) -> tuple[_Kernel, int | tuple[int, bool]]:
        """The kernel a label's rows run on, and its split. A ``decode`` or verify step's rows run on vLLM's decode
        launch where it can take them (`plan_decode_attention`), the rest as a prompt step's do: on tml-fa4, else on
        vLLM's Triton kernel in one split. Each split depends on the step's rows and their most queries alone, so a
        captured step's holds for every replay."""
        kv = self._kv_config
        num_rows = rows.qo_indptr.shape[0] - 1
        if decode and self._decode and num_rows:
            splits = plan_decode_attention(bool(self._window), num_rows, max_query_len, kv.num_qo_heads,
                                           kv.num_kv_heads, self._position_bias, self._device)
            if splits:
                return _Kernel.DECODE, splits
        # vLLM's decode kernels read a bias, sinks and a gate on every row and hold up to 64 // group queries of a row,
        # so a read without them, or a longer row, runs as a prompt step does, as in vLLM
        if self._fa4 is not None:
            return _Kernel.FA4, self._fa4_splits(rows, lease)
        return _Kernel.TRITON, 1

    def _fa4_splits(self, rows: _Rows, lease: SlotLease | None) -> tuple[int, bool]:
        """vLLM's split plan for a tml-fa4 launch over ``rows`` (`plan_attention`). A captured step's plan holds for
        every replay, so it plans the bucket's tokens over keys it doesn't know (none): vLLM's answer where that
        answer depends on the bucket alone (a window layer, a launch small enough for the split scheduler), one split
        elsewhere (DECISIONS 13b)."""
        q_lens, kv_lens = np.diff(rows.qo_indptr), rows.kv_lens
        if lease is not None:
            q_lens, kv_lens = np.array([lease.bucket.num_tokens]), np.zeros(1, dtype=np.int64)
        elif not q_lens.any():
            # a label whose rows all span no tokens (the KV pool plans them) launches nothing
            return 1, False
        kv = self._kv_config
        return plan_attention(bool(self._window), q_lens, kv_lens, kv.num_qo_heads, kv.num_kv_heads, self._device)

    def _stage_captured(
        self, label: str, rows, lease: SlotLease, kind: tuple[bool, _Kernel, int | tuple[int, bool], int], verify: bool,
    ) -> _Staged:
        num_rows = rows.qo_indptr.shape[0] - 1
        num_tokens = lease.bucket.num_tokens
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        first = self._cg_kinds.setdefault(key, kind)
        if first[:3] != kind[:3]:
            raise RuntimeError(f"rel_bias attention: bucket {lease.bucket} label {label!r} was captured with "
                               f"(single_query_rows, kernel, splits)={first[:3]} and is now planned with {kind[:3]}")
        longest = int(np.diff(rows.qo_indptr).max()) if num_rows else 0
        # a verify step's row holds its block, which the KV pool keeps a window's pages for at most verify_span of
        # (`PagedKVConfig.keep_window`); the verify adapter checks an eager step's spans, and no replay's
        if verify and longest > self._verify_span:
            raise RuntimeError(f"rel_bias attention: bucket {lease.bucket} label {label!r} plans a verify row of "
                               f"{longest} queries, and a verify block holds 1 to verify_span {self._verify_span}")
        # the queries of a row its launch covers, at least: tml-fa4's grid any of the bucket's (below), the other
        # kernels' the most a row held when it was captured (`_max_query_len`), which no replay's row may pass. Their
        # tiles may cover more (vLLM's Triton kernel rounds 8 queries of 3 query heads up to a tile of 10): a
        # conservative bound, not the grid's
        bound = num_tokens if first[1] is _Kernel.FA4 else first[3]
        if longest > bound:
            raise RuntimeError(f"rel_bias attention: bucket {lease.bucket} label {label!r} plans a row of {longest} "
                               f"queries, and its captured launch covers {bound} a row")
        width = self._row_width(num_tokens)
        numel = _image_numel(num_rows, width)
        image = self._cg_images.get(key)
        if image is None:
            image = self._cg_images[key] = _PlanImage(numel, self._device, self._stager)
        elif image.numel != numel:
            raise RuntimeError(f"rel_bias attention: bucket {lease.bucket} label {label!r} now plans a different "
                               "number of rows than it was captured with")
        # tml-fa4 sizes its grid by the longest row, which in a replay can be any of the bucket's tokens
        return stage_plan(image, rows, width, self._pad_cols, num_tokens, 1)

    def _stage_eager(self, label: str, rows, slot: int) -> _Staged:
        num_rows = rows.qo_indptr.shape[0] - 1
        width = (int(np.diff(rows.kv_indptr).max()) if num_rows else 1) + self._pad_cols
        numel = _image_numel(num_rows, width)
        key = EagerSlotKey(label=label, slot=slot)
        image = self._eager_images.get(key)
        if image is None or image.numel < numel:
            image = self._eager_images[key] = _PlanImage(max(numel, 4096), self._device, self._stager)
        max_q = int(np.diff(rows.qo_indptr).max()) if num_rows else 1
        return stage_plan(image, rows, width, self._pad_cols, max_q, 1)

    def clear_preplan(self):
        # rebind instead of clear, since a consumed preplan dict is the live one
        self._preplanned = False
        self._preplan_plans = {}

    @torch.compiler.disable
    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        plan = self._current_plans.get(label)
        return None if plan is None else plan.staged.cu_seqlens_q

    @torch.compiler.disable
    def read_rows(self, label: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The step's rows on ``label`` as the kernel attends them: ``cu_seqlens_q`` and each row's key count, under a
        window from the row's first page (`window_rows`). A captured step's are its plan buffers."""
        staged = self._current_plans[label].staged
        return staged.cu_seqlens_q, staged.seqused_k

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        layer_idx: int | None = None,
        bias_logits: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # the layer already wrote this step's K/V to the pages (requires_kv_write)
        del k, v, layer_idx
        if label is None:
            label = self._default_label
        declared = self._position_bias
        tokens, heads, head_dim = q.shape
        kv = self._kv_config
        # the plan tiles and splits the pool's heads (`_kernel`), and every kernel reads q's heads and channels by the
        # pages': a query of other heads leaves heads unwritten or reads past q, one of other channels reads past a page
        if (heads, head_dim) != (kv.num_qo_heads, kv.head_dim) or q.stride(2) != 1:
            raise ValueError(f"attention {self._resource_key!r} reads a pool of {kv.num_qo_heads} query heads of "
                             f"{kv.head_dim} channels, and the read passes q {tuple(q.shape)}, not [{tokens}, "
                             f"{kv.num_qo_heads}, {kv.head_dim}], or one whose channels aren't contiguous")
        if (bias_logits is None) != (declared is None):
            raise ValueError(f"attention {self._resource_key!r} declares position_bias={declared}, and the read "
                             f"{'passes none' if bias_logits is None else 'passes bias_logits'}")
        # the kernels read the sheared bias at this shape (`rel_bias_reference.bias_columns`) and check only its strides
        if declared is not None and bias_logits.shape != (tokens + 128, heads, declared + 256):
            raise ValueError(f"attention {self._resource_key!r} declares position_bias={declared} distances, and the "
                             f"read passes bias_logits {tuple(bias_logits.shape)}, not [{tokens} + 128, {heads}, "
                             f"{declared + 256}]")
        if (sinks is None) == self._sinks:
            raise ValueError(f"attention {self._resource_key!r} declares sinks={self._sinks}, and the read "
                             f"{'passes none' if sinks is None else 'passes them'}")
        if (gate is None) == self._gate:
            raise ValueError(f"attention {self._resource_key!r} declares output_gate={self._gate}, and the read "
                             f"{'passes none' if gate is None else 'passes one'}")
        # every kernel launches over q's tokens and heads, so the sinks and the gate must name each of them once; vLLM's
        # gated epilogues (`rel_bias_vllm`) read the sinks' heads and the gate's channels contiguous
        if sinks is not None and sinks.shape != (tokens, heads):
            raise ValueError(f"attention {self._resource_key!r}: the read passes sinks {tuple(sinks.shape)}, not "
                             f"[{tokens}, {heads}]")
        if gate is not None and (gate.shape != (tokens, heads * head_dim) or gate.stride(-1) != 1
                                 or sinks.stride(-1) != 1):
            raise ValueError(f"attention {self._resource_key!r}: the read passes a gate {tuple(gate.shape)}, not "
                             f"[{tokens}, {heads * head_dim}], or a gate or sinks whose last axis isn't contiguous")
        return self._attend(q, label, kv_cache_layer, bias_logits, sinks, gate)

    @torch.compiler.disable
    def _attend(self, q, label, kv_cache_layer, bias_logits, sinks, gate) -> torch.Tensor:
        plan = self._current_plans[label]
        staged = plan.staged
        assert q.shape[0] >= staged.num_tokens, (
            f"rel_bias attention: q has {q.shape[0]} tokens, the plan covers {staged.num_tokens}"
        )
        # q in the pages' dtype, the output in the caller's, which the epilogue rounds to once
        qk = q if q.dtype == self._dtype else q.to(self._dtype)
        k_cache, v_cache = kv_planes(kv_cache_layer, self._kv_config.layout)
        if plan.kernel is _Kernel.FA4:
            return fa4_prefill(self._fa4, qk, k_cache, v_cache, staged, plan.splits, self._scale, self._window,
                               bias_logits, sinks, gate, q.dtype)
        if plan.kernel is _Kernel.TRITON:
            return triton_prefill(qk, k_cache, v_cache, staged, plan.max_query_len, self._scale, self._window,
                                  bias_logits, sinks, gate, q.dtype)
        if qk.shape[1] > 1 and qk.stride(1) != qk.shape[2] and use_sm100_kernels(qk.device):
            # vLLM's SM100 decode kernel reads a token's query heads head_dim apart, as vLLM's prologue writes them;
            # its Triton kernel takes q's strides
            qk = qk.contiguous()
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        rel_decode_attention(
            qk, k_cache, v_cache, bias_logits, gate, sinks, out, block_table=staged.block_table,
            cache_seqlens=staged.seqused_k, cu_seqlens_q=staged.cu_seqlens_q, max_query_len=plan.max_query_len,
            softmax_scale=self._scale, is_local=bool(self._window), num_splits=plan.splits,
        )
        return out
