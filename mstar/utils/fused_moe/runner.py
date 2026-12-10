"""Fused MoE entry point: plan permute, two GEMMs, activation, reduce.

Drop-in replacement for
:func:`mstar.model.components.moe.dispatch_experts_fused` for bf16 /
fp16 routed-expert dispatch (:func:`fused_experts`) and for GLM-5.2's
fp8-resident experts (:func:`fused_experts_fp8`). The shared expert (when
present) stays outside and the router stays outside — these functions
handle only the gate_up GEMM, SwiGLU, down GEMM, and weighted sum over top-k.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import triton.language as tl

from mstar.platforms import current_platform
from mstar.utils.fused_moe import align
from mstar.utils.fused_moe.align import moe_align_block_size
from mstar.utils.fused_moe.kernels import (
    act_and_mul_quant_fp8,
    act_and_mul_triton,
    get_config,
    get_default_config,
    invoke_fused_moe_kernel,
    invoke_fused_moe_kernel_fp8_w8a8,
    moe_sum_reduce_triton,
)
from mstar.utils.quant_fp8 import FP8_DTYPE, per_token_group_quant_fp8

if TYPE_CHECKING:
    from mstar.model.components.moe import ExpertsLora


class MoeAlignment(NamedTuple):
    """``moe_align_block_size``'s output and the ``BLOCK_SIZE_M`` it aligned to."""

    sorted_token_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_padded: torch.Tensor
    block_m: int


def moe_block_m(num_tokens: int, w1: torch.Tensor, top_k: int) -> int:
    """``BLOCK_SIZE_M`` that :func:`fused_experts` aligns to for this batch."""
    experts, two_inter, hidden = w1.shape
    config, _ = get_config(M=num_tokens, E=experts, N=two_inter, K=hidden, top_k=top_k,
                           dtype=w1.dtype, device=w1.device)
    return config["BLOCK_SIZE_M"]


def _align_ids(topk_ids: torch.Tensor) -> torch.Tensor:
    """``topk_ids`` as ``moe_align_block_size`` reads them: int32 or int64 as they come (a
    router's int64 ids need no cast kernel), any other integer type cast to int32."""
    if topk_ids.dtype not in (torch.int32, torch.int64):
        topk_ids = topk_ids.to(torch.int32)
    return topk_ids.contiguous()


def tl_compute_type(dtype: torch.dtype) -> tl.dtype:
    """The Triton dtype the fused-MoE kernel stores its output in, for inputs in ``dtype``."""
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    raise ValueError(f"fused_experts: unsupported dtype {dtype}; use bf16 or fp16")


def runs_per_pair(
    hidden_states: torch.Tensor, w1: torch.Tensor, top_k: int, activation: str = "silu",
    skip_invalid: bool = False,
) -> bool:
    """Whether ``fused_experts``, given no alignment and no LoRA, runs this batch as per-pair
    GEMVs, which read none: a caller that could precompute one has no use for it then. Up to
    the ``moe_decode`` entry's crossover for these experts on this GPU (``decode.routed_tuning``)."""
    if skip_invalid or activation != "silu" or not hidden_states.is_cuda \
            or not current_platform.is_cuda():
        return False
    # imported here: it needs triton's CUDA extras, which CPU hosts may lack. Its per-pair
    # tiles target NVIDIA GPUs, so ROCm keeps the grouped path.
    from mstar.utils.fused_moe import decode

    tuning = decode.routed_tuning(hidden_states, w1, top_k)
    return hidden_states.shape[0] <= tuning.pair_max_tokens and decode.routed_fits(
        w1.shape[2], w1.shape[1] // 2, tuning)


def fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    reduce_results: bool = True,
    skip_invalid: bool = False,
    alignment: MoeAlignment | None = None,
    lora: "ExpertsLora | None" = None,
    softcaps: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Grouped-GEMM Triton MoE dispatch.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Shape ``(tokens, hidden)``, bf16/fp16, contiguous.
    w1 : torch.Tensor
        Fused gate+up projection weights, shape
        ``(num_experts, 2 * moe_intermediate_size, hidden)``.  Matches the
        ``experts.gate_up_proj`` parameter the WeightConverter already
        produces in :mod:`mstar.model.qwen3_omni.qwen3_omni_model`.
    w2 : torch.Tensor
        Down projection weights, shape
        ``(num_experts, hidden, moe_intermediate_size)``.  Matches
        ``experts.down_proj``.
    topk_weights : torch.Tensor
        ``(tokens, top_k)``, routing probabilities (possibly
        renormalized).  Dtype matches ``hidden_states``.
    topk_ids : torch.Tensor
        ``(tokens, top_k)`` int32 or int64, read as they are; any other integer type is cast to int32.
    activation : str
        ``"silu"`` (default) or ``"gelu"``.  Qwen3-Omni always uses silu.
    reduce_results : bool
        If True (default), sum-reduce over the top-k dimension and return
        ``(tokens, hidden)``. If False, skip the sum-reduce and return
        ``(tokens, top_k, hidden)`` — the caller is responsible for the
        reduce (e.g. after an all-reduce for TP).
    skip_invalid : bool
        Set when ``topk_ids`` may hold ids ``>= num_experts`` (the EP
        sentinel for experts another rank owns). Those slots skip both GEMMs
        and contribute zeros, at the cost of one memset of the output cache.
    alignment : MoeAlignment, optional
        Precomputed alignment of ``topk_ids``. Its ``block_m`` must be
        :func:`moe_block_m` for this shape. Computed here when omitted.
    lora : ExpertsLora, optional
        Per-request LoRA deltas on the experts, added to the gate+up GEMM's
        output before the activation and to the down GEMM's (weighted)
        output before the top-k sum. None when the layer has none bound.
    softcaps : tuple[float, float], optional
        ``(gate, up)`` caps of the softcapped SwiGLU, on either path: the
        per-pair GEMVs' activation (``decode.routed_experts``) up to the
        ``moe_decode`` entry's crossover, ``act_and_mul_kernel`` past it.

    Returns
    -------
    torch.Tensor
        Shape ``(tokens, hidden)`` if ``reduce_results`` else
        ``(tokens, top_k, hidden)``.
    """
    if alignment is None and lora is None:
        return torch.ops.mstar.fused_experts(
            hidden_states, w1, w2, topk_weights, topk_ids,
            activation, reduce_results, skip_invalid,
            None if softcaps is None else [float(softcaps[0]), float(softcaps[1])],
        )
    return _fused_experts_impl(
        hidden_states, w1, w2, topk_weights, topk_ids,
        activation=activation, reduce_results=reduce_results, skip_invalid=skip_invalid,
        alignment=alignment, lora=lora, softcaps=softcaps,
    )


# One opaque op to dynamo: traced inline, the launch path's tile lookup, per-pair crossover and
# 4 Triton kernels break or fail on symbolic token counts (matching `mstar::fused_experts_fp8`).
@torch.library.custom_op("mstar::fused_experts", mutates_args=())
def _fused_experts_op(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str,
    reduce_results: bool,
    skip_invalid: bool,
    softcaps: list[float] | None,
) -> torch.Tensor:
    return _fused_experts_impl(
        hidden_states, w1, w2, topk_weights, topk_ids,
        activation=activation, reduce_results=reduce_results, skip_invalid=skip_invalid,
        softcaps=None if softcaps is None else (softcaps[0], softcaps[1]),
    )


@_fused_experts_op.register_fake
def _(hidden_states, w1, w2, topk_weights, topk_ids, activation, reduce_results, skip_invalid, softcaps):
    tokens, hidden = hidden_states.shape
    if reduce_results:
        return hidden_states.new_empty((tokens, hidden))
    return hidden_states.new_empty((tokens, topk_ids.shape[1], hidden))


def _fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
    reduce_results: bool = True,
    skip_invalid: bool = False,
    alignment: MoeAlignment | None = None,
    lora: "ExpertsLora | None" = None,
    softcaps: tuple[float, float] | None = None,
) -> torch.Tensor:
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert w1.is_contiguous(), "w1 must be contiguous"
    assert w2.is_contiguous(), "w2 must be contiguous"
    assert hidden_states.dim() == 2
    assert topk_weights.shape == topk_ids.shape
    assert hidden_states.dtype in (torch.bfloat16, torch.float16)

    num_tokens, hidden = hidden_states.shape
    E, two_inter, k_in = w1.shape
    assert k_in == hidden, f"w1 last dim {k_in} != hidden {hidden}"
    _, w2_hidden, inter = w2.shape
    assert w2_hidden == hidden, f"w2 dim[1] {w2_hidden} != hidden {hidden}"
    assert two_inter == 2 * inter, f"w1 dim[1] {two_inter} != 2 * w2 dim[2] {2 * inter}"

    top_k = topk_ids.shape[1]
    topk_ids = _align_ids(topk_ids)
    topk_weights = topk_weights.contiguous()
    if alignment is None and lora is None and runs_per_pair(hidden_states, w1, top_k, activation, skip_invalid):
        from mstar.utils.fused_moe import decode

        # At a few tokens each expert's GEMM tile is mostly padding rows: per-pair GEMVs
        # read the same weights without the sort, the padding or a separate SwiGLU and sum.
        # LoRA deltas join the grouped GEMMs' outputs, which this path has none of.
        return decode.routed_experts(hidden_states, w1, w2, topk_weights, topk_ids,
                                     reduce=reduce_results, softcaps=softcaps)

    # tuned launch options must reach a compiled launch as constants, and the alignment's torch
    # fallback breaks the graph before it, so a compiled call without the CUDA op runs the default
    # tiles. K is the weights' (static under any compile), not the activations'.
    tuned = alignment is not None or not torch.compiler.is_compiling() or align._cuda_op_available()
    config, down_config = get_config(M=num_tokens, E=E, N=two_inter, K=k_in, top_k=top_k,
                                     dtype=hidden_states.dtype, device=hidden_states.device, tuned=tuned)
    compute_type = tl_compute_type(hidden_states.dtype)

    # 1. Token permute + per-expert block alignment.
    block_m = config["BLOCK_SIZE_M"]
    if alignment is None:
        alignment = MoeAlignment(*moe_align_block_size(topk_ids, block_m, E), block_m)
    assert alignment.block_m == block_m, f"alignment uses BLOCK_SIZE_M={alignment.block_m}, config {block_m}"
    sorted_token_ids, expert_ids, num_tokens_post_padded, _ = alignment

    # 2. Scratch buffers (all sized from static inputs -- no data-dependent shapes).
    m_topk = num_tokens * top_k
    cache1 = torch.empty(
        (m_topk, two_inter),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    cache2 = torch.empty(
        (m_topk, inter),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    # Skipped slots are never written by GEMM 2, so they must start at zero.
    cache3 = (torch.zeros if skip_invalid else torch.empty)(
        (num_tokens, top_k, hidden),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    # 3. Gate+up GEMM: cache1[slot] = hidden[slot // top_k] @ w1[expert].T
    invoke_fused_moe_kernel(
        A=hidden_states,
        B=w1,
        C=cache1,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=False,
        top_k=top_k,
        config=config,
        compute_type=compute_type,
    )
    if lora is not None:
        lora.gate_up_(hidden_states, cache1)

    # 4. SwiGLU: cache2[slot] = silu(gate) * up
    act_and_mul_triton(cache1, cache2, activation=activation, softcaps=softcaps)

    # 5. Down GEMM (weighted): cache3[slot] = topk_weight[slot] * (cache2[slot] @ w2[expert].T)
    # top_k=1 for this GEMM so the kernel's offs_token // top_k is identity
    # -- it reads cache2 rows directly instead of the (slot // top_k)-th source row.
    invoke_fused_moe_kernel(
        A=cache2,
        B=w2,
        C=cache3.view(m_topk, hidden),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=True,
        top_k=1,
        config=down_config,
        compute_type=compute_type,
    )
    if lora is not None:
        lora.down_(cache2, cache3.view(m_topk, hidden), topk_weights)

    # 6. Sum over the top-k slots -> (tokens, hidden).
    if not reduce_results:
        return cache3
    output = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(cache3, output, routed_scaling_factor=1.0)
    return output


def fused_experts_fp8(
    hidden_states: torch.Tensor,
    w1_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    w1_scale_inv: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    activation: str = "silu",
    reduce_results: bool = True,
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Grouped-GEMM MoE dispatch for block-scaled FP8 experts (W8A8).

    FP8 twin of :func:`fused_experts` for GLM-5.2's fp8-resident routed
    experts: weights stay e4m3 (the uint8 containers are re-viewed here) and
    activations are quantized per-token per-``block_size[1]``-group on the
    fly, so both GEMMs run fp8 x fp8 with fp32 accumulation.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Shape ``(tokens, hidden)``, bf16/fp16, contiguous.
    w1_fp8 : torch.Tensor
        Fused gate+up weights, shape ``(num_experts, 2 * inter, hidden)``,
        e4m3 or its uint8 byte view (the model's ``experts.gate_up_proj_fp8``).
    w2_fp8 : torch.Tensor
        Down weights, shape ``(num_experts, hidden, inter)``
        (``experts.down_proj_fp8``).
    w1_scale_inv, w2_scale_inv : torch.Tensor
        fp32 block scales, shape ``(E, ceil(N/block_n), ceil(K/block_k))``
        per weight, in the checkpoint's multiply-back convention
        (dequant = w * scale) -- ``experts.*_scale_inv``.
    topk_weights, topk_ids : torch.Tensor
        Router output, shapes ``(tokens, top_k)``; weights fp32 or
        ``hidden_states.dtype`` (the kernel scales in fp32 either way).
    block_size : tuple[int, int]
        ``(block_n, block_k)`` weight scale blocks.  ``block_k`` doubles as
        the activation quant group and the kernel's ``BLOCK_SIZE_K``, so
        both GEMM contraction dims must be multiples of it.
    activation, reduce_results
        As in :func:`fused_experts`.

    Returns
    -------
    torch.Tensor
        Shape ``(tokens, hidden)`` in ``hidden_states.dtype`` if
        ``reduce_results`` else ``(tokens, top_k, hidden)``.
    """
    return torch.ops.mstar.fused_experts_fp8(
        hidden_states, w1_fp8, w2_fp8, w1_scale_inv, w2_scale_inv, topk_weights, topk_ids,
        list(block_size), activation, reduce_results, swiglu_limit,
    )


# One opaque op to dynamo: traced inline, the launch path's host logic breaks
# the graph (and fails outright on a symbolic token count in some torch versions).
@torch.library.custom_op("mstar::fused_experts_fp8", mutates_args=())
def _fused_experts_fp8_op(
    hidden_states: torch.Tensor,
    w1_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    w1_scale_inv: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    block_size: list[int],
    activation: str,
    reduce_results: bool,
    swiglu_limit: float | None,
) -> torch.Tensor:
    return _fused_experts_fp8_impl(
        hidden_states, w1_fp8, w2_fp8, w1_scale_inv, w2_scale_inv, topk_weights, topk_ids,
        tuple(block_size), activation, reduce_results, swiglu_limit,
    )


@_fused_experts_fp8_op.register_fake
def _(hidden_states, w1_fp8, w2_fp8, w1_scale_inv, w2_scale_inv, topk_weights, topk_ids,
      block_size, activation, reduce_results, swiglu_limit):
    if reduce_results:
        return torch.empty_like(hidden_states)
    tokens, hidden = hidden_states.shape
    return hidden_states.new_empty((tokens, topk_ids.shape[1], hidden))


def _fused_experts_fp8_impl(
    hidden_states: torch.Tensor,
    w1_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    w1_scale_inv: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    block_size: tuple[int, int],
    activation: str,
    reduce_results: bool,
    swiglu_limit: float | None,
) -> torch.Tensor:
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert hidden_states.dim() == 2
    assert topk_weights.shape == topk_ids.shape
    assert hidden_states.dtype in (torch.bfloat16, torch.float16)

    block_n, block_k = block_size
    num_tokens, hidden = hidden_states.shape
    w1 = w1_fp8.view(FP8_DTYPE) if w1_fp8.dtype == torch.uint8 else w1_fp8
    w2 = w2_fp8.view(FP8_DTYPE) if w2_fp8.dtype == torch.uint8 else w2_fp8
    assert w1.dtype == FP8_DTYPE and w2.dtype == FP8_DTYPE, "weights must be e4m3 or its uint8 view"
    assert w1.is_contiguous(), "w1 must be contiguous"
    assert w2.is_contiguous(), "w2 must be contiguous"
    E, two_inter, k_in = w1.shape
    assert k_in == hidden, f"w1 last dim {k_in} != hidden {hidden}"
    _, w2_hidden, inter = w2.shape
    assert w2_hidden == hidden, f"w2 dim[1] {w2_hidden} != hidden {hidden}"
    assert two_inter == 2 * inter, f"w1 dim[1] {two_inter} != 2 * w2 dim[2] {2 * inter}"
    # Both contraction dims are activation-quantized in whole K-groups.
    assert hidden % block_k == 0 and inter % block_k == 0, (
        f"hidden {hidden} and inter {inter} must be multiples of block_k {block_k}"
    )
    expect1 = (E, -(-two_inter // block_n), hidden // block_k)
    expect2 = (E, -(-hidden // block_n), inter // block_k)
    assert tuple(w1_scale_inv.shape) == expect1, f"w1_scale_inv {tuple(w1_scale_inv.shape)} != {expect1}"
    assert tuple(w2_scale_inv.shape) == expect2, f"w2_scale_inv {tuple(w2_scale_inv.shape)} != {expect2}"

    top_k = topk_ids.shape[1]
    topk_ids = _align_ids(topk_ids)
    topk_weights = topk_weights.contiguous()

    config = get_default_config(M=num_tokens, E=E, N=two_inter, K=hidden, top_k=top_k)
    # The per-K-tile rescale in the kernel is exact only when each K tile is
    # exactly one quant group, so the shape-picked BLOCK_SIZE_K is overridden.
    config["BLOCK_SIZE_K"] = block_k
    # get_default_config ignores N, so the down GEMM (N=hidden) would inherit
    # the gate/up tiles; at decode shapes each launch gets its own
    # sweep-picked tiles instead (benchmark/glm52/bench_fused_moe_config.py).
    config_down = dict(config)
    if num_tokens <= 16:
        config.update(BLOCK_SIZE_N=64, GROUP_SIZE_M=8, num_warps=4, num_stages=5)
        config_down.update(BLOCK_SIZE_N=128, GROUP_SIZE_M=1, num_warps=4, num_stages=2)
    else:
        # The usual block-fp8 tile defaults. BLOCK_SIZE_M stays shape-picked: both
        # launches read the same alignment, so it must match across them.
        config.update(BLOCK_SIZE_N=128, GROUP_SIZE_M=32, num_warps=4, num_stages=3)
        config_down = dict(config)
    compute_type = tl_compute_type(hidden_states.dtype)

    # 1. Token permute + per-expert block alignment.
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(topk_ids, config["BLOCK_SIZE_M"], E)

    # 2. Scratch buffers (all sized from static inputs -- no data-dependent shapes).
    m_topk = num_tokens * top_k
    cache1 = torch.empty(
        (m_topk, two_inter),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    cache3 = torch.empty(
        (num_tokens, top_k, hidden),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    # 3. Gate+up GEMM on quantized activations.
    a_q, a_s = per_token_group_quant_fp8(hidden_states, block_k)
    invoke_fused_moe_kernel_fp8_w8a8(
        A=a_q,
        B=w1,
        C=cache1,
        A_scale=a_s,
        B_scale=w1_scale_inv,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=False,
        top_k=top_k,
        config=config,
        compute_type=compute_type,
        block_shape=block_size,
    )

    # 4. SwiGLU in bf16, requantized for GEMM-2 in the same kernel.
    a2_q, a2_s = act_and_mul_quant_fp8(cache1, block_k, activation=activation, swiglu_limit=swiglu_limit)

    # 5. Down GEMM (weighted); top_k=1 exactly as in fused_experts so the
    # kernel reads intermediate rows (and their scales) by slot index.
    invoke_fused_moe_kernel_fp8_w8a8(
        A=a2_q,
        B=w2,
        C=cache3.view(m_topk, hidden),
        A_scale=a2_s,
        B_scale=w2_scale_inv,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=True,
        top_k=1,
        config=config_down,
        compute_type=compute_type,
        block_shape=block_size,
    )

    # 6. Sum over the top-k slots -> (tokens, hidden).
    if not reduce_results:
        return cache3
    output = torch.empty_like(hidden_states)
    moe_sum_reduce_triton(cache3, output, routed_scaling_factor=1.0)
    return output
