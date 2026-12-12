"""Triton kernels for fused MoE dispatch.

Ported from sglang's ``fused_moe_triton_kernels.py`` and
``fused_moe_triton_config.py`` (Apache-2.0).  The int8 / int4 quantization
branches and the TMA / swap_ab / fused-all-reduce / expert-parallel paths
are stripped; the block-scale fp8_w8a8 branch is kept for GLM-5.2's
fp8-resident experts.

The kernels mirror sglang's layout:

* :func:`fused_moe_kernel` -- grouped GEMM; the same kernel is used for
  both the gate+up GEMM and the down GEMM.
* :func:`fused_moe_kernel_fp8_w8a8` -- the same grouped GEMM with
  in-kernel block-scale rescale for e4m3 weights and activations.
* :func:`act_and_mul_kernel` -- per-slot SwiGLU activation on the
  ``(M*topk, 2*inter)`` intermediate.
* :func:`moe_sum_reduce_kernel` -- weight-free sum over the top-k
  dimension of the ``(M, topk, hidden)`` down-GEMM output.

The Python wrappers :func:`invoke_fused_moe_kernel`,
:func:`invoke_fused_moe_kernel_fp8_w8a8`, :func:`act_and_mul_triton`,
:func:`moe_sum_reduce_triton` set up launch grids and keep the
Triton-specific boilerplate out of the runner.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import triton
import triton.language as tl
from packaging.version import Version

from mstar.kernels import Impl, KernelOp, TableEntry, Target, Tolerance, register
from mstar.kernels.registry import on_reset
from mstar.platforms import current_platform
from mstar.utils.quant_fp8 import FP8_DTYPE

# ---------------------------------------------------------------------------
# Main grouped-GEMM kernel (used for both gate_up and down projections)
# ---------------------------------------------------------------------------


@triton.jit
def fused_moe_kernel(
    # Pointers
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    # Strides
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    # Block sizes (compile-time)
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    even_Ks: tl.constexpr,
    ACCUMULATE: tl.constexpr,
):
    """Compute one ``[BLOCK_SIZE_M, BLOCK_SIZE_N]`` tile of the MoE output.

    ``A`` holds the input rows (``M`` rows, ``K`` cols); at the first GEMM
    ``A`` is the hidden states tensor and at the second GEMM it is the
    SwiGLU intermediate.  ``B`` is the stacked expert weight tensor of
    shape ``(E, N, K)``.  ``C`` is the output cache of shape
    ``(M*topk, N)``.

    Tokens are permuted into expert-aligned blocks by
    ``moe_align_block_size`` before the launch.  ``sorted_token_ids``
    holds the permuted slot indices (< ``num_valid_tokens`` for real
    tokens, >= for padding) and ``expert_ids`` maps each ``BLOCK_SIZE_M``
    block to the expert index.

    ``ACCUMULATE`` adds the tile into ``C`` instead of overwriting it (a
    LoRA delta onto a base GEMM's output).
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Skip blocks past the padded token count entirely.
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    # offs_token // top_k recovers the source row in A for (token, slot) pairs.
    # For the second GEMM we pass top_k=1 so the divide is a no-op and the
    # kernel reads intermediate-cache rows directly.
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_SIZE_K):
        if even_Ks:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k_start),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k_start, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if ACCUMULATE:
        accumulator += tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
    accumulator = accumulator.to(compute_type)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel_fp8_w8a8(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    even_Ks: tl.constexpr,
):
    """Fused MoE tile for block-scaled FP8 W8A8 (sglang's fp8_w8a8 branch).

    ``A`` is e4m3 with per-token per-``group_k`` fp32 scales of shape
    ``(M, K // group_k)``; ``B`` is e4m3 ``(E, N, K)`` with fp32
    ``weight_scale_inv`` blocks ``(E, ceil(N/group_n), ceil(K/group_k))``
    (dequant = value * scale).  The fp8 dot accumulates in fp32 and each K
    tile is rescaled with ``a_scale[:, None] * b_scale[None, :]`` -- exact
    only when the tile lies inside one quant group, hence the static assert.
    """
    tl.static_assert(BLOCK_SIZE_K == group_k, "K tiles must cover exactly one quant group")

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    # A scales are per source row (same offs_token // top_k as the A loads);
    # B scales are per output-column group.  The K-group index advances with
    # the loop below.
    a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
    offs_bsn = offs_bn // group_n
    b_scale_ptrs = b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_SIZE_K):
        if even_Ks:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k_start),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k_start, other=0.0)
        offs_ks = k_start // group_k
        a_scale = tl.load(a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0)
        b_scale = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
        accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _grid_rows(sorted_token_ids: torch.Tensor, topk_ids: torch.Tensor, block_m: int) -> int:
    """Rows of the M grid: the padded slot count, clamped for small batches.

    ``moe_align_block_size`` sizes ``sorted_token_ids`` for the worst case
    (one partial tile per expert), but each (token, expert) slot opens at
    most one partial tile, so ``topk_ids.numel() * block_m`` slots always
    cover ``num_tokens_post_padded``.  The value is also the kernel's ``EM``
    argument: the pid swizzle must see the row count the grid was sized from.
    """
    return min(sorted_token_ids.shape[0], topk_ids.numel() * block_m)


# Triton's HIP compiler options, which an AMD GPU's moe_gemm rows carry (the sweep tunes them).
HIP_OPTIONS = ("waves_per_eu", "matrix_instr_nonkdim", "kpack")
# The ones every launch drops, because a compiled launch would lose them: before torch 2.12,
# Inductor never passes kpack on to triton.compile (_create_compile_options in
# torch/_inductor/runtime/triton_heuristics.py), so a compiled launch would run kpack 1 where an
# eager one ran the row's. Dropped from both, the two run one kernel; the sweep doesn't search it.
DROPPED_HIP_OPTIONS = ("kpack",) if Version(torch.__version__) < Version("2.12") else ()
_LAUNCH_OPTIONS = ("num_warps", "num_stages", *HIP_OPTIONS)
# What Triton's HIP backend compiles a launch without warps or stages with (HIPOptions)
_HIP_WARPS, _HIP_STAGES = 4, 2
_OPTION_KERNELS: dict[tuple, Any] = {}


# Inductor drops launch-time HIP options from any Triton kernel it traces, not this one alone, but
# fused_moe_kernel is the only kernel whose rows carry them today, so the helper, the option names
# and the kpack gate live with it. Once a second op's rows carry HIP options (moe_decode's, say),
# they move to mstar/platforms/compile.py as one helper that takes the kernel, and both launch it.
@torch.compiler.assume_constant_result
def _with_launch_options(options: tuple) -> Any:
    """:func:`fused_moe_kernel` under a one-config ``triton.autotune`` that carries ``options``, a
    row's ``(name, value)`` launch options with HIP options among them. Passed at a traced launch,
    the HIP options are lost: dynamo moves the warps and stages into a config of its own, and
    Inductor passes on only the kernel's arguments. On HIP, Inductor gives ``triton.compile`` the
    HIP options of a config's kwargs (kpack from torch 2.12: :data:`DROPPED_HIP_OPTIONS`). A row
    without warps or stages gets the HIP backend's, as an eager launch of it would
    (``triton.Config``'s own default is 3 stages). One wrapper per set of options, a constant to
    dynamo."""
    if options not in _OPTION_KERNELS:
        opts = dict(options)
        config = triton.Config({name: opts[name] for name in HIP_OPTIONS if name in opts},
                               num_warps=opts.get("num_warps", _HIP_WARPS),
                               num_stages=opts.get("num_stages", _HIP_STAGES))
        _OPTION_KERNELS[options] = triton.autotune(configs=[config], key=[])(fused_moe_kernel)
    return _OPTION_KERNELS[options]


def invoke_fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: Dict[str, Any],
    compute_type: tl.dtype,
    accumulate: bool = False,
) -> None:
    """Launch :func:`fused_moe_kernel` with the right grid size.

    Parameters
    ----------
    A : torch.Tensor
        Input tensor, shape ``(M, K)`` (hidden states or SwiGLU intermediate).
    B : torch.Tensor
        Stacked expert weights, shape ``(E, N, K)``.
    C : torch.Tensor
        Output buffer, shape ``(M*topk, N)`` for GEMM-1 or reshape-viewed
        ``(M*topk, hidden)`` for GEMM-2.
    topk_weights, topk_ids : torch.Tensor
        Router output, shapes ``(M, top_k)``.  ``topk_ids`` int32 or int64.
    sorted_token_ids, expert_ids, num_tokens_post_padded : torch.Tensor
        Outputs of :func:`moe_align_block_size`.
    mul_routed_weight : bool
        If ``True``, multiply the accumulator by ``topk_weights`` before
        writing -- used for the down GEMM to fold the routing weight into
        the output rows that ``moe_sum_reduce_triton`` then sums.
    top_k : int
        ``topk`` for GEMM-1; pass ``1`` for GEMM-2 so the in-kernel
        ``offs_token // top_k`` becomes an identity.
    config : dict
        Tile sizes and launch options (on AMD, HIP options among them); a table row, or the output
        of :func:`get_default_config`.
    compute_type : triton.language.dtype
        Dtype for the accumulator store.
    accumulate : bool
        Add into ``C`` rather than overwrite it.
    """
    assert topk_weights.stride(1) == 1
    assert sorted_token_ids.stride(0) == 1

    EM = _grid_rows(sorted_token_ids, topk_ids, config["BLOCK_SIZE_M"])

    def grid(META):
        return (
            triton.cdiv(EM, META["BLOCK_SIZE_M"])
            * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
        )

    K = B.shape[2]
    even_Ks = (K % config["BLOCK_SIZE_K"]) == 0
    kernel = fused_moe_kernel
    if any([name in config for name in HIP_OPTIONS]):
        kernel = _with_launch_options(tuple([(name, config[name]) for name in _LAUNCH_OPTIONS
                                             if name in config and name not in DROPPED_HIP_OPTIONS]))
        config = {name: value for name, value in config.items() if name not in _LAUNCH_OPTIONS}
    kernel[grid](
        A,
        B,
        C,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.shape[1],
        K,
        EM,
        topk_ids.numel(),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(-2),
        C.stride(-1),
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        even_Ks=even_Ks,
        ACCUMULATE=accumulate,
        **config,
    )


def invoke_fused_moe_kernel_fp8_w8a8(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: Dict[str, Any],
    compute_type: tl.dtype,
    block_shape: tuple[int, int],
) -> None:
    """Launch the block-scaled FP8 W8A8 MoE kernel.

    ``A`` and ``B`` must already be e4m3 (the runner re-views the uint8
    weight containers).  ``block_shape`` is ``(group_n, group_k)``;
    ``config["BLOCK_SIZE_K"]`` must equal ``group_k`` so the per-K-tile
    rescale is exact.
    """
    assert topk_weights.stride(1) == 1
    assert sorted_token_ids.stride(0) == 1
    assert A.dtype == FP8_DTYPE and B.dtype == FP8_DTYPE
    assert A_scale.dtype == torch.float32 and B_scale.dtype == torch.float32

    group_n, group_k = block_shape
    assert config["BLOCK_SIZE_K"] == group_k, "per-K-tile rescale needs BLOCK_SIZE_K == group_k"

    N = B.shape[1]
    K = B.shape[2]
    EM = _grid_rows(sorted_token_ids, topk_ids, config["BLOCK_SIZE_M"])

    def grid(META):
        return (
            triton.cdiv(EM, META["BLOCK_SIZE_M"])
            * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    even_Ks = (K % config["BLOCK_SIZE_K"]) == 0

    fused_moe_kernel_fp8_w8a8[grid](
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        topk_ids.numel(),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(-2),
        C.stride(-1),
        A_scale.stride(0),
        A_scale.stride(1),
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        group_n=group_n,
        group_k=group_k,
        even_Ks=even_Ks,
        **config,
    )


# ---------------------------------------------------------------------------
# Activation (SwiGLU / GeGLU) kernel
# ---------------------------------------------------------------------------


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _apply_activation(x, ACTIVATION_TYPE: tl.constexpr):
    x = x.to(tl.float32)
    if ACTIVATION_TYPE == "silu":
        return x * tl.sigmoid(x)
    elif ACTIVATION_TYPE == "gelu":
        k = 0.7978845608028654  # sqrt(2/pi)
        return 0.5 * x * (1.0 + _tanh(k * (x + 0.044715 * x * x * x)))
    else:
        tl.static_assert(False, "Unsupported activation")
        return x


@triton.jit
def act_and_mul_kernel(
    gateup_output_ptr,
    down_input_ptr,
    hidden_size,
    SWIGLU_LIMIT,
    GATE_CAP,
    UP_CAP,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION_TYPE: tl.constexpr,
    HAS_SWIGLU_CLAMP: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    """Per-slot SwiGLU activation.

    Input ``gateup_output`` has layout ``(M*topk, 2*inter)`` with the
    gate half in columns ``[0:inter]`` and the up half in columns
    ``[inter:2*inter]``.  Writes ``act(gate) * up`` to ``down_input`` of
    shape ``(M*topk, inter)``. With ``HAS_SOFTCAP`` (silu only) it writes
    ``cap(gate, GATE_CAP) * sigmoid(gate) * cap(up, UP_CAP)``, ``cap(x, c) =
    c * tanh(x / c)``: the sigmoid sees the raw gate, and the caps bound its
    linear factor and ``up``, all in fp32 and rounded once (Inkling 2).
    """
    in_dtype = gateup_output_ptr.dtype.element_ty
    out_dtype = down_input_ptr.dtype.element_ty

    half = hidden_size // 2
    pid = tl.program_id(0)

    gate_row = gateup_output_ptr + pid * hidden_size
    up_row = gate_row + half
    out_row = down_input_ptr + pid * half

    for start_offset in tl.range(0, half, BLOCK_SIZE):
        offset = start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offset < half
        gate = tl.load(gate_row + offset, mask=mask)
        up = tl.load(up_row + offset, mask=mask)
        if HAS_SWIGLU_CLAMP:
            gate = tl.minimum(gate, SWIGLU_LIMIT)
            up = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        if HAS_SOFTCAP:
            tl.static_assert(ACTIVATION_TYPE == "silu", "the softcapped SwiGLU caps silu's linear factor")
            g = gate.to(tl.float32)
            u = up.to(tl.float32)
            out = GATE_CAP * _tanh(g / GATE_CAP) * tl.sigmoid(g) * (UP_CAP * _tanh(u / UP_CAP))
        else:
            activated = _apply_activation(gate, ACTIVATION_TYPE).to(in_dtype)
            out = activated * up
        tl.store(out_row + offset, out.to(out_dtype), mask=mask)


def act_and_mul_triton(
    gateup_output: torch.Tensor,
    down_input: torch.Tensor,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    softcaps: tuple[float, float] | None = None,
) -> None:
    """Launch SwiGLU with an optional pre-activation clamp, or with ``softcaps``
    ``(gate, up)`` the softcapped SwiGLU (`act_and_mul_kernel`)."""
    assert gateup_output.is_contiguous()
    assert down_input.is_contiguous()
    assert gateup_output.shape[0] == down_input.shape[0]
    assert gateup_output.shape[1] == 2 * down_input.shape[1]

    grid = (down_input.shape[0],)
    hidden_size = gateup_output.shape[1]
    act_and_mul_kernel[grid](
        gateup_output,
        down_input,
        hidden_size,
        0.0 if swiglu_limit is None else swiglu_limit,
        1.0 if softcaps is None else float(softcaps[0]),
        1.0 if softcaps is None else float(softcaps[1]),
        BLOCK_SIZE=512,
        ACTIVATION_TYPE=activation,
        HAS_SWIGLU_CLAMP=swiglu_limit is not None,
        HAS_SOFTCAP=softcaps is not None,
    )


@triton.jit
def act_and_mul_quant_fp8_kernel(
    gateup_output_ptr,
    q_ptr,
    s_ptr,
    inter,
    SWIGLU_LIMIT,
    eps,
    fp8_min,
    fp8_max,
    GROUP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUPS_P2: tl.constexpr,
    ACTIVATION_TYPE: tl.constexpr,
    HAS_SWIGLU_CLAMP: tl.constexpr,
):
    """One slot's :func:`act_and_mul_kernel` row, quantized to e4m3 in ``GROUP``-wide groups as
    :func:`mstar.utils.quant_fp8.per_token_group_quant_fp8_kernel` quantizes it: the same
    values bit for bit, without the bf16 intermediate's round trip through memory."""
    in_dtype = gateup_output_ptr.dtype.element_ty
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, GROUPS_P2)
    offs = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    mask = (g < NUM_GROUPS)[:, None]
    gate = tl.load(gateup_output_ptr + row * 2 * inter + offs, mask=mask, other=0.0)
    up = tl.load(gateup_output_ptr + row * 2 * inter + inter + offs, mask=mask, other=0.0)
    if HAS_SWIGLU_CLAMP:
        gate = tl.minimum(gate, SWIGLU_LIMIT)
        up = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
    activated = _apply_activation(gate, ACTIVATION_TYPE).to(in_dtype)
    y = (activated * up).to(in_dtype).to(tl.float32)
    y_s = tl.maximum(tl.max(tl.abs(y), axis=1), eps) / fp8_max
    y_q = tl.minimum(tl.maximum(y / y_s[:, None], fp8_min), fp8_max).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + row * inter + offs, y_q, mask=mask)
    tl.store(s_ptr + row * NUM_GROUPS + g, y_s, mask=g < NUM_GROUPS)


def act_and_mul_quant_fp8(
    gateup_output: torch.Tensor,
    group_size: int,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`act_and_mul_triton` then ``per_token_group_quant_fp8(_, group_size)`` in one
    launch: ``(q, s)``, e4m3 ``(M, inter)`` and fp32 ``(M, inter // group_size)``."""
    assert gateup_output.is_contiguous() and gateup_output.dim() == 2
    M, two_inter = gateup_output.shape
    inter = two_inter // 2
    assert inter % group_size == 0, f"inter {inter} must be a multiple of group_size {group_size}"
    finfo = torch.finfo(FP8_DTYPE)
    q = torch.empty((M, inter), dtype=FP8_DTYPE, device=gateup_output.device)
    s = torch.empty((M, inter // group_size), dtype=torch.float32, device=gateup_output.device)
    if M:
        groups = inter // group_size
        act_and_mul_quant_fp8_kernel[(M,)](
            gateup_output, q, s, inter,
            0.0 if swiglu_limit is None else swiglu_limit,
            eps, finfo.min, finfo.max,
            GROUP=group_size,
            NUM_GROUPS=groups,
            GROUPS_P2=triton.next_power_of_2(groups),
            ACTIVATION_TYPE=activation,
            HAS_SWIGLU_CLAMP=swiglu_limit is not None,
        )
    return q, s


# ---------------------------------------------------------------------------
# Sum-reduce over the top-k dimension
# ---------------------------------------------------------------------------


@triton.jit
def moe_sum_reduce_kernel(
    input_ptr,
    input_stride_0,
    input_stride_1,
    input_stride_2,
    output_ptr,
    output_stride_0,
    output_stride_1,
    token_num: int,
    topk_num: int,
    hidden_dim: int,
    routed_scaling_factor: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    NUM_STAGE: tl.constexpr,
):
    """Sum ``input`` over its ``topk`` dim, optionally scaling the result.

    ``input`` is ``(token_num, topk_num, hidden_dim)``; ``output`` is
    ``(token_num, hidden_dim)``.  The output dtype matches ``input``.
    """
    input_stride_0 = tl.cast(input_stride_0, dtype=tl.int64)
    input_stride_1 = tl.cast(input_stride_1, dtype=tl.int64)
    output_stride_0 = tl.cast(output_stride_0, dtype=tl.int64)

    token_block_id = tl.program_id(0)
    dim_block_id = tl.program_id(1)

    offs_token = token_block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_dim = dim_block_id * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
    mask_token = offs_token < token_num
    mask_dim = offs_dim < hidden_dim

    base_ptrs = input_ptr + offs_token[:, None] * input_stride_0 + offs_dim[None, :]
    accumulator = tl.zeros((BLOCK_M, BLOCK_DIM), dtype=tl.float32)
    for i in tl.range(0, topk_num, num_stages=NUM_STAGE):
        tile = tl.load(
            base_ptrs + i * input_stride_1,
            mask=mask_token[:, None] & mask_dim[None, :],
            other=0.0,
        )
        accumulator += tile.to(tl.float32)
    accumulator *= routed_scaling_factor

    store_ptrs = output_ptr + offs_token[:, None] * output_stride_0 + offs_dim[None, :]
    tl.store(
        store_ptrs,
        accumulator.to(input_ptr.dtype.element_ty),
        mask=mask_token[:, None] & mask_dim[None, :],
    )


def moe_sum_reduce_triton(
    input: torch.Tensor,
    output: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> None:
    """Launch :func:`moe_sum_reduce_kernel`."""
    assert input.is_contiguous()
    assert output.is_contiguous()

    token_num, topk_num, hidden_dim = input.shape
    assert output.shape[0] == token_num and output.shape[1] == hidden_dim

    BLOCK_M = 1
    BLOCK_DIM = 2048
    NUM_STAGE = 1
    num_warps = 16

    grid = (
        triton.cdiv(token_num, BLOCK_M),
        triton.cdiv(hidden_dim, BLOCK_DIM),
    )
    moe_sum_reduce_kernel[grid](
        input,
        *input.stride(),
        output,
        *output.stride(),
        token_num=token_num,
        topk_num=topk_num,
        hidden_dim=hidden_dim,
        routed_scaling_factor=routed_scaling_factor,
        BLOCK_M=BLOCK_M,
        BLOCK_DIM=BLOCK_DIM,
        NUM_STAGE=NUM_STAGE,
        num_warps=num_warps,
    )


# ---------------------------------------------------------------------------
# Block-size / warp-count configuration (shape-only; the fp8 runner overrides
# BLOCK_SIZE_K and the decode tiles on top of it)
# ---------------------------------------------------------------------------


def _triton_unavailable(target: Target) -> str | None:
    if target.device.type != "cuda":
        return f"needs a CUDA or ROCm device, not {target.device.type}"
    if target.dtype not in (torch.bfloat16, torch.float16):
        return f"runs bf16 and fp16 activations, not {target.dtype}"
    return None


# fused_experts' two grouped GEMMs: gate/up (N = 2 * the per-rank expert intermediate size,
# K = hidden) and down. Rows are keyed by the token count M. A row's config holds the gate/up
# tiles, and its "down" holds the down GEMM's differences, except BLOCK_SIZE_M, which the two
# GEMMs share because they share one alignment. The sweep checks candidates against the same
# kernel at its default tiles, within the tolerance of bf16 accumulation order.
MOE_GEMM = register(KernelOp(
    name="moe_gemm",
    shape=("E", "N", "K", "top_k"),
    bucket="M",
    impls=(Impl("triton", _triton_unavailable, Tolerance(1e-2, 1e-3)),),
    doc="fused_experts' bf16/fp16 grouped expert GEMMs (gate/up, then down)",
))

_TILE_ROWS: dict[tuple, tuple | None] = {}
on_reset(_TILE_ROWS.clear)


@torch.compiler.assume_constant_result
def _tile_rows(E: int, N: int, K: int, top_k: int, dtype: torch.dtype,
               device: torch.device | None) -> tuple | None:
    """The tuned rows for this shape as ``(bounds, configs)``: the rows' upper bounds (all but
    the last row's) and each row's ``(gate/up items, down items)``; None where no table has the
    shape. A constant to dynamo: traced, the table read would break the graph at every compiled
    MoE layer."""
    key = (E, N, K, top_k, dtype, device)
    if key not in _TILE_ROWS:
        entry = MOE_GEMM.lookup(dtype, {"E": E, "N": N, "K": K, "top_k": top_k}, device)
        _TILE_ROWS[key] = None if entry is None else _entry_tiles(entry)
    return _TILE_ROWS[key]


def _entry_tiles(entry: TableEntry) -> tuple:
    """A ``moe_gemm`` entry's rows as :func:`_tile_rows` returns them. Every row carries its
    tiles: the default ones depend on the token count, so a row can't defer to them. HIP options
    in either GEMM's launch are refused off ROCm, for a table in ``MSTAR_KERNEL_TABLES`` too."""
    bounds, configs = [], []
    hip = current_platform.is_rocm()
    for m, choice in entry.rows:
        if choice.config is None or "BLOCK_SIZE_M" not in choice.config:
            raise ValueError(f"{entry.source}: every moe_gemm row needs its tiles, BLOCK_SIZE_M included")
        up = dict(choice.config)
        down_overrides = up.pop("down", {})
        down = {**up, **down_overrides, "BLOCK_SIZE_M": up["BLOCK_SIZE_M"]}
        for gemm, config in (("gate/up", up), ("down", down)):
            stray = [name for name in HIP_OPTIONS if name in config]
            if stray and not hip:
                raise ValueError(f"{entry.source}: row {'*' if m is None else m}'s {gemm} GEMM carries HIP "
                                 f"compiler options {stray}, which only an AMD GPU's launch takes")
        if m is not None:
            bounds.append(m)
        configs.append((tuple(up.items()), tuple(down.items())))
    return tuple(bounds), tuple(configs)


def get_config(
    M: int, E: int, N: int, K: int, top_k: int,
    dtype: torch.dtype = torch.bfloat16, device: torch.device | None = None, tuned: bool = True,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Tile configs for the gate/up GEMM and the down GEMM: the row that takes ``M`` tokens in
    the ``moe_gemm`` table entry for this shape on this GPU, else :func:`get_default_config`.

    Under ``torch.compile`` the configs must reach the Triton launch as constants (dynamo
    refuses a symbolic ``num_warps``): the rows are a constant per expert shape and ``top_k``
    (static under the engine's compiles; a symbolic key would make them data again), and the
    row search below is traced, so a symbolic ``M`` only adds guards. A caller that may break the
    graph before the launch passes ``tuned=False``.
    """
    rows = _tile_rows(E, N, K, top_k, dtype, device) if tuned else None
    if rows is None:
        config = get_default_config(M, E, N, K, top_k)
        return config, dict(config)
    bounds, configs = rows
    i = 0
    while i < len(bounds) and M > bounds[i]:
        i += 1
    up, down = configs[i]
    return dict(up), dict(down)


def get_default_config(M: int, E: int, N: int, K: int, top_k: int) -> Dict[str, int]:
    """Pick Triton tile sizes based on problem shape.

    Mirrors sglang's ``get_default_config`` for the unquantized path.
    For decode batch sizes (``M`` on the order of 1--64) we always fall
    into the ``M <= E`` branch since Qwen3-Omni has ``E == 128``.  Only
    ``M`` and ``E`` are consulted; ``N``, ``K`` and ``top_k`` are ignored.
    """
    if M <= E:
        return {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
        }
    return {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
    }
