"""Native NVFP4 and MXFP8 routed-expert Triton kernels and CPU reference dequantizers.

Two execution regimes share one custom-op interface per format:

* **Regime 1 (per-pair decode GEMV, ``T <= pair_max_tokens``):** avoids token
  sorting, block padding, and intermediate memory round-trips by running one
  program per ``(token, slot, column block)`` for gate+up + activation and one
  per ``(token, hidden block)`` for the down projection + top-k sum.
* **Regime 2 (grouped GEMM, ``T > pair_max_tokens`` or non-fitting shapes):**
  reuses ``moe_align_block_size``, ``act_and_mul_triton``, and
  ``moe_sum_reduce_triton``, dequantizing weight tiles into ``compute_type``
  (exact in bf16 for both NVFP4 E2M1*E4M3 and MXFP8 E4M3*E8M0) in registers
  before issuing full-width ``tl.dot`` tensor-core instructions.
"""
from __future__ import annotations

import torch

DEFAULT_PAIR_MAX_TOKENS = 8
_E2M1_EXP_SCALE = 8.507059173023462e37  # 2 ** 126, exact in float32


# ---------------------------------------------------------------------------
# Pure-PyTorch exact dequantization helpers (CPU fallback & test reference)
# ---------------------------------------------------------------------------


def dequant_nvfp4(
    weight: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed NVFP4 weights ``(E, rows, cols // 2)`` uint8 with E4M3
    block-16 ``scale (E, rows, cols // 16)`` and fp32 ``global_scale (E,)``."""
    e, rows, half_cols = weight.shape
    cols = half_cols * 2
    w_i32 = weight.view(torch.uint8).to(torch.int32)
    lo = w_i32 & 0xF
    hi = w_i32 >> 4
    lo_f32 = (((lo & 8) << 28) | ((lo & 7) << 22)).view(torch.float32) * _E2M1_EXP_SCALE
    hi_f32 = (((hi & 8) << 28) | ((hi & 7) << 22)).view(torch.float32) * _E2M1_EXP_SCALE
    vals = torch.stack((lo_f32, hi_f32), dim=-1).reshape(e, rows, cols // 16, 16)
    out = vals * scale.float().unsqueeze(-1) * global_scale.float().view(e, 1, 1, 1)
    return out.reshape(e, rows, cols).to(dtype)


def dequant_mxfp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize MXFP8 weights ``(E, rows, cols)`` float8_e4m3fn with E8M0
    block-32 ``scale (E, rows, cols // 32)`` uint8."""
    e, rows, cols = weight.shape
    s_i32 = scale.view(torch.uint8).to(torch.int32)
    bits = torch.where(s_i32 == 255, 0x7FC00000, torch.where(s_i32 == 0, 0x00400000, s_i32 << 23))
    s_f32 = bits.view(torch.float32)
    out = weight.float().reshape(e, rows, cols // 32, 32) * s_f32.unsqueeze(-1)
    return out.reshape(e, rows, cols).to(dtype)


# ---------------------------------------------------------------------------
# Triton kernels (available whenever triton + CUDA extras are installed)
# ---------------------------------------------------------------------------

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_check  # noqa: F401
except ImportError:  # pragma: no cover -- CPU-only environments without CUDA triton
    _HAS_TRITON = False
else:
    from mstar.utils.fused_moe.align import moe_align_block_size
    from mstar.utils.fused_moe.decode import _activation
    from mstar.utils.fused_moe.kernels import _grid_rows, act_and_mul_triton, moe_sum_reduce_triton
    from mstar.utils.fused_moe.runner import _align_ids, tl_compute_type

    _HAS_TRITON = True


if _HAS_TRITON:

    @triton.jit
    def _e2m1_raw_f32(c):
        """Exact E2M1 4-bit code -> fp32 scaled by ``2^-126`` (no per-element mul).

        Caller folds ``2^64`` into activations and ``2^62`` into block scales
        (``2^-126 * 2^64 * 2^62 == 1``). Code 0b001 (±0.5) maps to subnormal
        ``±2^-127``, which IEEE fp32/bf16 without FTZ preserves exactly.
        """
        c32 = c.to(tl.int32)
        bits = ((c32 & 8) << 28) | ((c32 & 7) << 22)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _e8m0_to_bf16(s_u8):
        """Exact E8M0 exponent byte -> bf16 power of two, with 0xff -> NaN (OCP MX §5.4.1)."""
        e = s_u8.to(tl.uint16)
        bits = tl.where(e == 255, 0x7FC0, tl.where(e == 0, 0x0040, e << 7))
        return bits.to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _e8m0_to_f32(s_u8):
        """Exact E8M0 exponent byte -> fp32 power of two, with 0xff -> NaN (OCP MX §5.4.1)."""
        e = s_u8.to(tl.int32)
        bits = tl.where(e == 255, 0x7FC00000, tl.where(e == 0, 0x00400000, e << 23))
        return bits.to(tl.float32, bitcast=True)

    # -----------------------------------------------------------------------
    # Regime 1: Per-pair decode GEMV kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _routed_gate_up_nvfp4_kernel(
        x_ptr,
        ids_ptr,
        w13_ptr,
        s13_ptr,
        gs13_ptr,
        act_ptr,
        limit,
        cap_u,
        stride_we,
        stride_se,
        K: tl.constexpr,
        I: tl.constexpr,
        H: tl.constexpr,
        BJ: tl.constexpr,
        BK: tl.constexpr,
        CLAMP: tl.constexpr,
        SOFTCAP: tl.constexpr,
    ):
        """One program per ``(pair, BJ intermediate rows)``: NVFP4 gate+up GEMV + activation."""
        pid = tl.program_id(0)
        num_j = I // BJ
        p = (pid // num_j).to(tl.int64)
        j0 = (pid % num_j) * BJ
        j = j0 + tl.arange(0, BJ)
        e = tl.load(ids_ptr + p).to(tl.int64)

        NG: tl.constexpr = BK // 16
        H_HALF: tl.constexpr = H // 2
        H_SCALES: tl.constexpr = H // 16

        kk = tl.arange(0, BK)
        kb = tl.arange(0, BK // 2)
        g_offs = tl.arange(0, NG)

        xr = x_ptr + (p // K) * H + kk
        wg_ptrs = w13_ptr + e * stride_we + j[:, None].to(tl.int64) * H_HALF + kb[None, :]
        wu_ptrs = wg_ptrs + I * H_HALF
        sg_ptrs = s13_ptr + e * stride_se + j[:, None].to(tl.int64) * H_SCALES + g_offs[None, :]
        su_ptrs = sg_ptrs + I * H_SCALES

        acc_g = tl.zeros([BJ, NG], tl.float32)
        acc_u = tl.zeros([BJ, NG], tl.float32)
        for _ in range(0, H, BK):
            xv = tl.load(xr).to(tl.float32) * 1.8446744073709552e19  # 2 ** 64
            x_even, x_odd = tl.split(tl.reshape(xv, [NG, 8, 2]))
            bg = tl.reshape(tl.load(wg_ptrs).to(tl.int32), [BJ, NG, 8])
            sg = tl.load(sg_ptrs).to(tl.float32) * 4.611686018427388e18  # 2 ** 62
            dg = _e2m1_raw_f32(bg & 0xF) * x_even[None, :, :] + _e2m1_raw_f32(bg >> 4) * x_odd[None, :, :]
            acc_g += tl.sum(dg, axis=2) * sg
            bu = tl.reshape(tl.load(wu_ptrs).to(tl.int32), [BJ, NG, 8])
            su = tl.load(su_ptrs).to(tl.float32) * 4.611686018427388e18  # 2 ** 62
            du = _e2m1_raw_f32(bu & 0xF) * x_even[None, :, :] + _e2m1_raw_f32(bu >> 4) * x_odd[None, :, :]
            acc_u += tl.sum(du, axis=2) * su
            xr += BK
            wg_ptrs += BK // 2
            wu_ptrs += BK // 2
            sg_ptrs += NG
            su_ptrs += NG

        gs = tl.load(gs13_ptr + e)
        g = tl.sum(acc_g, axis=1) * gs
        u = tl.sum(acc_u, axis=1) * gs
        a = _activation(g, u, limit, cap_u, CLAMP, SOFTCAP)
        tl.store(act_ptr + p * I + j, a)

    @triton.jit
    def _routed_gate_up_mxfp8_kernel(
        x_ptr,
        ids_ptr,
        w13_ptr,
        s13_ptr,
        act_ptr,
        limit,
        cap_u,
        stride_we,
        stride_se,
        K: tl.constexpr,
        I: tl.constexpr,
        H: tl.constexpr,
        BJ: tl.constexpr,
        BK: tl.constexpr,
        CLAMP: tl.constexpr,
        SOFTCAP: tl.constexpr,
    ):
        """One program per ``(pair, BJ intermediate rows)``: MXFP8 gate+up GEMV + activation."""
        pid = tl.program_id(0)
        num_j = I // BJ
        p = (pid // num_j).to(tl.int64)
        j0 = (pid % num_j) * BJ
        j = j0 + tl.arange(0, BJ)
        e = tl.load(ids_ptr + p).to(tl.int64)

        NG: tl.constexpr = BK // 32
        H_SCALES: tl.constexpr = H // 32

        kk = tl.arange(0, BK)
        g_offs = tl.arange(0, NG)

        xr = x_ptr + (p // K) * H + kk
        wg_ptrs = w13_ptr + e * stride_we + j[:, None].to(tl.int64) * H + kk[None, :]
        wu_ptrs = wg_ptrs + I * H
        sg_ptrs = s13_ptr + e * stride_se + j[:, None].to(tl.int64) * H_SCALES + g_offs[None, :]
        su_ptrs = sg_ptrs + I * H_SCALES

        acc_g = tl.zeros([BJ, NG], tl.float32)
        acc_u = tl.zeros([BJ, NG], tl.float32)
        for _ in range(0, H, BK):
            xv = tl.reshape(tl.load(xr).to(tl.float32), [NG, 32])
            wg = tl.reshape(tl.load(wg_ptrs).to(tl.float32), [BJ, NG, 32])
            wu = tl.reshape(tl.load(wu_ptrs).to(tl.float32), [BJ, NG, 32])
            sg = _e8m0_to_f32(tl.load(sg_ptrs))
            su = _e8m0_to_f32(tl.load(su_ptrs))
            acc_g += tl.sum(wg * xv[None, :, :], axis=2) * sg
            acc_u += tl.sum(wu * xv[None, :, :], axis=2) * su
            xr += BK
            wg_ptrs += BK
            wu_ptrs += BK
            sg_ptrs += NG
            su_ptrs += NG

        a = _activation(tl.sum(acc_g, axis=1), tl.sum(acc_u, axis=1), limit, cap_u, CLAMP, SOFTCAP)
        tl.store(act_ptr + p * I + j, a)

    @triton.jit
    def _down_nvfp4_kernel(
        act_ptr,
        ids_ptr,
        topk_w_ptr,
        w2_ptr,
        s2_ptr,
        gs2_ptr,
        out_ptr,
        stride_we,
        stride_se,
        K: tl.constexpr,
        I: tl.constexpr,
        H: tl.constexpr,
        BN: tl.constexpr,
        BC: tl.constexpr,
        REDUCE: tl.constexpr,
    ):
        """One program per ``(token, BN hidden rows)``: NVFP4 down GEMV + top-k weighted sum."""
        t = tl.program_id(0).to(tl.int64)
        n0 = tl.program_id(1) * BN
        n = n0 + tl.arange(0, BN)

        NG: tl.constexpr = BC // 16
        I_HALF: tl.constexpr = I // 2
        I_SCALES: tl.constexpr = I // 16

        cc = tl.arange(0, BC)
        cb = tl.arange(0, BC // 2)
        g_offs = tl.arange(0, NG)
        n_w_off = n[:, None].to(tl.int64) * I_HALF + cb[None, :]
        n_s_off = n[:, None].to(tl.int64) * I_SCALES + g_offs[None, :]

        acc = tl.zeros([BN, NG], tl.float32)
        for k in range(K):
            p = t * K + k
            e = tl.load(ids_ptr + p).to(tl.int64)
            wt = tl.load(topk_w_ptr + p).to(tl.float32) * tl.load(gs2_ptr + e) * 1.8446744073709552e19  # 2 ** 64
            a_ptrs = act_ptr + p * I + cc
            w_ptrs = w2_ptr + e * stride_we + n_w_off
            s_ptrs = s2_ptr + e * stride_se + n_s_off
            for _ in range(0, I, BC):
                av = tl.load(a_ptrs) * wt
                a_even, a_odd = tl.split(tl.reshape(av, [NG, 8, 2]))
                bw = tl.reshape(tl.load(w_ptrs).to(tl.int32), [BN, NG, 8])
                sw = tl.load(s_ptrs).to(tl.float32) * 4.611686018427388e18  # 2 ** 62
                d = _e2m1_raw_f32(bw & 0xF) * a_even[None, :, :] + _e2m1_raw_f32(bw >> 4) * a_odd[None, :, :]
                acc += tl.sum(d, axis=2) * sw
                a_ptrs += BC
                w_ptrs += BC // 2
                s_ptrs += NG
            if not REDUCE:
                tl.store(out_ptr + p * H + n, tl.sum(acc, axis=1).to(out_ptr.dtype.element_ty))
                acc = tl.zeros([BN, NG], tl.float32)
        if REDUCE:
            tl.store(out_ptr + t * H + n, tl.sum(acc, axis=1).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _down_mxfp8_kernel(
        act_ptr,
        ids_ptr,
        topk_w_ptr,
        w2_ptr,
        s2_ptr,
        out_ptr,
        stride_we,
        stride_se,
        K: tl.constexpr,
        I: tl.constexpr,
        H: tl.constexpr,
        BN: tl.constexpr,
        BC: tl.constexpr,
        REDUCE: tl.constexpr,
    ):
        """One program per ``(token, BN hidden rows)``: MXFP8 down GEMV + top-k weighted sum."""
        t = tl.program_id(0).to(tl.int64)
        n0 = tl.program_id(1) * BN
        n = n0 + tl.arange(0, BN)

        NG: tl.constexpr = BC // 32
        I_SCALES: tl.constexpr = I // 32

        cc = tl.arange(0, BC)
        g_offs = tl.arange(0, NG)
        n_w_off = n[:, None].to(tl.int64) * I + cc[None, :]
        n_s_off = n[:, None].to(tl.int64) * I_SCALES + g_offs[None, :]

        acc = tl.zeros([BN, NG], tl.float32)
        for k in range(K):
            p = t * K + k
            e = tl.load(ids_ptr + p).to(tl.int64)
            wt = tl.load(topk_w_ptr + p).to(tl.float32)
            a_ptrs = act_ptr + p * I + cc
            w_ptrs = w2_ptr + e * stride_we + n_w_off
            s_ptrs = s2_ptr + e * stride_se + n_s_off
            for _ in range(0, I, BC):
                av = tl.reshape(tl.load(a_ptrs) * wt, [NG, 32])
                w = tl.reshape(tl.load(w_ptrs).to(tl.float32), [BN, NG, 32])
                sw = _e8m0_to_f32(tl.load(s_ptrs))
                acc += tl.sum(w * av[None, :, :], axis=2) * sw
                a_ptrs += BC
                w_ptrs += BC
                s_ptrs += NG
            if not REDUCE:
                tl.store(out_ptr + p * H + n, tl.sum(acc, axis=1).to(out_ptr.dtype.element_ty))
                acc = tl.zeros([BN, NG], tl.float32)
        if REDUCE:
            tl.store(out_ptr + t * H + n, tl.sum(acc, axis=1).to(out_ptr.dtype.element_ty))

    # -----------------------------------------------------------------------
    # Regime 2: Grouped GEMM kernels (in-register exact-bf16 dequant + tl.dot)
    # -----------------------------------------------------------------------

    @triton.jit
    def _fused_moe_nvfp4_gemm_kernel(
        a_ptr,
        b_ptr,
        bs_ptr,
        bgs_ptr,
        c_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        N,
        K,
        EM,
        num_valid_tokens,
        stride_am,
        stride_ak,
        stride_be,
        stride_bn,
        stride_bse,
        stride_bsn,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        MUL_ROUTED_WEIGHT: tl.constexpr,
        top_k: tl.constexpr,
        compute_type: tl.constexpr,
        even_Ks: tl.constexpr,
    ):
        """Grouped GEMM tile with in-register NVFP4 -> ``compute_type`` dequant."""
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

        NG: tl.constexpr = BLOCK_SIZE_K // 16
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        n_mask = offs_n < N
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_kb = tl.arange(0, BLOCK_SIZE_K // 2)
        offs_ks = tl.arange(0, NG)

        a_ptrs = a_ptr + (offs_token[:, None] // top_k) * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + off_experts * stride_be + offs_n[:, None] * stride_bn + offs_kb[None, :]
        bs_ptrs = bs_ptr + off_experts * stride_bse + offs_n[:, None] * stride_bsn + offs_ks[None, :]

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_SIZE_K):
            if even_Ks:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_u8 = tl.load(b_ptrs, mask=n_mask[:, None], other=0)
                bs = tl.load(bs_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                k_rem = K - k_start
                a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
                b_u8 = tl.load(b_ptrs, mask=n_mask[:, None] & (offs_kb[None, :] < k_rem // 2), other=0)
                bs = tl.load(bs_ptrs, mask=n_mask[:, None] & (offs_ks[None, :] < k_rem // 16), other=0.0)
            if compute_type == tl.bfloat16:
                b16 = tl.reshape(b_u8.to(tl.uint16), [BLOCK_SIZE_N, NG, 8])
                s_bf16 = (bs.to(tl.bfloat16) * tl.full((), 1.8446744073709552e19, tl.bfloat16))[:, :, None]  # 2 ** 64
                lo_bits = ((b16 & 8) << 12) | ((b16 & 7) << 6)
                hi_bits = ((b16 & 0x80) << 8) | ((b16 & 0x70) << 2)
                w_even = tl.reshape(lo_bits.to(tl.bfloat16, bitcast=True) * s_bf16, [BLOCK_SIZE_N, BLOCK_SIZE_K // 2])
                w_odd = tl.reshape(hi_bits.to(tl.bfloat16, bitcast=True) * s_bf16, [BLOCK_SIZE_N, BLOCK_SIZE_K // 2])
                w = tl.reshape(tl.join(w_even, w_odd), [BLOCK_SIZE_N, BLOCK_SIZE_K])
                a_s = a.to(tl.bfloat16) * tl.full((), 4.611686018427388e18, tl.bfloat16)  # 2 ** 62
                accumulator = tl.dot(a_s, tl.trans(w), accumulator)
            else:
                b_i32 = tl.reshape(b_u8.to(tl.int32), [BLOCK_SIZE_N, NG, 8])
                s_f32 = bs.to(tl.float32)[:, :, None]
                w_even = tl.reshape(
                    (_e2m1_raw_f32(b_i32 & 0xF) * 8.507059173023462e37 * s_f32).to(compute_type),
                    [BLOCK_SIZE_N, BLOCK_SIZE_K // 2],
                )
                w_odd = tl.reshape(
                    (_e2m1_raw_f32(b_i32 >> 4) * 8.507059173023462e37 * s_f32).to(compute_type),
                    [BLOCK_SIZE_N, BLOCK_SIZE_K // 2],
                )
                w = tl.reshape(tl.join(w_even, w_odd), [BLOCK_SIZE_N, BLOCK_SIZE_K])
                accumulator = tl.dot(a.to(compute_type), tl.trans(w), accumulator)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K // 2
            bs_ptrs += NG

        gs = tl.load(bgs_ptr + off_experts)
        accumulator = accumulator * gs

        if MUL_ROUTED_WEIGHT:
            moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(tl.float32)
            accumulator = accumulator * moe_weight[:, None]

        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_n[None, :]
        c_mask = token_mask[:, None] & n_mask[None, :]
        tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)

    @triton.jit
    def _fused_moe_mxfp8_gemm_kernel(
        a_ptr,
        b_ptr,
        bs_ptr,
        c_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_padded_ptr,
        N,
        K,
        EM,
        num_valid_tokens,
        stride_am,
        stride_ak,
        stride_be,
        stride_bn,
        stride_bse,
        stride_bsn,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        MUL_ROUTED_WEIGHT: tl.constexpr,
        top_k: tl.constexpr,
        compute_type: tl.constexpr,
        even_Ks: tl.constexpr,
    ):
        """Grouped GEMM tile with in-register MXFP8 -> ``compute_type`` dequant."""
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

        NG: tl.constexpr = BLOCK_SIZE_K // 32
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        n_mask = offs_n < N
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_ks = tl.arange(0, NG)

        a_ptrs = a_ptr + (offs_token[:, None] // top_k) * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + off_experts * stride_be + offs_n[:, None] * stride_bn + offs_k[None, :]
        bs_ptrs = bs_ptr + off_experts * stride_bse + offs_n[:, None] * stride_bsn + offs_ks[None, :]

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_SIZE_K):
            if even_Ks:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
                b_fp8 = tl.load(b_ptrs, mask=n_mask[:, None], other=0.0)
                bs_u8 = tl.load(bs_ptrs, mask=n_mask[:, None], other=127)
            else:
                k_rem = K - k_start
                a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
                b_fp8 = tl.load(b_ptrs, mask=n_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
                bs_u8 = tl.load(bs_ptrs, mask=n_mask[:, None] & (offs_ks[None, :] < k_rem // 32), other=127)
            if compute_type == tl.bfloat16:
                b_grp = tl.reshape(b_fp8.to(tl.bfloat16), [BLOCK_SIZE_N, NG, 32])
                s_bf16 = _e8m0_to_bf16(bs_u8)[:, :, None]
                w = tl.reshape(b_grp * s_bf16, [BLOCK_SIZE_N, BLOCK_SIZE_K])
                accumulator = tl.dot(a.to(tl.bfloat16), tl.trans(w), accumulator)
            else:
                # FP16 max (65504) cannot represent E4M3 (<=448) * large E8M0 scales without overflow;
                # keep the dot product in FP32 so grouped GEMM matches the FP32 per-pair path.
                b_grp = tl.reshape(b_fp8.to(tl.float32), [BLOCK_SIZE_N, NG, 32])
                s_f32 = _e8m0_to_f32(bs_u8)[:, :, None]
                w = tl.reshape(b_grp * s_f32, [BLOCK_SIZE_N, BLOCK_SIZE_K])
                accumulator = tl.dot(a.to(tl.float32), tl.trans(w), accumulator)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K
            bs_ptrs += NG

        if MUL_ROUTED_WEIGHT:
            moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0).to(tl.float32)
            accumulator = accumulator * moe_weight[:, None]

        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_n[None, :]
        c_mask = token_mask[:, None] & n_mask[None, :]
        tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)

    # -----------------------------------------------------------------------
    # Tile selection & launchers
    # -----------------------------------------------------------------------

    def _pair_tiles(H: int, I: int) -> tuple[int, int, int, int, int] | None:
        """Per-pair decode tiles ``(bj, bk, bn, bc, num_warps)``, or None if the shape does not fit."""
        bj, bn, num_warps = 4, 8, 2
        bk = 256 if H % 256 == 0 else 128
        bc = 128 if I % 128 == 0 else 64
        if H % bk != 0 or I % bc != 0:
            return None
        return bj, bk, bn, bc, num_warps

    def _gemm_config(T: int, *, is_nvfp4: bool) -> dict[str, int]:
        # NVFP4 unpacks 2 elements/byte (K=64 -> 32 packed bytes/iter) and prefers wider N=128;
        # MXFP8 is 1 byte/element with block-32 scales and prefers K=128, N=64 for small/medium T.
        bn, bk = (128, 64) if (is_nvfp4 or T > 512) else (64, 128)
        if T <= 64:
            return dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, GROUP_SIZE_M=8, num_warps=4, num_stages=3)
        if T <= 512:
            return dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, GROUP_SIZE_M=8, num_warps=4, num_stages=3)
        return dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, GROUP_SIZE_M=8, num_warps=8, num_stages=3)

    def _activation_args(
        softcaps: tuple[float, float] | None, swiglu_limit: float | None,
    ) -> tuple[float, float, bool, bool]:
        assert softcaps is None or swiglu_limit is None, "cannot combine softcaps and swiglu_limit"
        if softcaps is not None:
            return float(softcaps[0]), float(softcaps[1]), False, True
        if swiglu_limit is not None:
            return float(swiglu_limit), 0.0, True, False
        return 0.0, 0.0, False, False

    def _fused_experts_nvfp4_impl(
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        gs13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        gs2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        reduce_results: bool,
        skip_invalid: bool,
        softcaps: tuple[float, float] | None,
        swiglu_limit: float | None,
        pair_max_tokens: int,
    ) -> torch.Tensor:
        x = x.contiguous()
        assert x.dim() == 2 and x.dtype in (torch.bfloat16, torch.float16)
        assert w13.is_contiguous() and s13.is_contiguous() and gs13.is_contiguous()
        assert w2.is_contiguous() and s2.is_contiguous() and gs2.is_contiguous()
        assert topk_weights.shape == topk_ids.shape

        T, H = x.shape
        E, two_inter, h_half = w13.shape
        I = two_inter // 2
        K = topk_ids.shape[1]
        assert h_half * 2 == H and H % 16 == 0 and I % 16 == 0
        assert w2.shape == (E, H, I // 2)
        assert s13.shape == (E, two_inter, H // 16) and s2.shape == (E, H, I // 16)
        assert gs13.shape == (E,) and gs2.shape == (E,)

        if T == 0:
            return torch.empty((0, H) if reduce_results else (0, K, H), dtype=x.dtype, device=x.device)

        topk_ids = _align_ids(topk_ids)
        if skip_invalid:
            # moe_align_block_size checks upper bound only; map negative sentinels to E as well.
            topk_ids = torch.where((topk_ids < 0) | (topk_ids >= E), E, topk_ids)
        topk_weights = topk_weights.contiguous()
        limit, cap_u, clamp, softcap = _activation_args(softcaps, swiglu_limit)

        tiles = None if (skip_invalid or T > pair_max_tokens) else _pair_tiles(H, I)
        if tiles is not None:
            bj, bk, bn, bc, num_warps = tiles
            act = torch.empty((T * K, I), dtype=torch.float32, device=x.device)
            out = torch.empty((T, H) if reduce_results else (T, K, H), dtype=x.dtype, device=x.device)
            _routed_gate_up_nvfp4_kernel[(T * K * (I // bj),)](
                x, topk_ids, w13, s13, gs13, act, limit, cap_u, w13.stride(0), s13.stride(0),
                K=K, I=I, H=H, BJ=bj, BK=bk, CLAMP=clamp, SOFTCAP=softcap, num_warps=num_warps,
            )
            _down_nvfp4_kernel[(T, H // bn)](
                act, topk_ids, topk_weights.float().contiguous(), w2, s2, gs2, out, w2.stride(0), s2.stride(0),
                K=K, I=I, H=H, BN=bn, BC=bc, REDUCE=reduce_results, num_warps=num_warps,
            )
            return out

        config = _gemm_config(T, is_nvfp4=True)
        block_m = config["BLOCK_SIZE_M"]
        compute_type = tl_compute_type(x.dtype)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(topk_ids, block_m, E)
        em = _grid_rows(sorted_token_ids, topk_ids, block_m)

        m_topk = T * K
        cache1 = torch.empty((m_topk, two_inter), device=x.device, dtype=x.dtype)
        cache2 = torch.empty((m_topk, I), device=x.device, dtype=x.dtype)
        cache3 = (torch.zeros if skip_invalid else torch.empty)((T, K, H), device=x.device, dtype=x.dtype)

        grid1 = (triton.cdiv(em, block_m) * triton.cdiv(two_inter, config["BLOCK_SIZE_N"]),)
        _fused_moe_nvfp4_gemm_kernel[grid1](
            x, w13, s13, gs13, cache1, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
            two_inter, H, em, m_topk,
            x.stride(0), x.stride(1), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1),
            cache1.stride(0), cache1.stride(1),
            MUL_ROUTED_WEIGHT=False, top_k=K, compute_type=compute_type,
            even_Ks=(H % config["BLOCK_SIZE_K"]) == 0, **config,
        )

        act_and_mul_triton(cache1, cache2, activation="silu", swiglu_limit=swiglu_limit, softcaps=softcaps)

        c3_flat = cache3.view(m_topk, H)
        grid2 = (triton.cdiv(em, block_m) * triton.cdiv(H, config["BLOCK_SIZE_N"]),)
        _fused_moe_nvfp4_gemm_kernel[grid2](
            cache2, w2, s2, gs2, c3_flat, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
            H, I, em, m_topk,
            cache2.stride(0), cache2.stride(1), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1),
            c3_flat.stride(0), c3_flat.stride(1),
            MUL_ROUTED_WEIGHT=True, top_k=1, compute_type=compute_type,
            even_Ks=(I % config["BLOCK_SIZE_K"]) == 0, **config,
        )

        if not reduce_results:
            return cache3
        output = torch.empty_like(x)
        moe_sum_reduce_triton(cache3, output, routed_scaling_factor=1.0)
        return output

    def _fused_experts_mxfp8_impl(
        x: torch.Tensor,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        reduce_results: bool,
        skip_invalid: bool,
        softcaps: tuple[float, float] | None,
        swiglu_limit: float | None,
        pair_max_tokens: int,
    ) -> torch.Tensor:
        x = x.contiguous()
        assert x.dim() == 2 and x.dtype in (torch.bfloat16, torch.float16)
        assert w13.is_contiguous() and s13.is_contiguous()
        assert w2.is_contiguous() and s2.is_contiguous()
        assert topk_weights.shape == topk_ids.shape

        T, H = x.shape
        E, two_inter, k_in = w13.shape
        I = two_inter // 2
        K = topk_ids.shape[1]
        assert k_in == H and H % 32 == 0 and I % 32 == 0
        assert w2.shape == (E, H, I)
        assert s13.shape == (E, two_inter, H // 32) and s2.shape == (E, H, I // 32)

        if T == 0:
            return torch.empty((0, H) if reduce_results else (0, K, H), dtype=x.dtype, device=x.device)

        topk_ids = _align_ids(topk_ids)
        if skip_invalid:
            # moe_align_block_size checks upper bound only; map negative sentinels to E as well.
            topk_ids = torch.where((topk_ids < 0) | (topk_ids >= E), E, topk_ids)
        topk_weights = topk_weights.contiguous()
        limit, cap_u, clamp, softcap = _activation_args(softcaps, swiglu_limit)

        tiles = None if (skip_invalid or T > pair_max_tokens) else _pair_tiles(H, I)
        if tiles is not None:
            bj, bk, bn, bc, num_warps = tiles
            act = torch.empty((T * K, I), dtype=torch.float32, device=x.device)
            out = torch.empty((T, H) if reduce_results else (T, K, H), dtype=x.dtype, device=x.device)
            _routed_gate_up_mxfp8_kernel[(T * K * (I // bj),)](
                x, topk_ids, w13, s13, act, limit, cap_u, w13.stride(0), s13.stride(0),
                K=K, I=I, H=H, BJ=bj, BK=bk, CLAMP=clamp, SOFTCAP=softcap, num_warps=num_warps,
            )
            _down_mxfp8_kernel[(T, H // bn)](
                act, topk_ids, topk_weights.float().contiguous(), w2, s2, out, w2.stride(0), s2.stride(0),
                K=K, I=I, H=H, BN=bn, BC=bc, REDUCE=reduce_results, num_warps=num_warps,
            )
            return out

        config = _gemm_config(T, is_nvfp4=False)
        block_m = config["BLOCK_SIZE_M"]
        compute_type = tl_compute_type(x.dtype)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(topk_ids, block_m, E)
        em = _grid_rows(sorted_token_ids, topk_ids, block_m)

        m_topk = T * K
        cache1 = torch.empty((m_topk, two_inter), device=x.device, dtype=x.dtype)
        cache2 = torch.empty((m_topk, I), device=x.device, dtype=x.dtype)
        cache3 = (torch.zeros if skip_invalid else torch.empty)((T, K, H), device=x.device, dtype=x.dtype)

        grid1 = (triton.cdiv(em, block_m) * triton.cdiv(two_inter, config["BLOCK_SIZE_N"]),)
        _fused_moe_mxfp8_gemm_kernel[grid1](
            x, w13, s13, cache1, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
            two_inter, H, em, m_topk,
            x.stride(0), x.stride(1), w13.stride(0), w13.stride(1), s13.stride(0), s13.stride(1),
            cache1.stride(0), cache1.stride(1),
            MUL_ROUTED_WEIGHT=False, top_k=K, compute_type=compute_type,
            even_Ks=(H % config["BLOCK_SIZE_K"]) == 0, **config,
        )

        act_and_mul_triton(cache1, cache2, activation="silu", swiglu_limit=swiglu_limit, softcaps=softcaps)

        c3_flat = cache3.view(m_topk, H)
        grid2 = (triton.cdiv(em, block_m) * triton.cdiv(H, config["BLOCK_SIZE_N"]),)
        _fused_moe_mxfp8_gemm_kernel[grid2](
            cache2, w2, s2, c3_flat, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded,
            H, I, em, m_topk,
            cache2.stride(0), cache2.stride(1), w2.stride(0), w2.stride(1), s2.stride(0), s2.stride(1),
            c3_flat.stride(0), c3_flat.stride(1),
            MUL_ROUTED_WEIGHT=True, top_k=1, compute_type=compute_type,
            even_Ks=(I % config["BLOCK_SIZE_K"]) == 0, **config,
        )

        if not reduce_results:
            return cache3
        output = torch.empty_like(x)
        moe_sum_reduce_triton(cache3, output, routed_scaling_factor=1.0)
        return output


# ---------------------------------------------------------------------------
# CUDA-graph & torch.compile safe custom ops + public Python wrappers
# ---------------------------------------------------------------------------


@torch.library.custom_op("mstar::fused_experts_nvfp4", mutates_args=())
def _fused_experts_nvfp4_op(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    gs13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    gs2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    reduce_results: bool = True,
    skip_invalid: bool = False,
    softcap_gate: float | None = None,
    softcap_up: float | None = None,
    swiglu_limit: float | None = None,
    pair_max_tokens: int = DEFAULT_PAIR_MAX_TOKENS,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("mstar::fused_experts_nvfp4 requires Triton and CUDA")
    softcaps = None if softcap_gate is None else (softcap_gate, softcap_up)
    return _fused_experts_nvfp4_impl(
        hidden_states, w13, s13, gs13, w2, s2, gs2, topk_weights, topk_ids,
        reduce_results, skip_invalid, softcaps, swiglu_limit, pair_max_tokens,
    )


@_fused_experts_nvfp4_op.register_fake
def _(
    hidden_states, w13, s13, gs13, w2, s2, gs2, topk_weights, topk_ids,
    reduce_results=True, skip_invalid=False, softcap_gate=None, softcap_up=None,
    swiglu_limit=None, pair_max_tokens=DEFAULT_PAIR_MAX_TOKENS,
):
    if reduce_results:
        return hidden_states.new_empty((hidden_states.shape[0], hidden_states.shape[1]))
    return hidden_states.new_empty((hidden_states.shape[0], topk_ids.shape[1], hidden_states.shape[1]))


@torch.library.custom_op("mstar::fused_experts_mxfp8", mutates_args=())
def _fused_experts_mxfp8_op(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    reduce_results: bool = True,
    skip_invalid: bool = False,
    softcap_gate: float | None = None,
    softcap_up: float | None = None,
    swiglu_limit: float | None = None,
    pair_max_tokens: int = DEFAULT_PAIR_MAX_TOKENS,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("mstar::fused_experts_mxfp8 requires Triton and CUDA")
    softcaps = None if softcap_gate is None else (softcap_gate, softcap_up)
    return _fused_experts_mxfp8_impl(
        hidden_states, w13, s13, w2, s2, topk_weights, topk_ids,
        reduce_results, skip_invalid, softcaps, swiglu_limit, pair_max_tokens,
    )


@_fused_experts_mxfp8_op.register_fake
def _(
    hidden_states, w13, s13, w2, s2, topk_weights, topk_ids,
    reduce_results=True, skip_invalid=False, softcap_gate=None, softcap_up=None,
    swiglu_limit=None, pair_max_tokens=DEFAULT_PAIR_MAX_TOKENS,
):
    if reduce_results:
        return hidden_states.new_empty((hidden_states.shape[0], hidden_states.shape[1]))
    return hidden_states.new_empty((hidden_states.shape[0], topk_ids.shape[1], hidden_states.shape[1]))


def fused_experts_nvfp4(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    gs13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    gs2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    reduce_results: bool = True,
    skip_invalid: bool = False,
    softcaps: tuple[float, float] | None = None,
    swiglu_limit: float | None = None,
    pair_max_tokens: int = DEFAULT_PAIR_MAX_TOKENS,
) -> torch.Tensor:
    """Fused Triton routed experts with native NVFP4 weights (per-pair decode + grouped GEMM)."""
    softcap_gate = None if softcaps is None else float(softcaps[0])
    softcap_up = None if softcaps is None else float(softcaps[1])
    return torch.ops.mstar.fused_experts_nvfp4(
        hidden_states, w13, s13, gs13, w2, s2, gs2, topk_weights, topk_ids,
        reduce_results, skip_invalid, softcap_gate, softcap_up, swiglu_limit, pair_max_tokens,
    )


def fused_experts_mxfp8(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    reduce_results: bool = True,
    skip_invalid: bool = False,
    softcaps: tuple[float, float] | None = None,
    swiglu_limit: float | None = None,
    pair_max_tokens: int = DEFAULT_PAIR_MAX_TOKENS,
) -> torch.Tensor:
    """Fused Triton routed experts with native MXFP8 weights (per-pair decode + grouped GEMM)."""
    softcap_gate = None if softcaps is None else float(softcaps[0])
    softcap_up = None if softcaps is None else float(softcaps[1])
    return torch.ops.mstar.fused_experts_mxfp8(
        hidden_states, w13, s13, w2, s2, topk_weights, topk_ids,
        reduce_results, skip_invalid, softcap_gate, softcap_up, swiglu_limit, pair_max_tokens,
    )
