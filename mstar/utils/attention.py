import torch
import triton
import triton.language as tl


@triton.jit
def rms_norm_halves(
    x_first, x_second, w_ptr, eps,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One head, given as its two halves in fp32, RMSNorm'd by the weight at ``w_ptr``."""
    offs_half = tl.arange(0, HALF_D)
    sumsq = tl.sum(x_first * x_first, axis=0) + tl.sum(x_second * x_second, axis=0)
    inv_rms = 1.0 / tl.sqrt(sumsq / D + eps)
    x_first = x_first * inv_rms * tl.load(w_ptr + offs_half).to(tl.float32)
    x_second = x_second * inv_rms * tl.load(w_ptr + offs_half + HALF_D).to(tl.float32)
    return x_first, x_second


@triton.jit
def rms_norm_rope(
    x_first, x_second, w_ptr, pos, eps, rope_theta,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """One head, given as its two halves in fp32: RMSNorm by the weight at
    ``w_ptr``, then rotate-half RoPE at position ``pos`` over the full head
    dim. Returns the two rotated halves. Shared by the kernels here and the
    code predictors' (``model/components/code_predictor_kernels.py``)."""
    offs_half = tl.arange(0, HALF_D)
    x_first, x_second = rms_norm_halves(x_first, x_second, w_ptr, eps, D, HALF_D)
    inv_freq = tl.exp(-tl.log(rope_theta) * (offs_half.to(tl.float32) * 2.0 / D))
    angle = pos * inv_freq
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    return x_first * cos - x_second * sin, x_second * cos + x_first * sin


@triton.jit
def divide_and_clamp(x, scale, BOUND: tl.constexpr):
    """``x`` in fp32 divided by ``scale`` and clamped to ``BOUND``, as a quantized cache stores it before the cast:
    the rule of `Fp8KV.quantize`."""
    # div_rn rounds the divide as torch does, where / would approximate it
    return tl.clamp(tl.math.div_rn(x, scale), -BOUND, BOUND, propagate_nan=tl.PropagateNan.ALL)


# ============================================================================
# Per-head q/k RMSNorm + 1D RoPE for q and k together, in place: one launch
# over every q and k head (grid M x (H_q + H_kv)). Behind a custom op so
# inductor does not functionalize the in-place writes into strided slices of
# the qkv projection, which it gets wrong for a bare Triton kernel.
# ============================================================================

@triton.jit
def _qk_pair_norm_rope_kernel(
    Q_ptr, K_ptr, WQ_ptr, WK_ptr, Pos_ptr,
    q_eps, k_eps, rope_theta,
    sq_m, sq_h, sk_m, sk_h,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_h < H_Q:
        base = Q_ptr + pid_m * sq_m + pid_h * sq_h
        w_ptr = WQ_ptr
        eps = q_eps
    else:
        base = K_ptr + pid_m * sk_m + (pid_h - H_Q) * sk_h
        w_ptr = WK_ptr
        eps = k_eps

    offs_half = tl.arange(0, HALF_D)
    x_first = tl.load(base + offs_half).to(tl.float32)
    x_second = tl.load(base + offs_half + HALF_D).to(tl.float32)
    pos = tl.load(Pos_ptr + pid_m).to(tl.float32)
    out_first, out_second = rms_norm_rope(x_first, x_second, w_ptr, pos, eps, rope_theta, D, HALF_D)
    tl.store(base + offs_half, out_first.to(Q_ptr.dtype.element_ty))
    tl.store(base + offs_half + HALF_D, out_second.to(Q_ptr.dtype.element_ty))


@torch.library.custom_op("mstar::qk_norm_rope_inplace", mutates_args={"q", "k"})
def qk_norm_rope_inplace(
    q: torch.Tensor, k: torch.Tensor,
    q_weight: torch.Tensor, k_weight: torch.Tensor, pos_ids: torch.Tensor,
    q_eps: float, k_eps: float, rope_theta: float,
) -> None:
    """RMSNorm each head of q ([M, H_q, D]) and k ([M, H_kv, D]) by its own
    weight, then rotate both by ``pos_ids[:M]`` (non-interleaved RoPE over the
    full head dim), in place. The head dim must be contiguous; the token and
    head strides are free, so q and k can be slices of one qkv projection."""
    num_tokens, num_q_heads, head_dim = q.shape
    assert k.shape[0] == num_tokens and k.shape[2] == head_dim and head_dim % 2 == 0
    assert q.stride(2) == 1 and k.stride(2) == 1 and q.dtype == k.dtype
    if num_tokens == 0:
        return
    _qk_pair_norm_rope_kernel[(num_tokens, num_q_heads + k.shape[1])](
        q, k, q_weight, k_weight, pos_ids,
        q_eps, k_eps, rope_theta,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        H_Q=num_q_heads, D=head_dim, HALF_D=head_dim // 2,
        num_warps=4, num_stages=1,
    )


@qk_norm_rope_inplace.register_fake
def _qk_norm_rope_inplace_fake(q, k, q_weight, k_weight, pos_ids, q_eps, k_eps, rope_theta) -> None:
    return None


@triton.jit
def _qk_norm_rope_kv_kernel(
    Q_ptr, K_ptr, V_ptr, WQ_ptr, WK_ptr, Pos_ptr, Cos_ptr, Sin_ptr, Cache_ptr, Page_ptr, Slot_ptr,
    KScale_ptr, VScale_ptr,
    q_eps, k_eps, rope_theta, n_write,
    sq_m, sq_h, sk_m, sk_h, sv_m, sv_h, scs_m,
    sc_page, sc_kv, sc_slot, sc_head,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    TABLE: tl.constexpr,
    BOUND: tl.constexpr,
):
    """``_qk_pair_norm_rope_kernel`` plus the step's KV write: a k head is
    stored rotated into its (page, slot) of the NHD cache layer, a v head
    (programs past the q and k heads) copied there; tokens past ``n_write``
    (the plan's padding) write nothing. With ``TABLE`` the rotation reads each
    token's cos/sin row (first half; a rotate-half table repeats it) instead
    of computing it from ``Pos_ptr``. With scales, a k or v head is stored as
    `divide_and_clamp` gives it."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_half = tl.arange(0, HALF_D)
    if pid_h >= H_Q + H_KV:
        if pid_m < n_write:
            h = pid_h - H_Q - H_KV
            src = V_ptr + pid_m * sv_m + h * sv_h
            page = tl.load(Page_ptr + pid_m).to(tl.int64)
            slot = tl.load(Slot_ptr + pid_m).to(tl.int64)
            dst = Cache_ptr + page * sc_page + sc_kv + slot * sc_slot + h * sc_head
            v_first = tl.load(src + offs_half)
            v_second = tl.load(src + offs_half + HALF_D)
            if VScale_ptr is not None:
                v_scale = tl.load(VScale_ptr + h)
                v_first = divide_and_clamp(v_first.to(tl.float32), v_scale, BOUND)
                v_second = divide_and_clamp(v_second.to(tl.float32), v_scale, BOUND)
            tl.store(dst + offs_half, v_first.to(Cache_ptr.dtype.element_ty))
            tl.store(dst + offs_half + HALF_D, v_second.to(Cache_ptr.dtype.element_ty))
        return
    if pid_h < H_Q:
        base = Q_ptr + pid_m * sq_m + pid_h * sq_h
        w_ptr = WQ_ptr
        eps = q_eps
    else:
        base = K_ptr + pid_m * sk_m + (pid_h - H_Q) * sk_h
        w_ptr = WK_ptr
        eps = k_eps

    x_first = tl.load(base + offs_half).to(tl.float32)
    x_second = tl.load(base + offs_half + HALF_D).to(tl.float32)
    if TABLE:
        x_first, x_second = rms_norm_halves(x_first, x_second, w_ptr, eps, D, HALF_D)
        cos = tl.load(Cos_ptr + pid_m * scs_m + offs_half).to(tl.float32)
        sin = tl.load(Sin_ptr + pid_m * scs_m + offs_half).to(tl.float32)
        out_first = x_first * cos - x_second * sin
        out_second = x_second * cos + x_first * sin
    else:
        pos = tl.load(Pos_ptr + pid_m).to(tl.float32)
        out_first, out_second = rms_norm_rope(x_first, x_second, w_ptr, pos, eps, rope_theta, D, HALF_D)

    if pid_h < H_Q:
        tl.store(base + offs_half, out_first.to(Q_ptr.dtype.element_ty))
        tl.store(base + offs_half + HALF_D, out_second.to(Q_ptr.dtype.element_ty))
    elif pid_m < n_write:
        h = pid_h - H_Q
        page = tl.load(Page_ptr + pid_m).to(tl.int64)
        slot = tl.load(Slot_ptr + pid_m).to(tl.int64)
        dst = Cache_ptr + page * sc_page + slot * sc_slot + h * sc_head
        if KScale_ptr is not None:
            # rounded to k's dtype first, the entry the op's reference adds
            k_scale = tl.load(KScale_ptr + h)
            out_first = divide_and_clamp(out_first.to(K_ptr.dtype.element_ty).to(tl.float32), k_scale, BOUND)
            out_second = divide_and_clamp(out_second.to(K_ptr.dtype.element_ty).to(tl.float32), k_scale, BOUND)
        tl.store(dst + offs_half, out_first.to(Cache_ptr.dtype.element_ty))
        tl.store(dst + offs_half + HALF_D, out_second.to(Cache_ptr.dtype.element_ty))


def _launch_qk_norm_rope_kv(q, k, v, q_weight, k_weight, pos_ids, cos, sin, cache_layer, page_idx, slot_idx,
                            n_write, q_eps, k_eps, rope_theta, k_scale, v_scale, num_warps: int = 4) -> None:
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    assert k.shape == v.shape and k.shape[0] == num_tokens and k.shape[2] == head_dim
    assert q.stride(2) == 1 and k.stride(2) == 1 and v.stride(2) == 1
    assert cache_layer.shape[-2:] == (num_kv_heads, head_dim) and cache_layer.stride(-1) == 1
    scaled = k_scale is not None
    assert scaled == (cache_layer.element_size() == 1), "a one-byte cache takes scales, and a wider one none"
    if scaled:
        assert k_scale.shape == v_scale.shape == (num_kv_heads,) and k_scale.dtype == v_scale.dtype == torch.float32
    table = cos is not None
    if table:
        assert cos.shape[0] >= num_tokens and cos.shape[1] == head_dim and cos.stride(1) == 1
        assert sin.shape == cos.shape and sin.stride() == cos.stride()
    if num_tokens == 0:
        return
    _qk_norm_rope_kv_kernel[(num_tokens, num_q_heads + 2 * num_kv_heads)](
        q, k, v, q_weight, k_weight,
        pos_ids if pos_ids is not None else cos, cos if table else pos_ids, sin if table else pos_ids,
        cache_layer, page_idx, slot_idx, k_scale, v_scale,
        q_eps, k_eps, rope_theta, n_write,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        cos.stride(0) if table else 0,
        cache_layer.stride(0), cache_layer.stride(1), cache_layer.stride(2), cache_layer.stride(3),
        H_Q=num_q_heads, H_KV=num_kv_heads, D=head_dim, HALF_D=head_dim // 2, TABLE=table,
        # the clamp before the cast, the stored dtype's largest finite value
        BOUND=torch.finfo(cache_layer.dtype).max if scaled else 0.0,
        num_warps=num_warps, num_stages=1,
    )


@torch.library.custom_op("mstar::qk_norm_rope_kv_write", mutates_args={"q", "cache_layer"})
def qk_norm_rope_kv_write(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_weight: torch.Tensor, k_weight: torch.Tensor, pos_ids: torch.Tensor,
    cache_layer: torch.Tensor, page_idx: torch.Tensor, slot_idx: torch.Tensor, n_write: int,
    q_eps: float, k_eps: float, rope_theta: float,
    k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
) -> None:
    """``qk_norm_rope_inplace`` on q, and the step's KV write in the same
    launch: k normed and rotated, and v, stored at each token's (page, slot)
    of one NHD cache layer ``[pages, 2, page_size, H_kv, D]`` (``k`` itself
    is left as it was). The first ``n_write`` tokens are written. With
    ``k_scale`` and ``v_scale``, one per KV head, a cache in a quantized
    dtype stores each head divided by its scale."""
    _launch_qk_norm_rope_kv(q, k, v, q_weight, k_weight, pos_ids, None, None, cache_layer, page_idx, slot_idx,
                            n_write, q_eps, k_eps, rope_theta, k_scale, v_scale)


@qk_norm_rope_kv_write.register_fake
def _qk_norm_rope_kv_write_fake(q, k, v, q_weight, k_weight, pos_ids, cache_layer, page_idx, slot_idx,
                                n_write, q_eps, k_eps, rope_theta, k_scale=None, v_scale=None) -> None:
    return None


@torch.library.custom_op("mstar::qk_norm_rope_table_kv_write", mutates_args={"q", "cache_layer"})
def qk_norm_rope_table_kv_write(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    cache_layer: torch.Tensor, page_idx: torch.Tensor, slot_idx: torch.Tensor, n_write: int,
    q_eps: float, k_eps: float,
    k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None,
) -> None:
    """``qk_norm_rope_kv_write`` with the rotation given per token as rotate-half
    ``cos``/``sin`` rows ``[tokens, head_dim]`` (both halves equal), e.g. the
    Qwen3-Omni Thinker's multimodal RoPE, whose three position grids a single
    1D position can't express."""
    # one warp a head: a 128-wide head leaves most of four idle (10-16% faster on H100 at 1-4096 tokens)
    _launch_qk_norm_rope_kv(q, k, v, q_weight, k_weight, None, cos, sin, cache_layer, page_idx, slot_idx,
                            n_write, q_eps, k_eps, 0.0, k_scale, v_scale, num_warps=1)


@qk_norm_rope_table_kv_write.register_fake
def _qk_norm_rope_table_kv_write_fake(q, k, v, q_weight, k_weight, cos, sin, cache_layer, page_idx, slot_idx,
                                  n_write, q_eps, k_eps, k_scale=None, v_scale=None) -> None:
    return None


# ============================================================================
# RoPE from position ids (no QK-norm, in-place).
#
# Like ``flashinfer.rope.apply_rope_pos_ids_inplace`` but works for any dtype
# (in particular fp32, which flashinfer rejects). HF/Llama "rotate_half"
# layout: head_dim is split into [first_half, second_half] and rotated as
#     out_first  = x_first  * cos - x_second * sin
#     out_second = x_second * cos + x_first  * sin
# matching ``transformers.models.qwen3_omni_moe.apply_rotary_pos_emb``.
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["D"],
    # In-place kernel: restore X_ptr between autotune trials so we benchmark
    # the same input each time and don't permanently corrupt the user's tensor.
    restore_value=["X_ptr"],
)
@triton.jit
def _rope_pos_ids_kernel(
    X_ptr, Pos_ptr,
    rope_theta,
    sx_m, sx_h, sx_d,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    base = X_ptr + pid_m * sx_m + pid_h * sx_h

    offs_half = tl.arange(0, HALF_D)

    x_first  = tl.load(base + offs_half * sx_d).to(tl.float32)
    x_second = tl.load(base + (offs_half + HALF_D) * sx_d).to(tl.float32)

    pos = tl.load(Pos_ptr + pid_m).to(tl.float32)
    inv_freq = tl.exp(-tl.log(rope_theta) * (offs_half.to(tl.float32) * 2.0 / D))
    angle = pos * inv_freq
    cos = tl.cos(angle)
    sin = tl.sin(angle)

    out_first  = x_first  * cos - x_second * sin
    out_second = x_second * cos + x_first  * sin

    elem_ty = X_ptr.dtype.element_ty
    tl.store(base + offs_half * sx_d,            out_first.to(elem_ty))
    tl.store(base + (offs_half + HALF_D) * sx_d, out_second.to(elem_ty))


@torch.compiler.disable
def apply_rope_pos_ids(q, k, position_ids, rope_theta=10000.0):
    """In-place RoPE on q and k driven by per-token position ids.

    q:            (M, H_q,  D)  any dtype (fp32/bf16/fp16)
    k:            (M, H_kv, D)  any dtype
    position_ids: (M,) integer

    Modifies q and k in place; returns (q, k) for chaining.
    """
    M, H_q, D = q.shape
    Mk, H_kv, Dk = k.shape
    assert M == Mk, f"q and k must have same M, got {M} vs {Mk}"
    assert D == Dk, f"q and k must have same head_dim, got {D} vs {Dk}"
    assert D % 2 == 0
    assert q.stride(-1) == 1 and k.stride(-1) == 1
    assert position_ids.shape == (M,)

    pos32 = position_ids.to(torch.int32)

    _rope_pos_ids_kernel[(M, H_q)](
        q, pos32,
        float(rope_theta),
        q.stride(0), q.stride(1), q.stride(2),
        D=D, HALF_D=D // 2,
    )
    _rope_pos_ids_kernel[(M, H_kv)](
        k, pos32,
        float(rope_theta),
        k.stride(0), k.stride(1), k.stride(2),
        D=D, HALF_D=D // 2,
    )
    return q, k


# ============================================================================
# Causal sliding-window self-attention (prefill).
#
# Drop-in replacement for
#   flash_attn_func(q, k, v, causal=True, window_size=(W-1, 0), softmax_scale=s)
# with q/k/v laid out as (B, S, H, D).
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 32},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 32},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64},  num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32},  num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64},  num_warps=16, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=16, num_stages=2),
    ],
    key=["S", "D", "WINDOW"],
)
@triton.jit
def _swa_attn_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    sm_scale,
    sq_b, sq_s, sq_h, sq_d,
    sk_b, sk_s, sk_h, sk_d,
    sv_b, sv_s, sv_h, sv_d,
    so_b, so_s, so_h, so_d,
    S,
    H_q: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H_q
    pid_hq = pid_bh % H_q
    pid_hkv = pid_hq // GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)

    q_ptrs = (
        Q_ptr + pid_b * sq_b + offs_m[:, None] * sq_s
        + pid_hq * sq_h + offs_d[None, :] * sq_d
    )
    q_mask = offs_m[:, None] < S
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    # Causal SWA: query at row i attends to k positions
    # [max(0, i - WINDOW + 1), i]. The block-wide bounds are derived from
    # the first/last query in this BLOCK_M.
    first_q = pid_m * BLOCK_M
    last_q = first_q + BLOCK_M - 1
    first_k = tl.maximum(0, first_q - WINDOW + 1)
    # Align down to BLOCK_N so the loop steps line up; out-of-window keys
    # in the leading partial block are masked to -inf below.
    first_k_aligned = (first_k // BLOCK_N) * BLOCK_N
    last_k = tl.minimum(last_q, S - 1)

    for start_n in range(first_k_aligned, last_k + 1, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_in_bounds = offs_n < S

        k_ptrs = (
            K_ptr + pid_b * sk_b + offs_n[:, None] * sk_s
            + pid_hkv * sk_h + offs_d[None, :] * sk_d
        )
        k = tl.load(k_ptrs, mask=n_in_bounds[:, None], other=0.0)

        # tl.dot: bf16/fp16 inputs accumulate in fp32 (uses tensor cores).
        qk = tl.dot(q, tl.trans(k)) * sm_scale

        q_pos = offs_m[:, None]
        k_pos = offs_n[None, :]
        valid = (k_pos <= q_pos) & (k_pos >= q_pos - WINDOW + 1) & (k_pos < S)
        qk = tl.where(valid, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        # When the entire row is still -inf (no valid keys seen yet), m_i and
        # m_new are both -inf; (-inf) - (-inf) is NaN. Substitute 0 just for
        # the arithmetic — alpha collapses to 0 and p collapses to 0 in those
        # rows, so acc/l_i correctly stay 0 until a valid key shows up.
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])

        v_ptrs = (
            V_ptr + pid_b * sv_b + offs_n[:, None] * sv_s
            + pid_hkv * sv_h + offs_d[None, :] * sv_d
        )
        v = tl.load(v_ptrs, mask=n_in_bounds[:, None], other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out = acc / l_i[:, None]
    o_ptrs = (
        O_ptr + pid_b * so_b + offs_m[:, None] * so_s
        + pid_hq * so_h + offs_d[None, :] * so_d
    )
    tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=q_mask)


@torch.compiler.disable
def sliding_window_attn(q, k, v, window, scale=None):
    """Causal sliding-window multi-head self-attention.

    q: (B, S, H_q, D)
    k: (B, S, H_kv, D)
    v: (B, S, H_kv, D)

    Query at position i attends to keys/values at [max(0, i - window + 1), i].
    Equivalent to ``flash_attn_func(q, k, v, causal=True,
    window_size=(window - 1, 0), softmax_scale=sm_scale)``.
    """
    B, S, H_q, D = q.shape
    _, _, H_kv, _ = k.shape
    assert H_q % H_kv == 0, "H_q must be divisible by H_kv"
    assert v.shape == (B, S, H_kv, D)
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert D in (16, 32, 64, 128, 256), f"head_dim {D} should be a power of 2 in [16,256]"
    assert window >= 1

    if scale is None:
        scale = D ** -0.5

    out = torch.empty_like(q)
    def grid(meta):
        return (triton.cdiv(S, meta["BLOCK_M"]), B * H_q)
    _swa_attn_kernel[grid](
        q, k, v, out,
        scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        S,
        H_q=H_q, GROUP=H_q // H_kv, D=D, WINDOW=window,
    )
    return out


# ============================================================================
# RMSNorm.
#
# Drop-in replacement for ``flashinfer.norm.rmsnorm(x, weight, eps)`` on
# (M, D) input. Output dtype matches input dtype; reduction in fp32.
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
        triton.Config({}, num_warps=16),
    ],
    key=["D"],
)
@triton.jit
def _rms_norm_kernel(
    X_ptr, W_ptr, O_ptr,
    eps,
    sx_m, sx_d,
    so_m, so_d,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)

    x = tl.load(X_ptr + pid * sx_m + offs * sx_d).to(tl.float32)
    w = tl.load(W_ptr + offs).to(tl.float32)

    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    out = x * inv_rms * w

    tl.store(O_ptr + pid * so_m + offs * so_d, out.to(O_ptr.dtype.element_ty))


@torch.compiler.disable
def rms_norm(x, weight, eps=1e-6, out=None):
    """RMSNorm: ``out = weight * x / sqrt(mean(x**2, dim=-1, keepdim=True) + eps)``.

    x: (M, D) — D must be a power of 2 (the kernel loads the full row in one tile).
    weight: (D,)
    """
    assert x.dim() == 2
    M, D = x.shape
    assert weight.shape == (D,)
    assert x.stride(-1) == 1
    assert (D & (D - 1)) == 0, f"D={D} must be a power of 2"

    if out is None:
        out = torch.empty_like(x)
    else:
        assert out.shape == x.shape and out.stride(-1) == 1

    _rms_norm_kernel[(M,)](
        x, weight, out,
        eps,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        D=D,
    )
    return out

