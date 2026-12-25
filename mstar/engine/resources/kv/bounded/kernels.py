"""Attention over a bounded KV step's ranges, and its write-back (Triton).

Keys and values share a ``2 * head_dim`` last axis in the slot and the source:
keys in ``[0, D)``, values in ``[D, 2D)``. Every row attends to its retained
ranges and to this step's own tokens: unmasked (those it writes, or all T when
it writes none), or with a per-query window (``BoundedKVConfig.query_window``)
each query to the keys at distances ``[0, window]``. Dot products use TF32
unless ``ieee``.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from mstar.engine.resources.kv.bounded.layout import NUM_READS, NUM_WRITES, ROW_HEAD, ROW_INTS, tiles_head_dim
from mstar.platforms import current_platform


@triton.jit
def _scores(q, k, bias_rows, rel, valid, sm_scale, HAS_BIAS: tl.constexpr, PRECISION: tl.constexpr):
    """``q . k`` plus, with a bias, each pair's entry ``rel`` of its query's band row."""
    s = tl.dot(q, tl.trans(k), input_precision=PRECISION)
    if HAS_BIAS:
        s += tl.load(bias_rows + rel, mask=valid, other=0.0)
    return tl.where(valid, s * sm_scale, float("-inf"))


@triton.jit
def _bounded_attention_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, cache_ptr, source_ptr, row_source_ptr, row_slots_ptr, table_ptr, bias_ptr,
    T, H, sm_scale, window,
    s_qn, s_qh, s_qt,
    s_cs, s_cr, s_ch, s_cp,
    s_sv, s_sr, s_sh, s_sp,
    s_rv, s_rr, s_rh, s_rp,
    s_on, s_ot, s_oh,
    s_bn, s_bh, s_bt,
    ROWS: tl.constexpr, HAS_SOURCE: tl.constexpr, HAS_ROW_SOURCE: tl.constexpr, HAS_BIAS: tl.constexpr,
    PER_QUERY: tl.constexpr, ROW_INTS: tl.constexpr, HEAD: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr,
    SPLIT_LOADS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_nh = tl.program_id(1)
    n = pid_nh // H
    h = pid_nh % H
    b = n // ROWS
    c = n % ROWS
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < T
    q = tl.load(q_ptr + n * s_qn + h * s_qh + offs_m[:, None] * s_qt + offs_d[None, :],
                mask=mask_m[:, None], other=0.0)
    bias_rows = bias_ptr + n * s_bn + h * s_bh + offs_m[:, None] * s_bt

    row = table_ptr + b * ROW_INTS
    slot = tl.load(row).to(tl.int64)
    slot_base = cache_ptr + slot * s_cs + c * s_cr + h * s_ch
    # a row's source: one of the shared ones by index, or (-1) its own slot of the row sources
    src = tl.load(row + 1).to(tl.int64)
    source_base = source_ptr + src * s_sv + c * s_sr + h * s_sh
    s_pos = s_sp
    if HAS_ROW_SOURCE:
        if src < 0:
            own = tl.load(row_slots_ptr + b).to(tl.int64)
            source_base = row_source_ptr + own * s_rv + c * s_rr + h * s_rh
            s_pos = s_rp
    # The five ranges (source, slot, source, slot, slot: layout.READ_FROM_SOURCE),
    # in stream order: key j of them is at stream position j, this step's own at
    # ``total + t``. Tiled as one sequence, so short ranges do not each pay a
    # masked tile.
    s0 = tl.load(row + HEAD + 0)
    e1 = tl.load(row + HEAD + 1)
    s1 = tl.load(row + HEAD + 2)
    e2 = e1 + tl.load(row + HEAD + 3)
    s2 = tl.load(row + HEAD + 4)
    e3 = e2 + tl.load(row + HEAD + 5)
    s3 = tl.load(row + HEAD + 6)
    e4 = e3 + tl.load(row + HEAD + 7)
    s4 = tl.load(row + HEAD + 8)
    total = e4 + tl.load(row + HEAD + 9)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    # A per-query window bounds each loop to the keys some query of this block
    # sees: query i (stream position total + i) sees back to i - window.
    if PER_QUERY:
        m_lo = pid_m * BLOCK_M
        own_lo = tl.maximum(m_lo - window, 0)
        own_hi = tl.minimum(m_lo + BLOCK_M, T)
        old_lo = tl.maximum(total + m_lo - window, 0)
    else:
        own = tl.load(row + 2)
        own_lo = 0
        own_hi = tl.where(own > 0, tl.minimum(own, T), T)
        old_lo = 0

    # this step's own tokens (separate k and v tensors, laid out like q), per step
    # the first ``span`` (``RowLayout.span``); a pair's band entry is its query
    # position minus its key position, plus T - 1, or with a per-query window the
    # distance alone (causality already keeps a row's real queries off its padding)
    for j0 in range(own_lo, own_hi, BLOCK_N):
        offs_n = j0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < own_hi
        kv_off = n * s_qn + h * s_qh + offs_n[:, None] * s_qt + offs_d[None, :]
        k = tl.load(k_ptr + kv_off, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptr + kv_off, mask=mask_n[:, None], other=0.0)
        valid = mask_m[:, None] & mask_n[None, :]
        if PER_QUERY:
            rel = offs_m[:, None] - offs_n[None, :]
            valid = valid & (rel >= 0) & (rel <= window)
        else:
            rel = offs_m[:, None] - offs_n[None, :] + T - 1
        s = _scores(q, k, bias_rows, rel, valid, sm_scale, HAS_BIAS, PRECISION)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # Defensive: a query whose keys so far are all masked keeps m = -inf, and
        # exp(-inf - -inf) is NaN, so offset by 0 instead. No stored query gets
        # here while BLOCK_M <= BLOCK_N: this loop runs first, and its first tile
        # holds one of each query's keys.
        m_off = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_off)
        p = tl.exp(s - m_off[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        m_i = m_new

    for j0 in range(old_lo, total, BLOCK_N):
        j = j0 + tl.arange(0, BLOCK_N)
        valid = j < total
        in_source = (j < e1) | ((j >= e2) & (j < e3))
        pos = tl.where(j < e1, s0 + j,
              tl.where(j < e2, s1 + j - e1,
              tl.where(j < e3, s2 + j - e2,
              tl.where(j < e4, s3 + j - e3, s4 + j - e4))))
        ptrs = slot_base + pos[:, None] * s_cp + offs_d[None, :]
        if HAS_SOURCE and SPLIT_LOADS:
            # Work around AMD Triton 3.7's TritonAMDGPUCanonicalizePointers
            # assert on a single load through a pointer select between two bases.
            source_ptrs = source_base + pos[:, None] * s_pos + offs_d[None, :]
            from_source = valid[:, None] & in_source[:, None]
            from_slot = valid[:, None] & ~in_source[:, None]
            k = tl.where(from_source, tl.load(source_ptrs, mask=from_source, other=0.0),
                         tl.load(ptrs, mask=from_slot, other=0.0))
            v = tl.where(from_source, tl.load(source_ptrs + D, mask=from_source, other=0.0),
                         tl.load(ptrs + D, mask=from_slot, other=0.0))
        else:
            if HAS_SOURCE:
                source_ptrs = source_base + pos[:, None] * s_pos + offs_d[None, :]
                ptrs = tl.where(in_source[:, None], source_ptrs, ptrs)
            k = tl.load(ptrs, mask=valid[:, None], other=0.0)
            v = tl.load(ptrs + D, mask=valid[:, None], other=0.0)
        seen = mask_m[:, None] & valid[None, :]
        if PER_QUERY:
            rel = total + offs_m[:, None] - j[None, :]
            seen = seen & (rel <= window)
        else:
            rel = total + offs_m[:, None] - j[None, :] + T - 1
        s = _scores(q, k, bias_rows, rel, seen, sm_scale, HAS_BIAS, PRECISION)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_off = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_off)
        p = tl.exp(s - m_off[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(o_ptr + n * s_on + offs_m[:, None] * s_ot + h * s_oh + offs_d[None, :], out,
             mask=mask_m[:, None])


@triton.jit
def _bounded_store_kernel(
    k_ptr, v_ptr, cache_ptr, table_ptr,
    H,
    s_kn, s_kh, s_kt,
    s_cs, s_cr, s_ch, s_cp,
    ROWS: tl.constexpr, ROW_INTS: tl.constexpr, NUM_READS: tl.constexpr, REVERSE: tl.constexpr,
    HEAD: tl.constexpr,
    BLOCK_T: tl.constexpr, D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_nh = tl.program_id(1)
    n = pid_nh // H
    h = pid_nh % H
    b = n // ROWS
    c = n % ROWS
    row = table_ptr + b * ROW_INTS
    slot = tl.load(row).to(tl.int64)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, D)
    for w in tl.static_range(3):
        base = row + HEAD + 2 * NUM_READS + 3 * w
        offset = tl.load(base)
        start = tl.load(base + 1)
        count = tl.load(base + 2)
        mask = offs_t < count
        fresh = offset - offs_t if REVERSE else offset + offs_t
        src = n * s_kn + h * s_kh + fresh[:, None] * s_kt + offs_d[None, :]
        k = tl.load(k_ptr + src, mask=mask[:, None])
        v = tl.load(v_ptr + src, mask=mask[:, None])
        dst = cache_ptr + slot * s_cs + c * s_cr + h * s_ch + (start + offs_t)[:, None] * s_cp + offs_d[None, :]
        tl.store(dst, k, mask=mask[:, None])
        tl.store(dst + D, v, mask=mask[:, None])


_BLOCK_N_CANDIDATES = (64, 32, 16)


def _tile_smem_bytes(block_m: int, block_n: int, row_bytes: int) -> int:
    """One-stage operand-tile shared-memory footprint in bytes: Q ``[BLOCK_M, D]``,
    K ``[BLOCK_N, D]``, and V ``[BLOCK_N, D]`` at ``row_bytes = D * element_size``."""
    return (block_m + 2 * block_n) * row_bytes


def _block_n_for_smem(row_bytes: int, smem: int | None) -> int:
    """Largest key tile width in ``(64, 32, 16)`` whose one-stage Q+K+V tile
    footprint fits ``smem`` bytes at the largest ``BLOCK_M`` used for
    ``row_bytes`` (64 when ``row_bytes <= 256``, else 16).

    Examples (``BLOCK_N=64`` one-stage tile bytes):
    - ``row_bytes <= 256`` (bf16/fp16 D<=128, fp32 D<=64): <= 48 KiB -> 64 on >= 64 KiB GPUs.
    - ``row_bytes == 512`` (bf16/fp16 D=256, fp32 D=128): 72 KiB -> 64 on >= 99 KiB GPUs
      (Ada/L40S, A100, H100/H200, gfx950); 32 (40 KiB) on 64 KiB GPUs (MI300X, T4).
    - ``row_bytes == 1024`` (fp32 D=256): 144 KiB -> 64 on >= 160 KiB GPUs (gfx950, A100,
      H100/H200); 32 (80 KiB) on 99 KiB GPUs (Ada/L40S); 16 (48 KiB) on 64 KiB GPUs.
    """
    if smem is None:
        return 64
    max_block_m = 64 if row_bytes <= 256 else 16
    for candidate in _BLOCK_N_CANDIDATES:
        if _tile_smem_bytes(max_block_m, candidate, row_bytes) <= smem:
            return candidate
    return _BLOCK_N_CANDIDATES[-1]


def _block_n(row_bytes: int, device: torch.device) -> int:
    """Key tile width derived from ``device``'s per-block shared-memory budget."""
    return _block_n_for_smem(row_bytes, current_platform.max_shared_mem_per_block(device))


@functools.cache
def _launch_policy(device: torch.device, dtype: torch.dtype, head_dim: int) -> tuple[int, bool]:
    """Cached ``(BLOCK_N, SPLIT_LOADS)`` for ``(device, dtype, head_dim)`` so eager
    launches avoid per-call ``current_platform`` queries."""
    return _block_n(head_dim * dtype.itemsize, device), current_platform.is_rocm()


def bounded_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache: torch.Tensor,
    source: torch.Tensor | None,
    table: torch.Tensor,
    rel_bias: torch.Tensor | None = None,
    ieee: bool = False,
    row_source: tuple[torch.Tensor, torch.Tensor] | None = None,
    window: int | None = None,
) -> torch.Tensor:
    """``q, k, v [B * rows, H, T, D]`` (contiguous) over their retained ranges:
    ``cache [slots, rows, H, cap, 2D]`` and ``source [sources, rows, H, L, 2D]`` (each
    row's own, by the table's index) per ``table [>= B, ROW_INTS]``. A row whose source
    index is -1 reads ``row_source = (storage [slots, rows, H, L', 2D], slots [>= B])``
    at its slot instead. ``rel_bias [B * rows, H, T, R]`` adds to the
    score of query ``i`` and stream key ``j`` its entry ``(n + i) - j + T - 1``,
    ``n`` being the row's retained count (Transformer-XL's position term, which
    depends on the distance alone). With a per-query ``window``
    (``BoundedKVConfig.query_window``) query ``i`` attends only the keys at
    distances ``[0, window]`` from it, and the band is indexed by that distance,
    ``R = window + 1``. Returns ``[B * rows, T, H, D]``."""
    n, h, t, d = q.shape
    rows = cache.shape[1]
    if not tiles_head_dim(d):
        raise ValueError(f"the kernel tiles head_dim, so it must be a power of two >= 16, got {d}")
    if not q.dtype == k.dtype == v.dtype == cache.dtype:
        raise ValueError(f"the cache holds {cache.dtype}; q, k, v are {q.dtype}, {k.dtype}, {v.dtype}")
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert cache.stride(-1) == 1 and table.shape[-1] == ROW_INTS
    has_row_source = row_source is not None
    has_source = source is not None or has_row_source
    if source is None:
        source = cache
        s_src = (0, 0, 0, 0)
    else:
        assert source.dim() == 5 and source.stride(-1) == 1
        s_src = (source.stride(0), source.stride(1), source.stride(2), source.stride(3))
    if has_row_source:
        row_storage, row_slots = row_source
        assert row_storage.dim() == 5 and row_storage.stride(-1) == 1
        s_row = (row_storage.stride(0), row_storage.stride(1), row_storage.stride(2), row_storage.stride(3))
    else:
        row_storage, row_slots, s_row = cache, table, (0, 0, 0, 0)
    has_bias = rel_bias is not None
    if has_bias:
        assert rel_bias.shape[:3] == (n, h, t) and rel_bias.stride(-1) == 1
        if window is not None and rel_bias.shape[3] <= window:
            raise ValueError(f"a per-query band holds window + 1 = {window + 1} distances, got {rel_bias.shape[3]}")
        s_bias = (rel_bias.stride(0), rel_bias.stride(1), rel_bias.stride(2))
    else:
        rel_bias, s_bias = q, (0, 0, 0)
    out = torch.empty(n, t, h, d, device=q.device, dtype=q.dtype)
    # 64-query tiles only where they pay and fit: a short step wastes them, too few
    # programs idle SMs, and past 256 bytes per head row (fp32 at D=128) one
    # overflows shared memory under TF32 and spills thousands of registers under
    # IEEE (H100), where a 16-query tile fits with no spills.
    row_bytes = d * q.element_size()
    block_m = 64 if t > 16 and n * h >= 128 and row_bytes <= 256 else 16
    block_n, split_loads = _launch_policy(q.device, q.dtype, d)
    grid = (triton.cdiv(t, block_m), n * h)
    _bounded_attention_kernel[grid](
        q, k, v, out, cache, source, row_storage, row_slots, table, rel_bias,
        t, h, d ** -0.5, 0 if window is None else window,
        q.stride(0), q.stride(1), q.stride(2),
        cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3),
        *s_src,
        *s_row,
        out.stride(0), out.stride(1), out.stride(2),
        *s_bias,
        ROWS=rows, HAS_SOURCE=has_source, HAS_ROW_SOURCE=has_row_source, HAS_BIAS=has_bias,
        PER_QUERY=window is not None, ROW_INTS=ROW_INTS, HEAD=ROW_HEAD,
        BLOCK_M=block_m, BLOCK_N=block_n, D=d, PRECISION="ieee" if ieee else "tf32",
        SPLIT_LOADS=split_loads,
    )
    return out


def bounded_store(
    k: torch.Tensor, v: torch.Tensor, cache: torch.Tensor, table: torch.Tensor, reverse: bool = False,
) -> None:
    """This step's ``k, v [B * rows, H, T, D]`` into the slots per ``table``'s writes
    (a range's tokens counting down from its offset when ``reverse``)."""
    n, h, t, d = k.shape
    assert k.is_contiguous() and v.is_contiguous() and cache.stride(-1) == 1
    block_t = 64
    grid = (triton.cdiv(t, block_t), n * h)
    _bounded_store_kernel[grid](
        k, v, cache, table, h,
        k.stride(0), k.stride(1), k.stride(2),
        cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3),
        ROWS=cache.shape[1], ROW_INTS=ROW_INTS, NUM_READS=NUM_READS, REVERSE=reverse, HEAD=ROW_HEAD,
        BLOCK_T=block_t, D=d,
    )


assert NUM_READS == 5 and NUM_WRITES == 3, "the kernels unroll five reads and three writes"
