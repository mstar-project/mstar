"""Mamba-2 (SSD) recurrence over a recurrent state pool.

Two entry points, mirroring ``causal_conv1d``: ``mamba2_state_update`` is the
single-token step, one Triton program per (row, head), reading and writing the
pool's ``[max_slots, H, P, N]`` block in place through per-row slot indices;
``mamba2_scan`` is the sequential reference over a whole sequence, used for
prefill (a system prompt is short and runs eagerly) and as the oracle the
kernel is tested against.

The recurrence, per head ``h`` with ``P`` channels and an ``N``-wide state,
grouped ``B``/``C`` shared by ``H / G`` consecutive heads:

    dt  = clamp(softplus(dt + dt_bias), time_step_limit)
    S  <- exp(dt * A) * S + (dt * x) B^T          S: [P, N]
    y   = S C + D * x

which is HF's ``NemotronHMamba2Mixer`` / ``mamba_ssm.selective_state_update``
with ``dt_softplus=True`` and the kernel's contiguous group-to-head mapping.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from mstar.utils.mamba_ssm_kernels import resolve_mamba_chunk_scan

logger = logging.getLogger(__name__)

PAD_SLOT_ID = -1
_MAMBA_CHUNK_SIZE = 256
_TORCH_CHUNK_SIZE = 64
MAMBA2_PREFILL_CHUNK = 128


@triton.jit
def _softplus(x):
    # torch.nn.functional.softplus with its default threshold of 20
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)


@triton.jit
def _mamba2_state_update_kernel(
    x_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, dt_bias_ptr, state_ptr, slots_ptr, out_ptr,
    stride_x_row, stride_x_head, stride_x_p,
    stride_dt_row, stride_dt_head,
    stride_b_row, stride_b_group, stride_b_n,
    stride_c_row, stride_c_group, stride_c_n,
    stride_s_slot, stride_s_head, stride_s_p, stride_s_n,
    stride_o_row, stride_o_head, stride_o_p,
    heads_per_group, dt_min, dt_max, pad_slot_id,
    HEAD_DIM: tl.constexpr, STATE: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_D: tl.constexpr, HAS_DT_BIAS: tl.constexpr, DT_SOFTPLUS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    offs_p = tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)
    mask_p = offs_p < HEAD_DIM
    mask_n = offs_n < STATE
    out_ptrs = out_ptr + row * stride_o_row + head * stride_o_head + offs_p * stride_o_p

    slot = tl.load(slots_ptr + row)
    if slot == pad_slot_id:
        # NO_SLOT: no state to read or write for this row; its output is
        # defined (zeros) rather than whatever the buffer held. (The sink
        # slot, when the pool has one, is a real index and absorbs the write.)
        tl.store(out_ptrs, tl.zeros([BLOCK_P], dtype=tl.float32).to(out_ptr.dtype.element_ty), mask=mask_p)
        return
    group = head // heads_per_group

    x = tl.load(
        x_ptr + row * stride_x_row + head * stride_x_head + offs_p * stride_x_p,
        mask=mask_p, other=0.0,
    ).to(tl.float32)
    dt = tl.load(dt_ptr + row * stride_dt_row + head * stride_dt_head).to(tl.float32)
    if HAS_DT_BIAS:
        dt = dt + tl.load(dt_bias_ptr + head).to(tl.float32)
    if DT_SOFTPLUS:
        dt = _softplus(dt)
    dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)
    a = tl.load(a_ptr + head).to(tl.float32)
    da = tl.exp(dt * a)

    bv = tl.load(
        b_ptr + row * stride_b_row + group * stride_b_group + offs_n * stride_b_n,
        mask=mask_n, other=0.0,
    ).to(tl.float32)
    cv = tl.load(
        c_ptr + row * stride_c_row + group * stride_c_group + offs_n * stride_c_n,
        mask=mask_n, other=0.0,
    ).to(tl.float32)

    s_ptrs = (
        state_ptr + slot.to(tl.int64) * stride_s_slot + head * stride_s_head
        + offs_p[:, None] * stride_s_p + offs_n[None, :] * stride_s_n
    )
    mask_pn = mask_p[:, None] & mask_n[None, :]
    s = tl.load(s_ptrs, mask=mask_pn, other=0.0).to(tl.float32)
    s = s * da + (dt * x)[:, None] * bv[None, :]
    tl.store(s_ptrs, s.to(s_ptrs.dtype.element_ty), mask=mask_pn)

    y = tl.sum(s * cv[None, :], axis=1)
    if HAS_D:
        y = y + tl.load(d_ptr + head).to(tl.float32) * x
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask_p)


def _effective_dt(
    dt: torch.Tensor, dt_bias: torch.Tensor | None, dt_softplus: bool,
    time_step_limit: tuple[float, float],
) -> torch.Tensor:
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = torch.nn.functional.softplus(dt)
    lo, hi = time_step_limit
    if lo > 0.0 or math.isfinite(hi):
        dt = dt.clamp(min=lo, max=hi)
    return dt


def _expand_groups(t: torch.Tensor, num_heads: int) -> torch.Tensor:
    """``[..., G, N] -> [..., H, N]``: head ``h`` reads group ``h // (H / G)``."""
    return t.repeat_interleave(num_heads // t.shape[-2], dim=-2)


def mamba2_state_update_torch(
    x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    state: torch.Tensor, slot_indices: torch.Tensor,
    d: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    pad_slot_id: int = PAD_SLOT_ID,
) -> torch.Tensor:
    """Reference for ``mamba2_state_update`` in plain torch (any device)."""
    rows, num_heads, _ = x.shape
    live = slot_indices != pad_slot_id
    idx = slot_indices[live].long()
    dt = _effective_dt(dt, dt_bias, dt_softplus, time_step_limit)[live]      # [n, H]
    da = torch.exp(dt * a.float())                                            # [n, H]
    xb = x[live].float()                                                      # [n, H, P]
    bx = _expand_groups(b[live].float(), num_heads)                           # [n, H, N]
    cx = _expand_groups(c[live].float(), num_heads)
    s = state.index_select(0, idx).float()                                    # [n, H, P, N]
    s = da[:, :, None, None] * s + (dt[:, :, None] * xb)[..., None] * bx[:, :, None, :]
    state.index_copy_(0, idx, s.to(state.dtype))
    y = torch.einsum("bhpn,bhn->bhp", s, cx)
    if d is not None:
        y = y + d.float().view(1, -1, 1) * xb
    out = x.new_zeros(x.shape)
    out[live] = y.to(x.dtype)
    return out


def mamba2_state_update(
    x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    state: torch.Tensor, slot_indices: torch.Tensor,
    d: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    pad_slot_id: int = PAD_SLOT_ID,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """One Mamba-2 step per row, state read and written in the pool in place.

    ``x`` ``[rows, H, P]``, ``dt`` ``[rows, H]`` (raw: bias, softplus and the
    clamp are applied here), ``a`` = ``-exp(A_log)`` ``[H]``, ``b``/``c``
    ``[rows, G, N]``, ``state`` ``[max_slots, H, P, N]`` (fp32 or bf16),
    ``slot_indices`` ``[rows]`` int32 (``pad_slot_id`` rows are skipped). Returns
    ``y`` ``[rows, H, P]`` in ``x``'s dtype. Every row must address a distinct
    slot except rows sharing the pool's sink slot, whose writes nobody reads.
    """
    if x.device.type != "cuda":
        return mamba2_state_update_torch(
            x, dt, a, b, c, state, slot_indices, d=d, dt_bias=dt_bias,
            dt_softplus=dt_softplus, time_step_limit=time_step_limit, pad_slot_id=pad_slot_id,
        )
    rows, num_heads, head_dim = x.shape
    num_groups, state_size = b.shape[1], b.shape[2]
    assert c.shape == b.shape and state.shape[1:] == (num_heads, head_dim, state_size), (
        x.shape, b.shape, c.shape, state.shape,
    )
    assert num_heads % num_groups == 0
    if out is None:
        out = torch.empty_like(x)
    if rows == 0:
        return out
    lo, hi = time_step_limit
    hi = float(hi) if math.isfinite(hi) else float(torch.finfo(torch.float32).max)
    dummy = a  # stands in for absent optional pointers; never read
    grid = (rows, num_heads)
    _mamba2_state_update_kernel[grid](
        x, dt, a, b, c,
        d if d is not None else dummy,
        dt_bias if dt_bias is not None else dummy,
        state, slot_indices.to(torch.int32), out,
        x.stride(0), x.stride(1), x.stride(2),
        dt.stride(0), dt.stride(1),
        b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        state.stride(0), state.stride(1), state.stride(2), state.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        num_heads // num_groups, float(lo), hi, pad_slot_id,
        HEAD_DIM=head_dim, STATE=state_size,
        BLOCK_P=triton.next_power_of_2(head_dim), BLOCK_N=triton.next_power_of_2(state_size),
        HAS_D=d is not None, HAS_DT_BIAS=dt_bias is not None, DT_SOFTPLUS=dt_softplus,
    )
    return out


def _get_mamba_chunk_scan():
    """Return the shared fused Triton ``mamba_chunk_scan_combined`` kernel, or None."""
    return resolve_mamba_chunk_scan()


def mamba2_scan_sequential(
    x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    h0: torch.Tensor | None,
    d: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential SSD reference over one sequence: ``x`` ``[L, H, P]``, ``dt``
    ``[L, H]``, ``b``/``c`` ``[L, G, N]``, ``h0`` ``[H, P, N]`` or None (zeros).
    Returns ``(y [L, H, P], final state [H, P, N] fp32)``."""
    seq_len, num_heads, head_dim = x.shape
    state_size = b.shape[-1]
    dt = _effective_dt(dt, dt_bias, dt_softplus, time_step_limit)             # [L, H]
    da = torch.exp(dt * a.float())
    bx = _expand_groups(b.float(), num_heads)                                 # [L, H, N]
    cx = _expand_groups(c.float(), num_heads)
    xf = x.float()
    s = h0.float() if h0 is not None else xf.new_zeros(num_heads, head_dim, state_size)
    ys = []
    for t in range(seq_len):
        s = da[t].view(-1, 1, 1) * s + (dt[t].unsqueeze(-1) * xf[t]).unsqueeze(-1) * bx[t].unsqueeze(1)
        ys.append(torch.einsum("hpn,hn->hp", s, cx[t]))
    y = torch.stack(ys, dim=0) if ys else xf.new_zeros(0, num_heads, head_dim)
    if d is not None:
        y = y + d.float().view(1, -1, 1) * xf
    return y.to(x.dtype), s


def mamba2_scan_chunked_torch(
    x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    h0: torch.Tensor | None,
    d: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    chunk_size: int = _TORCH_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized chunked SSD scan in pure PyTorch (CPU or CUDA fallback)."""
    seq_len, num_heads, head_dim = x.shape
    state_size = b.shape[-1]
    xf = x.float()
    if seq_len == 0:
        s0 = h0.float().clone() if h0 is not None else xf.new_zeros(num_heads, head_dim, state_size)
        return x.new_zeros(0, num_heads, head_dim), s0
    if seq_len <= 16:
        return mamba2_scan_sequential(
            x, dt, a, b, c, h0, d=d, dt_bias=dt_bias,
            dt_softplus=dt_softplus, time_step_limit=time_step_limit,
        )

    dt_eff = _effective_dt(dt, dt_bias, dt_softplus, time_step_limit)         # [L, H]
    g = dt_eff * a.float()                                                    # [L, H]
    bx = _expand_groups(b.float(), num_heads)                                 # [L, H, N]
    cx = _expand_groups(c.float(), num_heads)                                 # [L, H, N]
    x_scaled = xf * dt_eff.unsqueeze(-1)                                      # [L, H, P]

    pad = (-seq_len) % chunk_size
    if pad:
        g = torch.nn.functional.pad(g, (0, 0, 0, pad))
        bx = torch.nn.functional.pad(bx, (0, 0, 0, 0, 0, pad))
        cx = torch.nn.functional.pad(cx, (0, 0, 0, 0, 0, pad))
        x_scaled = torch.nn.functional.pad(x_scaled, (0, 0, 0, 0, 0, pad))

    n_chunks = g.shape[0] // chunk_size
    g_c = g.view(n_chunks, chunk_size, num_heads)                             # [K, C, H]
    b_c = bx.view(n_chunks, chunk_size, num_heads, state_size)                # [K, C, H, N]
    c_c = cx.view(n_chunks, chunk_size, num_heads, state_size)                # [K, C, H, N]
    x_c = x_scaled.view(n_chunks, chunk_size, num_heads, head_dim)            # [K, C, H, P]

    G = g_c.cumsum(dim=1)                                                     # [K, C, H]
    tril = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=x.device).tril()
    # G[:, :, None, :] is G_t [K, C, 1, H], G[:, None, :, :] is G_s [K, 1, C, H]
    diff = G[:, :, None, :] - G[:, None, :, :]
    L_mat = torch.exp(diff.masked_fill(~tril[None, :, :, None], float("-inf")))  # [K, C, C, H]

    # Intra-chunk output: sum_{s<=t} L[k, t, s, h] * (C[k, t, h] . B[k, s, h]) * x_scaled[k, s, h, p]
    cb = torch.einsum("kthn,kshn->ktsh", c_c, b_c) * L_mat                    # [K, C, C, H]
    y_diag = torch.einsum("ktsh,kshp->kthp", cb, x_c)                         # [K, C, H, P]

    # Chunk-local final states (from zero initial state); scale x_c first to avoid a 5D intermediate.
    decay_to_end = torch.exp(G[:, -1:, :] - G)                                # [K, C, H]
    chunk_states = torch.einsum("kchp,kchn->khpn", x_c * decay_to_end.unsqueeze(-1), b_c)  # [K, H, P, N]

    # Inter-chunk recurrence (only K = ceil(L / 64) iterations)
    chunk_decay = torch.exp(G[:, -1, :])                                      # [K, H]
    s = h0.float() if h0 is not None else xf.new_zeros(num_heads, head_dim, state_size)
    prev_states = []
    for k_idx in range(n_chunks):
        prev_states.append(s)
        s = chunk_decay[k_idx].view(-1, 1, 1) * s + chunk_states[k_idx]
    prev_s = torch.stack(prev_states, dim=0)                                  # [K, H, P, N]

    # Scale c_c first so torch.einsum doesn't materialize a [K, C, H, P, N] intermediate without opt_einsum.
    decay_from_start = torch.exp(G)                                           # [K, C, H]
    y_off = torch.einsum("khpn,kchn->kchp", prev_s, c_c * decay_from_start.unsqueeze(-1))
    y = (y_diag + y_off).reshape(n_chunks * chunk_size, num_heads, head_dim)[:seq_len]

    # If padded, recover exact state at token `seq_len - 1` (last real token in last chunk)
    if pad:
        real_last = chunk_size - pad - 1
        last_prev = prev_states[-1]
        g_last = G[-1, : real_last + 1, :]                                    # [R, H]
        decay_real_end = torch.exp(g_last[-1:, :] - g_last)                   # [R, H]
        s = (
            torch.exp(g_last[-1]).view(-1, 1, 1) * last_prev
            + torch.einsum(
                "rhp,rhn->hpn",
                x_c[-1, : real_last + 1] * decay_real_end.unsqueeze(-1),
                b_c[-1, : real_last + 1],
            )
        )

    if d is not None:
        y = y + d.float().view(1, -1, 1) * xf
    return y.to(x.dtype), s


def mamba2_scan(
    x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    h0: torch.Tensor | None,
    d: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    *,
    chunk_scan_fn: Any = ...,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked SSD scan over one sequence: ``x`` ``[L, H, P]``, ``dt`` ``[L, H]``,
    ``b``/``c`` ``[L, G, N]``, ``h0`` ``[H, P, N]`` or None (zeros).
    Returns ``(y [L, H, P], final state [H, P, N] fp32)``.

    Dispatches to the fused Triton ``mamba_chunk_scan_combined`` kernel on CUDA
    when available, falling back to vectorized chunked PyTorch SSD."""
    if x.shape[0] == 0:
        s0 = (
            h0.float().clone()
            if h0 is not None
            else x.new_zeros(x.shape[1], x.shape[2], b.shape[-1], dtype=torch.float32)
        )
        return x.new_zeros(0, x.shape[1], x.shape[2]), s0

    if x.device.type == "cuda":
        fn = _get_mamba_chunk_scan() if chunk_scan_fn is ... else chunk_scan_fn
        if fn is not None:
            init = None if h0 is None else h0.unsqueeze(0).to(torch.float32).contiguous()
            y, final = fn(
                x.unsqueeze(0).contiguous(),
                dt.unsqueeze(0).contiguous(),
                a.float().contiguous(),
                b.unsqueeze(0).contiguous(),
                c.unsqueeze(0).contiguous(),
                chunk_size=_MAMBA_CHUNK_SIZE,
                D=None if d is None else d.to(x.dtype).contiguous(),
                z=None,
                dt_bias=None if dt_bias is None else dt_bias.float().contiguous(),
                initial_states=init,
                dt_softplus=dt_softplus,
                dt_limit=time_step_limit,
                return_final_states=True,
            )
            return y[0].to(x.dtype), final[0].float()

    return mamba2_scan_chunked_torch(
        x, dt, a, b, c, h0, d=d, dt_bias=dt_bias,
        dt_softplus=dt_softplus, time_step_limit=time_step_limit,
    )


def mamba2_scan_batched(
    x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
    h0: torch.Tensor | None,
    d: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    *,
    chunk_scan_fn: Any = ...,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused batched Triton SSD scan for ``[B, L, ...]`` inputs on CUDA, or None
    when the fused kernel is unavailable."""
    if x.device.type != "cuda":
        return None
    fn = _get_mamba_chunk_scan() if chunk_scan_fn is ... else chunk_scan_fn
    if fn is None:
        return None
    init = None if h0 is None else h0.to(torch.float32).contiguous()
    y, final = fn(
        x.contiguous(),
        dt.contiguous(),
        a.float().contiguous(),
        b.contiguous(),
        c.contiguous(),
        chunk_size=_MAMBA_CHUNK_SIZE,
        D=None if d is None else d.to(x.dtype).contiguous(),
        z=None,
        dt_bias=None if dt_bias is None else dt_bias.float().contiguous(),
        initial_states=init,
        dt_softplus=dt_softplus,
        dt_limit=time_step_limit,
        return_final_states=True,
    )
    return y.to(x.dtype), final.float()


# ---------------------------------------------------------------------------
# CUDA-graph-capturable packed varlen Mamba-2 prefill (Triton)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mamba2Varlen:
    """Device view of a packed varlen Mamba-2 prefill layout (see ``mamba2_varlen_layout``)."""

    num_spans: int
    num_chunks: int
    chunk: int
    starts: torch.Tensor         # [N] int32
    lens: torch.Tensor           # [N] int32
    chunk_offsets: torch.Tensor  # [N] int32
    chunks: torch.Tensor         # [2 * num_chunks] int32: flattened (span, chunk_in_span)
    snap_off: torch.Tensor | None = None   # [2 * N] int32 (0: none)
    snap_slot: torch.Tensor | None = None  # [2 * N] int32


def mamba2_static_chunks(num_spans: int, num_tokens: int, chunk: int = MAMBA2_PREFILL_CHUNK) -> int:
    """Chunk-table capacity holding any split of ``num_tokens`` across ``num_spans`` spans."""
    return max(1, num_tokens // chunk + num_spans)


def mamba2_varlen_layout(
    spans: Sequence[int],
    num_tokens: int | None = None,
    chunk: int = MAMBA2_PREFILL_CHUNK,
    snapshots: Sequence[tuple[int, int, int]] | None = None,
    null_slot_id: int = PAD_SLOT_ID,
) -> list[int]:
    """Pack per-span starts, lengths, chunk offsets, optional snapshot slots, and the
    ``(span, chunk_in_span)`` table into one flat ``int32`` host list.

    When ``num_tokens`` is given (a capture bucket), the chunk table is padded to
    ``mamba2_static_chunks(len(spans), num_tokens, chunk)`` with ``(-1, 0)`` sentinels
    so a captured graph replays any split of those tokens with fixed launch geometry.
    """
    n = len(spans)
    starts: list[int] = []
    lens: list[int] = []
    chunk_offsets: list[int] = []
    table: list[int] = []
    pos = 0
    for row_idx, raw_len in enumerate(spans):
        length = max(int(raw_len), 0)
        starts.append(pos)
        lens.append(length)
        pos += length
        chunk_offsets.append(len(table) // 2)
        for c in range((length + chunk - 1) // chunk):
            table.append(row_idx)
            table.append(c)

    if num_tokens is not None:
        cap = mamba2_static_chunks(n, num_tokens, chunk)
        cur = len(table) // 2
        assert cur <= cap and pos <= num_tokens, (cur, cap, pos, num_tokens)
        if cur < cap:
            table.extend((-1, 0) * (cap - cur))
    elif not table:
        table.extend((-1, 0))

    snap: list[int] = []
    if snapshots is not None:
        snap_off = [0] * (2 * n)
        snap_slot = [null_slot_id] * (2 * n)
        for row_idx, offset, slot in snapshots:
            at = 2 * row_idx + (1 if snap_off[2 * row_idx] != 0 else 0)
            assert at < 2 * (row_idx + 1) and snap_off[at] == 0, (
                row_idx, offset, snap_off[2 * row_idx : 2 * row_idx + 2],
            )
            assert 0 < offset <= lens[row_idx], (row_idx, offset, lens[row_idx])
            snap_off[at] = int(offset)
            snap_slot[at] = int(slot)
        snap = [*snap_off, *snap_slot]

    return [*starts, *lens, *chunk_offsets, *snap, *table]


def mamba2_varlen_view(
    layout: torch.Tensor,
    num_spans: int,
    *,
    chunk: int = MAMBA2_PREFILL_CHUNK,
    has_snapshots: bool = False,
) -> Mamba2Varlen:
    """Slice a device ``layout`` tensor (from ``mamba2_varlen_layout``) into a :class:`Mamba2Varlen`."""
    n = num_spans
    s = 4 * n if has_snapshots else 0
    num_chunks = (layout.numel() - 3 * n - s) // 2
    return Mamba2Varlen(
        num_spans=n,
        num_chunks=num_chunks,
        chunk=chunk,
        starts=layout[:n],
        lens=layout[n : 2 * n],
        chunk_offsets=layout[2 * n : 3 * n],
        chunks=layout[3 * n + s :],
        snap_off=layout[3 * n : 5 * n] if has_snapshots else None,
        snap_slot=layout[5 * n : 7 * n] if has_snapshots else None,
    )


@triton.jit
def _mamba2_chunk_cumsum_kernel(
    dt_ptr, a_ptr, dt_bias_ptr,
    starts_ptr, lens_ptr, slots_ptr, chunks_ptr,
    dA_cs_out_ptr, dt_eff_out_ptr, dA_last_out_ptr,
    stride_dt_t, stride_dt_h,
    num_heads, dt_min, dt_max, pad_slot_id,
    CHUNK: tl.constexpr, HAS_DT_BIAS: tl.constexpr, DT_SOFTPLUS: tl.constexpr,
):
    cid = tl.program_id(0)
    head = tl.program_id(1)
    span = tl.load(chunks_ptr + cid * 2)
    c = tl.load(chunks_ptr + cid * 2 + 1)
    if span < 0:
        return
    slot = tl.load(slots_ptr + span)
    if slot == pad_slot_id:
        return
    length = tl.load(lens_ptr + span)
    start = tl.load(starts_ptr + span)
    seg_start = start + c * CHUNK
    seg_len = tl.minimum(CHUNK, length - c * CHUNK)
    if seg_len <= 0:
        return

    offs_t = tl.arange(0, CHUNK)
    mask_t = offs_t < seg_len
    t_idx = (seg_start + offs_t).to(tl.int64)
    dt = tl.load(dt_ptr + t_idx * stride_dt_t + head * stride_dt_h, mask=mask_t, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        dt = dt + tl.load(dt_bias_ptr + head).to(tl.float32)
    if DT_SOFTPLUS:
        dt = _softplus(dt)
    dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)
    dt = tl.where(mask_t, dt, 0.0)

    a = tl.load(a_ptr + head).to(tl.float32)
    dA = dt * a
    dA_cs = tl.cumsum(dA, axis=0)
    dA_last = tl.sum(dA, axis=0)

    ch_idx = cid.to(tl.int64) * num_heads + head
    tl.store(dA_cs_out_ptr + ch_idx * CHUNK + offs_t, dA_cs)
    tl.store(dt_eff_out_ptr + ch_idx * CHUNK + offs_t, dt)
    tl.store(dA_last_out_ptr + ch_idx, dA_last)


@triton.jit
def _mamba2_chunk_state_kernel(
    x_ptr, b_ptr,
    starts_ptr, lens_ptr, slots_ptr, chunks_ptr,
    dA_cs_ptr, dt_eff_ptr, dA_last_ptr, chunk_states_out_ptr,
    stride_x_t, stride_x_h, stride_x_p,
    stride_b_t, stride_b_g, stride_b_n,
    num_heads, heads_per_group, pad_slot_id,
    CHUNK: tl.constexpr, HEAD_DIM: tl.constexpr, STATE: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    cid = tl.program_id(0)
    head = tl.program_id(1)
    tile_id = tl.program_id(2)
    span = tl.load(chunks_ptr + cid * 2)
    c = tl.load(chunks_ptr + cid * 2 + 1)
    if span < 0:
        return
    slot = tl.load(slots_ptr + span)
    if slot == pad_slot_id:
        return
    length = tl.load(lens_ptr + span)
    start = tl.load(starts_ptr + span)
    seg_start = start + c * CHUNK
    seg_len = tl.minimum(CHUNK, length - c * CHUNK)
    if seg_len <= 0:
        return

    num_tiles_n = tl.cdiv(STATE, BLOCK_N)
    pid_p = tile_id // num_tiles_n
    pid_n = tile_id % num_tiles_n
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < HEAD_DIM
    mask_n = offs_n < STATE

    ch_idx = cid.to(tl.int64) * num_heads + head
    dA_last = tl.load(dA_last_ptr + ch_idx)
    group = head // heads_per_group

    state = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    offs_k_base = tl.arange(0, BLOCK_K)
    for k0 in tl.static_range(0, CHUNK, BLOCK_K):
        offs_t = k0 + offs_k_base
        mask_t = offs_t < seg_len
        dA_cs = tl.load(dA_cs_ptr + ch_idx * CHUNK + offs_t)
        dt = tl.load(dt_eff_ptr + ch_idx * CHUNK + offs_t)
        scale = tl.where(mask_t, tl.exp(tl.minimum(dA_last - dA_cs, 0.0)) * dt, 0.0)
        t_idx = (seg_start + offs_t).to(tl.int64)
        x_val = tl.load(
            x_ptr + t_idx[:, None] * stride_x_t + head * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_t[:, None] & mask_p[None, :], other=0.0,
        )
        b_val = tl.load(
            b_ptr + t_idx[:, None] * stride_b_t + group * stride_b_g + offs_n[None, :] * stride_b_n,
            mask=mask_t[:, None] & mask_n[None, :], other=0.0,
        )
        x_scaled = (x_val.to(tl.float32) * scale[:, None]).to(x_ptr.dtype.element_ty)
        state += tl.dot(tl.trans(x_scaled), b_val)

    st_ptrs = chunk_states_out_ptr + (ch_idx * HEAD_DIM + offs_p[:, None]) * STATE + offs_n[None, :]
    tl.store(st_ptrs, state, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit
def _maybe_save_snapshot(
    s, s_next, snap_off, snap_slot, c_start, c_end,
    x_ptr, b_ptr, dA_cs_ptr, dt_eff_ptr, ssm_pool_ptr,
    ch_idx, start, head, group, offs_p, offs_n, mask_p, mask_n, mask_pn, pool_base,
    stride_x_t, stride_x_h, stride_x_p,
    stride_b_t, stride_b_g, stride_b_n, stride_s_slot,
    pad_slot_id, null_slot_id,
    CHUNK: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Store snapshot into ``ssm_pool[snap_slot]`` if ``snap_off`` falls inside ``(c_start, c_end]``."""
    valid = (snap_slot != pad_slot_id) & (snap_slot != null_slot_id)
    if snap_off > c_start and snap_off <= c_end and valid:
        if snap_off == c_end:
            s_snap = s_next
        else:
            rem = snap_off - c_start
            dA_rem = tl.load(dA_cs_ptr + ch_idx * CHUNK + (rem - 1))
            acc = tl.exp(dA_rem) * s
            offs_k_base = tl.arange(0, BLOCK_K)
            seg_start = start + c_start
            for k0 in tl.static_range(0, CHUNK, BLOCK_K):
                offs_t = k0 + offs_k_base
                mask_t = offs_t < rem
                dA_cs = tl.load(dA_cs_ptr + ch_idx * CHUNK + offs_t)
                dt_eff = tl.load(dt_eff_ptr + ch_idx * CHUNK + offs_t)
                scale = tl.where(mask_t, tl.exp(tl.minimum(dA_rem - dA_cs, 0.0)) * dt_eff, 0.0)
                t_idx = (seg_start + offs_t).to(tl.int64)
                x_val = tl.load(
                    x_ptr + t_idx[:, None] * stride_x_t + head * stride_x_h + offs_p[None, :] * stride_x_p,
                    mask=mask_t[:, None] & mask_p[None, :], other=0.0,
                )
                b_val = tl.load(
                    b_ptr + t_idx[:, None] * stride_b_t + group * stride_b_g + offs_n[None, :] * stride_b_n,
                    mask=mask_t[:, None] & mask_n[None, :], other=0.0,
                )
                x_scaled = (x_val.to(tl.float32) * scale[:, None]).to(x_ptr.dtype.element_ty)
                acc += tl.dot(tl.trans(x_scaled), b_val)
            s_snap = acc
        tl.store(
            ssm_pool_ptr + snap_slot.to(tl.int64) * stride_s_slot + pool_base,
            s_snap.to(ssm_pool_ptr.dtype.element_ty), mask=mask_pn,
        )


@triton.jit
def _mamba2_state_passing_kernel(
    x_ptr, b_ptr,
    starts_ptr, lens_ptr, chunk_offsets_ptr, slots_ptr, has_state_ptr,
    snap_off_ptr, snap_slot_ptr,
    dA_cs_ptr, dt_eff_ptr, dA_last_ptr, chunk_states_ptr, prev_states_out_ptr, ssm_pool_ptr,
    stride_x_t, stride_x_h, stride_x_p,
    stride_b_t, stride_b_g, stride_b_n,
    stride_s_slot, stride_s_h, stride_s_p, stride_s_n,
    num_heads, heads_per_group, pad_slot_id, null_slot_id,
    CHUNK: tl.constexpr, HEAD_DIM: tl.constexpr, STATE: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_SNAPSHOTS: tl.constexpr,
):
    span = tl.program_id(0)
    head = tl.program_id(1)
    tile_id = tl.program_id(2)
    slot = tl.load(slots_ptr + span)
    length = tl.load(lens_ptr + span)
    if slot == pad_slot_id or length <= 0:
        return

    num_tiles_n = tl.cdiv(STATE, BLOCK_N)
    pid_p = tile_id // num_tiles_n
    pid_n = tile_id % num_tiles_n
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < HEAD_DIM
    mask_n = offs_n < STATE
    mask_pn = mask_p[:, None] & mask_n[None, :]

    start = tl.load(starts_ptr + span)
    c0 = tl.load(chunk_offsets_ptr + span)
    n_chunks = (length + CHUNK - 1) // CHUNK
    has_init = tl.load(has_state_ptr + span)
    group = head // heads_per_group

    pool_base = head * stride_s_h + offs_p[:, None] * stride_s_p + offs_n[None, :] * stride_s_n
    slot_ptrs = ssm_pool_ptr + slot.to(tl.int64) * stride_s_slot + pool_base
    s = tl.where(has_init != 0, tl.load(slot_ptrs, mask=mask_pn, other=0.0).to(tl.float32), 0.0)

    if HAS_SNAPSHOTS:
        snap_off0 = tl.load(snap_off_ptr + span * 2)
        snap_off1 = tl.load(snap_off_ptr + span * 2 + 1)
        snap_slot0 = tl.load(snap_slot_ptr + span * 2)
        snap_slot1 = tl.load(snap_slot_ptr + span * 2 + 1)
    else:
        snap_off0 = 0
        snap_off1 = 0
        snap_slot0 = pad_slot_id
        snap_slot1 = pad_slot_id

    for c in range(0, n_chunks):
        cid = c0 + c
        ch_idx = cid.to(tl.int64) * num_heads + head
        st_offs = (ch_idx * HEAD_DIM + offs_p[:, None]) * STATE + offs_n[None, :]
        tl.store(prev_states_out_ptr + st_offs, s.to(prev_states_out_ptr.dtype.element_ty), mask=mask_pn)

        dA_last = tl.load(dA_last_ptr + ch_idx)
        cs = tl.load(chunk_states_ptr + st_offs, mask=mask_pn, other=0.0)
        s_next = tl.exp(dA_last) * s + cs

        if HAS_SNAPSHOTS:
            c_start = c * CHUNK
            c_end = tl.minimum(c_start + CHUNK, length)
            _maybe_save_snapshot(
                s, s_next, snap_off0, snap_slot0, c_start, c_end,
                x_ptr, b_ptr, dA_cs_ptr, dt_eff_ptr, ssm_pool_ptr,
                ch_idx, start, head, group, offs_p, offs_n, mask_p, mask_n, mask_pn, pool_base,
                stride_x_t, stride_x_h, stride_x_p, stride_b_t, stride_b_g, stride_b_n, stride_s_slot,
                pad_slot_id, null_slot_id, CHUNK, BLOCK_K,
            )
            _maybe_save_snapshot(
                s, s_next, snap_off1, snap_slot1, c_start, c_end,
                x_ptr, b_ptr, dA_cs_ptr, dt_eff_ptr, ssm_pool_ptr,
                ch_idx, start, head, group, offs_p, offs_n, mask_p, mask_n, mask_pn, pool_base,
                stride_x_t, stride_x_h, stride_x_p, stride_b_t, stride_b_g, stride_b_n, stride_s_slot,
                pad_slot_id, null_slot_id, CHUNK, BLOCK_K,
            )
        s = s_next

    tl.store(slot_ptrs, s.to(ssm_pool_ptr.dtype.element_ty), mask=mask_pn)


@triton.jit
def _mamba2_chunk_cb_kernel(
    b_ptr, c_ptr,
    starts_ptr, lens_ptr, slots_ptr, chunks_ptr,
    cb_out_ptr,
    stride_b_t, stride_b_g, stride_b_n,
    stride_c_t, stride_c_g, stride_c_n,
    num_groups, pad_slot_id,
    CHUNK: tl.constexpr, STATE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Compute group-shared ``CB = C @ B^T`` (lower-triangular blocks) once per group ``G``."""
    num_m_blocks: tl.constexpr = CHUNK // BLOCK_M
    pid0 = tl.program_id(0)
    group = tl.program_id(1)
    cid = pid0 // (num_m_blocks * num_m_blocks)
    rem = pid0 % (num_m_blocks * num_m_blocks)
    m_block = rem // num_m_blocks
    k_block = rem % num_m_blocks
    if k_block > m_block:
        return

    span = tl.load(chunks_ptr + cid * 2)
    c = tl.load(chunks_ptr + cid * 2 + 1)
    if span < 0:
        return
    slot = tl.load(slots_ptr + span)
    if slot == pad_slot_id:
        return
    length = tl.load(lens_ptr + span)
    start = tl.load(starts_ptr + span)
    seg_start = start + c * CHUNK
    seg_len = tl.minimum(CHUNK, length - c * CHUNK)
    m0 = m_block * BLOCK_M
    k0 = k_block * BLOCK_M
    if m0 >= seg_len or k0 >= seg_len:
        return

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_k = k0 + tl.arange(0, BLOCK_M)
    mask_m = offs_m < seg_len
    mask_k = offs_k < seg_len
    tm_idx = (seg_start + offs_m).to(tl.int64)
    tk_idx = (seg_start + offs_k).to(tl.int64)

    cb = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
    offs_n_base = tl.arange(0, BLOCK_N)
    for n0 in tl.static_range(0, STATE, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < STATE
        c_mn = tl.load(
            c_ptr + tm_idx[:, None] * stride_c_t + group * stride_c_g + offs_n[None, :] * stride_c_n,
            mask=mask_m[:, None] & mask_n[None, :], other=0.0,
        )
        b_kn = tl.load(
            b_ptr + tk_idx[:, None] * stride_b_t + group * stride_b_g + offs_n[None, :] * stride_b_n,
            mask=mask_k[:, None] & mask_n[None, :], other=0.0,
        )
        cb += tl.dot(c_mn, tl.trans(b_kn))

    cg_idx = cid.to(tl.int64) * num_groups + group
    cb_ptrs = cb_out_ptr + (cg_idx * CHUNK + offs_m[:, None]) * CHUNK + offs_k[None, :]
    tl.store(cb_ptrs, cb.to(cb_out_ptr.dtype.element_ty))


@triton.jit
def _mamba2_chunk_scan_kernel(
    x_ptr, c_ptr, cb_ptr, d_ptr,
    starts_ptr, lens_ptr, slots_ptr, chunks_ptr,
    dA_cs_ptr, dt_eff_ptr, prev_states_ptr, out_ptr,
    stride_x_t, stride_x_h, stride_x_p,
    stride_c_t, stride_c_g, stride_c_n,
    stride_o_t, stride_o_h, stride_o_p,
    num_heads, num_groups, heads_per_group, pad_slot_id,
    CHUNK: tl.constexpr, HEAD_DIM: tl.constexpr, STATE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_D: tl.constexpr,
):
    num_m_blocks: tl.constexpr = CHUNK // BLOCK_M
    pid0 = tl.program_id(0)
    cid = pid0 // num_m_blocks
    m_block = pid0 % num_m_blocks
    head = tl.program_id(1)
    pid_p = tl.program_id(2)

    span = tl.load(chunks_ptr + cid * 2)
    c = tl.load(chunks_ptr + cid * 2 + 1)
    if span < 0:
        return
    slot = tl.load(slots_ptr + span)
    if slot == pad_slot_id:
        return
    length = tl.load(lens_ptr + span)
    start = tl.load(starts_ptr + span)
    seg_start = start + c * CHUNK
    seg_len = tl.minimum(CHUNK, length - c * CHUNK)
    m0 = m_block * BLOCK_M
    if m0 >= seg_len:
        return

    group = head // heads_per_group
    offs_m = m0 + tl.arange(0, BLOCK_M)
    mask_m = offs_m < seg_len
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < HEAD_DIM

    ch_idx = cid.to(tl.int64) * num_heads + head
    cg_idx = cid.to(tl.int64) * num_groups + group
    dA_cs_m = tl.load(dA_cs_ptr + ch_idx * CHUNK + offs_m)
    tm_idx = (seg_start + offs_m).to(tl.int64)

    # Inter-chunk contribution: (C[m] * exp(dA_cs[m])) @ prev_state.T, tiled over N.
    y = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    exp_dA_m = tl.where(mask_m, tl.exp(dA_cs_m), 0.0)
    offs_n_base = tl.arange(0, BLOCK_N)
    for n0 in tl.static_range(0, STATE, BLOCK_N):
        offs_n = n0 + offs_n_base
        mask_n = offs_n < STATE
        c_mn = tl.load(
            c_ptr + tm_idx[:, None] * stride_c_t + group * stride_c_g + offs_n[None, :] * stride_c_n,
            mask=mask_m[:, None] & mask_n[None, :], other=0.0,
        )
        st_offs = (ch_idx * HEAD_DIM + offs_p[:, None]) * STATE + offs_n[None, :]
        ps_pn = tl.load(prev_states_ptr + st_offs, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
        c_scaled = (c_mn.to(tl.float32) * exp_dA_m[:, None]).to(x_ptr.dtype.element_ty)
        y += tl.dot(c_scaled, tl.trans(ps_pn))

    # Intra-chunk contribution: read precomputed group-shared CB from L2/HBM.
    for k_block in range(0, m_block + 1):
        k0 = k_block * BLOCK_M
        offs_k = k0 + tl.arange(0, BLOCK_M)
        mask_k = offs_k < seg_len
        tk_idx = (seg_start + offs_k).to(tl.int64)

        cb = tl.load(cb_ptr + (cg_idx * CHUNK + offs_m[:, None]) * CHUNK + offs_k[None, :]).to(tl.float32)
        dA_cs_k = tl.load(dA_cs_ptr + ch_idx * CHUNK + offs_k)
        dt_k = tl.load(dt_eff_ptr + ch_idx * CHUNK + offs_k)
        valid_mk = (offs_m[:, None] >= offs_k[None, :]) & mask_m[:, None] & mask_k[None, :]
        decay = tl.where(
            valid_mk,
            tl.exp(tl.minimum(dA_cs_m[:, None] - dA_cs_k[None, :], 0.0)) * dt_k[None, :],
            0.0,
        )
        x_kp = tl.load(
            x_ptr + tk_idx[:, None] * stride_x_t + head * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_k[:, None] & mask_p[None, :], other=0.0,
        )
        y += tl.dot((cb * decay).to(x_ptr.dtype.element_ty), x_kp)

    if HAS_D:
        x_mp = tl.load(
            x_ptr + tm_idx[:, None] * stride_x_t + head * stride_x_h + offs_p[None, :] * stride_x_p,
            mask=mask_m[:, None] & mask_p[None, :], other=0.0,
        )
        y = y + tl.load(d_ptr + head).to(tl.float32) * x_mp.to(tl.float32)

    o_ptrs = out_ptr + tm_idx[:, None] * stride_o_t + head * stride_o_h + offs_p[None, :] * stride_o_p
    tl.store(o_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_p[None, :])


def mamba2_varlen_prefill(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    ssm_pool: torch.Tensor,
    slots: torch.Tensor,
    has_state: torch.Tensor,
    varlen: Mamba2Varlen,
    *,
    d: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    pad_slot_id: int = PAD_SLOT_ID,
    null_slot_id: int = PAD_SLOT_ID,
) -> torch.Tensor:
    """CUDA-graph-capturable packed varlen Mamba-2 chunked SSD prefill against a state pool.

    Reads initial states from ``ssm_pool[slots[i]]`` where ``has_state[i]`` is True, writes
    any requested prefix snapshots in place into ``ssm_pool``, and stores each live span's
    final state back into ``ssm_pool[slots[i]]``. Fixed grid geometry over ``varlen`` with
    zero host reads, so it captures directly into CUDA graphs.
    """
    _, num_heads, head_dim = x.shape
    num_groups, state_size = b.shape[1], b.shape[2]
    assert c.shape == b.shape and ssm_pool.shape[1:] == (num_heads, head_dim, state_size)
    assert num_heads % num_groups == 0

    out = torch.zeros_like(x)
    if varlen.num_spans == 0 or varlen.num_chunks == 0:
        return out

    chunk = varlen.chunk
    block_m = 64
    block_k = 32
    block_p = min(32, max(16, triton.next_power_of_2(head_dim)))
    block_n = min(64, max(16, triton.next_power_of_2(state_size)))
    num_tiles_p = triton.cdiv(head_dim, block_p)
    num_tiles_n = triton.cdiv(state_size, block_n)
    num_tiles_pn = num_tiles_p * num_tiles_n

    lo, hi = time_step_limit
    hi = float(hi) if math.isfinite(hi) else float(torch.finfo(torch.float32).max)
    dummy = a
    heads_per_group = num_heads // num_groups

    dev = x.device
    dA_cs = torch.empty((varlen.num_chunks, num_heads, chunk), dtype=torch.float32, device=dev)
    dt_eff = torch.empty((varlen.num_chunks, num_heads, chunk), dtype=torch.float32, device=dev)
    dA_last = torch.empty((varlen.num_chunks, num_heads), dtype=torch.float32, device=dev)
    chunk_states = torch.empty((varlen.num_chunks, num_heads, head_dim, state_size), dtype=torch.float32, device=dev)
    prev_states = torch.empty((varlen.num_chunks, num_heads, head_dim, state_size), dtype=x.dtype, device=dev)
    cb_buf = torch.empty((varlen.num_chunks, num_groups, chunk, chunk), dtype=x.dtype, device=dev)
    num_m_blocks = chunk // block_m

    slots_i32 = slots.to(torch.int32)
    has_state_u8 = has_state.to(torch.uint8)
    has_snaps = varlen.snap_off is not None and varlen.snap_slot is not None
    snap_off = varlen.snap_off if has_snaps else slots_i32
    snap_slot = varlen.snap_slot if has_snaps else slots_i32

    _mamba2_chunk_cumsum_kernel[(varlen.num_chunks, num_heads)](
        dt, a, dt_bias if dt_bias is not None else dummy,
        varlen.starts, varlen.lens, slots_i32, varlen.chunks,
        dA_cs, dt_eff, dA_last,
        dt.stride(0), dt.stride(1),
        num_heads, float(lo), hi, pad_slot_id,
        CHUNK=chunk, HAS_DT_BIAS=dt_bias is not None, DT_SOFTPLUS=dt_softplus,
        num_warps=4,
    )

    _mamba2_chunk_state_kernel[(varlen.num_chunks, num_heads, num_tiles_pn)](
        x, b,
        varlen.starts, varlen.lens, slots_i32, varlen.chunks,
        dA_cs, dt_eff, dA_last, chunk_states,
        x.stride(0), x.stride(1), x.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        num_heads, heads_per_group, pad_slot_id,
        CHUNK=chunk, HEAD_DIM=head_dim, STATE=state_size,
        BLOCK_P=block_p, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=4, num_stages=3,
    )

    _mamba2_state_passing_kernel[(varlen.num_spans, num_heads, num_tiles_pn)](
        x, b,
        varlen.starts, varlen.lens, varlen.chunk_offsets, slots_i32, has_state_u8,
        snap_off, snap_slot,
        dA_cs, dt_eff, dA_last, chunk_states, prev_states, ssm_pool,
        x.stride(0), x.stride(1), x.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        ssm_pool.stride(0), ssm_pool.stride(1), ssm_pool.stride(2), ssm_pool.stride(3),
        num_heads, heads_per_group, pad_slot_id, null_slot_id,
        CHUNK=chunk, HEAD_DIM=head_dim, STATE=state_size,
        BLOCK_P=block_p, BLOCK_N=block_n, BLOCK_K=block_k,
        HAS_SNAPSHOTS=has_snaps,
        num_warps=4,
    )

    _mamba2_chunk_cb_kernel[(varlen.num_chunks * num_m_blocks * num_m_blocks, num_groups)](
        b, c,
        varlen.starts, varlen.lens, slots_i32, varlen.chunks,
        cb_buf,
        b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        num_groups, pad_slot_id,
        CHUNK=chunk, STATE=state_size,
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=4, num_stages=3,
    )

    _mamba2_chunk_scan_kernel[(varlen.num_chunks * num_m_blocks, num_heads, num_tiles_p)](
        x, c, cb_buf, d if d is not None else dummy,
        varlen.starts, varlen.lens, slots_i32, varlen.chunks,
        dA_cs, dt_eff, prev_states, out,
        x.stride(0), x.stride(1), x.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        num_heads, num_groups, heads_per_group, pad_slot_id,
        CHUNK=chunk, HEAD_DIM=head_dim, STATE=state_size,
        BLOCK_M=block_m, BLOCK_P=block_p, BLOCK_N=block_n,
        HAS_D=d is not None,
        num_warps=4, num_stages=3,
    )
    return out
