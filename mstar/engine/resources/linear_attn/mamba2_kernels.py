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
# CUDA-graph-capturable packed varlen Mamba-2 prefill (vendored vLLM SSD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mamba2Varlen:
    """Device view of a packed varlen Mamba-2 prefill layout (see ``mamba2_varlen_layout``)."""

    num_spans: int
    num_chunks: int
    chunk: int
    cu_seqlens: torch.Tensor            # [N + 1] int32
    last_chunk_indices: torch.Tensor    # [N] int32
    final_chunk_indices: torch.Tensor   # [N] int32 (-1 for 0-span rows)
    cu_chunk_seqlens: torch.Tensor      # [num_chunks + 1] int32
    seq_idx: torch.Tensor               # [num_chunks] int32
    snap_chunk_idx: torch.Tensor | None = None  # [2 * N] int32 (-1: none)
    snap_slot: torch.Tensor | None = None       # [2 * N] int32


def mamba2_static_chunks(
    num_spans: int,
    num_tokens: int,
    chunk: int = MAMBA2_PREFILL_CHUNK,
    *,
    has_snapshots: bool = False,
) -> int:
    """Chunk-table capacity holding any split of ``num_tokens`` across ``num_spans`` spans.

    When prefix snapshots are enabled, up to two snapshot boundaries per row may split
    chunks, adding at most two chunks per row.
    """
    per_span = 3 if has_snapshots else 1
    return max(1, num_tokens // chunk + per_span * num_spans)


def mamba2_varlen_layout(
    spans: Sequence[int],
    num_tokens: int | None = None,
    chunk: int = MAMBA2_PREFILL_CHUNK,
    snapshots: Sequence[tuple[int, int, int]] | None = None,
    null_slot_id: int = PAD_SLOT_ID,
) -> list[int]:
    """Pack varlen chunk metadata and optional snapshot targets into one flat ``int32`` list.

    Chunks never cross sequence boundaries and split at any requested snapshot offset so
    every snapshot sits on a chunk end. When ``num_tokens`` is given (a capture bucket),
    trailing chunks are padded with 0-length spans to ``mamba2_static_chunks(...)`` so a
    captured graph replays any token split with fixed launch geometry.
    """
    n = len(spans)
    has_snaps = snapshots is not None
    row_snaps: dict[int, list[tuple[int, int]]] = {}
    if snapshots:
        for row_idx, offset, slot in snapshots:
            row_snaps.setdefault(int(row_idx), []).append((int(offset), int(slot)))
        for entries in row_snaps.values():
            entries.sort(key=lambda item: item[0])

    cu_seqlens: list[int] = [0]
    last_chunk_indices: list[int] = []
    final_chunk_indices: list[int] = []
    cu_chunk_seqlens: list[int] = [0]
    seq_idx: list[int] = []
    snap_chunk_idx = [-1] * (2 * n) if has_snaps else []
    snap_slot = [null_slot_id] * (2 * n) if has_snaps else []

    pos = 0
    for row_idx, raw_len in enumerate(spans):
        length = max(int(raw_len), 0)
        row_start = pos
        pos += length
        cu_seqlens.append(pos)

        entries = row_snaps.get(row_idx, ())
        if entries:
            assert len(entries) <= 2, (row_idx, entries)
            for off, _ in entries:
                assert 0 < off <= length, (row_idx, off, length)

        if length == 0:
            last_chunk_indices.append(len(seq_idx) - 1)
            final_chunk_indices.append(-1)
            continue

        by_off: dict[int, list[int]] = {}
        for off, slot in entries:
            by_off.setdefault(off, []).append(slot)
        stops = sorted({*by_off.keys(), length})
        cur = 0
        snap_cursor = 0
        for stop in stops:
            while cur < stop:
                nxt = min(cur + chunk, stop)
                cu_chunk_seqlens.append(row_start + nxt)
                seq_idx.append(row_idx)
                cur = nxt
            if stop in by_off:
                chunk_id = len(seq_idx) - 1
                for slot in by_off[stop]:
                    at = 2 * row_idx + snap_cursor
                    assert snap_cursor < 2, (row_idx, entries)
                    snap_chunk_idx[at] = chunk_id
                    snap_slot[at] = slot
                    snap_cursor += 1
        last_chunk_indices.append(len(seq_idx) - 1)
        final_chunk_indices.append(len(seq_idx) - 1)

    if num_tokens is not None:
        cap = mamba2_static_chunks(n, num_tokens, chunk, has_snapshots=has_snaps)
        cur_chunks = len(seq_idx)
        assert cur_chunks <= cap and pos <= num_tokens, (cur_chunks, cap, pos, num_tokens)
    else:
        cap = max(1, len(seq_idx))

    pad_seq = seq_idx[-1] if seq_idx else 0
    while len(seq_idx) < cap:
        cu_chunk_seqlens.append(pos)
        seq_idx.append(pad_seq)

    return [
        *cu_seqlens,
        *last_chunk_indices,
        *final_chunk_indices,
        *snap_chunk_idx,
        *snap_slot,
        *cu_chunk_seqlens,
        *seq_idx,
    ]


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
    num_chunks = (layout.numel() - (3 * n + 2) - s) // 2
    p0 = n + 1
    p1 = p0 + n
    p2 = p1 + n
    if has_snapshots:
        snap_chunk_idx = layout[p2 : p2 + 2 * n]
        snap_slot = layout[p2 + 2 * n : p2 + 4 * n]
        p3 = p2 + 4 * n
    else:
        snap_chunk_idx = None
        snap_slot = None
        p3 = p2
    p4 = p3 + num_chunks + 1
    return Mamba2Varlen(
        num_spans=n,
        num_chunks=num_chunks,
        chunk=chunk,
        cu_seqlens=layout[0:p0],
        last_chunk_indices=layout[p0:p1],
        final_chunk_indices=layout[p1:p2],
        cu_chunk_seqlens=layout[p3:p4],
        seq_idx=layout[p4 : p4 + num_chunks],
        snap_chunk_idx=snap_chunk_idx,
        snap_slot=snap_slot,
    )


def mamba2_varlen_prefill(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    ssm_pool: torch.Tensor,
    slot_indices: torch.Tensor,
    has_state: torch.Tensor,
    varlen: Mamba2Varlen,
    *,
    d: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = True,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
    pad_slot_id: int = PAD_SLOT_ID,
    null_slot_id: int = PAD_SLOT_ID,
    has_initial_states: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-capturable packed varlen Mamba-2 (SSD) prefill over ``ssm_pool``.

    Delegates to the vendored vLLM varlen SSD kernels in :mod:`mstar.utils.mamba_ssd`,
    reading per-row initial states directly from ``ssm_pool``, updating final states in
    place, and scattering any prefix-cache snapshots from chunk-boundary states.
    """
    from mstar.utils.mamba_ssd import (
        mamba_chunk_scan_combined_varlen,
        scatter_chunk_states,
    )

    if out is None:
        out = x.new_zeros(x.shape)
    need_snaps = varlen.snap_chunk_idx is not None and varlen.snap_slot is not None
    states = mamba_chunk_scan_combined_varlen(
        x=x,
        dt=dt,
        A=a.float(),
        B=b,
        C=c,
        chunk_size=varlen.chunk,
        cu_seqlens=varlen.cu_seqlens,
        cu_chunk_seqlens=varlen.cu_chunk_seqlens,
        last_chunk_indices=varlen.last_chunk_indices,
        seq_idx=varlen.seq_idx,
        out=out,
        D=d,
        z=None,
        dt_bias=dt_bias,
        initial_states=ssm_pool if has_initial_states else None,
        initial_state_indices=slot_indices if has_initial_states else None,
        has_initial_state=has_state if has_initial_states else None,
        dt_softplus=dt_softplus,
        dt_limit=time_step_limit,
        return_intermediate_states=need_snaps,
        state_dtype=ssm_pool.dtype,
        final_states_out=ssm_pool,
        final_state_indices=slot_indices,
        final_chunk_indices=varlen.final_chunk_indices,
        pad_slot_id=pad_slot_id,
        null_slot_id=null_slot_id,
    )
    if need_snaps:
        assert states is not None
        assert varlen.snap_chunk_idx is not None and varlen.snap_slot is not None
        scatter_chunk_states(
            ssm_pool,
            states,
            varlen.snap_chunk_idx,
            varlen.snap_slot,
            pad_slot_id=pad_slot_id,
            null_slot_id=null_slot_id,
        )
    return out
