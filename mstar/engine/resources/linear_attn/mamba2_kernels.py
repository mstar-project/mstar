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

import importlib
import logging
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

PAD_SLOT_ID = -1
_MAMBA_CHUNK_SIZE = 256
_TORCH_CHUNK_SIZE = 64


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


@lru_cache(maxsize=1)
def _get_mamba_chunk_scan():
    """Load fused Triton ``mamba_chunk_scan_combined`` if installed (via ``mamba_ssm``
    or HF ``kernels`` ``kernels-community/mamba-ssm``). Cached once per process."""
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

        return mamba_chunk_scan_combined
    except Exception:
        pass
    try:
        from kernels import get_kernel

        mamba = get_kernel("kernels-community/mamba-ssm", version=2)
        mod = importlib.import_module(f"{mamba.__name__}.ops.triton.ssd_combined")
        return mod.mamba_chunk_scan_combined
    except Exception as exc:
        logger.debug("mamba_chunk_scan_combined unavailable, using chunked PyTorch SSD: %s", exc)
        return None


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

    # Chunk-local final states (from zero initial state)
    decay_to_end = torch.exp(G[:, -1:, :] - G)                                # [K, C, H]
    chunk_states = torch.einsum("kch,kchp,kchn->khpn", decay_to_end, x_c, b_c)  # [K, H, P, N]

    # Inter-chunk recurrence (only K = ceil(L / 64) iterations)
    chunk_decay = torch.exp(G[:, -1, :])                                      # [K, H]
    s = h0.float() if h0 is not None else xf.new_zeros(num_heads, head_dim, state_size)
    prev_states = []
    for k_idx in range(n_chunks):
        prev_states.append(s)
        s = chunk_decay[k_idx].view(-1, 1, 1) * s + chunk_states[k_idx]
    prev_s = torch.stack(prev_states, dim=0)                                  # [K, H, P, N]

    decay_from_start = torch.exp(G)                                           # [K, C, H]
    y_off = torch.einsum("kch,khpn,kchn->kchp", decay_from_start, prev_s, c_c)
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
                "rh,rhp,rhn->hpn",
                decay_real_end,
                x_c[-1, : real_last + 1],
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
        fn = _get_mamba_chunk_scan()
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
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused batched Triton SSD scan for ``[B, L, ...]`` inputs on CUDA, or None
    when the fused kernel is unavailable."""
    if x.device.type != "cuda":
        return None
    fn = _get_mamba_chunk_scan()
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
