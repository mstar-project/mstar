# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/ssd_combined.py
# Vendored from vLLM's ``model_executor/layers/mamba/ops/ssd_combined.py`` and
# ``scatter_states.py``.

# ruff: noqa: E501

import torch
import triton
import triton.language as tl

from mstar.utils.mamba_ssd.ssd_bmm import _bmm_chunk_fwd
from mstar.utils.mamba_ssd.ssd_chunk_scan import _chunk_scan_fwd
from mstar.utils.mamba_ssd.ssd_chunk_state import _chunk_cumsum_fwd, _chunk_state_fwd
from mstar.utils.mamba_ssd.ssd_state_passing import _state_passing_fwd


def is_int_pow_2(n: int) -> bool:
    return isinstance(n, int) and n > 0 and (n & (n - 1)) == 0


@triton.jit(
    do_not_specialize=[
        "state_ptr",
        "src_ptr",
        "stride_state_batch",
        "stride_src_batch",
        "stride_chunk_indices",
        "stride_state_indices",
    ],
    do_not_specialize_on_alignment=["chunk_indices_ptr", "state_indices_ptr"],
)
def _scatter_chunk_states_kernel(
    state_ptr,
    src_ptr,
    chunk_indices_ptr,
    state_indices_ptr,
    stride_state_batch: tl.int64,
    stride_src_batch: tl.int64,
    stride_chunk_indices,
    stride_state_indices,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    NULL_SLOT_ID: tl.constexpr,
):
    block_idx = tl.program_id(0)
    item_idx = tl.program_id(1)
    dst_slot = tl.load(state_indices_ptr + item_idx * stride_state_indices).to(tl.int64)
    if (dst_slot == PAD_SLOT_ID) or (dst_slot == NULL_SLOT_ID):  # noqa: PLR1714
        return
    src_chunk = tl.load(chunk_indices_ptr + item_idx * stride_chunk_indices).to(
        tl.int64
    )
    if src_chunk < 0:
        return

    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size
    values = tl.load(src_ptr + src_chunk * stride_src_batch + offsets, mask=mask)
    tl.store(state_ptr + dst_slot * stride_state_batch + offsets, values, mask=mask)


def scatter_chunk_states(
    state: torch.Tensor,
    src: torch.Tensor,
    chunk_indices: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    pad_slot_id: int = -1,
    null_slot_id: int = -1,
) -> None:
    """Copy ``src[chunk_indices[i]]`` into ``state[state_indices[i]]`` in place.

    Skips entries with ``chunk_indices[i] < 0`` or ``state_indices[i]`` equal
    to ``pad_slot_id`` or ``null_slot_id``.
    """
    n = state_indices.numel()
    if n == 0:
        return
    assert state.ndim >= 2 and src.ndim == state.ndim
    assert src.shape[1:] == state.shape[1:]
    assert chunk_indices.shape == state_indices.shape
    row_size = state[0].numel()
    assert state[0].is_contiguous() and src[0].is_contiguous()
    block_size = min(triton.next_power_of_2(row_size), 1024)
    grid = (triton.cdiv(row_size, block_size), n)
    _scatter_chunk_states_kernel[grid](
        state,
        src,
        chunk_indices,
        state_indices,
        state.stride(0),
        src.stride(0),
        chunk_indices.stride(0),
        state_indices.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        PAD_SLOT_ID=pad_slot_id,
        NULL_SLOT_ID=null_slot_id,
        num_warps=8,
    )


def mamba_chunk_scan_combined_varlen(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    cu_seqlens,
    cu_chunk_seqlens,
    last_chunk_indices,
    seq_idx,
    out,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    initial_state_indices=None,
    has_initial_state=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    return_intermediate_states=False,
    state_dtype=None,
    final_states_out=None,
    final_state_indices=None,
    final_chunk_indices=None,
    pad_slot_id: int = -1,
    null_slot_id: int = -1,
):
    """Chunked varlen Mamba-2 (SSD) forward scan over packed sequences.

    ``initial_states`` may be either a dense ``(batch, H, P, N)`` tensor or a
    state pool ``(max_slots, H, P, N)`` paired with ``initial_state_indices``
    and ``has_initial_state``. When ``final_states_out`` aliases
    ``initial_states``, final-state writes are deferred until after the output
    scan so initial states are not overwritten before ``_chunk_scan_fwd`` reads
    them.
    """
    assert is_int_pow_2(chunk_size), "chunk_size must be integer power of 2"
    assert cu_seqlens is not None, "cu_seqlens must be provided assuming varlen input"
    assert seq_idx is not None
    seqlen, nheads, headdim = x.shape
    _, ngroups, dstate = B.shape
    assert nheads % ngroups == 0
    assert B.shape == (seqlen, ngroups, dstate)
    assert dt.shape == (seqlen, nheads)
    assert A.shape == (nheads,)
    assert C.shape == B.shape
    if z is not None:
        assert z.shape == x.shape
    if D is not None:
        assert D.shape in ((nheads, headdim), (nheads,))
    assert seq_idx.shape == (cu_chunk_seqlens.shape[0] - 1,)
    if B.stride(-1) != 1:
        B = B.contiguous()
    if C.stride(-1) != 1:
        C = C.contiguous()
    if x.stride(-1) != 1 and x.stride(0) != 1:
        x = x.contiguous()
    if z is not None and z.stride(-1) != 1 and z.stride(0) != 1:
        z = z.contiguous()
    if D is not None and D.stride(-1) != 1:
        D = D.contiguous()
    if initial_states is not None and initial_state_indices is None:
        assert initial_states.shape == (len(cu_seqlens) - 1, nheads, headdim, dstate)

    # 1. Chunked dt softplus/clamp and dA cumsum.
    dA_cumsum, dt = _chunk_cumsum_fwd(
        dt,
        A,
        chunk_size,
        cu_chunk_seqlens,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    # 2. Intra-chunk state contributions.
    states = _chunk_state_fwd(
        B, x, dt, dA_cumsum, cu_chunk_seqlens, states_in_fp32=True
    )

    # Defer writing final states if final_states_out aliases initial_states,
    # because _chunk_scan_fwd still needs to read initial_states in step 5.
    alias_state_pool = (
        final_states_out is not None
        and initial_states is not None
        and final_states_out.data_ptr() == initial_states.data_ptr()
    )
    fuse_final = final_states_out is not None and not alias_state_pool

    # 3. Inter-chunk state passing (produces exact post-chunk states).
    states = _state_passing_fwd(
        states.flatten(-2),
        dA_cumsum,
        last_chunk_indices,
        initial_states=(
            initial_states.flatten(-2) if initial_states is not None else None
        ),
        initial_state_indices=initial_state_indices,
        has_initial_state=has_initial_state,
        out_dtype=state_dtype if state_dtype is not None else C.dtype,
        final_states=final_states_out.flatten(-2) if fuse_final else None,
        final_state_indices=final_state_indices if fuse_final else None,
        pad_slot_id=pad_slot_id,
        null_slot_id=null_slot_id,
    )
    states = states.unflatten(-1, (headdim, dstate))

    # 4. Intra-chunk C B^T products.
    CB = _bmm_chunk_fwd(C, B, chunk_size, cu_chunk_seqlens, output_dtype=torch.float32)

    # 5. Output scan combining off-diagonal states and causal intra-chunk terms.
    _chunk_scan_fwd(
        CB,
        x,
        dt,
        dA_cumsum,
        C,
        states,
        cu_chunk_seqlens,
        out,
        seq_idx,
        D=D,
        z=z,
        initial_states=initial_states,
        initial_state_indices=initial_state_indices,
        has_initial_state=has_initial_state,
    )

    if alias_state_pool:
        assert final_state_indices is not None
        scatter_chunk_states(
            final_states_out,
            states,
            last_chunk_indices if final_chunk_indices is None else final_chunk_indices,
            final_state_indices,
            pad_slot_id=pad_slot_id,
            null_slot_id=null_slot_id,
        )

    if return_intermediate_states:
        return states
    if final_states_out is not None:
        return None
    return states[last_chunk_indices]
