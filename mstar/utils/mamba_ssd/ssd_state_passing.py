# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/ssd_state_passing.py
# Vendored from vLLM's ``model_executor/layers/mamba/ops/ssd_state_passing.py``.

# ruff: noqa: E501

import torch
import triton
import triton.language as tl

from mstar.utils.mamba_ssd.triton_helpers import fast_exp, launch_autotuned


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64}),
        triton.Config({"BLOCK_SIZE": 128}),
        triton.Config({"BLOCK_SIZE": 256}),
        triton.Config({"BLOCK_SIZE": 512}),
        triton.Config({"BLOCK_SIZE": 1024}),
        triton.Config({"BLOCK_SIZE": 2048}),
    ],
    key=["dim"],
)
@triton.jit(
    do_not_specialize_on_alignment=[
        "final_state_indices_ptr",
        "init_state_indices_ptr",
        "has_init_state_ptr",
    ]
)
def _state_passing_fwd_kernel(
    states_ptr,
    out_ptr,
    dA_cs_ptr,
    initstates_ptr,
    init_state_indices_ptr,
    has_init_state_ptr,
    last_chunk_indices_ptr,
    final_states_ptr,
    final_state_indices_ptr,
    dim: tl.constexpr,
    chunk_size: tl.constexpr,
    stride_states_chunk: tl.int64,
    stride_states_head: tl.int64,
    stride_states_dim: tl.constexpr,
    stride_out_chunk: tl.int64,
    stride_out_head: tl.int64,
    stride_out_dim: tl.constexpr,
    stride_dA_cs_head: tl.int64,
    stride_dA_cs_chunk: tl.int64,
    stride_dA_cs_csize: tl.constexpr,
    stride_initstates_batch: tl.int64,
    stride_initstates_head: tl.int64,
    stride_initstates_dim: tl.constexpr,
    stride_init_state_indices,
    stride_has_init_state,
    stride_final_states_slot: tl.int64,
    stride_final_states_head: tl.int64,
    stride_final_states_dim: tl.constexpr,
    stride_final_state_indices,
    PAD_SLOT_ID: tl.constexpr,
    NULL_SLOT_ID: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
    USE_INIT_INDICES: tl.constexpr,
    HAS_FINAL_STATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)

    chunk_end = tl.load(last_chunk_indices_ptr + pid_b) + 1
    chunk_start = (
        tl.load(last_chunk_indices_ptr + pid_b - 1, mask=pid_b > 0, other=-1) + 1
    )
    nchunks_this_seq = chunk_end - chunk_start
    if nchunks_this_seq <= 0:
        return

    states_ptr += chunk_start * stride_states_chunk + pid_h * stride_states_head
    dA_cs_ptr += (
        pid_h * stride_dA_cs_head
        + chunk_start * stride_dA_cs_chunk
        + (chunk_size - 1) * stride_dA_cs_csize
    )
    out_ptr += chunk_start * stride_out_chunk + pid_h * stride_out_head

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    states_ptrs = states_ptr + offs_m * stride_states_dim
    out_ptrs = out_ptr + offs_m * stride_out_dim

    if HAS_INITSTATES:
        if USE_INIT_INDICES:
            has_init = tl.load(
                has_init_state_ptr + pid_b * stride_has_init_state
            ).to(tl.int1)
            init_slot = tl.load(
                init_state_indices_ptr + pid_b * stride_init_state_indices
            ).to(tl.int64)
            init_slot = tl.where(has_init & (init_slot >= 0), init_slot, 0)
            initstates_ptrs = (
                initstates_ptr
                + init_slot * stride_initstates_batch
                + pid_h * stride_initstates_head
                + offs_m * stride_initstates_dim
            )
            states = tl.load(
                initstates_ptrs, mask=(offs_m < dim) & has_init, other=0.0
            ).to(tl.float32)
        else:
            initstates_ptrs = (
                initstates_ptr
                + pid_b * stride_initstates_batch
                + pid_h * stride_initstates_head
                + offs_m * stride_initstates_dim
            )
            states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(
                tl.float32
            )
    else:
        states = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for _ in range(nchunks_this_seq):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        states = fast_exp(dA_cs) * states + new_states
        tl.store(out_ptrs, states, mask=offs_m < dim)

        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk
        out_ptrs += stride_out_chunk

    if HAS_FINAL_STATES:
        slot = tl.load(final_state_indices_ptr + pid_b * stride_final_state_indices).to(
            tl.int64
        )
        if (slot != PAD_SLOT_ID) and (slot != NULL_SLOT_ID):  # noqa: PLR1714
            final_states_ptrs = (
                final_states_ptr
                + slot * stride_final_states_slot
                + pid_h * stride_final_states_head
                + offs_m * stride_final_states_dim
            )
            tl.store(final_states_ptrs, states, mask=offs_m < dim)


def _state_passing_fwd(
    states,
    dA_cumsum,
    last_chunk_indices,
    initial_states=None,
    initial_state_indices=None,
    has_initial_state=None,
    out_dtype=None,
    final_states=None,
    final_state_indices=None,
    pad_slot_id: int = -1,
    null_slot_id: int = -1,
):
    """Run per-sequence inter-chunk state recurrence over ``states``."""
    nchunks, nheads, dim = states.shape
    chunk_size = dA_cumsum.shape[-1]
    batch = last_chunk_indices.shape[0]
    assert dA_cumsum.shape == (nheads, nchunks, chunk_size)
    out_dtype = states.dtype if out_dtype is None else out_dtype
    # Allocate a separate output tensor rather than updating states in place:
    # Triton's @triton.autotune replays the kernel multiple times on the first
    # launch against the same buffers, so mutating states_ptr would corrupt that call.
    out = torch.empty((nchunks, nheads, dim), device=states.device, dtype=out_dtype)

    use_init_indices = initial_states is not None and initial_state_indices is not None
    if use_init_indices:
        assert has_initial_state is not None
        assert initial_state_indices.shape == (batch,)
        assert has_initial_state.shape == (batch,)
    initial_states_strides = (
        (initial_states.stride(0), initial_states.stride(1), initial_states.stride(2))
        if initial_states is not None
        else (0, 0, 0)
    )
    if final_states is not None:
        assert final_states.shape[1:] == (nheads, dim)
        assert final_state_indices is not None
        assert final_state_indices.shape == (batch,)
    final_states_strides = (
        (final_states.stride(0), final_states.stride(1), final_states.stride(2))
        if final_states is not None
        else (0, 0, 0)
    )

    def grid(META):
        return (triton.cdiv(dim, META["BLOCK_SIZE"]), batch, nheads)
    launch_autotuned(
        _state_passing_fwd_kernel,
        grid,
        states_ptr=states,
        out_ptr=out,
        dA_cs_ptr=dA_cumsum,
        initstates_ptr=initial_states,
        init_state_indices_ptr=initial_state_indices,
        has_init_state_ptr=has_initial_state,
        last_chunk_indices_ptr=last_chunk_indices,
        final_states_ptr=final_states,
        final_state_indices_ptr=final_state_indices,
        dim=dim,
        chunk_size=chunk_size,
        stride_states_chunk=states.stride(0),
        stride_states_head=states.stride(1),
        stride_states_dim=states.stride(2),
        stride_out_chunk=out.stride(0),
        stride_out_head=out.stride(1),
        stride_out_dim=out.stride(2),
        stride_dA_cs_head=dA_cumsum.stride(0),
        stride_dA_cs_chunk=dA_cumsum.stride(1),
        stride_dA_cs_csize=dA_cumsum.stride(2),
        stride_initstates_batch=initial_states_strides[0],
        stride_initstates_head=initial_states_strides[1],
        stride_initstates_dim=initial_states_strides[2],
        stride_init_state_indices=(
            initial_state_indices.stride(0) if use_init_indices else 0
        ),
        stride_has_init_state=(
            has_initial_state.stride(0) if use_init_indices else 0
        ),
        stride_final_states_slot=final_states_strides[0],
        stride_final_states_head=final_states_strides[1],
        stride_final_states_dim=final_states_strides[2],
        stride_final_state_indices=(
            final_state_indices.stride(0) if final_state_indices is not None else 0
        ),
        PAD_SLOT_ID=pad_slot_id,
        NULL_SLOT_ID=null_slot_id,
        HAS_INITSTATES=initial_states is not None,
        USE_INIT_INDICES=use_init_indices,
        HAS_FINAL_STATES=final_states is not None,
    )
    return out
