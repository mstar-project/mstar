"""Generic token sampling utilities.

Uses device-specific fused top-k/top-p sampling kernels: FlashInfer on NVIDIA
GPUs, FlashInfer's ROCm fork on AMD GPUs, and ``vllm-xpu-kernels`` on XPU.
Model-agnostic — any AR model returns logits, this module selects the next token.

Supports per-request sampling parameters (different temperature/top_k/top_p
for each request in a batch) via tensor parameters.

Supports CUDA and XPU graph capture with explicit device seed/offset tensors
after warmup. Uses masking for mixed greedy and sampled requests.

Usage:
    from mstar.engine.resources.sampler.utils import sample_tokens
    tokens = sample_tokens(logits, temperature=0.7, top_p=0.9)
"""

import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from mstar.platforms.dispatch import PlatformDispatch
from mstar.utils.device import DeviceCapability
from mstar.utils.h2d import H2DMirror, PinnedStager, to_device_nonblocking
from mstar.utils.knobs import sampler_slots

if TYPE_CHECKING:
    from mstar.engine.resources.sampler.config import LoopbackState
    from mstar.engine.resources.sampler.resident import SamplerCells

logger = logging.getLogger(__name__)


def _rng_offset_stride(device_type: str, vocab_size: int) -> int:
    """Number of Philox offset units consumed by one sampled row."""
    return vocab_size if device_type == "xpu" else 1


def _xpu_generator_seed_offset(
    generator: torch.Generator,
    num_random_values: int,
) -> tuple[int, int]:
    """Read XPU generator state and reserve an aligned Philox offset range."""
    state = generator.get_state()
    state_values = state.view(torch.int64)
    seed = int(state_values[0])
    offset = int(state_values[1])
    if num_random_values:
        # PyTorch requires the stored XPU generator offset to be a multiple of 4.
        next_offset = (offset + num_random_values + 3) // 4 * 4
        state_values[1] = next_offset
        generator.set_state(state)
    return seed, offset


# A block holds at most 1024 threads on both vendors: 32 warps fits NVIDIA's
# 32-wide warps but not AMD's 64-wide wavefronts, where it cannot launch.
_MAX_THREADS_PER_BLOCK = 1024


def _launchable(configs: list, device: torch.device) -> list:
    """The autotune configs whose block fits the device."""
    warp_size = torch.cuda.get_device_properties(device).warp_size
    return [c for c in configs if c.num_warps * warp_size <= _MAX_THREADS_PER_BLOCK]


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 4096},  num_warps=4,  num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192},  num_warps=4,  num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192},  num_warps=8,  num_stages=2),
        triton.Config({"BLOCK_SIZE": 16384}, num_warps=8,  num_stages=2),
        triton.Config({"BLOCK_SIZE": 16384}, num_warps=16, num_stages=2),
        triton.Config({"BLOCK_SIZE": 32768}, num_warps=16, num_stages=2),
        triton.Config({"BLOCK_SIZE": 32768}, num_warps=32, num_stages=2),
    ],
    key=["V", "APPLY_PENALTY", "INCLUDE_GREEDY", "WINDOW", "NUM_STOP"],
    prune_configs_by={"early_config_prune": lambda configs, nargs, **kw: _launchable(
        configs, nargs["logits_ptr"].device,
    )},
)
@triton.jit
def _fused_sampling_prep_kernel(
    logits_ptr,        # [B, V] input
    temperature_ptr,   # [B]
    penalty_ptr,       # [B] (only read when APPLY_PENALTY=True)
    seen_mask_ptr,     # [B, V] bool (only read when APPLY_PENALTY=True)
    hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,  # see _history_adjust
    probs_ptr,         # [B, V] float32 output
    V,
    stride_b, stride_v,
    out_stride_b, out_stride_v,
    mask_stride_b, mask_stride_v,
    BLOCK_SIZE: tl.constexpr,
    APPLY_PENALTY: tl.constexpr,
    INCLUDE_GREEDY: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_STOP: tl.constexpr,
):
    """Fused (optional rep penalty) + (logits/temperature) + softmax.

    When INCLUDE_GREEDY is True and a row's temperature == 0, the kernel
    emits a one-hot distribution at the argmax instead of a temperature-scaled
    softmax — so a downstream multinomial sampler deterministically returns
    the argmax token (replaces the separate torch.argmax + torch.where pair).

    Both constexprs specialize at compile time; the unused branches compile out.
    """
    row = tl.program_id(0)
    temp = tl.load(temperature_ptr + row)
    if INCLUDE_GREEDY:
        is_greedy = temp == 0
        # Safe inv_temp so the softmax branch doesn't produce NaN for greedy
        # rows (their output is overwritten by the one-hot anyway).
        inv_temp = tl.where(is_greedy, 1.0, 1.0 / tl.maximum(temp, 1e-30))
    else:
        inv_temp = 1.0 / temp

    if APPLY_PENALTY:
        penalty = tl.load(penalty_ptr + row)

    # Pass 1: scan over V, compute max of raw vals (post-penalty) + argmax.
    # argmax is only used by the greedy one-hot path; still tracked when
    # INCLUDE_GREEDY is True regardless of per-row temp.
    max_raw = -float("inf")
    max_idx = tl.zeros([], dtype=tl.int32)
    for v_start in range(0, V, BLOCK_SIZE):
        offs = v_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        vals = tl.load(
            logits_ptr + row * stride_b + offs * stride_v,
            mask=mask, other=-float("inf"),
        )
        if APPLY_PENALTY:
            seen = tl.load(
                seen_mask_ptr + row * mask_stride_b + offs * mask_stride_v,
                mask=mask, other=0,
            ).to(tl.int1)
            penalized = tl.where(vals > 0, vals / penalty, vals * penalty)
            vals = tl.where(seen, penalized, vals)
        vals = _history_adjust(
            vals, offs, row, temp, hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
            WINDOW, NUM_STOP,
        )
        masked_vals = tl.where(mask, vals, -float("inf"))
        block_max = tl.max(masked_vals)
        if INCLUDE_GREEDY:
            block_argmax = tl.argmax(masked_vals, axis=0)
            is_new = block_max > max_raw
            max_idx = tl.where(is_new, v_start + block_argmax.to(tl.int32), max_idx)
        max_raw = tl.maximum(max_raw, block_max)

    max_scaled = max_raw * inv_temp

    # Pass 2: exp(scaled - max_scaled), accumulate sum
    sum_exp = tl.zeros([], dtype=tl.float32)
    for v_start in range(0, V, BLOCK_SIZE):
        offs = v_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        vals = tl.load(
            logits_ptr + row * stride_b + offs * stride_v,
            mask=mask, other=0.0,
        )
        if APPLY_PENALTY:
            seen = tl.load(
                seen_mask_ptr + row * mask_stride_b + offs * mask_stride_v,
                mask=mask, other=0,
            ).to(tl.int1)
            penalized = tl.where(vals > 0, vals / penalty, vals * penalty)
            vals = tl.where(seen, penalized, vals)
        vals = _history_adjust(
            vals, offs, row, temp, hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
            WINDOW, NUM_STOP,
        )
        scaled = vals * inv_temp
        exp_val = tl.exp(scaled - max_scaled)
        exp_val = tl.where(mask, exp_val, 0.0)
        sum_exp += tl.sum(exp_val)

    # Avoid div-by-zero in the greedy rows (their output is overwritten).
    inv_sum = 1.0 / tl.maximum(sum_exp, 1e-30)

    # Pass 3: write the output — softmax probs for non-greedy rows,
    # one-hot at argmax for greedy rows.
    for v_start in range(0, V, BLOCK_SIZE):
        offs = v_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < V
        vals = tl.load(
            logits_ptr + row * stride_b + offs * stride_v,
            mask=mask, other=0.0,
        )
        if APPLY_PENALTY:
            seen = tl.load(
                seen_mask_ptr + row * mask_stride_b + offs * mask_stride_v,
                mask=mask, other=0,
            ).to(tl.int1)
            penalized = tl.where(vals > 0, vals / penalty, vals * penalty)
            vals = tl.where(seen, penalized, vals)
        vals = _history_adjust(
            vals, offs, row, temp, hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
            WINDOW, NUM_STOP,
        )
        scaled = vals * inv_temp
        softmax_val = tl.exp(scaled - max_scaled) * inv_sum
        if INCLUDE_GREEDY:
            is_max = offs == max_idx
            one_hot = tl.where(is_max, 1.0, 0.0)
            probs = tl.where(is_greedy, one_hot, softmax_val)
        else:
            probs = softmax_val
        tl.store(
            probs_ptr + row * out_stride_b + offs * out_stride_v,
            probs, mask=mask,
        )


# ---------------------------------------------------------------------------
# Split-V variant of the above.
#
# The single-kernel form runs one block per row (16 of 132 SMs at bs=16) and
# reads the vocab three times. Splitting the vocab across blocks scales
# occupancy with B x NSPLIT, and an online softmax reads the logits twice.
# Measured well under the single kernel for Qwen3.5's 248k vocab.
# ---------------------------------------------------------------------------


@triton.jit
def _history_adjust(
    vals, offs, row, temp, hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
    WINDOW: tl.constexpr, NUM_STOP: tl.constexpr,
):
    """The ``HistoryRows`` processors on one tile of a row's logits: the windowed
    frequency penalty (``penalty ** n``, n the token's count among the row's
    ring of recent tokens, sign-aware like the presence penalty), and the
    stop-id floor for greedy rows (sampled rows are floored after the filter,
    in ``apply_min_tokens_floor``). Both compile out when off."""
    if WINDOW > 0:
        pen = tl.load(wpen_ptr + row)
        factor = tl.zeros_like(vals) + 1.0
        for w in tl.static_range(WINDOW):
            tok = tl.load(hist_ptr + row * hist_stride + w)
            factor = tl.where(offs == tok, factor * pen, factor)
        vals = tl.where(vals > 0, vals / factor, vals * factor)
    if NUM_STOP > 0:
        floor = (temp == 0) & (tl.load(count_ptr + row) < tl.load(min_tok_ptr + row))
        for s in tl.static_range(NUM_STOP):
            vals = tl.where(floor & (offs == tl.load(stop_ptr + s)), -float("inf"), vals)
    return vals


@triton.jit
def _penalize(vals, seen, penalty):
    """Repetition penalty: divide positive logits, multiply negative ones."""
    return tl.where(seen, tl.where(vals > 0, vals / penalty, vals * penalty), vals)


@triton.jit
def _split_partials_kernel(
    logits_ptr, temperature_ptr, penalty_ptr, seen_mask_ptr,
    hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
    chunk_max_ptr, chunk_sum_ptr, chunk_arg_ptr,
    V, CHUNK,
    stride_b, stride_v, mask_stride_b, mask_stride_v, part_stride_b,
    BLOCK_SIZE: tl.constexpr,
    APPLY_PENALTY: tl.constexpr,
    INCLUDE_GREEDY: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_STOP: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    temp = tl.load(temperature_ptr + row)
    if INCLUDE_GREEDY:
        inv_temp = tl.where(temp == 0, 1.0, 1.0 / tl.maximum(temp, 1e-30))
    else:
        inv_temp = 1.0 / temp
    if APPLY_PENALTY:
        penalty = tl.load(penalty_ptr + row)

    lo = split * CHUNK
    hi = tl.minimum(lo + CHUNK, V)

    # Online softmax over this chunk: one read, running max and sum.
    run_max = -float("inf")
    run_sum = tl.zeros([], dtype=tl.float32)
    arg = tl.zeros([], dtype=tl.int32)
    for v_start in range(lo, hi, BLOCK_SIZE):
        offs = v_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < hi
        vals = tl.load(
            logits_ptr + row * stride_b + offs * stride_v,
            mask=mask, other=-float("inf"),
        ).to(tl.float32)
        if APPLY_PENALTY:
            seen = tl.load(
                seen_mask_ptr + row * mask_stride_b + offs * mask_stride_v,
                mask=mask, other=0,
            ).to(tl.int1)
            vals = _penalize(vals, seen, penalty)
        vals = _history_adjust(
            vals, offs, row, temp, hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
            WINDOW, NUM_STOP,
        )
        scaled = tl.where(mask, vals * inv_temp, -float("inf"))
        block_max = tl.max(scaled)
        if INCLUDE_GREEDY:
            is_new = block_max > run_max
            arg = tl.where(
                is_new, v_start + tl.argmax(scaled, axis=0).to(tl.int32), arg,
            )
        new_max = tl.maximum(run_max, block_max)
        # rescale what we had, then fold this block in. Guard both terms while
        # no finite logit has been seen: `-inf - -inf` is NaN, and an all -inf
        # leading block would carry a NaN sum into the combine step.
        rescale = tl.where(run_max == -float("inf"), 0.0, tl.exp(run_max - new_max))
        terms = tl.where(
            mask & (scaled > -float("inf")), tl.exp(scaled - new_max), 0.0
        )
        run_sum = run_sum * rescale + tl.sum(terms)
        run_max = new_max

    base = row * part_stride_b + split
    tl.store(chunk_max_ptr + base, run_max)
    tl.store(chunk_sum_ptr + base, run_sum)
    if INCLUDE_GREEDY:
        tl.store(chunk_arg_ptr + base, arg)


@triton.jit
def _split_combine_kernel(
    chunk_max_ptr, chunk_sum_ptr, chunk_arg_ptr,
    row_max_ptr, row_inv_sum_ptr, row_arg_ptr,
    NSPLIT, part_stride_b,
    BLOCK_N: tl.constexpr,
    INCLUDE_GREEDY: tl.constexpr,
):
    """Fold the per-chunk partials into one max/sum/argmax per row."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < NSPLIT
    base = row * part_stride_b + offs
    cmax = tl.load(chunk_max_ptr + base, mask=mask, other=-float("inf"))
    csum = tl.load(chunk_sum_ptr + base, mask=mask, other=0.0)
    gmax = tl.max(cmax)
    # each chunk's sum is relative to its own max, so rescale before adding
    gsum = tl.sum(tl.where(mask, csum * tl.exp(cmax - gmax), 0.0))
    tl.store(row_max_ptr + row, gmax)
    tl.store(row_inv_sum_ptr + row, 1.0 / tl.maximum(gsum, 1e-30))
    if INCLUDE_GREEDY:
        carg = tl.load(chunk_arg_ptr + base, mask=mask, other=0)
        winner = tl.argmax(tl.where(mask, cmax, -float("inf")), axis=0)
        tl.store(row_arg_ptr + row, tl.sum(tl.where(offs == winner, carg, 0)))


@triton.jit
def _split_write_kernel(
    logits_ptr, temperature_ptr, penalty_ptr, seen_mask_ptr,
    hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
    row_max_ptr, row_inv_sum_ptr, row_arg_ptr, probs_ptr,
    V, CHUNK,
    stride_b, stride_v, out_stride_b, out_stride_v,
    mask_stride_b, mask_stride_v,
    BLOCK_SIZE: tl.constexpr,
    APPLY_PENALTY: tl.constexpr,
    INCLUDE_GREEDY: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_STOP: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    temp = tl.load(temperature_ptr + row)
    if INCLUDE_GREEDY:
        is_greedy = temp == 0
        inv_temp = tl.where(is_greedy, 1.0, 1.0 / tl.maximum(temp, 1e-30))
        arg = tl.load(row_arg_ptr + row)
    else:
        inv_temp = 1.0 / temp
    if APPLY_PENALTY:
        penalty = tl.load(penalty_ptr + row)
    gmax = tl.load(row_max_ptr + row)
    inv_sum = tl.load(row_inv_sum_ptr + row)

    lo = split * CHUNK
    hi = tl.minimum(lo + CHUNK, V)
    for v_start in range(lo, hi, BLOCK_SIZE):
        offs = v_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < hi
        vals = tl.load(
            logits_ptr + row * stride_b + offs * stride_v,
            mask=mask, other=0.0,
        ).to(tl.float32)
        if APPLY_PENALTY:
            seen = tl.load(
                seen_mask_ptr + row * mask_stride_b + offs * mask_stride_v,
                mask=mask, other=0,
            ).to(tl.int1)
            vals = _penalize(vals, seen, penalty)
        vals = _history_adjust(
            vals, offs, row, temp, hist_ptr, hist_stride, wpen_ptr, count_ptr, min_tok_ptr, stop_ptr,
            WINDOW, NUM_STOP,
        )
        out = tl.exp(vals * inv_temp - gmax) * inv_sum
        if INCLUDE_GREEDY:
            out = tl.where(is_greedy, tl.where(offs == arg, 1.0, 0.0), out)
        tl.store(
            probs_ptr + row * out_stride_b + offs * out_stride_v,
            out, mask=mask,
        )


# A fixed chunk, not one derived from the batch, so the block count scales with
# B and no batch size turns the split into a long serial walk. 248k vocab is 16
# chunks: 256 blocks at bs=16.
_SPLIT_CHUNK = 16384
_SPLIT_MAX_BLOCK = 8192


def _split_layout(batch: int, vocab: int, device: torch.device) -> tuple[int, int]:
    """``(nsplit, chunk)``: how many chunks to cut the vocab into, and their width.

    The vocab's call alone: any vocab wider than one chunk splits, so for real
    LLM vocabularies the fused kernel is only reached from tests. ``batch`` is
    accepted for a future rule. 16-aligned chunk starts let the loads vectorize
    when the vocab (the row stride) is a multiple of 16 too, as Triton
    specializes ints divisible by 16: an odd chunk (vocab 202,048 in 13 splits)
    made the prep 3.8x slower.
    """
    del batch, device
    nsplit = max(1, triton.cdiv(vocab, _SPLIT_CHUNK))
    chunk = triton.cdiv(triton.cdiv(vocab, nsplit), 16) * 16
    return triton.cdiv(vocab, chunk), chunk


def _split_v_softmax(
    logits, temperature, pen_ptr, mask_ptr, probs, nsplit, chunk,
    apply_penalty, include_greedy, mask_stride_b, mask_stride_v, hist,
):
    """The three-kernel path; see the kernels above for why."""
    B, V = logits.shape
    # sized to the chunk: a small block makes a long chunk many serial iterations
    block = min(_SPLIT_MAX_BLOCK, triton.next_power_of_2(chunk))
    hist_args, hist_flags = hist
    opts = dict(
        BLOCK_SIZE=block,
        APPLY_PENALTY=apply_penalty,
        INCLUDE_GREEDY=include_greedy,
        **hist_flags,
        num_warps=8,
        num_stages=2,
    )
    f32 = dict(device=logits.device, dtype=torch.float32)
    cmax = torch.empty((B, nsplit), **f32)
    csum = torch.empty((B, nsplit), **f32)
    carg = torch.empty((B, nsplit), device=logits.device, dtype=torch.int32)
    rmax = torch.empty(B, **f32)
    rinv = torch.empty(B, **f32)
    rarg = torch.empty(B, device=logits.device, dtype=torch.int32)
    with torch.cuda.device(logits.device):
        _split_partials_kernel[(B, nsplit)](
            logits, temperature, pen_ptr, mask_ptr, *hist_args, cmax, csum, carg,
            V, chunk,
            logits.stride(0), logits.stride(1), mask_stride_b, mask_stride_v,
            cmax.stride(0), **opts,
        )
        _split_combine_kernel[(B,)](
            cmax, csum, carg, rmax, rinv, rarg,
            nsplit, cmax.stride(0),
            BLOCK_N=triton.next_power_of_2(nsplit),
            INCLUDE_GREEDY=include_greedy,
            num_warps=4,
        )
        _split_write_kernel[(B, nsplit)](
            logits, temperature, pen_ptr, mask_ptr, *hist_args, rmax, rinv, rarg, probs,
            V, chunk,
            logits.stride(0), logits.stride(1),
            probs.stride(0), probs.stride(1),
            mask_stride_b, mask_stride_v, **opts,
        )


def _history_kernel_args(history: "HistoryRows | None", dummy: torch.Tensor):
    """``(pointer args, constexprs)`` for ``_history_adjust``; ``dummy`` stands
    in for the pointers of a processor that is off."""
    window = history is not None and history.tokens is not None and history.tokens.shape[1] > 0
    floor = history is not None and history.stop_ids is not None
    args = (
        history.tokens if window else dummy,
        history.tokens.stride(0) if window else 0,
        history.window_penalty if window else dummy,
        history.count if floor else dummy,
        history.min_tokens if floor else dummy,
        history.stop_ids if floor else dummy,
    )
    flags = dict(
        WINDOW=history.tokens.shape[1] if window else 0,
        NUM_STOP=history.stop_ids.numel() if floor else 0,
    )
    return args, flags


def fused_temperature_softmax(
    logits: torch.Tensor,       # [B, V]
    temperature: torch.Tensor,  # [B]
    penalty: torch.Tensor | None = None,    # [B]
    seen_mask: torch.Tensor | None = None,  # [B, V] bool
    include_greedy: bool = False,
    history: "HistoryRows | None" = None,
) -> torch.Tensor:
    """softmax(apply_penalty(logits) / temperature) fused, returns [B, V] float32.

    When include_greedy=True, rows with temperature == 0 produce a one-hot
    distribution at argmax (equivalent to argmax sampling via multinomial).
    ``history`` adds its windowed penalty, and its stop-id floor for greedy
    rows, inside the same kernels.
    """
    B, V = logits.shape
    probs = torch.empty_like(logits, dtype=torch.float32)
    apply_penalty = penalty is not None and seen_mask is not None
    pen_ptr = penalty if apply_penalty else logits
    mask_ptr = seen_mask if apply_penalty else logits
    mask_stride_b = seen_mask.stride(0) if apply_penalty else 0
    mask_stride_v = seen_mask.stride(1) if apply_penalty else 0
    hist = _history_kernel_args(history, logits)

    nsplit, chunk = _split_layout(B, V, logits.device)
    if nsplit > 1:
        _split_v_softmax(
            logits, temperature, pen_ptr, mask_ptr, probs, nsplit, chunk,
            apply_penalty, include_greedy, mask_stride_b, mask_stride_v, hist,
        )
        return probs

    grid = (B,)
    with torch.cuda.device(logits.device):
        # BLOCK_SIZE is picked by @triton.autotune (not passed here). The first
        # launch for a given key benchmarks every config (do_bench), which can
        # leave probs in a state not ordered on the current stream relative to
        # the downstream FlashInfer read -> garbage. We can't gate the sync on
        # autotune alone (that wasn't enough on its own); pairing it with the
        # device context above is what fixes it. Detect the autotune call by the
        # config cache growing, and sync only then -- steady state stays sync-free.
        cache = getattr(_fused_sampling_prep_kernel, "cache", None)
        cache_size_before = len(cache) if cache is not None else 0
        _fused_sampling_prep_kernel[grid](
            logits, temperature, pen_ptr, mask_ptr, *hist[0], probs,
            V,
            logits.stride(0), logits.stride(1),
            probs.stride(0), probs.stride(1),
            mask_stride_b, mask_stride_v,
            APPLY_PENALTY=apply_penalty,
            INCLUDE_GREEDY=include_greedy,
            **hist[1],
        )
        if cache is not None and len(cache) > cache_size_before:
            torch.cuda.current_stream().synchronize()
    return probs


def apply_min_p(probs: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
    """Min-p filter on a ``[B, V]`` distribution: zero every probability below
    ``min_p`` times the row's largest, then renormalise.

    The same tokens HF's ``MinPLogitsWarper`` keeps (``probs >= min_p * max``,
    so the argmax always survives). Rows with ``min_p == 0`` and one-hot
    (greedy) rows come back unchanged. No CPU branches or data-dependent
    shapes, so it can sit inside a captured graph.
    """
    threshold = probs.amax(dim=-1, keepdim=True) * min_p[:, None]
    kept = torch.where(probs >= threshold, probs, torch.zeros_like(probs))
    return kept / kept.sum(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# Generation-aware processors
#
# Two independent concerns, each off unless the node's SamplerSpec enables it:
#
# * What a request has generated (``GenerationHistory`` / ``HistoryRows``):
#   the windowed frequency penalty (applied in ``fused_temperature_softmax``)
#   and the min-tokens floor on stop ids (``apply_min_tokens_floor``).
# * The filter order (``FilterOrder``): top-p before top-k, with a minimum to
#   keep (``filter_top_k_top_p``).
#
# All of it is tensor ops on per-row device state, so the same code runs
# eagerly and inside a captured graph.
# ---------------------------------------------------------------------------


@dataclass
class HistoryRows:
    """A step's rows of ``GenerationHistory`` and the settings that read them,
    ``[B]`` unless noted. ``None`` leaves a processor out; on the graph path
    that is decided by the node's ``SamplerSpec``, not the batch."""
    count: torch.Tensor                         # int32, tokens generated so far
    tokens: torch.Tensor | None = None          # [B, W] int64 ring, -1 where empty
    window: torch.Tensor | None = None          # int32, 0 = no windowed penalty
    window_penalty: torch.Tensor | None = None  # float32
    min_tokens: torch.Tensor | None = None      # int32
    stop_ids: torch.Tensor | None = None        # [S] int64, the ids ``min_tokens`` bars


@dataclass
class FilterOrder:
    """Per-row top-k/top-p order: HF's top-p first with a minimum to keep."""
    top_p_first: torch.Tensor   # [B] bool
    min_keep: torch.Tensor      # [B] int32


def _kept(probs: torch.Tensor) -> torch.Tensor:
    return (probs > 0).sum(dim=-1)


# Vocabularies up to this size are filtered by `_fused_filter_kernel`, one
# program per row holding the whole row; larger ones by FlashInfer's renorms.
FUSED_FILTER_MAX_VOCAB = 16384
FUSED_FILTER_WARPS = 4


@triton.jit
def _count_ge(x_bits, t):
    return tl.sum((x_bits >= t).to(tl.int32), axis=0)


@triton.jit
def _kth_largest_bits(x_bits, k):
    """The largest threshold ``t`` (float bits) with at least ``k`` entries >= t:
    the k-th largest value's bits, for values in [0, 1]: those order like their
    bits, which are at most 1.0's, so 30 halvings cover them."""
    lo = 0
    hi = 0x3F800000
    for _ in range(30):
        mid = lo + (hi - lo + 1) // 2
        ok = _count_ge(x_bits, mid) >= k
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid - 1)
    return lo


@triton.jit
def _fused_filter_kernel(
    probs_ptr, out_ptr, top_k_ptr, top_p_ptr, first_k_ptr, min_keep_ptr,
    V, stride_in, stride_out,
    HAS_MIN_KEEP: tl.constexpr, BLOCK: tl.constexpr,
):
    """``filter_top_k_top_p`` for one row, in registers: the top-p count of the
    (top-k-first rows: renormalised top-k) distribution by a bitwise search for
    its cutoff, raised to ``min_keep``, clipped to ``k``; then the top-``keep``
    renorm. No sort and one launch for the batch."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < V
    p = tl.load(probs_ptr + row * stride_in + offs, mask=valid, other=0.0)
    p = tl.minimum(tl.maximum(p, 0.0), 1.0)
    bits = p.to(tl.int32, bitcast=True)
    k = tl.load(top_k_ptr + row)
    first_k = tl.load(first_k_ptr + row)
    top_p = tl.load(top_p_ptr + row)

    # the set top-p runs over: the top-`first_k` (all of it for top-p-first rows)
    t_first = 0
    if first_k < V:  # a branch, not tl.where: skip the search when nothing is cut
        t_first = _kth_largest_bits(bits, first_k)
    in_first = bits >= t_first
    mass_first = tl.sum(tl.where(in_first, p, 0.0), axis=0)
    # top-p keeps token i iff the mass strictly above it is < p * mass. That mass
    # falls as i's value rises, so the kept tokens are those >= the smallest
    # threshold t with mass(> t) < p * mass: search for it on the bits, at most 1.0's
    target = top_p * mass_first
    lo = 0
    hi = 0x3F800000
    for _ in range(30):
        mid = lo + (hi - lo) // 2
        above = tl.sum(tl.where(in_first & (bits > mid), p, 0.0), axis=0)
        ok = above < target
        hi = tl.where(ok, mid, hi)
        lo = tl.where(ok, lo, mid + 1)
    n = _count_ge(bits, tl.maximum(lo, t_first))
    # p = 1 removes nothing; the search can't say so, since "the mass above" the
    # smallest tokens rounds to the whole mass in float32
    n = tl.where(top_p >= 1.0, _count_ge(bits, t_first), n)
    if HAS_MIN_KEEP:
        n = tl.maximum(n, tl.load(min_keep_ptr + row))
    keep = tl.minimum(n, k)
    t_keep = 0
    if keep < V:
        t_keep = _kth_largest_bits(bits, keep)
    out = tl.where(valid & (bits >= t_keep), p, 0.0)
    total = tl.sum(out, axis=0)
    tl.store(out_ptr + row * stride_out + offs, out / tl.maximum(total, 1e-30), mask=valid)


@triton.jit
def _fused_sample_kernel(
    logits_ptr, temperature_ptr, top_k_ptr, top_p_ptr, seed_ptr, offset_ptr,
    penalty_ptr, seen_ptr, out_ptr,
    V, stride_b, stride_v, seen_stride_b, seen_stride_v,
    APPLY_PENALTY: tl.constexpr, BLOCK: tl.constexpr,
):
    """One row's token, from its logits, in registers: the repetition penalty,
    temperature softmax, top-k then top-p over the renormalised top-k
    (FlashInfer's order), and an inverse-CDF draw from Philox at the row's
    own (seed, offset), so a request draws the same token at any batch
    position. Temperature 0 takes the argmax.

    The cuts compare the probabilities' full float32 bits, so a token just
    below the k-th one is cut however close it is."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < V
    x = tl.load(logits_ptr + row * stride_b + offs * stride_v, mask=valid, other=-float("inf")).to(tl.float32)
    if APPLY_PENALTY:
        seen = tl.load(
            seen_ptr + row * seen_stride_b + offs * seen_stride_v, mask=valid, other=0,
        ).to(tl.int1)
        x = _penalize(x, seen, tl.load(penalty_ptr + row))
    temp = tl.load(temperature_ptr + row)
    greedy = temp == 0
    x_max, arg = tl.max(x, axis=0, return_indices=True)
    inv_temp = tl.where(greedy, 1.0, 1.0 / tl.maximum(temp, 1e-30))
    # unnormalised: the largest is 1, so every key is at most 1.0's bits (the
    # minimum holds that against an approximate exp just below 0)
    e = tl.where(valid, tl.minimum(tl.exp((x - x_max) * inv_temp), 1.0), 0.0)
    key = e.to(tl.int32, bitcast=True)
    k = tl.load(top_k_ptr + row)
    t = 0
    if k > 0:
        if k < V:  # a branch, not tl.where: skip the search when nothing is cut
            t = _kth_largest_bits(key, k)
    top_p = tl.load(top_p_ptr + row)
    if top_p < 1.0:
        # top-p keeps token i iff the mass strictly above it is < p * mass. That
        # mass falls as i's key rises: search for the smallest key t' with
        # mass(> t') < p * mass
        target = top_p * tl.sum(tl.where(key >= t, e, 0.0), axis=0)
        lo = t
        hi = 0x3F800000
        for _ in range(30):
            mid = lo + (hi - lo) // 2
            ok = tl.sum(tl.where(key > mid, e, 0.0), axis=0) < target
            hi = tl.where(ok, mid, hi)
            lo = tl.where(ok, lo, mid + 1)
        t = lo
    q = tl.where(key >= t, e, 0.0)
    # u in (0, mass]: the first token whose running mass reaches u, never one
    # with no mass
    u = (1.0 - tl.rand(tl.load(seed_ptr + row), tl.load(offset_ptr + row))) * tl.sum(q, axis=0)
    drawn = tl.sum((tl.cumsum(q, axis=0) < u).to(tl.int32), axis=0)
    drawn = tl.minimum(drawn, tl.max(tl.where(q > 0, offs, 0), axis=0))
    tl.store(out_ptr + row, tl.where(greedy, arg, drawn).to(tl.int64))


# Vocabularies up to this size draw in one ``_fused_sample_kernel`` launch, one
# program per row holding the whole row; larger ones through FlashInfer.
FUSED_SAMPLE_MAX_VOCAB = 4096
# The widest row `draw_row` draws as `sample` does, and the warps `fused_sample`
# launches up to it, which `draw_row`'s layout takes too.
FUSED_DRAW_MAX_VOCAB = 2048
FUSED_DRAW_WARPS = 4


class FusedDrawArgs(NamedTuple):
    """Not frozen yet, like the rest of the fused draw. Each row's sampling parameters, for a kernel in the forward
    that draws its own tokens. Row r's i-th draw is ``draw_row(..., seed[r], offset[r] + i, ...)``, which consumes one
    draw from the row's random stream, exactly as one `sample` call does."""

    temperature: torch.Tensor    # [rows] float32
    top_k: torch.Tensor          # [rows] int32, 0 is off
    top_p: torch.Tensor          # [rows] float32
    seed: torch.Tensor           # [rows] int64
    offset: torch.Tensor         # [rows] int64, this kernel's first draw


def fused_sample(
    logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
    seed: torch.Tensor, offset: torch.Tensor,
    rep_penalty: torch.Tensor | None = None, seen_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[B]`` int64 tokens drawn from ``logits [B, V]`` (V up to
    ``FUSED_SAMPLE_MAX_VOCAB``) in one launch: the work of
    ``fused_temperature_softmax`` plus FlashInfer's top-k/top-p draw, which
    is a handful of launches of a few microseconds each at a small vocab.
    Graph-safe."""
    B, V = logits.shape
    out = torch.empty(B, dtype=torch.int64, device=logits.device)
    penalty = rep_penalty is not None and seen_tokens is not None
    _fused_sample_kernel[(B,)](
        logits, temperature, top_k, top_p, seed, offset,
        rep_penalty if penalty else temperature, seen_tokens if penalty else logits, out,
        V, logits.stride(0), logits.stride(1),
        seen_tokens.stride(0) if penalty else 0, seen_tokens.stride(1) if penalty else 0,
        APPLY_PENALTY=penalty, BLOCK=triton.next_power_of_2(V),
        num_warps=FUSED_DRAW_WARPS if V <= FUSED_DRAW_MAX_VOCAB else 8,
    )
    return out


def _fused_draw(
    logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
    seed: torch.Tensor | None, offset: torch.Tensor | None,
    rep_penalty: torch.Tensor | None, seen_tokens: torch.Tensor | None,
    min_p: torch.Tensor | None, history: HistoryRows | None, order: FilterOrder | None,
    return_probs: bool, fused_draw: bool,
) -> torch.Tensor | None:
    """``fused_sample``'s draw when ``fused_draw`` and it covers the step, else None
    (FlashInfer draws). A node's eager and captured samplers pass the same
    ``fused_draw``, which ``SamplerResource`` decides from the node's spec (none of
    the processors ``fused_sample`` lacks), so a request's eager and captured
    steps draw through the same kernel whatever its batch asks for."""
    if (
        not fused_draw or logits.shape[1] > FUSED_SAMPLE_MAX_VOCAB or seed is None or offset is None
        or min_p is not None or history is not None or order is not None or return_probs
    ):
        return None
    return fused_sample(logits, temperature, top_k, top_p, seed, offset, rep_penalty, seen_tokens)


def filter_top_k_top_p(
    probs: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
    order: FilterOrder | None = None, fused: bool = True,
) -> torch.Tensor:
    """The top-k/top-p filtered, renormalised distribution, in either order.

    Both filters keep a prefix of the tokens sorted by probability, so each
    order reduces to one per-row count ``L`` and a single top-``L`` renorm:

    * top-k first (FlashInfer's order): ``L`` = what top-p keeps of the
      renormalised top-k.
    * top-p first (HF ``TopPLogitsWarper`` then ``TopKLogitsWarper``):
      ``L = min(k, n_p)``, ``n_p`` what top-p keeps of the full distribution,
      raised to ``min_keep`` as HF's ``min_tokens_to_keep`` does.
    """
    vocab = probs.shape[1]
    k = torch.where(top_k > 0, top_k, vocab).to(torch.int32)
    # one top-p pass for both orders: a top-p-first row's top-k here is the
    # whole vocabulary, which leaves its distribution as it is
    first_k = (k if order is None else torch.where(order.top_p_first, vocab, k)).to(torch.int32)
    if fused and probs.is_cuda and vocab <= FUSED_FILTER_MAX_VOCAB and probs.dtype == torch.float32:
        out = torch.empty_like(probs)
        _fused_filter_kernel[(probs.shape[0],)](
            probs, out, k, top_p.to(torch.float32), first_k,
            order.min_keep if order is not None else k,  # k: a placeholder pointer
            vocab, probs.stride(0), out.stride(0),
            HAS_MIN_KEEP=order is not None,
            BLOCK=triton.next_power_of_2(vocab), num_warps=FUSED_FILTER_WARPS,
        )
        return out
    first = _top_k_renorm_probs(probs, first_k)
    # FlashInfer's top-p expects p in (0, 1); p = 1 removes nothing
    n = torch.where(top_p >= 1.0, _kept(first), _kept(_top_p_renorm_probs(first, top_p)))
    if order is not None:
        n = torch.maximum(n, order.min_keep)
    return _top_k_renorm_probs(probs, torch.minimum(n.to(torch.int32), k))


def apply_min_tokens_floor(probs: torch.Tensor, rows: HistoryRows) -> torch.Tensor:
    """Zero the stop ids for rows that have generated fewer than ``min_tokens``
    tokens, and renormalise. Upstream floors after top-k/top-p, so this runs on
    the filtered distribution; a row whose whole kept mass is stop ids keeps
    its unfloored distribution."""
    floor = rows.count < rows.min_tokens
    cols = probs.index_select(1, rows.stop_ids)
    floored = probs.index_copy(1, rows.stop_ids, torch.where(floor[:, None], 0.0, cols))
    mass = floored.sum(dim=-1, keepdim=True)
    return torch.where(mass > 0, floored / mass.clamp_min(1e-30), probs)


def advance_history(rows: HistoryRows, tokens: torch.Tensor) -> None:
    """Fold this step's sampled tokens into ``rows`` in place: into the ring at
    ``count % window`` (order inside the window doesn't matter to a frequency
    penalty), then the count."""
    if rows.tokens is not None:
        window = rows.window.clamp_min(1)
        pos = (rows.count % window).long()[:, None]
        new = torch.where(
            (rows.window > 0)[:, None], tokens.reshape(-1, 1).to(rows.tokens.dtype),
            rows.tokens.gather(1, pos),
        )
        rows.tokens.scatter_(1, pos, new)
    rows.count.add_(1)


def token_logprobs(logits: torch.Tensor, tokens: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """Raw log-probs of ``tokens`` under ``softmax(logits / T)``, before the
    penalty and filters, with T = 1 for greedy rows; graph-safe."""
    if logits.is_cuda:
        return _token_logprobs_cuda(logits, tokens, temperature)
    t = torch.where(temperature > 0, temperature, 1.0).float().unsqueeze(1)
    # fp32 by promotion against ``t``, without a second [B, V] copy
    scaled = logits / t
    norm = scaled.logsumexp(dim=-1, keepdim=True)
    return (scaled.gather(1, tokens.long().unsqueeze(1)) - norm).squeeze(1)


def processed_logprobs(
    probs: torch.Tensor, tokens: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
    history: "HistoryRows | None" = None, order: "FilterOrder | None" = None,
) -> torch.Tensor:
    """Log-probs of ``tokens`` under the distribution they were drawn from:
    ``probs`` (after the penalty, temperature and min-p) filtered and floored
    as ``_filter_floor_and_draw`` does. 0 for greedy rows; graph-safe."""
    tokens = tokens.long().view(-1, 1)
    floor = history is not None and history.stop_ids is not None
    if order is not None or floor:
        filtered = filter_top_k_top_p(probs, top_k, top_p, order)
        if floor:
            filtered = apply_min_tokens_floor(filtered, history)
        picked = filtered.gather(1, tokens)
    else:
        # FlashInfer's own order, as the draw: two renorms and no counting pass
        first = _top_k_renorm_probs(probs, torch.where(top_k > 0, top_k, probs.shape[1]))
        then = _top_p_renorm_probs(first, top_p)
        picked = torch.where(top_p[:, None] < 1.0, then.gather(1, tokens), first.gather(1, tokens))
    # a renormed near-certain token can land a ulp above 1
    return picked.squeeze(1).log().clamp_max(0)


@triton.jit
def _token_logprob_kernel(
    chunk_max_ptr, chunk_sum_ptr, logits_ptr, tokens_ptr, temperature_ptr, out_ptr,
    NSPLIT, part_stride_b, stride_b, stride_v,
    BLOCK_N: tl.constexpr,
):
    """Fold a row's partials into its logsumexp and score its token, scaled
    as ``_split_partials_kernel`` scales a greedy row (T = 1)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < NSPLIT
    base = row * part_stride_b + offs
    cmax = tl.load(chunk_max_ptr + base, mask=mask, other=-float("inf"))
    csum = tl.load(chunk_sum_ptr + base, mask=mask, other=0.0)
    gmax = tl.max(cmax)
    gsum = tl.sum(tl.where(mask, csum * tl.exp(cmax - gmax), 0.0))
    temp = tl.load(temperature_ptr + row)
    inv_temp = tl.where(temp == 0, 1.0, 1.0 / tl.maximum(temp, 1e-30))
    tok = tl.load(tokens_ptr + row)
    picked = tl.load(logits_ptr + row * stride_b + tok * stride_v).to(tl.float32) * inv_temp
    # the partials' approximate exp can put a near-certain token a hair above 0
    tl.store(out_ptr + row, tl.minimum(picked - gmax - tl.log(gsum), 0.0))


def _token_logprobs_cuda(logits: torch.Tensor, tokens: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """``token_logprobs`` in one fp32 pass, on the split-V softmax's partials.
    Plain torch doubled a captured sampler step at bs 128 on a 248k vocab."""
    B, V = logits.shape
    nsplit, chunk = _split_layout(B, V, logits.device)
    f32 = dict(device=logits.device, dtype=torch.float32)
    cmax = torch.empty((B, nsplit), **f32)
    csum = torch.empty((B, nsplit), **f32)
    carg = torch.empty((B, nsplit), device=logits.device, dtype=torch.int32)
    out = torch.empty(B, **f32)
    hist_args, hist_flags = _history_kernel_args(None, logits)
    with torch.cuda.device(logits.device):
        _split_partials_kernel[(B, nsplit)](
            logits, temperature, logits, logits, *hist_args, cmax, csum, carg,
            V, chunk, logits.stride(0), logits.stride(1), 0, 0, cmax.stride(0),
            BLOCK_SIZE=min(_SPLIT_MAX_BLOCK, triton.next_power_of_2(chunk)),
            # for its greedy rows' T = 1; the argmax it also takes goes unread
            APPLY_PENALTY=False, INCLUDE_GREEDY=True, **hist_flags,
            num_warps=8, num_stages=2,
        )
        _token_logprob_kernel[(B,)](
            cmax, csum, logits, tokens, temperature, out,
            nsplit, cmax.stride(0), logits.stride(0), logits.stride(1),
            BLOCK_N=triton.next_power_of_2(nsplit), num_warps=1,
        )
    return out


class GenerationHistory:
    """Per-request device state for the history-aware processors: how many
    tokens each request has generated, and a ring of its last ``window``.

    Shared by the eager sampler and the graph path, so a request that samples
    its first token eagerly and decodes under a graph keeps one history. The
    master rows (``count``, ``tokens``) live on the device and are only ever
    written there: the eager sampler reads and writes them around its draw; the
    graph path gathers this step's rows into fixed per-step buffers inline
    (``gather_step``), the replay advances those, and ``scatter_step`` writes
    the real rows back after it -- the RNG offset's round trip.

    Slot bookkeeping is host-side and may run on the main thread; every device
    write (growing the masters, resetting a new request's row) is deferred to
    the next gather on the GPU thread, so it is ordered behind the commits of
    the request that held the slot before. Slot 0 is a scratch row: padding
    rows read it, and nothing real writes it.
    """

    def __init__(self, window: int, device: torch.device, capacity: int = 64):
        self.window = window
        self.device = device
        self._lock = threading.Lock()
        self._rid_to_slot: dict[Any, int] = {}
        self._capacity = capacity
        self._free = list(range(capacity - 1, 0, -1))
        self._pending_reset: set[int] = set()
        self.count = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.tokens = torch.full((capacity, window), -1, dtype=torch.long, device=device)
        self._stager = PinnedStager(torch.long, numel=capacity)
        # graph path, allocated by ``allocate_step_buffers``
        self.step_count: torch.Tensor | None = None
        self.step_tokens: torch.Tensor | None = None
        self._step_idx: torch.Tensor | None = None
        self._step_real_bs = 0

    def register(self, rid) -> None:
        with self._lock:
            if rid in self._rid_to_slot:
                return
            if not self._free:
                old = self._capacity
                self._capacity *= 2
                self._free = list(range(self._capacity - 1, old - 1, -1))
            slot = self._free.pop()
            self._rid_to_slot[rid] = slot
            self._pending_reset.add(slot)

    def unregister(self, rid) -> None:
        with self._lock:
            slot = self._rid_to_slot.pop(rid, None)
            if slot is not None:
                self._pending_reset.discard(slot)
                self._free.append(slot)

    def _sync_device(self) -> None:
        """Apply the deferred device writes. GPU thread only."""
        with self._lock:
            capacity = self._capacity
            resets, self._pending_reset = self._pending_reset, set()
        if capacity > self.count.shape[0]:
            n = self.count.shape[0]
            count = torch.zeros(capacity, dtype=self.count.dtype, device=self.device)
            tokens = torch.full((capacity, self.window), -1, dtype=torch.long, device=self.device)
            count[:n].copy_(self.count)
            tokens[:n].copy_(self.tokens)
            self.count, self.tokens = count, tokens
        for slot in resets:
            self.count[slot:slot + 1].zero_()
            if self.window:
                self.tokens[slot:slot + 1].fill_(-1)

    def _slots(self, request_ids, padded_bs: int) -> list[int]:
        get = self._rid_to_slot.get
        rows = [get(rid, 0) for rid in request_ids]
        rows.extend([0] * (padded_bs - len(rows)))
        return rows

    # -- eager --------------------------------------------------------------

    def read(self, request_ids) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(rows, tokens, count)`` for ``request_ids``: copies, which the
        caller advances and hands back to ``write``."""
        self._sync_device()
        rows = torch.empty(len(request_ids), dtype=torch.long, device=self.device)
        self._stager.copy_(rows, self._slots(request_ids, len(request_ids)))
        return rows, self.tokens.index_select(0, rows), self.count.index_select(0, rows)

    def write(self, rows: torch.Tensor, tokens: torch.Tensor, count: torch.Tensor) -> None:
        self.count.index_copy_(0, rows, count)
        if self.window:
            self.tokens.index_copy_(0, rows, tokens)

    # -- graph --------------------------------------------------------------

    def allocate_step_buffers(self, max_bs: int) -> None:
        if self.step_count is not None and self.step_count.shape[0] >= max_bs:
            return
        self.step_count = torch.zeros(max_bs, dtype=torch.int32, device=self.device)
        self.step_tokens = torch.full((max_bs, self.window), -1, dtype=torch.long, device=self.device)
        self._step_idx = torch.zeros(max_bs, dtype=torch.long, device=self.device)

    def gather_step(self, request_ids, padded_bs: int) -> None:
        """This step's rows into the per-step buffers. Inline on the GPU
        thread, after the previous step's ``scatter_step``: like the RNG
        offset, these are single-buffered and read what that step wrote."""
        self._sync_device()
        idx = self._step_idx[:padded_bs]
        self._stager.copy_(idx, self._slots(request_ids, padded_bs))
        torch.index_select(self.count, 0, idx, out=self.step_count[:padded_bs])
        if self.window:
            torch.index_select(self.tokens, 0, idx, out=self.step_tokens[:padded_bs])
        self._step_real_bs = len(request_ids)

    def scatter_step(self, keep: torch.Tensor | None = None) -> None:
        """The replay's advanced rows back to their masters; real rows only, and
        of those only ``keep``'s (``SamplerBuffers.keep_mask``; None: all)."""
        n = self._step_real_bs
        idx = self._step_idx[:n]
        count, tokens = self.step_count[:n], self.step_tokens[:n]
        if keep is not None:
            count = torch.where(keep, count, self.count.index_select(0, idx))
            tokens = torch.where(keep[:, None], tokens, self.tokens.index_select(0, idx))
        self.count.index_copy_(0, idx, count)
        if self.window:
            self.tokens.index_copy_(0, idx, tokens)


# Temperatures below this are greedy: past it 1/T overflows fp32 and the paths disagree.
GREEDY_TEMPERATURE = 1e-5


@triton.jit
def _argmax_partials_kernel(logits_ptr, max_ptr, arg_ptr, V, CHUNK, stride_b, NSPLIT, BLOCK: tl.constexpr):
    """Each (row, chunk)'s max and its first index. Every lane keeps its own
    first maximum (a strict ``>`` over rising offsets), so the lowest index
    of the lanes at the chunk's max is the chunk's first."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * CHUNK
    hi = tl.minimum(lo + CHUNK, V)
    lanes = tl.arange(0, BLOCK)
    best = tl.full([BLOCK], -float("inf"), tl.float32)
    arg = lo + lanes
    for start in range(lo, hi, BLOCK):
        offs = start + lanes
        vals = tl.load(logits_ptr + row * stride_b + offs, mask=offs < hi, other=-float("inf")).to(tl.float32)
        up = vals > best
        best = tl.where(up, vals, best)
        arg = tl.where(up, offs, arg)
    top = tl.max(best, axis=0)
    tl.store(max_ptr + row * NSPLIT + split, top)
    tl.store(arg_ptr + row * NSPLIT + split, tl.min(tl.where(best == top, arg, 2147483647), axis=0))


@triton.jit
def _argmax_combine_kernel(max_ptr, arg_ptr, out_ptr, NSPLIT, BLOCK_N: tl.constexpr):
    """A row's first index at its max, from its chunks'."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < NSPLIT
    cmax = tl.load(max_ptr + row * NSPLIT + offs, mask=mask, other=-float("inf"))
    carg = tl.load(arg_ptr + row * NSPLIT + offs, mask=mask, other=2147483647)
    top = tl.max(cmax, axis=0)
    tl.store(out_ptr + row, tl.min(tl.where(cmax == top, carg, 2147483647), axis=0).to(tl.int64))


def greedy_tokens(logits: torch.Tensor) -> torch.Tensor:
    """``[B]`` int64: each row's argmax, the lowest index among equal maxima,
    which is the token the full sampler's one-hot puts a greedy row on. On
    CUDA a split over the vocab in two launches; at B300 248k-vocab rows it
    took 5 / 9 / 13 us for 16 / 64 / 128 rows against torch's 16 / 29 / 43."""
    if logits.device.type != "cuda" or logits.stride(-1) != 1:
        return torch.argmax(logits, dim=-1)
    batch, vocab = logits.shape
    # about a thousand blocks at decode widths: a narrow batch needs finer chunks to fill the GPU
    chunk = 4096 if batch <= 16 else 8192
    nsplit = triton.cdiv(vocab, chunk)
    cmax = torch.empty((batch, nsplit), device=logits.device, dtype=torch.float32)
    carg = torch.empty((batch, nsplit), device=logits.device, dtype=torch.int32)
    out = torch.empty(batch, device=logits.device, dtype=torch.int64)
    with torch.cuda.device(logits.device):
        _argmax_partials_kernel[(batch, nsplit)](
            logits, cmax, carg, vocab, chunk, logits.stride(0), nsplit, BLOCK=1024, num_warps=4,
        )
        _argmax_combine_kernel[(batch,)](
            cmax, carg, out, nsplit, BLOCK_N=triton.next_power_of_2(nsplit), num_warps=1,
        )
    return out


def samples_greedy(cfg: "SamplingConfig") -> bool:
    """Whether the full sampler's token for ``cfg`` is always its row's argmax.

    Greedy is temperature 0 as ``canonical_sampling_values`` reads it (below
    ``GREEDY_TEMPERATURE``), not top-k 1, which breaks exact ties by the seed.
    Its filters are then written off: the argmax is the first token any
    top-k, top-p or min-p filter keeps, so a greedy row with top_p < 1 draws
    the same token. What does move it is a penalty (the seen-token mask or the
    window) or the min-tokens floor, both applied to the logits first, and a
    row asking for log-probs needs the full sampler's scoring.
    """
    temperature = canonical_sampling_values(cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p)[0]
    return (
        temperature == 0 and cfg.repetition_penalty == 1 and cfg.min_tokens == 0 and not cfg.return_logprobs
    )


def canonical_sampling_values(
    temperature, top_k, top_p, min_p,
) -> tuple[float, int, float, float]:
    """The one meaning of each knob, applied before either sampler reads it.

    ``temperature`` below ``GREEDY_TEMPERATURE`` is greedy (0). A greedy row
    ignores top-k / top-p / min-p, so they are written as off.
    """
    if temperature < GREEDY_TEMPERATURE:
        return 0.0, 0, 1.0, 0.0
    # any top_k past the vocab is off; past int32 it would not even fit the buffers
    top_k = int(top_k) if int(top_k) < 2**31 else 0
    return float(temperature), top_k, float(top_p), float(min_p)


class ScalarField(NamedTuple):
    """One per-request scalar a captured sampler reads per row: a ``HostBuffer``
    of ``SamplerBuffers`` by this name, and a cell of the resident rows."""
    name: str
    dtype: torch.dtype
    default: float


def scalar_fields(
    enable_min_p: bool = False, windowed: bool = False, min_tokens: bool = False,
    enable_top_p_first: bool = False, enable_logprobs: bool = False,
    enable_processed_logprobs: bool = False,
) -> tuple[ScalarField, ...]:
    """The scalars a sampler's spec enables, in the order its per-step rows
    pack them. Every field defaults to what ``SamplingConfig()`` reads as."""
    fields = [
        ScalarField("temperature", torch.float32, 1.0),
        ScalarField("top_k", torch.int32, 0),
        ScalarField("top_p", torch.float32, 1.0),
        ScalarField("seed", torch.long, 0),
        ScalarField("rep_penalty", torch.float32, 1.0),
    ]
    if enable_min_p:
        fields.append(ScalarField("min_p", torch.float32, 0.0))
    if windowed:
        fields += [ScalarField("window", torch.int32, 0), ScalarField("window_penalty", torch.float32, 1.0)]
    if min_tokens:
        fields.append(ScalarField("min_tokens", torch.int32, 0))
    if enable_top_p_first:
        fields += [ScalarField("top_p_first", torch.bool, False), ScalarField("top_p_min_keep", torch.int32, 1)]
    if enable_logprobs:
        fields.append(ScalarField("return_logprobs", torch.bool, False))
    if enable_processed_logprobs:
        fields.append(ScalarField("processed_logprobs", torch.bool, False))
    return tuple(fields)


def scalar_values(cfg: "SamplingConfig", windowed: bool) -> dict[str, float | int | bool]:
    """Each scalar's value for ``cfg``: the eager sampler's canonical values
    (greedy: the prep kernel's one-hot at argmax, filters off), so both paths
    read one meaning. A field the spec doesn't enable is never read."""
    t, k, p, m = canonical_sampling_values(cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p)
    return {
        "temperature": t, "top_k": k, "top_p": p, "seed": cfg.seed,
        # a windowed request's penalty is count-based, so the mask is inert for it
        "rep_penalty": float(cfg.presence_penalty if windowed else cfg.repetition_penalty),
        "min_p": m,
        "window": int(cfg.repetition_window),
        "window_penalty": float(cfg.window_penalty),
        "min_tokens": int(cfg.min_tokens),
        "top_p_first": bool(cfg.top_p_first),
        "top_p_min_keep": int(cfg.top_p_min_keep),
        "return_logprobs": bool(cfg.return_logprobs),
        "processed_logprobs": cfg.logprobs_mode == "processed",
    }


@dataclass
class SamplingConfig:
    # Sizes the per-request seen-token mask for the repetition penalty. When set,
    # it MUST equal the model's logit width (lm_head/codec_head output dim): the
    # mask is indexed as ``[B, vocab_size]`` against ``logits[B, V]``, and on the
    # CUDA-graph path it also gates allocation of the in-graph penalty buffers.
    vocab_size: int | None = None
    temperature: float = 0.6
    top_k: int = 0
    top_p: float = 1
    ignore_eos: bool = False # used for benchmark parity
    repetition_penalty: float = 1
    min_p: float = 0.0  # 0 = disabled; see ``SamplingReqConfig.min_p``
    # see the fields of the same names on ``SamplingReqConfig``
    repetition_window: int = 0
    min_tokens: int = 0
    top_p_first: bool = False
    top_p_min_keep: int = 1
    # whether the penalty also counts the prompt's tokens; see ``SamplingReqConfig``
    penalize_prompt: bool = True
    return_logprobs: bool = False
    logprobs_mode: str = "raw"
    _seed: int = 0 # set by the conductor

    def set_seed(self, seed: int):
        self._seed = seed

    @property
    def presence_penalty(self) -> float:
        """The penalty the seen-token mask applies: a windowed request's
        penalty is count-based (``HistoryRows``) instead."""
        return self.repetition_penalty if self.repetition_window == 0 else 1.0

    @property
    def window_penalty(self) -> float:
        return self.repetition_penalty if self.repetition_window > 0 else 1.0

    @property
    def uses_history(self) -> bool:
        return self.repetition_window > 0 or self.min_tokens > 0

    @property
    def uses_filter_order(self) -> bool:
        return self.top_p_first or self.top_p_min_keep > 1

    @property
    def seed(self):
        return self._seed


@dataclass
class BaseSampler(ABC):
    def _broadcast_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """In-place broadcast of ``tokens`` from rank 0 to all TP ranks.

        No-op for ``tp_group`` of size 1 (trivial group / non-TP) or
        unset. Subclasses set ``self.tp_group`` so all TP ranks agree
        on the sampled token (otherwise per-rank RNG diverges →
        mid-sequence garbage, hangs on EOS, KV drift).
        """
        tp_group = getattr(self, "tp_group", None)
        if tp_group is None or tp_group.world_size == 1:
            return tokens
        return tp_group.broadcast(tokens)

    @abstractmethod
    def sample(
        self, request_ids: list[str], logits: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        pass


@dataclass
class SeenTokenMask:
    request_id: str
    _seen_token_mask: torch.Tensor | None

    @classmethod
    def new(cls, request_id: str, vocab_size: int | None, device):
        return cls(
            request_id=request_id,
            _seen_token_mask=torch.zeros(
                vocab_size, dtype=torch.bool, device=device
            ) if vocab_size is not None else None,

        )

    def add_tokens(self, tokens: torch.Tensor | int):
        if self._seen_token_mask is None:
            logger.warning(
                "Calling add_tokens on an uninitialized SeenTokenMask, i.e., "
                "one where the vocab_size was provided in the SamplingConfig or "
                "the SamplingConfig has not yet been registered with the Sampler.s"
            )
            return
        idx = torch.as_tensor(
            tokens, dtype=torch.long, device=self._seen_token_mask.device,
        ).reshape(-1)
        self._seen_token_mask.scatter_(0, idx, True)


class SamplingRows(NamedTuple):
    """A step's per-row sampling settings on the device, as `Sampler.sample` and an eager verify read them."""
    temperature: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    # None when no row filters by min-p
    min_p: torch.Tensor | None
    seed: torch.Tensor
    order: "FilterOrder | None"


@dataclass
class Sampler(BaseSampler):
    device: torch.device
    _sampling_config: dict[str, SamplingConfig] = field(default_factory=dict)
    _seen_token_mask: dict[str, SeenTokenMask]= field(default_factory=dict)
    # Per-request RNG offset, advanced once per sampled step. Paired with the
    # request's fixed seed, this steps the philox stream so deterministic
    # (seeded) sampling draws a fresh number each step — otherwise identical
    # (seed, offset=0) draws repeat forever and stable logits never reach EOS.
    _step_offset: dict[str, int] = field(default_factory=dict)
    tp_group: "CommGroup | None" = None  # noqa: F821
    # Set by a ``SamplerResource`` whose spec enables a generation-aware
    # processor; ``None`` keeps every step on the plain path.
    history: GenerationHistory | None = None
    stop_ids: torch.Tensor | None = None
    enable_top_p_first: bool = False
    # Whether the node draws through ``fused_sample`` where it covers the step
    # (``SamplerResource.fused_draw``), as its captured sampler does.
    fused_draw: bool = True
    # The last ``sample``'s sampled-token log-probs, NaN in a row that did not
    # ask; None when no row asked.
    logprobs: torch.Tensor | None = None
    _settings_stager: PinnedStager | None = None

    def add_request(self, request_id: str):
        self._sampling_config[request_id] = SamplingConfig()
        self._seen_token_mask[request_id] =  SeenTokenMask.new(
            request_id,
            vocab_size=None,
            device=self.device
        )
        self._step_offset[request_id] = 0
        # lazy init _seen_token_mask, taking vocab size from logits or cfg

    def get_token_mask(self, request_id: str):
        return self._seen_token_mask[request_id]

    def remove_request(self, request_id: str):
        if request_id in self._sampling_config:
            del self._sampling_config[request_id]
        if request_id in self._seen_token_mask:
            del self._seen_token_mask[request_id]
        self._step_offset.pop(request_id, None)

    def set_config(self, request_id: str, **kwargs):
        old_vocab_size = self._sampling_config[request_id].vocab_size
        curr_config = asdict(self._sampling_config[request_id])
        # None is "not set": it keeps the current value rather than replacing it
        kwargs = {
            k: arg for k, arg in kwargs.items()
            if k in curr_config.keys() and arg is not None
        }
        merged = {**curr_config, **kwargs}
        (merged["temperature"], merged["top_k"], merged["top_p"],
         merged["min_p"]) = canonical_sampling_values(
            merged["temperature"], merged["top_k"], merged["top_p"], merged["min_p"],
        )
        self._sampling_config[request_id] = SamplingConfig(**merged)

        new_vocab_size = self._sampling_config[request_id].vocab_size
        if old_vocab_size != new_vocab_size:
            self._seen_token_mask[request_id] = SeenTokenMask.new(
                request_id=request_id,
                vocab_size=new_vocab_size,
                device=self.device
            )

    # sampling runs inside the forward; nothing here is worth tracing
    @torch.compiler.disable
    def sample(
        self, request_ids: list[str], logits: torch.Tensor,
        apply_penalty: bool = True, apply_filters: bool = True,
        kept_rids: "frozenset | None" = None,
        rand_offset: torch.Tensor | None = None, greedy: bool = False, **kwargs
    ) -> torch.Tensor:
        """Return the sampled tokens as a single [B] int tensor.

        Callers that want a per-rid mapping can slice `tokens[i:i+1]` using
        the rid order in `request_ids`. We return the raw tensor (instead of
        a dict of views) because constructing the dict adds Python overhead
        the hot path doesn't need.

        ``apply_penalty`` False skips the repetition penalty, as the captured
        sampler does for a node or step without it. Only ``kept_rids`` (None:
        all) advance their RNG offset and seen-token mask.

        ``rand_offset`` ([B], on the device) draws at the caller's offsets
        instead of ``_step_offset``, and leaves advancing them to the caller.

        ``greedy``: every row samples greedily (``samples_greedy``), so each
        takes its row's argmax, as the captured sampler's lean step does. The
        offsets and history move as on a full step.
        """
        configs = [self._sampling_config[rid] for rid in request_ids]
        history, rows = self._gather_history(request_ids, configs)
        if greedy:
            tokens = self._broadcast_tokens(greedy_tokens(logits))
            # no row of a greedy step asked for one
            self.logprobs = None
            if history is not None:
                self._write_history(history, rows, tokens, request_ids, kept_rids)
            if rand_offset is None:
                self._advance_offsets(request_ids, kept_rids, logits)
            return tokens
        temperature, top_k, top_p, min_p, seed, order = self._row_settings(configs, logits.device, apply_filters)
        if self.history is not None:
            # a windowed request's penalty is in ``history``, not the mask
            penalties = [c.presence_penalty for c in configs]
        else:
            penalties = [c.repetition_penalty for c in configs]
        r_pen = torch.tensor(penalties, device=logits.device)
        own_offsets = rand_offset is None
        if own_offsets:
            rand_offset = torch.tensor(
                [self._step_offset.get(rid, 0) for rid in request_ids],
                device=logits.device, dtype=torch.long,
            )

        any_rep_pen = apply_penalty and any(p != 1.0 for p in penalties)
        any_greedy = any(c.temperature == 0 for c in configs)
        top_k_zero_count = sum(c.top_k == 0 or not apply_filters for c in configs)

        for rid in request_ids:
            if self._seen_token_mask[rid]._seen_token_mask is None:
                self._seen_token_mask[rid] = SeenTokenMask.new(
                    rid, vocab_size=logits.shape[1],
                    device=self.device
                )

        seen_mask = None
        if any_rep_pen:
            seen_mask = torch.stack(
                [self._seen_token_mask[rid]._seen_token_mask for rid in request_ids], dim=0,
            )

        processed = [c.return_logprobs and c.logprobs_mode == "processed" for c in configs]
        tokens = sample_tokens(
            logits=logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=r_pen,
            seen_token_mask=seen_mask,
            any_greedy=any_greedy,
            top_k_zero_count=top_k_zero_count,
            seed=seed,
            rand_offset=rand_offset,
            min_p=min_p,
            history=history,
            order=order,
            return_probs=any(processed),
            fused_draw=self.fused_draw,
        )
        tokens, probs = tokens if any(processed) else (tokens, None)

        # TODO: make this scatter async. Currently runs 2 kernels per rid
        # (broadcast-True + index_put) on the default stream, serializing N=bs
        # small launches that add up (~500 µs at bs=8 for Orpheus with
        # repetition_penalty=1.3). Two options to fix:
        #   (a) Shared [max_concurrent, V] buffer with rid→slot mapping; replace
        #       the loop with a single batched `buf[slots, tokens] = True`
        #       scatter — one launch instead of N.
        #   (b) Issue the updates on a side CUDA stream so the main stream
        #       (next prefill/decode) doesn't wait. The next sample() for the
        #       same rid would need to sync, but amortized over a full
        #       generation this is cheap.
        tokens = self._broadcast_tokens(tokens)

        want = [c.return_logprobs for c in configs]
        self.logprobs = None
        if any(want):
            chosen = token_logprobs(logits, tokens, temperature)
            if probs is not None:
                chosen = torch.where(
                    torch.tensor(processed, device=logits.device),
                    processed_logprobs(probs, tokens, top_k, top_p, history, order), chosen,
                )
            self.logprobs = torch.where(torch.tensor(want, device=logits.device), chosen, torch.nan)

        if history is not None:
            self._write_history(history, rows, tokens, request_ids, kept_rids)

        if any_rep_pen:
            for i, rid in enumerate(request_ids):
                if kept_rids is None or rid in kept_rids:
                    self._seen_token_mask[rid].add_tokens(tokens[i:i+1])

        if own_offsets:
            self._advance_offsets(request_ids, kept_rids, logits)
        return tokens

    def _write_history(self, history, rows, tokens, request_ids, kept_rids) -> None:
        advance_history(history, tokens)
        new_tokens, count = history.tokens, history.count
        if kept_rids is not None:
            # only the kept rows' draws count
            sel = torch.tensor([i for i, rid in enumerate(request_ids) if rid in kept_rids],
                               dtype=torch.long, device=rows.device)
            rows, count = rows.index_select(0, sel), count.index_select(0, sel)
            new_tokens = None if new_tokens is None else new_tokens.index_select(0, sel)
        self.history.write(rows, new_tokens, count)

    def _advance_offsets(self, request_ids, kept_rids, logits: torch.Tensor) -> None:
        # FlashInfer consumes one offset unit per sampled row. The XPU kernel
        # consumes one Philox region per logit in its row, so advancing by one
        # would make consecutive decode steps reuse overlapping RNG regions.
        offset_stride = _rng_offset_stride(
            logits.device.type, logits.shape[-1],
        )
        for rid in request_ids:
            if kept_rids is not None and rid not in kept_rids:
                continue
            self._step_offset[rid] = (
                self._step_offset.get(rid, 0) + offset_stride
            )

    def _stage(self, rows: list[list[float]]) -> torch.Tensor:
        """Per-request settings ``[len(rows), B]`` on the device in one pinned H2D
        (float32 holds every int a setting can take exactly)."""
        values = np.asarray(rows, dtype=np.float32)
        if self._settings_stager is None:
            self._settings_stager = PinnedStager(torch.float32, numel=values.size)
        dev = torch.empty(values.shape, dtype=torch.float32, device=self.device)
        self._settings_stager.copy_(dev, values.reshape(-1))
        return dev

    def _gather_history(
        self, request_ids: list[str], configs: list[SamplingConfig],
    ) -> tuple["HistoryRows | None", torch.Tensor | None]:
        """This batch's ``HistoryRows`` and the master rows they came from;
        ``None`` when the node keeps no history or no row uses it."""
        if self.history is None or not any(c.uses_history for c in configs):
            return None, None
        rows, tokens, count = self.history.read(request_ids)
        dev = self._stage([
            [c.repetition_window for c in configs],
            [c.window_penalty for c in configs],
            [c.min_tokens for c in configs],
        ])
        windowed = self.history.window > 0
        return HistoryRows(
            count=count,
            tokens=tokens if windowed else None,
            window=dev[0].to(torch.int32) if windowed else None,
            window_penalty=dev[1] if windowed else None,
            min_tokens=dev[2].to(torch.int32) if self.stop_ids is not None else None,
            stop_ids=self.stop_ids,
        ), rows

    def row_settings(
        self, request_ids: list[str], device: torch.device, apply_filters: bool = True,
    ) -> SamplingRows:
        """Each request's sampling settings, one row a request, as `sample` reads them."""
        return self._row_settings([self._sampling_config[rid] for rid in request_ids], device, apply_filters)

    def _row_settings(self, configs: list[SamplingConfig], device: torch.device, apply_filters: bool) -> SamplingRows:
        return SamplingRows(
            temperature=torch.tensor([c.temperature for c in configs], device=device),
            top_k=torch.tensor([c.top_k if apply_filters else 0 for c in configs], device=device, dtype=torch.int32),
            top_p=torch.tensor([c.top_p if apply_filters else 1.0 for c in configs], device=device),
            min_p=(
                torch.tensor([c.min_p for c in configs], device=device) if any(c.min_p > 0 for c in configs) else None
            ),
            seed=torch.tensor([c.seed for c in configs], device=device, dtype=torch.long),
            order=self._gather_filter(configs),
        )

    def _gather_filter(self, configs: list[SamplingConfig]) -> "FilterOrder | None":
        """This batch's ``FilterOrder``; ``None`` when the node lacks it or no
        row asks for HF's order."""
        if not self.enable_top_p_first or not any(c.uses_filter_order for c in configs):
            return None
        dev = self._stage([[c.top_p_first for c in configs], [c.top_p_min_keep for c in configs]])
        return FilterOrder(top_p_first=dev[0] != 0, min_keep=dev[1].to(torch.int32))


def _flashinfer_sampling(name: str):
    def factory():
        import flashinfer

        return getattr(flashinfer.sampling, name)
    return factory


def _rocm_sampling(name: str):
    def factory():
        from mstar.engine.resources.sampler.rocm import sampling_from_probs

        return sampling_from_probs(name)
    return factory


def _rocm_op(name: str):
    def factory():
        from mstar.engine.resources.sampler.rocm import sampling_op

        return sampling_op(name)
    return factory


# FlashInfer's rejection samplers, reading one device seed/offset per row.
# Every platform but ROCm keeps upstream FlashInfer, as before this dispatch.
_top_p_sampling_from_probs = PlatformDispatch(
    "top_p_sampling_from_probs",
    rocm=_rocm_sampling("top_p_sampling_from_probs"),
    default=_flashinfer_sampling("top_p_sampling_from_probs"),
)
_top_k_top_p_sampling_from_probs = PlatformDispatch(
    "top_k_top_p_sampling_from_probs",
    rocm=_rocm_sampling("top_k_top_p_sampling_from_probs"),
    default=_flashinfer_sampling("top_k_top_p_sampling_from_probs"),
)
_sampling_from_probs = PlatformDispatch(
    "sampling_from_probs",
    rocm=_rocm_sampling("sampling_from_probs"),
    default=_flashinfer_sampling("sampling_from_probs"),
)
# the renorms filter_top_k_top_p uses past the fused kernel's vocabulary
_top_k_renorm_probs = PlatformDispatch(
    "top_k_renorm_probs", rocm=_rocm_op("top_k_renorm_probs"), default=_flashinfer_sampling("top_k_renorm_probs"),
)
_top_p_renorm_probs = PlatformDispatch(
    "top_p_renorm_probs", rocm=_rocm_op("top_p_renorm_probs"), default=_flashinfer_sampling("top_p_renorm_probs"),
)


class Draw(NamedTuple):
    tokens: torch.Tensor
    probs: torch.Tensor  # the distribution the filters ran on


def _sample_cuda(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    repetition_penalty: float | torch.Tensor,
    seen_token_mask: torch.Tensor | None,
    run_greedy: bool,
    top_k_zero_count: int | None,
    seed: torch.Tensor | None,
    rand_offset: torch.Tensor | None,
    min_p: torch.Tensor | None = None,
    history: HistoryRows | None = None,
    order: FilterOrder | None = None,
    return_probs: bool = False,
    fused_draw: bool = True,
) -> torch.Tensor | Draw:
    """Sample normalized CUDA-device inputs with ``fused_sample`` where it
    covers the step (``_fused_draw``), else FlashInfer's sampler; with
    ``return_probs``, also the distribution the filters ran on."""
    # Pin the Triton prep kernel (writes probs) and the FlashInfer sampler
    # (reads probs) to the same device/stream so the write-before-read is
    # ordered without an explicit sync. Otherwise FlashInfer runs on the
    # worker's current-device stream while probs lives off-device (e.g. BAGEL
    # LLM on rank 1) — a cross-stream race that yields garbage.
    with torch.cuda.device(logits.device):
        penalty = repetition_penalty if seen_token_mask is not None else None
        drawn = _fused_draw(
            logits, temperature, top_k, top_p, seed, rand_offset, penalty, seen_token_mask,
            min_p, history, order, return_probs, fused_draw,
        )
        if drawn is not None:
            return drawn
        # One Triton kernel fuses (optional rep-penalty, and the history's
        # windowed penalty) + (temperature-scaled softmax) + (argmax → one-hot
        # for greedy rows). FlashInfer's sample-from-probs then deterministically
        # picks argmax on one-hot rows, matching greedy semantics.
        probs = fused_temperature_softmax(
            logits, temperature,
            penalty=penalty,
            seen_mask=seen_token_mask,
            include_greedy=run_greedy,
            history=history,
        )
        if min_p is not None:
            probs = apply_min_p(probs, min_p)
        if _needs_explicit_filter(history, order):
            result = _filter_floor_and_draw(probs, top_k, top_p, seed, rand_offset, history, order)
        elif top_k_zero_count == logits.shape[0]:
            # top-k is off for every row
            result = _top_p_sampling_from_probs(
                probs, top_p,
                deterministic=True,
                seed=seed, offset=rand_offset,
            )
        else:
            # top_k 0 is off: FlashInfer reads it as k=0, so a mixed batch's 0 rows drew token 0
            top_k = torch.where(top_k > 0, top_k, logits.shape[1])
            result = _top_k_top_p_sampling_from_probs(
                probs, top_k, top_p,
                deterministic=True,
                seed=seed, offset=rand_offset,
            )
        result = result[0] if isinstance(result, tuple) else result
        return Draw(result, probs) if return_probs else result


def _needs_explicit_filter(history: HistoryRows | None, order: FilterOrder | None) -> bool:
    """Whether the draw needs the filtered distribution in hand: FlashInfer's
    fused sampler has neither HF's order nor a floor applied after filtering."""
    return order is not None or (history is not None and history.stop_ids is not None)


def _filter_floor_and_draw(
    probs: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor | None,
    offset: torch.Tensor | None,
    history: HistoryRows | None,
    order: FilterOrder | None,
) -> torch.Tensor:
    """Filter, apply the min-tokens floor, and draw; graph-safe."""
    probs = filter_top_k_top_p(probs, top_k, top_p, order)
    if history is not None and history.stop_ids is not None:
        probs = apply_min_tokens_floor(probs, history)
    return _sampling_from_probs(probs, deterministic=True, seed=seed, offset=offset)


def _sample_xpu(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    repetition_penalty: float | torch.Tensor,
    seen_token_mask: torch.Tensor | None,
    run_greedy: bool,
    top_k_zero_count: int | None,
    seed: torch.Tensor | None,
    rand_offset: torch.Tensor | None,
    min_p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample a whole batch with vllm-xpu-kernels >= 0.1.15.

    The kernel reads one device-side [seed, offset] pair per row. Explicit
    RNG tensors never round-trip through the CPU, including under XPUGraph.
    """
    import vllm_xpu_kernels._xpu_C  # noqa: F401

    batch_size = logits.shape[0]
    scores = logits.float()
    if seen_token_mask is not None:
        penalty = repetition_penalty[:, None]
        penalized = torch.where(
            scores < 0, scores * penalty, scores / penalty,
        )
        scores = torch.where(seen_token_mask, penalized, scores)

    greedy = temperature == 0
    safe_temperature = torch.where(
        greedy, torch.ones_like(temperature), temperature,
    )
    scores = (scores / safe_temperature[:, None]).contiguous()
    greedy_tokens = scores.argmax(dim=-1) if run_greedy else None
    if min_p is not None:
        # the kernel samples from raw logits, so the filter masks those
        probs = scores.softmax(dim=-1)
        threshold = probs.amax(dim=-1, keepdim=True) * min_p[:, None]
        scores = scores.masked_fill(probs < threshold, float("-inf")).contiguous()

    # Raw callers may omit seed and/or offset. Match CUDA's behavior by filling
    # missing values from the default XPU generator. When offset is omitted,
    # reserve one Philox region per logit and advance the generator state.
    # This fallback runs eagerly; graph callers supply explicit RNG tensors.
    if seed is None or rand_offset is None:
        device_index = logits.device.index
        if device_index is None:
            device_index = torch.xpu.current_device()
        generator = torch.xpu.default_generators[device_index]
        default_seed, default_offset = _xpu_generator_seed_offset(
            generator,
            logits.numel() if rand_offset is None else 0,
        )
        if seed is None:
            seed = torch.full(
                (batch_size,), default_seed, dtype=torch.int64, device=logits.device,
            )
        if rand_offset is None:
            rand_offset = (
                torch.arange(batch_size, dtype=torch.int64, device=logits.device)
                * logits.shape[1]
                + default_offset
            )

    seed_offsets = torch.stack(
        (seed.to(device=logits.device, dtype=torch.int64),
         rand_offset.to(device=logits.device, dtype=torch.int64)),
        dim=1,
    ).contiguous()
    kernel_top_k = None
    if top_k_zero_count != batch_size:
        kernel_top_k = top_k.to(torch.int64)
        if top_k_zero_count != 0:
            kernel_top_k = torch.where(kernel_top_k == 0, logits.shape[1], kernel_top_k)
    sampled = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    torch.ops._xpu_C.topk_topp_sampler(
        sampled, None, scores, kernel_top_k, top_p,
        "raw_logits", seed_offsets, 1.0,
    )
    if greedy_tokens is not None:
        sampled = torch.where(greedy, greedy_tokens, sampled)
    return sampled


def sample_tokens(
    logits: torch.Tensor,
    temperature: float | torch.Tensor = 0.6,
    top_k: int | torch.Tensor = 0,
    top_p: float | torch.Tensor = 1.0,
    repetition_penalty: float | torch.Tensor= 1.0,
    seen_token_mask: torch.Tensor | None = None,
    any_greedy: bool | None = None,
    top_k_zero_count: int | None = None,
    seed: torch.Tensor | None = None,
    rand_offset: torch.Tensor | None = None,
    min_p: float | torch.Tensor | None = None,
    history: HistoryRows | None = None,
    order: FilterOrder | None = None,
    return_probs: bool = False,
    fused_draw: bool = True,
) -> torch.Tensor | Draw:
    """Sample tokens from logits with temperature, top-k, top-p, and repetition penalty.

    Args:
        logits: [batch_size, vocab_size] raw logits from lm_head.
        temperature: Scalar or per-request tensor [batch_size].
            0 = greedy (argmax) for that request. >0 = scaled sampling.
        top_k: Scalar or per-request tensor [batch_size]. 0 = disabled.
        top_p: Scalar or per-request tensor [batch_size]. 1.0 = disabled.
        repetition_penalty: Sign-aware penalty: divides positive logits and
            multiplies negative ones (1.0 = disabled).
        seen_token_mask: [batch_size, vocab_size] bool. None = penalty skipped.
        any_greedy: CPU-side hint. When False, skips the argmax/masked_fill/where
            branch entirely. None = unknown → run the full path.
        top_k_zero_count: CPU-side count of requests with top_k == 0.
            0 skips zero-to-vocabulary normalization; batch_size disables top-k
            filtering for the entire batch. Intermediate counts mean mixed
            rows. None = unknown → use the conservative device path.
        seed: Optional per-request int64 tensor [batch_size].
        rand_offset: Optional per-request int64 tensor [batch_size]. On XPU,
            omit seed/offset to use the default generator eagerly; provide both
            on device to capture sampling in an XPUGraph.
        min_p: Scalar or per-request tensor [batch_size]; None/0 = disabled.
            Applied to the temperature-scaled, penalised distribution before
            top-k/top-p (the HF processor order).
        history: Optional ``HistoryRows`` (CUDA only): the windowed penalty and
            the min-tokens floor.
        order: Optional ``FilterOrder`` (CUDA only): HF's top-p-first order.
        return_probs: (CUDA only) also return the distribution the filters
            ran on, for ``processed_logprobs``.
        fused_draw: (CUDA only) False draws through FlashInfer even where
            ``fused_sample`` covers the step (``_fused_draw``).

    Returns:
        tokens: [batch_size] sampled token IDs.
    """
    batch_size, vocab_size = logits.shape

    # Normalize params to tensors [batch_size] for uniform handling
    temperature = _to_tensor(temperature, batch_size, logits.device)
    top_k = _to_tensor(top_k, batch_size, logits.device, dtype=torch.int32)
    top_p = _to_tensor(top_p, batch_size, logits.device)
    if seen_token_mask is not None:
        repetition_penalty = _to_tensor(repetition_penalty, batch_size, logits.device)
    if min_p is not None:
        min_p = _to_tensor(min_p, batch_size, logits.device)

    # Default to the conservative "unknown → do the work" path.
    run_greedy = True if any_greedy is None else any_greedy

    if logits.device.type == "cuda":
        return _sample_cuda(
            logits,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seen_token_mask,
            run_greedy,
            top_k_zero_count,
            seed,
            rand_offset,
            min_p=min_p,
            history=history,
            order=order,
            return_probs=return_probs,
            fused_draw=fused_draw,
        )
    elif logits.device.type == "xpu":
        if history is not None or order is not None:
            raise ValueError("generation-aware sampling controls are CUDA-only")
        return _sample_xpu(
            logits,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seen_token_mask,
            run_greedy,
            top_k_zero_count,
            seed,
            rand_offset,
            min_p=min_p,
        )
    else:
        raise ValueError(
            f"Sampling is unsupported on device type {logits.device.type!r}; "
            "expected 'cuda' or 'xpu'."
        )


def _to_tensor(
    value: float | int | torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert scalar or tensor to [batch_size] tensor."""
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype).reshape(-1)
    return torch.full((batch_size,), value, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Graph-safe sampler
# ---------------------------------------------------------------------------
#
# Reads top_k / top_p / temperature from preallocated device tensors so the
# call can sit inside a CUDA graph capture region without allocating, syncing,
# or branching on CPU-side values. The full ``Sampler`` class is *not* graph
# capturable (repetition-penalty state, ``@torch.compiler.disable``, the
# device-context switch inside ``sample_tokens``), so the unrolled MTP loop uses
# this narrower path. ``deterministic=True`` disables the CPU-RNG-seeded path that
# FlashInfer would otherwise take.

def sample_accelerator_graphable_gpu(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    offset: torch.Tensor,
    apply_penalty: bool = False,
    rep_penalty: torch.Tensor | None = None,
    seen_tokens: torch.Tensor | None = None,
    min_p: torch.Tensor | None = None,
    history: HistoryRows | None = None,
    order: FilterOrder | None = None,
    return_probs: bool = False,
    fused_draw: bool = True,
) -> torch.Tensor | Draw:
    """Deterministic per-batch top-k/top-p sampling for graph-captured code.

    On CUDA with ``fused_draw``, a vocabulary of at most ``FUSED_SAMPLE_MAX_VOCAB`` without
    ``min_p``, ``history``, ``order`` or ``return_probs`` draws in one
    ``fused_sample`` launch (``_fused_draw``, which the eager ``Sampler``
    path shares): per-row seeds, so batch-invariant.

    Otherwise it routes through the fused Triton prep kernel
    (``fused_temperature_softmax``) so the CUDA-graph path can apply the same
    sign-aware repetition penalty as the regular ``Sampler``, then samples with
    ``flashinfer.sampling.top_k_top_p_sampling_from_probs`` (``deterministic=True``
    — the graph-safe variant that avoids CPU-seeded RNG paths). Greedy rows keep
    ``temperature == 0`` in the device buffer and the prep kernel turns them into
    a one-hot at argmax on-device (``include_greedy=True`` is a constexpr, no CPU
    branch), so ``from_probs`` returns the argmax regardless of the philox draw.
    Encoding greedy as ``(temperature=1.0, top_k=1)`` instead is NOT greedy:
    top-k rejection sampling accepts any token with no strictly-greater
    probability, so exact top-1 ties (common in bf16 logits) are broken by the
    per-request seed and identical greedy requests diverge.

    The autotune sync inside ``fused_temperature_softmax`` only fires the first
    time a kernel key is seen, which happens during eager warmup — by capture
    time the config is cached, so the captured launch is sync-free.

    Args:
        logits: ``[batch_size, vocab_size]`` raw logits from the codebook head.
        temperature: ``[batch_size]`` float tensor.
        top_k: ``[batch_size]`` int32 tensor. Use ``vocab_size`` to disable.
        top_p: ``[batch_size]`` float tensor. Use ``1.0`` to disable.
        apply_penalty: when True, ``rep_penalty`` + ``seen_tokens`` are applied.
        rep_penalty: ``[batch_size]`` float tensor (1.0 = disabled per row).
        seen_tokens: ``[batch_size, vocab_size]`` bool mask of seen tokens.
        min_p: ``[batch_size]`` float tensor (0.0 = disabled per row); None
            leaves the filter out of the captured graph entirely.
        history, order: the generation-aware processors (``HistoryRows``,
            ``FilterOrder``); None leaves each out of the captured graph. The
            caller advances ``history`` with the sampled tokens.
        return_probs: (CUDA only) also return the distribution the filters
            ran on, for ``processed_logprobs``.
        fused_draw: as in ``sample_tokens``.

    Returns:
        ``[batch_size]`` int64 sampled token IDs. FlashInfer's default
        output is int32; we cast to int64 so the caller can index
        ``nn.Embedding`` modules (which require int64 indices) directly.
    """
    if logits.device.type == "xpu":
        if history is not None or order is not None:
            raise ValueError("generation-aware sampling controls are CUDA-only")
        with torch.xpu.device(logits.device):
            return _sample_xpu(
                logits, temperature, top_k, top_p,
                rep_penalty if apply_penalty else 1.0,
                seen_tokens if apply_penalty else None,
                run_greedy=True,
                top_k_zero_count=None,
                seed=seed,
                rand_offset=offset,
                min_p=min_p,
            )
    elif logits.device.type == "cuda":
        with torch.cuda.device(logits.device):
            drawn = _fused_draw(
                logits, temperature, top_k, top_p, seed, offset,
                rep_penalty if apply_penalty else None, seen_tokens if apply_penalty else None,
                min_p, history, order, return_probs, fused_draw,
            )
            if drawn is not None:
                return drawn
            probs = fused_temperature_softmax(
                logits, temperature,
                penalty=rep_penalty if apply_penalty else None,
                seen_mask=seen_tokens if apply_penalty else None,
                include_greedy=True,
                history=history,
            )
            if min_p is not None:
                probs = apply_min_p(probs, min_p)
            if _needs_explicit_filter(history, order):
                samples = _filter_floor_and_draw(probs, top_k, top_p, seed, offset, history, order)
            else:
                # NOTE: this FlashInfer path (not ``fused_sample``'s) is NOT
                # batch-invariant. FlashInfer reads only row 0's seed
                # and offset and folds the row index into philox, so identical (probs,
                # seed, offset) yield different tokens at different batch positions.
                # Sampling is thus reproducible only within a fixed batch layout; under
                # continuous batching (shifting positions) a request's stream is not.
                # Measured in test/sampling_test/flashinfer_batch_test.py (raw FlashInfer).
                samples = _top_k_top_p_sampling_from_probs(
                    probs, torch.where(top_k > 0, top_k, logits.shape[1]), top_p, deterministic=True,
                    seed=seed, offset=offset,
                )
        samples = samples.to(torch.int64)
        return Draw(samples, probs) if return_probs else samples
    else:
        raise ValueError(
            f"Graph-captured sampling is unsupported on {logits.device.type!r}; "
            "expected 'cuda' or 'xpu'."
        )


@dataclass
class AcceleratorGraphableSampler(BaseSampler):
    temperature_buf: torch.Tensor
    top_k_buf: torch.Tensor
    top_p_buf: torch.Tensor
    seed_buf: torch.Tensor
    offset_buf: torch.Tensor
    # Repetition-penalty state for the CUDA-graph path. ``None`` for submodules
    # that don't opt into seen-token tracking (then ``apply_penalty`` is a no-op).
    rep_penalty_buf: torch.Tensor | None = None
    seen_tokens_buf: torch.Tensor | None = None  # [bs, V] bool
    # ``None`` for submodules whose ``SamplerSpec`` leaves ``enable_min_p`` off.
    min_p_buf: torch.Tensor | None = None
    # Views into ``SamplerBuffers``' per-step rows; each ``None`` unless the
    # node's spec enables it.
    history: HistoryRows | None = None
    order: FilterOrder | None = None
    # ``[bs]`` per-step row of the slot's ``last_token`` buffer: the captured
    # sample writes the (TP-agreed) token here, and ``commit`` scatters it to
    # the slot master so the next step can read the token on the device.
    last_token_buf: torch.Tensor | None = None
    # ``[bs]`` per-request ``return_logprobs``, and the per-step row the
    # captured sample writes each row's log-prob to (NaN where it did not
    # ask); both ``None`` unless the node's spec enables log-probs.
    return_logprobs_buf: torch.Tensor | None = None
    logprob_buf: torch.Tensor | None = None
    # ``[bs]`` per-request ``logprobs_mode == "processed"``; ``None`` unless
    # the spec enables processed log-probs.
    processed_logprobs_buf: torch.Tensor | None = None
    tp_group: "CommGroup | None" = None  # noqa: F821
    # In-graph gather/scatter (``MSTAR_SAMPLER_INGRAPH_SCATTER``): the slot
    # masters and this slot's padded index rows, all static, so the captured
    # sample reads its offsets from the masters and writes the advanced
    # offsets and the sampled tokens back without a launch after the replay.
    # The scatter row is the gather row with the step's dropped rows
    # (``SamplerStep.kept_rids``) sent to the trash row, as padding rows are.
    offset_master: torch.Tensor | None = None
    last_token_master: torch.Tensor | None = None
    slot_idx_view: torch.Tensor | None = None
    scatter_idx_view: torch.Tensor | None = None
    ingraph_scatter: bool = False
    # Whether the node draws through ``fused_sample`` where it covers the step
    # (``SamplerResource.fused_draw``), as its eager sampler does.
    fused_draw: bool = True

    # Set during graph capture, and used by the cuda graph runner to determine
    # whether requests' seen token buffers should be synced post-replay
    applied_penalty_in_graph: bool = False

    def fused_draw_args(self, apply_filters: bool) -> FusedDrawArgs | None:
        """What `sample` hands `fused_sample`, or None when `sample` does more than that one draw. The copy to
        ``last_token_buf`` is left out: the resource decides whether anything reads it."""
        if (
            self.offset_buf.device.type != "cuda" or self.min_p_buf is not None or self.history is not None
            or self.order is not None or self.ingraph_scatter or self.logprob_buf is not None
            or (self.tp_group is not None and self.tp_group.world_size > 1)
        ):
            return None
        top_k, top_p = self.top_k_buf, self.top_p_buf
        if not apply_filters:
            top_k, top_p = torch.zeros_like(top_k), torch.ones_like(top_p)
        return FusedDrawArgs(self.temperature_buf, top_k, top_p, self.seed_buf, self.offset_buf)

    def advance_offsets(self, draws: int) -> None:
        self.offset_buf.add_(draws)  # a fused draw runs on CUDA, where a draw takes one offset

    def gather_in_graph(self) -> None:
        """Offsets of this step's rows off the master, inside the graph."""
        torch.index_select(
            self.offset_master, 0, self.slot_idx_view, out=self.offset_buf,
        )

    def scatter_in_graph(self, codes: torch.Tensor) -> None:
        """Advanced offsets and sampled tokens back to the masters, inside the
        graph: every row, padding and dropped rows into the trash row."""
        self.offset_master.index_copy_(0, self.scatter_idx_view, self.offset_buf)
        self.last_token_master.index_copy_(
            0, self.scatter_idx_view, codes.to(self.last_token_master.dtype),
        )

    @torch.compiler.disable
    def sample(
        self, request_ids: list[str], logits: torch.Tensor,
        apply_penalty: bool = False,
        apply_filters: bool = True,
        greedy: bool = False,
    ):
        """``greedy``: every row samples greedily (``samples_greedy``), so the
        draw is each row's argmax. The offsets, history and masters move as
        on a full step; the seen-token rows don't, as no row of the step
        reads its mask."""
        if greedy:
            return self._sample_greedy(logits)
        top_k, top_p = self.top_k_buf, self.top_p_buf
        if not apply_filters:
            # top-k 0 is "off"; captured, these are constant fills
            top_k, top_p = torch.zeros_like(top_k), torch.ones_like(top_p)
        if self.ingraph_scatter:
            self.gather_in_graph()
        processed = self.processed_logprobs_buf is not None
        codes = sample_accelerator_graphable_gpu(
            logits, self.temperature_buf,
            top_k, top_p,
            self.seed_buf, self.offset_buf,
            apply_penalty=apply_penalty,
            rep_penalty=self.rep_penalty_buf,
            seen_tokens=self.seen_tokens_buf,
            min_p=self.min_p_buf,
            history=self.history,
            order=self.order,
            return_probs=processed,
            fused_draw=self.fused_draw,
        )
        codes, probs = codes if processed else (codes, None)
        self.offset_buf.add_(_rng_offset_stride(logits.device.type, logits.shape[-1]))
        codes = self._broadcast_tokens(codes)
        if self.logprob_buf is not None:
            # before the history moves on: the min-tokens floor reads its count
            chosen = token_logprobs(logits, codes, self.temperature_buf)
            if processed:
                chosen = torch.where(
                    self.processed_logprobs_buf,
                    processed_logprobs(probs, codes, top_k, top_p, self.history, self.order), chosen,
                )
            self.logprob_buf.copy_(torch.where(self.return_logprobs_buf, chosen, torch.nan))
        if self.history is not None:
            # the TP-agreed token, so every rank's history stays the same
            advance_history(self.history, codes)
        if self.last_token_buf is not None:
            self.last_token_buf.copy_(codes)
        if self.ingraph_scatter:
            self.scatter_in_graph(codes)
        if apply_penalty and self.seen_tokens_buf is not None:
            self.applied_penalty_in_graph = True
            # Record the (broadcast, TP-agreed) token in the seen-token buffer so
            # the next step penalises it. ``scatter_`` with a scalar value is
            # CUDA-graph capturable; advanced-index assignment
            # (``buf[rows, codes] = True``) is not — it trips "operation not
            # permitted when stream is capturing".
            self.seen_tokens_buf.scatter_(1, codes.unsqueeze(1), True)
        return codes

    def _sample_greedy(self, logits: torch.Tensor) -> torch.Tensor:
        if self.ingraph_scatter:
            self.gather_in_graph()
        codes = self._broadcast_tokens(greedy_tokens(logits))
        self.offset_buf.add_(_rng_offset_stride(logits.device.type, logits.shape[-1]))
        if self.logprob_buf is not None:
            # no row of a greedy step asked for one
            self.logprob_buf.fill_(torch.nan)
        if self.history is not None:
            advance_history(self.history, codes)
        if self.last_token_buf is not None:
            self.last_token_buf.copy_(codes)
        if self.ingraph_scatter:
            self.scatter_in_graph(codes)
        return codes

    @torch.compiler.disable
    def sync_seen_token_masks(
        self, seen_masks: "Iterable[SeenTokenMask]",
        keep: list[bool] | None = None,
    ) -> None:
        """Copy the in-graph seen-token rows back into canonical ``SeenTokenMask``s.

        Called eagerly after graph replay (the captured ``sample`` scattered the
        newly sampled token into ``seen_tokens_buf``). ``seen_masks`` are in
        request order; padding rows beyond ``len(seen_masks)`` are ignored, and
        not-yet-sized masks (``_seen_token_mask is None``) are skipped, as are
        rows ``keep`` marks False.
        """
        if self.seen_tokens_buf is None:
            return
        # One multi-tensor-apply instead of bs separate copy_ launches. The
        # masks are separately-owned tensors, so a single index_copy_ would
        # need them to be views into one buffer; _foreach_copy_ fuses the
        # launches without changing that ownership.
        dsts = []
        srcs = []
        for i, m in enumerate(seen_masks):
            mask = m._seen_token_mask
            if mask is not None and (keep is None or keep[i]):
                dsts.append(mask)
                srcs.append(self.seen_tokens_buf[i])
        if dsts:
            torch._foreach_copy_(dsts, srcs)


@dataclass
class Buffer:
    """Three-tier storage for one per-request scalar sampling parameter.

    - ``buf``     ``[max_bs]``   per-step tensor, sliced to ``padded_bs`` and read
      by ``CudaGraphableSampler`` (its address must stay stable across replays).
    - ``master``  ``[capacity]`` slot-indexed cache, one row per active request.
    """
    # ``[cg_slots, max_bs]``: one per-step row per double-buffer slot, so a
    # pre-plan gathering into one slot doesn't clobber the replay reading another
    buf: torch.Tensor
    master: torch.Tensor
    default: float
    dtype: torch.dtype
    _slot_views: dict = field(default_factory=dict)

    @classmethod
    def allocate(
        cls, max_bs: int, capacity: int, device: torch.device,
        dtype: torch.dtype, default: float, cg_slots: int = 1,
    ) -> "Buffer":
        return cls(
            buf=torch.full((cg_slots, max_bs), default, dtype=dtype, device=device),
            master=torch.full((capacity,), default, dtype=dtype, device=device),
            default=default,
            dtype=dtype,
        )

    def write_master_row(self, slot: int, value) -> None:
        # Staging through a shared pinned row +
        # non_blocking H2D raced: the copy runs behind step N-1's kernels, so a
        # second rid registered in the same step overwrote the row first.
        self.master[slot:slot + 1].fill_(value)

    def grow_master(self, new_capacity: int) -> None:
        new = torch.full(
            (new_capacity,), self.default, dtype=self.dtype, device=self.master.device,
        )
        new[: self.master.shape[0]].copy_(self.master)
        self.master = new

    def slot_view(self, cg_slot: int, bs: int) -> torch.Tensor:
        """This slot's per-step row (clamped: a single-buffered buffer — the
        RNG offset, gathered inline and used serialized — ignores ``cg_slot``).

        Memoized per (slot, rows): ``buf`` is never reallocated, and the view
        is taken on the gpu thread every step, where each tensor call is a
        GIL release the main thread's postprocess can win."""
        key = (cg_slot, bs)
        view = self._slot_views.get(key)
        if view is None:
            view = self._slot_views[key] = self.buf[
                cg_slot if self.buf.shape[0] > 1 else 0, :bs
            ]
        return view

    def gather(self, idx_view: torch.Tensor, padded_bs: int, cg_slot: int) -> None:
        torch.index_select(self.master, 0, idx_view, out=self.slot_view(cg_slot, padded_bs))

    def scatter(
        self, idx_view: torch.Tensor, real_bs: int, cg_slot: int,
        keep: torch.Tensor | None = None,
    ) -> None:
        """Persist the per-step rows back to their slots (GPU-only, no CPU).

        Inverse of ``gather`` — for buffers whose per-step value is advanced in
        graph (the RNG offset). REAL rows only: padding rows all map to the trash
        row, so writing them back is wasted work. ``keep`` ([real_bs] bool, on
        device) leaves the False rows' masters as they were.
        """
        rows = self.slot_view(cg_slot, real_bs)
        if keep is not None:
            rows = torch.where(keep.view(-1, *([1] * (rows.dim() - 1))), rows, self.master[idx_view])
        self.master.index_copy_(0, idx_view, rows)


@dataclass
class RowBuffer:
    """``Buffer`` for a per-request row of ``width`` values (a declared
    ``LoopbackState``): ``buf`` ``[cg_slots, max_bs, width]`` is the per-step
    row a captured forward writes, ``master`` ``[capacity, width]`` the slot
    cache commit scatters it to and the next step gathers from, and ``read``
    ``[cg_slots, max_bs, width]`` the rows staged off the master for a captured
    forward to read (`SamplerBuffers.stage_loopback`)."""
    buf: torch.Tensor
    master: torch.Tensor
    default: torch.Tensor  # [width], on the device
    read: torch.Tensor | None = None
    _slot_views: dict = field(default_factory=dict)
    _read_views: dict = field(default_factory=dict)

    @classmethod
    def allocate(
        cls, max_bs: int, capacity: int, device: torch.device,
        dtype: torch.dtype, default: tuple, cg_slots: int = 1,
    ) -> "RowBuffer":
        row = torch.tensor(default, dtype=dtype, device=device)
        return cls(
            buf=row.repeat(cg_slots, max_bs, 1),
            master=row.repeat(capacity, 1),
            default=row,
            read=row.repeat(cg_slots, max_bs, 1),
        )

    def grow_master(self, new_capacity: int) -> None:
        new = self.default.repeat(new_capacity, 1)
        new[: self.master.shape[0]].copy_(self.master)
        self.master = new

    def reset_row(self, slot: int) -> None:
        self.master[slot].copy_(self.default)

    def slot_view(self, cg_slot: int, bs: int) -> torch.Tensor:
        """This slot's per-step rows, memoized (see ``Buffer.slot_view``)."""
        key = (cg_slot, bs)
        view = self._slot_views.get(key)
        if view is None:
            view = self._slot_views[key] = self.buf[cg_slot, :bs]
        return view

    def read_view(self, cg_slot: int, bs: int) -> torch.Tensor:
        """This slot's staged rows, memoized: a fixed address a captured forward reads."""
        key = (cg_slot, bs)
        view = self._read_views.get(key)
        if view is None:
            view = self._read_views[key] = self.read[cg_slot, :bs]
        return view

    def scatter(
        self, idx_view: torch.Tensor, real_bs: int, cg_slot: int,
        keep: torch.Tensor | None = None,
    ) -> None:
        """The per-step rows to their slots, real rows only; ``keep`` as in
        ``Buffer.scatter``."""
        rows = self.slot_view(cg_slot, real_bs)
        if keep is not None:
            rows = torch.where(keep.view(-1, 1), rows, self.master[idx_view])
        self.master.index_copy_(0, idx_view, rows)


@dataclass
class HostBuffer:
    """Storage for one per-request scalar sampling parameter that only changes
    on a config update (temperature, top-k, top-p, seed, penalty).

    - ``buf``    ``[cg_slots, max_bs]`` per-step device tensor the graph reads
      (its address must stay stable across replays).
    - ``master`` ``[capacity]`` slot-indexed HOST array, one row per request.

    The master is on the host because the gather runs in the pre-plan beside a
    live graph, so it must be one H2D copy with no device ops (``mstar.utils.h2d``).
    A sampler's buffers share that copy: ``ScalarRows`` packs their ``buf`` rows.
    """
    buf: torch.Tensor
    master: np.ndarray
    default: float
    dtype: torch.dtype

    @classmethod
    def allocate(
        cls, max_bs: int, capacity: int, device: torch.device,
        dtype: torch.dtype, default: float, cg_slots: int = 1,
    ) -> "HostBuffer":
        np_dtype = torch.empty((), dtype=dtype).numpy().dtype
        return cls(
            buf=torch.full((cg_slots, max_bs), default, dtype=dtype, device=device),
            master=np.full(capacity, default, dtype=np_dtype),
            default=default,
            dtype=dtype,
        )

    def write_master_row(self, slot: int, value) -> None:
        self.master[slot] = value

    def grow_master(self, new_capacity: int) -> None:
        new = np.full(new_capacity, self.default, dtype=self.master.dtype)
        new[: self.master.shape[0]] = self.master
        self.master = new

    def slot_view(self, cg_slot: int, bs: int) -> torch.Tensor:
        """This slot's per-step row."""
        return self.buf[cg_slot if self.buf.shape[0] > 1 else 0, :bs]


class ScalarRows:
    """The per-step rows of a sampler's ``HostBuffer``s in one device byte row
    per cg slot, each buffer's ``buf`` a typed view into it, so a gather stages
    them all in one H2D copy and skips it when the slot already holds the
    bytes (a copy per buffer cost more than the gathers themselves)."""

    def __init__(self, buffers: list[HostBuffer], max_bs: int, device: torch.device):
        self.buffers = buffers
        cg_slots = buffers[0].buf.shape[0]
        # 8-byte aligned regions, so every typed view divides its row stride
        self.regions: list[tuple[int, int]] = []
        size = 0
        for buf in buffers:
            nbytes = max_bs * buf.master.itemsize
            self.regions.append((size, nbytes))
            size += -(-nbytes // 8) * 8
        self.rows = torch.empty(cg_slots, size, dtype=torch.uint8, device=device)
        for buf, (start, nbytes) in zip(buffers, self.regions, strict=True):
            view = self.rows[:, start:start + nbytes].view(buf.dtype)
            view.copy_(buf.buf)
            buf.buf = view
        # per slot: a pre-plan may gather one slot while the gpu thread gathers the other
        self._host = [np.zeros(size, np.uint8) for _ in range(cg_slots)]
        self._mirrors = [H2DMirror() for _ in range(cg_slots)]
        # room for several rows a segment, so most gathers leave none (each
        # segment left costs an event record)
        self._stager = PinnedStager(torch.uint8, numel=8 * size)

    def gather(self, rows: np.ndarray, padded_bs: int, cg_slot: int) -> None:
        """Rows ``rows`` of every buffer's master into ``cg_slot``'s row. The
        bytes past ``padded_bs`` in each region are whatever the slot held: a
        step reads only its first ``padded_bs``."""
        slot = cg_slot if self.rows.shape[0] > 1 else 0
        host = self._host[slot]
        for buf, (start, _) in zip(self.buffers, self.regions, strict=True):
            master = buf.master
            np.take(master, rows, out=host[start:start + padded_bs * master.itemsize].view(master.dtype))
        self._stager.copy_(self.rows[slot], host, mirror=self._mirrors[slot])


@dataclass
class MaskBuffer:
    """Three-tier storage for the per-request seen-token mask ``[*, V]`` (bool).

    Mirrors ``Buffer`` but 2-D and sourced from on-device ``SeenTokenMask``
    tensors, so the master-row write is a GPU->GPU copy.
    """
    buf: torch.Tensor       # [cg_slots, max_bs, V] bool
    master: torch.Tensor    # [capacity, V] bool
    vocab_size: int

    @classmethod
    def allocate(
        cls, max_bs: int, capacity: int, vocab_size: int, device: torch.device,
        cg_slots: int = 1,
    ) -> "MaskBuffer":
        return cls(
            buf=torch.zeros(cg_slots, max_bs, vocab_size, dtype=torch.bool, device=device),
            master=torch.zeros(capacity, vocab_size, dtype=torch.bool, device=device),
            vocab_size=vocab_size,
        )

    def write_master_row(self, slot: int, mask: torch.Tensor) -> None:
        # ``mask`` is the [V] bool tensor owned by a SeenTokenMask (on device).
        self.master[slot].copy_(mask)

    def clear_master_row(self, slot: int) -> None:
        self.master[slot].zero_()

    def grow_master(self, new_capacity: int) -> None:
        new = torch.zeros(
            new_capacity, self.vocab_size, dtype=torch.bool, device=self.master.device,
        )
        new[: self.master.shape[0]].copy_(self.master)
        self.master = new

    def slot_view(self, cg_slot: int, bs: int) -> torch.Tensor:
        """This slot's per-step rows (clamped: single-buffered — the seen-token
        mask, gathered inline and used serialized — ignores ``cg_slot``)."""
        return self.buf[cg_slot if self.buf.shape[0] > 1 else 0, :bs]

    def gather(self, idx_view: torch.Tensor, padded_bs: int, cg_slot: int) -> None:
        torch.index_select(self.master, 0, idx_view, out=self.slot_view(cg_slot, padded_bs))


@dataclass
class SamplerBuffers:
    """Pre-allocated static buffers for graph-safe sampling.

    Each per-request scalar parameter (temperature, top_k, top_p, seed,
    repetition_penalty) is a ``Buffer`` owning a per-step slice and a slot-indexed
    master cache. The RNG ``offset`` is also a ``Buffer``
    but round-trips on the GPU with no CPU middleman: gathered from its slot
    master before sampling, advanced in graph (``offset_buf += 1`` per sample),
    then scattered back to the master after replay — so a request's RNG stream
    follows its slot (batch-position invariant) and reproduces under a fixed
    seed. The optional ``seen_tokens`` ``MaskBuffer`` (allocated only when
    ``vocab_size`` is given) carries the per-request repetition-penalty mask.

    ``gather_static`` / ``gather_dynamic`` build a pinned slot-index tensor, async-copy it
    to GPU, and ``index_select``s each master into the per-step buffers — one
    cheap gather per buffer instead of the old per-element item-assignments.
    """
    max_batch_size: int
    temperature: HostBuffer
    top_k: HostBuffer
    top_p: HostBuffer
    seed: HostBuffer
    rep_penalty: HostBuffer
    # Per-request RNG offset: gathered by slot, advanced in graph, scattered
    # back after replay (all on GPU). Not a config value, so it's kept out of
    # ``_scalar_buffers`` (never written from a SamplingConfig) and reset to 0
    # on register instead. Eager steps draw at it and advance it too
    # (``eager_offsets``): it is the request's only counter.
    offset: Buffer
    # Per-request last sampled token, by slot: the captured sample writes the
    # per-step row (double-buffered, one row per cg slot), ``scatter_last_token``
    # persists it to the master after the replay, and a decode step reads its
    # input ids straight off the master (``gather_last_tokens``) instead of a
    # per-request tensor routed through the graph. An eager step writes the
    # master by request (``write_last_tokens``). Never gathered into the
    # per-step row: only the sample writes it.
    last_token: Buffer

    # TP communicator for the submodule that owns these buffers. Passed
    # through ``slice_for_bs`` into every per-step ``CudaGraphableSampler``
    # so its ``_broadcast_tokens`` aligns the sampled token across ranks.
    # Without this, ``sample`` would build a
    # sampler with ``tp_group=None``, the broadcast would silently no-op,
    # and TP ranks would drift apart on the first tied-logit sample —
    # garbled audio for Talker, premature EOS for Thinker. Defaults to
    # ``None`` for non-TP submodules (trivial broadcast is a cheap no-op).
    tp_group: "CommGroup | None" = None  # noqa: F821
    # Per-request seen-token mask buffer for the repetition penalty. Present
    # only for submodules that opt in by declaring a vocab size (e.g. the
    # Qwen3-Omni Talker). ``None`` => the CUDA-graph path applies no penalty.
    seen_tokens: "MaskBuffer | None" = None
    # Per-request min-p; allocated only for submodules whose spec enables it,
    # so every other node's captured sampler is unchanged.
    min_p: "HostBuffer | None" = None
    # The node's declared loop-back states (``SamplerSpec.loopback_state``),
    # kept by slot like ``last_token``: written per step by the forward,
    # scattered by commit, gathered by the next step.
    loopback: dict[str, RowBuffer] = field(default_factory=dict)
    # Generation-aware processors, each allocated only when the spec enables
    # it. The per-request settings are static rows like the ones above; the
    # per-step state (count, recent tokens) is the resource's
    # ``GenerationHistory``, gathered inline like the RNG offset.
    history: "GenerationHistory | None" = None
    window: "HostBuffer | None" = None
    window_penalty: "HostBuffer | None" = None
    min_tokens: "HostBuffer | None" = None
    stop_ids: torch.Tensor | None = None
    top_p_first: "HostBuffer | None" = None
    top_p_min_keep: "HostBuffer | None" = None
    # Per-request ``return_logprobs`` and the ``[cg_slots, max_bs]`` per-step
    # log-prob rows the captured sample writes; only when the spec enables them.
    return_logprobs: "HostBuffer | None" = None
    logprob: torch.Tensor | None = None
    # Per-request ``logprobs_mode == "processed"``; only when the spec enables it.
    processed_logprobs: "HostBuffer | None" = None
    # Request rows in the masters, trash row excluded; doubles when registrations outgrow it.
    _master_capacity: int = field(default=0, repr=False)
    # Request rows of the device masters; lags ``_master_capacity`` until the gpu thread grows them.
    _device_capacity: int = field(default=0, repr=False)
    ingraph_scatter: bool = False
    fused_draw: bool = True  # the samplers' ``fused_draw``
    # With ``ingraph_scatter``: request rows of the offset and last-token masters, which
    # the captured graphs index and so never grow; the other masters grow up to it.
    _ingraph_capacity: int = field(default=0, repr=False)
    # Master row 0, never given to a request, so its config stays SamplingConfig().
    # Padding rows, unregistered rids and capture rows read it; in graph they write it.
    _trash_slot: ClassVar[int] = 0
    # Number of double-buffer slots (per-step buffers carry this leading dim).
    cg_slots: int = 1
    # Per-step slot-index staging, per cg slot. ``_slot_idx_cpu`` is pinned so
    # the H2D copy can be issued non-blocking; ``_slot_idx_gpu`` is the
    # device-side index tensor that ``index_select`` reads from. A step of
    # ``padded_bs`` rows uses ``[:padded_bs]`` as its gather index and, with
    # ``ingraph_scatter``, ``[padded_bs:2 * padded_bs]`` as its scatter index,
    # so one copy uploads both.
    _slot_idx_cpu: torch.Tensor = field(default=None, repr=False)
    _slot_idx_gpu: torch.Tensor = field(default=None, repr=False)
    # Zero-copy numpy view of ``_slot_idx_cpu``, so staging is one slice write
    # rather than a tensor __setitem__ per row. Built lazily; the tensor is
    # allocated once and never rebound, so the view stays valid.
    _slot_idx_np: Any = field(default=None, repr=False)
    # Real (unpadded) batch size of the last gather per cg slot — the
    # scatter-back writes only these rows (padding rows all map to slot 0).
    _last_real_bs: list[int] = field(default_factory=list, repr=False)
    # memoized per (slot, real rows): see ``_scatter_idx``
    _scatter_idx_views: dict = field(default_factory=dict, repr=False)
    # (cg slot, padded_bs) -> (device dst, pinned src, gather view) of ``_upload_slot_idx``
    _upload_views: dict = field(default_factory=dict, repr=False)
    # cg slot -> the (rids, padded_bs) its pinned index row currently holds, so
    # gather_dynamic can re-issue the H2D without redoing the O(bs) CPU fill
    _staged_rids: dict[int, tuple[tuple[str, ...], int]] = field(
        default_factory=dict, repr=False
    )
    # Slot bookkeeping (CPU-only).
    _rid_to_slot: dict[str, int] = field(default_factory=dict, repr=False)
    _free_slots: list[int] = field(default_factory=list, repr=False)
    # Slots awaiting init, consumed by the next gather so the rows are written
    # on the gathering thread rather than racing it from the main one.
    _pending_init: set[int] = field(default_factory=set, repr=False)
    # Slots whose RNG offset must be zeroed before it is next read: a device
    # write, so registration queues it (before any draw, so a drain never zeroes
    # an offset already drawn at) and the first reader on the GPU thread
    # (``gather_dynamic`` or ``eager_offsets``) drains it.
    _pending_offset_reset: set[int] = field(default_factory=set, repr=False)
    _offset_reset_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Slots whose loop-back state rows go back to their defaults before they
    # are next read or written (a registration; reset on the gpu thread, under
    # the offset lock).
    _pending_loopback_reset: set[int] = field(default_factory=set, repr=False)
    # Host master-row writes vs their regrow; a plan-thread write between copy and swap was lost.
    _host_master_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Last-known config per rid — change-detect for ``update_request_config``
    # so steady-state per-step calls do zero GPU work (for the scalar rows).
    _cached_config: dict[str, SamplingConfig] = field(default_factory=dict, repr=False)
    # Bumped on every scalar master-row write, so ``gather_static`` can tell
    # a config change apart from a batch it already gathered.
    _config_version: int = field(default=0, repr=False)
    # cg slot -> (rids, padded_bs, _config_version) of the last
    # ``gather_static``, so a steady batch can skip it.
    _static_key: dict[int, tuple[tuple[str, ...], int, int]] = field(
        default_factory=dict, repr=False
    )
    # (padded_bs, cg slot) -> the sampler over that slot's views; see sampler_for
    _samplers: dict = field(default_factory=dict, repr=False)
    # (bucket, cg slot) -> a resident capture's sampler; see resident_sampler_for
    _resident_samplers: dict = field(default_factory=dict, repr=False)
    # the scalar buffers' per-step rows, staged together; set by ``allocate``
    _scalar_rows: ScalarRows | None = field(default=None, repr=False)
    # the scalars the spec enables, each a ``HostBuffer`` field by its name
    scalar_fields: tuple[ScalarField, ...] = ()
    # The node's resident rows, when its planner binds this sampler: a
    # request's scalars as cells by resident slot (`sampler/resident.py`).
    cells: "SamplerCells | None" = field(default=None, repr=False)

    @property
    def tracks_seen_tokens(self) -> bool:
        return self.seen_tokens is not None

    def _scalar_buffers(self) -> list[HostBuffer]:
        return [getattr(self, f.name) for f in self.scalar_fields]

    @classmethod
    def allocate(
        cls,
        max_batch_size: int,
        device: torch.device,
        tp_group: "CommGroup | None" = None,  # noqa: F821
        vocab_size: int | None = None,
        cg_slots: int = 1,
        enable_min_p: bool = False,
        history: GenerationHistory | None = None,
        stop_ids: torch.Tensor | None = None,
        enable_top_p_first: bool = False,
        ingraph_scatter: bool = False,
        slots: int | None = None,
        loopback_state: "Mapping[str, LoopbackState] | None" = None,
        enable_logprobs: bool = False,
        enable_processed_logprobs: bool = False,
        fused_draw: bool = True,
    ) -> "SamplerBuffers":
        """Allocate sampling buffers for ``max_batch_size``.

        The masters hold the trash row (row 0, ``_trash_slot``) plus one row per
        request, ``max_batch_size`` to start with, doubling as registrations
        outgrow them. With ``ingraph_scatter`` the offset, last-token and
        loop-back state masters hold ``slots`` request rows (the knob's 4096 by
        default), allocated once: the captured graphs keep their addresses, so
        those never grow, and the others grow up to them. A registration past them raises, so the
        caller takes rows only while ``free_rows`` says one is left.

        ``vocab_size`` (when not None) enables the seen-token mask buffer for the
        repetition penalty. ``history`` (with ``stop_ids`` and
        ``enable_top_p_first``) enables the generation-aware processors; its
        per-step buffers are sized here too. The master rows default to a
        ``SamplingConfig()`` row (temp=1, top_k=0, top_p=1, rep_penalty=1),
        which the trash row keeps for good. ``cg_slots`` double-buffers the
        per-step tensors so the sampler can pre-plan.
        """
        pinned = DeviceCapability.of(device).pin_memory
        cap = max_batch_size
        ingraph_cap = 0
        if ingraph_scatter:
            ingraph_cap = max(max_batch_size, slots if slots is not None else sampler_slots())
        # row 0 is the trash row; requests take rows 1..cap
        rows = cap + 1
        graph_rows = max(cap, ingraph_cap) + 1
        # the in-graph scatter's index follows the gather index (see ``_slot_idx_cpu``)
        idx_cols = 2 * max_batch_size if ingraph_scatter else max_batch_size

        def mk(dtype: torch.dtype, default: float) -> HostBuffer:
            return HostBuffer.allocate(
                max_batch_size, rows, device, dtype, default, cg_slots
            )

        # seen token mask is not double-buffered, as it depends on the GPU
        # value of the previous step. Same goes for offset
        seen_tokens = (
            MaskBuffer.allocate(max_batch_size, rows, vocab_size, device, cg_slots=1)
            if vocab_size is not None else None
        )
        if history is not None:
            history.allocate_step_buffers(max_batch_size)
        fields = cls.fields_for(
            enable_min_p=enable_min_p, history=history, stop_ids=stop_ids,
            enable_top_p_first=enable_top_p_first, enable_logprobs=enable_logprobs,
            enable_processed_logprobs=enable_processed_logprobs,
        )
        buffers = cls(
            max_batch_size=max_batch_size,
            **{f.name: mk(f.dtype, f.default) for f in fields},
            scalar_fields=fields,
            offset=Buffer.allocate(max_batch_size, graph_rows, device, torch.long, 0, 1),
            last_token=Buffer.allocate(max_batch_size, graph_rows, device, torch.long, 0, cg_slots),
            tp_group=tp_group,
            seen_tokens=seen_tokens,
            # with the in-graph scatter they are allocated once at its rows, like offset and
            # last_token; a captured read of a bound state goes through the staged rows
            # (`stage_loopback`), not these masters
            loopback={
                name: RowBuffer.allocate(
                    max_batch_size, graph_rows if ingraph_scatter else rows, device, state.dtype, state.default,
                    cg_slots,
                )
                for name, state in (loopback_state or {}).items()
            },
            history=history,
            stop_ids=stop_ids,
            logprob=torch.zeros(cg_slots, max_batch_size, device=device) if enable_logprobs else None,
            _master_capacity=cap,
            _device_capacity=cap,
            ingraph_scatter=ingraph_scatter,
            fused_draw=fused_draw,
            _ingraph_capacity=ingraph_cap,
            cg_slots=cg_slots,
            _slot_idx_cpu=torch.zeros(cg_slots, idx_cols, dtype=torch.long, pin_memory=pinned),
            _slot_idx_gpu=torch.zeros(cg_slots, idx_cols, dtype=torch.long, device=device),
            _last_real_bs=[0] * cg_slots,
            _free_slots=list(range(1, cap + 1)),
        )
        buffers._scalar_rows = ScalarRows(buffers._scalar_buffers(), max_batch_size, device)
        return buffers

    @staticmethod
    def fields_for(
        enable_min_p: bool = False,
        history: GenerationHistory | None = None,
        stop_ids: torch.Tensor | None = None,
        enable_top_p_first: bool = False,
        enable_logprobs: bool = False,
        enable_processed_logprobs: bool = False,
    ) -> tuple[ScalarField, ...]:
        """The scalars ``allocate`` gives these options a buffer each."""
        return scalar_fields(
            enable_min_p=enable_min_p, windowed=history is not None and history.window > 0,
            min_tokens=stop_ids is not None, enable_top_p_first=enable_top_p_first,
            enable_logprobs=enable_logprobs, enable_processed_logprobs=enable_processed_logprobs,
        )

    def slice_for_bs(
        self, bs: int, cg_slot: int = 0,
        scalars: Mapping[str, torch.Tensor] | None = None, index: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Return bs-sized views into one slot's buffers (zero-copy slices) plus
        the owning submodule's ``tp_group`` so the constructed sampler
        broadcasts across TP ranks. A resident capture passes its own
        per-step ``scalars`` (by field name), which its graph fills, and
        ``index`` row (gather half, then scatter half), which its stage uploads."""
        def scalar(name: str) -> torch.Tensor | None:
            if scalars is not None:
                return scalars[name][:bs] if name in scalars else None
            buf = getattr(self, name)
            return buf.slot_view(cg_slot, bs) if buf is not None else None

        if index is None:
            index = self._slot_idx_gpu[cg_slot]
        # slot_view clamps single-buffered buffers (offset, seen mask) to slot 0
        return {
            "temperature_buf": scalar("temperature"),
            "top_k_buf": scalar("top_k"),
            "top_p_buf": scalar("top_p"),
            "seed_buf": scalar("seed"),
            "offset_buf": self.offset.slot_view(cg_slot, bs),
            "rep_penalty_buf": scalar("rep_penalty"),
            "seen_tokens_buf": self.seen_tokens.slot_view(cg_slot, bs) if self.seen_tokens is not None else None,
            "min_p_buf": scalar("min_p"),
            "history": self._history_rows(bs, scalar) if self.history is not None else None,
            "order": (
                FilterOrder(scalar("top_p_first"), scalar("top_p_min_keep"))
                if self.top_p_first is not None else None
            ),
            "last_token_buf": self.last_token.slot_view(cg_slot, bs),
            "return_logprobs_buf": scalar("return_logprobs"),
            "logprob_buf": self.logprob[cg_slot, :bs] if self.logprob is not None else None,
            "processed_logprobs_buf": scalar("processed_logprobs"),
            "tp_group": self.tp_group,
            "offset_master": self.offset.master,
            "last_token_master": self.last_token.master,
            "slot_idx_view": index[:bs],
            "scatter_idx_view": index[bs:2 * bs] if self.ingraph_scatter else None,
            "ingraph_scatter": self.ingraph_scatter,
            "fused_draw": self.fused_draw,
        }

    def _history_rows(self, bs: int, scalar) -> HistoryRows:
        return HistoryRows(
            count=self.history.step_count[:bs],
            tokens=self.history.step_tokens[:bs] if self.window is not None else None,
            window=scalar("window"),
            window_penalty=scalar("window_penalty"),
            min_tokens=scalar("min_tokens"),
            stop_ids=self.stop_ids,
        )

    # ------------------------------------------------------------------
    # Master-cache lifecycle: register / unregister / update per request
    # ------------------------------------------------------------------

    def _write_master_row(self, slot: int, cfg: SamplingConfig) -> None:
        """Push one config row into each scalar master buffer.

        Host writes only; only runs on register or actual config change
        (change-detection lives in ``update_request_config``). The seen-token
        mask is NOT written here (it changes every step — see
        ``update_request_config``).
        """
        values = scalar_values(cfg, windowed=self.window is not None)
        with self._host_master_lock:
            for f in self.scalar_fields:
                getattr(self, f.name).write_master_row(slot, values[f.name])
        self._config_version += 1

    def _grow_master(self, new_capacity: int) -> None:
        """Double-and-copy the master buffers up to at least ``new_capacity``.

        Triggered when concurrently-registered requests exceed the current
        master capacity. Per-step buffers (sized to the cuda-graph max_bs) are
        NOT resized — the gather only reads ``padded_bs`` rows from master.

        Host rows only, under the lock ``_write_master_row`` takes, so a plan-thread
        ``_init_slot`` cannot land in the old array; device masters grow on the gpu thread.
        """
        if self.ingraph_scatter:
            # admission (`SamplerResource.reserve`) registers a request only while a row is free
            if self._master_capacity >= self._ingraph_capacity:
                raise RuntimeError(
                    f"a registration past the sampler's {self._ingraph_capacity} in-graph "
                    "rows (MSTAR_SAMPLER_SLOTS); a request takes one only once free_rows has one"
                )
            new_capacity = min(new_capacity, self._ingraph_capacity)
        rows = new_capacity + 1  # plus the trash row
        with self._host_master_lock:
            for buf in self._scalar_buffers():
                buf.grow_master(rows)
        self._free_slots.extend(range(self._master_capacity + 1, rows))
        self._master_capacity = new_capacity

    def _sync_device_capacity(self) -> None:
        """Grow the device masters on the gpu thread, behind its own scatters.

        Swapping them on the main thread let an in-flight scatter land in the old tensor.
        """
        cap = self._master_capacity
        if self._device_capacity >= cap:
            return
        rows = cap + 1  # plus the trash row
        if not self.ingraph_scatter:
            # with it on, these two were allocated at their full size
            self.offset.grow_master(rows)
            self.last_token.grow_master(rows)
        if self.seen_tokens is not None:
            self.seen_tokens.grow_master(rows)
        if not self.ingraph_scatter:
            for buf in self.loopback.values():
                buf.grow_master(rows)
            # rare (the rows double), and every row's master moves
            logger.info("sampler masters grew to %d request rows", cap)
        self._device_capacity = cap

    @property
    def live_rows(self) -> int:
        """Requests that hold a master row of their own (padding rows read the trash row)."""
        return sum(slot != self._trash_slot for slot in self._rid_to_slot.values())

    @property
    def free_rows(self) -> int:
        """With ``ingraph_scatter``, the registrations the fixed masters still
        have rows for: the free list plus the rows the others haven't grown to."""
        return len(self._free_slots) + self._ingraph_capacity - self._master_capacity

    def register_request(
        self, rid: str, sampling_config: SamplingConfig | None = None,
    ) -> None:
        """Allocate a slot for ``rid`` and seed its master row."""
        # a capture padding handle (negative) takes no slot; it reads slot 0
        if isinstance(rid, int) and rid < 0:
            return
        if rid in self._rid_to_slot:
            # Re-registration: just refresh the config in place.
            if sampling_config is not None:
                self.update_request_config(rid, sampling_config)
            return
        if not self._free_slots:
            self._grow_master(self._master_capacity * 2)
        slot = self._free_slots.pop()
        self._rid_to_slot[rid] = slot
        # CPU-only; every GPU write for this slot is deferred to the next gather.
        self._pending_init.add(slot)
        with self._offset_reset_lock:
            self._pending_offset_reset.add(slot)
            if self.loopback:
                self._pending_loopback_reset.add(slot)
        self._cached_config[rid] = (
            sampling_config if sampling_config is not None else SamplingConfig()
        )
        if self.cells is not None:
            self.cells.set_config(rid, self._cached_config[rid], windowed=self.window is not None)

    def register_trash_row(self, rid: str) -> None:
        """Point ``rid`` at the trash row instead of a slot of its own.

        For capture padding rows: they hold no request state, so they take no
        master row, and their in-graph writes land on the trash row.
        """
        self._rid_to_slot.setdefault(rid, self._trash_slot)

    def unregister_request(self, rid: str) -> None:
        """Free the slot owned by ``rid`` (no GPU writes)."""
        slot = self._rid_to_slot.pop(rid, None)
        if slot is None or slot == self._trash_slot:
            return
        self._cached_config.pop(rid, None)
        if self.cells is not None:
            self.cells.drop(rid)
        self._pending_init.discard(slot)
        self._free_slots.append(slot)

    def update_request_config(
        self, rid: str, sampling_config: SamplingConfig,
    ) -> None:
        """Update the master row for ``rid`` only when its config changed.

        AR engine calls this every step (mirroring ``Sampler.set_config``).
        Steady-state requests have identical configs across steps, so the
        change-check skips the H2D path entirely. The seen-token mask is staged
        separately (see ``stage_seen_token_masks``) because it grows every step.
        """
        slot = self._rid_to_slot.get(rid)
        if slot is None or slot == self._trash_slot:
            # Request not yet registered for this submodule (e.g. ar_engine
            # may invoke set_config for a node that doesn't own a runner /
            # SamplerBuffers), or a capture row whose trash row stays defaults.
            return
        prev = self._cached_config.get(rid)
        if prev == sampling_config:
            return
        self._cached_config[rid] = sampling_config
        # A slot awaiting init writes this row at gather time instead.
        if slot not in self._pending_init:
            self._write_master_row(slot, sampling_config)
        if self.cells is not None:
            # its resident row is rewritten whole by the next step that reads it
            self.cells.set_config(rid, sampling_config, windowed=self.window is not None, stale=True)

    def stage_seen_token_masks(
        self, request_ids: list[str], seen_masks: "Iterable[SeenTokenMask]",
    ) -> None:
        """Copy each request's current seen-token mask into its master row.

        Called every step (before ``gather_dynamic``) for submodules that
        sample with a penalty in-graph, so the gathered per-step buffer reflects
        the live prompt + generated tokens. No-op when seen-token tracking is off.
        """
        if self.seen_tokens is None:
            return
        self._sync_device_capacity()
        # Batched for the same reason as sync_seen_token_masks: bs launches
        # become one. _init_slot still has to run per slot (it is CPU-side
        # bookkeeping plus a master-row write) before anything is staged.
        dsts = []
        srcs = []
        for rid, m in zip(request_ids, seen_masks, strict=False):
            slot = self._rid_to_slot.get(rid)
            if slot is None:
                continue
            # Runs before the gather, so init here or the clear would wipe it.
            if slot in self._pending_init:
                self._init_slot(slot, rid)
            mask = m._seen_token_mask
            if mask is not None:
                dsts.append(self.seen_tokens.master[slot])
                srcs.append(mask)
        if dsts:
            torch._foreach_copy_(dsts, srcs)

    def _init_slot(self, slot: int, rid: str) -> None:
        """Init for a newly registered slot, on the gathering thread so rows are
        written before the gather reads them. No device work (pre-plan); the
        offset reset is queued at registration instead."""
        self._write_master_row(slot, self._cached_config[rid])
        # mask row not cleared: always staged fresh before gather, and clearing
        # here would race the default-stream stage from the plan stream
        self._pending_init.discard(slot)

    # ------------------------------------------------------------------
    # Per-step gather: pinned-H2D slot-index → index_select into per-step bufs
    # ------------------------------------------------------------------

    def _stage_slot_idx(
        self, request_ids: list[str], padded_bs: int, cg_slot: int,
    ) -> None:
        """Write this batch's master-slot indices into ``cg_slot``'s pinned row.

        Padding slots (``i >= len(request_ids)``) read the trash row: the
        captured graph forwards them through the same kernels as real slots,
        but their outputs are discarded by the runner's dummy-rid remap.
        Unregistered rids fall back to the trash row too (the config defaults).
        """
        assert padded_bs <= self.max_batch_size, (
            f"padded_bs={padded_bs} exceeds SamplerBuffers.max_batch_size="
            f"{self.max_batch_size}"
        )
        # Batched for the same reason as stage_seen_token_masks: _init_slot has
        # to run per slot, but the staging writes become one. Elementwise, this
        # was ~46us at bs=16 — all Python, and the plan thread pays it inline.
        if self._slot_idx_np is None:
            self._slot_idx_np = self._slot_idx_cpu.numpy()
        get = self._rid_to_slot.get
        pending = self._pending_init
        rows = []
        for rid in request_ids:
            slot = get(rid)
            if slot is None:
                slot = self._trash_slot
            elif slot in pending:
                self._init_slot(slot, rid)
            rows.append(slot)
        if len(rows) < padded_bs:
            rows.extend([self._trash_slot] * (padded_bs - len(rows)))
        self._slot_idx_np[cg_slot, :padded_bs] = rows
        self._staged_rids[cg_slot] = (tuple(request_ids), padded_bs)

    def _stage_scatter_idx(
        self, request_ids: list[str], padded_bs: int, cg_slot: int, kept: "frozenset | None",
    ) -> None:
        """The in-graph scatter's index, behind the staged gather index: the same
        rows, except that a row ``kept`` leaves out writes the trash row, so its
        offset and last token stay as they were (``SamplerStep.kept_rids``)."""
        row = self._slot_idx_np[cg_slot]
        scatter = row[padded_bs:2 * padded_bs]
        scatter[:] = row[:padded_bs]
        if kept is not None:
            for i, rid in enumerate(request_ids):
                if rid not in kept:
                    scatter[i] = self._trash_slot

    def _upload_slot_idx(self, padded_bs: int, cg_slot: int) -> torch.Tensor:
        """H2D the staged row on the CURRENT stream, and hand back its gather view."""
        key = (cg_slot, padded_bs)
        views = self._upload_views.get(key)
        if views is None:
            cols = 2 * padded_bs if self.ingraph_scatter else padded_bs
            views = self._upload_views[key] = (
                self._slot_idx_gpu[cg_slot, :cols], self._slot_idx_cpu[cg_slot, :cols],
                self._slot_idx_gpu[cg_slot, :padded_bs],
            )
        dst, src, idx_view = views
        dst.copy_(src, non_blocking=True)
        return idx_view

    def gather_static(
        self, request_ids: list[str], padded_bs: int, cg_slot: int,
    ) -> None:
        """Gather the per-request scalar config (temp/top_k/top_p/seed/penalty)
        into ``cg_slot``. Safe to pre-plan: these change only on a config
        update, never step to step.

        Skipped when ``cg_slot`` last gathered this same batch and no master row
        changed since. Never skipped while a row of this batch awaits init,
        which also catches a request id re-registered onto a new slot. Slots
        awaiting init that belong to requests outside the batch (registered,
        still queued) do not block the skip: their rows are not read here, and
        their init runs on the gather that first includes them."""
        rids = tuple(request_ids)
        if self._static_key.get(cg_slot) == (rids, padded_bs, self._config_version):
            pending = self._pending_init
            get = self._rid_to_slot.get
            if not pending or not any(get(rid) in pending for rid in request_ids):
                self._last_real_bs[cg_slot] = len(request_ids)
                return
        self._stage_slot_idx(request_ids, padded_bs, cg_slot)
        # one H2D copy (pre-plan, see ScalarRows); gather_dynamic uploads
        # the device-side index row
        self._scalar_rows.gather(self._slot_idx_np[cg_slot, :padded_bs], padded_bs, cg_slot)
        self._last_real_bs[cg_slot] = len(request_ids)
        # read after staging: an init it ran bumped the version
        self._static_key[cg_slot] = (rids, padded_bs, self._config_version)

    def gather_dynamic(
        self, request_ids: list[str], padded_bs: int, cg_slot: int,
        gather_seen_tokens: bool = True, kept: "frozenset | None" = None,
    ) -> None:
        """Gather the per-step state — RNG offset and seen-token mask — into
        ``cg_slot``. Must run inline (default stream) AFTER the previous step's
        commit scattered the offset / synced the mask; pre-planning it reads
        stale state across the plan/default stream boundary.

        Only the H2D is re-issued (the pinned row ``gather_static`` staged for
        this slot is stream-agnostic, and this step's batch is the one it was
        staged for) — restaging is the fallback for a caller that reached here
        without a matching ``gather_static``. With ``ingraph_scatter`` the
        scatter index for this step's ``kept`` rows is staged here, on the
        step it is for, and goes up in the same copy.

        The seen-token mask is large ([bs, V] bool); only gathered when the
        caller's graph actually applies the penalty in-graph (the Talker)."""
        self._sync_device_capacity()
        if self._staged_rids.get(cg_slot) != (tuple(request_ids), padded_bs):
            self._stage_slot_idx(request_ids, padded_bs, cg_slot)
        if self.ingraph_scatter:
            self._stage_scatter_idx(request_ids, padded_bs, cg_slot, kept)
        self._drain_offset_resets()
        idx_view = self._upload_slot_idx(padded_bs, cg_slot)
        if not self.ingraph_scatter:
            # with it on, the captured sample gathers off the master itself
            self.offset.gather(idx_view, padded_bs, cg_slot)
        if self.seen_tokens is not None and gather_seen_tokens:
            self.seen_tokens.gather(idx_view, padded_bs, cg_slot)

    def gather_rows(
        self, index: torch.Tensor, padded_bs: int, cg_slot: int, gather_seen_tokens: bool = True,
    ) -> None:
        """``gather_dynamic`` for a resident step: the same per-step state, by
        ``index``, the step's rows its resident stage uploaded. Inline, for the
        reason ``gather_dynamic`` gives; with ``ingraph_scatter`` and no
        penalty, only a new row's offset reset is left to do."""
        self._sync_device_capacity()
        if self._pending_offset_reset:
            self._drain_offset_resets()
        if not self.ingraph_scatter:
            self.offset.gather(index, padded_bs, cg_slot)
        if self.seen_tokens is not None and gather_seen_tokens:
            self.seen_tokens.gather(index, padded_bs, cg_slot)

    def resident_sampler_for(
        self, key, cg_slot: int, bs: int, scalars: Mapping[str, torch.Tensor], index: torch.Tensor,
    ) -> "AcceleratorGraphableSampler":
        """``sampler_for`` a resident capture ``key``: its per-step scalars and
        index row are its own, filled by its graph and its resident stage."""
        sampler = self._resident_samplers.get((key, cg_slot))
        if sampler is None:
            sampler = AcceleratorGraphableSampler(**self.slice_for_bs(bs, cg_slot, scalars=scalars, index=index))
            self._resident_samplers[(key, cg_slot)] = sampler
        sampler.applied_penalty_in_graph = False
        return sampler

    def attach_cells(self, cells: "SamplerCells") -> None:
        """Keep ``cells`` with every registration and config update from now on,
        and give them the requests registered so far."""
        self.cells = cells
        for rid, cfg in self._cached_config.items():
            cells.set_config(rid, cfg, windowed=self.window is not None)

    def slot_of(self, rid) -> int:
        """``rid``'s master row, the trash row for an unregistered one."""
        return self._rid_to_slot.get(rid, self._trash_slot)

    def _drain_offset_resets(self) -> None:
        """Zero the offsets of newly registered slots; GPU thread, before a read."""
        with self._offset_reset_lock:
            resets, self._pending_offset_reset = self._pending_offset_reset, set()
        for slot in resets:
            self.offset.master[slot:slot + 1].zero_()

    def eager_offsets(self, request_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """``(slots, offsets)`` of registered requests, for an eager step to
        draw at the same counter a captured step does. Hand both back to
        ``advance_eager_offsets`` after the draw."""
        self._sync_device_capacity()
        self._drain_offset_resets()
        slots = self._slots_of(request_ids)
        return slots, self.offset.master.index_select(0, slots)

    def advance_eager_offsets(
        self, slots: torch.Tensor, offsets: torch.Tensor, stride: int,
        keep: torch.Tensor | None = None,
    ) -> None:
        """Advance the masters past an eager draw at ``offsets``; ``keep``
        (from ``keep_mask``) leaves the False rows where they were."""
        advanced = offsets + stride
        if keep is not None:
            advanced = torch.where(keep, advanced, offsets)
        self.offset.master.index_copy_(0, slots, advanced)

    def sampler_for(self, padded_bs: int, cg_slot: int) -> "AcceleratorGraphableSampler":
        """A sampler bound to ``cg_slot``'s per-step buffer views (zero-copy).
        Valid regardless of when the buffers are (re)gathered into.

        Cached per (bucket, slot): the per-step buffers are allocated once and
        never rebound, so the views are the same every step, and the sampler
        itself keeps no per-step state the next step could read."""
        key = (padded_bs, cg_slot)
        sampler = self._samplers.get(key)
        if sampler is None:
            sampler = AcceleratorGraphableSampler(**self.slice_for_bs(padded_bs, cg_slot))
            self._samplers[key] = sampler
        sampler.applied_penalty_in_graph = False
        return sampler

    def _scatter_idx(self, cg_slot: int, index: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
        """The slot's device index row narrowed to the real rows, memoized per
        (slot, rows) like ``Buffer.slot_view`` (the index buffer is static).
        ``index``: a resident step's real rows instead."""
        if index is not None:
            return index, index.shape[0]
        real_bs = self._last_real_bs[cg_slot]
        key = (cg_slot, real_bs)
        idx = self._scatter_idx_views.get(key)
        if idx is None:
            idx = self._scatter_idx_views[key] = self._slot_idx_gpu[cg_slot, :real_bs]
        return idx, real_bs

    def keep_mask(self, keep: list[bool] | None) -> torch.Tensor | None:
        """``keep`` (request order) on the device for ``scatter_*``; None when
        every row is kept."""
        if keep is None or all(keep):
            return None
        return to_device_nonblocking(keep, self._slot_idx_gpu.device, dtype=torch.bool)

    def scatter_offset(
        self, cg_slot: int = 0, keep: torch.Tensor | None = None, index: torch.Tensor | None = None,
    ) -> None:
        """Persist the (in-graph advanced) per-step offsets back to their slot
        masters. Call once AFTER the graph replay for the gather on ``cg_slot``;
        GPU-only, real rows only (padding rows all map to the trash row).
        ``keep`` (from ``keep_mask``) skips the rows whose draw was dropped."""
        idx, real_bs = self._scatter_idx(cg_slot, index)
        self.offset.scatter(idx, real_bs, cg_slot, keep=keep)

    # ------------------------------------------------------------------
    # Last sampled token: written by the sample, read by the next step
    # ------------------------------------------------------------------
    def scatter_last_token(
        self, cg_slot: int = 0, keep: torch.Tensor | None = None, index: torch.Tensor | None = None,
    ) -> None:
        """Persist the tokens the captured sample wrote into ``cg_slot``'s
        per-step row to their slot masters. Same contract as ``scatter_offset``:
        after the replay, real rows only."""
        idx, real_bs = self._scatter_idx(cg_slot, index)
        self.last_token.scatter(idx, real_bs, cg_slot, keep=keep)

    def gather_last_tokens(
        self, cg_slot: int, padded_bs: int, index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[padded_bs]`` last tokens of the batch staged on ``cg_slot``, in
        its row order (padding rows read the trash row, like every other gather).
        A fresh tensor on the current stream; the runner stages it into the
        slot's static ``input_ids``. Call after ``gather_dynamic`` uploaded the
        slot's index row for this step, or with a resident step's ``index``."""
        return self.last_token.master.index_select(
            0, self._slot_idx_gpu[cg_slot, :padded_bs] if index is None else index
        )

    def _slots_of(
        self, request_ids: list[str], kept_rids: "frozenset | None" = None,
    ) -> torch.Tensor:
        slots = [
            0 if (isinstance(rid, int) and rid < 0)
            or (kept_rids is not None and rid not in kept_rids)
            else self._rid_to_slot[rid]
            for rid in request_ids
        ]
        return torch.tensor(slots, dtype=torch.long, device=self.last_token.master.device)

    def write_last_tokens(
        self, request_ids: list[str], tokens: torch.Tensor,
        kept_rids: "frozenset | None" = None,
    ) -> None:
        """Eager-step write of ``tokens`` (``[len(request_ids)]``) to the
        requests' master rows. Every request must be registered. Rows outside
        ``kept_rids`` go to the trash row, so their master rows stay unchanged."""
        if not request_ids:
            return
        self._sync_device_capacity()
        self.last_token.master.index_copy_(
            0, self._slots_of(request_ids, kept_rids),
            tokens.to(self.last_token.master.dtype),
        )

    def last_tokens_for(self, request_ids: list[str]) -> torch.Tensor:
        """``[len(request_ids)]`` last tokens of registered requests, for an
        eager step that has no staged slot row."""
        self._sync_device_capacity()
        return self.last_token.master.index_select(0, self._slots_of(request_ids))

    def has_slot(self, rid: str) -> bool:
        return rid in self._rid_to_slot

    # ------------------------------------------------------------------
    # Declared loop-back state: the same lifecycle as the last token
    # ------------------------------------------------------------------
    def _sync_loopback(self) -> None:
        """Grow the device masters and reset the rows of newly registered
        slots, on the gpu thread, before a loop-back row is read or written."""
        self._sync_device_capacity()
        if not self._pending_loopback_reset:
            return
        with self._offset_reset_lock:
            resets, self._pending_loopback_reset = self._pending_loopback_reset, set()
        for slot in resets:
            for buf in self.loopback.values():
                buf.reset_row(slot)

    def gather_loopback(
        self, name: str, cg_slot: int, padded_bs: int, index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[padded_bs, width]`` rows of state ``name`` for the batch staged
        on ``cg_slot``, as ``gather_last_tokens``."""
        self._sync_loopback()
        return self.loopback[name].master.index_select(
            0, self._slot_idx_gpu[cg_slot, :padded_bs] if index is None else index
        )

    def stage_loopback(
        self, names, cg_slot: int, padded_bs: int, index: torch.Tensor | None = None,
    ) -> None:
        """Each state in ``names``, for the batch staged on ``cg_slot``, off the
        masters into the slot's fixed read rows (`RowBuffer.read_view`), outside
        any graph: a captured forward reads those, so a master may grow into a
        new tensor (above one rank they do) without moving what the graph
        reads. Call after the slot's index row is up (``gather_dynamic``,
        ``gather_rows``), on the stream the previous step's commit scattered on."""
        self._sync_loopback()
        idx = self._slot_idx_gpu[cg_slot, :padded_bs] if index is None else index
        for name in names:
            buf = self.loopback[name]
            torch.index_select(buf.master, 0, idx, out=buf.read_view(cg_slot, padded_bs))

    def loopback_for(self, name: str, request_ids: list[str]) -> torch.Tensor:
        """Rows of state ``name`` of registered requests, for an eager step."""
        self._sync_loopback()
        return self.loopback[name].master.index_select(0, self._slots_of(request_ids))

    def write_loopback(self, name: str, request_ids: list[str], values: torch.Tensor) -> None:
        """Eager-step write of state ``name``'s rows by request."""
        if not request_ids:
            return
        self._sync_loopback()
        master = self.loopback[name].master
        master.index_copy_(0, self._slots_of(request_ids), values.to(master.dtype))

    def scatter_loopback(
        self, name: str, cg_slot: int = 0, keep: torch.Tensor | None = None,
        index: torch.Tensor | None = None,
    ) -> None:
        """Persist state ``name``'s per-step rows on ``cg_slot`` to their
        slots, as ``scatter_last_token``."""
        self._sync_loopback()
        idx, real_bs = self._scatter_idx(cg_slot, index)
        self.loopback[name].scatter(idx, real_bs, cg_slot, keep=keep)
