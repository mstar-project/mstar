# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/ops/conv_mix.py
"""Hidden-stream short conv fused with the AttnRes mix + RMSNorm of the next
sublayer, for an already reduced input: vLLM's CUDA kernel
(``csrc/inkling2/conv_mix.cu``) on Hopper and SM10x within its sizes, else the
two kernels it fuses, as vLLM's wrapper runs them.

The kernel is vLLM's as it is, less its sequence-parallel entry point (M* runs
Inkling on one GPU). What is M*'s: its build at model load
(`prepare`), the torch custom op around it, and a prompt step's ``tail`` write
(`ShortConvAddress`).
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import torch

from mstar.engine.state import short_conv_store_tail
from mstar.kernels.hip.build import JitExtension
from mstar.model.inkling2.ops import kernels_on
from mstar.model.inkling2.ops.attn_res import attn_res
from mstar.model.inkling2.ops.sconv import short_conv
from mstar.platforms import current_platform

_CSRC = Path(__file__).with_name("csrc")
# the kernel's sizes (conv_mix.cu): hidden sizes, taps, blocks mixed besides the output, queries; its element vector
_HIDDEN = (2304, 4608)
_TAPS = 4
_MAX_STACK = 8
_QUERIES = (1, 3)
_VEC = 8


@functools.cache
def _nvcc_version() -> tuple[int, int]:
    """The release of the CUDA toolkit's nvcc that builds the kernel, the one ``torch.utils.cpp_extension`` finds."""
    from torch.utils.cpp_extension import CUDA_HOME

    nvcc = os.path.join(CUDA_HOME or "", "bin", "nvcc")
    if CUDA_HOME is None or not os.path.isfile(nvcc):
        raise RuntimeError(
            "Inkling 2's conv + mix kernel (vLLM's csrc/inkling2/conv_mix.cu) builds on Hopper and SM10x GPUs with "
            f"the CUDA toolkit's nvcc, which torch didn't find (CUDA_HOME {CUDA_HOME!r}): install the toolkit, or "
            "point CUDA_HOME at it"
        )
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    release = re.search(r"release (\d+)\.(\d+)", out)
    if release is None:
        raise RuntimeError(f"{nvcc} --version names no release: {out!r}")
    return int(release[1]), int(release[2])


def _target(capability: tuple[int, int]) -> str:
    """vLLM's gencode target for a GPU of ``capability`` (01aeb8a CMakeLists.txt ``optional_cuda_sources(inkling2
    ARCHS 9.0a 10.0af 10.3af)``): Hopper's arch-specific ``90a``; SM10x's family-specific ``10xf`` from CUDA 13 and
    arch-specific ``10xa`` before."""
    major, minor = capability
    family = major == 10 and _nvcc_version() >= (13, 0)
    return f"{major}{minor}{'f' if family else 'a'}"


@functools.cache
def _load(capability: tuple[int, int]) -> Callable[..., None]:
    """The kernel for a GPU of ``capability``, built once for all the processes that share the extensions root and
    loaded once a process, with vLLM's flags: its target (`_target`), ``--fmad=false``, and its stable-ABI
    library's ``USE_CUDA``, which declares the C shim's CUDA stream call. Each target is its own extension and its
    own torch library, so GPUs of two targets neither share a build nor register one library twice."""
    target = _target(capability)
    library = f"_mstar_inkling2_sm{target}"
    try:
        JitExtension(
            "_mstar_inkling2_C",
            [_CSRC / "conv_mix_ops.cpp", _CSRC / "inkling2/conv_mix.cu"],
            headers=[_CSRC / "torch_utils.h"],
            archs=[f"sm_{target}"],
            extra_cflags=["-DUSE_CUDA", f"-DMSTAR_INKLING2_LIBRARY={library}"],
            extra_cuda_cflags=["-DUSE_CUDA", "--fmad=false"],
        ).load()
    except Exception as e:
        raise RuntimeError(
            f"Inkling 2's conv + mix kernel (vLLM's csrc/inkling2/conv_mix.cu) did not build for sm_{target}: it "
            "builds with the CUDA toolkit's nvcc and headers, against torch's own headers"
        ) from e
    return getattr(torch.ops, library).conv_mix


def runs_fused(device: torch.device, hidden: int, taps: int) -> bool:
    """Whether a model's conv + mix of ``hidden`` channels and ``taps`` taps on ``device`` runs vLLM's kernel: on an
    NVIDIA GPU of the Hopper or SM10x family, at the kernel's hidden sizes and taps."""
    if not kernels_on(device):
        return False
    capability = current_platform.cuda_capability(device)
    return capability is not None and capability[0] in (9, 10) and hidden in _HIDDEN and taps == _TAPS


def prepare(device: torch.device, hidden: int, taps: int) -> None:
    """Build and load the kernel now if the model's conv + mix runs it on ``device`` (`runs_fused`): at model load,
    so a missing toolkit stops the server there rather than in its first forward."""
    if runs_fused(device, hidden, taps):
        _load(current_platform.cuda_capability(device))


def _fused(
    x: torch.Tensor, conv_weight: torch.Tensor, cache: torch.Tensor, stack: torch.Tensor, queries: torch.Tensor,
    stream_offset: int, stream_width: int,
) -> bool:
    """Whether this conv + mix runs vLLM's kernel (`runs_fused`, within the rest of its limits: 1 to 8 blocks, 1 or
    3 queries, a power-of-two ring, vector-aligned streams); else the two kernels it fuses."""
    ring = cache.shape[2]
    return (
        runs_fused(x.device, x.shape[-1], conv_weight.shape[-1])
        and 1 <= stack.shape[0] <= _MAX_STACK and queries.shape[0] in _QUERIES and ring & (ring - 1) == 0
        and stream_offset % _VEC == 0 and stream_width % _VEC == 0
    )


@torch.library.custom_op("mstar::inkling2_conv_mix", mutates_args=("cache", "conv_out"))
def conv_mix(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    tail: torch.Tensor | None,
    stream_offset: int,
    stream_width: int,
    conv_out: torch.Tensor,
    residual: torch.Tensor | None,
    addend: torch.Tensor | None,
    stack: torch.Tensor,
    last: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """`short_conv` the reduced bf16 `x` into `conv_out` (with the
    optional `(residual + addend) + y` update), then `attn_res` over
    `[*stack, (last +) conv_out]` with each query. Returns the `(Q, T, D)`
    bf16 mix outputs, or without `norm_weight` the fp32 mixes before the
    RMSNorm. ``residual`` may be ``conv_out`` itself. With ``tail``, a prompt
    step's, each row's last inputs then go to its own ring (`ShortConvAddress`).
    """
    num_tokens, d = conv_out.shape
    if not _fused(x, conv_weight, cache, stack, queries, stream_offset, stream_width):
        # Native conv/mix kernels require Hopper or SM10x, and their sizes.
        conv_out.copy_(short_conv(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start,
                                  tail, stream_offset, stream_width, addend, residual))
        return attn_res(
            stack,
            conv_out if last is None else last,
            None if last is None else conv_out,
            queries,
            norm_weight,
            norm_eps,
            True,
            eps,
        )
    assert num_tokens > 0 and conv_out.is_contiguous()
    assert x.shape == (num_tokens, d)
    assert x.stride(-1) == 1 and x.stride(-2) == d
    assert x.dtype == torch.bfloat16
    for t in (residual, addend, last):
        assert t is None or (t.is_contiguous() and t.shape == conv_out.shape)
    assert residual is None or addend is not None
    assert stack.stride(1) == d and stack.stride(2) == 1
    assert queries.dtype == torch.float32 and queries.is_contiguous()
    if norm_weight is not None:
        assert norm_weight.shape == queries.shape and norm_weight.is_contiguous()
    assert conv_weight.shape == (d, 4) and conv_weight.is_contiguous()
    assert d == cache.shape[1] * stream_width and cache.stride(3) == 1
    assert positions.dtype == slot_mapping.dtype == torch.int64
    kernel = _load(current_platform.cuda_capability(x.device))
    out = conv_out.new_empty(
        (queries.shape[0], num_tokens, d),
        dtype=torch.float32 if norm_weight is None else conv_out.dtype,
    )
    kernel(
        x,
        cache,
        conv_weight,
        positions,
        seq_idx,
        slot_mapping,
        block_table,
        query_start,
        stream_offset,
        stream_width,
        5**-0.5,
        residual,
        addend,
        conv_out,
        stack,
        last,
        queries,
        norm_weight,
        eps,
        norm_eps,
        out,
    )
    short_conv_store_tail(cache, x=x, tail=tail, offset=stream_offset, width=stream_width)
    return out


@conv_mix.register_fake
def _conv_mix_fake(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start, tail,
                   stream_offset, stream_width, conv_out, residual, addend, stack, last, queries, norm_weight,
                   norm_eps, eps=1e-6) -> torch.Tensor:
    dtype = torch.float32 if norm_weight is None else conv_out.dtype
    return conv_out.new_empty((queries.shape[0], *conv_out.shape), dtype=dtype)
