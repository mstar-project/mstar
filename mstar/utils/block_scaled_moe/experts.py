# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/moe.py (Inkling2MoE.forward, Inkling2Experts.forward)
"""One MoE layer's routed experts as one custom op, so torch.compile traces it as a leaf and CUDA graphs capture its
kernels. On Blackwell (`block_scaled_moe`): router and top-k with the input quantized into the expert layout
(`moe.route`), the gate/up GEMM, the softcapped SwiGLU times the routing weight quantized for the down GEMM, the down
GEMM and the combine. On Hopper (`block_scaled_moe_sm90`): router and top-k (`moe_sm90.select_experts`), Humming's
GEMMs on bf16 activations around the bf16 SwiGLU, and the combine.

`load_kernels` must run before any CUDA graph is captured (the GEMM cubins cannot load during a capture); the module
that holds the experts calls it at load, as `Inkling2Experts.finalize` does.
"""

from __future__ import annotations

import itertools
import weakref

import torch

from . import cuda_capability
from .activation import swiglu_quantize
from .moe import NUM_COUNTERS, combine, route
from .moe_sm90 import HummingExperts, select_experts
from .trtllm_bmm import bmm, check_cubins, expert_plan, load_kernels

__all__ = ["NUM_COUNTERS", "HummingExperts", "block_scaled_moe", "block_scaled_moe_sm90", "check_cubins",
           "load_kernels", "register_humming"]


# `counters` and `counts` are the routing kernels' scratch: they count into them and zero them again before they
# return. Declared mutated, so two calls on one layer's scratch are ordered and never overlap.
@torch.library.custom_op("mstar::block_scaled_moe", mutates_args=("counters", "counts"))
def block_scaled_moe(
    x: torch.Tensor,
    is_padding: torch.Tensor | None,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    counters: torch.Tensor,
    counts: torch.Tensor,
    expert_bounds: torch.Tensor,
    ones: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    a13: torch.Tensor | None,
    d13: torch.Tensor | None,
    a2: torch.Tensor | None,
    d2: torch.Tensor | None,
    topk: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """bf16 ``x (T, H)`` -> contiguous bf16 ``(T, H)``: the routed experts' sum of each token, and zeros for the
    tokens the bool ``is_padding (T,)`` marks, which no expert computes (vLLM's ``VLLM_MOE_SKIP_PADDING``, its
    default). The weights are in `nvfp4_mxfp8.expert_layout`; ``a13``/``d13``/``a2``/``d2`` the NVFP4 projections'
    per-expert amax and denominator (None for MXFP8)."""
    tokens = x.shape[0]
    if tokens == 0:
        return x.new_empty(x.shape)
    x = x.contiguous()
    nvfp4 = w13.dtype == torch.uint8
    pack = 2 if nvfp4 else 1
    shapes = ((w13.shape[1], w13.shape[2] * pack), (w2.shape[1], w2.shape[2] * pack))
    plan = expert_plan(cuda_capability(x.device), tokens, topk, w13.shape[0], nvfp4, shapes)
    routing, quantized = route(
        x, gate_weight, gate_bias, counters, counts, topk, route_scale, expert_bounds, plan, a13, d13, is_padding,
    )
    _, gammas, rows, tiles = routing
    gate_up = bmm(*quantized, w13, s13, ones, tiles, plan, 0)
    del quantized
    m = plan.max_ctas
    activated = swiglu_quantize(gate_up, gammas, gate_cap, up_cap, (rows, tiles[2 * m + 2 :], tiles[:m]), plan.tile,
                                a2, d2)
    del gate_up
    down = bmm(*activated, w2, s2, ones, tiles, plan, 1)
    return combine(down, routing[0], topk, x.dtype)


@block_scaled_moe.register_fake
def _(x, is_padding, gate_weight, gate_bias, counters, counts, expert_bounds, ones, w13, s13, w2, s2, a13, d13, a2,
      d2, topk, route_scale, gate_cap, up_cap):
    return x.new_empty(x.shape)


# Each layer's Humming weights and kernel configs are one Python object, which a custom op cannot take: the op takes
# the layer's key instead. The layer module holds the object; the registry only finds it.
_HUMMING: weakref.WeakValueDictionary[int, HummingExperts] = weakref.WeakValueDictionary()
_HUMMING_KEYS = itertools.count()


def register_humming(experts: HummingExperts) -> int:
    """The key `block_scaled_moe_sm90` finds ``experts`` by while the caller holds them."""
    key = next(_HUMMING_KEYS)
    _HUMMING[key] = experts
    return key


@torch.library.custom_op("mstar::block_scaled_moe_sm90", mutates_args=())
def block_scaled_moe_sm90(
    x: torch.Tensor,
    is_padding: torch.Tensor | None,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    expert_bounds: torch.Tensor,
    layer: int,
    topk: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """`block_scaled_moe` on Hopper, with the weights in the `HummingExperts` registered as ``layer``."""
    if x.shape[0] == 0:
        return x.new_empty(x.shape)
    x = x.contiguous()
    experts = _HUMMING[layer]
    ids, gammas, src2dst = select_experts(x, gate_weight, gate_bias, topk, route_scale, expert_bounds, is_padding)
    down = experts(x, ids, gammas, src2dst, experts.num_experts, gate_cap, up_cap)
    return combine(down, src2dst, topk, x.dtype)


@block_scaled_moe_sm90.register_fake
def _(x, is_padding, gate_weight, gate_bias, expert_bounds, layer, topk, route_scale, gate_cap, up_cap):
    return x.new_empty(x.shape)
