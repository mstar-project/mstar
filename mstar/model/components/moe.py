"""Mixture-of-Experts blocks.

Top-K router + dispatch path for the standard fused-expert checkpoint
layout (``experts.gate_up_proj`` and ``experts.down_proj`` packed as
``(num_experts, ...)`` parameters):

* :class:`FusedExperts` -- the routed experts and their dispatch, sharded
  over a tensor-parallel group by intermediate slice or by whole experts.
* :class:`ParallelSparseMoeBlock` -- router, experts and the all-reduce,
  plus an optional shared expert with sigmoid gating (the Qwen3-Omni
  Talker's) and, under expert parallelism, optional expert-load counts.

When triton is installed and inputs are on CUDA, dispatch goes through
the Triton fused-MoE kernel in :mod:`mstar.utils.fused_moe`; otherwise it
falls back to the naive per-expert loop in :func:`dispatch_experts_fused`.

Router contract
---------------

Each block computes its expert assignment with a router. The block keeps
the router in ``self.gate``. The default router is :class:`TopKRouter`;
:class:`NoAuxTcRouter` is DeepSeek-V3's sigmoid ``noaux_tc`` one (GLM-5.x).

A router is an ``nn.Module``. A router does not extend a base class. The
``forward`` method of the router must obey this contract::

    router(hidden_states, router_states=None)
        -> (routing_weights, selected_experts, router_states_next)

The router reads these inputs:

* ``hidden_states`` is the input tensor. The shape is ``(tokens, hidden_size)``.
* ``router_states`` is the state from the previous call. A stateless router
  ignores this input.

The router returns these outputs:

* ``routing_weights`` is the tensor of expert weights. The shape is
  ``(tokens, top_k)``.
* ``selected_experts`` is the tensor of expert indices. The shape is
  ``(tokens, top_k)``. The type is int64.
* ``router_states_next`` is the state for the next call. A stateless router
  returns ``None``.

A stateless router ignores ``router_states``. A stateless router returns
``None`` for ``router_states_next``.

A stateful router reads ``router_states``. A stateful router returns a new
state. To thread the state through a block, set the ``return_router_states``
flag on the block.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide
from mstar.engine.resources.lora.config import LoraTarget
from mstar.model.components.lora.capable import LoraBound, LoraCapable
from mstar.utils.fp8_block import FP8_DTYPE
from mstar.utils.fused_moe.nvfp4_mxfp8 import dequant_mxfp8, dequant_nvfp4
from mstar.utils.fused_moe.nvfp4_mxfp8 import fused_experts_mxfp8 as _fused_experts_mxfp8
from mstar.utils.fused_moe.nvfp4_mxfp8 import fused_experts_nvfp4 as _fused_experts_nvfp4

if TYPE_CHECKING:
    from mstar.engine.resources.lora.pool import ExpertRows, LoraLayerDelta

logger = logging.getLogger(__name__)

# bf16 x bf16 -> fp32 mm (aten::mm.dtype); older torch lacks the overload
_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype")


# Optional fused Triton MoE path. Imports succeed wherever triton is
# installed; the alignment op JIT-builds a vendored CUDA kernel on first use
# (or falls back to a torch impl), so no extra kernel package is needed. The
# actual kernels only run on CUDA -- guarded by the ``is_cuda`` check below.
try:
    from mstar.utils.fused_moe import MoeAlignment, moe_block_m
    from mstar.utils.fused_moe import fused_experts as _fused_experts
    from mstar.utils.fused_moe.route import ROUTE_ALIGN_MAX_SLOTS, route_align
    from mstar.utils.fused_moe.runner import runs_per_pair

    _HAS_FUSED = True
except Exception as e:  # pragma: no cover -- exercised only when triton missing
    _fused_experts = None
    _HAS_FUSED = False
    logger.warning(f"Could not load fused MoE kernel: {e}")


class TopKRouter(nn.Module):
    """Softmax top-k router. This is the default router for all MoE blocks.

    See the module docstring for the router contract. This router is
    stateless. It ignores ``router_states``. It returns ``None`` for
    ``router_states_next``.

    Args:
        hidden_size: input hidden dimension.
        num_experts: total number of routed experts.
        num_experts_per_tok: number of experts each token is dispatched
            to (top-k).
        norm_topk_prob: if True, renormalize the top-k probabilities so
            they sum to 1.
        fused_softmax_topk: on CUDA, route through Triton kernels instead
            of softmax, ``torch.topk`` and the renormalize (see :meth:`route`).
            Equal probabilities go to the lower expert id, where ``torch.topk``
            may pick another; bf16 logits tie often, so a model opts in once it
            has checked how often its outputs diverge.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        norm_topk_prob: bool = True,
        fused_softmax_topk: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = num_experts_per_tok
        self.num_experts = num_experts
        self.norm_topk_prob = norm_topk_prob
        self.fused_softmax_topk = fused_softmax_topk
        self.weight = nn.Parameter(torch.zeros(num_experts, hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """
        Args:
            hidden_states: ``(tokens, hidden_size)`` router input.
            router_states: unused (stateless router); accepted for
                interface compatibility with stateful routers.

        Returns:
            routing_weights: ``(tokens, top_k)`` top-k probabilities
                (optionally renormalized).
            selected_experts: ``(tokens, top_k)`` int64 indices.
            router_states_next: always ``None`` (stateless).
        """
        routing_weights, router_indices, _ = self.route(hidden_states)
        return routing_weights, router_indices, None

    def route(
        self, hidden_states: torch.Tensor, align_w1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, "MoeAlignment | None"]:
        """The weights and experts, plus the block alignment when one kernel can do both.

        With ``fused_softmax_topk`` on CUDA, a batch of up to ``ROUTE_ALIGN_MAX_SLOTS``
        renormalized slots whose block can consume an alignment (it passes its
        ``gate_up_proj`` as ``align_w1``, and its flat batch) takes ``route_align``,
        unless ``fused_experts`` runs it as per-pair GEMVs, which read no alignment.
        Any other batch takes ``router_topk``, and with the flag off it's softmax,
        ``torch.topk`` and the renormalize.
        """
        fused = self.fused_softmax_topk and hidden_states.is_cuda
        tokens = hidden_states.shape[0]
        if (
            fused and _HAS_FUSED and align_w1 is not None and self.norm_topk_prob
            and tokens * self.top_k <= ROUTE_ALIGN_MAX_SLOTS
            and not runs_per_pair(hidden_states, align_w1, self.top_k)
        ):
            router_logits = F.linear(hidden_states, self.weight)
            # int: the kernel's block sizes are constants, and a compile that keeps the
            # token count symbolic specializes on it here, for at most these few counts
            tokens = int(tokens)
            return route_align(
                router_logits, self.top_k, moe_block_m(tokens, align_w1, self.top_k),
                router_logits.dtype, softmax=True,
            )
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        router_logits = F.linear(hidden_states, self.weight)
        if fused:
            from mstar.utils.fused_moe.decode import router_topk

            routing_weights, router_indices = router_topk(
                router_logits, None, self.top_k, 1.0, self.norm_topk_prob, softmax=True,
            )
            return routing_weights, router_indices, None
        router_logits = F.softmax(router_logits, dtype=torch.float, dim=-1)

        router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)

        routing_weights = router_top_value.to(router_logits.dtype)
        return routing_weights, router_indices, None


class NoAuxTcRouter(nn.Module):
    """DeepSeek-V3's ``noaux_tc`` router, groupless (``n_group=1``), as GLM-5.x routes.

    Sigmoid scores in fp32; each token's top-k by score + ``e_score_correction_bias``; weights
    are the unbiased scores of those experts, renormalized if ``norm_topk_prob``, times
    ``routed_scaling_factor``. Stateless (see the router contract above).
    """

    def __init__(
        self,
        hidden_size: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_routed_experts = n_routed_experts
        self.top_k = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob

        self.weight = nn.Parameter(torch.zeros(n_routed_experts, hidden_size))
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(n_routed_experts, dtype=torch.float32)
        )
        # fused_moe's router ops, from ``finalize_weights(topk_kernel=True)``: the decode
        # router (logits and top-k) for up to ``_route_rows`` tokens, its top-k program on
        # GEMM logits past them; both (..., bias, top_k, scale, renormalize) -> (weights, ids)
        self._route_op = None
        self._route_rows = 0
        self._topk_op = None
        # fp32 copy of ``weight``, built once by ``finalize_weights``: the
        # forward needs fp32 and the router never changes, so casting it once
        # per layer per step is pure waste. A plain attribute, not a buffer,
        # so model.to(bf16) cannot downcast it.
        self._weight_fp32: torch.Tensor | None = None

    def finalize_weights(self, topk_kernel: bool = False) -> None:
        """Cache the fp32 router weight; call after the weights are loaded. ``topk_kernel``
        routes CUDA tokens through fused_moe's router kernels, whose ids can differ from
        torch's at exact ties. Up to its MAX_ROUTER_TOKENS rows that is the decode router
        itself, the one a fused decode chain runs, so a block's gate and its decode kernels
        give the same weights bit for bit (a GEMM sums the logits in another order)."""
        self._weight_fp32 = self.weight.detach().float()
        self._route_op = self._topk_op = None
        if topk_kernel:
            from mstar.utils.fused_moe import decode  # registers the ops

            self._route_op, self._topk_op = decode.route_op, decode.router_topk
            self._route_rows = decode.MAX_ROUTER_TOKENS

    def forward(
        self, hidden_states: torch.Tensor, router_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        flat = hidden_states.reshape(-1, self.hidden_size)
        if self._route_op is not None and flat.is_cuda and flat.shape[0] <= self._route_rows:
            topk_weights, topk_ids = self._route_op(
                flat.contiguous(), self.weight, self.e_score_correction_bias, self.top_k,
                self.routed_scaling_factor, self.norm_topk_prob)
            return topk_weights, topk_ids, None
        # the engine's bf16 autocast would run F.linear in bf16 and round the logits
        with torch.autocast(flat.device.type, enabled=False):
            if _MM_OUT_DTYPE and flat.is_cuda and flat.dtype == self.weight.dtype == torch.bfloat16:
                # bf16 x bf16 products are exact in fp32: the fp32 router in another
                # summation order, without an fp32 copy of the tokens
                logits = torch.mm(flat, self.weight.t(), out_dtype=torch.float32)
            else:
                w = self._weight_fp32
                if w is None or w.device != self.weight.device:
                    w = self.weight.float()
                logits = F.linear(flat.float(), w)
        if self._topk_op is not None and logits.is_cuda:
            topk_weights, topk_ids = self._topk_op(
                logits, self.e_score_correction_bias, self.top_k, self.routed_scaling_factor,
                self.norm_topk_prob)
            return topk_weights, topk_ids, None
        scores = logits.sigmoid()  # (T, E)

        biased = scores + self.e_score_correction_bias.unsqueeze(0)
        topk_ids = torch.topk(biased, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_ids)

        if self.norm_topk_prob:
            # HF's 1e-20, as the fused kernel adds: it guards an all-zero top-k and rounds
            # away for any sum above 2^-42
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        if self.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * self.routed_scaling_factor

        return topk_weights, topk_ids, None


def dispatch_experts_fused(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    num_experts: int,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    skip_invalid: bool = False,
    lora: ExpertsLora | None = None,
    softcaps: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Naive per-expert dispatch using the fused HF checkpoint layout.

    Used as a fallback when the Triton fused-MoE kernel isn't available.
    Loops over the experts that received any tokens and runs SwiGLU per
    expert.

    Args:
        hidden_states: ``(tokens, hidden_size)``.
        gate_up_proj: ``(num_experts, 2 * moe_intermediate_size, hidden_size)``.
        down_proj: ``(num_experts, hidden_size, moe_intermediate_size)``.
        selected_experts: ``(tokens, top_k)`` int64.
        routing_weights: ``(tokens, top_k)`` float.
        skip_invalid: set when ``selected_experts`` may hold the sentinel
            ``num_experts`` (a padding row's, or another EP rank's expert);
            those slots contribute nothing.
        lora: per-request LoRA deltas on the experts, as ``fused_experts``
            adds them.
        softcaps: ``(gate, up)`` caps of the softcapped SwiGLU, as
            ``fused_experts`` takes them.
    """
    final_hidden_states = torch.zeros_like(hidden_states)

    with torch.no_grad():
        # one-hot mask over expert dim: (num_experts, top_k, tokens)
        num_classes = num_experts + 1 if skip_invalid else num_experts
        expert_mask = F.one_hot(selected_experts, num_classes=num_classes)
        # Drop the sentinel column so skipped slots never reach an expert.
        expert_mask = expert_mask[..., :num_experts].permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    top_k = selected_experts.shape[-1]
    for expert_idx_t in expert_hit:
        expert_idx = expert_idx_t[0]
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]

        gate_up = torch.mm(current_state, gate_up_proj[expert_idx].T)
        if lora is not None:
            # the (token, top-k) rows of fused_experts' caches these are
            gathered = token_idx * top_k + top_k_pos
            lora.gate_up_(current_state, gate_up, gathered=gathered)
        gate, up = gate_up.chunk(2, dim=-1)
        if softcaps is None:
            act = F.silu(gate) * up
        else:
            g, u = gate.float(), up.float()
            act = (softcaps[0] * torch.tanh(g / softcaps[0]) * torch.sigmoid(g)
                   * softcaps[1] * torch.tanh(u / softcaps[1])).to(gate.dtype)
        current_hidden_states = torch.mm(act, down_proj[expert_idx].T)
        if lora is not None:
            lora.down_(act, current_hidden_states, gathered=gathered)
        current_hidden_states = current_hidden_states * routing_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(
            0, token_idx, current_hidden_states.to(final_hidden_states.dtype),
        )

    return final_hidden_states


def _route(
    gate: nn.Module, flat: torch.Tensor, align_w1: torch.Tensor | None, router_states: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, "MoeAlignment | None"]:
    """``gate``'s output plus the alignment ``fused_experts`` would otherwise
    compute, which a :class:`TopKRouter` may give a block that passes ``align_w1``."""
    if type(gate) is TopKRouter:
        weights, experts, alignment = gate.route(flat, align_w1)
        return weights, experts, None, alignment
    return (*gate(flat, router_states), None)


def _sync_routing(
    comm_group: CommGroup,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make every rank use group rank 0's top-k. Expert parallelism only.

    Ranks compile the router separately, so a near-tie can resolve
    differently per rank; EP dispatch would then give a token more or fewer
    than k experts. Under tensor parallelism each rank runs all k slots on its
    slice of every expert, so a disagreement only mixes two experts' slices in
    one slot, and the all-reduce after the experts has the same shape either
    way: not worth an all-reduce per MoE layer. Both tensors travel in one fp32
    tensor, which holds expert ids below 2**24 and bf16/fp16/fp32 weights
    exactly. Other ranks send zeros, so the all-reduce is an exact broadcast; a
    plain ``dist.broadcast`` is not dynamo-traceable and would break the graph.
    """
    top_k = selected_experts.shape[-1]
    packed = torch.cat([selected_experts.float(), routing_weights.float()], dim=-1)
    if comm_group.rank != 0:
        packed = torch.zeros_like(packed)
    packed = comm_group.all_reduce(packed)
    return packed[:, top_k:].to(routing_weights.dtype), packed[:, :top_k].long()


class ExpertsLora:
    """One MoE layer's per-request expert deltas over this step, as ``fused_experts`` and
    ``dispatch_experts_fused`` add them: ``gate_up_`` onto the gate+up GEMM's output
    before the activation, ``down_`` onto the down GEMM's before the top-k sum, scaled by
    the routing weight as the base output is. Each row's factors are those ``rows``
    (``LoraLayerDelta.expert_rows``) address."""

    __slots__ = ("gate_up", "down", "rows")

    def __init__(self, gate_up: LoraLayerDelta | None, down: LoraLayerDelta | None, rows: ExpertRows):
        self.gate_up, self.down, self.rows = gate_up, down, rows

    def gate_up_(self, x: torch.Tensor, y: torch.Tensor, gathered: torch.Tensor | None = None) -> None:
        """``y [tokens * top_k, 2 * inter]`` += each row's gate and up deltas of ``x
        [tokens, hidden]``; with ``gathered``, ``x`` and ``y`` hold only those (token,
        top-k) rows, in that order (the naive dispatch's per-expert gather)."""
        if self.gate_up is not None:
            self._add(self.gate_up, x, y, self.rows.scale[:, None], gathered, top_k=self.rows.ids.shape[1])

    def down_(
        self, x: torch.Tensor, y: torch.Tensor, routing_weights: torch.Tensor | None = None,
        gathered: torch.Tensor | None = None,
    ) -> None:
        """``y [tokens * top_k, hidden]`` += each row's down delta of ``x [tokens * top_k,
        inter]``, times its routing weight when ``y`` already carries it (the fused
        kernel's); with ``gathered``, as in ``gate_up_``."""
        if self.down is None:
            return
        weight = self.rows.scale[:, None]
        if routing_weights is not None:
            weight = routing_weights.float() * weight
        self._add(self.down, x, y, weight, gathered, top_k=1)

    def _add(self, delta: LoraLayerDelta, x, y, weight, gathered, top_k: int) -> None:
        ids = self.rows.ids
        weight = weight.expand(ids.shape)
        if gathered is None:
            delta.grouped_(x, y, ids, weight.contiguous(), top_k, self.rows.alignment)
        else:
            delta.grouped_(x, y, ids.reshape(-1)[gathered], weight.reshape(-1)[gathered], 1)


class _LoraExperts(LoraBound):
    """Bound experts: the deltas on ``gate_up_proj`` and / or ``down_proj``
    (``lora_params``) join the dispatch, which adds them after each grouped GEMM: before
    the activation, and (routing-weighted) before the top-k sum and the all-reduce."""

    def _dispatch(self, hidden_states, routing_weights, selected_experts, skip_invalid, alignment=None):
        gate_up, down = self.lora_params.get("gate_up_proj"), self.lora_params.get("down_proj")
        bound = [d for d in (gate_up, down) if d is not None]
        rows = bound[0].expert_rows(selected_experts, bound[1:]) if bound else None
        lora = None if rows is None else ExpertsLora(gate_up, down, rows)
        return super()._dispatch(
            hidden_states, routing_weights, selected_experts, skip_invalid, alignment, lora=lora,
        )


class FusedExperts(nn.Module, LoraCapable):
    """The routed experts of one MoE layer and their dispatch: ``E`` SwiGLU MLPs stacked
    in the fused checkpoint layout, ``gate_up_proj (E_local, 2 * inter_local, hidden)``
    (gate rows, then up) and ``down_proj (E_local, hidden, inter_local)``.

    Over a tensor-parallel group every rank holds a slice of each expert's intermediate
    (``expert_parallel=False``); under expert parallelism it holds whole experts
    ``[expert_start, expert_start + num_local_experts)``. Either way ``forward`` returns
    this rank's partial sum, which the caller all-reduces.

    :meth:`_dispatch` runs the kernel on these parameters. A fused layer that calls the
    kernel on them directly (Command-A+'s ``fused_branches``) does not go through it.

    Each parameter is a LoRA target of its own (``lora_targets``), placed per expert by
    the stacked-shard ids its loaders take (``"gate:N"`` / ``"up:N"`` / ``"down:N"``).
    """

    lora_twin = _LoraExperts

    def __init__(
        self,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        comm_group: CommGroup | None = None,
        expert_parallel: bool = False,
        softcaps: tuple[float, float] | None = None,
        weight_format: Literal["nvfp4", "mxfp8"] | None = None,
    ) -> None:
        super().__init__()
        if weight_format not in (None, "nvfp4", "mxfp8"):
            raise ValueError(f"unsupported expert weight_format {weight_format!r}; expected None, 'nvfp4', or 'mxfp8'")
        group = comm_group or CommGroup.trivial()
        if weight_format is not None and (group.world_size > 1 or expert_parallel):
            raise NotImplementedError(
                f"FusedExperts(weight_format={weight_format!r}) does not yet support TP/EP "
                f"(world_size={group.world_size}, expert_parallel={expert_parallel})"
            )
        # ``(gate, up)`` caps of a softcapped SwiGLU (`fused_experts`), None for plain SwiGLU
        self.softcaps = softcaps
        self.weight_format = weight_format
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        if expert_parallel:
            self.num_local_experts = divide(num_experts, group.world_size)
            self.expert_start = group.rank * self.num_local_experts
            local_inter, self.inter_start = intermediate_size, 0
        else:
            self.num_local_experts, self.expert_start = num_experts, 0
            local_inter = divide(intermediate_size, group.world_size)
            self.inter_start = group.rank * local_inter
        e_local = self.num_local_experts
        if weight_format == "nvfp4":
            if hidden_size % 16 != 0 or local_inter % 16 != 0:
                raise ValueError(
                    f"nvfp4 experts require hidden_size ({hidden_size}) and local intermediate_size "
                    f"({local_inter}) to be divisible by 16"
                )
            self.gate_up_proj = nn.Parameter(
                torch.empty(e_local, 2 * local_inter, hidden_size // 2, dtype=torch.uint8), requires_grad=False,
            )
            self.gate_up_scale = nn.Parameter(
                torch.empty(e_local, 2 * local_inter, hidden_size // 16, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.gate_up_global_scale = nn.Parameter(
                torch.empty(e_local, dtype=torch.float32), requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(e_local, hidden_size, local_inter // 2, dtype=torch.uint8), requires_grad=False,
            )
            self.down_scale = nn.Parameter(
                torch.empty(e_local, hidden_size, local_inter // 16, dtype=torch.float8_e4m3fn), requires_grad=False,
            )
            self.down_global_scale = nn.Parameter(
                torch.empty(e_local, dtype=torch.float32), requires_grad=False,
            )
        elif weight_format == "mxfp8":
            if hidden_size % 32 != 0 or local_inter % 32 != 0:
                raise ValueError(
                    f"mxfp8 experts require hidden_size ({hidden_size}) and local intermediate_size "
                    f"({local_inter}) to be divisible by 32"
                )
            self.gate_up_proj = nn.Parameter(
                torch.empty(e_local, 2 * local_inter, hidden_size, dtype=torch.float8_e4m3fn), requires_grad=False,
            )
            self.gate_up_scale = nn.Parameter(
                torch.empty(e_local, 2 * local_inter, hidden_size // 32, dtype=torch.uint8), requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(e_local, hidden_size, local_inter, dtype=torch.float8_e4m3fn), requires_grad=False,
            )
            self.down_scale = nn.Parameter(
                torch.empty(e_local, hidden_size, local_inter // 32, dtype=torch.uint8), requires_grad=False,
            )
        else:
            self.gate_up_proj = nn.Parameter(torch.empty(e_local, 2 * local_inter, hidden_size))
            self.down_proj = nn.Parameter(torch.empty(e_local, hidden_size, local_inter))
        self._attach_weight_loaders()

    def quantized_tensors(self) -> dict[str, torch.dtype]:
        """Quantized weights and scales kept in their native dtypes across precision casts."""
        if self.weight_format == "nvfp4":
            return {
                "gate_up_proj": torch.uint8,
                "gate_up_scale": torch.float8_e4m3fn,
                "gate_up_global_scale": torch.float32,
                "down_proj": torch.uint8,
                "down_scale": torch.float8_e4m3fn,
                "down_global_scale": torch.float32,
            }
        if self.weight_format == "mxfp8":
            return {
                "gate_up_proj": torch.float8_e4m3fn,
                "gate_up_scale": torch.uint8,
                "down_proj": torch.float8_e4m3fn,
                "down_scale": torch.uint8,
            }
        return {}

    def _attach_weight_loaders(self) -> None:
        if self.weight_format is None:
            self.gate_up_proj.weight_loader = self._load_gate_up
            self.down_proj.weight_loader = self._load_down

    def _apply(self, fn, recurse=True):
        # new parameters (a dtype or device move, ``to_empty``) lose their loaders
        result = super()._apply(fn, recurse=recurse)
        self._attach_weight_loaders()
        return result

    def _parse_shard_id(
        self, loaded_shard_id: str | None, projections: tuple[str, ...],
    ) -> tuple[str, int | None]:
        """``"<proj>:N"`` -> ``(proj, local)``: ``local`` is this rank's index of
        expert ``N``, None if another EP rank's."""
        proj, _, expert = (loaded_shard_id or "").partition(":")
        if proj not in projections or not expert.isdigit() or int(expert) >= self.num_experts:
            raise ValueError(
                f"expert shard id {loaded_shard_id!r} is not '<{'|'.join(projections)}>:N' "
                f"with N in [0, {self.num_experts})"
            )
        local = int(expert) - self.expert_start
        return proj, (local if 0 <= local < self.num_local_experts else None)

    @staticmethod
    def _check_shape(loaded_shard_id: str, loaded_weight: torch.Tensor, expected: tuple[int, int]) -> None:
        if tuple(loaded_weight.shape) != expected:
            raise ValueError(f"expert {loaded_shard_id} shape {tuple(loaded_weight.shape)} != {expected}")

    def _load_gate_up(self, param, loaded_weight, loaded_shard_id=None):
        """One expert's ``gate_proj`` or ``up_proj`` (``"gate:N"`` / ``"up:N"``, ``N``
        the global expert), ``(inter, hidden)``: this rank's rows of it."""
        proj, local = self._parse_shard_id(loaded_shard_id, ("gate", "up"))
        if local is None:
            return
        self._check_shape(loaded_shard_id, loaded_weight, (self.intermediate_size, param.shape[2]))
        inter = param.shape[1] // 2
        offset = 0 if proj == "gate" else inter
        param.data[local, offset:offset + inter] = loaded_weight[self.inter_start:self.inter_start + inter]

    def _load_down(self, param, loaded_weight, loaded_shard_id=None):
        """One expert's ``down_proj`` (``"down:N"``), ``(hidden, inter)``: this rank's
        columns of it."""
        _, local = self._parse_shard_id(loaded_shard_id, ("down",))
        if local is None:
            return
        self._check_shape(loaded_shard_id, loaded_weight, (param.shape[1], self.intermediate_size))
        inter = param.shape[2]
        param.data[local] = loaded_weight[:, self.inter_start:self.inter_start + inter]

    def lora_targets(self) -> dict[str | None, LoraTarget]:
        """``gate_up_proj`` column-parallel over its gate and up slices, ``down_proj``
        row-parallel, both per expert; ``expert_split`` says which experts this rank holds
        when expert parallelism splits them."""
        split = None
        if self.num_local_experts != self.num_experts:
            split = (self.expert_start, self.num_local_experts)
        inter, experts = self.intermediate_size, self.num_experts
        return {
            "gate_up_proj": LoraTarget(
                in_features=self.hidden_size, out_slices=(inter, inter), parallel="column",
                slice_names=("gate", "up"), experts=experts, expert_split=split,
            ),
            "down_proj": LoraTarget(
                in_features=inter, out_slices=(self.hidden_size,), parallel="row",
                slice_names=("down",), experts=experts, expert_split=split,
            ),
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor,
        token_valid: torch.Tensor | None = None,
        alignment: "MoeAlignment | None" = None,
    ) -> torch.Tensor:
        """This rank's ``(tokens, hidden)`` share of the routing-weighted expert sum.

        ``selected_experts`` are global ids. ``token_valid`` (``(tokens,)`` bool) marks
        CUDA-graph padding rows False. Their slots, and under EP the slots routed to other
        ranks' experts, go to the local sentinel ``num_local_experts`` and reach no GEMM.
        Every shape is static, so this stays torch.compile and CUDA-graph safe.

        ``alignment`` is a :class:`TopKRouter`'s alignment of ``selected_experts`` against
        ``gate_up_proj`` (see :meth:`TopKRouter.route`), which the kernel then skips
        computing. It holds only while no slot moves to the sentinel: without
        ``token_valid``, with every expert local.
        """
        keep = None if token_valid is None else token_valid[:, None]
        if self.num_local_experts != self.num_experts:
            selected_experts = selected_experts - self.expert_start
            owned = (selected_experts >= 0) & (selected_experts < self.num_local_experts)
            keep = owned if keep is None else keep & owned
        if keep is not None:
            if alignment is not None:
                raise ValueError("an alignment of the router's experts is stale once slots move to the sentinel")
            selected_experts = torch.where(keep, selected_experts, self.num_local_experts)
            # skipped slots never reach a GEMM; zeroing their weight is belt-and-braces
            routing_weights = torch.where(keep, routing_weights, 0)
        return self._dispatch(hidden_states, routing_weights, selected_experts, keep is not None, alignment)

    def _dispatch(
        self,
        hidden_states: torch.Tensor,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor,
        skip_invalid: bool,
        alignment: "MoeAlignment | None" = None,
        lora: ExpertsLora | None = None,
    ) -> torch.Tensor:
        """The fused Triton kernel on a GPU, else the naive loop, over local ids, adding
        ``lora``'s deltas (the bound twin's) after each GEMM."""
        if self.weight_format is not None:
            if lora is not None:
                raise NotImplementedError(f"LoRA is not supported on {self.weight_format} quantized experts")
            if self.weight_format == "nvfp4":
                if _HAS_FUSED and hidden_states.is_cuda:
                    return _fused_experts_nvfp4(
                        hidden_states, self.gate_up_proj, self.gate_up_scale, self.gate_up_global_scale,
                        self.down_proj, self.down_scale, self.down_global_scale,
                        routing_weights, selected_experts, skip_invalid=skip_invalid, softcaps=self.softcaps,
                    )
                w13 = dequant_nvfp4(
                    self.gate_up_proj, self.gate_up_scale, self.gate_up_global_scale, dtype=hidden_states.dtype,
                )
                w2 = dequant_nvfp4(self.down_proj, self.down_scale, self.down_global_scale, dtype=hidden_states.dtype)
            else:
                if _HAS_FUSED and hidden_states.is_cuda:
                    return _fused_experts_mxfp8(
                        hidden_states, self.gate_up_proj, self.gate_up_scale, self.down_proj, self.down_scale,
                        routing_weights, selected_experts, skip_invalid=skip_invalid, softcaps=self.softcaps,
                    )
                w13 = dequant_mxfp8(self.gate_up_proj, self.gate_up_scale, dtype=hidden_states.dtype)
                w2 = dequant_mxfp8(self.down_proj, self.down_scale, dtype=hidden_states.dtype)
            return dispatch_experts_fused(
                hidden_states, w13, w2, self.num_local_experts,
                selected_experts, routing_weights, skip_invalid=skip_invalid, softcaps=self.softcaps,
            )
        if _HAS_FUSED and hidden_states.is_cuda:
            return _fused_experts(
                hidden_states, self.gate_up_proj, self.down_proj,
                routing_weights, selected_experts, skip_invalid=skip_invalid, alignment=alignment,
                lora=lora, softcaps=self.softcaps,
            )
        return dispatch_experts_fused(
            hidden_states, self.gate_up_proj, self.down_proj, self.num_local_experts,
            selected_experts, routing_weights, skip_invalid=skip_invalid, lora=lora, softcaps=self.softcaps,
        )


# GLM-5.2 (`_dispatch` and both loaders) and GLM-5.3-Flash (both loaders) still use these
# three - port them onto `FusedExperts` and delete them
def _dispatch(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    num_experts: int,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    skip_invalid: bool = False,
) -> torch.Tensor:
    """Pick fused-Triton if available, otherwise the naive loop."""
    if _HAS_FUSED and hidden_states.is_cuda:
        return _fused_experts(
            hidden_states, gate_up_proj, down_proj,
            routing_weights, selected_experts, skip_invalid=skip_invalid,
        )
    return dispatch_experts_fused(
        hidden_states, gate_up_proj, down_proj,
        num_experts, selected_experts, routing_weights, skip_invalid=skip_invalid,
    )


def _gate_up_weight_loader(
    tp_rank: int, tp_size: int, full_inter: int,
    param: nn.Parameter, loaded_weight: torch.Tensor,
    loaded_shard_id: int | str | None = None,
):
    """Load one expert's gate_proj or up_proj into the fused gate_up_proj param.

    ``loaded_shard_id`` is ``"gate:N"`` or ``"up:N"`` where N is the
    expert index.  ``loaded_weight`` shape is ``(inter, hidden)`` — a
    single expert's projection.  The TP rank's slice is taken and copied
    into the correct position in ``param`` which has shape
    ``(E, 2*shard_inter, hidden)``.
    """
    assert loaded_shard_id is not None
    kind, expert_str = loaded_shard_id.split(":")
    expert_idx = int(expert_str)
    shard_inter = divide(full_inter, tp_size)
    start = tp_rank * shard_inter
    tp_slice = loaded_weight[start:start + shard_inter, :]
    if kind == "gate":
        param.data[expert_idx, :shard_inter, :] = tp_slice
    else:
        param.data[expert_idx, shard_inter:, :] = tp_slice


def _down_proj_weight_loader(
    tp_rank: int, tp_size: int, full_inter: int,
    param: nn.Parameter, loaded_weight: torch.Tensor,
    loaded_shard_id: int | str | None = None,
):
    """Load one expert's down_proj into the fused down_proj param.

    ``loaded_shard_id`` is ``"down:N"``.  ``loaded_weight`` shape is
    ``(hidden, inter)``.  The TP rank's column slice is taken.
    """
    assert loaded_shard_id is not None
    expert_idx = int(loaded_shard_id.split(":")[1])
    shard_inter = divide(full_inter, tp_size)
    start = tp_rank * shard_inter
    param.data[expert_idx, :, :] = loaded_weight[:, start:start + shard_inter]


def _gate_up_fp8_weight_loader(
    tp_rank: int, tp_size: int, full_inter: int, row_unit: int,
    param: nn.Parameter, loaded_weight: torch.Tensor,
    loaded_shard_id: str | int | None = None,
):
    """:func:`_gate_up_weight_loader` for an fp8 block-scale checkpoint's experts (a stacked
    ``(E, 2 * rows, cols)`` uint8 param): one expert's gate or up weight, ``row_unit`` = 1, or its
    ``weight_scale_inv``, ``row_unit`` = the scale block's rows. The full tensor or this rank's slice."""
    assert loaded_shard_id is not None
    kind, expert_str = str(loaded_shard_id).split(":")
    expert_idx = int(expert_str)
    rows = divide(divide(full_inter, tp_size), row_unit)
    full_rows = divide(full_inter, row_unit)
    if loaded_weight.dtype == FP8_DTYPE:
        loaded_weight = loaded_weight.view(torch.uint8)
    if loaded_weight.shape[0] == full_rows:
        start = tp_rank * rows
        loaded_weight = loaded_weight[start:start + rows, :]
    elif loaded_weight.shape[0] != rows:
        raise ValueError(
            f"expert gate/up tensor has {loaded_weight.shape[0]} rows; expected "
            f"the full {full_rows} or the per-rank {rows}"
        )
    if kind == "gate":
        param.data[expert_idx, :rows, :] = loaded_weight
    else:
        param.data[expert_idx, rows:2 * rows, :] = loaded_weight


def _down_proj_fp8_weight_loader(
    tp_rank: int, tp_size: int, full_inter: int, col_unit: int,
    param: nn.Parameter, loaded_weight: torch.Tensor,
    loaded_shard_id: str | int | None = None,
):
    """Column (contraction-dim) sharding twin of :func:`_gate_up_fp8_weight_loader`."""
    assert loaded_shard_id is not None
    expert_idx = int(str(loaded_shard_id).split(":")[1])
    cols = divide(divide(full_inter, tp_size), col_unit)
    full_cols = divide(full_inter, col_unit)
    if loaded_weight.dtype == FP8_DTYPE:
        loaded_weight = loaded_weight.view(torch.uint8)
    if loaded_weight.shape[1] == full_cols:
        start = tp_rank * cols
        loaded_weight = loaded_weight[:, start:start + cols]
    elif loaded_weight.shape[1] != cols:
        raise ValueError(
            f"expert down tensor has {loaded_weight.shape[1]} cols; expected "
            f"the full {full_cols} or the per-rank {cols}"
        )
    param.data[expert_idx, :, :] = loaded_weight


class ParallelSparseMoeBlock(nn.Module):
    """Top-K sparse MoE over a tensor-parallel group, with an optional shared expert.

    The router is replicated, the experts (:class:`FusedExperts`) compute each rank's
    partial sum, and one all-reduce adds them up. With ``tp_size == 1`` there is no
    communication. With ``expert_parallel`` each rank holds whole experts instead of a
    slice of every expert, and :func:`_sync_routing` first makes every rank use rank 0's
    top-k.

    With a ``shared_expert`` (any ``hidden -> hidden`` module, a ``ParallelGatedMLP`` on
    the same group reducing its own output) the output is::

        out = routed(x) + sigmoid(shared_expert_gate(x)) * shared_expert(x)

    ``token_valid`` (``(tokens,)`` bool) marks padding rows False; they skip every
    routed-expert GEMM.

    ``reduce_results`` False skips the all-reduce and returns this rank's partial sum,
    for a caller that reduces it in a fused kernel; a shared expert must then return
    its partial too.

    ``track_expert_load`` (EP only, off by default, CUDA-graph safe) accumulates
    per-expert slot counts of the valid rows in the ``expert_load`` buffer; read and
    reset it with :meth:`pop_expert_load`.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        norm_topk_prob: bool = True,
        router: nn.Module | None = None,
        comm_group: CommGroup | None = None,
        shared_expert: nn.Module | None = None,
        expert_parallel: bool = False,
        track_expert_load: bool = False,
    ) -> None:
        super().__init__()
        if track_expert_load and not expert_parallel:
            raise ValueError("track_expert_load needs expert_parallel=True")
        self.comm_group = comm_group or CommGroup.trivial()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.expert_parallel = expert_parallel
        self.reduce_results = True

        self.gate = router if router is not None else TopKRouter(
            hidden_size=hidden_size,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            norm_topk_prob=norm_topk_prob,
        )
        self.experts = FusedExperts(
            num_experts=num_experts, hidden_size=hidden_size, intermediate_size=moe_intermediate_size,
            comm_group=self.comm_group, expert_parallel=expert_parallel,
        )
        self.shared_expert = shared_expert
        if shared_expert is not None:
            self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)
        self.track_expert_load = track_expert_load
        if track_expert_load:
            # Routing is replicated, so every rank counts every expert.
            self.register_buffer(
                "expert_load", torch.zeros(num_experts, dtype=torch.int64), persistent=False,
            )

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if self.track_expert_load:
            # to_empty leaves the buffer uninitialised.
            self.expert_load.zero_()
        return result

    def pop_expert_load(self) -> torch.Tensor:
        """Return per-expert slot counts since the last pop, and reset them.

        Shape ``(num_experts,)``; rank ``r`` owns ``[r*E_local, (r+1)*E_local)``.
        Syncs the device, so call it from eager code, never inside a forward.
        """
        counts = self.expert_load.to("cpu", copy=True)
        self.expert_load.zero_()
        return counts

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None = None,
        *,
        return_router_states: bool = False,
        token_valid: torch.Tensor | None = None,
    ):
        input_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        flat = hidden_states.view(-1, hidden_dim).contiguous()
        shared = None if self.shared_expert is None else self.shared_expert(flat)

        # the experts move slots to the sentinel under a mask or EP, and TP > 1 doesn't align
        can_align = token_valid is None and self.comm_group.world_size == 1 and self.experts.weight_format is None
        routing_weights, selected_experts, router_states_next, alignment = _route(
            self.gate, flat, self.experts.gate_up_proj if can_align else None, router_states,
        )
        if self.track_expert_load:
            ids = selected_experts.flatten()
            if token_valid is None:
                ones = torch.ones_like(ids, dtype=torch.int64)
            else:
                ones = token_valid[:, None].expand_as(selected_experts).flatten().to(torch.int64)
            self.expert_load.index_add_(0, ids, ones)
        if self.expert_parallel and self.comm_group.world_size > 1:
            routing_weights, selected_experts = _sync_routing(
                self.comm_group, routing_weights, selected_experts,
            )
        out = self.experts(flat, routing_weights, selected_experts, token_valid=token_valid, alignment=alignment)
        if self.comm_group.world_size > 1 and self.reduce_results:
            out = self.comm_group.all_reduce(out)
        if shared is not None:
            out = out + torch.sigmoid(self.shared_expert_gate(flat)) * shared
        out = out.view(input_shape)
        return (out, router_states_next) if return_router_states else out
