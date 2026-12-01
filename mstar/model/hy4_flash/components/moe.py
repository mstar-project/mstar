"""Hy4-flash's feed-forward blocks: layer 0's dense SwiGLU and LatentMoE, whose routed experts run in a narrower
latent space than the hidden states. Each block ends in its sandwich norm, which takes the block's TP partial and
reduces it in the norm's kernel."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide
from mstar.model.components.distributed import ParallelGatedMLP
from mstar.model.components.moe import NoAuxTcRouter
from mstar.model.components.norm import RMSNorm

try:
    from mstar.utils.fused_moe import fused_experts as _fused_experts

    _HAS_FUSED = True
except Exception:  # pragma: no cover -- triton missing
    _HAS_FUSED = False


def clamped_experts_reference(x, gate_up, down, topk_weights, topk_ids, limit: float) -> torch.Tensor:
    """The per-expert loop with the routed experts' SwiGLU clamp, as the reference runs it: the numerics anchor and
    the CPU path. ``topk_ids`` past the local experts contribute nothing."""
    out = torch.zeros_like(x)
    num_experts = gate_up.shape[0]
    for e in torch.unique(topk_ids).tolist():
        if e >= num_experts:
            continue
        token, slot = torch.where(topk_ids == e)
        g, u = F.linear(x[token], gate_up[e]).chunk(2, dim=-1)
        y = F.linear(F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit), down[e])
        out.index_add_(0, token, (y * topk_weights[token, slot, None]).to(out.dtype))
    return out


class LatentExperts(nn.Module):
    """The routed experts in their latent width, stacked as the checkpoint stores them: ``gate_up_proj (E, 2I, L)``
    (gate rows, then up) and ``down_proj (E, L, I)``. Split over the TP group by intermediate slice, or by whole
    experts under ``expert_parallel``; either way ``forward`` returns this rank's partial."""

    def __init__(self, num_experts: int, latent: int, inter: int, comm_group: CommGroup, expert_parallel: bool,
                 swiglu_limit: float):
        super().__init__()
        world, rank = comm_group.world_size, comm_group.rank
        self.num_experts, self.inter, self.swiglu_limit = num_experts, inter, swiglu_limit
        if expert_parallel:
            self.num_local = divide(num_experts, world)
            self.expert_start, local_inter, self.inter_start = rank * self.num_local, inter, 0
        else:
            self.num_local, self.expert_start = num_experts, 0
            local_inter = divide(inter, world)
            self.inter_start = rank * local_inter
        self.local_inter = local_inter
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_local, 2 * local_inter, latent), requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty(self.num_local, latent, local_inter), requires_grad=False)
        self._attach_loaders()

    def _attach_loaders(self) -> None:
        self.gate_up_proj.weight_loader = self._load_gate_up
        self.down_proj.weight_loader = self._load_down

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._attach_loaders()
        return result

    def _experts(self, loaded: torch.Tensor) -> torch.Tensor:
        """This rank's experts of the stacked tensor, which the read plan may have sliced already."""
        if loaded.shape[0] == self.num_experts:
            return loaded[self.expert_start:self.expert_start + self.num_local]
        if loaded.shape[0] != self.num_local:
            raise ValueError(f"stacked experts hold {loaded.shape[0]}, expected {self.num_experts}")
        return loaded

    def _load_gate_up(self, param, loaded: torch.Tensor) -> None:
        loaded = self._experts(loaded)
        latent = param.shape[2]
        if tuple(loaded.shape) != (self.num_local, 2 * self.inter, latent):
            raise ValueError(f"experts.gate_up_proj is {tuple(loaded.shape)} for this rank's experts, expected "
                             f"{(self.num_local, 2 * self.inter, latent)}")
        s, n = self.inter_start, self.local_inter
        param.data[:, :n].copy_(loaded[:, s:s + n])
        param.data[:, n:].copy_(loaded[:, self.inter + s:self.inter + s + n])

    def _load_down(self, param, loaded: torch.Tensor) -> None:
        loaded = self._experts(loaded)
        latent = param.shape[1]
        if tuple(loaded.shape) == (self.num_local, latent, self.inter) and self.inter != self.local_inter:
            loaded = loaded[:, :, self.inter_start:self.inter_start + self.local_inter]   # not sliced by the plan
        if tuple(loaded.shape) != (self.num_local, latent, self.local_inter):
            raise ValueError(f"experts.down_proj is {tuple(loaded.shape)} for this rank's experts, expected "
                             f"{(self.num_local, latent, self.local_inter)}")
        param.data.copy_(loaded)

    def forward(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                reference: bool = False) -> torch.Tensor:
        skip = self.num_local != self.num_experts
        if skip:
            local = topk_ids - self.expert_start
            owned = (local >= 0) & (local < self.num_local)
            topk_ids = torch.where(owned, local, self.num_local)
            topk_weights = torch.where(owned, topk_weights, 0)
        if _HAS_FUSED and x.is_cuda and not reference:
            return _fused_experts(x.contiguous(), self.gate_up_proj, self.down_proj, topk_weights, topk_ids,
                                  skip_invalid=skip, swiglu_limit=self.swiglu_limit)
        return clamped_experts_reference(x, self.gate_up_proj, self.down_proj, topk_weights, topk_ids,
                                         self.swiglu_limit)


class LatentMoE(nn.Module):
    """Router and shared expert on the full input, routed experts between ``pre_expert_proj`` (hidden -> latent)
    and ``post_expert_proj`` (latent -> hidden), and the block's sandwich norm ``combine_output_norm``, which reduces
    the TP partial: ``post`` is linear, so it applies to each rank's partial before the one reduction."""

    def __init__(self, config, comm_group: CommGroup | None = None):
        super().__init__()
        self.comm_group = comm_group or CommGroup.trivial()
        self.reference = not config.tuned_kernels
        hidden, latent = config.hidden_size, config.moe_hidden_size
        self.gate = NoAuxTcRouter(
            hidden_size=hidden, n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            routed_scaling_factor=config.routed_scaling_factor, norm_topk_prob=config.norm_topk_prob,
        )
        self.routed_expert_down_proj = nn.Linear(hidden, latent, bias=False)    # hidden -> latent
        self.routed_expert_up_proj = nn.Linear(latent, hidden, bias=False)      # latent -> hidden
        self.experts = LatentExperts(config.n_routed_experts, latent, config.moe_intermediate_size,
                                     self.comm_group, config.expert_parallel, config.swiglu_limit)
        self.shared_experts = ParallelGatedMLP(
            hidden_size=hidden, intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            comm_group=self.comm_group, activation=config.hidden_act, bias=False, reduce_results=False,
        )
        self.combine_output_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        # under EP each rank holds all of post's input for its experts, so `post` still sees a partial sum
        self.world = self.comm_group.world_size

    def process_weights_after_loading(self, device=None) -> None:
        # with the tuned kernels on the GPU, the routing (fp32 logits, biased top-16, renormalized weights) is a
        # cuBLAS fp32 GEMM and fused_moe's top-k program, ties to the lower expert. Not its split-K logits kernel:
        # on an fp32 weight that runs on CUDA cores, 12 us a layer at one row and 178 at 64 on a B300, where the GEMM
        # takes about 5 (with the top-k, a c64 decode step went 31.0 to 23.0 ms, c1 9.34 to 8.81)
        on_gpu = device is not None and torch.device(device).type == "cuda"
        self.gate.finalize_weights(topk_kernel=on_gpu and not self.reference, route_rows=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        topk_weights, topk_ids, _ = self.gate(x)
        routed = self.experts(self.routed_expert_down_proj(x), topk_weights, topk_ids, reference=self.reference)
        # post's GEMM adds the shared expert's output in its fp32 epilogue: one rounding to bf16 where the reference
        # rounds the product and the sum each, so closer to exact but not the reference's bits
        partial = torch.addmm(self.shared_experts(x), routed, self.routed_expert_up_proj.weight.t())
        return self.combine_output_norm(partial, self.comm_group if self.world > 1 else None)


class DenseMLP(ParallelGatedMLP):
    """Layer 0's SwiGLU and its sandwich norm ``post_fc2_norm``, which reduces the TP partial."""

    def __init__(self, config, comm_group: CommGroup | None = None):
        comm_group = comm_group or CommGroup.trivial()
        super().__init__(hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
                         comm_group=comm_group, activation=config.hidden_act, bias=False, reduce_results=False)
        self.comm_group = comm_group
        self.post_fc2_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        world = self.comm_group.world_size
        return self.post_fc2_norm(super().forward(x), self.comm_group if world > 1 else None)
