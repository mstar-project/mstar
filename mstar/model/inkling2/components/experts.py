"""Inkling 2's NVFP4 and MXFP8 routed experts (the computation the checkpoint requires: `fused_moe.nvfp4_mxfp8`).

One custom op runs vLLM's expert path (`mstar.utils.fused_moe.inkling2`). On Blackwell (the sm_100 family): the
router and top-k fused with quantizing the input into the expert layout, FlashInfer's TRT-LLM-gen block-scaled
GEMMs, and the SwiGLU fused with quantizing the down GEMM's input. On Hopper, which has no FP4 tensor cores, vLLM's
Hopper path: Humming's GEMMs (``humming-kernels``) on bf16 activations, so the activations are not quantized as the
checkpoint requires. Other devices are refused (`check_device`).

The loader fills the router's weights and the experts in the checkpoint's layout. `finalize` puts the experts in the
GEMMs' layout (on Blackwell rows shuffled and block scales swizzled, `nvfp4_mxfp8.expert_layout`; on Hopper repacked
for Humming) and loads the GEMM kernels, which must happen before any CUDA graph is captured.
"""

from __future__ import annotations

import importlib.util
from typing import Literal

import torch
from torch import nn

from mstar.platforms import current_platform
from mstar.utils.fused_moe.nvfp4_mxfp8 import check_expert_shapes, expert_layout

_PROJECTIONS = ("gate_up", "down")


def check_device(device: torch.device | str) -> None:
    """Raise unless the experts run on ``device``: a Blackwell (sm_100 family) GPU with the FlashInfer cubins their
    GEMMs are in, or a Hopper GPU with Humming. Called before the checkpoint loads."""
    device = torch.device(device)
    if device.type == "cuda" and current_platform.is_rocm():
        raise NotImplementedError("Inkling 2's NVFP4 / MXFP8 experts have no ROCm path yet")
    capability = current_platform.cuda_capability(device)
    if capability is None:
        raise NotImplementedError(
            f"Inkling 2's NVFP4 / MXFP8 experts run on NVIDIA Blackwell (sm_100 family) and Hopper GPUs, not on "
            f"{device}"
        )
    major, minor = capability
    if major == 10:
        from mstar.utils.fused_moe.inkling2.experts import check_cubins

        check_cubins(capability)
    elif major == 9:
        if importlib.util.find_spec("humming") is None:
            raise ImportError("Inkling 2's experts on Hopper run Humming's GEMMs: pip install 'mstar-ai[humming]'")
    else:
        raise NotImplementedError(
            f"Inkling 2's NVFP4 / MXFP8 experts run on Blackwell (sm_100 family) and Hopper GPUs; this GPU is "
            f"sm_{major}{minor}"
        )


class Inkling2Experts(nn.Module):
    """The router and routed experts of one layer with NVFP4 or MXFP8 weights: the router's bf16 ``gate_weight
    (E, hidden)`` and fp32 selection bias ``gate_bias (E,)``, ``gate_up_proj (E, 2 * inter, ·)`` with gate and up rows
    interleaved as the checkpoint stores them, ``down_proj (E, hidden, ·)``, their block scales of the same shapes
    and, for NVFP4, each projection's per-expert ``amax (E,)`` and ``denominator (1,)``. ``forward`` maps bf16
    ``(tokens, hidden)`` to the tokens' routing-weighted expert sums, and the tokens its ``padding`` marks to zeros,
    which no expert computes."""

    def __init__(
        self,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        route_scale: float,
        softcaps: tuple[float, float],
        weight_format: Literal["nvfp4", "mxfp8"],
    ) -> None:
        super().__init__()
        check_expert_shapes(weight_format, hidden_size, intermediate_size)
        self.weight_format = weight_format
        self.num_experts, self.top_k, self.route_scale, self.softcaps = num_experts, top_k, route_scale, softcaps
        nvfp4 = weight_format == "nvfp4"
        pack, block = (2, 16) if nvfp4 else (1, 32)
        weight_dtype = torch.uint8 if nvfp4 else torch.float8_e4m3fn
        scale_dtype = torch.float8_e4m3fn if nvfp4 else torch.uint8
        # each tensor's dtype, which precision casts keep; `finalize` records the ones it replaces
        self._dtypes: dict[str, torch.dtype] = {}

        def add(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            self.register_parameter(name, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))
            self._dtypes[name] = dtype

        add("gate_weight", (num_experts, hidden_size), torch.bfloat16)
        add("gate_bias", (num_experts,), torch.float32)
        for proj, (n, k) in zip(_PROJECTIONS, ((2 * intermediate_size, hidden_size),
                                               (hidden_size, intermediate_size)), strict=True):
            add(f"{proj}_proj", (num_experts, n, k // pack), weight_dtype)
            add(f"{proj}_scale", (num_experts, n, k // block), scale_dtype)
            if nvfp4:
                add(f"{proj}_amax", (num_experts,), torch.float32)
                add(f"{proj}_denominator", (1,), torch.float32)
        # the local experts' range, which both GPU paths route to
        self.register_buffer("expert_bounds", torch.empty(2, dtype=torch.int32), persistent=False)
        self._dtypes["expert_bounds"] = torch.int32
        # Blackwell's, set by `finalize`: the routing kernels' counters (they zero them again before returning) and
        # the GEMMs' unit output scales
        for name in ("counters", "counts", "ones"):
            self.register_buffer(name, None, persistent=False)
        # settled by `finalize`: the GPU's major compute capability and, on Hopper, the Humming experts and their key
        # for the op
        self._arch: int | None = None
        self._humming = None
        self._humming_key = -1

    def quantized_tensors(self) -> dict[str, torch.dtype]:
        """Every parameter and buffer, kept in its own dtype across precision casts."""
        return dict(self._dtypes)

    def _scales(self, proj: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.weight_format != "nvfp4":
            return None, None
        return getattr(self, f"{proj}_amax"), getattr(self, f"{proj}_denominator")

    def _set_buffer(self, name: str, value: torch.Tensor) -> None:
        setattr(self, name, value)
        self._dtypes[name] = value.dtype

    @torch.no_grad()
    def finalize(self) -> None:
        """Put the experts in the GEMMs' layout and load the GEMM kernels (on Hopper, repack the experts for
        Humming): once, after the weights load and before any CUDA graph is captured."""
        if self._arch is not None:
            raise RuntimeError("Inkling2Experts.finalize runs once: the layout it makes is not the checkpoint's")
        device = self.gate_up_proj.device
        check_device(device)
        self.expert_bounds.copy_(torch.tensor([0, self.num_experts], dtype=torch.int32))
        self._arch = current_platform.cuda_capability(device)[0]
        if self._arch == 10:
            # registers torch.ops.mstar.inkling2_moe
            from mstar.utils.fused_moe.inkling2.experts import NUM_COUNTERS, load_kernels

            self._set_buffer("counters", torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device))
            self._set_buffer("counts", torch.zeros(self.num_experts, dtype=torch.int32, device=device))
            self._set_buffer("ones", torch.ones(self.num_experts, dtype=torch.float32, device=device))
            for proj in _PROJECTIONS:
                weight, scale = getattr(self, f"{proj}_proj"), getattr(self, f"{proj}_scale")
                laid_weight, laid_scale = expert_layout(weight, scale)
                weight.copy_(laid_weight)
                scale.copy_(laid_scale)
                del laid_weight, laid_scale
            load_kernels((self.gate_up_proj, self.down_proj), (self.gate_up_scale, self.down_scale), self.top_k)
        else:
            self._repack_for_humming()

    def _repack_for_humming(self) -> None:
        # registers torch.ops.mstar.inkling2_moe_sm90
        from mstar.utils.fused_moe.inkling2.experts import HummingExperts, register_humming

        nvfp4 = self.weight_format == "nvfp4"
        weights, shapes = {}, []
        for name, proj in zip(("w13", "w2"), _PROJECTIONS, strict=True):
            w, s = getattr(self, f"{proj}_proj"), getattr(self, f"{proj}_scale")
            amax, denominator = self._scales(proj)
            weights[name] = (w, s, None if amax is None else amax / denominator)
            shapes.append((w.shape[1], w.shape[2] * (2 if nvfp4 else 1)))
        self._humming = HummingExperts(weights, tuple(shapes), nvfp4)
        self._humming_key = register_humming(self._humming)
        # Humming's weights and block scales replace the checkpoint's, so the experts are held once; theirs are its
        # own dtypes (int32 weights, an e8m0 MXFP8 scale), which precision casts keep as well
        for name, proj in zip(("w13", "w2"), _PROJECTIONS, strict=True):
            tensors = self._humming.tensors[name]
            for key, attr in (("weight", f"{proj}_proj"), ("weight_scale", f"{proj}_scale")):
                setattr(self, attr, nn.Parameter(tensors[key], requires_grad=False))
                self._dtypes[attr] = tensors[key].dtype

    def forward(self, hidden_states: torch.Tensor, padding: torch.Tensor | None = None) -> torch.Tensor:
        """``padding``: (tokens,) bool, the tokens of the rows that pad a step, or None for none."""
        if self._arch is None:
            raise RuntimeError("Inkling2Experts.finalize must run after the weights load, before the first forward")
        if self._arch == 9:
            return torch.ops.mstar.inkling2_moe_sm90(
                hidden_states, padding, self.gate_weight, self.gate_bias, self.expert_bounds, self._humming_key,
                self.top_k, self.route_scale, *self.softcaps,
            )
        return torch.ops.mstar.inkling2_moe(
            hidden_states, padding, self.gate_weight, self.gate_bias, self.counters, self.counts,
            self.expert_bounds, self.ones, self.gate_up_proj, self.gate_up_scale, self.down_proj, self.down_scale,
            *self._scales("gate_up"), *self._scales("down"), self.top_k, self.route_scale, *self.softcaps,
        )
