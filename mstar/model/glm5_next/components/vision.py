"""GLM-5.3-Flash's vision tower: a 24-block ViT over packed patches, a 2x2 patch merge and the SwiGLU projector
onto the LLM's width.

Ported from transformers' ``modeling_glm5_next.py`` (Apache-2.0). The patch embedding, the axial 2D rope and the
ragged attention are the shared Qwen3-VL family's (``components.qwen3_vit``); this tower adds RMSNorm blocks with QK
norm, SwiGLU MLPs clamped at ``swiglu_limit``, and no learned position table.

Images arrive packed: ``pixel_values`` is ``[total_patches, C * T * P * P]`` in spatial-merge-block order, as the
checkpoint's processor patchifies them, and ``position_ids`` gives each patch's ``(h, w)``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.model.components.norm import RMSNorm
from mstar.model.components.qwen3_vit import VisionAttention, VisionPatchEmbed, VisionRotaryEmbedding
from mstar.model.glm5_next.config import VISION_TOKENS, Glm5NextVisionConfig
from mstar.model.keys import VISION_ATTN


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """``silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)``, the checkpoint's clamped SwiGLU."""
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


class Glm5NextVisionMLP(nn.Module):
    def __init__(self, config: Glm5NextVisionConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.limit = config.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(clamped_swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class Glm5NextVisionAttention(VisionAttention):
    """The shared ragged attention with an RMSNorm over each head of q and k, through ``VISION_TOKENS`` at
    ``layer``."""

    def __init__(self, config: Glm5NextVisionConfig, attn_key: str, layer: int):
        super().__init__(config, attn_key, array=VISION_TOKENS, layer=layer)
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def norm_qk(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_norm(q), self.k_norm(k)


class Glm5NextVisionBlock(nn.Module):
    def __init__(self, config: Glm5NextVisionConfig, attn_key: str, layer: int):
        super().__init__()
        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = Glm5NextVisionAttention(config, attn_key, layer)
        self.mlp = Glm5NextVisionMLP(config)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cos, sin)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Glm5NextPatchMerge(nn.Conv2d):
    """The ``m x m`` patch merge, a conv whose kernel is its stride, run as the one GEMM it is: each block of
    ``m * m`` consecutive patches (the processor's block-major order) to one ``out_hidden_size`` row. Its
    parameters are the conv's, so the checkpoint loads as is."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.kernel_size[0]
        # [blocks, m, m, C] -> [blocks, C * m * m], the conv weight's (C, kh, kw) order
        blocks = x.view(-1, m, m, self.in_channels).permute(0, 3, 1, 2).reshape(-1, self.in_channels * m * m)
        return F.linear(blocks, self.weight.view(self.out_channels, -1), self.bias)


class Glm5NextVisionProjector(nn.Module):
    """The patch merger: a linear, LayerNorm and GELU, then a clamped SwiGLU at the LLM's width."""

    def __init__(self, config: Glm5NextVisionConfig):
        super().__init__()
        dim, inner = config.out_hidden_size, config.projection_intermediate_size
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.up_proj = nn.Linear(dim, inner, bias=False)
        self.down_proj = nn.Linear(inner, dim, bias=False)
        self.limit = config.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.post_projection_norm(self.proj(x)))
        return self.down_proj(clamped_swiglu(self.gate_proj(x), self.up_proj(x), self.limit))


class Glm5NextVisionModel(nn.Module):
    """``[total_patches, C * T * P * P]`` in, ``[total_patches / m ** 2, out_hidden_size]`` out, as the three stages
    `PackedBlockLoopEncoder` runs: ``embed``, the block loop ``encode``, and ``project``."""

    def __init__(self, config: Glm5NextVisionConfig):
        super().__init__()
        self.config = config
        self.patch_embed = VisionPatchEmbed(config)
        # its frequencies stay fp32 through the engine's cast of the module
        self.rotary_pos_emb = VisionRotaryEmbedding(config, keep_fp32=True)
        self.blocks = nn.ModuleList(Glm5NextVisionBlock(config, VISION_ATTN, layer) for layer in range(config.depth))
        self.post_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        m = config.spatial_merge_size
        self.downsample = Glm5NextPatchMerge(config.hidden_size, config.out_hidden_size, kernel_size=m, stride=m)
        self.merger = Glm5NextVisionProjector(config)

    def forward(self, pixel_values: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        hidden, cos, sin = self.embed(pixel_values, position_ids)
        return self.project(self.encode(hidden, cos, sin))

    def embed(
        self, pixel_values: torch.Tensor, position_ids: torch.Tensor, **_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The patch embedding and each patch's rope, in the hidden states' dtype (which the captured block loop's
        buffers hold); the blocks apply it in fp32."""
        hidden = self.patch_embed(pixel_values)
        cos, sin = self.rotary_pos_emb(position_ids)
        return hidden, cos.to(hidden.dtype), sin.to(hidden.dtype)

    def encode(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """The block loop, ``[patches, hidden]`` in and out: the part a captured region holds."""
        for block in self.blocks:
            hidden = block(hidden, cos, sin)
        return hidden

    def project(self, hidden: torch.Tensor, **_: torch.Tensor) -> torch.Tensor:
        """The final norm, the patch merge and the projector: one LLM-width row per ``m ** 2`` patches."""
        return self.merger(self.downsample(self.post_layernorm(hidden)))

    def load_weights(self, weights, prefix: str) -> set[str]:
        """Copy the checkpoint's tensors under ``prefix`` in; returns the parameter names loaded. The checkpoint
        stores the fused qkv as this tower does, so every name maps one to one."""
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if not name.startswith(prefix):
                continue
            local = name[len(prefix):]
            param = params.get(local)
            if param is None:
                raise KeyError(f"GLM-5.3-Flash's vision tower has no parameter for checkpoint tensor {name!r}")
            if param.shape != tensor.shape:
                raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)}, tower {tuple(param.shape)}")
            with torch.no_grad():
                param.copy_(tensor.to(param.dtype))
            loaded.add(local)
        return loaded
