"""Inkling 2's vision tower: a ViT over 20-pixel patches with a class token per image, and a merger that
folds each 2 x 2 block of patches into one language-model token.

The processor cuts each image into 40-pixel tiles, one per language-model token, padding the image to whole
tiles (no resize). The tower embeds each tile's four 20-pixel patches, adds a learned 32 x 32 position table
resampled bilinearly (``align_corners=False``) to the image's patch grid, and puts a class token in front of
each image. Its 23 pre-norm blocks attend bidirectionally within one image, with axial 2D rotary embeddings
over interleaved channel pairs: a patch at (row, col) rotates by (row + 1, col + 1), the class token by
(0, 0). The merger drops the class tokens and maps each tile's four patch states to the language model's width.

Ported from transformers' ``modeling_inkling2.py`` (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from mstar.model.components.diffusion.rope import rotate_pairs
from mstar.model.components.qwen3_vit import (
    VisionAttention,
    VisionMLP,
    VisionRotaryEmbedding,
    vision_position_ids,
)


@dataclass(frozen=True)
class Inkling2VisionConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    layer_norm_eps: float
    patch_size: int
    merge: int
    posemb_grid: int
    projection_hidden_dim: int
    projector_bias: bool
    text_hidden_size: int
    rope_theta: float
    num_channels: int = 3
    # the shared ViT blocks' activation (`qwen3_vit.VisionMLP`): exact GELU, as the reference's
    hidden_act: str = "gelu"

    @classmethod
    def from_hf(cls, raw: dict) -> "Inkling2VisionConfig":
        """``config.json``'s ``vision_config``. A field it leaves out takes the reference config's default
        (transformers' ``Inkling2VisionConfig``: the checkpoint omits ``intermediate_size`` and the rope, which
        default to ``hidden_size * mlp_ratio`` and an axial rope of theta 10000); a field that selects a variant
        must name the one the port implements, and the projector's output must be the text model's width."""
        v = raw.get("vision_config")
        if not isinstance(v, dict):
            raise ValueError("Inkling 2 needs a vision_config object in config.json")
        if v.get("model_type", "inkling2_vision") != "inkling2_vision":
            raise ValueError(f"vision_config.model_type is {v['model_type']!r}; the port implements inkling2_vision")
        for key, want in (("hidden_act", "gelu"), ("num_channels", 3)):
            if v.get(key, want) != want:
                raise ValueError(f"vision_config.{key} is {v[key]!r}; the port implements {want!r} only")
        rope = v.get("rope_parameters")
        if rope is None:
            rope = {}
        if not isinstance(rope, dict):
            raise ValueError(f"vision_config.rope_parameters must be an object, got {type(rope).__name__}")
        # the reference reads a legacy "type", and maps "default" to its axial rope
        rope_type = rope.get("rope_type", rope.get("type", "axial"))
        if rope_type not in ("axial", "default"):
            raise ValueError(f"vision_config.rope_parameters.rope_type is {rope_type!r}; the port implements the "
                             "axial rope only")
        hidden = v.get("hidden_size", 1024)
        text_hidden = raw.get("text_config", {}).get("hidden_size")
        out = v.get("text_hidden_size", 4608)
        if text_hidden is not None and out != text_hidden:
            raise ValueError(f"vision_config.text_hidden_size is {out}, and the text model's hidden size {text_hidden}")
        patch_size = v.get("patch_size", v.get("native_patch_size", 20))
        merge = v.get("spatial_merge_size", v.get("adapter_merge_size", 2))
        if any(type(s) is not int or s < 1 for s in (patch_size, merge)):
            raise ValueError(f"vision_config patch_size ({patch_size!r}) and merge ({merge!r}) must be positive ints")
        return cls(
            hidden_size=hidden,
            num_layers=v.get("num_hidden_layers", 23),
            num_heads=v.get("num_attention_heads", 16),
            intermediate_size=v.get("intermediate_size") or int(hidden * v.get("mlp_ratio", 4.0)),
            layer_norm_eps=v.get("layer_norm_eps", 1e-5),
            # the canonical names save_pretrained writes, or their aliases (the reference's attribute_map)
            patch_size=patch_size,
            merge=merge,
            posemb_grid=v.get("posemb_grid_size", 32),
            projection_hidden_dim=v.get("projection_hidden_dim", 4096),
            projector_bias=v.get("projector_bias", False),
            text_hidden_size=out,
            # a top-level rope_theta, as the reference moves it into rope_parameters
            rope_theta=rope.get("rope_theta", v.get("rope_theta", 10000.0)),
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def spatial_merge_size(self) -> int:
        return self.merge

    @property
    def tile(self) -> int:
        """Pixels per side of one language-model token's tile."""
        return self.patch_size * self.merge


def rotary_positions(grids: list[tuple[int, int]], merge: int) -> torch.Tensor:
    """``[tokens, 2]`` (row, col) rotary positions of every image's class token, then its patches in merge-block
    order: (0, 0) for the class token and 1-indexed for patches."""
    out = []
    for h, w in grids:
        out.append(torch.zeros(1, 2, dtype=torch.long))
        out.append(vision_position_ids([(1, h, w)], merge) + 1)
    return torch.cat(out)


def patch_rows(segments: list[int]) -> torch.Tensor:
    """The patch rows of a step whose images take ``segments`` rows each, a class token first: every row but each
    image's first."""
    is_patch = torch.ones(sum(segments), dtype=torch.bool)
    starts = torch.tensor([0, *segments[:-1]]).cumsum(0)
    is_patch[starts] = False
    return is_patch.nonzero().squeeze(1)


class PairedRotaryEmbedding(VisionRotaryEmbedding):
    """The shared axial 2D rope, laid out for adjacent channel pairs: the width angles, then the height ones, each
    repeated for its pair."""

    @staticmethod
    def _recompose(freq: torch.Tensor) -> torch.Tensor:
        return torch.cat([freq[:, 1], freq[:, 0]], dim=-1).repeat_interleave(2, dim=-1)


class PairedRopeAttention(VisionAttention):
    """The shared ViT attention (q, k and v one GEMM, the image's segment through the node's state array), with
    Inkling's rope, which rotates adjacent channel pairs rather than halves."""

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        return rotate_pairs(x)


class VisionLayer(nn.Module):
    """The shared ViT block's attention and MLP (`qwen3_vit`), pre-norm, each output scaled per channel (the
    checkpoint's layer scale) before its residual."""

    def __init__(self, config: Inkling2VisionConfig, layer: int, state_key: str):
        super().__init__()
        d = config.hidden_size
        self.ln_1 = nn.LayerNorm(d, eps=config.layer_norm_eps)
        # the segment goes through the node's state array; attn_key names no resource it uses
        self.self_attn = PairedRopeAttention(config, attn_key=state_key, array=state_key, layer=layer)
        self.ls_1 = nn.Parameter(torch.ones(d))
        self.ln_2 = nn.LayerNorm(d, eps=config.layer_norm_eps)
        self.mlp = VisionMLP(config)
        self.ls_2 = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.ls_1 * self.self_attn(self.ln_1(x), cos, sin)
        return x + self.ls_2 * self.mlp(self.ln_2(x))


class Inkling2VisionTower(nn.Module):
    """Tiles ``[tokens, tile, tile, channels]`` (one per language-model token, pixels in [-1, 1]) to
    language-model embeddings ``[tokens, text_hidden_size]``, in the three parts `PackedBlockLoopEncoder`
    runs: ``embed`` and ``project`` eagerly around ``encode``, the block loop, which a step replays captured.

    The block loop's rows are every image's class token, then its patches; ``patch_index`` names the patch
    rows. Every tensor but ``patch_index`` packs by concatenation over a step's images, and the node builds
    ``patch_index`` over the packed step."""

    def __init__(self, config: Inkling2VisionConfig, state_key: str):
        super().__init__()
        c = self.config = config
        d = c.hidden_size
        self.patch_embedding = nn.Linear(c.num_channels * c.patch_size ** 2, d, bias=False)
        self.position_embedding = nn.Parameter(torch.zeros(c.posemb_grid ** 2, d))
        self.class_embedding = nn.Parameter(torch.zeros(d))
        self.cls_position_embedding = nn.Parameter(torch.zeros(d))
        self.ln_pre = nn.LayerNorm(d, eps=c.layer_norm_eps)
        self.rotary = PairedRotaryEmbedding(c, keep_fp32=True)
        self.layers = nn.ModuleList(VisionLayer(c, i, state_key) for i in range(c.num_layers))
        self.proj_in = nn.Linear(c.merge ** 2 * d, c.projection_hidden_dim, bias=c.projector_bias)
        self.proj_out = nn.Linear(c.projection_hidden_dim, c.text_hidden_size, bias=c.projector_bias)

    def embed(
        self, pixel_values: torch.Tensor, interp_indices: torch.Tensor, interp_weights: torch.Tensor,
        positions: torch.Tensor, patch_index: torch.Tensor, **_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The block loop's input rows ``[rows, hidden]`` and their rotary cos and sin ``[rows, head_dim]``,
        fp32."""
        c = self.config
        m, p = c.merge, c.patch_size
        patches = pixel_values.reshape(-1, m, p, m, p, c.num_channels).transpose(2, 3)
        embed = self.patch_embedding
        x = embed(patches.reshape(-1, embed.in_features).to(embed.weight.dtype))
        # the reference weighs the bf16 table by fp32 weights, and casts the sum
        pos = (self.position_embedding[interp_indices] * interp_weights[:, :, None]).sum(1)
        x = x + pos.to(x.dtype)
        cls = (self.class_embedding + self.cls_position_embedding).to(x.dtype)
        rows = cls.expand(positions.shape[0], -1).index_copy(0, patch_index, x)
        cos, sin = self.rotary(positions)
        return self.ln_pre(rows), cos, sin

    def encode(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """The block loop. A replay hands it fp32 buffers (`VisionEncoderSubmodule.BLOCK_LOOP_DTYPE`), which keep
        the rotary exact; the rows go back to the layers' dtype, which they were made in."""
        x = hidden.to(self.ln_pre.weight.dtype)
        cos, sin = cos.float(), sin.float()
        for layer in self.layers:
            x = layer(x, cos, sin)
        return x

    def project(self, encoded: torch.Tensor, patch_index: torch.Tensor, **_: torch.Tensor) -> torch.Tensor:
        """The patch rows, each tile's ``merge * merge`` folded into one language-model token."""
        merged = encoded[patch_index].reshape(-1, self.config.merge ** 2 * encoded.shape[-1])
        return self.proj_out(F.gelu(self.proj_in(merged)))
