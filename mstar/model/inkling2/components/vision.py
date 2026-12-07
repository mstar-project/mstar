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

from mstar.model.components.qwen3_vit import bilinear_table_taps, vision_position_ids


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

    @classmethod
    def from_hf(cls, raw: dict) -> "Inkling2VisionConfig":
        v = raw["vision_config"]
        hidden = v["hidden_size"]
        return cls(
            hidden_size=hidden,
            num_layers=v["num_hidden_layers"],
            num_heads=v["num_attention_heads"],
            intermediate_size=v.get("intermediate_size") or int(hidden * v.get("mlp_ratio", 4.0)),
            layer_norm_eps=v.get("layer_norm_eps", 1e-5),
            patch_size=v["native_patch_size"],
            merge=v["adapter_merge_size"],
            posemb_grid=v["posemb_grid_size"],
            projection_hidden_dim=v["projection_hidden_dim"],
            projector_bias=v.get("projector_bias", False),
            text_hidden_size=v["text_hidden_size"],
            rope_theta=(v.get("rope_parameters") or {}).get("rope_theta", 10000.0),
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


def interpolation(grids: list[tuple[int, int]], side: int, merge: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``[patches, 4]`` gather indices into the ``side x side`` position table and their weights, bilinear with
    ``align_corners=False`` and edge padding, for each image's ``(h, w)`` patch grid in merge-block order."""
    indices, weights = [], []
    for h, w in grids:
        within = torch.arange(h * w)
        in_col, in_row = within % merge, (within // merge) % merge
        block_col = (within // (merge * merge)) % (w // merge)
        block_row = within // (merge * merge * (w // merge))
        row = (block_row * merge + in_row).float()
        col = (block_col * merge + in_col).float()
        i, wt = bilinear_table_taps((row + 0.5) * side / h - 0.5, (col + 0.5) * side / w - 0.5, side,
                                    zero_pad=False)
        indices.append(i)
        weights.append(wt)
    return torch.cat(indices), torch.cat(weights)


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


def _rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.view(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class VisionRotary(nn.Module):
    """Axial 2D rope over interleaved channel pairs: the width angles, then the height ones, each pair repeated."""

    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        spatial = head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial)),
                             persistent=False)

    def _apply(self, fn, recurse=True):
        # the engine's .to(bf16) would round the frequencies
        result = super()._apply(fn, recurse)
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq = self.inv_freq.float()
        return result

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions[..., None].float() * self.inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        cos = torch.cat([cos[:, 1], cos[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        sin = torch.cat([sin[:, 1], sin[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        return cos, sin


class VisionAttention(nn.Module):
    def __init__(self, config: Inkling2VisionConfig, layer: int, state_key: str):
        super().__init__()
        d = config.hidden_size
        self.heads, self.head_dim = config.num_heads, config.head_dim
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.layer, self.state_key, self.state = layer, state_key, None

    def bind_state(self, handles) -> None:
        self.state = handles[self.state_key]

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        tokens = x.shape[0]
        q = self.q_proj(x).view(tokens, self.heads, self.head_dim)
        k = self.k_proj(x).view(tokens, self.heads, self.head_dim)
        v = self.v_proj(x).view(tokens, self.heads, self.head_dim)
        c, s = cos[:, None].float(), sin[:, None].float()
        q = (q.float() * c + _rotate_pairwise(q.float()) * s).to(x.dtype)
        k = (k.float() * c + _rotate_pairwise(k.float()) * s).to(x.dtype)
        self.state.add(self.layer, k=k, v=v)
        out = self.state.read(self.layer, q)
        return self.out_proj(out.reshape(tokens, -1))


class VisionLayer(nn.Module):
    def __init__(self, config: Inkling2VisionConfig, layer: int, state_key: str):
        super().__init__()
        d = config.hidden_size
        self.ln_1 = nn.LayerNorm(d, eps=config.layer_norm_eps)
        self.self_attn = VisionAttention(config, layer, state_key)
        self.ls_1 = nn.Parameter(torch.ones(d))
        self.ln_2 = nn.LayerNorm(d, eps=config.layer_norm_eps)
        self.c_fc = nn.Linear(d, config.intermediate_size)
        self.c_proj = nn.Linear(config.intermediate_size, d)
        self.ls_2 = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.ls_1 * self.self_attn(self.ln_1(x), cos, sin)
        return x + self.ls_2 * self.c_proj(F.gelu(self.c_fc(self.ln_2(x))))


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
        self.rotary = VisionRotary(c.head_dim, c.rope_theta)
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
