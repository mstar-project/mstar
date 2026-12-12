# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 01aeb8a vllm/models/inkling2/nvidia/vision.py
"""Inkling2 vision encoder: a PE-Lang-style ViT with a 2x2 merge adapter.

Module names mirror the checkpoint, so `model.visual.<name>` loads into
`Inkling2VisionEncoder.<name>` unchanged, except that each layer's
`q_proj`/`k_proj`/`v_proj` load into one fused `qkv_proj`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from mstar.model.inkling2.ops.vision import (
    apply_rotary_qk_,
    embed_tokens,
    gather_patches,
    packed_attention,
    scaled_residual_norm_,
)

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
# The image processor's CLIP std (float32-rounded constants): pixels are first
# CLIP-normalized with it and rounded to bf16, then mapped to [-1, 1].
_PROCESSOR_CLIP_STD = (0.26862954, 0.2613026, 0.2757771)


# BF16 projections follow the reference on Hopper and Blackwell datacenter GPUs.
# As in ops/linear.py, the SM12x-specific GEMM has not been ported.
def _linear(in_features: int, out_features: int, bias: bool = True) -> nn.Linear:
    return nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16)


class VisionMetadata(NamedTuple):
    # int32 [T, 4] (y, x, height, width) in native patches; CLS: y = x = -1.
    meta: torch.Tensor
    # Per token row, its row in the patch embeddings (unused on CLS rows).
    patch_rows: torch.Tensor
    # Per native patch, the offset of its top-left pixel.
    pixel_offsets: torch.Tensor
    # Token rows in 2x2-merge order, for the adapter.
    pool_rows: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    lengths: list[int]  # host lengths for eager attention without a device read


class Inkling2VisionAttention(nn.Module):
    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        if num_heads <= 0 or width % (4 * num_heads):
            raise ValueError("Inkling vision needs a head width divisible by four for 2D RoPE")
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.qkv_proj = _linear(width, 3 * width)
        self.out_proj = _linear(width, width)

    def forward(self, hidden: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        qkv = self.qkv_proj(hidden)
        apply_rotary_qk_(qkv, metadata.meta, self.num_heads)
        out = packed_attention(
            qkv.view(-1, 3, self.num_heads, self.head_dim), metadata.cu_seqlens, metadata.max_seqlen, metadata.lengths
        )
        return self.out_proj(out.reshape(hidden.shape))


class Inkling2VisionMLP(nn.Module):
    def __init__(self, width: int, intermediate_size: int) -> None:
        super().__init__()
        self.c_fc = _linear(width, intermediate_size)
        self.c_proj = _linear(intermediate_size, width)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(hidden)))


class Inkling2VisionLayerScale(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width, dtype=torch.bfloat16))


class Inkling2VisionLayer(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        width, eps = config["hidden_size"], config["layer_norm_eps"]
        self.ln_1 = nn.LayerNorm(width, eps=eps, dtype=torch.bfloat16)
        self.self_attn = Inkling2VisionAttention(width, config["num_attention_heads"])
        self.ln_2 = nn.LayerNorm(width, eps=eps, dtype=torch.bfloat16)
        self.mlp = Inkling2VisionMLP(width, int(width * config["mlp_ratio"]))
        self.ls_1 = Inkling2VisionLayerScale(width)
        self.ls_2 = Inkling2VisionLayerScale(width)

    def forward(
        self,
        hidden: torch.Tensor,
        normed: torch.Tensor,
        metadata: VisionMetadata,
        next_norm: nn.LayerNorm | None,
    ) -> torch.Tensor | None:
        """Updates the residual `hidden` in place; `normed = ln_1(hidden)`.

        Returns `next_norm(hidden)` (the next layer's `ln_1`), if any.
        """
        attn = self.self_attn(normed, metadata)
        normed = scaled_residual_norm_(hidden, attn, self.ls_1.gamma, self.ln_2)
        mlp = self.mlp(normed)
        return scaled_residual_norm_(hidden, mlp, self.ls_2.gamma, next_norm)


class Inkling2VisionEmbeddings(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        width, grid = config["hidden_size"], config["posemb_grid_size"]
        self.patch_embedding = _linear(
            3 * config["native_patch_size"] ** 2, width, bias=False
        )
        self.position_embedding = nn.Parameter(
            torch.empty(grid * grid, width, dtype=torch.bfloat16)
        )
        self.class_embedding = nn.Parameter(torch.empty(width, dtype=torch.bfloat16))
        self.cls_position_embedding = nn.Parameter(
            torch.empty(width, dtype=torch.bfloat16)
        )


class Inkling2VisionBackbone(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.embeddings = Inkling2VisionEmbeddings(config)
        self.ln_pre = nn.LayerNorm(
            config["hidden_size"], eps=config["layer_norm_eps"], dtype=torch.bfloat16
        )
        self.layers = nn.ModuleList(
            Inkling2VisionLayer(config) for _ in range(config["num_hidden_layers"])
        )


class Inkling2VisionEncoder(nn.Module):
    """Maps raw `[N, 40, 40, 3]` bf16 pixel patches (-1 = padding) to decoder
    embeddings: a ViT with a CLS token per image, then a 2x2 merge projection to
    `text_hidden_size`. Runs replicated on every TP rank. Images are stills,
    so the `temporal_patch_size` frames of a patch are equal and their mean is
    the frame itself.
    """

    def __init__(self, config: Mapping[str, Any], text_hidden_size: int) -> None:
        super().__init__()
        self.patch_size = config["native_patch_size"]
        self.merge_size = config["adapter_merge_size"]
        self.posemb_grid_size = config["posemb_grid_size"]
        self.text_hidden_size = text_hidden_size
        self.backbone = Inkling2VisionBackbone(config)
        self.proj_in = _linear(
            self.merge_size**2 * config["hidden_size"],
            config["projection_hidden_dim"],
            bias=config["projector_bias"],
        )
        self.proj_out = _linear(
            config["projection_hidden_dim"],
            text_hidden_size,
            bias=config["projector_bias"],
        )

    def metadata(self, grid: Sequence[tuple[int, int, int]], device: torch.device) -> VisionMetadata:
        m, p, side = self.merge_size, self.patch_size, self.merge_size * self.patch_size
        frame = side * side * 3
        meta, patch_rows, offsets, pool_rows, lengths = [], [], [], [], []
        num_tokens = num_patches = num_pixels_rows = 0
        for _, h, w in grid:
            height, width = h * m, w * m
            y, x = np.divmod(np.arange(height * width, dtype=np.int64), width)
            image_meta = np.empty((height * width + 1, 4), np.int64)
            image_meta[0, :2] = -1
            image_meta[1:, 0], image_meta[1:, 1] = y, x
            image_meta[:, 2], image_meta[:, 3] = height, width
            meta.append(image_meta)
            rows = np.arange(height * width + 1, dtype=np.int64) + num_pixels_rows - 1
            rows[0] = 0
            patch_rows.append(rows)
            patch = num_patches + (y // m) * w + x // m
            offsets.append(patch * frame + (y % m) * (p * side * 3) + (x % m) * (p * 3))
            # [h, w, m, m] merge order of the rows after the CLS row.
            merged = (y // m) * (w * m * m) + (x // m) * (m * m) + (y % m) * m + x % m
            pool = np.empty(height * width, np.int64)
            pool[merged] = num_tokens + 1 + np.arange(height * width)
            pool_rows.append(pool)
            lengths.append(height * width + 1)
            num_tokens += height * width + 1
            num_patches += h * w
            num_pixels_rows += height * width
        cu_seqlens = np.cumsum([0, *lengths])
        parts = [
            np.concatenate(meta).ravel(),
            *map(np.concatenate, (patch_rows, offsets, pool_rows)),
            cu_seqlens,
        ]
        packed = np.concatenate(parts)
        if packed.max() >= 2**31:
            raise ValueError("Inkling vision metadata offsets must fit in int32")
        packed_t = torch.from_numpy(packed.astype(np.int32))
        if device.type == "cuda":
            packed_t = packed_t.pin_memory()
        packed_t = packed_t.to(device, non_blocking=True)
        sizes = [part.size for part in parts]
        meta_t, patch_rows_t, offsets_t, pool_t, cu_t = packed_t.split(sizes)
        # Same max_seqlen as the reference FA4 launch.
        max_seqlen = max(257, num_tokens - len(lengths) + 1)
        return VisionMetadata(
            meta_t.view(-1, 4), patch_rows_t, offsets_t, pool_t, cu_t, max_seqlen, lengths
        )

    def forward(self, pixels: torch.Tensor, grid: Sequence[tuple[int, int, int]]) -> torch.Tensor:
        """One output row per merged raw RGB patch. The temporal coordinate of a still image is one."""
        side = self.patch_size * self.merge_size
        if pixels.dtype != torch.bfloat16 or pixels.ndim != 4 or pixels.shape[1:] != (side, side, 3):
            raise ValueError(f"Inkling vision expects bf16 RGB patches [N, {side}, {side}, 3]")
        if not grid or any(t != 1 or h < 1 or w < 1 for t, h, w in grid):
            raise ValueError("Inkling vision expects nonempty still-image grids (1, height, width)")
        if sum(h * w for _, h, w in grid) != pixels.shape[0]:
            raise ValueError("Inkling vision patch count does not match the merged grids")
        return self.encode(pixels, self.metadata(grid, pixels.device))

    def encode(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        """Encodes packed patches with fixed-shape (CUDA-graphable) kernels."""
        backbone = self.backbone
        embeddings = backbone.embeddings
        patches = gather_patches(
            pixels.contiguous(),
            metadata.pixel_offsets,
            self.patch_size,
            _CLIP_MEAN,
            _PROCESSOR_CLIP_STD,
            _CLIP_STD,
        )
        g = self.posemb_grid_size
        hidden, normed = embed_tokens(
            embeddings.patch_embedding(patches),
            metadata.patch_rows,
            embeddings.position_embedding.view(g, g, -1),
            metadata.meta,
            embeddings.class_embedding,
            embeddings.cls_position_embedding,
            backbone.ln_pre,
            backbone.layers[0].ln_1,
        )
        layers = backbone.layers
        for i, layer in enumerate(layers):
            next_norm = layers[i + 1].ln_1 if i + 1 < len(layers) else None
            normed = layer(hidden, normed, metadata, next_norm)
        pooled = hidden.index_select(0, metadata.pool_rows)
        pooled = pooled.view(-1, self.merge_size**2 * hidden.shape[-1])
        return self.proj_out(F.gelu(self.proj_in(pooled)))

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load a complete vision tower, with or without the checkpoint's ``model.visual.`` prefix."""
        params = dict(self.named_parameters())
        targets = {}
        for name, param in params.items():
            if ".self_attn.qkv_proj." in name:
                for part, view in zip(("q_proj", "k_proj", "v_proj"), param.chunk(3), strict=True):
                    targets[name.replace("qkv_proj", part)] = view
            else:
                targets[name] = param
        for key, weight in weights:
            name = key.removeprefix(_VISUAL)
            if name not in targets:
                raise ValueError(f"unexpected or duplicate vision tensor {key}")
            target = targets.pop(name)
            if weight.shape != target.shape:
                raise ValueError(f"vision tensor {key} has shape {weight.shape}, expected {target.shape}")
            target.copy_(weight)
        if targets:
            raise ValueError(f"missing vision tensors: {sorted(targets)}")
        return set(params)


_VISUAL = "model.visual."


def load_vision_weights(
    encoder: Inkling2VisionEncoder, path: str | Path, device: torch.device | str = "cpu",
) -> set[str]:
    """Read only the visual tensors, including when text and vision share a shard."""
    def tensors():
        files = sorted(Path(path).glob("model*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no model*.safetensors under {path}")
        for file in files:
            with safe_open(str(file), framework="pt", device=str(device)) as handle:
                for name in handle.keys():
                    if name.startswith(_VISUAL):
                        yield name, handle.get_tensor(name)

    return encoder.load_weights(tensors())
