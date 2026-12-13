"""Inkling 2's image preprocessing, as transformers' ``Inkling2ImageProcessor`` does it (that processor needs a
newer transformers than the serving venv pins).

No resize: the image is padded on the right and bottom to whole 40-pixel tiles with -1 on the 0-255 scale,
normalized to ``(x - 127.5) / 127.5`` in fp32, and cut into one tile per language-model token in raster order.
A transparent image is composited onto an 8-pixel checkerboard of 204 and 153, not onto white.
"""

from __future__ import annotations

import math

import torch


def on_checkerboard(image: torch.Tensor) -> torch.Tensor:
    """uint8 ``[4, H, W]`` RGBA composited on the reference's checkerboard, as uint8 ``[3, H, W]``."""
    height, width = image.shape[-2:]
    rows = torch.arange(height)[:, None] // 8
    columns = torch.arange(width)[None, :] // 8
    background = torch.where((rows + columns) % 2 == 0, 204, 153)
    rgba = image.to(torch.int32)
    alpha = rgba[3:4]
    return ((rgba[:3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)


def image_tiles(
    image: torch.Tensor, tile: int, mean: float, std: float, rescale: float,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """uint8 ``[3, H, W]`` to fp32 tiles ``[rows * columns, tile, tile, 3]`` and the grid ``(rows, columns)``."""
    channels, height, width = image.shape
    rows, columns = math.ceil(height / tile), math.ceil(width / tile)
    padded = torch.full((channels, rows * tile, columns * tile), -1.0)
    padded[:, :height, :width] = image
    # the reference folds the rescale into the mean and std (fp32 tensors times a Python float)
    mean_t = torch.tensor([mean] * channels) * (1.0 / rescale)
    std_t = torch.tensor([std] * channels) * (1.0 / rescale)
    padded.sub_(mean_t[:, None, None]).div_(std_t[:, None, None])
    tiles = padded.reshape(channels, rows, tile, columns, tile).permute(1, 3, 2, 4, 0).flatten(0, 1)
    return tiles, (rows, columns)
