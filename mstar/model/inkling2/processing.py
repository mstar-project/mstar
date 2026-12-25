"""Inkling 2's image preprocessing, as transformers' ``Inkling2ImageProcessor`` does it (that processor needs a
newer transformers than the serving venv pins).

No resize: the image is padded on the right and bottom to whole 40-pixel tiles with -1 on the 0-255 scale,
normalized to ``(x - 127.5) / 127.5`` in fp32, and cut into one tile per language-model token in raster order.
A transparent image is composited onto an 8-pixel checkerboard of 204 and 153, not onto white.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from mstar.model.inkling2.prompt import IMAGE_MARKER_ID, IMAGE_SLOT_ID
from mstar.model.media_limits import IMAGE_FORMATS, check_image_size

# 8192 merged patches are 75 MiB of bf16 pixels and 32768 native patches, plus one CLS per image.
MAX_IMAGE_TOKENS = 8192
# Seven images of that size, since a chat sends its earlier images again. The request's pixel limit
# (`media_limits.max_image_pixels`) stops ordinary photos at about the same count, and this one stops thin images,
# which take a token for 40 pixels. The tower runs a request's images in one step, so more of them would need a smaller
# KV pool on an 80 GB GPU.
MAX_REQUEST_IMAGE_TOKENS = 7 * MAX_IMAGE_TOKENS


def image_tokens(height: int, width: int, tile: int) -> int:
    """The tokens an image takes, one per whole or partly filled tile, refused over ``MAX_IMAGE_TOKENS``."""
    tokens = math.ceil(height / tile) * math.ceil(width / tile)
    if tokens > MAX_IMAGE_TOKENS:
        raise ValueError(f"Inkling 2 accepts at most {MAX_IMAGE_TOKENS} tokens per image, and this one takes {tokens}")
    return tokens


def check_image_header(filepath: str, tile: int) -> None:
    """Refuse a file whose header alone puts it over the token limit, before its pixels are decoded."""
    from PIL import Image

    # an unreadable file and one over the pixel limit keep their own errors
    check_image_size(filepath)
    with Image.open(filepath, formats=IMAGE_FORMATS) as image:
        width, height = image.size
    image_tokens(height, width, tile)


def load_image_settings(local_dir: str | Path, tokenizer, tile: int) -> dict[str, float | int]:
    """Validate ``config.json`` and ``processor_config.json`` against the image framing and tiling math, and return
    the tile size and normalization constants ``image_tiles`` takes."""
    root = Path(local_dir)
    raw = json.loads((root / "config.json").read_text())
    if raw.get("image_token_id", IMAGE_SLOT_ID) != IMAGE_SLOT_ID:
        raise ValueError(f"Inkling 2 expects image_token_id {IMAGE_SLOT_ID}")
    path = root / "processor_config.json"
    settings = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(settings, dict) or not isinstance(settings.get("image_processor", {}), dict):
        raise ValueError("Inkling 2 expects an image_processor object in processor_config.json")
    token = settings.get("image_token", "<|unused_200054|>")
    if not isinstance(token, str) or tokenizer.convert_tokens_to_ids(token) != IMAGE_SLOT_ID:
        raise ValueError(f"Inkling 2 expects the processor's image_token to have ID {IMAGE_SLOT_ID}")
    if tokenizer.convert_tokens_to_ids("<|content_image|>") != IMAGE_MARKER_ID:
        raise ValueError(f"Inkling 2 expects the image marker to have ID {IMAGE_MARKER_ID}")
    image = settings.get("image_processor", {})
    for key, want in (
        ("image_processor_type", "Inkling2ImageProcessor"),
        ("do_convert_rgb", True),
        ("do_normalize", True),
        ("do_rescale", True),
    ):
        if image.get(key, want) != want:
            raise ValueError(f"Inkling 2 expects image_processor.{key} = {want!r}")
    size = image.get("size", {"height": tile, "width": tile})
    if size != {"height": tile, "width": tile}:
        raise ValueError(
            f"Inkling 2 expects image_processor.size = {{'height': {tile}, 'width': {tile}}}, got {size!r}"
        )
    mean = image.get("image_mean", [0.5] * 3)
    std = image.get("image_std", [0.5] * 3)
    if not (isinstance(mean, list) and len(mean) == 3 and len(set(mean)) == 1):
        raise ValueError(f"Inkling 2 expects a uniform 3-channel image_mean, got {mean!r}")
    if not (isinstance(std, list) and len(std) == 3 and len(set(std)) == 1 and std[0] > 0):
        raise ValueError(f"Inkling 2 expects a positive uniform 3-channel image_std, got {std!r}")
    rescale = image.get("rescale_factor", 1 / 255)
    if not isinstance(rescale, (int, float)) or isinstance(rescale, bool) or rescale <= 0:
        raise ValueError(f"Inkling 2 expects a positive rescale_factor, got {rescale!r}")
    return {"tile": tile, "mean": float(mean[0]), "std": float(std[0]), "rescale": float(rescale)}


def on_checkerboard(image: torch.Tensor) -> torch.Tensor:
    """uint8 ``[4, H, W]`` RGBA composited on the reference's checkerboard, as uint8 ``[3, H, W]``."""
    height, width = image.shape[-2:]
    rows = torch.arange(height)[:, None] // 8
    columns = torch.arange(width)[None, :] // 8
    rgba = image.to(torch.int32)
    background = torch.where((rows + columns) % 2 == 0, 204, 153).to(rgba.dtype)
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
