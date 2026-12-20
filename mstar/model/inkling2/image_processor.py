"""Inkling 2 images. One decoder slot per 40 by 40 RGB cell, in row-major order.

The reference is vLLM's `models/inkling2/processing.py`. The encoder normalizes
raw 0..255 values and handles the -1 padding. No resizing or EXIF rotation.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mstar.model.inkling2.prompt import IMAGE_MARKER_ID, IMAGE_SLOT_ID
from mstar.model.media_limits import PILLOW_IMAGE_FORMATS, check_image_size, decoding_upload

if TYPE_CHECKING:
    from PIL import Image

PATCH_SIZE = 40  # two native 20-pixel patches per axis
# 8192 merged patches are 75 MiB of bf16 pixels and 32768 native patches, plus one CLS per image.
MAX_IMAGE_TOKENS = 8192


def load_vision_config(local_dir: str, tokenizer, text_width: int) -> dict:
    """Check the tower and processor against the fixed image framing and pixel kernels before loading weights."""
    root = Path(local_dir)
    raw = json.loads((root / "config.json").read_text())
    cfg = raw.get("vision_config")
    if not isinstance(cfg, dict) or cfg.get("text_hidden_size") != text_width:
        raise ValueError("Inkling 2 needs a vision_config matching the decoder's hidden size")
    for key, expected in (("model_type", "inkling2_vision"), ("hidden_act", "gelu"), ("num_channels", 3)):
        if cfg.get(key, expected) != expected:
            raise ValueError(f"Inkling 2 expects vision_config.{key} = {expected!r}")
    tile = cfg.get("native_patch_size"), cfg.get("adapter_merge_size")
    if any(type(size) is not int or size < 1 for size in tile) or tile[0] * tile[1] != PATCH_SIZE:
        raise ValueError(f"Inkling 2 vision_config must produce {PATCH_SIZE}-pixel merged patches")
    rope = cfg.get("rope_parameters")
    if rope is None:
        rope = {}
    if (not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "axial")) not in ("axial", "default")
            or rope.get("rope_theta", cfg.get("rope_theta", 10000)) != 10000):
        raise ValueError("Inkling 2 vision_config must use axial RoPE with theta 10000")
    if raw.get("image_token_id", IMAGE_SLOT_ID) != IMAGE_SLOT_ID:
        raise ValueError(f"Inkling 2 expects image_token_id {IMAGE_SLOT_ID}")

    # Older local snapshots may only contain config.json and tokenizer metadata.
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
    expected = {
        "image_processor_type": "Inkling2ImageProcessor",
        "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "rescale_factor": 1 / 255,
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "size": {"height": PATCH_SIZE, "width": PATCH_SIZE},
    }
    for key, value in expected.items():
        if image.get(key, value) != value:
            raise ValueError(f"Inkling 2 expects image_processor.{key} = {value!r}")
    return cfg


def check_image_tokens(slots: int) -> None:
    if slots > MAX_IMAGE_TOKENS:
        raise ValueError(f"Inkling 2 accepts at most {MAX_IMAGE_TOKENS} image tokens per request, got {slots}")


def image_grid(height: int, width: int) -> tuple[int, int, int]:
    """One still image, with bottom and right padding to whole cells."""
    if height <= 0 or width <= 0:
        raise ValueError("Inkling 2 needs an image with positive height and width")
    return 1, -(-height // PATCH_SIZE), -(-width // PATCH_SIZE)


def _rgb(image: Image.Image) -> torch.Tensor:
    from PIL import Image

    if image.mode == "I" or image.mode.startswith("I;16"):
        # Pillow's convert("RGB") clips 16-bit grayscale values above 255 to white; scale down to 8-bit first,
        # preserving any 16-bit color-key transparency (`tRNS`) before shifting.
        src = np.asarray(image, dtype=np.int32)
        gray = (np.clip(src, 0, 65535) >> 8).astype(np.uint8)
        trns = image.info.get("transparency")
        if isinstance(trns, int):
            alpha = np.where(src == trns, np.uint8(0), np.uint8(255))
            image = Image.fromarray(np.stack([gray, alpha], axis=-1))
        else:
            image = Image.fromarray(gray)
    if image.has_transparency_data:
        # Blend onto 8-pixel squares, with integer rounding to the nearest RGB value.
        y, x = np.ogrid[:image.height, :image.width]
        levels = np.where((y // 8) % 2 == (x // 8) % 2, np.uint8(204), np.uint8(153))
        background = Image.fromarray(levels).convert("RGB")
        rgba = image.convert("RGBA")
        image = Image.composite(rgba.convert("RGB"), background, rgba.getchannel("A"))
    return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


def read_image(filepath: str) -> torch.Tensor:
    """Decode an upload to uint8 [3, H, W], retaining alpha for Inkling's checkerboard."""
    from PIL import Image

    fmt, _ = check_image_size(filepath, formats=PILLOW_IMAGE_FORMATS)
    with decoding_upload(filepath, "the image"):
        source: str | io.BytesIO = filepath
        if fmt == "JPEG":
            # Match the reference decoder for JPEGs missing only the end marker.
            data = Path(filepath).read_bytes()
            source = io.BytesIO(data if data.endswith(b"\xff\xd9") else data + b"\xff\xd9")
        with Image.open(source, formats=PILLOW_IMAGE_FORMATS) as image:
            # Refuse an image that alone exceeds the request budget before decoding or compositing it.
            _, rows, cols = image_grid(image.height, image.width)
            check_image_tokens(rows * cols)
            return _rgb(image)


def prepare_images(images: Sequence[torch.Tensor]) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Pack CPU uint8 [C, H, W] inputs as bf16 [cells, 40, 40, 3] and one grid per image."""
    grids = []
    for image in images:
        if (image.device.type != "cpu" or image.dtype != torch.uint8 or image.ndim != 3
                or image.shape[0] not in (1, 2, 3, 4)):
            raise ValueError("Inkling 2 expects a CPU uint8 image with shape [C, H, W] and 1 to 4 channels")
        grids.append(image_grid(*image.shape[1:]))
    cells = sum(h * w for _, h, w in grids)
    patches = torch.empty((cells, PATCH_SIZE, PATCH_SIZE, 3), dtype=torch.bfloat16, device="cpu")
    offset = 0
    for image, (_, rows, cols) in zip(images, grids, strict=True):
        if image.shape[0] in (2, 4):  # raw LA or RGBA input
            from PIL import Image

            image = _rgb(Image.fromarray(image.permute(1, 2, 0).numpy()))
        _, height, width = image.shape
        rgb = image.permute(1, 2, 0).expand(height, width, 3)
        if height % PATCH_SIZE or width % PATCH_SIZE:
            padded = rgb.new_full((rows * PATCH_SIZE, cols * PATCH_SIZE, 3), -1, dtype=torch.bfloat16)
            padded[:height, :width].copy_(rgb)
            rgb = padded
        grid = rgb.reshape(rows, PATCH_SIZE, cols, PATCH_SIZE, 3).transpose(1, 2)
        count = rows * cols
        patches[offset:offset + count].view_as(grid).copy_(grid)
        offset += count
    return patches, grids
