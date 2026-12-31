"""FP8 block-scale checkpoints: the ``quantization_config`` they declare, and their weights dequantized; the scale
layout of cuBLASLt's block-scaled GEMMs (MXFP8, NVFP4).

A block-scale checkpoint (DeepSeek-V3's format, GLM-5.x's) stores each linear weight as e4m3 with one fp32
``weight_scale_inv`` per ``weight_block_size`` block; an MXFP8 one (GLM-5.4's) with one UE8M0 byte per 32 values of a
row, ``2 ** (byte - 127)``. Despite the name, both multiply the weight. Triton-free, so a model's config can import it
on a CPU-only install; the activation quantizer that feeds the block-scale GEMMs is ``quant_fp8``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import ClassVar, NamedTuple

import torch

_WEIGHT = ".weight"
_SCALE_INV = ".weight_scale_inv"

FP8_DTYPE = torch.float8_e4m3fn
E8M0_DTYPE = torch.float8_e8m0fnu
FP4_DTYPE = torch.float4_e2m1fn_x2


# The swizzled scale layout of cuBLASLt's block-scaled GEMMs (MXFP8, NVFP4) tiles blocks by this many along K and
# rows by 128; ``model.components.block_scaled`` holds the formats.
BLOCKS_PER_TILE = 4
_ROWS_PER_TILE = 128


class BlockQuant(NamedTuple):
    """One block-scaled matrix ``[rows, K // packing]``. ``scale`` is flat in the GEMM's swizzled layout;
    ``tensor_scale`` is NVFP4's second level, a ``[1]`` fp32 (None under MXFP8)."""

    data: torch.Tensor
    scale: torch.Tensor
    tensor_scale: torch.Tensor | None = None


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def swizzled_scale_elements(rows: int, k_blocks: int) -> int:
    """Length of the flat scales of ``[rows, k_blocks]``: both padded to whole tiles."""
    return (_ceil_div(rows, _ROWS_PER_TILE) * _ROWS_PER_TILE) * (_ceil_div(k_blocks, BLOCKS_PER_TILE) * BLOCKS_PER_TILE)


def swizzle_block_scales(scales: torch.Tensor) -> torch.Tensor:
    """``[rows, k_blocks]`` -> the flat 32x4x4 layout of the cuBLAS block scaling factors: 128x4 tiles of 512
    elements, row ``r``, block ``j`` of a tile at ``(r % 32) * 16 + (r // 32) * 4 + j``."""
    rows, blocks = scales.shape
    row_tiles, col_tiles = _ceil_div(rows, _ROWS_PER_TILE), _ceil_div(blocks, BLOCKS_PER_TILE)
    padded = torch.zeros(
        row_tiles * _ROWS_PER_TILE, col_tiles * BLOCKS_PER_TILE, dtype=scales.dtype, device=scales.device,
    )
    padded[:rows, :blocks] = scales
    tiles = padded.view(row_tiles, _ROWS_PER_TILE, col_tiles, BLOCKS_PER_TILE).permute(0, 2, 1, 3)
    return tiles.reshape(-1, BLOCKS_PER_TILE, 32, BLOCKS_PER_TILE).transpose(1, 2).reshape(-1, 32, 16).flatten()


def unswizzle_block_scales(flat: torch.Tensor, rows: int, k_blocks: int) -> torch.Tensor:
    """The inverse of :func:`swizzle_block_scales`, padding dropped."""
    row_tiles, col_tiles = _ceil_div(rows, _ROWS_PER_TILE), _ceil_div(k_blocks, BLOCKS_PER_TILE)
    tiles = flat.view(-1, 32, 16).reshape(-1, 32, BLOCKS_PER_TILE, BLOCKS_PER_TILE).transpose(1, 2)
    padded = tiles.reshape(row_tiles, col_tiles, _ROWS_PER_TILE, BLOCKS_PER_TILE).permute(0, 2, 1, 3)
    return padded.reshape(row_tiles * _ROWS_PER_TILE, col_tiles * BLOCKS_PER_TILE)[:rows, :k_blocks]


@dataclass(frozen=True)
class Fp8BlockQuantConfig:
    """The fields of an HF fp8 ``quantization_config`` a block-scale checkpoint carries."""

    weight_block_size: tuple[int, int] = (128, 128)
    fmt: str = "e4m3"
    activation_scheme: str = "dynamic"
    ignore: tuple[str, ...] = field(default_factory=tuple)  # modules_to_not_convert
    # what the checkpoint may hold its scales in
    scale_dtypes: ClassVar[tuple[torch.dtype, ...]] = (torch.float32, torch.float16, torch.bfloat16)

    @classmethod
    def from_hf_config_dict(cls, quant: dict | None) -> "Fp8BlockQuantConfig | None":
        if not quant or quant.get("quant_method") != "fp8":
            return None
        block = quant.get("weight_block_size") or [128, 128]
        return cls(
            weight_block_size=(int(block[0]), int(block[1])),
            fmt=str(quant.get("fmt", "e4m3")),
            activation_scheme=str(quant.get("activation_scheme", "dynamic")),
            ignore=tuple(quant.get("modules_to_not_convert", []) or []),
        )


@dataclass(frozen=True)
class Mxfp8QuantConfig:
    """The ``quantization_config`` of a checkpoint that stores its linears in MXFP8 (``quant_method: mxfp8``)."""

    ignore: tuple[str, ...] = ()  # modules_to_not_convert
    weight_block_size: ClassVar[tuple[int, int]] = (1, 32)
    fmt: ClassVar[str] = "e4m3"
    scale_dtypes: ClassVar[tuple[torch.dtype, ...]] = (torch.uint8, E8M0_DTYPE)

    @classmethod
    def from_hf_config_dict(cls, quant: dict | None) -> "Mxfp8QuantConfig | None":
        """None for a config of another method; raises for an MXFP8 one whose format isn't this one."""
        if not quant or quant.get("quant_method") != "mxfp8":
            return None
        want = {"weight_block_size": [1, 32], "fmt": "e4m3", "scale_fmt": "ue8m0", "activation_scheme": "dynamic"}
        differ = {
            key: quant[key] for key, value in want.items()
            if quant.get(key) is not None and (list(quant[key]) if key == "weight_block_size" else quant[key]) != value
        }
        if differ:
            raise ValueError(f"an mxfp8 quantization_config sets {differ}; served is {want}")
        return cls(ignore=tuple(quant.get("modules_to_not_convert") or ()))


def dequantize_fp8_block_weight(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize one 2-D fp8 weight: ``w[i, j] * scale_inv[i//bo, j//bi]``. uint8 scales are UE8M0 bytes."""
    if weight_fp8.dtype == torch.uint8:
        weight_fp8 = weight_fp8.view(FP8_DTYPE)
    if scale_inv.dtype == torch.uint8:
        scale_inv = scale_inv.view(E8M0_DTYPE)
    out_f, in_f = weight_fp8.shape
    bo, bi = block_size
    expected = (-(-out_f // bo), -(-in_f // bi))  # ceil-div
    if tuple(scale_inv.shape) != expected:
        raise ValueError(
            f"scale_inv shape {tuple(scale_inv.shape)} does not match weight "
            f"{(out_f, in_f)} with block_size {block_size} (expected {expected})"
        )
    scale = scale_inv.to(torch.float32)
    scale = scale.repeat_interleave(bo, dim=0)[:out_f]
    scale = scale.repeat_interleave(bi, dim=1)[:, :in_f]
    return (weight_fp8.to(torch.float32) * scale).to(out_dtype)


def quantize_fp8_block_weight(
    weight: torch.Tensor, block_size: tuple[int, int] = (128, 128),
) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight [out, in]`` as e4m3, with one fp32 ``scale_inv`` per ``block_size`` block that maps the block's
    largest magnitude to e4m3's largest value: the layout :func:`dequantize_fp8_block_weight` reads."""
    bo, bi = block_size
    out_f, in_f = weight.shape
    nbo, nbi = _ceil_div(out_f, bo), _ceil_div(in_f, bi)
    padded = weight.float()
    if (out_f, in_f) != (nbo * bo, nbi * bi):
        padded = torch.nn.functional.pad(padded, (0, nbi * bi - in_f, 0, nbo * bo - out_f))
    blocks = padded.view(nbo, bo, nbi, bi)
    fp8_max = torch.finfo(FP8_DTYPE).max
    scale_inv = (blocks.abs().amax(dim=(1, 3)) / fp8_max).clamp_min(torch.finfo(torch.float32).tiny)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-fp8_max, fp8_max).to(FP8_DTYPE)
    return q.view(nbo * bo, nbi * bi)[:out_f, :in_f].contiguous(), scale_inv


def dequant_fp8_block_stream(
    weights: Iterable[tuple[str, torch.Tensor]],
    quant_config: Fp8BlockQuantConfig | Mxfp8QuantConfig,
    out_dtype: torch.dtype = torch.bfloat16,
    keep_fp8: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Pair fp8 ``.weight`` keys, in e4m3 or as its bytes, with ``.weight_scale_inv`` and dequantize. ``keep_fp8`` names
    those an fp8 module takes as they are, whose loader checks them. The others end in a plain bf16 weight, where bytes
    copied as numbers would pass for values. So a weight of one-byte elements never goes on without its scales, and
    neither is read in a dtype the checkpoint's format doesn't store it in."""
    buffers: dict[str, dict[str, torch.Tensor]] = {}

    def emit(base: str, slot: dict[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
        for part, dtypes in ((_WEIGHT, (FP8_DTYPE, torch.uint8)), (_SCALE_INV, quant_config.scale_dtypes)):
            if slot[part].dtype not in dtypes:
                raise TypeError(f"{base}{part} is {slot[part].dtype}, and the checkpoint's quantization_config stores "
                                f"it in {' or '.join(map(str, dtypes))}")
        weight = dequantize_fp8_block_weight(
            slot[_WEIGHT], slot[_SCALE_INV],
            block_size=quant_config.weight_block_size, out_dtype=out_dtype,
        )
        del buffers[base]
        return base + _WEIGHT, weight

    for name, tensor in weights:
        if name.endswith(_SCALE_INV):
            base = name[: -len(_SCALE_INV)]
            if keep_fp8 is not None and keep_fp8(base):
                yield name, tensor
                continue
            slot = buffers.setdefault(base, {})
            slot[_SCALE_INV] = tensor
            if _WEIGHT in slot:
                yield emit(base, slot)
            continue

        if name.endswith(_WEIGHT) and tensor.dtype.itemsize == 1:
            base = name[: -len(_WEIGHT)]
            if keep_fp8 is not None and keep_fp8(base):
                yield name, tensor
                continue
            slot = buffers.setdefault(base, {})
            slot[_WEIGHT] = tensor
            if _SCALE_INV in slot:
                yield emit(base, slot)
            continue

        yield name, tensor  # bf16/fp32 passthrough (modules_to_not_convert)

    if buffers:
        missing = {b: sorted(slot) for b, slot in buffers.items()}
        raise ValueError(
            f"fp8 stream ended with unpaired quantized tensors (weight without "
            f"weight_scale_inv or vice versa): {missing}"
        )
