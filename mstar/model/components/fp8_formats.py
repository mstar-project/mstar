"""Block FP8 (``linear_dtype: fp8_block``): e4m3 weights with one fp32 ``weight_scale_inv`` per 128 x 128 block,
the layout GLM-5.2's checkpoint stores, quantized at load from a bf16 weight.

``linear`` calls `fp8_block_linear`, as GLM-5.2's `Fp8Linear` does, so both run the ``fp8_linear`` kernel op
and its per-GPU table (``utils.dense_fp8``). On host tensors it runs the dequantized reference.
"""

from __future__ import annotations

import torch

from mstar.model.components.fp8_linear import fp8_block_linear
from mstar.model.components.quant_linear import LinearFormat, register_format
from mstar.platforms import current_platform
from mstar.utils.fp8_block import quantize_fp8_block_weight


class Fp8BlockFormat(LinearFormat):
    """The kernels take a bf16 activation and, past a few tokens, quantize it per 128 columns themselves, so a
    declared input range doesn't apply."""

    name = "fp8_block"
    buffers = ("weight", "weight_scale_inv")
    block = (128, 128)

    def unavailable_reason(self, device: torch.device) -> str | None:
        # Off 9.x the op has only its w8a16 kernel, which runs a GEMM of many tokens slower than bf16.
        capability = current_platform.cuda_capability(device)
        if capability is not None and capability[0] == 9:
            return None
        return "its block-scaled GEMMs, FlashInfer's and cuBLAS's, need CUDA compute capability 9.x"

    def check(self, out_features: int, in_features: int, dtype: torch.dtype) -> None:
        if dtype != torch.bfloat16:
            raise ValueError(f"{self.name} replaces a bf16 GEMM; this linear's weight is {dtype}")
        bn, bk = self.block
        if out_features % bn or in_features % bk:
            raise ValueError(
                f"{self.name} needs N a multiple of {bn} and K of {bk}; this linear is {out_features} x {in_features}"
            )

    def quantize_weight(self, weight, input_amax):
        del input_amax
        q, scale_inv = quantize_fp8_block_weight(weight, self.block)
        return {"weight": q, "weight_scale_inv": scale_inv}

    def linear(self, x, weight, weight_scale_inv):
        # The op's kernels read the weight as uint8, the container `Fp8Linear` keeps it in. Its w8a16 kernel fills a
        # masked load with 0 before the bitcast to e4m3, which doesn't compile on an e4m3 pointer.
        return fp8_block_linear(x, weight.view(torch.uint8), weight_scale_inv, self.block)

    def prepare_device(self, device):
        if device.type == "cuda":
            from mstar.utils import dense_fp8  # registers the op before any compile

            dense_fp8.reserve(device)


FP8_BLOCK = register_format(Fp8BlockFormat())
