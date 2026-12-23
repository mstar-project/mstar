"""Shared-memory stage-depth sizing for software-pipelined Triton kernels."""
from __future__ import annotations

from mstar.platforms import current_platform

# 64-row block-fp8 tile: (64 + 128) * 128 = 24 KiB of fp8 operands per stage.
# A 4-stage pipeline needs 96 KiB:
#   - 64 KiB LDS (gfx942): fits 2 stages (double-buffered);
#   - 99 KiB+ (NVIDIA sm_86/sm_89/sm_120/Hopper/Blackwell, AMD gfx950): all 4
#     reference stages fit, leaving swept decode/w8a16 depths (up to 5) uncapped.
_FP8_TILE_STAGE_BYTES = (64 + 128) * 128  # 24 KiB
_FP8_REF_STAGES = 4
_FP8_MAX_STAGES = 8


def stages_that_fit(
    smem_bytes: int | None,
    bytes_per_stage: int,
    want: int,
    *,
    fixed_bytes: int = 0,
    minimum: int = 1,
) -> int:
    """Pipeline depth in ``[min(want, minimum), want]`` whose shared-memory
    footprint ``fixed_bytes + stages * bytes_per_stage`` fits ``smem_bytes``.

    When ``smem_bytes`` is ``None`` (CPU / unknown device), returns ``want``.
    Never raises the depth above ``want``.
    """
    if smem_bytes is None or bytes_per_stage <= 0:
        return want
    budget = max(0, smem_bytes - fixed_bytes)
    return min(want, max(minimum, budget // bytes_per_stage))


def max_fp8_stages(device=None, *, want: int = _FP8_MAX_STAGES) -> int:
    """Software pipeline depth cap for block-fp8 MoE and w8a16 Triton kernels,
    derived from the 64-row block-fp8 tile footprint via :func:`stages_that_fit`.

    GPUs whose shared memory / LDS holds fewer than 4 reference stages (24 KiB
    each, 96 KiB total — e.g. AMD gfx942's 64 KiB) cap at the stages that fit
    (2 on gfx942); 99 KiB+ GPUs (Ada sm_89, Ampere sm_86, Blackwell sm_120,
    Hopper/Blackwell datacenter, AMD gfx950) and unknown/CPU devices keep full
    depth (``want``).
    """
    smem = current_platform.max_shared_mem_per_block(device)
    fit = stages_that_fit(smem, _FP8_TILE_STAGE_BYTES, _FP8_REF_STAGES, minimum=2)
    return want if fit >= _FP8_REF_STAGES else min(want, fit)
