"""Shared-memory stage-depth sizing for software-pipelined Triton kernels."""
from __future__ import annotations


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
