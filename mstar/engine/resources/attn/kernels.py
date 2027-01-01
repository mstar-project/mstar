"""Which FlashInfer kernel a paged attention's one-token decode rows run.

``flashinfer_decode`` is keyed by one rank's head geometry and has no bucket.
No table ships for it: `select_decode_kernel` picks from the GPU and the
geometry, which is what every FlashInfer manager the engine builds decodes on.
An entry under ``MSTAR_KERNEL_TABLES`` overrides that pick for one geometry on
one GPU.

Rows name ``fmha`` (trtllm-gen's kernel, captured rows on Blackwell only),
``paged_tc`` (FlashInfer's paged decode on tensor cores) or ``paged_cuda``
(the same on CUDA cores). The op has no sweep, so an entry is measured end
to end (``benchmark/kernels/README.md``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import torch

from mstar.engine.resources.kv.config import KVConfig, KVLayout
from mstar.kernels import Impl, KernelOp, Target, register
from mstar.platforms import current_platform

logger = logging.getLogger(__name__)

PagedDecode = Literal["paged_tc", "paged_cuda"]
CapturedDecode = Literal["fmha", "paged_tc", "paged_cuda"]
_PAGED: tuple[PagedDecode, ...] = ("paged_tc", "paged_cuda")
# GQA groups FlashInfer's CUDA-core decode kernels are built for on NVIDIA; its planner refuses any other
FLASHINFER_CUDA_DECODE_GROUPS = frozenset({1, 2, 3, 4, 6, 8, 16})


def fmha_decode_applies(device: torch.device) -> bool:
    """trtllm-gen's fmha kernels are built for Blackwell's compute capability
    10.x; everything else keeps the paged decode kernel."""
    capability = current_platform.cuda_capability(device) if device.type == "cuda" else None
    return capability is not None and capability[0] == 10


def _fmha_unavailable(target: Target) -> str | None:
    if target.device.type != "cuda" or not fmha_decode_applies(target.device):
        return "trtllm-gen's fmha decode kernels are built for Blackwell (compute capability 10.x)"
    if target.dtype is not torch.bfloat16:
        return f"trtllm-gen's fmha decode takes bf16, not {target.dtype}"
    return None


def _paged_tc_unavailable(target: Target) -> str | None:
    # only accelerators run the kernel, so a CPU stand-in is not checked (as `refuse_kernel_dtype`)
    if target.device.type != "cpu" and target.dtype not in (torch.float16, torch.bfloat16):
        return f"FlashInfer's paged decode takes bf16 / fp16, not {target.dtype}"
    return None


def _paged_cuda_unavailable(target: Target) -> str | None:
    why = _paged_tc_unavailable(target)
    if why is not None:
        return why
    group = target.shape["num_qo_heads"] // target.shape["num_kv_heads"]
    if current_platform.is_rocm():
        # here, so an NVIDIA process never imports the AITER module
        from mstar.engine.resources.attn.aiter import FLASHINFER_ROCM_DECODE_GROUPS

        if group not in FLASHINFER_ROCM_DECODE_GROUPS:
            return (f"AMD's FlashInfer build dispatches CUDA-core decode for GQA groups "
                    f"{sorted(FLASHINFER_ROCM_DECODE_GROUPS)}, not {group}")
    # a CPU stand-in is not checked, as for its dtype
    elif current_platform.is_cuda() and target.device.type != "cpu" and group not in FLASHINFER_CUDA_DECODE_GROUPS:
        return (f"FlashInfer's CUDA-core decode kernels are built for GQA groups "
                f"{sorted(FLASHINFER_CUDA_DECODE_GROUPS)}, not {group}")
    return None


FLASHINFER_DECODE = register(KernelOp(
    name="flashinfer_decode",
    shape=("num_qo_heads", "num_kv_heads", "head_dim"),
    bucket=None,
    # no sweep times it: an entry is measured end to end
    sweep_dtypes=(),
    impls=(
        Impl("fmha", check=_fmha_unavailable,
             doc="trtllm-gen's fmha kernel, for captured rows on Blackwell; other rows run the paged kernel"),
        Impl("paged_tc", check=_paged_tc_unavailable, doc="FlashInfer's paged decode on tensor cores"),
        Impl("paged_cuda", check=_paged_cuda_unavailable, doc="FlashInfer's paged decode on CUDA cores"),
    ),
    doc="a paged attention's one-token decode kernel by one rank's head geometry",
))


@dataclass(frozen=True)
class DecodeKernelChoice:
    """The kernels an attention's one-token decode rows run: ``captured`` in a
    captured graph, ``paged`` everywhere else. ``captured`` is ``fmha`` or the
    paged kernel itself."""

    captured: CapturedDecode
    paged: PagedDecode

    def __post_init__(self) -> None:
        if self.paged not in _PAGED or self.captured not in ("fmha", self.paged):
            raise ValueError(f"captured decode rows run fmha or the paged kernel {self.paged!r}, not {self.captured!r}")

    @classmethod
    def from_tensor_cores(cls, use_tensor_cores: bool) -> DecodeKernelChoice:
        """Every row on the paged kernel a caller names: the tensor-core one, or the CUDA-core one."""
        paged: PagedDecode = "paged_tc" if use_tensor_cores else "paged_cuda"
        return cls(captured=paged, paged=paged)

    @property
    def use_fmha(self) -> bool:
        return self.captured == "fmha"

    @property
    def use_tensor_cores(self) -> bool:
        return self.paged == "paged_tc"

    def without_fmha(self) -> DecodeKernelChoice:
        """Captured rows on the paged kernel too, where trtllm-gen has no kernel for the geometry."""
        return DecodeKernelChoice(captured=self.paged, paged=self.paged)

    def for_placement(self, placed_qo_heads: int, unplaced_qo_heads: int) -> DecodeKernelChoice:
        """Over a placed pool, whose merge needs each partial's lse, which fmha doesn't return. A
        TP-placed rank attends every partner's query heads over its one KV head, a GQA group
        FlashInfer's CUDA-core decode can have no kernel for, so it decodes on tensor cores."""
        paged: PagedDecode = "paged_tc" if placed_qo_heads != unplaced_qo_heads else self.paged
        return DecodeKernelChoice(captured=paged, paged=paged)


def _fmha_reads(
    device: torch.device, dtype: torch.dtype, kv_config: KVConfig, page_dtype: torch.dtype | None,
    page_size: int | None, sliding_window: int | None,
) -> bool:
    """Whether trtllm-gen's kernel can read this attention's pages on ``device``: bf16 queries over
    unquantized bf16 pages of a power of two that keep keys and values apart, with no window."""
    if page_dtype is None:
        page_dtype = getattr(kv_config, "dtype", None) or dtype
    if page_size is None:
        page_size = getattr(kv_config, "tokens_per_page", 0)
    return (
        dtype == page_dtype == torch.bfloat16
        and getattr(kv_config, "quant", None) is None
        and sliding_window is None
        and page_size > 0 and page_size.bit_count() == 1
        and getattr(kv_config, "layout", None) is KVLayout.NHD
        and fmha_decode_applies(device)
    )


def _table_impl(device: torch.device, dtype: torch.dtype, kv_config: KVConfig) -> str | None:
    """The implementation a table names for this geometry on ``device``; None where no table has
    it, or where it names one that can't run here."""
    # a stand-in device on a host without a GPU has no name to find a table by
    if device.type != "cuda" or not (current_platform.is_cuda() or current_platform.is_rocm()):
        return None
    shape = {
        "num_qo_heads": kv_config.num_qo_heads, "num_kv_heads": kv_config.num_kv_heads,
        "head_dim": kv_config.head_dim,
    }
    entry = FLASHINFER_DECODE.lookup(dtype, shape, device)
    if entry is None:
        return None
    impl = entry.rows[0][1].impl
    why = FLASHINFER_DECODE.unavailable(FLASHINFER_DECODE.target(dtype, shape, device)).get(impl)
    if why is not None:
        logger.warning("kernel table: flashinfer_decode %s names %s, which can't run here (%s); "
                       "keeping the built-in choice", FLASHINFER_DECODE.format_shape(shape), impl, why)
        return None
    return impl


def select_decode_kernel(
    device: torch.device,
    dtype: torch.dtype,
    kv_config: KVConfig,
    *,
    page_dtype: torch.dtype | None = None,
    page_size: int | None = None,
    sliding_window: int | None = None,
    allow_fmha: bool = True,
    decode_fmha: bool = True,
    decode_tensor_cores: bool | None = None,
) -> DecodeKernelChoice:
    """The kernels a FlashInfer attention planned in ``dtype`` over ``kv_config`` decodes on.

    ``page_dtype`` and ``page_size`` are the pages it reads (the pool's first group's by default).
    ``allow_fmha`` is False for an attention fmha never serves (cross-attention). A placed pool
    moves the choice afterwards (`DecodeKernelChoice.for_placement`).

    What decides, first to last:

    1. What the kernels can run. fmha takes captured rows only where `_fmha_reads` holds,
       whatever a deployment or a table names.
    2. The deployment. ``decode_fmha`` False keeps captured rows on the paged kernel.
       ``decode_tensor_cores`` names the paged kernel, and an attention that sets it reads no
       table. On ROCm it is ignored: the CUDA-core kernel is the faster one there, for the GQA
       groups AMD's build dispatches.
    3. A ``flashinfer_decode`` table entry (``MSTAR_KERNEL_TABLES``). One naming a paged kernel
       names it for captured rows too. One naming ``fmha`` leaves the paged kernel to the rule
       below. An entry naming a kernel that can't run here is ignored with a warning.
    4. The GPU and the geometry. Captured rows run fmha where it reads the pages. The paged
       kernel is the tensor-core one above two query heads per KV head: on an H200 the
       CUDA-core kernel is usually the faster one with one or two.
    """
    group = kv_config.num_qo_heads // kv_config.num_kv_heads
    paged: PagedDecode
    if current_platform.is_rocm():
        table = _table_impl(device, dtype, kv_config)
        if table in _PAGED:
            paged = table
        else:
            from mstar.engine.resources.attn.aiter import FLASHINFER_ROCM_DECODE_GROUPS

            paged = "paged_cuda" if group in FLASHINFER_ROCM_DECODE_GROUPS else "paged_tc"
        return DecodeKernelChoice(captured=paged, paged=paged)
    fmha = allow_fmha and decode_fmha and _fmha_reads(device, dtype, kv_config, page_dtype, page_size, sliding_window)
    if decode_tensor_cores is not None:
        paged = "paged_tc" if decode_tensor_cores else "paged_cuda"
        return DecodeKernelChoice(captured="fmha" if fmha else paged, paged=paged)
    table = _table_impl(device, dtype, kv_config)
    if table in _PAGED:
        return DecodeKernelChoice(captured=table, paged=table)
    paged = "paged_tc" if group > 2 else "paged_cuda"
    return DecodeKernelChoice(captured="fmha" if fmha else paged, paged=paged)
