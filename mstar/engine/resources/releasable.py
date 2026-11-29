"""GPU memory that ``/sleep`` gives back and ``/wake_up`` takes again at the same addresses.

With the ``sleep_mode`` knob on, the resources whose buffers a sleeping server can do
without (the paged KV cache, the recurrent state pool, FlashInfer's workspaces) allocate
them here instead of through torch. Each buffer is a range of device addresses reserved
for the process's life, with physical memory mapped under it through the CUDA driver's
virtual memory calls. `release` unmaps that memory and hands it back to the driver, where
another process (an RL trainer on the same GPU) can allocate it; `restore` maps fresh
memory under the same addresses, so tensors, compiled code and captured graphs that hold
those addresses keep working. Restored memory reads as zeros: a released buffer's contents
are gone, and the recurrent pool expects its free slots to be zero.

With the knob off, `zeros` and `empty` are torch's, and nothing else here runs.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass

import torch

from mstar.utils import knobs

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _Region:
    """One reserved address range and the physical memory mapped under it, if any."""

    device: int
    va: int
    size: int
    handle: object | None
    # the whole range as uint8, the view `restore` zeroes
    bytes_view: torch.Tensor


class _CudaArray:
    """The minimum ``__cuda_array_interface__`` torch needs to view a device range."""

    def __init__(self, va: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,), "typestr": "|u1", "data": (va, False), "version": 3,
        }


_lock = threading.Lock()
# va -> region, every region this process allocated and has not freed
_regions: dict[int, _Region] = {}
# device -> (allocation properties, access descriptor, granularity)
_props: dict[int, tuple[object, object, int]] = {}


def enabled() -> bool:
    return knobs.sleep_mode()


def check_supported(model, device: torch.device) -> None:
    """Refuse ``sleep_mode`` for a model that doesn't declare ``Model.SUPPORTS_SLEEP``, or
    off an NVIDIA GPU: its buffers would not all be released, or not by these calls."""
    if model is None or not getattr(type(model), "SUPPORTS_SLEEP", False):
        name = "this engine" if model is None else type(model).__name__
        raise ValueError(
            f"knobs: sleep_mode is on, but {name} does not support sleep yet "
            "(Model.SUPPORTS_SLEEP); turn sleep_mode off for this deployment"
        )
    from mstar.platforms import current_platform

    if torch.device(device).type != "cuda" or not current_platform.is_cuda():
        raise ValueError("knobs: sleep_mode needs an NVIDIA GPU (CUDA virtual memory)")


def _driver():
    from cuda.bindings import driver
    return driver


def _check(result, what: str):
    cu = _driver()
    err, *rest = result if isinstance(result, tuple) else (result,)
    if err != cu.CUresult.CUDA_SUCCESS:
        if err == cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
            raise torch.cuda.OutOfMemoryError(f"{what}: CUDA out of memory")
        raise RuntimeError(f"{what} failed: {err}")
    return rest[0] if len(rest) == 1 else rest


def _device_props(device: int) -> tuple[object, object, int]:
    cached = _props.get(device)
    if cached is not None:
        return cached
    cu = _driver()
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    access = cu.CUmemAccessDesc()
    access.location = prop.location
    access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    granularity = int(_check(
        cu.cuMemGetAllocationGranularity(
            prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "cuMemGetAllocationGranularity",
    ))
    _props[device] = cached = (prop, access, granularity)
    return cached


def _map(region: _Region) -> None:
    cu = _driver()
    prop, access, _ = _device_props(region.device)
    handle = _check(cu.cuMemCreate(region.size, prop, 0), f"mapping {region.size >> 20} MiB")
    try:
        _check(cu.cuMemMap(region.va, region.size, 0, handle, 0), "cuMemMap")
        _check(cu.cuMemSetAccess(region.va, region.size, [access], 1), "cuMemSetAccess")
    except BaseException:
        cu.cuMemUnmap(region.va, region.size)
        cu.cuMemRelease(handle)
        raise
    region.handle = handle


def _unmap(region: _Region) -> None:
    cu = _driver()
    _check(cu.cuMemUnmap(region.va, region.size), "cuMemUnmap")
    _check(cu.cuMemRelease(region.handle), "cuMemRelease")
    region.handle = None


def _allocate(nbytes: int, device: torch.device) -> torch.Tensor:
    """A zeroed uint8 tensor of ``nbytes`` over a fresh releasable region."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):
        torch.cuda.init()
        _, _, granularity = _device_props(index)
        size = max(granularity, -(-nbytes // granularity) * granularity)
        cu = _driver()
        va = int(_check(cu.cuMemAddressReserve(size, 0, 0, 0), f"reserving {size >> 20} MiB of addresses"))
        region = _Region(device=index, va=va, size=size, handle=None, bytes_view=torch.empty(0))
        try:
            _map(region)
        except BaseException:
            cu.cuMemAddressFree(va, size)
            raise
        region.bytes_view = torch.as_tensor(_CudaArray(va, size), device=f"cuda:{index}")
        region.bytes_view.zero_()
    with _lock:
        _regions[va] = region
    return region.bytes_view[:nbytes]


def _shaped(shape, dtype: torch.dtype, device, zero: bool) -> torch.Tensor:
    device = torch.device(device)
    if not enabled() or device.type != "cuda":
        maker = torch.zeros if zero else torch.empty
        return maker(shape, dtype=dtype, device=device)
    shape = tuple(shape) if not isinstance(shape, int) else (shape,)
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    return _allocate(nbytes, device).view(dtype).view(shape)


def zeros(shape, dtype: torch.dtype, device) -> torch.Tensor:
    """``torch.zeros`` over releasable memory when ``sleep_mode`` is on."""
    return _shaped(shape, dtype, device, zero=True)


def empty(shape, dtype: torch.dtype, device) -> torch.Tensor:
    """``torch.empty`` over releasable memory when ``sleep_mode`` is on (it reads as zeros)."""
    return _shaped(shape, dtype, device, zero=False)


def is_releasable(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and tensor.untyped_storage().data_ptr() in _regions


def free(tensor: torch.Tensor) -> None:
    """Give back the region under ``tensor`` for good: a buffer that is being replaced
    (a workspace that grew). A tensor not allocated here is left to torch."""
    with _lock:
        region = _regions.pop(tensor.untyped_storage().data_ptr(), None) if tensor.is_cuda else None
    if region is None:
        return
    with torch.cuda.device(region.device):
        torch.cuda.synchronize()
        if region.handle is not None:
            _unmap(region)
        _check(_driver().cuMemAddressFree(region.va, region.size), "cuMemAddressFree")


def _on(device: int) -> list[_Region]:
    with _lock:
        return [r for r in _regions.values() if r.device == device]


def release(device: int) -> int:
    """Unmap every region on ``device``; nothing may read them until `restore`. Returns
    the bytes released (0 when already released)."""
    regions = [r for r in _on(device) if r.handle is not None]
    with torch.cuda.device(device):
        # kernels still reading a buffer finish before its memory goes back
        torch.cuda.synchronize()
        for region in regions:
            _unmap(region)
    released = sum(r.size for r in regions)
    logger.info("Released %d MiB of GPU memory in %d buffers", released >> 20, len(regions))
    return released


def restore(device: int) -> int:
    """Map memory under every released region on ``device`` again, zeroed. A region that
    fails to map (the GPU is still full) raises; the regions mapped so far stay mapped, so
    calling again maps the rest. Returns the bytes mapped."""
    regions = [r for r in _on(device) if r.handle is None]
    mapped = 0
    with torch.cuda.device(device):
        for region in regions:
            try:
                _map(region)
            except torch.cuda.OutOfMemoryError as exc:
                missing = sum(r.size for r in regions if r.handle is None)
                raise torch.cuda.OutOfMemoryError(
                    f"wake_up: no room on the GPU to map back {missing >> 20} MiB "
                    f"({mapped >> 20} MiB mapped so far); another process still holds it"
                ) from exc
            region.bytes_view.zero_()
            mapped += region.size
        torch.cuda.synchronize()
    logger.info("Restored %d MiB of GPU memory in %d buffers", mapped >> 20, len(regions))
    return mapped


def held(device: int) -> int:
    """The bytes of the regions mapped on ``device`` (none with ``sleep_mode`` off)."""
    return sum(r.size for r in _on(device) if r.handle is not None)


def released(device: int) -> bool:
    """Whether any region on ``device`` is unmapped."""
    return any(r.handle is None for r in _on(device))

