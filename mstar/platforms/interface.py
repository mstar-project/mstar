"""The hardware platforms M* runs on, and what each reports about itself."""

from __future__ import annotations

import ctypes
import os
import re
from collections.abc import Callable
from pathlib import Path

import torch

from mstar.platforms import host_memory
from mstar.platforms.ptxas import blackwell_ptxas_env


class Platform:
    """One accelerator stack; ``current_platform`` is the one this process runs.

    PyTorch's ROCm build drives AMD GPUs through ``torch.cuda``: their device
    type is ``"cuda"``, and ``torch.cuda.get_device_capability()`` returns the
    GFX version, (9, 4) on an MI300X, which compares like an NVIDIA Hopper.
    Code that branches on hardware asks the platform instead.
    """

    name = "unknown"

    def is_cuda(self) -> bool:
        """NVIDIA GPUs, through CUDA."""
        return False

    def is_rocm(self) -> bool:
        """AMD GPUs, through ROCm; torch still calls them ``"cuda"`` devices."""
        return False

    def is_xpu(self) -> bool:
        """Intel GPUs, through XPU."""
        return False

    def is_cpu(self) -> bool:
        """No accelerator in this process."""
        return False

    def arch(self, device=None) -> str | None:
        """The GPU's architecture, e.g. ``sm_90`` or ``gfx942``; None if unknown."""
        return None

    def cuda_capability(self, device=None) -> tuple[int, int] | None:
        """NVIDIA compute capability; None on any other platform or for a non-CUDA device."""
        return None

    def has_cuda_capability(self, major: int, minor: int = 0, device=None) -> bool:
        """An NVIDIA GPU of at least ``major.minor``; never true off NVIDIA."""
        capability = self.cuda_capability(device)
        return capability is not None and capability >= (major, minor)

    def has_block_scaled_gemm(self, device=None) -> bool:
        """cuBLASLt's MXFP8 and NVFP4 GEMMs (``torch._scaled_mm``) run on this GPU."""
        return False

    def device_name(self, device: int | None = None) -> str | None:
        """The GPU's model name (``NVIDIA H100 80GB HBM3``, ``AMD Instinct MI300X``) for device
        index ``device`` (the current one by default); None where the platform doesn't say."""
        return None

    def inductor_overrides(self, num_tokens: int | None = None) -> dict[str, object]:
        """``torch._inductor.config`` values to patch in while the engine
        compiles a forward for ``num_tokens`` tokens, a capture bucket's count,
        or ``None`` when the forward serves any count.

        Meant for inductor codegen settings on this stack (say, which GEMM
        backends to autotune at small sizes), not for picking kernels. Empty
        keeps inductor's defaults.
        """
        return {}

    def compile_pool_overrides(self) -> dict[str, object]:
        """``torch._inductor.config`` values in force while a worker builds
        Inductor's compile pool. Unlike ``inductor_overrides`` these never reach
        a graph's cache key. Empty keeps inductor's defaults."""
        return {}

    def process_env_defaults(self) -> dict[str, str | Callable[[str | None], str]]:
        """Environment variables for settings a runtime or library reads once
        at init. Workers apply them with ``os.environ.setdefault`` before their
        first device call, so a value the user exported wins.

        A callable adds to the user's value instead: it gets the current value
        (None when unset) and returns the one to set. The conductor applies the
        defaults and each worker again, so it must return a value that already
        has its addition unchanged.
        """
        return {}

    def pci_address(self, device_index: int) -> str | None:
        """The device's PCI address (``0000:40:00.0``), its name under
        ``/sys/bus/pci/devices``; None where the platform doesn't say."""
        return None

    def reachable_pci_addresses(self) -> frozenset[str]:
        """The PCI addresses of the GPUs this container can open, whatever
        ``CUDA_VISIBLE_DEVICES`` says; empty where the platform doesn't say.
        sysfs lists the host's GPUs even in a container given two of them."""
        return frozenset()

    def visible_pci_addresses(self) -> frozenset[str]:
        """The PCI addresses of the devices this process was given
        (``CUDA_VISIBLE_DEVICES``, which ``--gpus`` sets); empty where the
        platform doesn't report an address."""
        return frozenset(a for i in range(torch.accelerator.device_count())
                         if (a := self.pci_address(i)) is not None)

    def host_register(self, ptr: int, nbytes: int) -> bool:
        """Page-lock ``nbytes`` of mapped host memory at ``ptr`` for this
        process's device copies, which then run directly and asynchronously
        instead of through the runtime's staging buffer. A range already
        registered counts. False if this platform cannot or the runtime
        refused; the memory stays pageable and copies still work. Releases the
        GIL while the runtime pins the pages.
        """
        return False

    def host_unregister(self, ptr: int) -> bool:
        """Undo ``host_register`` of the range that starts at ``ptr``. Must run
        before the memory is unmapped. False if it was not registered."""
        return False

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _nvidia_reachable(proc: Path = Path("/proc/driver/nvidia/gpus"), dev: Path = Path("/dev")) -> frozenset[str]:
    """The GPUs with a device node here. procfs lists the host's GPUs in a
    container too, each with its minor; only the node's presence is per
    container."""
    reachable = set()
    try:
        gpus = list(proc.iterdir())
    except OSError:
        return frozenset()
    for gpu in gpus:
        try:
            minor = re.search(r"^Device Minor:\s*(\d+)", (gpu / "information").read_text(), re.MULTILINE)
        except OSError:
            continue
        if minor is not None and (dev / f"nvidia{minor[1]}").exists():
            reachable.add(gpu.name)
    return frozenset(reachable)


def _torch_pci_address(device_index: int) -> str | None:
    """The PCI address torch reports for an NVIDIA device, so this needs no
    NVML; it creates no context. Its function is always 0: torch's properties
    carry none."""
    try:
        props = torch.cuda.get_device_properties(device_index)
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except (AssertionError, AttributeError, RuntimeError):
        return None


class CudaPlatform(Platform):
    name = "cuda"

    def is_cuda(self) -> bool:
        return True

    def arch(self, device=None) -> str | None:
        capability = self.cuda_capability(device)
        return None if capability is None else f"sm_{capability[0]}{capability[1]}"

    def cuda_capability(self, device=None) -> tuple[int, int] | None:
        # a CPU device (tests that drive GPU resources with stand-ins) has none
        if device is not None and torch.device(device).type != "cuda":
            return None
        return torch.cuda.get_device_capability(device)

    def has_block_scaled_gemm(self, device=None) -> bool:
        return self.has_cuda_capability(10, 0, device)

    def device_name(self, device: int | None = None) -> str:
        return torch.cuda.get_device_name(device)

    def pci_address(self, device_index: int) -> str | None:
        return _torch_pci_address(device_index)

    def reachable_pci_addresses(self) -> frozenset[str]:
        return _nvidia_reachable()

    def process_env_defaults(self) -> dict[str, str | Callable[[str | None], str]]:
        # NCCL registering the buffers captured in CUDA graphs gave wrong Cosmos3 SP4 images
        return {"NCCL_GRAPH_REGISTER": "0", **blackwell_ptxas_env()}

    def host_register(self, ptr: int, nbytes: int) -> bool:
        return host_memory.CUDA_HOST.register(ptr, nbytes)

    def host_unregister(self, ptr: int) -> bool:
        return host_memory.CUDA_HOST.unregister(ptr)


def loaded_rocm_library(prefix: str, maps: Path = Path("/proc/self/maps")) -> Path | None:
    """The library this process has mapped whose file name starts with ``prefix``
    (``libamdhip64.so``), as torch's ROCm wheel loads its own; None if there is none."""
    try:
        with open(maps) as lines:
            for line in lines:
                parts = line.split(maxsplit=5)
                if len(parts) < 6:
                    continue
                path = Path(parts[5].strip())
                if path.name.startswith(prefix):
                    return path
    except OSError:
        pass
    return None


def load_hip_runtime() -> ctypes.CDLL:
    """Open the ``libamdhip64`` shared library this process already mapped
    (as torch's ROCm wheel loads its own), without ever loading a second copy."""
    lib = loaded_rocm_library("libamdhip64.so")
    if lib is None:
        raise OSError("no libamdhip64.so is mapped in this process")
    # RTLD_NOLOAD binds only the copy torch already loaded: a second HIP
    # runtime in the process (the system ROCm's, say) would hold device state
    # and host registrations torch's copies never consult.
    return ctypes.CDLL(str(lib), mode=os.RTLD_NOLOAD | os.RTLD_LAZY)


def _hip_pci_address(device_index: int) -> str | None:
    """A ROCm device's PCI address with its function (``0000:83:00.1``), as
    ``hipDeviceGetPCIBusId`` of the HIP runtime torch loaded gives it; None if that fails."""
    try:
        # The CPU-only API server looks up PCI addresses to pin workers before torch initializes a device.
        get_bus_id = load_hip_runtime().hipDeviceGetPCIBusId
        get_bus_id.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        get_bus_id.restype = ctypes.c_int
        bus_id = ctypes.create_string_buffer(64)
        if get_bus_id(bus_id, len(bus_id), device_index) != 0:
            return None
        return bus_id.value.decode().lower() or None
    except (AssertionError, RuntimeError, OSError, AttributeError, ValueError):
        return None


_PCI_DEVICES = Path("/sys/bus/pci/devices")
# What libdrm names an AMD GPU whose PCI device id its amdgpu.ids file doesn't list. The copies
# that ROCm 7.2 and torch's ROCm wheels ship list the MI325X's virtual function (0x74b9) under no
# name, so torch gives a DigitalOcean MI325X this name. It is no one GPU's name.
AMD_UNNAMED = "AMD Radeon Graphics"
# The PCI device ids of the AMD GPUs M* is tuned on, by the names a complete amdgpu.ids gives
_AMD_PCI_NAMES = {
    0x74A1: "AMD Instinct MI300X",
    0x74B5: "AMD Instinct MI300X VF",
    0x74A5: "AMD Instinct MI325X",
    0x74B9: "AMD Instinct MI325X VF",
}


def _pci_device_id(address: str | None) -> int | None:
    """The PCI device id (``0x74b9``) sysfs gives the device at ``address``; None if it gives none."""
    if address is None:
        return None
    try:
        return int((_PCI_DEVICES / address / "device").read_text().strip(), 16)
    except (OSError, ValueError):
        return None


class RocmPlatform(Platform):
    name = "rocm"

    def is_rocm(self) -> bool:
        return True

    def arch(self, device=None) -> str:
        # "gfx942:sramecc+:xnack-": what follows the colon are target features
        return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]

    def device_name(self, device: int | None = None) -> str:
        # libdrm's name from its amdgpu.ids, unless that doesn't list the GPU's PCI id;
        # newer amdgpu.ids files spell "MI325X" as "Mi325X"
        name = torch.cuda.get_device_name(device)
        if name == AMD_UNNAMED:
            address = self.pci_address(torch.cuda.current_device() if device is None else device)
            name = _AMD_PCI_NAMES.get(_pci_device_id(address), name)
        return re.sub(r"^AMD Instinct Mi(?=\d)", "AMD Instinct MI", name)

    def inductor_overrides(self, num_tokens: int | None = None) -> dict[str, object]:
        # none until one is measured to help on AMD GPUs
        return {}

    def compile_pool_overrides(self) -> dict[str, object]:
        # Inductor's sidecar retires a pool that returned nothing for a minute
        # without waiting for it. A worker of the next pool forked meanwhile
        # inherits the old pool's shutdown lock held by a thread it doesn't
        # have, and hangs at its first full GC with the first job it took.
        return {"quiesce_async_compile_pool": False}

    def pci_address(self, device_index: int) -> str | None:
        # torch's properties carry no PCI function, so its address names function 0, another
        # device's address for a GPU at function 1 (an SR-IOV virtual function can sit there)
        return _hip_pci_address(device_index)

    def host_register(self, ptr: int, nbytes: int) -> bool:
        return host_memory.HIP_HOST.register(ptr, nbytes)

    def host_unregister(self, ptr: int) -> bool:
        return host_memory.HIP_HOST.unregister(ptr)


class XpuPlatform(Platform):
    name = "xpu"

    def is_xpu(self) -> bool:
        return True


class CpuPlatform(Platform):
    name = "cpu"

    def is_cpu(self) -> bool:
        return True
