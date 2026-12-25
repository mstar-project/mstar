"""The hardware platforms M* runs on, and what each reports about itself."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypeVar

import torch

from mstar.platforms import host_memory
from mstar.platforms.colocation import WorkerColocation
from mstar.platforms.mps import MpsDaemon
from mstar.platforms.ptxas import blackwell_ptxas_env

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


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
        """The GPU's architecture, e.g. ``sm_90`` or ``gfx942``; None if unknown.

        Cached per device index; resolve outside ``torch.compile``-traced
        regions and hot dispatch paths (Dynamo bypasses the platform cache).
        """
        return None

    def cuda_capability(self, device=None) -> tuple[int, int] | None:
        """NVIDIA compute capability; None on any other platform or for a non-CUDA device.

        Cached per device index; resolve outside ``torch.compile``-traced
        regions and hot dispatch paths (Dynamo bypasses the platform cache).
        """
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

    def fp8_dtype(self, device=None) -> torch.dtype | None:
        """The e4m3 format this GPU's matrix units multiply natively, or None
        when FP8 matrix multiply is unavailable (including non-GPU devices).
        AMD gfx942 (MI300X, MI325X) uses FNUZ (max finite 240); gfx950 and
        NVIDIA Ada+ use OCP (max finite 448).

        Resolve outside ``torch.compile``-traced regions and hot dispatch paths
        (Dynamo bypasses the platform cache).
        """
        return None

    def has_rowwise_fp8_gemm(self, device=None) -> bool:
        """Whether this GPU's architecture supports rowwise-scaled FP8 GEMMs
        (``torch._scaled_mm``): NVIDIA Hopper (sm_90) and newer, or AMD GPUs
        with native FP8 support (``fp8_dtype() is not None``).

        Answers from GPU architecture/capability only; does not run a live
        ``torch._scaled_mm`` probe against the installed torch/BLAS build.
        Resolve outside ``torch.compile``-traced regions.
        """
        return False

    def max_shared_mem_per_block(self, device=None) -> int | None:
        """Per-block shared memory (CUDA opt-in limit) or LDS (ROCm) in bytes,
        or None for non-GPU devices or platforms that do not report one.

        Cached per device index; resolve outside ``torch.compile``-traced
        regions and hot dispatch paths (Dynamo bypasses the platform cache and
        cannot trace Triton's C driver query).
        """
        return None

    def warp_size(self, device=None) -> int:
        """Hardware warp/wavefront width in lanes (32 on NVIDIA, 64 on CDNA)."""
        return 32

    def num_xcds(self, device=None) -> int:
        """Number of Accelerator Complex Dies (XCDs) visible on this device (1 off multi-XCD AMD GPUs)."""
        return 1

    def supports_external_capture_events(self) -> bool:
        """Whether an accelerator graph can record an externally created event
        during capture and synchronize on it after replay (CUDA graphs support
        external event recording; HIP graphs do not)."""
        return False

    def inductor_overrides(
        self,
        num_tokens: int | None = None,
        *,
        rows: int | None = None,
        is_packed: bool = False,
    ) -> dict[str, object]:
        """``torch._inductor.config`` values to patch in while the engine
        compiles a forward for ``num_tokens`` tokens (a capture bucket's count,
        or ``None`` when the forward serves any count), optionally qualified by
        the bucket's row count (``rows``) and whether it is a packed prefill
        bucket (``is_packed``).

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

    def visible_devices_env(
        self, devices: str | None, environ: Mapping[str, str],
    ) -> dict[str, str]:
        """Env vars that limit this process and its children to ``devices``
        (``mstar serve --gpus``). With None, check the current env and keep it,
        raising ValueError if it picks devices inconsistently.

        Runs before the first device call, so like process_env_defaults it is
        asked of the platform torch was built for.
        """
        return {} if devices is None else {"CUDA_VISIBLE_DEVICES": devices}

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

    def colocated_workers(self) -> WorkerColocation:
        """How workers sharing a GPU get their kernels to overlap, for a
        deployment with ``colocate_workers: true`` (or its alias ``mps: true``,
        see ``WorkerColocation``). Raises ValueError where this platform has no way."""
        raise ValueError(f"colocate_workers / mps: true needs an NVIDIA or AMD GPU, not {self!r}")

    def reset_cache(self) -> None:
        """Clear cached per-device and process-level hardware probes on this platform."""
        self.__dict__.pop("_device_cache", None)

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


def _cuda_device_index(device) -> tuple[bool, int | None]:
    """Resolve a ``torch.cuda`` device argument to ``(is_cuda, device_index)``.

    Returns ``(False, None)`` for non-CUDA devices (such as ``cpu`` or ``meta``).
    Returns ``(True, index)`` for CUDA devices, with ``index=None`` only when no
    explicit index was given and ``torch.cuda.current_device()`` is unavailable.
    """
    if isinstance(device, int) and not isinstance(device, bool):
        return True, device
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False, None
        if dev.index is not None:
            return True, dev.index
    try:
        return True, torch.cuda.current_device()
    except (AssertionError, RuntimeError):
        return True, None


def _cached_cuda_device_query(
    platform: Platform,
    field: str,
    device,
    query: Callable[[int | None], _T],
    *,
    cache_none: bool = True,
    source: object = None,
) -> _T | None:
    """Resolve a CUDA/ROCm device index and cache ``query(idx)`` per device on ``platform``."""
    is_cuda, idx = _cuda_device_index(device)
    if not is_cuda:
        return None
    per_device: dict[int | None, dict[tuple[str, object], object]] = platform.__dict__.setdefault("_device_cache", {})
    entry = per_device.setdefault(idx, {})
    key = (field, source)
    if key in entry:
        return entry[key]  # type: ignore[return-value]
    value = query(idx)
    if value is not None or cache_none:
        entry[key] = value
    return value


def _query_cuda_max_shared_mem(idx: int | None) -> int | None:
    """Query per-block shared memory / LDS in bytes for a CUDA/ROCm device.

    Prefers Triton's active driver (opt-in shared memory on NVIDIA, LDS on ROCm)
    and falls back to ``torch.cuda.get_device_properties`` when Triton is absent.
    """
    try:
        import triton

        return int(
            triton.runtime.driver.active.utils.get_device_properties(
                0 if idx is None else idx,
            )["max_shared_mem"]
        )
    except (ImportError, AttributeError, KeyError, RuntimeError, TypeError, OSError, subprocess.SubprocessError):
        pass
    try:
        props = torch.cuda.get_device_properties(idx)
    except (AssertionError, RuntimeError):
        return None
    val = getattr(props, "shared_memory_per_block_optin", None) or getattr(
        props, "shared_memory_per_block", None
    )
    return None if val is None else int(val)


def _query_rocm_warp_size(idx: int | None) -> int | None:
    try:
        ws = getattr(torch.cuda.get_device_properties(idx), "warp_size", None)
        return int(ws) if ws else 64
    except (AssertionError, RuntimeError):
        return None


def _normalize_visible_devices(value: str) -> list[str]:
    """Split a comma-separated device list, ignoring whitespace around entries."""
    return [entry.strip() for entry in value.split(",") if entry.strip()]


class CudaPlatform(Platform):
    name = "cuda"

    def is_cuda(self) -> bool:
        return True

    def arch(self, device=None) -> str | None:
        capability = self.cuda_capability(device)
        return None if capability is None else f"sm_{capability[0]}{capability[1]}"

    def cuda_capability(self, device=None) -> tuple[int, int] | None:
        # a CPU device (tests that drive GPU resources with stand-ins) has none
        getter = torch.cuda.get_device_capability
        return _cached_cuda_device_query(self, "capability", device, getter, source=getter)

    def has_block_scaled_gemm(self, device=None) -> bool:
        return self.has_cuda_capability(10, 0, device)

    def device_name(self, device: int | None = None) -> str:
        return torch.cuda.get_device_name(device)

    def fp8_dtype(self, device=None) -> torch.dtype | None:
        # Ada (sm_89) and newer
        return torch.float8_e4m3fn if self.has_cuda_capability(8, 9, device) else None

    def has_rowwise_fp8_gemm(self, device=None) -> bool:
        # Hopper (sm_90) and newer
        return self.has_cuda_capability(9, 0, device)

    def max_shared_mem_per_block(self, device=None) -> int | None:
        return _cached_cuda_device_query(
            self, "max_shared_mem", device, _query_cuda_max_shared_mem, cache_none=False,
        )

    def supports_external_capture_events(self) -> bool:
        return True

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

    def colocated_workers(self) -> WorkerColocation:
        # a CUDA MPS control daemon of the conductor's own; processes on one
        # GPU time-slice without it
        return MpsDaemon()


def loaded_rocm_libraries(prefix: str, maps: Path = Path("/proc/self/maps")) -> frozenset[Path]:
    """Distinct mapped shared libraries in ``maps`` whose file name starts with ``prefix``
    (e.g. ``libamdhip64.so``, ``libhipblaslt.so``); empty if none or unreadable."""
    paths: set[Path] = set()
    try:
        with open(maps) as lines:
            for line in lines:
                parts = line.split(maxsplit=5)
                if len(parts) < 6:
                    continue
                mapped = parts[5].strip().removesuffix(" (deleted)").strip()
                if not mapped:
                    continue
                path = Path(mapped)
                if path.name.startswith(prefix):
                    paths.add(Path(os.path.realpath(mapped)) if os.path.exists(mapped) else path)
    except OSError:
        return frozenset()
    return frozenset(paths)


def loaded_rocm_library(prefix: str, maps: Path = Path("/proc/self/maps")) -> Path | None:
    """One mapped library whose file name starts with ``prefix``, or None if there is none."""
    return min(loaded_rocm_libraries(prefix, maps), default=None)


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


_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
_PCI_ADDR_RE = re.compile(r"^([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-9a-fA-F]+)$")


def _kfd_num_xcds(address: str | None, nodes: Path | None = None) -> int | None:
    """Real ``num_xcc`` from Linux KFD sysfs for the GPU at PCI ``address``; None if unreadable or absent."""
    if address is None or (match := _PCI_ADDR_RE.match(address)) is None:
        return None
    target_domain = int(match[1], 16)
    target_location = (int(match[2], 16) << 8) | (int(match[3], 16) << 3) | int(match[4], 16)
    try:
        entries = list((_KFD_NODES if nodes is None else nodes).iterdir())
    except OSError:
        return None
    for node in entries:
        try:
            text = (node / "properties").read_text()
        except OSError:
            continue
        props: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("domain", "location_id", "num_xcc"):
                try:
                    props[parts[0]] = int(parts[1], 0)
                except ValueError:
                    continue
        if (
            props.get("domain") == target_domain
            and props.get("location_id") == target_location
            and (xcc := props.get("num_xcc")) is not None
            and xcc > 0
        ):
            return xcc
    return None


def hipblaslt_stack() -> str | None:
    """Identity for tuned ROCm solution IDs. A later import can map another copy."""
    hip = torch.version.hip
    if not hip:
        return None
    paths = loaded_rocm_libraries("libhipblaslt.so")
    if len(paths) > 1:
        logger.warning(
            "multiple libhipblaslt libraries mapped (%s); skipping tuned hipBLASLt solutions",
            ", ".join(sorted(str(p) for p in paths)),
        )
        return None
    suffix = f"-{next(iter(paths)).name}" if paths else ""
    return f"hip-{hip}{suffix}".replace("+", "_")


class RocmPlatform(Platform):
    name = "rocm"

    def is_rocm(self) -> bool:
        return True

    def arch(self, device=None) -> str | None:
        getter = torch.cuda.get_device_properties
        return _cached_cuda_device_query(
            self,
            "arch",
            device,
            # "gfx942:sramecc+:xnack-": what follows the colon are target features
            lambda idx: getter(idx).gcnArchName.split(":")[0],
            source=getter,
        )

    # CDNA3 (MI300X, MI325X) multiplies FNUZ e4m3; CDNA4 (MI350X, MI355X) multiplies OCP e4m3
    FP8_DTYPES: dict[str, torch.dtype] = {
        "gfx942": torch.float8_e4m3fnuz,
        "gfx950": torch.float8_e4m3fn,
    }

    def fp8_dtype(self, device=None) -> torch.dtype | None:
        arch = self.arch(device)
        return None if arch is None else self.FP8_DTYPES.get(arch)

    def has_rowwise_fp8_gemm(self, device=None) -> bool:
        return self.fp8_dtype(device) is not None

    def max_shared_mem_per_block(self, device=None) -> int | None:
        return _cached_cuda_device_query(
            self, "max_shared_mem", device, _query_cuda_max_shared_mem, cache_none=False,
        )

    def warp_size(self, device=None) -> int:
        ws = _cached_cuda_device_query(
            self, "warp_size", device, _query_rocm_warp_size, cache_none=False,
        )
        return 64 if ws is None else ws

    # Fallback gfx942 XCD count by enabled CU count when KFD sysfs is unreadable:
    # MI300X/MI325X (304 -> 8), MI300A (228 -> 6), MI308X (80 -> 4).
    # CPX partitions (38 CUs) and unknown SKUs fall back to 1 (disables XCD remap safely).
    _GFX942_XCDS_BY_CUS: dict[int, int] = {304: 8, 228: 6, 80: 4}

    def _query_num_xcds(self, idx: int | None) -> int | None:
        if idx is not None and (xcds := _kfd_num_xcds(self.pci_address(idx))) is not None:
            return xcds
        try:
            arch = self.arch(idx)
            if arch is None:
                return None
            cus = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        except (AssertionError, AttributeError, RuntimeError):
            return None
        if arch == "gfx942":
            return self._GFX942_XCDS_BY_CUS.get(cus, 1)
        if arch == "gfx950":
            return 8 if cus >= 256 else 1
        return 1

    def num_xcds(self, device=None) -> int:
        xcds = _cached_cuda_device_query(
            self, "num_xcds", device, self._query_num_xcds, cache_none=False,
        )
        return 1 if xcds is None else xcds

    def supports_external_capture_events(self) -> bool:
        return False

    def device_name(self, device: int | None = None) -> str:
        # libdrm's name from its amdgpu.ids, unless that doesn't list the GPU's PCI id;
        # newer amdgpu.ids files spell "MI325X" as "Mi325X"
        name = torch.cuda.get_device_name(device)
        if name == AMD_UNNAMED:
            address = self.pci_address(torch.cuda.current_device() if device is None else device)
            name = _AMD_PCI_NAMES.get(_pci_device_id(address), name)
        return re.sub(r"^AMD Instinct Mi(?=\d)", "AMD Instinct MI", name)

    # Captured buckets up to this many tokens autotune GEMMs over ATen (hipBLASLt) only.
    # Acts only where a capture compiles under max-autotune: at -O2, and at every compile
    # level for captures that pin max-autotune-no-cudagraphs (e.g. Orpheus, Higgs Audio).
    # Captures that follow the default -O1 level run no GEMM template search.
    ATEN_GEMM_MAX_TOKENS = 32

    def inductor_overrides(
        self,
        num_tokens: int | None = None,
        *,
        rows: int | None = None,
        is_packed: bool = False,
    ) -> dict[str, object]:
        # At small decode sizes, Inductor's autotuner timings for Triton GEMM templates vs
        # hipBLASLt on MI300X sit above in-graph kernel times and vary across compiles, so
        # restricting small buckets to ATen keeps decode GEMMs on hipBLASLt.
        del rows, is_packed
        if num_tokens is not None and num_tokens <= self.ATEN_GEMM_MAX_TOKENS:
            return {"max_autotune_gemm_backends": "ATEN"}
        return {}

    def compile_pool_overrides(self) -> dict[str, object]:
        # Inductor's sidecar retires a pool that returned nothing for a minute
        # without waiting for it. A worker of the next pool forked meanwhile
        # inherits the old pool's shutdown lock held by a thread it doesn't
        # have, and hangs at its first full GC with the first job it took.
        return {"quiesce_async_compile_pool": False}

    def process_env_defaults(self) -> dict[str, str | Callable[[str | None], str]]:
        return {
            # Disable two non-deterministic MIOpen split-K implicit-GEMM XDLOPS conv solvers
            # (forward and backward-data; transposed convs such as LTX-2.5's vocoder upsamplers
            # hit the backward-data path).
            "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_FWD_GTC_XDLOPS_NHWC": "0",
            "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_ASM_BWD_GTC_XDLOPS_NHWC": "0",
            # StaticTritonLauncher._load_kernel raises hipErrorFileNotFound (CUDA driver error 301)
            # in torch/_inductor/runtime/static_triton_launcher.py on torch 2.12.1+rocm7.2 +
            # triton 3.7.1 during Qwen3.5-0.8B decode graph capture at both -O0 and -O1.
            "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "0",
        }

    def pci_address(self, device_index: int) -> str | None:
        # torch's properties carry no PCI function, so its address names function 0, another
        # device's address for a GPU at function 1 (an SR-IOV virtual function can sit there)
        return _hip_pci_address(device_index)

    def visible_devices_env(
        self, devices: str | None, environ: Mapping[str, str],
    ) -> dict[str, str]:
        # HIP (and torch on ROCm) prefer HIP_VISIBLE_DEVICES over
        # CUDA_VISIBLE_DEVICES, so set both or a stale value wins.
        if devices is not None:
            return {"CUDA_VISIBLE_DEVICES": devices, "HIP_VISIBLE_DEVICES": devices}
        hip = environ.get("HIP_VISIBLE_DEVICES")
        cuda = environ.get("CUDA_VISIBLE_DEVICES")
        if (
            hip is not None
            and cuda is not None
            and _normalize_visible_devices(hip) != _normalize_visible_devices(cuda)
        ):
            raise ValueError(
                f"HIP_VISIBLE_DEVICES={hip!r} and CUDA_VISIBLE_DEVICES={cuda!r} "
                "disagree and HIP uses the first. Unset one or pass --gpus"
            )
        return {}

    def host_register(self, ptr: int, nbytes: int) -> bool:
        return host_memory.HIP_HOST.register(ptr, nbytes)

    def host_unregister(self, ptr: int) -> bool:
        return host_memory.HIP_HOST.unregister(ptr)

    def colocated_workers(self) -> WorkerColocation:
        # AMD GPUs schedule independent hardware queues per process without a daemon;
        # overlap gains for a given pair of workers are unmeasured on AMD.
        logger.info(
            "colocate_workers / mps: true on ROCm: nothing to start, the GPU schedules the workers' queues itself"
        )
        return WorkerColocation()


class XpuPlatform(Platform):
    name = "xpu"

    def is_xpu(self) -> bool:
        return True


class CpuPlatform(Platform):
    name = "cpu"

    def is_cpu(self) -> bool:
        return True
