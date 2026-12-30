"""Says in the first seconds of a start what this machine lacks to serve a config, before any weights load."""

from __future__ import annotations

import errno
import functools
import os
import shutil
import socket
import subprocess
import sys
import sysconfig
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path


@functools.cache
def check_can_serve(config_path: str, host: str, port: int) -> None:
    """Print one line for each thing missing, and exit if the start can't succeed without it. Cached because
    ``mstar serve`` asks before its banner, and the server's ``main``, which it then calls, asks for ``mstar-serve``."""
    from mstar.conductor.workers import accelerator_type

    device_type = accelerator_type()
    for warning in _missing_build_tools(device_type):
        print(f"mstar: warning: {warning}", file=sys.stderr)
    problems = [_no_rust_extension(), _port_taken(host, port), _too_few_gpus(config_path, device_type)]
    if any(problems):
        sys.exit("\n".join(f"mstar: {problem}" for problem in problems if problem))


def _no_rust_extension() -> str | None:
    from mstar.graph.runtime.utils import CHECKOUT_RUST, is_mstar_rust_crate, require_rust_extension

    if is_mstar_rust_crate(CHECKOUT_RUST):
        try:
            require_rust_extension()
        except ImportError as e:  # missing or stale, with the command that builds it
            return str(e)
        return None
    if find_spec("mstar_rust") is not None:
        return None
    # Pinned, since pip leaves a same-version install in place, and --no-deps, so PyTorch stays as it is.
    try:
        reinstall = f"--force-reinstall --no-deps mstar-ai=={version('mstar-ai')}"
    except PackageNotFoundError:
        reinstall = "--force-reinstall mstar-ai"
    return (
        "this mstar-ai install has no mstar_rust extension, so it can only run the client. On Linux (x86_64 or "
        "aarch64, glibc 2.28 or newer) with CPython 3.12 to 3.14 (not free-threaded), "
        f"`pip install {reinstall}` gets the wheel that serves."
    )


def _port_taken(host: str, port: int) -> str | None:
    host = os.environ.get("MSTAR_SERVER_HOST", host)  # mstar-server binds this one over --host
    try:
        addresses = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM)
    except OSError:
        return None
    # mstar-server takes the first address that binds
    if not all(_in_use(family, address) for family, *_, address in addresses):
        return None
    return (f"port {port} on {host} is already in use. Stop what listens there (`ss -ltnp | grep :{port}` shows it), "
            "or pick another with --port.")


def _in_use(family: int, address: tuple) -> bool:
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as mstar-server: a port just closed is free
            s.bind(address)
    except OSError as e:
        return e.errno == errno.EADDRINUSE
    return False


def _too_few_gpus(config_path: str, device_type: str) -> str | None:
    import torch

    from mstar.conductor.workers import deployment_workers
    from mstar.utils.config_yaml import load_config

    if device_type == "cpu":
        return None
    devices = deployment_workers(load_config(config_path), device_type).devices
    needed = max((torch.device(device).index + 1 for device in devices), default=0)
    visible = torch.accelerator.device_count()
    if needed <= visible:
        return None
    limit = os.environ.get("CUDA_VISIBLE_DEVICES")
    shown = f"{visible} {'is' if visible == 1 else 'are'} visible" + (
        f" (CUDA_VISIBLE_DEVICES={limit})" if limit is not None else "")
    return (f"{Path(config_path).name} places its nodes on {needed} GPUs, and {shown}. Make {needed} visible, or pass "
            f"--config with a YAML whose node_groups fit on {visible}.")


def _missing_build_tools(device_type: str) -> list[str]:
    """What the kernel builds of a first start need on NVIDIA GPUs. Only warnings, since not every model builds any."""
    from mstar.platforms import built_for_platform

    if device_type != "cuda" or not built_for_platform().is_cuda():  # PyTorch calls AMD's GPUs cuda too
        return []
    missing = []
    # Triton builds a C extension on first use: triton.runtime.build
    named = os.environ.get("CC")
    if not (shutil.which(named) if named is not None else shutil.which("gcc") or shutil.which("clang")):
        missing.append(
            f"no C compiler ({f'CC={named}' if named is not None else 'gcc or clang'}), which Triton needs. If this "
            "start fails, install one (on Ubuntu, `apt install build-essential`).")
    scheme = sysconfig.get_default_scheme().replace("posix_local", "posix_prefix")
    headers = sysconfig.get_paths(scheme=scheme)["include"]
    if not os.path.isfile(os.path.join(headers, "Python.h")):
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        missing.append(
            f"no Python.h in {headers}, which Triton needs. If this start fails, recreate the environment with "
            f"`uv venv --managed-python --python {python} --seed`, or `apt install python{python}-dev`.")
    if find_spec("flashinfer") is not None and not _has_prebuilt_flashinfer():
        nvcc = _flashinfer_nvcc()
        if nvcc is None:
            problem = "no nvcc, which FlashInfer needs to build its kernels"
        # FlashInfer passes every build --compress-mode, which CUDA 12.0's nvcc rejects
        elif "--compress-mode" not in subprocess.run(
                [nvcc, "--help"], capture_output=True, text=True, check=False).stdout:
            problem = f"{nvcc} is too old to build FlashInfer's kernels"
        else:
            return missing
        missing.append(
            f"{problem}. If this start fails, run `flashinfer install-jit-cache-wheel --mode minimal` to install them "
            "prebuilt, or install CUDA toolkit 12.9 or newer and set CUDA_HOME to it.")
    return missing


def _has_prebuilt_flashinfer() -> bool:
    try:  # flashinfer.jit.env ignores prebuilt kernels of another version
        return version("flashinfer-jit-cache").split("+")[0] == version("flashinfer-python").split("+")[0]
    except PackageNotFoundError:
        return False


def _flashinfer_nvcc() -> str | None:
    """The nvcc FlashInfer builds with, found as ``flashinfer.jit.cpp_ext`` finds it; importing that takes 2 s
    and initializes CUDA."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home is None:
        on_path = shutil.which("nvcc")
        home = os.path.dirname(os.path.dirname(on_path)) if on_path else "/usr/local/cuda"
    return shutil.which(os.environ.get("FLASHINFER_NVCC", os.path.join(home, "bin/nvcc")))
