"""``device_key``: an AMD GPU passed through SR-IOV reads the bare GPU's table, and one that
the platform can't name reads only its architecture's file."""

from types import SimpleNamespace

import pytest
import torch

from mstar.kernels import table
from mstar.platforms import CudaPlatform, RocmPlatform
from mstar.platforms.interface import AMD_UNNAMED


def _fake_platform(monkeypatch, rocm: bool, name: str) -> None:
    from mstar import platforms

    platform = SimpleNamespace(
        is_rocm=lambda: rocm, is_cuda=lambda: not rocm, arch=lambda device=None: "gfx942" if rocm else None,
        device_name=lambda device=None: name,
    )
    monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)


@pytest.mark.parametrize(("gpu", "rocm", "expected"), [
    ("AMD Instinct MI325X VF", True, "AMD Instinct MI325X"),
    ("AMD Instinct MI325X", True, "AMD Instinct MI325X"),
    ("AMD Instinct MI300X VF", True, "AMD Instinct MI300X"),
    # newer amdgpu.ids files spell the MI325X VF "Mi325X"
    ("AMD Instinct Mi325X VF", True, "AMD Instinct MI325X"),
    # only AMD names drop the suffix
    ("Some GPU VF", False, "Some GPU VF"),
])
def test_a_virtual_function_reads_its_gpus_table(monkeypatch, gpu, rocm, expected):
    from mstar import platforms

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: gpu)
    real = RocmPlatform() if rocm else CudaPlatform()
    platform = SimpleNamespace(
        is_rocm=real.is_rocm, is_cuda=real.is_cuda,
        arch=lambda device=None: "gfx942" if rocm else None,
        device_name=real.device_name,
    )
    monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
    key = table.device_key(0)
    assert key.name == expected
    assert key.stems()[0] == table.file_stem(expected)


def test_an_amd_gpu_the_platform_cant_name_reads_only_its_architectures_file(monkeypatch):
    """Under libdrm's name, which every AMD GPU it can't name shares."""
    _fake_platform(monkeypatch, True, AMD_UNNAMED)
    key = table.device_key(0)
    assert key.name == AMD_UNNAMED
    assert key.stems() == ("gfx942",)


def test_no_lookup_reads_a_table_under_libdrms_fallback_name(tmp_path):
    """One left in MSTAR_KERNEL_TABLES by an older sweep would configure every AMD GPU libdrm can't
    name; the GPU's architecture's file is still read."""
    files = list(table.candidate_files("moe_gemm", table.DeviceKey(AMD_UNNAMED, "gfx942"), (tmp_path,)))
    assert files == [tmp_path / "moe_gemm" / "gfx942.json"]
