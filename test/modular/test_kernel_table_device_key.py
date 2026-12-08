"""``device_key``: an AMD GPU passed through SR-IOV reads the bare GPU's table, and one that
libdrm can't name reads its table by PCI id."""

from types import SimpleNamespace

import pytest
import torch

from mstar.kernels import table


def _fake_platform(monkeypatch, rocm: bool) -> None:
    from mstar import platforms

    platform = SimpleNamespace(
        is_rocm=lambda: rocm, is_cuda=lambda: not rocm, arch=lambda device=None: "gfx942" if rocm else None,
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
    _fake_platform(monkeypatch, rocm)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: gpu)
    key = table.device_key(0)
    assert key.name == expected
    assert key.stems()[0] == table.file_stem(expected)


@pytest.mark.parametrize(("pci_id", "expected"), [
    (0x74B9, "AMD Instinct MI325X"),  # the DigitalOcean MI325X: a VF libdrm 2.4.12x can't name
    (0x74A5, "AMD Instinct MI325X"),
    (0x74B5, "AMD Instinct MI300X"),
    (0x74A1, "AMD Instinct MI300X"),
    # an id no table is tuned for, or one sysfs doesn't give, keeps libdrm's name
    (0x1234, "AMD Radeon Graphics"),
    (None, "AMD Radeon Graphics"),
])
def test_an_unnamed_amd_gpu_reads_its_table_by_pci_id(monkeypatch, pci_id, expected):
    _fake_platform(monkeypatch, True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "AMD Radeon Graphics")
    monkeypatch.setattr(table, "_amd_pci_device_id", lambda device: pci_id)
    key = table.device_key(0)
    assert key.name == expected
    assert key.stems() == (table.file_stem(expected), "gfx942")


def test_the_pci_id_comes_from_sysfs_at_the_devices_address(monkeypatch, tmp_path):
    from mstar import platforms

    monkeypatch.setattr(platforms, "resolve_platform", lambda: SimpleNamespace(
        pci_address=lambda device: "0000:83:00.0",
    ))
    opened = []
    real_path = table.Path

    def fake_path(p):
        opened.append(str(p))
        return real_path(tmp_path / "device")

    (tmp_path / "device").write_text("0x74b9\n")
    monkeypatch.setattr(table, "Path", fake_path)
    assert table._amd_pci_device_id(0) == 0x74B9
    assert opened == ["/sys/bus/pci/devices/0000:83:00.0/device"]
    (tmp_path / "device").unlink()
    assert table._amd_pci_device_id(0) is None
