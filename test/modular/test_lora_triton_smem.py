"""LoRA and code-predictor Triton kernels read per-block shared memory through
``current_platform.max_shared_mem_per_block`` (the opt-in limit on NVIDIA, LDS
on AMD, whose torch device properties have no ``shared_memory_per_block_optin``).
Host-side, so this runs without a GPU."""

import types

import pytest
import torch

from mstar.model.components import code_predictor_kernels as cpk

tb = pytest.importorskip("mstar.engine.resources.lora.triton_backend")


@pytest.fixture(autouse=True)
def _clear_smem_caches():
    tb._smem_limit.cache_clear()
    cpk._shared_memory_per_block.cache_clear()
    yield
    tb._smem_limit.cache_clear()
    cpk._shared_memory_per_block.cache_clear()


def test_lora_smem_limit_delegates_to_current_platform_and_caches(monkeypatch):
    asked = []

    def max_shared_mem_per_block(device=None):
        asked.append(device)
        return 65536  # MI300X LDS per block

    monkeypatch.setattr(
        tb, "current_platform",
        types.SimpleNamespace(max_shared_mem_per_block=max_shared_mem_per_block),
    )
    assert tb._smem_limit(3) == 65536
    assert tb._smem_limit(3) == 65536
    assert asked == [3]


def test_lora_smem_limit_raises_when_platform_reports_none(monkeypatch):
    monkeypatch.setattr(
        tb, "current_platform",
        types.SimpleNamespace(max_shared_mem_per_block=lambda device=None: None),
    )
    with pytest.raises(RuntimeError, match="shared memory"):
        tb._smem_limit(0)


def test_code_predictor_smem_limit_delegates_to_current_platform_and_caches(monkeypatch):
    asked = []

    def max_shared_mem_per_block(device=None):
        asked.append(device)
        return 65536

    monkeypatch.setattr(
        cpk, "current_platform",
        types.SimpleNamespace(max_shared_mem_per_block=max_shared_mem_per_block),
    )
    dev = torch.device("cuda", 3)
    assert cpk._shared_memory_per_block(dev) == 65536
    assert cpk._shared_memory_per_block(dev) == 65536
    assert asked == [dev]


def test_code_predictor_smem_limit_raises_when_platform_reports_none(monkeypatch):
    monkeypatch.setattr(
        cpk, "current_platform",
        types.SimpleNamespace(max_shared_mem_per_block=lambda device=None: None),
    )
    with pytest.raises(RuntimeError, match="shared memory"):
        cpk._shared_memory_per_block(torch.device("cpu"))
