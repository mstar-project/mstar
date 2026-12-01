"""The LoRA Triton kernels size their launch configs by the shared memory a block may use,
read from Triton's driver: the opt-in limit on NVIDIA, the LDS on AMD, whose torch device
properties have no ``shared_memory_per_block_optin``. Host-side, so this runs without a GPU."""

import types

import pytest

tb = pytest.importorskip("mstar.engine.resources.lora.triton_backend")


def test_the_limit_is_what_triton_compiles_against(monkeypatch):
    asked = []

    def get_device_properties(index):
        asked.append(index)
        return {"max_shared_mem": 65536}  # an MI300X's LDS a block

    driver = types.SimpleNamespace(active=types.SimpleNamespace(
        utils=types.SimpleNamespace(get_device_properties=get_device_properties)))
    monkeypatch.setattr(tb.triton, "runtime", types.SimpleNamespace(driver=driver), raising=False)
    tb._smem_limit.cache_clear()
    try:
        assert tb._smem_limit(3) == 65536
        assert asked == [3]
    finally:
        tb._smem_limit.cache_clear()
