"""Unit tests for ``mstar.utils.aiter.unavailable_reason``."""

from types import SimpleNamespace

from mstar import platforms
from mstar.kernels import registry
from mstar.platforms import CudaPlatform, RocmPlatform
from mstar.utils import aiter as aiter_utils
from mstar.utils.aiter import unavailable_reason


def test_unavailable_reason_respects_platform_preserves_load_error_and_resets(monkeypatch):
    """Off ROCm returns immediately without importing; on ROCm runs a real import, checks
    symbols, preserves load errors, and clears on registry.reset_lookups()."""
    imports = []

    def fail_import(name):
        imports.append(name)
        raise AssertionError("imported off ROCm")

    monkeypatch.setattr(platforms, "resolve_platform", CudaPlatform)
    monkeypatch.setattr(aiter_utils.importlib, "import_module", fail_import)
    reason = unavailable_reason("aiter", ("flash_attn_func",))
    assert reason is not None and "ROCm" in reason and imports == []

    # Switching to ROCm requires reset_lookups() to clear the cached probe
    monkeypatch.setattr(platforms, "resolve_platform", RocmPlatform)
    registry.reset_lookups()
    monkeypatch.setattr(
        aiter_utils.importlib, "import_module",
        lambda name: (_ for _ in ()).throw(OSError("broken wheel: missing .so")),
    )
    assert unavailable_reason("aiter", ("flash_attn_func",)) == "OSError: broken wheel: missing .so"

    # Real module with/without requested symbol, cached until reset
    registry.reset_lookups()
    calls = []

    def ok_import(name):
        calls.append(name)
        return SimpleNamespace(flash_attn_func=object())

    monkeypatch.setattr(aiter_utils.importlib, "import_module", ok_import)
    assert unavailable_reason("aiter", ("flash_attn_func",)) is None
    assert unavailable_reason("aiter", ("flash_attn_func",)) is None
    assert calls == ["aiter"]
    missing = unavailable_reason("aiter", ("flash_attn_func", "missing_fn"))
    assert missing is not None and "missing_fn" in missing
