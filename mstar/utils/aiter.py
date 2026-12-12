"""Cached AITER import availability probing."""

from __future__ import annotations

import functools
import importlib

from mstar.kernels.registry import on_reset
from mstar.platforms import current_platform


@functools.cache
def unavailable_reason(module: str, symbols: tuple[str, ...] = ()) -> str | None:
    """Why ``module`` (and each of ``symbols`` on it) cannot be used in this
    process, or None when it is ready.

    Returns immediately off ROCm without importing anything; on ROCm imports
    ``module`` so broken wheels or missing shared libraries fail with the
    underlying error (unlike ``importlib.util.find_spec``). Cached per
    ``(module, symbols)`` and cleared on ``mstar.kernels.registry.reset_lookups()``.
    """
    if not current_platform.is_rocm():
        return f"AITER requires ROCm, not {current_platform!r}"
    try:
        mod = importlib.import_module(module)
        for symbol in symbols:
            if not hasattr(mod, symbol):
                return f"AttributeError: module {module!r} has no attribute {symbol!r}"
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


on_reset(unavailable_reason.cache_clear)
