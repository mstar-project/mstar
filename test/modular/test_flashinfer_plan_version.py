"""The direct planner's version gate says what to do on the platform it runs on: an NVIDIA install
is told to take the checked FlashInfer; a ROCm install runs AMD's fork, which NVIDIA's package
must not replace, so it gets an INFO line (still noting ``plan()`` is slower) and no install
command."""

import logging
import sys
import types

import pytest

from mstar.engine.resources.attn import wrappers


@pytest.mark.parametrize("rocm", [False, True], ids=["cuda", "rocm"])
def test_an_unchecked_version_says_what_to_do_on_its_platform(monkeypatch, caplog, rocm):
    monkeypatch.setitem(sys.modules, "flashinfer",
                        types.SimpleNamespace(__version__="0.6.18+amd.2" if rocm else "0.6.0"))
    monkeypatch.setattr(wrappers, "current_platform", types.SimpleNamespace(is_rocm=lambda: rocm))
    wrappers._direct_plan_supported.cache_clear()
    try:
        with caplog.at_level(logging.INFO, logger=wrappers.logger.name):
            assert wrappers._direct_plan_supported() is False
    finally:
        wrappers._direct_plan_supported.cache_clear()
    (record,) = [r for r in caplog.records if "plan()" in r.getMessage()]
    msg = record.getMessage()
    if rocm:
        assert record.levelno == logging.INFO
        assert "AMD's fork" in msg
        assert "which is slower" in msg
        assert "flashinfer-python" not in msg
    else:
        assert record.levelno == logging.WARNING
        assert "which is slower" in msg
        assert "pip install flashinfer-python==" in msg
