"""Engine knobs resolve as env var, then the deployment config's ``knobs:``
block, then the default; a malformed config block fails at startup."""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

import pytest

from mstar.utils import knobs


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for var in knobs.KNOBS.values():
        monkeypatch.delenv(var, raising=False)
    knobs.configure(None)
    yield
    knobs.configure(None)


def test_env_then_config_then_default(monkeypatch):
    knobs.configure({"kv_chain_lazy_steps": 4, "ingraph_decode_rope": True})
    assert knobs.kv_chain_lazy_steps() == 4 and knobs.ingraph_decode_rope() is True
    assert knobs.kv_pinned_indptrs() is False, "unset in both: the default"
    monkeypatch.setenv("MSTAR_INGRAPH_DECODE_ROPE", "0")
    assert knobs.ingraph_decode_rope() is False, "a set env var wins"
    # scripts export an empty variable to mean "not set"
    monkeypatch.setenv("MSTAR_KV_CHAIN_LAZY_STEPS", "")
    assert knobs.kv_chain_lazy_steps() == 4, "an empty env var defers to the config"


@pytest.mark.parametrize("bad", [{"kv_chain_lazy_stpes": 4}, {"kv_chain_lazy_steps": "4"}])
def test_a_malformed_block_fails_the_startup_check(bad):
    with pytest.raises(ValueError):
        knobs.check(bad)


def test_the_in_graph_sampler_scatter_is_on_by_default(monkeypatch):
    assert knobs.sampler_ingraph_scatter() is True and knobs.sampler_slots() == 4096
    knobs.configure({"sampler_ingraph_scatter": False})
    assert knobs.sampler_ingraph_scatter() is False
    monkeypatch.setenv("MSTAR_SAMPLER_INGRAPH_SCATTER", "1")
    assert knobs.sampler_ingraph_scatter() is True


@pytest.mark.parametrize("value", [0, -1, True, "512"])
def test_a_decode_step_holds_a_positive_number_of_requests(value):
    knobs.configure({"decode_step_requests": 512})
    assert knobs.decode_step_requests() == 512
    with pytest.raises(ValueError, match="positive integer"):
        knobs.check({"decode_step_requests": value})


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_the_environment_cant_ask_for_a_decode_step_with_no_requests(monkeypatch, value):
    monkeypatch.setenv("MSTAR_DECODE_STEP_REQUESTS", value)
    with pytest.raises(ValueError, match="positive integer"):
        knobs.decode_step_requests()


def test_step_thread_core_from_the_config_and_the_environment(monkeypatch):
    assert knobs.step_thread_core() == "auto"
    # yaml reads a bare off as False
    for value, expected in ((False, "off"), (True, "auto"), ("auto", "auto"), ("always", "always"),
                            ("Siblings", "siblings"), ("OFF", "off"), (12, 12)):
        knobs.configure({"step_thread_core": value})
        assert knobs.step_thread_core() == expected
    monkeypatch.setenv("MSTAR_STEP_THREAD_CORE", "off")
    assert knobs.step_thread_core() == "off"
    monkeypatch.setenv("MSTAR_STEP_THREAD_CORE", "7")
    assert knobs.step_thread_core() == 7
    monkeypatch.setenv("MSTAR_STEP_THREAD_CORE", "first")
    with pytest.raises(ValueError, match="MSTAR_STEP_THREAD_CORE"):
        knobs.step_thread_core()


@pytest.mark.parametrize("value", [-1, "on", "3-4", 1.5])
def test_a_bad_step_thread_core_fails_the_startup_check(value):
    with pytest.raises(ValueError, match="step_thread_core"):
        knobs.check({"step_thread_core": value})


def test_idle_hold_from_the_config_and_the_environment(monkeypatch):
    assert knobs.idle_hold() == "off"
    # yaml reads a bare off as False
    for value, expected in ((False, "off"), ("qos", "qos"), ("OFF", "off")):
        knobs.configure({"idle_hold": value})
        assert knobs.idle_hold() == expected
    monkeypatch.setenv("MSTAR_IDLE_HOLD", "qos")
    assert knobs.idle_hold() == "qos"
    monkeypatch.setenv("MSTAR_IDLE_HOLD", "cstate")
    with pytest.raises(ValueError, match="MSTAR_IDLE_HOLD"):
        knobs.idle_hold()


@pytest.mark.parametrize("value", [True, 1, "spin"])
def test_a_bad_idle_hold_fails_the_startup_check(value):
    with pytest.raises(ValueError, match="idle_hold"):
        knobs.check({"idle_hold": value})


def test_step_threads_from_the_config_and_the_environment(monkeypatch):
    assert knobs.step_threads() == "threaded"
    knobs.configure({"step_threads": "serial"})
    assert knobs.step_threads() == "serial"
    monkeypatch.setenv("MSTAR_STEP_THREADS", "threaded")
    assert knobs.step_threads() == "threaded"


@pytest.mark.parametrize("value", ["inline", True, 1])
def test_a_bad_step_threads_fails_the_startup_check(value):
    with pytest.raises(ValueError, match="step_threads"):
        knobs.check({"step_threads": value})

