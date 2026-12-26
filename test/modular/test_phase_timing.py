"""Phase timing has one owner, ``mstar.utils.profiler``: its recorders read
``PHASE_PERIOD`` when called, and ``span``, ``pass_done`` and ``flush`` share
one buffer."""
import gc
import logging

import pytest

from mstar.utils import profiler


@pytest.fixture
def buf(monkeypatch):
    buf = profiler._PhaseBuffer(list)
    monkeypatch.setattr(profiler, "_PHASE_BUF", buf)
    monkeypatch.setattr(profiler, "_ROWS", [])
    monkeypatch.setattr(profiler, "_PASSES", 0)
    monkeypatch.setattr(profiler, "_WORKER_ID", "")
    monkeypatch.setattr(profiler, "_NVTX", False)
    return buf


def test_recorders_read_the_period_when_called(monkeypatch, buf):
    for off in (0, -1):
        monkeypatch.setattr(profiler, "PHASE_PERIOD", off)
        with profiler.span("worker.schedule", cpu="worker.schedule.cpu"):
            pass
        profiler.phase_record("speculate", 1.0)
        assert not any(buf.values())

    monkeypatch.setattr(profiler, "PHASE_PERIOD", 1)
    with profiler.span("worker.schedule", cpu="worker.schedule.cpu"):
        pass
    profiler.phase_record("speculate", 1.0)
    assert len(buf["worker.schedule"]) == 1
    assert len(buf["worker.schedule.cpu"]) == 1
    assert buf["speculate"] == [1.0]


def test_span_pushes_nvtx_only_when_configured(monkeypatch, buf):
    monkeypatch.setattr(profiler, "PHASE_PERIOD", 0)
    calls = []
    monkeypatch.setattr(profiler, "range_push", lambda name, synchronize: calls.append(("push", name)))
    monkeypatch.setattr(profiler, "range_pop", lambda synchronize: calls.append(("pop",)))
    with profiler.span("worker.schedule"):
        pass
    assert calls == []

    profiler.configure_phase_timing("w7", True)
    with profiler.span("worker.schedule"):
        pass
    assert calls == [("push", "worker.schedule"), ("pop",)]


def test_pass_done_flushes_every_period_and_clears_the_buffer(monkeypatch, buf, caplog):
    monkeypatch.setattr(profiler, "PHASE_PERIOD", 2)
    profiler.configure_phase_timing("w7", False)
    caplog.set_level(logging.INFO, logger=profiler.__name__)

    with profiler.span("worker.schedule"):
        pass
    profiler.pass_done(2, 0.0, 0.0)
    assert len(buf["iter_total"]) == 1 and len(buf["worker.schedule"]) == 1
    assert not caplog.records

    profiler.pass_done(4, 0.0, 0.0)
    assert not any(buf.values())
    assert profiler._ROWS == []
    (record,) = caplog.records
    message = record.getMessage()
    assert message.startswith("Worker w7 phase-timing iter=2 bs=3.00: ")
    assert "iter_total: " in message and "worker.schedule: " in message

    # the pass count runs on across windows
    profiler.phase_record("speculate", 1.0)
    profiler.flush()
    assert "iter=2 bs=0.00: speculate: p50=1000.000ms" in caplog.records[-1].getMessage()
    assert not any(buf.values())


def test_track_gc_registers_once_and_only_when_timed(monkeypatch):
    monkeypatch.setattr(profiler, "PHASE_PERIOD", 0)
    profiler.track_gc()
    assert profiler._gc_callback not in gc.callbacks

    monkeypatch.setattr(profiler, "PHASE_PERIOD", 1)
    try:
        profiler.track_gc()
        profiler.track_gc()
        assert gc.callbacks.count(profiler._gc_callback) == 1
    finally:
        while profiler._gc_callback in gc.callbacks:
            gc.callbacks.remove(profiler._gc_callback)


def test_step_key():
    assert profiler.step_key("decoder", "decode") == "step.decoder.decode"
    assert profiler.step_key("thinker.lm-head", "prefill/2") == "step.thinker_lm_head.prefill_2"
    assert profiler.step_key("decoder", "decode") is profiler.step_key("decoder", "decode")
