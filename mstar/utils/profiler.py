"""NVTX range annotations for profiling with nsys, and per-phase timing of the
worker's threads. ``benchmark/worker_phases`` reads what ``flush`` logs.

Set ``MSTAR_PHASE_TIMING`` to a positive period (in passes) to turn phase
timing on; see ``docs/mintlify/environment_variables.mdx#worker-scheduling``.
Hot paths gate on ``profiler.PHASE_PERIOD`` (read as a module attribute, not
imported by name) so that an untimed step does not pay for a call.
"""

from __future__ import annotations

import gc
import logging
import os
import re
import threading
from collections import defaultdict, deque
from contextlib import contextmanager
from functools import cache
from time import perf_counter, thread_time
from typing import Iterator

import torch

logger = logging.getLogger(__name__)

# Per-phase wall-clock samples (MSTAR_PHASE_TIMING), shared process-wide so the
# engine's threads can record into the same buffer the worker flushes.
PHASE_PERIOD = max(0, int(os.environ.get("MSTAR_PHASE_TIMING", "0") or "0"))

# the step (``step.<node>.<walk>``) each thread is working on, if any
_STEP = threading.local()

_GC_PHASES = ("gc.gen0", "gc.gen1", "gc.gen2")

# One worker per process: the name ``flush`` logs, and whether ``span`` pushes
# an NVTX range (``configure_phase_timing``).
_WORKER_ID = ""
_NVTX = False
# (start, end, step key) timing events per step, drained once they land
_GPU_SPANS: deque = deque(maxlen=64)
# a per-thread start stamp: collections on two threads can interleave
_GC_START = threading.local()
_PASSES = 0
# Rows in the step each pass submitted. Reported beside the timings because it
# separates ramp-up, steady state and drain: a phase mean averaged across those
# is not a measurement of anything. ``benchmark/worker_phases`` segments on it.
_ROWS: list[int] = []


class _BothSamples:
    """A sample list that appends to two: the phase's and the step's copy."""

    __slots__ = ("_a", "_b")

    def __init__(self, a: list[float], b: list[float]) -> None:
        self._a, self._b = a, b

    def append(self, x: float) -> None:
        self._a.append(x)
        self._b.append(x)


class _PhaseBuffer(defaultdict):
    """Samples by phase name. While a thread has a step key set
    (``set_step_key``), every phase it records is also recorded as
    ``<key>.<name>``: a worker that runs several nodes or walks pools them in
    every phase otherwise. ``unkeyed`` is for a sample about another step."""

    def __getitem__(self, name: str):
        samples = super().__getitem__(name)
        key = getattr(_STEP, "key", None)
        if key is None or name.startswith("step."):
            return samples
        return _BothSamples(samples, super().__getitem__(f"{key}.{name}"))

    def unkeyed(self, name: str) -> list[float]:
        return super().__getitem__(name)


_PHASE_BUF: _PhaseBuffer = _PhaseBuffer(list)


def set_step_key(key: str | None) -> None:
    """Record this thread's phases under ``key`` too, from now until it is
    set to None."""
    _STEP.key = key


def nvtx_enabled(
    requested: bool, device: torch.device | None = None,
) -> bool:
    """Enable NVTX only for a CUDA deployment or an explicitly CUDA device."""
    if not requested:
        return False
    if device is None:
        device = torch.accelerator.current_accelerator(check_available=True)
    return device is not None and device.type == "cuda"


def phase_record(name: str, dt: float) -> None:
    if PHASE_PERIOD > 0:
        _PHASE_BUF[name].append(dt)


def phase_start() -> tuple[float, float] | None:
    """Start stamp for ``phase_end``: None unless MSTAR_PHASE_TIMING is set."""
    return (perf_counter(), thread_time()) if PHASE_PERIOD > 0 else None


def phase_end(name: str, start: tuple[float, float] | None) -> None:
    """Record wall time as ``name`` and this thread's CPU time as
    ``name.cpu``. Wall minus CPU is time the thread spent blocked -- on the
    GIL, an event or a lock -- which wall time alone cannot tell from work.
    Three threads share the GIL, so that gap is often large."""
    if start is not None:
        _PHASE_BUF[name].append(perf_counter() - start[0])
        _PHASE_BUF[name + ".cpu"].append(thread_time() - start[1])


class PhaseLaps:
    """Consecutive stage timings: each ``lap(stage)`` records the wall and CPU
    time since the previous lap (or construction) as ``prefix + stage`` and
    ``prefix + stage + ".cpu"``. A no-op unless MSTAR_PHASE_TIMING is set;
    ``skip()`` restarts the clock without recording, for a stretch timed
    elsewhere."""

    __slots__ = ("_prefix", "_t", "_c")

    def __init__(self, prefix: str = "") -> None:
        self._prefix = prefix
        self.skip()

    def lap(self, stage: str) -> None:
        if PHASE_PERIOD > 0:
            now, cpu = perf_counter(), thread_time()
            name = self._prefix + stage
            _PHASE_BUF[name].append(now - self._t)
            _PHASE_BUF[name + ".cpu"].append(cpu - self._c)
            self._t, self._c = now, cpu

    def skip(self) -> None:
        if PHASE_PERIOD > 0:
            self._t, self._c = perf_counter(), thread_time()


def phase_buffer() -> dict[str, list[float]]:
    """The shared sample buffer; ``flush`` reads and clears it."""
    return _PHASE_BUF


def configure_phase_timing(worker_id: str, enable_nvtx: bool) -> None:
    """Name this process's worker in ``flush`` and turn ``span``'s NVTX
    ranges on or off."""
    global _WORKER_ID, _NVTX
    _WORKER_ID, _NVTX = worker_id, enable_nvtx


def _thread_role() -> str:
    """The worker thread this runs on, by the executors' name prefixes."""
    name = threading.current_thread().name
    if name.startswith("mstar-gpu-"):
        return "gpu"
    if name.startswith("mstar-plan-"):
        return "plan"
    return "main" if threading.current_thread() is threading.main_thread() else "other"


@cache  # (node, walk) pairs are few
def step_key(node_name: str, graph_walk: str) -> str:
    """``step.<node>.<walk>``, as a phase name (``benchmark/worker_phases``
    reads names of word characters and dots)."""
    return "step." + re.sub(r"\W", "_", node_name) + "." + re.sub(r"\W", "_", graph_walk)


@contextmanager
def span(name: str, cpu: str | None = None) -> Iterator[None]:
    """One NVTX range plus one phase sample, same name.

    ``cpu`` names a second sample: this thread's CPU time over the span.
    Wall minus CPU is time spent blocked -- on an event, a lock or the
    GIL -- which a wall-clock span alone cannot tell from work.

    Safe off the main thread: the append is the only shared mutation and
    ``flush`` snapshots before it clears.
    """
    nvtx = _NVTX
    if nvtx:
        range_push(name, synchronize=False)
    timed = PHASE_PERIOD > 0
    t0 = perf_counter() if timed else 0.0
    c0 = thread_time() if timed and cpu else 0.0
    try:
        yield
    finally:
        if timed:
            _PHASE_BUF[name].append(perf_counter() - t0)
            if cpu:
                _PHASE_BUF[cpu].append(thread_time() - c0)
        if nvtx:
            range_pop(synchronize=False)


def record_gpu_span(start: torch.Event, end: torch.Event, key: str) -> None:
    """A step's device time, as two timing events recorded around it.
    Drained here rather than at ``flush``: the deque holds fewer steps than
    a period usually runs."""
    _GPU_SPANS.append((start, end, key))
    while _GPU_SPANS:
        start, end, key = _GPU_SPANS[0]
        # reading a pair still in flight would block the host on the GPU
        if not end.query():
            return
        _GPU_SPANS.popleft()
        # elapsed_time is ms; the phase buffer holds seconds
        elapsed = start.elapsed_time(end) / 1000
        # drained while another step runs: not that step's sample
        _PHASE_BUF.unkeyed("gpu_exec").append(elapsed)
        _PHASE_BUF.unkeyed(f"{key}.gpu_exec").append(elapsed)


def track_gc() -> None:
    """Time collections from now on, once warmup is out of the way."""
    if PHASE_PERIOD > 0 and _gc_callback not in gc.callbacks:
        gc.callbacks.append(_gc_callback)


def _gc_callback(phase: str, info: dict) -> None:
    if phase == "start":
        _GC_START.t = perf_counter()
        return
    t0 = getattr(_GC_START, "t", None)
    if t0 is not None:
        dt = perf_counter() - t0
        name = _GC_PHASES[info["generation"]]
        _PHASE_BUF[name].append(dt)
        # and by thread: a collection is charged to whatever span allocated
        # when it triggered, so this says whose spans carry it
        # (gc.gen0.main / .gpu / .plan)
        _PHASE_BUF[f"{name}.{_thread_role()}"].append(dt)


def pass_done(rows: int, started: float, started_cpu: float) -> None:
    """A pass of the main loop submitted a step of ``rows`` rows. Only
    called with timing on."""
    global _PASSES
    phase_record("iter_total", perf_counter() - started)
    phase_record("iter_total.cpu", thread_time() - started_cpu)
    _ROWS.append(rows)
    _PASSES += 1
    period = PHASE_PERIOD
    if period > 0 and _PASSES % period == 0:
        flush()


def flush() -> None:
    """Log the window's samples and start a new one."""
    # list() first: the GPU and plan threads append to this while we read
    # it, and iterating the live dict would raise on resize.
    samples = sorted((k, v) for k, v in list(_PHASE_BUF.items()) if v)
    parts = []
    for name, vs in samples:
        vs = sorted(vs)
        n = len(vs)
        # a trailing '#' marks a count, not a duration
        scale, unit = (1, "") if name.endswith("#") else (1000, "ms")
        p50 = vs[n // 2] * scale
        p95 = vs[min(n - 1, int(n * 0.95))] * scale
        mean = (sum(vs) / n) * scale
        parts.append(
            f"{name}: p50={p50:.3f}{unit} p95={p95:.3f}{unit} "
            f"mean={mean:.3f}{unit} n={n}"
        )
    bs = (sum(_ROWS) / len(_ROWS)) if _ROWS else 0.0
    logger.info(
        "Worker %s phase-timing iter=%d bs=%.2f: %s",
        _WORKER_ID, _PASSES, bs, " | ".join(parts),
    )
    _PHASE_BUF.clear()
    _ROWS.clear()


def _sync_if_available() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def range_push(name: str, *, synchronize: bool = False) -> None:
    """Push an NVTX range, optionally syncing before the marker.

    Default is ``synchronize=False`` so adding NVTX markers doesn't
    serialize the execution. Set ``synchronize=True`` only when the
    caller specifically wants the range to extend over the GPU work it
    wraps (e.g. an ad-hoc benchmark of one kernel) — and remember that
    each ``synchronize=True`` call drains the *entire* default stream
    via ``torch.cuda.synchronize()``, not just the wrapped kernel.
    """
    if synchronize:
        _sync_if_available()

    torch.cuda.nvtx.range_push(name)


def range_pop(*, synchronize: bool = False) -> None:
    """Pop the current NVTX range, optionally syncing before the marker.

    Same semantics as ``range_push`` — default is ``synchronize=False``.
    """
    if synchronize:
        _sync_if_available()

    torch.cuda.nvtx.range_pop()


def mark(name: str) -> None:
    """Emit an instant NVTX marker without CUDA synchronization."""
    torch.cuda.nvtx.mark(name)


@contextmanager
def nvtx_range(name: str, *, synchronize: bool = False) -> Iterator[None]:
    """Convenience context manager for `range_push`/`range_pop`."""
    range_push(name, synchronize=synchronize)
    try:
        yield
    finally:
        range_pop(synchronize=synchronize)
