"""The platform's Inductor settings for one compiled callable, and process-wide fixes to
Inductor's compile pool and its autotuning."""

from __future__ import annotations

import copy
import functools
import logging
import os
from collections.abc import Callable
from typing import Any

import torch

from mstar.platforms import current_platform

logger = logging.getLogger(__name__)


def with_inductor_overrides(
    fn: Callable[..., Any], num_tokens: int | None = None,
) -> Callable[..., Any]:
    """Wrap ``fn``, a ``torch.compile``'d callable, so it runs under the
    platform's ``inductor_overrides(num_tokens)``.

    torch.compile compiles on call, not when wrapped, so the config is patched
    around every call. With no overrides ``fn`` is returned as is and costs
    nothing extra.

    This resolves ``current_platform``, so call it once the process has its
    device, not at import time.
    """
    overrides = current_platform.inductor_overrides(num_tokens)
    if not overrides:
        return fn

    import torch._inductor.config as inductor_config

    overrides = dict(overrides)

    def forward(*args, **kwargs):
        with inductor_config.patch(**overrides):
            return fn(*args, **kwargs)

    return forward


def install_inductor_fixes() -> None:
    """M*'s process-wide fixes to Inductor: split scans kept in their workspace
    (`keep_split_scans_in_their_workspace`), and compile pools that never retire
    (`never_retire_compile_pools`). `EngineManager.build` installs them before a worker loads its
    nodes, since a node can compile as it is built, and `Engine.__init__` for an engine built
    without it. Each is installed once a process, however often this runs."""
    keep_split_scans_in_their_workspace()
    never_retire_compile_pools()


@functools.cache
def never_retire_compile_pools() -> None:
    """Stop the idle retire of every compile pool Inductor builds in this process, and of any it
    holds already.

    Inductor's compile sidecar retires a pool that returned nothing for a minute
    (``SubprocPool.quiesce``, on a timer ``quiesce_async_compile_pool`` turns on) with
    ``shutdown(wait=False)``, and forks a new one for the next compile (``SubprocMain._start_pool``).
    A worker of the new pool forked while a thread of the old pool holds one of its locks inherits
    that lock held, and when it frees the old pool (multiprocessing drops it right after the fork)
    the pool's weakref callback waits on the lock forever, before the worker takes a job; once
    every worker of the new pool is stuck, so is the compile waiting on them
    (pytorch/pytorch#200848). Before CPython 3.12.8 and 3.13.1 the callback took the
    shutdown lock, which the old pool's manager thread holds while it joins the old workers. Since
    then it takes the lock of the pool's wakeup pipe, which the manager thread holds while it closes
    the pipe: a shorter window, not none. So this applies on every Python, until a torch release
    joins the retired pool before it forks the next (pytorch/pytorch#201530, open).

    Every ``SubprocPool`` has its retire timer stopped as it is built, so torch still builds the
    pool when it would, at the first compile, and the config is left alone:
    ``quiesce_async_compile_pool`` is part of every graph's cache key. The patch is on the class,
    so it holds for the pool torch builds again after ``shutdown_compile_workers`` or in a forked
    child. A pool built before this ran stops retiring too, unless it already has, which costs
    its next compile one more fork of the pool.

    One way to the hang remains, and is not new: when a compile process dies (OOM-killed, a
    segfault), the sidecar drops the broken pool and forks a new one at once
    (``SubprocMain.submit``), while the broken pool's manager thread may still hold the lock above.
    """
    from torch._inductor import async_compile
    from torch._inductor.compile_worker.subproc_pool import SubprocPool

    build = SubprocPool.__init__

    @functools.wraps(build)
    def build_without_the_retire(self, *args, **kwargs) -> None:
        build(self, *args, **kwargs)
        _stop_the_retire(self)

    SubprocPool.__init__ = build_without_the_retire
    for pool in getattr(async_compile, "_pool_set", ()):  # what torch built before this ran
        if isinstance(pool, SubprocPool):
            _stop_the_retire(pool)
    _warn_on_a_compile_subprocess()


def _stop_the_retire(pool: Any) -> None:
    timer = getattr(pool, "timer", None)  # only a pool built with ``quiesce`` has one
    if timer is not None:
        timer.quit()


def _warn_on_a_compile_subprocess() -> None:
    """With ``TORCHINDUCTOR_FX_COMPILE_MODE=subprocess`` a spawned child process compiles each
    graph, and builds a compile pool of its own under this process's config, so that pool retires
    unless the config turns the retire off. The patch on ``SubprocPool`` doesn't reach the child:
    it runs only torch's own code before its first graph (``_SubprocessFxCompile.process_pool``
    builds it, ``_run_in_child_subprocess`` compiles there). Turning the retire off in this
    process's config would move every graph's cache key, so this only says so."""
    if "TORCHINDUCTOR_FX_COMPILE_MODE" not in os.environ:  # where torch reads the mode; spares importing compile_fx
        return
    import torch._inductor.config as inductor_config
    from torch._inductor import compile_fx
    from torch._inductor.async_compile import get_compile_threads

    if (
        compile_fx.fx_compile_mode is compile_fx.FxCompileMode.SUBPROCESS
        and get_compile_threads() > 1  # the child's count too: with one it builds no pool
        and inductor_config.quiesce_async_compile_pool  # the child's, from this process's config
    ):
        logger.warning(
            "TORCHINDUCTOR_FX_COMPILE_MODE has Inductor compile in a child process, whose compile "
            "pool still retires after a minute without a compile, so a compile after that can hang "
            "(pytorch/pytorch#200848). Unset it, or set TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL=0 "
            "for every process, which moves every graph's cache key.",
        )


def _split_scan_minimum(meta: dict) -> int:
    return meta.get("min_split_scan_rblock", 256)  # Inductor's default; it always sets the key


def _below_split_scan_minimum(meta: dict, name: str, val: int) -> bool:
    return (
        meta.get("grid_type") == "SplitScanGrid"
        and name.startswith("R") and name.endswith("BLOCK")
        and val < _split_scan_minimum(meta)
    )


def _raise_split_scan_blocks(tuner: Any) -> None:
    """Recompile, at the minimum block size, any of a split scan's configs below it."""
    meta = tuner.inductor_meta
    results = []
    for result in tuner.compile_results:
        cfg = result.config
        low = [k for k, v in cfg.kwargs.items() if _below_split_scan_minimum(meta, k, v)]
        if not low:
            results.append(result)
            continue
        raised = copy.copy(cfg)
        raised.kwargs = {**cfg.kwargs, **dict.fromkeys(low, _split_scan_minimum(meta))}
        raised.found_by_coordesc = False  # retune from here, and cache what it finds
        if tuner.fn.fn is None:  # compiled in a worker, which dropped the source
            tuner.fn = tuner._reload_kernel().fn
        results.append(tuner._precompile_config(raised))
        logger.info("%s: raised a split scan's %s below the workspace minimum", meta.get("kernel_name"), low)
    tuner.compile_results = results


@functools.cache
def keep_split_scans_in_their_workspace() -> None:
    """Never launch a split scan with a block size below the one its workspace is sized for.
    Process-wide; `install_inductor_fixes` installs it before anything compiles.

    A split scan (a long 1-D ``cumsum``) sizes its look-back workspace for blocks of at
    least ``config.triton.min_split_scan_rblock``. Coordinate descent's only lower bound is
    zero, so it can tune below that, and the scan then writes past its workspace: an
    illegal memory access, or a silent overwrite of what follows. Such a pick is then
    cached, and comes back through compile workers, the autotune cache and the FX graph
    cache. So the tuner refuses to step below the minimum, which bounds the candidates it
    times, and every other config is raised to it where the parent process builds the
    launchers it runs and starts tuning from. Upstream: pytorch/pytorch#197493.
    """
    try:
        from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except ImportError:
        CoordescTuner = CachingAutotuner = None
    if not (hasattr(CoordescTuner, "value_too_small") and hasattr(CachingAutotuner, "_make_launchers")):
        logger.warning("Inductor's autotuner changed: split scans are not kept inside their workspace")
        return
    below_any = CoordescTuner.value_too_small

    def value_too_small(self, name: str, val: int) -> bool:
        return _below_split_scan_minimum(self.inductor_meta, name, val) or below_any(self, name, val)

    make_launchers = CachingAutotuner._make_launchers

    def _make_launchers(self) -> None:
        if self.inductor_meta.get("grid_type") == "SplitScanGrid" and len(self.launchers) != len(self.compile_results):
            _raise_split_scan_blocks(self)
        make_launchers(self)

    CoordescTuner.value_too_small = value_too_small
    CachingAutotuner._make_launchers = _make_launchers


@functools.cache
def _has_deterministic_mode() -> bool:
    import torch._inductor.config as inductor_config

    if hasattr(inductor_config, "deterministic"):
        return True
    logger.warning(
        "torch %s has no Inductor deterministic mode; compiles that ask for it time "
        "their kernels instead, so their output can differ between server processes",
        torch.__version__,
    )
    return False


def deterministic_inductor_options() -> dict[str, Any]:
    """Inductor options for its deterministic mode (the engine's
    ``DETERMINISTIC_COMPILE_MODE``), for a compile that sets its own options;
    empty, with a warning, on a torch without the mode."""
    return {"deterministic": True} if _has_deterministic_mode() else {}


@functools.cache
def compiled(fn: Callable[..., Any], dynamic_args: tuple[int, ...] = ()) -> Callable[..., Any]:
    """``torch.compile(fn)`` in Inductor's deterministic mode under the
    platform's inductor overrides, built on first call and cached, for a
    module-level helper that a resource runs eagerly (``torch.compiler.disable``)
    inside a captured forward. Deterministic, so the helpers keep their output
    the same across server processes.

    ``dynamic_args`` are the positional tensor args whose dim 0 (a step's token
    count) is marked dynamic on every call, so ``fn`` compiles once for every
    count with its other dims static. Marked per call, since a call inside a
    captured forward inherits the runner's ``dynamic=False``, which would
    otherwise compile it once per bucket."""
    options = deterministic_inductor_options()
    run = with_inductor_overrides(torch.compile(fn, options=options or None))
    if not dynamic_args:
        return run

    def call(*args):
        for i in dynamic_args:
            torch._dynamo.maybe_mark_dynamic(args[i], 0)
        return run(*args)

    return call
