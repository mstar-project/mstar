"""Test bodies on gloo ranks, run by processes that stay up from one test to the next.

``mp.spawn`` starts an interpreter per rank and imports torch and the test module in each: seconds a test, where most
bodies take milliseconds. ``run_gloo`` keeps one set of rank processes per pytest worker, and a test over ``world``
ranks uses the first ``world`` of them.

A body starts from the state a fresh process would give it (``_as_a_fresh_process``), and in a process group of its
own, so a collective one body leaves unmatched can't pair with the next one's. What stays is what is meant to: the
imported modules and Dynamo's compiled code, which runs again only where its guards hold. A body that counts compiles
resets Dynamo itself. A body that fails ends every rank, since its peers may be waiting in a collective.
"""

from __future__ import annotations

import atexit
import contextlib
import multiprocessing.connection
import os
import sys
import tempfile
import time
import traceback
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mstar.platforms import resolve_platform
from mstar.platforms.dispatch import PlatformDispatch


class _Rank(NamedTuple):
    process: Any
    conn: multiprocessing.connection.Connection


_RANKS: list[_Rank] = []


def run_gloo(fn, world: int, *args, timeout: float = 100.0) -> None:
    """Run ``fn(rank, world, *args)`` on ``world`` gloo ranks. The first rank to fail raises here, with its traceback.

    ``fn`` is a module-level function, as ``mp.spawn`` takes. ``timeout`` is the body's, in seconds, short of the
    per-test limit so that the failure names the ranks still running."""
    while len(_RANKS) < world:
        _RANKS.append(_start(len(_RANKS)))
    ranks = _RANKS[:world]
    with tempfile.TemporaryDirectory(prefix="gloo_") as store:
        try:
            for rank in ranks:
                rank.conn.send((fn, world, os.path.join(store, "store"), args))
            _wait(ranks, fn.__name__, timeout)
        except BaseException:
            stop()
            raise


def _start(rank: int) -> _Rank:
    ctx = mp.get_context("spawn")
    ours, theirs = ctx.Pipe()
    process = ctx.Process(target=_serve, args=(rank, theirs), daemon=True)
    process.start()
    theirs.close()  # so that `ours` reads the end of file when the rank exits
    return _Rank(process, ours)


def _wait(ranks: list[_Rank], name: str, timeout: float) -> None:
    running = {rank.conn: i for i, rank in enumerate(ranks)}
    deadline = time.monotonic() + timeout
    while running:
        ready = multiprocessing.connection.wait([*running], timeout=max(0.0, deadline - time.monotonic()))
        if not ready:
            raise TimeoutError(f"{name}: ranks {sorted(running.values())} of {len(ranks)} still run after {timeout} s")
        for conn in ready:
            i = running.pop(conn)
            try:
                error = conn.recv()
            except EOFError:
                ranks[i].process.join(5)
                error = ""
            # a rank that exits fails its peers' collectives, so its exit is the cause
            for j, rank in enumerate(ranks):
                if not rank.process.is_alive():
                    raise RuntimeError(f"{name}: rank {j} of {len(ranks)} exited with code {rank.process.exitcode}")
            if error is not None:
                raise RuntimeError(f"{name}: rank {i} of {len(ranks)} failed\n{error}")


@atexit.register
def stop() -> None:
    """End every rank; the next ``run_gloo`` starts new ones."""
    for rank in _RANKS:
        rank.process.kill()
        rank.process.join()
        rank.conn.close()
    _RANKS.clear()


def _serve(rank: int, conn) -> None:
    torch.set_num_threads(1)
    rng = torch.get_rng_state()
    while True:
        try:
            fn, world, store, args = conn.recv()  # imports the module `fn` is in
        except EOFError:  # the pytest worker is gone
            return
        error = None
        try:
            with _as_a_fresh_process(rng):
                dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
                fn(rank, world, *args)
                # not after a failure: closing the connections would fail the peers too, and hide which came first
                dist.destroy_process_group()
        except BaseException:
            error = traceback.format_exc()
        conn.send(error)


@contextlib.contextmanager
def _as_a_fresh_process(rng: torch.Tensor):
    """Undo what a body can leave behind for the next: environment variables, an attribute it replaced on a module of
    ``mstar`` or ``torch.distributed`` (a recording collective, a stub transfer manager), a stub it put in
    ``sys.modules``, the kernels and platform picked while the stub was there (what ``conftest`` clears between
    in-process tests), torch's default dtype and thread count, and the global generator, which a fresh process starts
    from one fixed state."""
    env = dict(os.environ)
    modules = dict(sys.modules)
    attributes = [(module, dict(vars(module))) for name, module in modules.items()
                  if name.partition(".")[0] == "mstar" or name.startswith("torch.distributed")]
    dtype = torch.get_default_dtype()
    torch.set_rng_state(rng)
    try:
        yield
    finally:
        if os.environ != env:
            os.environ.clear()
            os.environ.update(env)
        for name, module in list(sys.modules.items()):
            if modules.get(name, module) is not module:
                sys.modules[name] = modules[name]
            elif name not in modules and getattr(getattr(module, "__spec__", None), "loader", None) is None:
                del sys.modules[name]  # a stub, which nothing loaded; a module the body really imported stays
        for module, before in attributes:
            for name, value in before.items():
                if vars(module).get(name) is not value:
                    setattr(module, name, value)
        resolve_platform.cache_clear()
        PlatformDispatch.reset_all()
        torch.set_default_dtype(dtype)
        torch.set_num_threads(1)
