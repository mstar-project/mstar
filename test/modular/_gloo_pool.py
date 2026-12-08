"""Persistent gloo worker pools for CPU distributed tests.

Reusing one spawned ``world``-rank ``gloo`` process group per pytest worker avoids paying cold
Python + PyTorch interpreter startup on every parametrized distributed test case, while resetting
common monkeypatches/dynamo state between tasks and destroying the pool on any failure or timeout.
"""

from __future__ import annotations

import atexit
import os
import queue
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mstar.distributed import communication

_POOLS: dict[int, _GlooPool] = {}


def _worker(rank: int, world: int, store_path: str, in_q, out_q, mod_dir: str, repo_root: str) -> None:
    for p in (repo_root, mod_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=world)
    torch.set_num_threads(1)

    orig_all_to_all = dist.all_to_all_single
    orig_all_gather = communication._all_gather_into_tensor

    try:
        while True:
            item = in_q.get()
            if item is None:
                break
            fn, args = item
            had_flashinfer = "flashinfer" in sys.modules
            orig_flashinfer = sys.modules.get("flashinfer")
            orig_ws_buf = os.environ.get("MSTAR_WORKSPACE_BUFFER_MB")
            try:
                fn(rank, world, *args)
                out_q.put((rank, None))
            except BaseException:
                out_q.put((rank, traceback.format_exc()))
            finally:
                dist.all_to_all_single = orig_all_to_all
                communication._all_gather_into_tensor = orig_all_gather
                if had_flashinfer:
                    sys.modules["flashinfer"] = orig_flashinfer
                else:
                    sys.modules.pop("flashinfer", None)
                if orig_ws_buf is None:
                    os.environ.pop("MSTAR_WORKSPACE_BUFFER_MB", None)
                else:
                    os.environ["MSTAR_WORKSPACE_BUFFER_MB"] = orig_ws_buf
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class _GlooPool:
    def __init__(self, world: int) -> None:
        self.world = world
        self._ctx = mp.get_context("spawn")
        self._tmpdir = tempfile.TemporaryDirectory(prefix=f"mstar_gloo_{world}_")
        self._in_queues = [self._ctx.Queue() for _ in range(world)]
        self._out_queue = self._ctx.Queue()
        mod_dir = str(Path(__file__).resolve().parent)
        repo_root = str(Path(__file__).resolve().parents[2])
        store_path = str(Path(self._tmpdir.name) / "store")
        self._procs = [
            self._ctx.Process(
                target=_worker,
                args=(rank, world, store_path, self._in_queues[rank], self._out_queue, mod_dir, repo_root),
            )
            for rank in range(world)
        ]
        for proc in self._procs:
            proc.start()

    def alive(self) -> bool:
        return all(p.is_alive() for p in self._procs)

    def run(self, fn, *args, timeout: float = 180.0) -> None:
        if not self.alive():
            raise RuntimeError(f"gloo worker pool (world={self.world}) is not alive")
        for q in self._in_queues:
            q.put((fn, args))

        deadline = time.monotonic() + timeout
        errors: dict[int, str] = {}
        done = 0
        while done < self.world:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"gloo task {fn.__name__} (world={self.world}) timed out after {timeout}s")
            try:
                rank, err = self._out_queue.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                dead = [(i, p.exitcode) for i, p in enumerate(self._procs) if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"gloo workers exited unexpectedly during {fn.__name__}: {dead}") from None
                continue
            done += 1
            if err is not None:
                errors[rank] = err

        if errors:
            first_rank = min(errors)
            raise RuntimeError(f"gloo rank {first_rank}/{self.world} failed in {fn.__name__}:\n{errors[first_rank]}")

    def close(self, kill: bool = False) -> None:
        if not kill:
            for q, proc in zip(self._in_queues, self._procs, strict=True):
                if proc.is_alive():
                    try:
                        q.put_nowait(None)
                    except Exception:
                        pass
            deadline = time.monotonic() + 5.0
            for proc in self._procs:
                proc.join(timeout=max(0.0, deadline - time.monotonic()))
        for proc in self._procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)
        for q in (*self._in_queues, self._out_queue):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass
        try:
            self._tmpdir.cleanup()
        except Exception:
            pass


def _shutdown_all() -> None:
    for pool in list(_POOLS.values()):
        pool.close()
    _POOLS.clear()


atexit.register(_shutdown_all)


def run_gloo(fn, world: int, *args, timeout: float = 180.0) -> None:
    """Run ``fn(rank, world, *args)`` across a persistent ``world``-rank gloo pool."""
    pool = _POOLS.get(world)
    if pool is None or not pool.alive():
        if pool is not None:
            pool.close(kill=True)
        pool = _GlooPool(world)
        _POOLS[world] = pool
    try:
        pool.run(fn, *args, timeout=timeout)
    except BaseException:
        _POOLS.pop(world, None)
        pool.close(kill=True)
        raise
