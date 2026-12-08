"""Inductor's compile pools never retire, on every Python (``mstar.platforms.compile.never_retire_compile_pools``
says why), and a worker, before it loads its nodes, and an engine install that with the split-scan fix
(`install_inductor_fixes`).

The pool checks each run a real compile sidecar in a fresh process of their own, since the fixes are
process-wide and the session may hold them already."""

import os
import signal
import subprocess
import sys
import types

import pytest
import torch

import mstar.engine.engine as engine_module
import mstar.worker.engine_manager as engine_manager_module
from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.testing_utils.engine import make_engine
from mstar.testing_utils.model import make_model
from mstar.worker.engine_manager import EngineManager

FORCE = "TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL"
# what the pool and the warning depend on, at torch's defaults (a SubprocPool that retires, graphs compiled in
# this process) unless a test sets them
PINNED = (FORCE, "TORCHINDUCTOR_FX_COMPILE_MODE", "TORCHINDUCTOR_WORKER_START", "TORCH_WARM_POOL")
# read as a count by the one test that runs on it, which an empty value or 0 skips
STRESS = os.environ.get("MSTAR_COMPILE_POOL_STRESS", "").strip()

# The child's pools retire after 0.1 s without a job instead of a minute, and each retire is recorded once it is
# sent to the sidecar. Before any pool is built, since a pool's timer holds the method it calls.
RETIRES = """
import torch._inductor.config as config
from torch._inductor.compile_worker.subproc_pool import SubprocPool

config.quiesce_async_compile_time = 0.1
retires = []
_quiesce = SubprocPool.quiesce


def quiesce(self):
    _quiesce(self)
    retires.append(self)


SubprocPool.quiesce = quiesce
"""


def _run(code: str, env: dict[str, str] | None = None, timeout: float = 90) -> None:
    base = {k: v for k, v in os.environ.items() if k not in PINNED}
    proc = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True,
        env={**base, "TORCHINDUCTOR_COMPILE_THREADS": "2", **(env or {})},
    )
    try:
        assert proc.wait(timeout=timeout) == 0
    except subprocess.TimeoutExpired:
        pytest.fail(f"no exit in {timeout} s")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the sidecar and its workers
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("built", ["after", "before", "after-shutdown", "in-a-fork"])
def test_no_compile_pool_retires_and_no_cache_key_moves(built):
    # torch builds its pool at the first compile, which can come before the fixes, and drops it in
    # shutdown_compile_workers and in a forked child, to build another at the next compile
    _run(RETIRES + f"""
import os
import time
from torch._inductor.async_compile import AsyncCompile, shutdown_compile_workers
from mstar.platforms import compile as compile_mod

key = config.save_config_portable()
if {built!r} == "before":
    AsyncCompile.process_pool()  # its retire's timer starts at its first job's result
compile_mod.install_inductor_fixes()
assert config.save_config_portable() == key, "a graph's cache key moved"
if {built!r} == "after-shutdown":
    AsyncCompile.process_pool()
    shutdown_compile_workers()
elif {built!r} == "in-a-fork" and os.fork():
    os._exit(os.waitstatus_to_exitcode(os.wait()[1]))
AsyncCompile.process_pool().submit(os.getpid).result(timeout=60)
time.sleep(1)  # ten retire times without a job
assert not retires, "a compile pool retired"
os._exit(0)  # skips the exit-time pool shutdown, which waits for every worker
""")


def test_an_engine_installs_the_fixes(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_module, "install_inductor_fixes", lambda: calls.append(1))
    make_engine()
    assert calls == [1]


def test_a_worker_installs_the_fixes_before_it_loads_a_node(monkeypatch):
    # a node can compile as it is built, before the worker builds its engine
    calls = []

    def get_submodule(self, name, *args, **kwargs):
        calls.append("load")
        raise _LoadedError

    monkeypatch.setattr(engine_manager_module, "install_inductor_fixes", lambda: calls.append("fixes"))
    with pytest.raises(_LoadedError):
        EngineManager.build(
            {"n"}, torch.device("cpu"), {"node_groups": [{"node_names": ["n"], "ranks": [0]}]},
            WorkerParallelGroups(num_workers=1, global_rank=0),
            TransferEngineInfo(my_entity_id="t", my_session_id="t", transfer_engine=LocalTransferEngine("t")),
            make_model(get_submodule=get_submodule), types.SimpleNamespace(),
        )
    assert calls == ["fixes", "load"]


class _LoadedError(Exception):
    """Stops `EngineManager.build` at its first node."""


@pytest.mark.parametrize(
    ("env", "warns"),
    [
        ({"TORCHINDUCTOR_FX_COMPILE_MODE": "subprocess"}, True),
        ({"TORCHINDUCTOR_FX_COMPILE_MODE": "subprocess", FORCE: "0"}, False),
        ({"TORCHINDUCTOR_FX_COMPILE_MODE": "subprocess", "TORCHINDUCTOR_COMPILE_THREADS": "1"}, False),
        ({}, False),
    ],
    ids=["subprocess", "subprocess-retire-off", "subprocess-one-thread", "in-process"],
)
def test_a_compile_subprocess_whose_pool_retires_is_named(env, warns):
    # the child's pool takes the retire from this process's config, which the forced 0 turns off, and with
    # one compile thread it builds none
    _run(f"""
import logging
import os
from mstar.platforms import compile as compile_mod

records = []
handler = logging.Handler()
handler.emit = records.append
logging.getLogger(compile_mod.__name__).addHandler(handler)
compile_mod.install_inductor_fixes()
compile_mod.install_inductor_fixes()  # as every engine of the process does
said = [r for r in records if "compile pool still retires" in r.getMessage()]
assert len(said) == {int(warns)}, records
os._exit(0)
""", env=env)


@pytest.mark.skipif(STRESS in ("", "0"), reason="opt-in stress test: MSTAR_COMPILE_POOL_STRESS=<tries>, e.g. 300")
def test_a_compile_right_after_the_retire_time_never_loses_its_job():
    """The hang behind `never_retire_compile_pools`, through torch's own sidecar. Each try gives a one-worker
    pool a job, then its next job as soon as the pool retires, or after three retire times if it doesn't: a
    pool that retires shuts its worker down with ``shutdown(wait=False)`` and forks a new one for the next job
    at once (``SubprocMain._quiesce`` and ``_start_pool``), and that worker can hang as it frees the retired
    pool, so the job never returns. Fails on a job that doesn't return in 10 s, and on any retire. With the
    retire left on, Python 3.12.3 on eras lost the job of try 3, after 3 retires. Not run by CI."""
    tries = int(STRESS)
    _run(RETIRES + f"""
import concurrent.futures as cf
import os
import platform
import time
from mstar.platforms import compile as compile_mod

compile_mod.install_inductor_fixes()
pool = SubprocPool(1, quiesce=config.quiesce_async_compile_pool)  # as Inductor builds it, with one worker
for i in range({tries}):
    seen = len(retires)
    try:
        pool.submit(os.getpid).result(timeout=10)
    except cf.TimeoutError:
        print(f"python {{platform.python_version()}}: try {{i}} lost its job, {{len(retires)}} retires", flush=True)
        os._exit(1)
    deadline = time.monotonic() + 0.3
    while len(retires) == seen and time.monotonic() < deadline:
        time.sleep(0.002)
print(f"python {{platform.python_version()}}: {tries} tries, {{len(retires)}} retires, no job lost", flush=True)
os._exit(1 if retires else 0)
""", timeout=60 + tries)
