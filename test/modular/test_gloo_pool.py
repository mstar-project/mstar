"""``run_gloo`` keeps its rank processes between tests, so a body must not see what the one before it left, and a body
that fails must not leave ranks waiting for the next."""

from __future__ import annotations

import os
import sys
import time
import types

import pytest
import torch
import torch.distributed as dist
from _gloo_pool import run_gloo

from mstar.distributed import communication
from mstar.engine.resources.kv import manager


def _leaves_everything(rank, world, pids, original_env):
    os.environ["_MSTAR_GLOO_POOL_TEST_ENV"] = "2" if original_env == "1" else "1"
    sys.modules["flashinfer"] = types.ModuleType("flashinfer")
    dist.all_to_all_single = communication._all_gather_into_tensor = manager.KVTransferManager = None
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.rand(3)
    if rank == 0:  # a send no rank receives
        dist.isend(torch.ones(1), 1)
    (pids / str(rank)).write_text(str(os.getpid()))
    while not (pids / "0").exists():  # rank 1 done first would close the connection under the send
        time.sleep(0.01)


def _finds_nothing(rank, world, pids, original_env):
    assert (pids / str(rank)).read_text() == str(os.getpid()), "in another process there is nothing to find"
    assert os.environ.get("_MSTAR_GLOO_POOL_TEST_ENV") == original_env and "flashinfer" not in sys.modules
    assert None not in (dist.all_to_all_single, communication._all_gather_into_tensor, manager.KVTransferManager)
    assert (torch.get_default_dtype(), torch.get_num_threads()) == (torch.float32, 1)
    fresh = torch.rand(3, generator=torch.Generator().manual_seed(torch.default_generator.initial_seed()))
    assert torch.equal(torch.rand(3), fresh)
    got = torch.zeros(1)
    if rank == 0:
        dist.send(torch.full((1,), 2.0), 1)
    else:
        dist.recv(got, 0)
        assert got.item() == 2, "the last body's send reached this one"


def test_a_body_finds_nothing_the_last_one_left(tmp_path):
    original_env = os.environ.get("_MSTAR_GLOO_POOL_TEST_ENV")
    run_gloo(_leaves_everything, 2, tmp_path, original_env)
    run_gloo(_finds_nothing, 2, tmp_path, original_env)


def _one_rank_fails(rank, world, how):
    if rank == 1:
        if how == "exit":
            os._exit(3)
        raise ValueError("rank 1's own words")
    dist.barrier()  # which rank 1 never reaches


def _sums(rank, world):
    total = torch.ones(1)
    dist.all_reduce(total)
    assert total.item() == world


@pytest.mark.parametrize("how, says", [
    ("raise", r"rank 1 of 2 failed\n(.|\n)*rank 1's own words"), ("exit", "rank 1 of 2 exited with code 3"),
], ids=["raise", "exit"])
def test_a_failing_rank_is_named_and_the_next_body_gets_new_ranks(how, says):
    with pytest.raises(RuntimeError, match=says):
        run_gloo(_one_rank_fails, 2, how)
    run_gloo(_sums, 3)
