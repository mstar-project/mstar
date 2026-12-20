"""Kept ids wait in host memory a worker sets aside once at startup.

A rebuild reads a request's prompt ids long after the step that read them, so the worker copies each prompt off
the device once. The pool is one pinned allocation handed out first fit, and a copy runs on the pool's own
stream after the step that wrote its ids completes, so the main thread never waits on it.
"""

from __future__ import annotations

import pytest
import torch

from mstar.worker.host_pool import HostPool, HostSlice

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="copies from a CUDA stream")


def test_a_slice_given_back_merges_with_its_free_neighbors():
    pool = HostPool(64, torch.device("cpu"))
    first, middle, last = pool.take(8), pool.take(8), pool.take(8)

    pool.give(first)
    pool.give(last)
    pool.give(middle)

    assert pool.take(64) == HostSlice(0, 64), "the pool stayed in pieces, so a long prompt would find no room"


def test_the_pool_hands_out_all_the_pinned_allocator_takes():
    """The pinned allocator rounds an allocation up to a power of two, so a 1088 MiB pool pinned 2 GiB and never
    handed out the other 960 MiB."""
    pool = HostPool(96, torch.device("cpu"))

    assert pool.take(128) == HostSlice(0, 128), "the pool would pin memory it never hands out"


@requires_cuda
def test_kept_ids_copy_after_the_steps_completion_event():
    device = torch.device("cuda")
    pool = HostPool(1 << 11, device)
    ids = torch.zeros(256, dtype=torch.long, device=device)
    torch.cuda._sleep(100_000_000)  # the step is still running when its ids are copied
    ids.fill_(7)
    step_done = torch.Event(device=device)
    step_done.record()

    copy = pool.copy_out(ids, pool.take(1 << 11), step_done)
    copy.landed.synchronize()

    assert copy.view.tolist() == [7] * 256, (
        "the copy read the ids before the step wrote them"
    )


@requires_cuda
def test_a_copy_back_to_the_device_doesnt_wait_behind_copies_to_the_host():
    """The copy back shared a stream with the copies to the host, so a rebuild row's inputs waited behind every
    copy to the host queued before them."""
    device = torch.device("cuda")
    pool = HostPool(1 << 12, device)
    busy = torch.cuda.Stream()
    with busy:
        # A first float fill during the delay can stall unrelated streams. Run it first on
        # the step's stream so the event covers the write and both copy streams start cold.
        src = torch.ones(256, device=device, dtype=torch.float32)
        torch.cuda._sleep(1 << 30)
    step_done = torch.Event(device=device)
    step_done.record(busy)
    out = pool.copy_out(src, pool.take(src.nbytes), step_done)

    other = pool.view(pool.take(src.nbytes), src.dtype, src.shape)
    other.fill_(2)
    pending = not step_done.query()
    back, ready = pool.copy_in(other)
    ready.synchronize()
    overlapped = not out.landed.query()
    out.landed.synchronize()

    assert pending, "the step was already complete before the copy back started"
    assert overlapped, "the copy back waited for a copy to the host it doesn't read"
    assert back.tolist() == [2.0] * 256
    assert out.view.tolist() == [1.0] * 256


def test_empty_view_at_end_of_full_pool():
    pool = HostPool(32, torch.device("cpu"))
    full = pool.take(32)
    assert full == HostSlice(0, 32)
    empty = pool.view(HostSlice(32, 0), torch.float32, torch.Size((0, 2)))
    assert empty.shape == (0, 2) and empty.dtype == torch.float32
    pool.give(full)
