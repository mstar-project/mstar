"""``to_device_nonblocking``: the pinned path must equal a pageable copy on any input
layout and dtype, without blocking the caller. The CPU cases run anywhere; the
pinned cases need an accelerator, since there is nothing to pin without one.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from mstar.utils import h2d
from mstar.utils.h2d import PinnedStager, to_device_nonblocking


@pytest.fixture(params=["cuda", "xpu"])
def accelerator_device(request):
    runtime = getattr(torch, request.param)
    if not runtime.is_available():
        pytest.skip(f"{request.param} is unavailable")
    return torch.device(request.param, 0)


def test_a_tensor_already_on_its_device_is_returned_as_is():
    tensor = torch.arange(6.0)
    assert to_device_nonblocking(tensor, torch.device("cpu")) is tensor


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_the_queued_copy_equals_the_pageable_one(dtype, accelerator_device):
    tensor = (torch.randn(3, 5, 7) * 100).to(dtype)
    got = to_device_nonblocking(tensor, accelerator_device)
    torch.accelerator.synchronize(accelerator_device)
    assert got.device == accelerator_device and got.dtype == dtype and got.shape == tensor.shape
    assert torch.equal(got.cpu(), tensor)


def test_a_non_contiguous_input_is_copied_correctly(accelerator_device):
    tensor = torch.randn(8, 4).t()
    assert not tensor.is_contiguous()
    got = to_device_nonblocking(tensor, accelerator_device)
    torch.accelerator.synchronize(accelerator_device)
    assert torch.equal(got.cpu(), tensor)


def test_a_numpy_array_is_staged_through_pinned_memory(accelerator_device):
    """torch.tensor(ndarray, pin_memory=True) raises, so an array (a plan's token indices)
    goes through the tensor path; the CPU device never pins, so only this case catches it."""
    array = np.arange(12, dtype=np.int32).reshape(3, 4)[:, ::2]
    got = to_device_nonblocking(array, accelerator_device, torch.int64)
    torch.accelerator.synchronize(accelerator_device)
    assert got.dtype == torch.int64 and torch.equal(got.cpu(), torch.from_numpy(array.copy()).long())


def test_an_empty_tensor_arrives_with_its_shape(accelerator_device):
    got = to_device_nonblocking(torch.empty(0, 3), accelerator_device)
    assert got.shape == (0, 3) and got.device == accelerator_device


@pytest.mark.parametrize("contiguous", [True, False])
def test_an_already_pinned_tensor_is_copied_from_in_place(monkeypatch, contiguous):
    """A pinned contiguous source (``NemoLogMel.batch`` pads its clips into pinned
    memory) is copied from as is, not through a second pinned buffer. Runs on any
    host: the device is made to take pinned memory and the source to report pinned."""
    takes_pinned = types.SimpleNamespace(pin_memory=True)
    monkeypatch.setattr(h2d, "DeviceCapability", types.SimpleNamespace(of=lambda device: takes_pinned))
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    pinned_allocs = []
    empty = torch.empty

    def spy_empty(*args, pin_memory=False, **kwargs):
        if pin_memory:
            pinned_allocs.append(args)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spy_empty)
    source = torch.arange(12.0).reshape(3, 4) if contiguous else torch.arange(12.0).reshape(4, 3).t()
    got = to_device_nonblocking(source, torch.device("cpu"))
    # a non-contiguous one is packed into a pinned buffer: ``.to`` would pack it pageable and sync
    assert (pinned_allocs == []) == contiguous and (got.data_ptr() == source.data_ptr()) == contiguous
    assert torch.equal(got, source)


def test_runs_fill_their_destinations_in_order():
    stager = PinnedStager(torch.long, numel=4)
    store = torch.zeros(10, dtype=torch.long)
    stager.copy_runs_([store[1:3], store[6:9]], [1, 2, 3, 4, 5])
    assert store.tolist() == [0, 1, 2, 0, 0, 0, 3, 4, 5, 0]


def test_runs_past_the_staging_buffer_grow_it(accelerator_device):
    stager = PinnedStager(torch.long, numel=4)
    # two runs that together are past one segment, so the claim grows the arena
    run = stager._seg_numel // 2 + 8
    store = torch.zeros(4 * run, dtype=torch.long, device=accelerator_device)
    values = np.arange(1, 2 * run + 1, dtype=np.int64)
    stager.copy_runs_([store[:run], store[2 * run:3 * run]], values)
    torch.accelerator.synchronize(accelerator_device)
    assert stager._seg_numel >= 2 * run
    assert store[:run].tolist() == values[:run].tolist()
    assert store[run:2 * run].tolist() == [0] * run
    assert store[2 * run:3 * run].tolist() == values[run:].tolist()


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
])
def stager_device(request):
    return torch.device(request.param)


def test_pinned_stager_pads_matching_destination_and_guards_mismatch(stager_device):
    """``PinnedStager.copy_`` uses raw bytes only for a contiguous matching dtype;
    other dtypes and strided destinations fall back to torch copy without overrun,
    and oversize inputs are refused."""
    stager = PinnedStager(torch.int64)

    dst = torch.zeros(6, dtype=torch.int64, device=stager_device)
    stager.copy_(dst, np.arange(4, dtype=np.int64), pad_value=-1)
    assert dst.tolist() == [0, 1, 2, 3, -1, -1]

    # an int64 stager's 8-byte words must convert, not overrun a 4-element int32 slice
    narrow = torch.full((8,), 7, dtype=torch.int32, device=stager_device)
    stager.copy_(narrow[:4], np.array([1, 2, 3, 4], dtype=np.int64))
    assert narrow.tolist() == [1, 2, 3, 4, 7, 7, 7, 7]

    strided = torch.zeros(4, 2, dtype=torch.int64, device=stager_device)
    stager.copy_(strided[:, 0], np.arange(1, 5, dtype=np.int64))
    assert strided.tolist() == [[1, 0], [2, 0], [3, 0], [4, 0]]

    guard = torch.zeros(16, dtype=torch.int64, device=stager_device)
    with pytest.raises(ValueError):
        stager.copy_(guard[:4], np.arange(1, 9, dtype=np.int64))
    assert guard.tolist() == [0] * 16
