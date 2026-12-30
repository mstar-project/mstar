"""``PinnedStager`` copies raw bytes only into a destination of its own dtype
and layout; any other goes through the torch copy, which converts the dtype
and follows the destination's strides, instead of writing past it or
scrambling it."""
import numpy as np
import pytest
import torch

from mstar.utils.h2d import PinnedStager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the direct copy is CUDA's")


def test_a_matching_destination_gets_the_values():
    dst = torch.zeros(6, dtype=torch.int64, device="cuda")
    PinnedStager(torch.int64).copy_(dst, np.arange(4, dtype=np.int64), pad_value=-1)
    assert dst.tolist() == [0, 1, 2, 3, -1, -1]


def test_another_dtype_is_converted_not_overrun():
    # an int64 stager's 8-byte words would run past a 4-element int32 tensor
    buf = torch.full((8,), 7, dtype=torch.int32, device="cuda")
    dst = buf[:4]
    PinnedStager(torch.int64).copy_(dst, np.array([1, 2, 3, 4], dtype=np.int64))
    assert buf.tolist() == [1, 2, 3, 4, 7, 7, 7, 7]


def test_a_strided_destination_gets_its_own_elements():
    buf = torch.zeros(4, 2, dtype=torch.int64, device="cuda")
    PinnedStager(torch.int64).copy_(buf[:, 0], np.arange(1, 5, dtype=np.int64))
    assert buf.tolist() == [[1, 0], [2, 0], [3, 0], [4, 0]]


def test_more_values_than_the_destination_holds_are_refused():
    # the raw copy has no size check of its own, so it would write the rest
    # over whatever follows the destination
    buf = torch.zeros(16, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError):
        PinnedStager(torch.int64).copy_(buf[:4], np.arange(1, 9, dtype=np.int64))
    assert buf.tolist() == [0] * 16


def test_a_lent_segment_is_not_rewritten_under_a_queued_copy():
    # each block fills a segment, so the third is back at the first one's
    stager = PinnedStager(torch.int32, depth=2)
    n = PinnedStager.MIN_SEGMENT_BYTES // 4
    dsts = [torch.zeros(n, dtype=torch.int32, device="cuda") for _ in range(5)]
    torch.cuda._sleep(500_000_000)
    for i, dst in enumerate(dsts):
        with stager.lend(n, dst.device) as values:
            values[:] = i + 1
            dst.copy_(torch.from_numpy(values), non_blocking=True)
        if i < 2:
            assert not torch.cuda.current_stream().query(), "the copy is done: nothing is in flight to overwrite"
    assert [dst.unique().tolist() for dst in dsts] == [[1], [2], [3], [4], [5]]
