"""`mstar.engine.resources.releasable`: buffers whose memory `/sleep` gives back and `/wake_up`
maps again at the same addresses, under a captured graph."""

import pytest
import torch

from mstar.engine.resources import releasable

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture
def sleep_mode(monkeypatch):
    monkeypatch.setenv("MSTAR_SLEEP_MODE", "1")


def test_off_by_default_gives_torch_tensors(monkeypatch):
    monkeypatch.delenv("MSTAR_SLEEP_MODE", raising=False)
    assert not releasable.enabled()
    t = releasable.zeros((2, 3), torch.float32, "cpu")
    assert torch.equal(t, torch.zeros(2, 3))
    assert not releasable.is_releasable(t)


def test_cpu_tensors_stay_torch_with_sleep_mode(sleep_mode):
    t = releasable.empty(4, torch.int32, "cpu")
    assert t.shape == (4,) and t.dtype == torch.int32 and t.device.type == "cpu"


@cuda
@pytest.mark.gpu_exclusive
def test_release_and_restore_keep_addresses_under_a_graph(sleep_mode):
    device = torch.cuda.current_device()
    mib = 1 << 20
    kv = releasable.zeros((64, mib), torch.bfloat16, "cuda")  # 128 MiB
    assert releasable.is_releasable(kv) and torch.count_nonzero(kv) == 0
    out = torch.zeros((), device="cuda", dtype=torch.float32)
    kv.fill_(1.0)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out.copy_(kv.float().sum())
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        out.copy_(kv.float().sum())
    graph.replay()
    torch.cuda.synchronize()
    assert out.item() == kv.numel()
    ptr = kv.data_ptr()

    free_before, _ = torch.cuda.mem_get_info()
    assert releasable.release(device) >= kv.numel() * 2
    assert releasable.released(device)
    free_asleep, _ = torch.cuda.mem_get_info()
    assert free_asleep - free_before >= 120 * mib

    assert releasable.restore(device) >= kv.numel() * 2
    assert not releasable.released(device)
    assert kv.data_ptr() == ptr
    # restored memory reads as zeros, and the graph reads it at the same address
    graph.replay()
    torch.cuda.synchronize()
    assert out.item() == 0.0
    kv.fill_(2.0)
    graph.replay()
    torch.cuda.synchronize()
    assert out.item() == 2.0 * kv.numel()

    # releasing twice, and restoring twice, do nothing the second time
    releasable.release(device)
    assert releasable.release(device) == 0
    releasable.restore(device)
    assert releasable.restore(device) == 0

    releasable.free(kv)
    assert not releasable.is_releasable(kv)
