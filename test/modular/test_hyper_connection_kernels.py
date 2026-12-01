"""The fused hyper-connection reads (`hyper_connection_kernels.hc_read`) against Hy4-flash's torch iHC, which they
replace on the GPU: a block's read and its norm, with and without the previous block's write folded in, and the
head's read, at Hy4-flash's width (4 streams of 3072, not a power of two) for a decode's rows and a prefill's. The
torch side runs its fp32 matmuls in full fp32, as the kernels do (the process default is TF32)."""

import contextlib

import pytest
import torch

from mstar.model.components import hyper_connection_kernels as hck
from mstar.model.hy4_flash.components.ihc import HyperConnection, HyperHead, merge

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels")

M, D, EPS, HC_EPS, NORM_EPS = 4, 3072, 1e-6, 1e-6, 1e-5


@contextlib.contextmanager
def _full_fp32():
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(was)


def _rms(x, w):
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + NORM_EPS) * w.float()).to(x.dtype)


def _site(dev):
    hc = HyperConnection(M, D, norm_eps=EPS, hc_eps=HC_EPS, magnitude=2.0).to(dev)
    hc.hc_fn.data.normal_(0, 0.02)
    hc.hc_base.data.normal_(0, 0.5)
    hc.hc_scale.data.uniform_(0.5, 1.5)
    return hc


@pytest.mark.parametrize("rows", [1, 16, 700])
@pytest.mark.parametrize("written", [False, True])
def test_a_site_read_matches_the_torch_read(rows, written):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    hc, norm_w = _site(dev), torch.randn(D, device=dev, dtype=torch.bfloat16)
    streams = torch.randn(rows, M, D, device=dev, dtype=torch.bfloat16)
    write = (torch.rand(rows, M, device=dev) * 2, torch.randn(rows, D, device=dev, dtype=torch.bfloat16))
    want_streams = merge(*write, streams) if written else streams
    with _full_fp32():
        want_post, x = hc(want_streams)
    want_x = _rms(x, norm_w)
    got_streams, got_post, got_x = hck.hc_read(
        streams, hc.hc_fn, hc.hc_scale, hc.hc_base, norm_w, rms_eps=EPS, hc_eps=HC_EPS, norm_eps=NORM_EPS,
        magnitude=2.0, write=write if written else None)
    # the write may round once (a fused multiply-add) where torch rounds twice
    torch.testing.assert_close(got_streams.float(), want_streams.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_post, want_post, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_x.float(), want_x.float(), rtol=2e-2, atol=2e-2)


def test_the_head_read_matches_the_torch_head():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    cfg = type("Cfg", (), {"hc_mult": M, "hidden_size": D, "rms_norm_eps": EPS, "hc_eps": HC_EPS})
    head = HyperHead(cfg).to(dev)
    head.hc_head_fn.data.normal_(0, 0.02)
    head.hc_head_base.data.normal_(0, 0.5)
    head.hc_head_scale.data.fill_(1.2)
    norm_w = torch.randn(D, device=dev, dtype=torch.bfloat16)
    streams = torch.randn(5, M, D, device=dev, dtype=torch.bfloat16)
    write = (torch.rand(5, M, device=dev) * 2, torch.randn(5, D, device=dev, dtype=torch.bfloat16))
    with _full_fp32():
        want = _rms(head(merge(*write, streams)), norm_w)
    _, post, got = hck.hc_read(streams, head.hc_head_fn, head.hc_head_scale, head.hc_head_base, norm_w, rms_eps=EPS,
                               hc_eps=HC_EPS, norm_eps=NORM_EPS, write=write)
    assert post is None
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
