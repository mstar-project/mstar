"""``mstar::skinny_linear`` (AITER's ``wvSpltK``) at decode width on AMD GPUs.

Its error against an fp32 reference must stay within that of ``F.linear``'s
(hipBLASLt) by a rounding, eager, compiled and in a captured graph; and only
one- and two-row bf16/fp16 calls may take it.
"""

import pytest
import torch
import torch.nn.functional as F

from mstar.model.components.skinny_linear import linear, use_skinny
from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="needs an AMD GPU")

DEV = "cuda"
# Qwen3.5-9B's attention QKV, GDN input, MLP down and LM head projections
SHAPES = [(10240, 4096), (12352, 4096), (4096, 12288), (248320, 4096)]


def _inputs(rows, n, k, dtype, seed=0):
    torch.manual_seed(seed)
    return (torch.randn(rows, k, device=DEV, dtype=dtype),
            torch.randn(n, k, device=DEV, dtype=dtype) * 0.02)


def _within_hipblaslt_error(out, x, w):
    """``out`` is no further from the fp32 product than ``F.linear`` is, give or take one ulp."""
    ref = x.float() @ w.float().t()
    base = (F.linear(x, w).float() - ref).abs().max().item()
    err = (out.float() - ref).abs().max().item()
    ulp = ref.abs().max().item() * torch.finfo(x.dtype).eps
    assert err <= base + ulp, f"max |err| {err:.4g} against F.linear's {base:.4g} (+ one ulp {ulp:.4g})"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("n,k", SHAPES)
@torch.inference_mode()
def test_decode_rows_match_hipblaslt(n, k, rows, dtype):
    x, w = _inputs(rows, n, k, dtype)
    assert use_skinny(x, w)
    _within_hipblaslt_error(linear(x, w), x, w)


@torch.inference_mode()
def test_only_decode_widths_take_it():
    x, w = _inputs(4, 4096, 4096, torch.bfloat16)
    assert use_skinny(x[:2], w)
    assert not use_skinny(x[:3], w), "three rows: F.linear is faster"
    assert not use_skinny(x[:1].float(), w.float()), "fp32 stays on F.linear"
    assert not use_skinny(x[:1], w.t().contiguous().t()), "a transposed weight stays on F.linear"
    assert not use_skinny(x[:1], w[:4095]), "an odd output width stays on F.linear"
    with torch.enable_grad():
        assert not use_skinny(x[:1], w), "no autograd formula, so not with grad on"


@torch.inference_mode()
def test_three_d_input_and_bias():
    """A ``[batch, seq, K]`` activation with one token, and a bias, as a linear layer passes them."""
    x, w = _inputs(1, 4096, 4096, torch.bfloat16)
    bias = torch.randn(4096, device=DEV, dtype=torch.bfloat16)
    out = linear(x.view(1, 1, 4096), w, bias)
    assert out.shape == (1, 1, 4096)
    assert torch.equal(out.view(1, 4096), linear(x, w) + bias)


@torch.inference_mode()
def test_compiled_and_captured():
    """Inductor keeps the op, and a captured graph replays it on new inputs."""
    x, w = _inputs(1, 12352, 4096, torch.bfloat16)
    fn = torch.compile(lambda a: linear(a, w), fullgraph=True, dynamic=False)
    static = x.clone()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn(static)  # compiles and warms up outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(static)
    for seed in (1, 2):
        new, _ = _inputs(1, 12352, 4096, torch.bfloat16, seed=seed)
        static.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        _within_hipblaslt_error(out, new, w)
