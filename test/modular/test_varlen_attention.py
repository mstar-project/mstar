"""FlashInfer (CUDA) or AITER (ROCm) vs per-segment fp32 SDPA. Covers
SigLIP2's head_dim=72 alongside 64/80/128, causal and non-causal masks,
ragged segments, strided QKV views, and torch.compile."""

import pytest
import torch
import torch.nn.functional as F

from mstar.model.components import varlen_attention as va
from mstar.platforms import current_platform

kernel = va.varlen_attention_kernel() if torch.cuda.is_available() else None
pytestmark = pytest.mark.skipif(kernel is None, reason="needs CUDA with FlashInfer or ROCm with AITER")


def _reference(q, k, v, cu_q, cu_k, causal, scale):
    outs = []
    for i in range(cu_q.numel() - 1):
        qs = q[cu_q[i]:cu_q[i + 1]].transpose(0, 1).float()
        ks = k[cu_k[i]:cu_k[i + 1]].transpose(0, 1).float()
        vs = v[cu_k[i]:cu_k[i + 1]].transpose(0, 1).float()
        if ks.shape[0] != qs.shape[0]:
            ks = ks.repeat_interleave(qs.shape[0] // ks.shape[0], dim=0)
            vs = vs.repeat_interleave(qs.shape[0] // vs.shape[0], dim=0)
        mask = None
        if causal:
            # bottom-right aligned like flash_attn and AITER
            lq, lk = qs.shape[1], ks.shape[1]
            mask = torch.ones(lq, lk, dtype=torch.bool, device=q.device).tril(diagonal=lk - lq)
        outs.append(F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, scale=scale).transpose(0, 1))
    return torch.cat(outs).to(q.dtype)


def _cu(lengths):
    device = "cpu" if current_platform.is_cuda() else "cuda"
    return torch.tensor([0, *lengths], device=device).cumsum(0, dtype=torch.int32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 72, 80, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_matches_sdpa(dtype, head_dim, causal):
    torch.manual_seed(0)
    lengths = [1, 37, 256, 1000, 64]
    total, heads = sum(lengths), 16
    q, k, v = (torch.randn(total, heads, head_dim, device="cuda", dtype=dtype) for _ in range(3))
    cu = _cu(lengths)
    out = kernel(q, k, v, cu, cu, max(lengths), max(lengths), causal, head_dim ** -0.5)
    torch.testing.assert_close(out, _reference(q, k, v, cu, cu, causal, head_dim ** -0.5), atol=2e-2, rtol=2e-2)


def test_gqa_and_cross_lengths():
    torch.manual_seed(0)
    lq, lk = [5, 100, 33], [50, 100, 200]
    q = torch.randn(sum(lq), 8, 64, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(sum(lk), 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    cu_q, cu_k = _cu(lq), _cu(lk)
    for causal in (False, True):
        out = kernel(q, k, v, cu_q, cu_k, max(lq), max(lk), causal, None)
        torch.testing.assert_close(out, _reference(q, k, v, cu_q, cu_k, causal, None), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("lengths", [[200], [64, 200]])
def test_strided_inputs(lengths):
    # Views of a fused qkv projection have non-contiguous leading strides
    torch.manual_seed(0)
    qkv = torch.randn(sum(lengths), 3, 16, 72, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.unbind(1)
    cu = _cu(lengths).cuda()  # callers with only a device layout
    out = kernel(q, k, v, cu, cu, 200, 200, False, None)
    torch.testing.assert_close(out, _reference(q, k, v, cu, cu, False, None), atol=2e-2, rtol=2e-2)


def test_under_torch_compile():
    torch.manual_seed(0)
    lengths = [16, 300, 77]
    q, k, v = (torch.randn(sum(lengths), 4, 80, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    cu = _cu(lengths)

    def f(q, k, v, cu, m):
        return kernel(q * 1.0, k, v, cu, cu, m, m, False, None) + 1

    compiled = torch.compile(f, fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v, cu, 300), f(q, k, v, cu, 300), atol=1e-2, rtol=1e-2)
