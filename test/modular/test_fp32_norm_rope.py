"""FlashInfer's RMSNorm takes half precision. An fp32 RMSNorm runs the portable
kernel in fp32 (CUDA)."""
import pytest
import torch

from mstar.engine.resources.rms_norm import run_rms_norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICE = torch.device("cuda")


def test_fp32_rms_norm_runs_in_fp32_and_matches_bf16_kernel():
    torch.manual_seed(0)
    x = torch.randn(16, 256, device=DEVICE)
    w = torch.randn(256, device=DEVICE)
    out = run_rms_norm(x, w, eps=1e-6)
    assert out.dtype is torch.float32
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    torch.testing.assert_close(out, ref)
    fused = run_rms_norm(x.bfloat16(), w.bfloat16(), eps=1e-6)
    torch.testing.assert_close(out, fused.float(), atol=5e-2, rtol=2e-2)
