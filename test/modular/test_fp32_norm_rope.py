"""FlashInfer's RMSNorm and RoPE take half precision. An fp32 RMSNorm runs the
portable kernel in fp32, and fp32 q and k at RoPE are refused (CUDA)."""
import pytest
import torch

from mstar.engine.resources.position.rope import rope_apply_qk_inplace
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


def test_fp32_q_and_k_at_rope_are_refused():
    q, k = torch.randn(2, 1, 64, device=DEVICE), torch.randn(2, 1, 64, device=DEVICE)
    pos_ids = torch.arange(2, device=DEVICE, dtype=torch.int32)
    with pytest.raises(TypeError, match="set PositionConfig.rope_dtype"):
        rope_apply_qk_inplace(q, k, pos_ids, None, None, False, 1.0, 1e4)
