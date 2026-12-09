"""ROCm GPU parity tests for Triton ``mstar::fused_add_rms_norm``."""

from __future__ import annotations

import pytest
import torch

from mstar.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_rocm()),
    reason="ROCm GPU required",
)

DEV = torch.device("cuda")
EPS = 1e-6


def _assert_rounded_once(out: torch.Tensor, ref_fp32: torch.Tensor) -> None:
    ref = ref_fp32.to(out.dtype)
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 1e-4, f"relative error {rel:.2e} (a truncating store gives ~4e-3)"
    rtol = 2**-7 if out.dtype == torch.bfloat16 else 2**-10
    torch.testing.assert_close(out, ref, rtol=rtol, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gemma", [False, True])
@pytest.mark.parametrize("hidden", [1024, 2048, 4096])
@pytest.mark.parametrize("rows", [1, 4, 16, 64, 128])
def test_triton_fused_add_rms_norm_matches_reference(dtype, gemma, hidden, rows):
    g = torch.Generator(device=DEV).manual_seed(hidden + rows + int(gemma))
    h = torch.randn(rows, hidden, dtype=dtype, device=DEV, generator=g)
    r = torch.randn(rows, hidden, dtype=dtype, device=DEV, generator=g) * 4
    w = torch.randn(hidden, dtype=dtype, device=DEV, generator=g) * 0.5

    # fp32 reference matching FlashInfer's single-rounding semantics
    total_f32 = h.float() + r.float()
    ref_r = total_f32.to(dtype)
    wf = w.float() + 1.0 if gemma else w.float()
    ref_h_f32 = total_f32 * torch.rsqrt(total_f32.square().mean(dim=-1, keepdim=True) + EPS) * wf

    torch.ops.mstar.fused_add_rms_norm(h, r, w, EPS, gemma)
    assert torch.equal(r, ref_r), "the new residual must be the fp32 sum rounded once"
    _assert_rounded_once(h, ref_h_f32)


@pytest.mark.parametrize("gemma", [False, True])
def test_fused_add_rms_norm_strided_weight_matches_reference(gemma):
    """A strided weight slice (weight[::2]) must fall back off the unit-stride
    Triton kernel and match the fp32 single-rounding reference."""
    from mstar.kernels.triton import norm as triton_norm

    hidden = 1024
    g = torch.Generator(device=DEV).manual_seed(99 + int(gemma))
    h = torch.randn(4, hidden, dtype=torch.bfloat16, device=DEV, generator=g)
    r = torch.randn(4, hidden, dtype=torch.bfloat16, device=DEV, generator=g) * 4
    w_buf = torch.randn(hidden * 2, dtype=torch.bfloat16, device=DEV, generator=g) * 0.5
    w = w_buf[::2]
    assert w.stride(-1) == 2

    with pytest.raises(ValueError, match="unit last-dimension stride"):
        triton_norm.fused_add_rms_norm(h.clone(), r.clone(), w, EPS, gemma)

    total_f32 = h.float() + r.float()
    ref_r = total_f32.to(torch.bfloat16)
    wf = w.float() + 1.0 if gemma else w.float()
    ref_h_f32 = total_f32 * torch.rsqrt(total_f32.square().mean(dim=-1, keepdim=True) + EPS) * wf

    torch.ops.mstar.fused_add_rms_norm(h, r, w, EPS, gemma)
    assert torch.equal(r, ref_r)
    _assert_rounded_once(h, ref_h_f32)
