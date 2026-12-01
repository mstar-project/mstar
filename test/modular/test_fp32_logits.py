"""The fp32 logits kernel (`fp32_logits`) against an fp32 matmul with the weights widened, the fp32 LM head it replaces:
fp32 activations, bf16 weights (exact in fp32), a vocab and a width that aren't multiples of the tiles, at a decode's
rows and a prefill's last rows."""

import pytest
import torch

from mstar.model.components import fp32_logits

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="a Triton kernel")


@pytest.mark.parametrize("rows", [1, 5, 16, 70])
def test_the_logits_are_the_fp32_head_s(rows):
    torch.manual_seed(0)
    x = torch.randn(rows, 3072 + 40, device="cuda")
    w = (torch.randn(12000 + 77, 3072 + 40, device="cuda") * 0.02).to(torch.bfloat16)
    assert fp32_logits.available(x, w)
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        want = x @ w.float().T
    finally:
        torch.set_float32_matmul_precision(was)
    got = fp32_logits.fp32_logits(x, w)
    assert got.dtype == torch.float32 and got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
