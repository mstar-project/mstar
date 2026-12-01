"""gpt-oss's kernels on a GPU: the sinks' Triton scale, and both MXFP4 expert layouts against the same math in torch.
Skipped without CUDA; the FlashInfer case needs a Hopper GPU (its first run compiles FlashInfer's MoE module)."""

import pytest
import torch

from mstar.engine.resources.attn.sinks import apply_sinks_
from mstar.model.components.mxfp4_moe import BF16, FLASHINFER_SM90
from mstar.model.gpt_oss.tests.test_gpt_oss import _random_experts
from mstar.utils.fused_moe import mxfp4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
# the largest step, as gpt-oss's 2048-token budget
_MAX_TOKENS = 2048


def test_sinks_kernel_matches_torch():
    g = torch.Generator(device="cuda").manual_seed(0)
    out = torch.randn(37, 12, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    lse = torch.randn(37, 12, device="cuda", generator=g) * 4
    lse[3] = -torch.inf
    sinks = torch.randn(12, device="cuda", generator=g)
    want = (out.float() * torch.sigmoid(lse - sinks).unsqueeze(-1)).to(torch.bfloat16)
    torch.testing.assert_close(apply_sinks_(out.clone(), lse, sinks), want, rtol=0, atol=1e-2)


def _reference(experts_cpu, x, weights, ids):
    """The bf16 layout's torch math, on the experts before they're finalized for the GPU."""
    ref = experts_cpu
    ref.finalize(BF16, max_tokens=_MAX_TOKENS)
    return ref._reference(x.cpu().float(), weights.cpu(), ids.cpu()).cuda()


def _routing(tokens, experts, top_k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(tokens, experts, device="cuda", generator=g)
    top, ids = logits.topk(top_k, dim=-1)
    return torch.softmax(top, dim=-1), ids


@pytest.mark.parametrize("tokens", [1, 7, 300])
def test_bf16_experts_match_torch(tokens):
    E, H, I, k = 8, 256, 384, 4
    x = torch.randn(tokens, H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)) * 0.5
    weights, ids = _routing(tokens, E, k, 2)
    want = _reference(_random_experts(E, H, I).float(), x, weights, ids)
    experts = _random_experts(E, H, I).to(device="cuda", dtype=torch.bfloat16)
    assert experts.finalize(BF16, max_tokens=_MAX_TOKENS) == BF16
    # the engine casts the node to its dtype after the model finalizes
    experts.to(torch.bfloat16)
    got = experts(x.to(torch.bfloat16), weights, ids).float()
    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2 * want.abs().max().item())


_hopper = pytest.mark.skipif(
    not (torch.cuda.is_available() and mxfp4.flashinfer_sm90_applies(torch.device("cuda"))),
    reason="FlashInfer's SM90 MXFP4 MoE runs on Hopper",
)
# hidden and intermediate off the kernel's 128 tile, as gpt-oss's 2880 is, so the padding is exercised
_E, _H, _I, _K = 8, 320, 352, 4


def _check_flashinfer_experts(tokens, tune):
    x = torch.randn(tokens, _H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)) * 0.5
    weights, ids = _routing(tokens, _E, _K, 2)
    want = _reference(_random_experts(_E, _H, _I).float(), x, weights, ids)
    experts = _random_experts(_E, _H, _I).to(device="cuda", dtype=torch.bfloat16)
    assert experts.finalize(FLASHINFER_SM90, max_tokens=_MAX_TOKENS) == FLASHINFER_SM90
    # the engine casts the node to its dtype after the model finalizes; FlashInfer's swiglu scalars stay fp32
    experts.to(torch.bfloat16)
    if tune:
        experts.autotune(_K, torch.bfloat16)
    got = experts(x.to(torch.bfloat16), weights, ids).float()
    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2 * want.abs().max().item())


@_hopper
@pytest.mark.parametrize("tokens", [1, 16, 300])
def test_flashinfer_experts_match_torch(tokens):
    # FlashInfer's default tactics; runs before the tuning below, whose tactics are process-wide
    _check_flashinfer_experts(tokens, tune=False)


@_hopper
@pytest.mark.parametrize("tokens", [1, 48, 300, 600, 1500, _MAX_TOKENS, 3000])
def test_autotuned_flashinfer_experts_match_torch(tokens):
    # the tactics serving runs, tuned at load: steps between the powers of two (600, 1500) take the 256-step
    # buckets', and one past the largest step the largest bucket's
    _check_flashinfer_experts(tokens, tune=True)
