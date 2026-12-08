"""Tests for mstar.model.components.varlen_attention and BAGEL's eager ViT dispatch.
The AITER kernel itself is tested on ROCm hardware in test/rocm/test_varlen_attention.py."""

import sys
import types

import pytest
import torch

from mstar.engine.resources.attn.ragged import aiter as aiter_ragged
from mstar.model.components import varlen_attention as va
from mstar.platforms import dispatch as platform_dispatch


@pytest.fixture(autouse=True)
def _reset_varlen_dispatch():
    va._varlen_attention.reset()
    aiter_ragged.aiter_varlen_unavailable_reason.cache_clear()
    yield
    va._varlen_attention.reset()
    aiter_ragged.aiter_varlen_unavailable_reason.cache_clear()


@pytest.mark.parametrize(("platform", "aiter_state", "expected"), [
    ("rocm", "ok", True),
    ("rocm", "missing", False),
    ("rocm", "broken_import", False),
    ("cuda", "ok", False),
    ("cpu", "ok", False),
])
def test_varlen_kernel_uses_platform_dispatch_and_real_aiter_import(monkeypatch, platform, aiter_state, expected):
    """Availability dispatches by platform and requires AITER's varlen symbol
    to actually import (a broken/partial aiter package falls back instead of
    failing at forward time)."""
    monkeypatch.setattr(platform_dispatch, "current_platform", types.SimpleNamespace(name=platform))
    if aiter_state == "ok":
        fake_aiter = types.ModuleType("aiter")
        fake_aiter.flash_attn_varlen_func = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    elif aiter_state == "broken_import":
        # Package exists in sys.modules (find_spec would say present), but importing the symbol fails.
        fake_aiter = types.ModuleType("aiter")
        monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    else:
        monkeypatch.setitem(sys.modules, "aiter", None)

    assert va.varlen_attention_available() is expected
    assert (va.varlen_attention_kernel() is va.varlen_attention) is expected


def test_fake_kernel_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty(10, 4, 72)
        v = torch.empty(12, 2, 72)
        cu = torch.empty(3, dtype=torch.int32)
        out = torch.ops.mstar.varlen_attention(q, v, v, cu, cu, 6, 7, False, None)
    assert out.shape == (10, 4, 72)


def test_varlen_op_returns_contiguous_output(monkeypatch):
    """mstar::varlen_attention returns a contiguous tensor matching its fake."""
    def noncontiguous_aiter(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
        return (q.transpose(0, 1).contiguous().transpose(0, 1), None)

    fake_aiter = types.ModuleType("aiter")
    fake_aiter.flash_attn_varlen_func = noncontiguous_aiter
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)

    q = torch.randn(6, 4, 72)
    cu = torch.tensor([0, 2, 6], dtype=torch.int32)
    out = va.varlen_attention(q, q, q, cu, cu, 4, 4, False, None)
    assert out.is_contiguous() and out.shape == q.shape


class _CudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def test_bagel_vit_attend_dispatches_to_varlen_op_or_sdpa(monkeypatch):
    """Without flash_attn, BagelViTAttention.attend runs varlen_attention on GPU
    tensors when available (ROCm + working AITER) and falls back to _sdpa_varlen
    otherwise."""
    from mstar.model.bagel.components import vit_encoder
    from mstar.model.bagel.config import BagelViTConfig

    cfg = BagelViTConfig(hidden_size=288, num_attention_heads=4, num_hidden_layers=1)
    attn = vit_encoder.BagelViTAttention(cfg, layer=0)
    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", False)

    q_cpu = torch.randn(5, 4, 72)
    k_cpu = torch.randn(5, 4, 72)
    v_cpu = torch.randn(5, 4, 72)
    q = q_cpu.as_subclass(_CudaTensor)
    k = k_cpu.as_subclass(_CudaTensor)
    v = v_cpu.as_subclass(_CudaTensor)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)

    # Available (ROCm + working AITER) with GPU tensors: calls the varlen op with int max_seqlen
    recorded = []
    sentinel = torch.full_like(q_cpu, 42.0)

    def fake_aiter_fn(q_, k_, v_, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
        recorded.append((cu_q.dtype, max_q, max_k, causal, softmax_scale))
        return sentinel

    fake_aiter = types.ModuleType("aiter")
    fake_aiter.flash_attn_varlen_func = fake_aiter_fn
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(platform_dispatch, "current_platform", types.SimpleNamespace(name="rocm"))

    out = attn.attend(q, k, v, cu, max_seqlen=3, causal=False, scale=0.125)
    assert torch.equal(out, sentinel)
    assert recorded == [(torch.int32, 3, 3, False, 0.125)]

    # Unavailable (broken AITER on ROCm): falls back cleanly to _sdpa_varlen
    va._varlen_attention.reset()
    aiter_ragged.aiter_varlen_unavailable_reason.cache_clear()
    monkeypatch.setitem(sys.modules, "aiter", types.ModuleType("aiter"))

    sdpa_out = attn.attend(q, k, v, cu, max_seqlen=3, causal=False, scale=0.125)
    expected = vit_encoder._sdpa_varlen(q_cpu, k_cpu, v_cpu, cu, causal=False, scale=0.125)
    assert torch.equal(sdpa_out, expected)


def test_bagel_vit_attend_cpu_tensors_use_sdpa_on_rocm(monkeypatch):
    """On a ROCm host with working AITER, CPU tensors stay on _sdpa_varlen
    instead of dispatching to the GPU varlen kernel, while GPU tensors take
    varlen_attention_kernel()."""
    from mstar.model.bagel.components import vit_encoder
    from mstar.model.bagel.config import BagelViTConfig

    cfg = BagelViTConfig(hidden_size=288, num_attention_heads=4, num_hidden_layers=1)
    attn = vit_encoder.BagelViTAttention(cfg, layer=0)
    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", False)

    q_cpu = torch.randn(5, 4, 72)
    k_cpu = torch.randn(5, 4, 72)
    v_cpu = torch.randn(5, 4, 72)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)

    kernel_calls = []
    sentinel = torch.full_like(q_cpu, 7.0)

    def fake_aiter_fn(q_, k_, v_, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
        kernel_calls.append(q_.is_cuda)
        return sentinel

    fake_aiter = types.ModuleType("aiter")
    fake_aiter.flash_attn_varlen_func = fake_aiter_fn
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(platform_dispatch, "current_platform", types.SimpleNamespace(name="rocm"))

    sdpa_calls = []
    orig_sdpa = vit_encoder._sdpa_varlen

    def spy_sdpa(*args, **kwargs):
        sdpa_calls.append(args[0].is_cuda)
        return orig_sdpa(*args, **kwargs)

    monkeypatch.setattr(vit_encoder, "_sdpa_varlen", spy_sdpa)

    # CPU tensors on ROCm host stay on _sdpa_varlen
    cpu_out = attn.attend(q_cpu, k_cpu, v_cpu, cu, max_seqlen=3, causal=False, scale=0.125)
    expected = orig_sdpa(q_cpu, k_cpu, v_cpu, cu, causal=False, scale=0.125)
    assert torch.equal(cpu_out, expected)
    assert sdpa_calls == [False]
    assert kernel_calls == []

    # GPU-typed tensors on ROCm host take varlen_attention_kernel()
    q_gpu = q_cpu.as_subclass(_CudaTensor)
    k_gpu = k_cpu.as_subclass(_CudaTensor)
    v_gpu = v_cpu.as_subclass(_CudaTensor)
    gpu_out = attn.attend(q_gpu, k_gpu, v_gpu, cu, max_seqlen=3, causal=False, scale=0.125)
    assert torch.equal(gpu_out, sentinel)
    assert kernel_calls == [True]
    assert sdpa_calls == [False]
