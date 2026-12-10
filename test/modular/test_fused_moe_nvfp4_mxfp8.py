"""Native NVFP4 and MXFP8 routed experts: CPU dequant/precision/loader roundtrip and CUDA Triton kernels."""
from __future__ import annotations

import math

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_precision, materialize
from mstar.model.components.moe import FusedExperts, dispatch_experts_fused
from mstar.model.inkling2.weight_loader import (
    _deinterleave_rows,
    dequantize_experts,
    detect_expert_formats,
    load_inkling2_weights,
)
from mstar.utils.fused_moe.nvfp4_mxfp8 import (
    dequant_mxfp8,
    dequant_nvfp4,
    fused_experts_mxfp8,
    fused_experts_nvfp4,
)

SOFTCAPS = (4.0, 25.0)
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + triton")


def _make_nvfp4(E: int, H: int, I: int, device="cpu", seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g).to(device)
    s13 = (torch.rand((E, 2 * I, H // 16), generator=g) * 1.5 + 0.25).to(torch.float8_e4m3fn).to(device)
    gs13 = (torch.rand((E,), generator=g) * 0.5 + 0.5).to(torch.float32).to(device) / math.sqrt(H) * 0.2
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g).to(device)
    s2 = (torch.rand((E, H, I // 16), generator=g) * 1.5 + 0.25).to(torch.float8_e4m3fn).to(device)
    gs2 = (torch.rand((E,), generator=g) * 0.5 + 0.5).to(torch.float32).to(device) / math.sqrt(I) * 0.2
    return w13, s13, gs13, w2, s2, gs2


def _make_mxfp8(E: int, H: int, I: int, device="cpu", seed: int = 1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13 = (torch.randn((E, 2 * I, H), generator=g) * 0.5).to(torch.float8_e4m3fn).to(device)
    s13 = torch.randint(120, 125, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g).to(device)
    w2 = (torch.randn((E, H, I), generator=g) * 0.5).to(torch.float8_e4m3fn).to(device)
    s2 = torch.randint(120, 125, (E, H, I // 32), dtype=torch.uint8, generator=g).to(device)
    return w13, s13, w2, s2


def _make_routing(T: int, E: int, K: int, device="cpu", seed: int = 2):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn(T, E, generator=g)
    vals, ids = torch.topk(scores, K, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32).to(device)
    return weights, ids.to(torch.int64).to(device)


def _fp32_reference(x, w13_f32, w2_f32, topk_w, topk_ids, softcaps=SOFTCAPS, reduce_results=True, skip_invalid=False):
    T, H = x.shape
    E = w13_f32.shape[0]
    K = topk_ids.shape[1]
    xf = x.float()
    tw = topk_w.float()
    slots = torch.zeros(T, K, H, dtype=torch.float32, device=x.device)
    for t in range(T):
        for k in range(K):
            e = int(topk_ids[t, k])
            if skip_invalid and (e < 0 or e >= E):
                continue
            gu = xf[t] @ w13_f32[e].T
            g, u = gu.chunk(2, dim=-1)
            if softcaps is None:
                act = torch.nn.functional.silu(g) * u
            else:
                cg, cu = softcaps
                act = cg * torch.tanh(g / cg) * torch.sigmoid(g) * (cu * torch.tanh(u / cu))
            slots[t, k] = (act @ w2_f32[e].T) * tw[t, k]
    out = slots.sum(dim=1) if reduce_results else slots
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# CPU tests (always run in CI)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weight_format", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("softcaps", [SOFTCAPS, None])
def test_fused_experts_cpu_matches_dequantize_experts(weight_format, softcaps):
    E, H, I, T, K = 4, 64, 32, 5, 2
    experts = FusedExperts(
        num_experts=E, hidden_size=H, intermediate_size=I, softcaps=softcaps, weight_format=weight_format,
    )
    if weight_format == "nvfp4":
        w13, s13, gs13, w2, s2, gs2 = _make_nvfp4(E, H, I, seed=10)
        with torch.no_grad():
            experts.gate_up_proj.copy_(w13)
            experts.gate_up_scale.copy_(s13)
            experts.gate_up_global_scale.copy_(gs13)
            experts.down_proj.copy_(w2)
            experts.down_scale.copy_(s2)
            experts.down_global_scale.copy_(gs2)
        ref_w13 = dequantize_experts(w13, s13, gs13, torch.ones_like(gs13), torch.bfloat16)
        ref_w2 = dequantize_experts(w2, s2, gs2, torch.ones_like(gs2), torch.bfloat16)
    else:
        w13, s13, w2, s2 = _make_mxfp8(E, H, I, seed=11)
        with torch.no_grad():
            experts.gate_up_proj.copy_(w13)
            experts.gate_up_scale.copy_(s13)
            experts.down_proj.copy_(w2)
            experts.down_scale.copy_(s2)
        ref_w13 = dequantize_experts(w13, s13, None, None, torch.bfloat16)
        ref_w2 = dequantize_experts(w2, s2, None, None, torch.bfloat16)

    torch.manual_seed(3)
    x = torch.randn(T, H, dtype=torch.bfloat16)
    tw, ids = _make_routing(T, E, K, seed=4)
    token_valid = torch.tensor([True, True, False, True, False])

    got = experts(x, tw, ids, token_valid=token_valid)
    masked_ids = torch.where(token_valid[:, None], ids, E)
    masked_tw = torch.where(token_valid[:, None], tw, 0.0)
    want = dispatch_experts_fused(
        x, ref_w13, ref_w2, E, masked_ids, masked_tw, skip_invalid=True, softcaps=softcaps,
    )
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_precision_preserves_quantized_tensors_and_validates_dtypes():
    class _Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = nn.Linear(64, 64, bias=False)
            self.nvfp4 = FusedExperts(num_experts=4, hidden_size=64, intermediate_size=32, weight_format="nvfp4")
            self.mxfp8 = FusedExperts(num_experts=4, hidden_size=64, intermediate_size=32, weight_format="mxfp8")

    policy = NodePrecision(torch.bfloat16)

    # Also verify under default dtype bf16 (as MultimodalDecoderModel._build does) and meta materialize
    with torch.device("meta"):
        meta_mod = _Wrapper()
    mod = materialize(meta_mod, policy, "cpu")
    apply_precision(mod, policy)
    apply_loaded_precision(mod, policy)

    assert mod.dense.weight.dtype is torch.bfloat16
    assert mod.nvfp4.gate_up_proj.dtype is torch.uint8
    assert mod.nvfp4.gate_up_scale.dtype is torch.float8_e4m3fn
    assert mod.nvfp4.gate_up_global_scale.dtype is torch.float32
    assert mod.nvfp4.down_proj.dtype is torch.uint8
    assert mod.nvfp4.down_scale.dtype is torch.float8_e4m3fn
    assert mod.nvfp4.down_global_scale.dtype is torch.float32
    assert mod.mxfp8.gate_up_proj.dtype is torch.float8_e4m3fn
    assert mod.mxfp8.gate_up_scale.dtype is torch.uint8
    assert mod.mxfp8.down_proj.dtype is torch.float8_e4m3fn
    assert mod.mxfp8.down_scale.dtype is torch.uint8

    # Tampering with a quantized tensor's dtype must be caught by apply_loaded_precision
    mod.nvfp4.gate_up_global_scale.data = mod.nvfp4.gate_up_global_scale.data.to(torch.bfloat16)
    with pytest.raises(ValueError, match="gate_up_global_scale"):
        apply_loaded_precision(mod, policy)


def test_detect_and_packed_inkling2_loader_roundtrip(tmp_path):
    E, H, I = 4, 64, 32
    w13_4, s13_4, gs13_4, w2_4, s2_4, gs2_4 = _make_nvfp4(E, H, I, seed=20)
    w13_8, s13_8, w2_8, s2_8 = _make_mxfp8(E, H, I, seed=21)
    denom = torch.full((E,), 2688.0, dtype=torch.float32)

    tensors = {
        "model.llm.layers.0.mlp.experts.w13_weight": w13_4,
        "model.llm.layers.0.mlp.experts.w13_weight_scale": s13_4,
        "model.llm.layers.0.mlp.experts.w13_weight_amax": gs13_4 * denom,
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": denom,
        "model.llm.layers.0.mlp.experts.w2_weight": w2_4,
        "model.llm.layers.0.mlp.experts.w2_weight_scale": s2_4,
        "model.llm.layers.0.mlp.experts.w2_weight_amax": gs2_4 * denom,
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": denom.clone(),
        "model.llm.layers.1.mlp.experts.w13_weight": w13_8,
        "model.llm.layers.1.mlp.experts.w13_weight_scale": s13_8,
        "model.llm.layers.1.mlp.experts.w2_weight": w2_8,
        "model.llm.layers.1.mlp.experts.w2_weight_scale": s2_8,
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))

    formats = detect_expert_formats(tmp_path)
    assert formats == {0: "nvfp4", 1: "mxfp8"}

    class _Mini(nn.Module):
        def __init__(self, fmts: dict[int, str]):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for idx in range(2):
                layer = nn.Module()
                layer.experts = FusedExperts(
                    num_experts=E, hidden_size=H, intermediate_size=I, softcaps=SOFTCAPS, weight_format=fmts.get(idx),
                )
                self.model.layers.append(layer)

    packed = _Mini(formats)
    bf16 = _Mini({}).to(torch.bfloat16)
    load_inkling2_weights(packed, tmp_path)
    load_inkling2_weights(bf16, tmp_path)

    # Packed weights dequantized must match bf16-loaded weights bit-for-bit
    torch.testing.assert_close(
        dequant_nvfp4(
            packed.model.layers[0].experts.gate_up_proj,
            packed.model.layers[0].experts.gate_up_scale,
            packed.model.layers[0].experts.gate_up_global_scale,
            dtype=torch.bfloat16,
        ),
        bf16.model.layers[0].experts.gate_up_proj,
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        dequant_mxfp8(
            packed.model.layers[1].experts.gate_up_proj,
            packed.model.layers[1].experts.gate_up_scale,
            dtype=torch.bfloat16,
        ),
        bf16.model.layers[1].experts.gate_up_proj,
        rtol=0, atol=0,
    )
    # Verify deinterleave happened properly on w13
    assert torch.equal(packed.model.layers[0].experts.gate_up_proj, _deinterleave_rows(w13_4))

    x = torch.randn(3, H, dtype=torch.bfloat16)
    tw, ids = _make_routing(3, E, 2, seed=22)
    for idx in range(2):
        torch.testing.assert_close(
            packed.model.layers[idx].experts(x, tw, ids),
            bf16.model.layers[idx].experts(x, tw, ids),
            rtol=0, atol=0,
        )


def test_lora_refused_on_quantized_experts():
    experts = FusedExperts(num_experts=4, hidden_size=64, intermediate_size=32, weight_format="nvfp4")
    x = torch.zeros(2, 64, dtype=torch.bfloat16)
    tw, ids = _make_routing(2, 4, 2)
    with pytest.raises(NotImplementedError, match="LoRA"):
        experts._dispatch(x, tw, ids, skip_invalid=False, lora=object())


@pytest.mark.parametrize("reduce_results", [True, False])
def test_custom_ops_registered_and_fake_shapes(reduce_results):
    assert hasattr(torch.ops.mstar, "fused_experts_nvfp4")
    assert hasattr(torch.ops.mstar, "fused_experts_mxfp8")
    T, H, I, E, K = 19, 256, 128, 8, 4
    expected = (T, H) if reduce_results else (T, K, H)
    with FakeTensorMode():
        x = torch.empty(T, H, dtype=torch.bfloat16)
        tw = torch.empty(T, K, dtype=torch.float32)
        ids = torch.empty(T, K, dtype=torch.int64)
        out4 = fused_experts_nvfp4(
            x,
            torch.empty(E, 2 * I, H // 2, dtype=torch.uint8),
            torch.empty(E, 2 * I, H // 16, dtype=torch.float8_e4m3fn),
            torch.empty(E, dtype=torch.float32),
            torch.empty(E, H, I // 2, dtype=torch.uint8),
            torch.empty(E, H, I // 16, dtype=torch.float8_e4m3fn),
            torch.empty(E, dtype=torch.float32),
            tw, ids, reduce_results=reduce_results, softcaps=SOFTCAPS,
        )
        out8 = fused_experts_mxfp8(
            x,
            torch.empty(E, 2 * I, H, dtype=torch.float8_e4m3fn),
            torch.empty(E, 2 * I, H // 32, dtype=torch.uint8),
            torch.empty(E, H, I, dtype=torch.float8_e4m3fn),
            torch.empty(E, H, I // 32, dtype=torch.uint8),
            tw, ids, reduce_results=reduce_results, softcaps=SOFTCAPS,
        )
    assert out4.shape == expected and out4.dtype == torch.bfloat16
    assert out8.shape == expected and out8.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# CUDA Triton kernel tests (per-pair decode + grouped GEMM)
# ---------------------------------------------------------------------------


@gpu
@pytest.mark.parametrize("T", [1, 2, 4, 8, 16, 64, 256])
@pytest.mark.parametrize("H,I,E,K", [(256, 128, 8, 4), (2304, 1152, 16, 4)])
def test_cuda_nvfp4_decode_and_grouped_match_fp32(T, H, I, E, K):
    device = "cuda"
    w13, s13, gs13, w2, s2, gs2 = _make_nvfp4(E, H, I, device=device, seed=100 + T)
    torch.manual_seed(200 + T)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    tw, ids = _make_routing(T, E, K, device=device, seed=300 + T)

    got = fused_experts_nvfp4(x, w13, s13, gs13, w2, s2, gs2, tw, ids, softcaps=SOFTCAPS)
    ref_w13 = dequant_nvfp4(w13, s13, gs13, dtype=torch.float32)
    ref_w2 = dequant_nvfp4(w2, s2, gs2, dtype=torch.float32)
    want = _fp32_reference(x, ref_w13, ref_w2, tw, ids, softcaps=SOFTCAPS)
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@gpu
@pytest.mark.parametrize("T", [1, 2, 4, 8, 16, 64, 256])
@pytest.mark.parametrize("H,I,E,K", [(256, 128, 8, 4), (2304, 1152, 16, 4)])
def test_cuda_mxfp8_decode_and_grouped_match_fp32(T, H, I, E, K):
    device = "cuda"
    w13, s13, w2, s2 = _make_mxfp8(E, H, I, device=device, seed=400 + T)
    torch.manual_seed(500 + T)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    tw, ids = _make_routing(T, E, K, device=device, seed=600 + T)

    got = fused_experts_mxfp8(x, w13, s13, w2, s2, tw, ids, softcaps=SOFTCAPS)
    ref_w13 = dequant_mxfp8(w13, s13, dtype=torch.float32)
    ref_w2 = dequant_mxfp8(w2, s2, dtype=torch.float32)
    want = _fp32_reference(x, ref_w13, ref_w2, tw, ids, softcaps=SOFTCAPS)
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@gpu
@pytest.mark.parametrize("weight_format,H,I", [("nvfp4", 208, 80), ("mxfp8", 224, 96)])
def test_cuda_non_tile_aligned_and_skip_invalid(weight_format, H, I):
    device = "cuda"
    T, E, K = 12, 8, 4
    torch.manual_seed(700)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    tw, ids = _make_routing(T, E, K, device=device, seed=701)
    # Mark last 3 tokens invalid (both sentinel E and negative -1)
    ids[-3:-1] = E
    ids[-1:] = -1
    tw[-3:] = 0.0

    if weight_format == "nvfp4":
        w13, s13, gs13, w2, s2, gs2 = _make_nvfp4(E, H, I, device=device, seed=702)
        got = fused_experts_nvfp4(
            x, w13, s13, gs13, w2, s2, gs2, tw, ids, skip_invalid=True, softcaps=SOFTCAPS,
        )
        want = _fp32_reference(
            x, dequant_nvfp4(w13, s13, gs13), dequant_nvfp4(w2, s2, gs2), tw, ids,
            softcaps=SOFTCAPS, skip_invalid=True,
        )
    else:
        w13, s13, w2, s2 = _make_mxfp8(E, H, I, device=device, seed=703)
        got = fused_experts_mxfp8(x, w13, s13, w2, s2, tw, ids, skip_invalid=True, softcaps=SOFTCAPS)
        want = _fp32_reference(
            x, dequant_mxfp8(w13, s13), dequant_mxfp8(w2, s2), tw, ids,
            softcaps=SOFTCAPS, skip_invalid=True,
        )
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
    assert torch.all(got[-3:] == 0)


def test_e8m0_0xff_is_nan_and_fake_strides_and_packed_tp_guard():
    # OCP MX §5.4.1: E8M0 0xff is NaN, not +inf.
    w = torch.ones((1, 1, 32), dtype=torch.float8_e4m3fn)
    s = torch.full((1, 1, 1), 255, dtype=torch.uint8)
    assert torch.isnan(dequant_mxfp8(w, s)).all()

    # Fake kernels must report contiguous strides even when hidden_states is transposed.
    T, H, I, E, K = 3, 64, 32, 4, 2
    w13_4, s13_4, gs13_4, w2_4, s2_4, gs2_4 = _make_nvfp4(E, H, I)
    w13_8, s13_8, w2_8, s2_8 = _make_mxfp8(E, H, I)
    tw, ids = _make_routing(T, E, K)
    with FakeTensorMode(allow_non_fake_inputs=True):
        x_t = torch.empty((H, T), dtype=torch.bfloat16).T
        out4 = fused_experts_nvfp4(x_t, w13_4, s13_4, gs13_4, w2_4, s2_4, gs2_4, tw, ids)
        out8 = fused_experts_mxfp8(x_t, w13_8, s13_8, w2_8, s2_8, tw, ids)
        assert out4.is_contiguous() and out4.stride() == (H, 1)
        assert out8.is_contiguous() and out8.stride() == (H, 1)

    # Packed FusedExperts must loudly reject TP/EP until sharded loaders exist.
    class _FakeGroup:
        world_size = 2
        rank = 0

    with pytest.raises(NotImplementedError):
        FusedExperts(
            num_experts=4, hidden_size=64, intermediate_size=32, comm_group=_FakeGroup(), weight_format="nvfp4",
        )
    with pytest.raises(NotImplementedError):
        FusedExperts(num_experts=4, hidden_size=64, intermediate_size=32, expert_parallel=True, weight_format="mxfp8")


@gpu
@pytest.mark.parametrize("T", [1, 16])
def test_cuda_nvfp4_e2m1_half_subnormal_codes_preserved(T):
    """Codes 1 (+0.5) and 9 (-0.5) pass through subnormal 2^-127 in bitcast unpack; verify no FTZ flush."""
    device = "cuda"
    E, H, I, K = 4, 128, 64, 2
    # Pack alternating code 1 (+0.5) and code 9 (-0.5) -> byte 0x91
    w13 = torch.full((E, 2 * I, H // 2), 0x91, dtype=torch.uint8, device=device)
    s13 = torch.ones((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=device)
    gs13 = torch.full((E,), 0.25, dtype=torch.float32, device=device)
    w2 = torch.full((E, H, I // 2), 0x11, dtype=torch.uint8, device=device)
    s2 = torch.ones((E, H, I // 16), dtype=torch.float8_e4m3fn, device=device)
    gs2 = torch.full((E,), 0.25, dtype=torch.float32, device=device)
    torch.manual_seed(900 + T)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=device)
    tw, ids = _make_routing(T, E, K, device=device, seed=910 + T)

    got = fused_experts_nvfp4(x, w13, s13, gs13, w2, s2, gs2, tw, ids, softcaps=SOFTCAPS)
    want = _fp32_reference(
        x, dequant_nvfp4(w13, s13, gs13), dequant_nvfp4(w2, s2, gs2), tw, ids, softcaps=SOFTCAPS,
    )
    assert got.abs().max() > 0.1
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@gpu
def test_cuda_mxfp8_fp16_large_scale_no_overflow():
    """Valid E4M3 (448) * E8M0 (256) exceeds FP16 max (65504); grouped GEMM must stay finite like per-pair."""
    device = "cuda"
    T, E, H, I, K = 16, 4, 128, 64, 2
    w13 = torch.full((E, 2 * I, H), 448.0, dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    s13 = torch.full((E, 2 * I, H // 32), 127 + 8, dtype=torch.uint8, device=device)  # 2^8 = 256
    w2 = torch.full((E, H, I), 1.0, dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    s2 = torch.full((E, H, I // 32), 127 - 4, dtype=torch.uint8, device=device)
    x = torch.full((T, H), 2.0**-14, dtype=torch.float16, device=device)
    tw, ids = _make_routing(T, E, K, device=device, seed=920)

    got = fused_experts_mxfp8(x, w13, s13, w2, s2, tw, ids, softcaps=SOFTCAPS)
    assert torch.isfinite(got).all()
    want = _fp32_reference(x, dequant_mxfp8(w13, s13), dequant_mxfp8(w2, s2), tw, ids, softcaps=SOFTCAPS)
    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)
