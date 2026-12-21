"""Inkling 2's NVFP4 and MXFP8 routed experts as the checkpoint requires them: the PyTorch reference of the activation
quantization against an independent per-block oracle, the GEMMs' weight layout, the router, the devices the experts
run on, the align op's skipped slots, and the ported vLLM expert path: on Blackwell vLLM's bits, within quantization
noise of the reference, the same bits for a token alone and in any batch; on Hopper within noise of the reference on
bf16 activations; on both padding tokens skipped, the dtypes the precision check finds after `finalize`, and under
torch.compile and CUDA graphs. The loader and its recipe checks are `mstar/model/inkling2/tests/test_weight_loader.py`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from inkling2_experts_reference import (
    checkpoint_layout,
    dequant_mxfp8,
    fused_experts_quantized_reference,
    quantize_mxfp8_rows,
    quantize_nvfp4_rows,
    route_reference,
)
from torch import nn

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_precision, materialize
from mstar.model.inkling2.components import experts as experts_module
from mstar.model.inkling2.components.experts import Inkling2Experts, check_device
from mstar.model.inkling2.ops.nvfp4_mxfp8 import check_expert_shapes, expert_layout
from mstar.platforms import CudaPlatform, RocmPlatform

SOFTCAPS = (4.0, 25.0)
ROUTE_SCALE = 8.0
IS_ROCM = getattr(torch.version, "hip", None) is not None
ARCH = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() and not IS_ROCM else 0
sm100 = pytest.mark.skipif(ARCH != 10, reason="needs a Blackwell (sm_100 family) GPU")


def _real_triton() -> None:
    if not hasattr(pytest.importorskip("triton"), "__path__"):
        pytest.skip("needs the real triton package (conftest stubs it where it is not installed)")


def _checkpoint_experts(weight_format: str, E: int, H: int, I: int, device="cpu", seed: int = 0):
    """Random experts in the checkpoint's layout: ``(w13, s13, a13, d13, w2, s2, a2, d2)`` (a/d None for
    MXFP8)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if weight_format == "nvfp4":
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
        s13 = (torch.rand((E, 2 * I, H // 16), generator=g) * 1.5 + 0.25).to(torch.float8_e4m3fn)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
        s2 = (torch.rand((E, H, I // 16), generator=g) * 1.5 + 0.25).to(torch.float8_e4m3fn)
        d = torch.full((1,), 2688.0)
        a13 = (torch.rand((E,), generator=g) * 0.5 + 0.5) / math.sqrt(H) * 0.2 * d
        a2 = (torch.rand((E,), generator=g) * 0.5 + 0.5) / math.sqrt(I) * 0.2 * d
        out = (w13, s13, a13, d, w2, s2, a2, d.clone())
    else:
        w13 = (torch.randn((E, 2 * I, H), generator=g) * 0.5).to(torch.float8_e4m3fn)
        s13 = torch.randint(118, 123, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g)
        w2 = (torch.randn((E, H, I), generator=g) * 0.5).to(torch.float8_e4m3fn)
        s2 = torch.randint(118, 123, (E, H, I // 32), dtype=torch.uint8, generator=g)
        out = (w13, s13, None, None, w2, s2, None, None)
    return tuple(None if t is None else t.to(device) for t in out)


def _gate(E: int, H: int, device="cpu", seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """A router's bf16 weight and fp32 selection bias."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    weight = (torch.randn(E, H, generator=g) / math.sqrt(H)).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.05
    return weight.to(device), bias.to(device)


def _module(weight_format: str, E: int, H: int, I: int, K: int, device="cpu", seed: int = 0):
    """An `Inkling2Experts` filled as the loader fills it, from random checkpoint experts and router weights, and
    finalized; and the checkpoint experts and router weights."""
    ckpt = _checkpoint_experts(weight_format, E, H, I, device, seed)
    gate = _gate(E, H, device, seed + 1)
    experts = Inkling2Experts(num_experts=E, hidden_size=H, intermediate_size=I, top_k=K, route_scale=ROUTE_SCALE,
                              softcaps=SOFTCAPS, weight_format=weight_format).to(device)
    w13, s13, a13, d13, w2, s2, a2, d2 = ckpt
    with torch.no_grad():
        experts.gate_weight.copy_(gate[0])
        experts.gate_bias.copy_(gate[1])
        for proj, (w, s, a, d) in (("gate_up", (w13, s13, a13, d13)), ("down", (w2, s2, a2, d2))):
            getattr(experts, f"{proj}_proj").copy_(w)
            getattr(experts, f"{proj}_scale").copy_(s)
            if a is not None:
                getattr(experts, f"{proj}_amax").copy_(a)
                getattr(experts, f"{proj}_denominator").copy_(d)
    experts.finalize()
    return experts, ckpt, gate


def _reference(x, weight_format, ckpt, gate, K, quantize_activations=True):
    ids, weights = route_reference(x, *gate, K, ROUTE_SCALE)
    return fused_experts_quantized_reference(x, weight_format, *ckpt, weights, ids, SOFTCAPS,
                                             quantize_activations=quantize_activations)


def _bitwise(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.view(torch.int16) == b.view(torch.int16)).float().mean().item()


# ---------------------------------------------------------------------------
# The reference quantizers against an independent per-block oracle
# ---------------------------------------------------------------------------

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _f32(v: float) -> float:
    return torch.tensor(v, dtype=torch.float32).item()


def _e2m1_nearest(v: float) -> tuple[int, float]:
    """Code and value of fp32 ``v`` rounded to E2M1, by distance (ties to the even code), saturating."""
    a = min(abs(v), 6.0)
    best = min(range(8), key=lambda c: (abs(_E2M1[c] - a), c % 2))
    sign = 8 if math.copysign(1.0, v) < 0 else 0
    return best | sign, -_E2M1[best] if sign else _E2M1[best]


def _nvfp4_row_oracle(row: list[float]) -> tuple[list[int], list[float], int]:
    """One row of the "fouroversix_mae" rule, one block at a time with Python scalars rounded to fp32: codes,
    block scales, and how many blocks took the 4-based scale."""
    amax = max(abs(v) for v in row)
    encoder = min(_f32(1536.0 / amax), 3.4028234663852886e38) if amax else 3.4028234663852886e38
    decoder = _f32(1.0 / encoder)
    outer = _f32(amax * _f32(1.0 / 1536.0))
    codes, scales, fours = [], [], 0
    for b in range(0, len(row), 16):
        block = row[b : b + 16]
        bmax = max(abs(v) for v in block)
        cands = []
        for top in (6.0, 4.0):
            s = min(_f32(bmax * _f32(encoder * _f32(1.0 / top))), 448.0)
            s = torch.tensor(s, dtype=torch.float32).to(torch.float8_e4m3fn).float().item()
            inv = min(_f32(1.0 / _f32(s * decoder)), 3.4028234663852886e38) if s * decoder else 3.4028234663852886e38
            q = [_e2m1_nearest(_f32(v * inv)) for v in block]
            errs = [abs(_f32(_f32(_f32(val * s) * outer) - v)) for (_, val), v in zip(q, block, strict=True)]
            while len(errs) > 1:
                errs = [_f32(errs[i] + errs[i + 1]) for i in range(0, len(errs), 2)]
            cands.append((errs[0], [c for c, _ in q], s))
        (e6, c6, s6), (e4, c4, s4) = cands
        c, s = (c4, s4) if e4 < e6 else (c6, s6)
        fours += e4 < e6
        codes += c
        scales.append(s)
    return codes, scales, fours


def test_nvfp4_reference_matches_a_per_block_oracle():
    g = torch.Generator().manual_seed(5)
    rows = torch.randn(6, 64, generator=g) * torch.tensor([1.0, 1e-3, 30.0, 1.0, 1.0, 1.0])[:, None]
    rows[3, :16] = 0.0  # an all-zero block
    rows[4, 7] = 500.0  # one block far above the rest: small blocks' scales go to E4M3's subnormals
    rows[5] = 0.0  # an all-zero row
    rows = rows.to(torch.bfloat16)
    packed, scales, amax = quantize_nvfp4_rows(rows)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(rows.shape).int()
    fours = 0
    for r in range(rows.shape[0]):
        want_codes, want_scales, n4 = _nvfp4_row_oracle(rows[r].float().tolist())
        assert codes[r].tolist() == want_codes, r
        assert scales[r].float().tolist() == want_scales, r
        fours += n4
    assert torch.equal(amax, rows.float().abs().amax(1))
    assert 0 < fours < 6 * 4 - 3  # both block scales take part: the rule is neither "always 6" nor "always 4"


def test_mxfp8_reference_scale_edges():
    rows = torch.zeros(5, 64)
    rows[0, :32] = 448.0  # amax 448 * 2^0: scale exactly 2^0
    rows[1, :32] = 448.0 * 1.01  # just above: the next power of two
    rows[2, 32:] = 3.0  # a zero block: exponent 0, values 0
    rows[3, 0] = float("nan")  # a NaN block: exponent 255
    rows[4, :32] = torch.linspace(-1e-37, 1e-37, 32)  # amax / 448 below 2^-127: exponent 0 (scale 2^-127)
    values, scales = quantize_mxfp8_rows(rows)
    assert scales[0, 0] == 127 and scales[1, 0] == 128
    assert scales[2, 0] == 0 and torch.all(values[2, :32].float() == 0) and scales[2, 1] == 127 - 7
    assert scales[3, 0] == 255
    assert scales[4, 0] == 0
    # dequantized: within half an E4M3 ulp of each value; E8M0 0xff is NaN (OCP MX 5.4.1), not +inf
    deq = dequant_mxfp8(values[None], scales[None])[0]
    torch.testing.assert_close(deq[0], rows[0])
    assert torch.isnan(deq[3, :32]).all()


# ---------------------------------------------------------------------------
# Layout, router, devices and the align op
# ---------------------------------------------------------------------------


def test_expert_layout():
    w = torch.arange(2 * 256 * 8, dtype=torch.int32).reshape(2, 256, 8)
    s = w.clone()
    lw, ls = expert_layout(w, s)
    assert lw.shape == w.shape and ls.shape == s.shape
    # row 4 * i + j of each block of 32 moves to 8 * j + i (FlashInfer's `shuffle_matrix_a`)
    for r in (0, 1, 9, 31, 37, 255):
        block, i, j = r // 32, (r % 32) // 4, r % 4
        assert torch.equal(lw[:, 32 * block + 8 * j + i], w[:, r])
    # scales: shuffled, then (r, c) at [r // 128, c // 4, r % 32, r % 128 // 32, c % 4] of 128 x 4 tiles
    shuffled = lw
    flat = ls.reshape(2, -1)
    for r, c in ((0, 0), (37, 5), (255, 7), (130, 2)):
        at = ((r // 128) * 2 + c // 4) * 512 + (r % 32) * 16 + (r % 128 // 32) * 4 + c % 4
        assert torch.equal(flat[:, at], shuffled[:, r, c])
    cw, cs = checkpoint_layout(lw, ls)
    assert torch.equal(cw, w) and torch.equal(cs, s)


def test_expert_shapes():
    check_expert_shapes("nvfp4", 2304, 1152)  # Inkling 2 Mini: 2048 + 256 and 1024 + 128
    check_expert_shapes("mxfp8", 256, 128)
    # 896 = 512 + 384 and 1408 = 1024 + 384 are not two pieces; the combine takes hidden sizes in blocks of 256
    for hidden, inter in ((208, 128), (256, 80), (256, 896), (1408, 128), (384, 128)):
        with pytest.raises(ValueError):
            check_expert_shapes("nvfp4", hidden, inter)


def test_route_reference():
    g = torch.Generator().manual_seed(3)
    E, H, K = 16, 64, 4
    x = torch.randn(5, H, generator=g).to(torch.bfloat16)
    w = torch.randn(E, H, generator=g).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.1
    ids, weights = route_reference(x, w, bias, K, 2.5)
    logits = x.float() @ w.float().T
    want_ids = torch.topk(torch.sigmoid(logits) + bias, K, dim=1).indices
    assert torch.equal(ids, want_ids)
    probs = torch.sigmoid(logits.gather(1, ids))
    torch.testing.assert_close(weights, probs / probs.sum(1, keepdim=True) * 2.5)
    # equal keys select the lower expert
    ids, _ = route_reference(x, torch.zeros_like(w), torch.zeros(E), K, 1.0)
    assert torch.equal(ids, torch.arange(K).expand(5, K))


def _nvidia(capability: tuple[int, int]) -> SimpleNamespace:
    return SimpleNamespace(is_rocm=lambda: False, cuda_capability=lambda device=None: capability)


def test_the_experts_run_on_blackwell_and_hopper_only(monkeypatch):
    """Refused before the checkpoint loads: ROCm (whose MI300X torch reports as 9.4), the CPU, other NVIDIA GPUs,
    Hopper without Humming, Blackwell without the FlashInfer cubins the GEMMs are in."""
    monkeypatch.setattr(experts_module, "current_platform", RocmPlatform())
    with pytest.raises(NotImplementedError, match="ROCm"):
        check_device("cuda")
    monkeypatch.setattr(experts_module, "current_platform", CudaPlatform())
    with pytest.raises(NotImplementedError, match="not on cpu"):
        check_device("cpu")
    monkeypatch.setattr(experts_module, "current_platform", _nvidia((8, 0)))
    with pytest.raises(NotImplementedError, match="sm_80"):
        check_device("cuda")
    monkeypatch.setattr(experts_module, "current_platform", _nvidia((9, 0)))
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"mstar-ai\[humming\]"):
        check_device("cuda")
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    _real_triton()
    from mstar.model.inkling2.ops.experts import trtllm_bmm

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(trtllm_bmm, "cubin_set", lambda: "wrong-set")
    monkeypatch.setattr(experts_module, "current_platform", _nvidia((10, 3)))
    with pytest.raises(RuntimeError, match="wrong-set"):
        check_device("cuda:0")
    monkeypatch.setattr(experts_module, "current_platform", _nvidia((10, 7)))
    check_device("cuda:1")


def test_expert_plan_tracks_the_tensor_device(monkeypatch, request):
    """The same shape on Blackwell and Rubin uses different runners, tables and config indices."""
    _real_triton()
    from mstar.model.inkling2.ops import experts as inkling2
    from mstar.model.inkling2.ops.experts import trtllm_bmm as bmm

    # Isolate the real caches from the GPU tests. Only the extension and its manifest are stubbed.
    for cached in (inkling2.cuda_capability, bmm.configs, bmm.expert_plan):
        cached.cache_clear()
        request.addfinalizer(cached.cache_clear)
    devices = {torch.device("cuda:0"): (10, 3), torch.device("cuda:1"): (10, 7)}
    queries = []

    def lookup(device):
        queries.append(device)
        return devices[device]

    def module(arch):
        index = 0 if arch == (10, 3) else 1

        def workspace(nvfp4, tile, config, *args):
            assert config == index
            return 0

        return SimpleNamespace(bmm_configs=lambda nvfp4, tile: [index, 1], bmm_workspace_size=workspace), None

    monkeypatch.setattr(inkling2, "current_platform", SimpleNamespace(cuda_capability=lookup))
    monkeypatch.setattr(bmm, "_module", module)
    names = [table[True, 8][0] for table in (bmm._KERNELS, bmm._KERNELS_SM107)]
    monkeypatch.setattr(bmm, "_config_names", lambda path: names)

    def plan(device):
        return bmm.expert_plan(inkling2.cuda_capability(device), 1, 8, 128, True, ((1024, 2304), (2304, 512)))

    blackwell, rubin = devices
    first = plan(blackwell)
    assert first.kernels == (0, 0)
    assert plan(rubin).kernels == (1, 1)
    assert plan(blackwell) is first
    assert queries == [blackwell, rubin]
    with pytest.raises(ValueError, match="indexed"):
        inkling2.cuda_capability(torch.device("cuda"))


def test_precision_preserves_quantized_tensors_and_validates_dtypes():
    def make(fmt):
        return Inkling2Experts(num_experts=4, hidden_size=256, intermediate_size=128, top_k=2, route_scale=1.0,
                               softcaps=SOFTCAPS, weight_format=fmt)

    class _Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = nn.Linear(64, 64, bias=False)
            self.nvfp4 = make("nvfp4")
            self.mxfp8 = make("mxfp8")

    policy = NodePrecision(torch.bfloat16, fp32_modules=("*gate_bias", "*_amax", "*_denominator", "*ones"))
    with torch.device("meta"):
        meta_mod = _Wrapper()
    mod = materialize(meta_mod, policy, "cpu")
    apply_precision(mod, policy)
    apply_loaded_precision(mod, policy)

    assert mod.dense.weight.dtype is torch.bfloat16
    assert mod.nvfp4.gate_up_proj.dtype is torch.uint8
    assert mod.nvfp4.gate_up_scale.dtype is torch.float8_e4m3fn
    assert mod.nvfp4.gate_up_amax.dtype is torch.float32 and mod.nvfp4.down_denominator.dtype is torch.float32
    assert mod.nvfp4.gate_weight.dtype is torch.bfloat16 and mod.nvfp4.gate_bias.dtype is torch.float32
    assert mod.nvfp4.ones.dtype is torch.float32 and mod.nvfp4.expert_bounds.dtype is torch.int32
    assert mod.mxfp8.gate_up_proj.dtype is torch.float8_e4m3fn and mod.mxfp8.down_scale.dtype is torch.uint8
    assert not hasattr(mod.mxfp8, "gate_up_amax")

    mod.nvfp4.gate_up_amax.data = mod.nvfp4.gate_up_amax.data.to(torch.bfloat16)
    with pytest.raises(ValueError, match="gate_up_amax"):
        apply_loaded_precision(mod, policy)


@pytest.mark.parametrize(("experts", "slots"), [(16, 64), (128, 512), (128, 8192)])
def test_align_skips_ids_outside_the_experts(experts, slots):
    """Ids outside ``[0, E)``, the EP sentinel ``E`` and the -1 of a padding token (`moe_sm90.select_experts`), take
    no slot: in the torch fallback, and in the CUDA op's small-batch, one-block and two-kernel paths."""
    _real_triton()
    from mstar.utils.fused_moe.align import moe_align_block_size

    block = 16
    ids = torch.randint(-1, experts + 1, (slots // 8, 8), dtype=torch.int32,
                        generator=torch.Generator().manual_seed(slots))
    valid = ((ids >= 0) & (ids < experts)).flatten()
    counts = torch.bincount(ids.flatten()[valid].long(), minlength=experts)
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        sorted_ids, expert_ids, total = (t.cpu() for t in moe_align_block_size(ids.to(device), block, experts))
        assert total.item() == int(((counts + block - 1) // block * block).sum()), device
        placed = sorted_ids[: total.item()]
        real = placed < ids.numel()
        assert sorted(placed[real].tolist()) == torch.nonzero(valid).flatten().tolist(), device
        # each placed slot sits in a block of its own expert
        blocks = torch.arange(total.item())[real] // block
        assert torch.equal(expert_ids[blocks], ids.flatten()[placed[real].long()]), device


# ---------------------------------------------------------------------------
# The ported vLLM expert path
# ---------------------------------------------------------------------------

# Inkling 2 Mini's shapes: the TRT-LLM-gen kernels vLLM picks are for these
E_, H_, I_, K_ = 128, 2304, 1152, 8


@pytest.fixture(scope="module", params=["nvfp4", "mxfp8"])
def mini(request):
    if ARCH not in (9, 10):
        pytest.skip("needs a Blackwell (sm_100 family) or Hopper GPU")
    experts, ckpt, gate = _module(request.param, E_, H_, I_, K_, device="cuda", seed=40)
    return request.param, experts, ckpt, gate


def test_gpu_finalized_experts_pass_the_loaded_precision_check(mini):
    """`finalize` puts the GEMMs' tensors in place (on Hopper Humming's int32 weights) before the engine checks every
    tensor's dtype (`apply_loaded_precision`)."""
    fmt, experts, _, _ = mini
    fp32 = ("*gate_bias", "*ones") + (("*_amax", "*_denominator") if fmt == "nvfp4" else ())
    apply_loaded_precision(experts, NodePrecision(torch.bfloat16, fp32_modules=fp32))
    if ARCH == 9:
        assert experts.gate_up_proj.dtype == torch.int32


@pytest.mark.parametrize("T", [1, 8, 257, 2048])
def test_gpu_experts_match_the_reference(mini, T):
    """Within quantization noise of the reference (on Hopper, of the reference on bf16 activations): the kernels sum
    in their own orders and the SwiGLU uses the hardware's approximations, which move a bf16 rounding now and then,
    and a moved rounding can move a code."""
    weight_format, experts, ckpt, gate = mini
    x = (torch.randn(T, H_, generator=torch.Generator().manual_seed(T)) * 2).to(torch.bfloat16).cuda()
    got = experts(x)
    want = _reference(x, weight_format, ckpt, gate, K_, quantize_activations=ARCH == 10)
    per_token = (got.float() - want.float()).norm(dim=1) / want.float().norm(dim=1)
    # a token whose top-k boundary is a near-tie may route differently (logits summed in another order)
    close = (per_token < 2e-2).float().mean().item()
    assert close >= (1.0 if T <= 64 else 0.98), (close, per_token.max().item())
    assert _bitwise(got, want) > 0.8, _bitwise(got, want)


# sha256 of the raw bf16 bytes (`.view(torch.uint8).cpu().numpy().tobytes()`) of vLLM 01aeb8a's expert ops (route, bmm,
# swiglu_quantize, combine, as Inkling2MoE runs them on one rank; PyTorch 2.14.1, Triton 3.8, FlashInfer 0.7.6.post1 on
# SM100/SM103) on the `mini` fixture's deterministic random weights (seed 40, E=128, H=2304, I=1152, top_k=8) and
# `test_gpu_experts_are_vllms_bits`' tokens (`(torch.randn(2048, H_, seed=2048) * 2).to(torch.bfloat16)`). To refresh
# after a FlashInfer, PyTorch, or Triton bump, re-run the same fixture weights and tokens through vLLM's Inkling2MoE
# ops and record `hashlib.sha256(out.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()`.
VLLM_SHA256 = {
    "nvfp4": "550285741f2542d54f3404cc23d004f0da62e30eaf997ad11bfdcce1317d7dd6",
    "mxfp8": "e092f88bbdc4bcb02523f7d7f7ca8e2b99a5dec6656fff001bce4213fe548088",
}


@sm100
def test_gpu_experts_are_vllms_bits(mini):
    weight_format, experts, _, _ = mini
    x = (torch.randn(2048, H_, generator=torch.Generator().manual_seed(2048)) * 2).to(torch.bfloat16).cuda()
    out = experts(x).view(torch.uint8).cpu().numpy().tobytes()
    assert hashlib.sha256(out).hexdigest() == VLLM_SHA256[weight_format]


@sm100
@pytest.mark.parametrize("T", [8, 9, 17, 129, 385, 769, 2048, 4097])
def test_gpu_a_token_computes_the_same_alone_and_in_any_batch(mini, T):
    """The same bits in every token tile (`trtllm_bmm._TILES`: 8 rows from 1 token, 16 from 9, ... 256 from 4097),
    in the fused routing of up to 16 tokens and the one after it, and in NVFP4's scatter from 2048 tokens. Each row's
    2304 columns are quantized as a 2048-column head and a 256-column tail, whose reduction Triton 3.7 miscompiled in
    one- and two-warp programs (fixed in Triton 3.8 / torch 2.14)."""
    _, experts, _, _ = mini
    g = torch.Generator().manual_seed(8)
    probe = (torch.randn(1, H_, generator=g) * 2).to(torch.bfloat16).cuda()
    x = (torch.randn(T, H_, generator=g) * 2).to(torch.bfloat16).cuda()
    x[T // 2] = probe[0]
    assert torch.equal(experts(x)[T // 2], experts(probe)[0])


@pytest.mark.parametrize("T", [16, 384])
def test_gpu_padding_tokens_skip_the_experts(mini, T):
    """A captured step's padding rows (a DSpark verify row is 8 tokens) route to no expert and come out zero; the
    real tokens' outputs are the same bits as without the mask."""
    _, experts, _, _ = mini
    x = (torch.randn(T, H_, generator=torch.Generator().manual_seed(T)) * 2).to(torch.bfloat16).cuda()
    padding = torch.zeros(T, dtype=torch.bool, device="cuda")
    padding[T - 8 :] = True
    out = experts(x, padding)
    assert not out[T - 8 :].any()
    assert torch.equal(out[: T - 8], experts(x)[: T - 8])


def test_gpu_experts_under_compile_and_cuda_graphs(mini):
    _, experts, _, _ = mini
    compiled = torch.compile(experts, fullgraph=True, dynamic=True)
    for T in (8, 24):
        x = torch.randn(T, H_, dtype=torch.bfloat16, device="cuda")
        pad = torch.zeros(T, dtype=torch.bool, device="cuda")
        eager = experts(x, pad)
        assert torch.equal(compiled(x, pad), eager)
        static, static_pad = x.clone(), pad.clone()
        for _ in range(2):
            compiled(static, static_pad)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = compiled(static, static_pad)
        # a replay reads its step's tokens and padding
        x2 = torch.randn(T, H_, dtype=torch.bfloat16, device="cuda")
        static.copy_(x2)
        static_pad[T // 2 :] = True
        graph.replay()
        assert torch.equal(out, experts(x2, static_pad.clone())), T
    assert experts(torch.empty(0, H_, dtype=torch.bfloat16, device="cuda")).shape == (0, H_)
    assert experts(x2.t().contiguous().t()).is_contiguous()  # as the fake promises
    if ARCH == 10:
        # the routing kernels leave their counters zeroed for the next call
        assert not experts.counters.any() and not experts.counts.any()
