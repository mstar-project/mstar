"""Tests for mstar.model.components.varlen_attention and BAGEL's eager ViT dispatch.
GPU parity is covered in test_flashinfer_varlen_attention.py (CUDA) and test/rocm/test_varlen_attention.py (AMD)."""

import sys
import types

import pytest
import torch

from mstar.engine.resources.attn.ragged import aiter as aiter_ragged
from mstar.engine.resources.attn.ragged import flashinfer as fi_ragged
from mstar.model.components import varlen_attention as va
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform


@pytest.fixture(autouse=True)
def _drop_flashinfer_slots():
    yield
    # wrappers built over a fake flashinfer module
    fi_ragged._eager_slots.cache_clear()
    fi_ragged._eager_workspace.cache_clear()


def _aiter_probe(monkeypatch, reason: str | None) -> None:
    """Answer AITER's probe, so a fake ``aiter`` module never reaches the real
    probe's process-wide cache."""
    monkeypatch.setattr(aiter_ragged, "aiter_varlen_unavailable_reason", lambda: reason)


@pytest.mark.parametrize(("platform", "kernel"), [
    (RocmPlatform, va._aiter_varlen_attention),
    (CudaPlatform, fi_ragged.flashinfer_varlen_attention),
    (CpuPlatform, None),
])
@pytest.mark.parametrize("state", ["ok", "missing", "broken_import"])
def test_varlen_kernel_requires_platform_and_import(monkeypatch, platform, kernel, state):
    monkeypatch.setattr("mstar.platforms.resolve_platform", platform)
    _aiter_probe(monkeypatch, None if state == "ok" else f"ImportError: {state}")
    module = types.ModuleType("flashinfer")
    if state == "ok":
        module.BatchPrefillWithRaggedKVCacheWrapper = object
    monkeypatch.setitem(sys.modules, "flashinfer", None if state == "missing" else module)
    assert va.varlen_attention_kernel() is (kernel if state == "ok" else None)


@pytest.mark.parametrize("kernel", [va._aiter_varlen_attention, fi_ragged.flashinfer_varlen_attention])
def test_fake_kernel_shapes(kernel):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty(10, 4, 72, device="cuda")
        v = torch.empty(12, 2, 72, device="cuda")
        cu = torch.empty(3, dtype=torch.int32, device="cuda" if kernel is va._aiter_varlen_attention else "cpu")
        out = kernel(q, v, v, cu, cu, 6, 7, False, None)
    assert out.shape == (10, 4, 72) and out.device == q.device


def test_varlen_op_returns_contiguous_output(monkeypatch):
    """mstar::aiter_varlen_attention returns a contiguous tensor matching its fake."""
    def noncontiguous_aiter(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
        return (q.transpose(0, 1).contiguous().transpose(0, 1), None)

    fake_aiter = types.ModuleType("aiter")
    fake_aiter.flash_attn_varlen_func = noncontiguous_aiter
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)

    q = torch.randn(6, 4, 72)
    cu = torch.tensor([0, 2, 6], dtype=torch.int32)
    out = va._aiter_varlen_attention(q, q, q, cu, cu, 4, 4, False, None)
    assert out.is_contiguous() and out.shape == q.shape


class _CudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture
def plan_events(monkeypatch):
    calls = []
    stream = object()

    class Event:
        def record(self, current):
            assert current is stream
            calls.append(("record", self))

        def synchronize(self):
            calls.append(("wait", self))

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    return calls


def test_flashinfer_replans_only_after_its_schedule_copy(monkeypatch, plan_events):
    class FlashInfer:
        def __init__(self, *args, **kwargs):
            pass

        def plan(self, cu_q, *args, **kwargs):
            self.split = cu_q[1].item()
            plan_events.append(("plan", self))

        def run(self, q, k, v):
            return torch.full_like(q, self.split)

    fake_fi = types.SimpleNamespace(BatchPrefillWithRaggedKVCacheWrapper=FlashInfer)
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    q = torch.zeros(5, 2, 64, dtype=torch.bfloat16)

    def run(split):
        cu = torch.tensor([0, split, 5], dtype=torch.int32)
        longest = max(split, 5 - split)
        out = fi_ragged.flashinfer_varlen_attention(q, q, q, cu, cu, longest, longest)
        assert torch.all(out == split)

    for split in (2, 3, 2, 3):
        run(split)
    assert [action for action, _ in plan_events] == ["plan", "record", "plan", "record"]
    first, copied_first, second, copied_second = (obj for _, obj in plan_events)
    assert first is not second and copied_first is not copied_second

    run(2)  # A hit on the older plan must not change which wrapper is replanned.
    run(1)
    run(4)
    assert plan_events[4:] == [
        ("wait", copied_first), ("plan", first), ("record", copied_first),
        ("wait", copied_second), ("plan", second), ("record", copied_second),
    ]


@pytest.fixture
def vit_flashinfer(monkeypatch, plan_events):
    from mstar.model.bagel.components import vit_encoder

    monkeypatch.setattr("mstar.platforms.resolve_platform", CudaPlatform)
    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", False)
    calls = types.SimpleNamespace(plans=[], runs=[])

    class FlashInfer:
        def __init__(self, workspace, layout, backend):
            assert backend == "auto"

        def plan(self, cu_q, cu_k, hq, hk, dim, **kwargs):
            self.layout = cu_q.tolist()
            calls.plans.append((self.layout, cu_k.tolist(), hq, hk, dim, kwargs["sm_scale"]))

        def run(self, q, k, v):
            calls.runs.append(self.layout)
            return q + 1

    fake_fi = types.SimpleNamespace(BatchPrefillWithRaggedKVCacheWrapper=FlashInfer)
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    return calls


def test_bagel_vit_attend_cuda(monkeypatch, vit_flashinfer):
    from mstar.model.bagel.components import vit_encoder
    from mstar.model.bagel.config import BagelViTConfig

    cfg = BagelViTConfig(hidden_size=288, num_attention_heads=4, num_hidden_layers=1)
    attn = vit_encoder.BagelViTAttention(cfg, layer=0)
    q = torch.randn(5, 4, 72, dtype=torch.bfloat16).as_subclass(_CudaTensor)
    # Shape is available, but a readback of the device offsets raises.
    device_cu = torch.empty(3, dtype=torch.int32, device="meta")
    host_cu = torch.tensor([0, 2, 5], dtype=torch.int32)

    def flash(q, k, v, **kwargs):
        assert kwargs["cu_seqlens_q"] is kwargs["cu_seqlens_k"] is device_cu
        return q

    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", True)
    monkeypatch.setattr(vit_encoder, "flash_attn_varlen_func", flash)
    assert attn.attend(q, q, q, device_cu, 3, cu_seqlens_cpu=host_cu) is q

    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", False)
    single = attn.attend(q, q, q, device_cu[:2], 5)
    assert torch.equal(single, vit_encoder._sdpa_varlen(q, q, q, device_cu[:2], False, None))
    assert not vit_flashinfer.plans

    for _ in range(2):
        out = attn.attend(q, q, q, device_cu, 3, scale=0.125, cu_seqlens_cpu=host_cu)
        assert torch.equal(out, q + 1)
    assert vit_flashinfer.plans == [([0, 2, 5], [0, 2, 5], 4, 4, 128, 0.125)]

    va._varlen_attention.reset()
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    expected = vit_encoder._sdpa_varlen(q, q, q, host_cu, False, None)
    assert torch.equal(attn.attend(q, q, q, host_cu, 3), expected)


@torch.inference_mode()
def test_bagel_vit_batched_host_layout(vit_flashinfer):
    from mstar.model.bagel.components.vit_encoder import BagelVisionModel
    from mstar.model.bagel.config import BagelViTConfig
    from mstar.model.bagel.submodules import ViTEncoderSubmodule
    from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs

    # BAGEL drops the last SigLIP layer, leaving two here.
    cfg = BagelViTConfig(
        hidden_size=64, num_attention_heads=1, intermediate_size=64, num_hidden_layers=3, patch_size=2, image_size=8,
    )
    vit = BagelVisionModel(cfg).bfloat16()
    vit.vision_model.embeddings.convert_conv2d_to_linear(cfg)
    sub = ViTEncoderSubmodule(vit, torch.nn.Identity(), torch.nn.Embedding(16, 64), 2, 4)
    engine = ModelInputsFromEngine(request_ids=["a", "b"], per_request_info={})

    def image(n):
        return NodeInputs(
            tensor_inputs={"packed_pixel_values": torch.randn(n, 12), "packed_position_ids": torch.arange(n)},
            kwargs={"_num_tokens_per_image_cpu": [n]},
        )

    for split in (2, 3, 2):
        batch = sub.preprocess("prefill_vit", engine, [image(split), image(5 - split)])
        batch["cu_seqlens"] = torch.empty(3, dtype=torch.int32, device="meta")
        batch["packed_pixel_values"] = batch["packed_pixel_values"].as_subclass(_CudaTensor)
        sub.forward_batched("prefill_vit", engine, **batch)

    first, second = [0, 2, 5], [0, 3, 5]
    assert vit_flashinfer.runs == [first, first, second, second, first, first]
    assert [plan[0] for plan in vit_flashinfer.plans] == [first, second]


@pytest.mark.parametrize("platform", [CudaPlatform, RocmPlatform])
@pytest.mark.parametrize("flash_attn", [False, True])
@pytest.mark.parametrize(("dtype", "head_dim", "step"), [
    (torch.float32, 72, 1),
    (torch.bfloat16, 264, 1),  # above the kernels' 256
    (torch.bfloat16, 72, 2),  # non-unit last stride
], ids=["fp32", "head_dim", "stride"])
def test_bagel_vit_unsupported_kernel_inputs_use_sdpa(monkeypatch, platform, flash_attn, dtype, head_dim, step):
    from mstar.model.bagel.components import vit_encoder
    from mstar.model.bagel.config import BagelViTConfig

    def unsupported(*args, **kwargs):
        pytest.fail("the input reached a kernel that does not take it")

    monkeypatch.setattr("mstar.platforms.resolve_platform", platform)
    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", flash_attn)
    monkeypatch.setattr(vit_encoder, "flash_attn_varlen_func", unsupported)
    monkeypatch.setattr(vit_encoder, "varlen_attention_kernel", lambda: unsupported)
    cfg = BagelViTConfig(hidden_size=288, num_attention_heads=4, num_hidden_layers=1)
    attn = vit_encoder.BagelViTAttention(cfg, layer=0)
    q = torch.randn(5, 4, head_dim * step, dtype=dtype)[..., ::step].as_subclass(_CudaTensor)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    out = attn.attend(q, q, q, cu, 3)
    assert out.dtype == dtype
    assert torch.equal(out, vit_encoder._sdpa_varlen(q, q, q, cu, False, None))


def test_bagel_vit_attend_dispatches_to_varlen_op_or_sdpa(monkeypatch):
    """Without flash_attn, BagelViTAttention.attend runs the platform kernel on GPU
    tensors when available (ROCm + working AITER) and falls back to _sdpa_varlen
    otherwise."""
    from mstar.model.bagel.components import vit_encoder
    from mstar.model.bagel.config import BagelViTConfig

    cfg = BagelViTConfig(hidden_size=288, num_attention_heads=4, num_hidden_layers=1)
    attn = vit_encoder.BagelViTAttention(cfg, layer=0)
    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", False)

    q_cpu = torch.randn(5, 4, 72, dtype=torch.bfloat16)
    k_cpu = torch.randn_like(q_cpu)
    v_cpu = torch.randn_like(q_cpu)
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
    monkeypatch.setattr("mstar.platforms.resolve_platform", RocmPlatform)
    _aiter_probe(monkeypatch, None)

    out = attn.attend(q, k, v, cu, max_seqlen=3, causal=False, scale=0.125)
    assert torch.equal(out, sentinel)
    assert recorded == [(torch.int32, 3, 3, False, 0.125)]

    # Unavailable (broken AITER on ROCm): falls back cleanly to _sdpa_varlen
    va._varlen_attention.reset()
    _aiter_probe(monkeypatch, "ImportError: cannot import name 'flash_attn_varlen_func'")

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

    q_cpu = torch.randn(5, 4, 72, dtype=torch.bfloat16)
    k_cpu = torch.randn_like(q_cpu)
    v_cpu = torch.randn_like(q_cpu)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)

    kernel_calls = []
    sentinel = torch.full_like(q_cpu, 7.0)

    def fake_aiter_fn(q_, k_, v_, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
        kernel_calls.append(q_.is_cuda)
        return sentinel

    fake_aiter = types.ModuleType("aiter")
    fake_aiter.flash_attn_varlen_func = fake_aiter_fn
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr("mstar.platforms.resolve_platform", RocmPlatform)
    _aiter_probe(monkeypatch, None)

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

    # Even a single image uses AITER on ROCm.
    q_gpu = q_cpu.as_subclass(_CudaTensor)
    k_gpu = k_cpu.as_subclass(_CudaTensor)
    v_gpu = v_cpu.as_subclass(_CudaTensor)
    gpu_out = attn.attend(q_gpu, k_gpu, v_gpu, cu[[0, -1]], max_seqlen=5, causal=False, scale=0.125)
    assert torch.equal(gpu_out, sentinel)
    assert kernel_calls == [True]
    assert sdpa_calls == [False]


LENGTHS = [1, 7, 30, 12]  # unequal, with a one-token image


def _packed(dtype, lengths=LENGTHS, heads=4, head_dim=72):
    torch.manual_seed(0)
    return [torch.randn(sum(lengths), heads, head_dim, dtype=dtype) for _ in range(3)]


def _host_cu(lengths):
    return torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)


def _meta_cu(lengths):
    """Device offsets whose shape is known but whose values can't be read back."""
    return torch.empty(len(lengths) + 1, dtype=torch.int32, device="meta")


def _per_image_reference(q, k, v, lengths, scale):
    outs = []
    for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True):
        qi, ki, vi = (t.double().transpose(0, 1) for t in (qi, ki, vi))
        s = qi.shape[-1] ** -0.5 if scale is None else scale
        weights = torch.softmax(qi @ ki.transpose(1, 2) * s, dim=-1)
        outs.append((weights @ vi).transpose(0, 1))
    return torch.cat(outs).to(q.dtype)


@pytest.fixture
def sdpa_calls(monkeypatch):
    """Query length and mask shape of each SDPA call in BAGEL's ViT."""
    from mstar.model.bagel.components import vit_encoder

    calls = []
    real = vit_encoder.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kwargs):
        calls.append((q.shape[-2], None if attn_mask is None else tuple(attn_mask.shape)))
        return real(q, k, v, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(vit_encoder, "scaled_dot_product_attention", spy)
    return calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [None, 0.2])
def test_sdpa_varlen_splits_unequal_images_by_host_layout(sdpa_calls, dtype, scale):
    from mstar.model.bagel.components.vit_encoder import _sdpa_varlen

    q, k, v = _packed(dtype)
    host_cu = _host_cu(LENGTHS)
    out = _sdpa_varlen(q, k, v, _meta_cu(LENGTHS), False, scale, cu_seqlens_cpu=host_cu)
    assert sdpa_calls == [(n, None) for n in LENGTHS]
    assert out.dtype == dtype and out.is_contiguous()
    tol = {} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    torch.testing.assert_close(out, _per_image_reference(q, k, v, LENGTHS, scale), **tol)
    # the block-diagonal mask it replaces
    torch.testing.assert_close(out, _sdpa_varlen(q, k, v, host_cu, False, scale), **tol)


def test_sdpa_varlen_keeps_images_apart():
    from mstar.model.bagel.components.vit_encoder import _sdpa_varlen

    q, k, v = _packed(torch.float32)
    host_cu = _host_cu(LENGTHS)
    before = _sdpa_varlen(q, k, v, host_cu, False, None, cu_seqlens_cpu=host_cu)
    lo, hi = sum(LENGTHS[:2]), sum(LENGTHS[:3])
    for t in (q, k, v):
        t[lo:hi] = torch.randn_like(t[lo:hi])
    after = _sdpa_varlen(q, k, v, host_cu, False, None, cu_seqlens_cpu=host_cu)
    assert torch.equal(before[:lo], after[:lo]) and torch.equal(before[hi:], after[hi:])
    assert not torch.allclose(before[lo:hi], after[lo:hi])


@pytest.mark.parametrize("platform", [CudaPlatform, RocmPlatform])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bagel_vit_fallback_splits_packed_gpu_images(monkeypatch, sdpa_calls, platform, dtype):
    """Without a varlen kernel, or for fp32, packed GPU images run SDPA per
    image from the host layout and never read the device offsets."""
    from mstar.model.bagel.components import vit_encoder
    from mstar.model.bagel.config import BagelViTConfig

    monkeypatch.setattr("mstar.platforms.resolve_platform", platform)
    monkeypatch.setattr(vit_encoder, "_FLASH_ATTN_AVAILABLE", False)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    _aiter_probe(monkeypatch, "ImportError: No module named 'aiter'")
    cfg = BagelViTConfig(hidden_size=288, num_attention_heads=4, num_hidden_layers=1)
    attn = vit_encoder.BagelViTAttention(cfg, layer=0)
    q, k, v = (t.as_subclass(_CudaTensor) for t in _packed(dtype))
    host_cu = _host_cu(LENGTHS)
    out = attn.attend(q, k, v, _meta_cu(LENGTHS), max(LENGTHS), scale=0.2, cu_seqlens_cpu=host_cu)
    assert sdpa_calls == [(n, None) for n in LENGTHS]
    assert torch.equal(out, vit_encoder._sdpa_varlen(q, k, v, host_cu, False, 0.2, cu_seqlens_cpu=host_cu))


@torch.inference_mode()
def test_bagel_vit_batched_unequal_images_match_each_alone(sdpa_calls):
    from mstar.model.bagel.components.vit_encoder import BagelVisionModel
    from mstar.model.bagel.config import BagelViTConfig
    from mstar.model.bagel.submodules import ViTEncoderSubmodule
    from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs

    torch.manual_seed(0)
    # BAGEL drops the last SigLIP layer, leaving two here.
    cfg = BagelViTConfig(
        hidden_size=64, num_attention_heads=2, intermediate_size=64, num_hidden_layers=3, patch_size=2, image_size=8,
    )
    vit = BagelVisionModel(cfg)
    vit.vision_model.embeddings.convert_conv2d_to_linear(cfg)
    sub = ViTEncoderSubmodule(vit, torch.nn.Identity(), torch.nn.Embedding(16, 64), 2, 4)
    rids, lengths = ["a", "b", "c"], [3, 16, 7]
    images = [(torch.randn(n, 12), torch.randperm(16)[:n]) for n in lengths]
    engine = ModelInputsFromEngine(request_ids=rids, per_request_info={})
    batch = sub.preprocess("prefill_vit", engine, [
        NodeInputs(
            tensor_inputs={"packed_pixel_values": pixels, "packed_position_ids": positions},
            kwargs={"_num_tokens_per_image_cpu": [len(positions)]},
        )
        for pixels, positions in images
    ])
    batched = sub.forward_batched("prefill_vit", engine, **batch)
    assert sdpa_calls == [(n, None) for n in lengths] * 2

    for rid, (pixels, positions) in zip(rids, images, strict=True):
        n = len(positions)
        alone = sub.forward(
            "prefill_vit", ModelInputsFromEngine(request_ids=[rid], per_request_info={}),
            packed_pixel_values=pixels, packed_position_ids=positions,
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32), max_seqlen=n,
        )
        torch.testing.assert_close(batched[rid]["img_emb"][0], alone["img_emb"][0])
