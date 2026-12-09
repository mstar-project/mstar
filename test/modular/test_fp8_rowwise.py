"""``linear_dtype: fp8_rowwise``: the platform's e4m3 format, per-row quantisation, the GEMM op's
reference, the format on ``QuantLinear``, and the shipped FLUX.2 klein config keep-lists."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from mstar import platforms
from mstar.kernels import fp8_gemm
from mstar.kernels.fp8_gemm import FP8_ROWWISE_MM, quantize_rows
from mstar.model.components.block_scaled import Mxfp8Format, Nvfp4Format
from mstar.model.components.fp8_rowwise import Fp8RowwiseFormat
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.quant_linear import (
    LINEAR_DTYPES,
    QuantLinear,
    check_linear_dtype,
    check_linear_keep,
    linear_format,
    select_linears,
)
from mstar.platforms import CpuPlatform, CudaPlatform, RocmPlatform

FP8_DTYPES = (torch.float8_e4m3fnuz, torch.float8_e4m3fn)
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


class _Rocm(RocmPlatform):
    def __init__(self, arch: str):
        self._arch = arch

    def arch(self, device=None) -> str:
        return self._arch


class _Cuda(CudaPlatform):
    def __init__(self, capability: tuple[int, int]):
        self._capability = capability

    def cuda_capability(self, device=None) -> tuple[int, int]:
        return self._capability


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm())


@pytest.fixture
def on_gfx942(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", lambda: _Rocm("gfx942"))


def test_the_fp8_format_and_rowwise_gemm_come_from_the_architecture():
    assert _Rocm("gfx942").fp8_dtype() == torch.float8_e4m3fnuz
    assert _Rocm("gfx942").has_rowwise_fp8_gemm() is True
    assert _Rocm("gfx950").fp8_dtype() == torch.float8_e4m3fn
    assert _Rocm("gfx950").has_rowwise_fp8_gemm() is True
    assert _Rocm("gfx90a").fp8_dtype() is None
    assert _Rocm("gfx90a").has_rowwise_fp8_gemm() is False
    assert _Cuda((9, 0)).fp8_dtype() == torch.float8_e4m3fn
    assert _Cuda((9, 0)).has_rowwise_fp8_gemm() is True
    assert _Cuda((8, 9)).fp8_dtype() == torch.float8_e4m3fn
    assert _Cuda((8, 9)).has_rowwise_fp8_gemm() is False
    assert _Cuda((8, 0)).fp8_dtype() is None
    assert _Cuda((8, 0)).has_rowwise_fp8_gemm() is False
    assert CpuPlatform().fp8_dtype() is None
    assert CpuPlatform().has_rowwise_fp8_gemm() is False
    # non-cuda devices never have an fp8 dtype or rowwise GEMM on real GPU platforms
    for dev in (torch.device("cpu"), torch.device("meta")):
        assert RocmPlatform().fp8_dtype(dev) is None
        assert RocmPlatform().has_rowwise_fp8_gemm(dev) is False
        assert CudaPlatform().fp8_dtype(dev) is None
        assert CudaPlatform().has_rowwise_fp8_gemm(dev) is False


def test_unavailable_reason_guards_non_cuda_devices_without_calling_arch(monkeypatch):
    class _ExplodingArchRocm(RocmPlatform):
        def arch(self, device=None) -> str | None:
            raise AssertionError("arch(device) must not be called for non-cuda devices")

    monkeypatch.setattr(platforms, "resolve_platform", _ExplodingArchRocm)
    for dev in (torch.device("cpu"), torch.device("meta")):
        reason = fp8_gemm.unavailable_reason(dev)
        assert reason is not None and "GPU device" in reason


def test_the_gemm_checks_platform_and_caches_per_device(monkeypatch):
    cuda0 = torch.device("cuda:0")
    fp8_gemm.clear_capability_cache()
    try:
        monkeypatch.setattr(platforms, "resolve_platform", lambda: _Cuda((8, 9)))
        with pytest.raises(RuntimeError, match="sm_90 or newer"):
            fp8_gemm._scaled_mm(cuda0)

        monkeypatch.setattr(platforms, "resolve_platform", lambda: _Rocm("gfx90a"))
        with pytest.raises(RuntimeError, match="no rowwise fp8 GEMM"):
            fp8_gemm._scaled_mm(cuda0)

        # once checked on a device index, repeated calls reuse the module-level cache without
        # re-querying or mutating the Platform object
        calls = 0

        class _CountingHopper(_Cuda):
            def has_rowwise_fp8_gemm(self, device=None) -> bool:
                nonlocal calls
                calls += 1
                return super().has_rowwise_fp8_gemm(device)

        platform = _CountingHopper((9, 0))
        before_dict = set(platform.__dict__)
        monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)
        fn1 = fp8_gemm._scaled_mm(cuda0)
        fn2 = fp8_gemm._scaled_mm(cuda0)
        assert fn1 is fn2 is fp8_gemm._run_scaled_mm
        assert calls == 1
        assert set(platform.__dict__) == before_dict

        # non-cuda devices never hit the cuda device cache
        with pytest.raises(RuntimeError, match="GPU device"):
            fp8_gemm._scaled_mm(torch.device("cpu"))

        # clearing the module cache forces a fresh capability check
        fp8_gemm.clear_capability_cache()
        assert fp8_gemm._scaled_mm(cuda0) is fp8_gemm._run_scaled_mm
        assert calls == 2
    finally:
        fp8_gemm.clear_capability_cache()


@pytest.mark.parametrize("fp8", FP8_DTYPES, ids=str)
def test_quantize_rows_maps_each_rows_largest_value_to_the_format_max(fp8):
    torch.manual_seed(0)
    t = torch.randn(64, 256) * torch.logspace(-3, 3, 64)[:, None]
    t[5] = 0
    q, scale = quantize_rows(t, fp8)
    assert q.dtype == fp8 and scale.dtype == torch.float32 and scale.shape == (64, 1)
    peak = q.float().abs().amax(dim=-1)
    assert torch.all(peak[torch.arange(64) != 5] == torch.finfo(fp8).max)
    assert torch.all(q[5].float() == 0) and torch.isfinite(scale).all()
    # e4m3 keeps 3 mantissa bits: rounding moves a normal value by at most 2^-4 of itself
    back = q.float() * scale
    normal = t.abs() >= scale * torch.finfo(fp8).smallest_normal
    assert torch.all(((back - t).abs() <= t.abs() * 2 ** -4)[normal])


def test_the_ops_reference_is_the_dequantised_product():
    torch.manual_seed(0)
    xq, x_scale = quantize_rows(torch.randn(48, 64), torch.float8_e4m3fnuz)
    wq, w_scale = quantize_rows(torch.randn(32, 64), torch.float8_e4m3fnuz)
    out = FP8_ROWWISE_MM(xq, x_scale, wq, w_scale.T.contiguous(), torch.bfloat16)
    expected = (xq.float() * x_scale) @ (wq.float() * w_scale).T
    assert out.dtype == torch.bfloat16 and out.shape == (48, 32)
    torch.testing.assert_close(out, expected.to(torch.bfloat16), rtol=0, atol=0)


def test_fp8_rowwise_is_a_registered_linear_format():
    assert "fp8_rowwise" in LINEAR_DTYPES and check_linear_dtype("fp8_rowwise") == "fp8_rowwise"
    assert "fp8" not in LINEAR_DTYPES
    fmt = linear_format("fp8_rowwise")
    assert isinstance(fmt, Fp8RowwiseFormat) and fmt.buffers == ("weight", "weight_scale")
    for bad in ("fp8", "fp16"):
        with pytest.raises(ValueError, match="linear_dtype must be one of"):
            check_linear_dtype(bad)


def test_without_an_fp8_gemm_the_format_says_why(monkeypatch):
    monkeypatch.setattr(platforms, "resolve_platform", lambda: _Rocm("gfx90a"))
    assert "rocm gfx90a has no rowwise fp8 GEMM" in linear_format("fp8_rowwise").unavailable_reason(
        torch.device("cuda:0")
    )


@pytest.mark.parametrize("bias", [False, True])
def test_an_fp8_rowwise_quant_linear_tracks_the_bf16_linear(on_gfx942, bias):
    torch.manual_seed(0)
    linear = nn.Linear(128, 96, bias=bias).to(torch.bfloat16)
    x = torch.randn(2, 7, 128).to(torch.bfloat16)
    quantized = QuantLinear.from_linear(linear, linear_format("fp8_rowwise"))
    out = quantized(x)
    assert out.shape == (2, 7, 96) and out.dtype == torch.bfloat16
    assert quantized.weight.dtype == torch.float8_e4m3fnuz and quantized.weight_scale.shape == (1, 96)
    assert _rel(out, F.linear(x, linear.weight, linear.bias)) < 0.05


def test_a_fused_column_linear_quantises_per_output_row(on_gfx942):
    torch.manual_seed(0)
    fused = FusedColumnLinear(64, {"q": 32, "k": 32, "v": 48}).to(torch.bfloat16)
    nn.init.normal_(fused.weight)
    with torch.no_grad():
        fused.weight[32:64] *= 100  # one shard far larger than the others
    quantized = QuantLinear.from_linear(fused, linear_format("fp8_rowwise"))
    x = torch.randn(5, 64).to(torch.bfloat16)
    reference = fused(x)
    out = quantized(x)
    for rows in (slice(0, 32), slice(32, 64), slice(64, 112)):
        assert _rel(out[:, rows], reference[:, rows]) < 0.05


def test_a_linear_the_gemm_cannot_take_is_refused(on_gfx942):
    with pytest.raises(ValueError, match="multiples of 16"):
        QuantLinear.from_linear(nn.Linear(32, 40).to(torch.bfloat16), linear_format("fp8_rowwise"))


def test_an_fp8_rowwise_quant_linear_is_one_op_under_dynamo(on_gfx942):
    torch.manual_seed(0)
    quantized = QuantLinear.from_linear(nn.Linear(64, 32).to(torch.bfloat16), linear_format("fp8_rowwise"))
    x = torch.randn(3, 64).to(torch.bfloat16)
    compiled = torch.compile(quantized, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), quantized(x), rtol=0, atol=0)


def test_klein_takes_linear_dtype_fp8_rowwise():
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    assert Flux2KleinModel(model_path_hf="x").linear_dtype == "bf16"
    assert Flux2KleinModel(model_path_hf="x", linear_dtype="fp8_rowwise").linear_dtype == "fp8_rowwise"
    assert Flux2KleinModel(
        model_path_hf="x", linear_dtype="fp8_rowwise", linear_dtype_steps=2,
    ).step_dtypes.steps == ("bf16", "bf16", "fp8_rowwise")


def test_shipped_klein_9b_config_selects_per_format(monkeypatch, caplog):
    """The 9B config ships linear_keep_bf16 keyed by fp8_rowwise: default bf16 emits no keep logs
    and quantizes nothing, mxfp8 and nvfp4 quantize all 112 candidates, and fp8_rowwise quantizes
    the 29 safe linears (keeping 83 sensitive linears in bf16)."""
    from mstar.model.flux2_klein.components.transformer import QUANTIZABLE_LINEARS, Flux2DiT
    from mstar.model.flux2_klein.config import Flux2TransformerConfig
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    cfg = yaml.safe_load((CONFIGS_DIR / "flux2_klein_9b.yaml").read_text())
    model_kwargs = cfg["model_kwargs"]
    assert "linear_dtype" not in model_kwargs
    assert set(model_kwargs["linear_keep_bf16"]) == {"fp8_rowwise"}
    keep = model_kwargs["linear_keep_bf16"]
    model = Flux2KleinModel(model_path_hf="x", skip_weight_loading=True, **model_kwargs)
    assert model.linear_dtype == "bf16"
    assert set(model.linear_keep_bf16) == {"fp8_rowwise"}

    config_9b = Flux2TransformerConfig(
        num_layers=8, num_single_layers=24, num_attention_heads=32, attention_head_dim=128,
    )
    with torch.device("meta"):
        dit_9b = Flux2DiT(config_9b).to(dtype=torch.bfloat16)

    with caplog.at_level(logging.INFO):
        bf16_sel = select_linears(dit_9b, "bf16", QUANTIZABLE_LINEARS, keep)
    assert bf16_sel.names == ()
    assert "linear_keep_bf16" not in caplog.text

    monkeypatch.setattr(Mxfp8Format, "unavailable_reason", lambda self, device: None)
    monkeypatch.setattr(Nvfp4Format, "unavailable_reason", lambda self, device: None)
    monkeypatch.setattr(Fp8RowwiseFormat, "unavailable_reason", lambda self, device: None)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        mxfp8_sel = select_linears(dit_9b, "mxfp8", QUANTIZABLE_LINEARS, keep)
        nvfp4_sel = select_linears(dit_9b, "nvfp4", QUANTIZABLE_LINEARS, keep)
    assert len(mxfp8_sel.names) == 112
    assert len(nvfp4_sel.names) == 112
    assert "linear_keep_bf16" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        fp8_sel = select_linears(dit_9b, "fp8_rowwise", QUANTIZABLE_LINEARS, keep)
    assert len(fp8_sel.names) == 29
    assert "linear_keep_bf16" in caplog.text


def test_shipped_klein_4b_config_selects_per_format(monkeypatch, caplog):
    """The 4B config ships linear_keep_bf16 keyed by fp8_rowwise: default bf16 quantizes 0 with
    no keep logs, mxfp8 and nvfp4 quantize all 80 candidates, and fp8_rowwise quantizes 60 of 80."""
    from mstar.model.flux2_klein.components.transformer import QUANTIZABLE_LINEARS, Flux2DiT
    from mstar.model.flux2_klein.config import Flux2TransformerConfig
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    cfg = yaml.safe_load((CONFIGS_DIR / "flux2_klein.yaml").read_text())
    model_kwargs = cfg["model_kwargs"]
    assert "linear_dtype" not in model_kwargs
    assert set(model_kwargs["linear_keep_bf16"]) == {"fp8_rowwise"}
    keep = model_kwargs["linear_keep_bf16"]
    model = Flux2KleinModel(model_path_hf="x", skip_weight_loading=True, **model_kwargs)
    assert model.linear_dtype == "bf16"
    assert set(model.linear_keep_bf16) == {"fp8_rowwise"}

    with torch.device("meta"):
        dit_4b = Flux2DiT(Flux2TransformerConfig()).to(dtype=torch.bfloat16)

    with caplog.at_level(logging.INFO):
        bf16_sel = select_linears(dit_4b, "bf16", QUANTIZABLE_LINEARS, keep)
    assert bf16_sel.names == ()
    assert "linear_keep_bf16" not in caplog.text

    monkeypatch.setattr(Mxfp8Format, "unavailable_reason", lambda self, device: None)
    monkeypatch.setattr(Nvfp4Format, "unavailable_reason", lambda self, device: None)
    monkeypatch.setattr(Fp8RowwiseFormat, "unavailable_reason", lambda self, device: None)

    caplog.clear()
    with caplog.at_level(logging.INFO):
        mxfp8_sel = select_linears(dit_4b, "mxfp8", QUANTIZABLE_LINEARS, keep)
        nvfp4_sel = select_linears(dit_4b, "nvfp4", QUANTIZABLE_LINEARS, keep)
    assert len(mxfp8_sel.names) == 80
    assert len(nvfp4_sel.names) == 80
    assert "linear_keep_bf16" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        fp8_sel = select_linears(dit_4b, "fp8_rowwise", QUANTIZABLE_LINEARS, keep)
    assert len(fp8_sel.names) == 60
    assert "linear_keep_bf16" in caplog.text


def test_linear_keep_bf16_mapping_rejects_unknown_format_keys():
    from mstar.model.flux2_klein.components.transformer import QUANTIZABLE_LINEARS, Flux2DiT
    from mstar.model.flux2_klein.config import Flux2TransformerConfig
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    for bad_key in ("fp8", "bf16", "int4"):
        with pytest.raises(ValueError, match="registered linear formats"):
            check_linear_keep({bad_key: ["double_blocks.*.attn.*"]})
        with pytest.raises(ValueError, match="registered linear formats"):
            Flux2KleinModel(
                model_path_hf="x", skip_weight_loading=True, linear_keep_bf16={bad_key: ["single_blocks.*.*"]},
            )

    with torch.device("meta"):
        dit = Flux2DiT(Flux2TransformerConfig(num_layers=1, num_single_layers=1)).to(dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="registered linear formats"):
        select_linears(dit, "bf16", QUANTIZABLE_LINEARS, {"bogus_fmt": ["single_blocks.*.*"]})


# --- on a GPU with rowwise fp8 GEMMs ---------------------------------------------------------------------------------


def _has_gpu_rowwise_fp8() -> bool:
    if not torch.cuda.is_available():
        return False
    return platforms.current_platform.has_rowwise_fp8_gemm()


gpu = pytest.mark.skipif(not _has_gpu_rowwise_fp8(), reason="needs a GPU with rowwise fp8 GEMMs")


@gpu
def test_a_compiled_fp8_rowwise_linear_replays_in_a_graph():
    torch.manual_seed(0)
    linear = nn.Linear(1024, 3072, bias=True, device="cuda", dtype=torch.bfloat16)
    quantized = QuantLinear.from_linear(linear, linear_format("fp8_rowwise"))
    x = torch.randn(2, 300, 1024, device="cuda", dtype=torch.bfloat16)
    eager = quantized(x)
    assert _rel(eager, F.linear(x, linear.weight, linear.bias)) < 0.05
    compiled = torch.compile(quantized, fullgraph=True, dynamic=False)
    out = compiled(x)
    # inductor's fused quantisation may round a scale differently from eager's; nothing more
    assert _rel(out, eager) < 1e-2
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        compiled(x)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = compiled(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, out)


@gpu
def test_a_compiled_fp8_rowwise_flux_dit_tracks_the_bf16_one():
    import copy

    from mstar.model.components.diffusion.compile_utils import compile_transformer_forward
    from mstar.model.components.quant_linear import quantize_linears
    from mstar.model.flux2_klein.components.transformer import QUANTIZABLE_LINEARS, Flux2DiT
    from mstar.model.flux2_klein.config import Flux2TransformerConfig

    config = Flux2TransformerConfig(
        in_channels=64, out_channels=64, num_layers=1, num_single_layers=2, attention_head_dim=64,
        num_attention_heads=4, joint_attention_dim=256, timestep_guidance_channels=256, axes_dims_rope=(16, 16, 16, 16),
    )
    torch.manual_seed(0)
    dit = Flux2DiT(config).to("cuda", torch.bfloat16)
    for p in dit.parameters():
        nn.init.normal_(p, std=0.05)
    fp8 = copy.deepcopy(dit)
    assert len(quantize_linears(fp8, select_linears(fp8, "fp8_rowwise", QUANTIZABLE_LINEARS))) == 12
    compile_transformer_forward(fp8, exact_ops=["norms"])
    img = torch.randn(1, 256, 64, device="cuda", dtype=torch.bfloat16)
    txt = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16)
    t = torch.tensor([0.7], device="cuda", dtype=torch.bfloat16)
    rope = (torch.ones(288, 64, device="cuda"), torch.zeros(288, 64, device="cuda"))
    with torch.no_grad():
        assert _rel(fp8(img, txt, t, rope), dit(img, txt, t, rope)) < 0.08
