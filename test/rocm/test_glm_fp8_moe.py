"""GLM's block-fp8 MoE on an AMD GPU: the grouped Triton kernels at every batch size,
routed by torch, against the block's own reference loop (each hit expert dequantized), with
the experts in the GPU's native e4m3 format (FNUZ on a gfx942, converted at load).

One TP8 rank of GLM-5.3-Flash (hidden 4096, 288 experts of 256 intermediate a rank, the SwiGLU
clamp at 10) and of GLM-5.2 (hidden 6144, 256 experts), so the GPU's moe_fp8 table rows run,
eager and captured.

    pytest test/rocm/test_glm_fp8_moe.py
"""
import pytest
import torch

from mstar.kernels import device_key
from mstar.model.glm5_next.components.moe import Glm5NextSparseMoeBlock
from mstar.model.glm5_next.config import Glm5NextModelConfig
from mstar.model.glm52.components.moe import Glm52SparseMoeBlock
from mstar.model.glm52.config import Glm52ModelConfig
from mstar.platforms import current_platform
from mstar.utils.fp8_block import Fp8BlockQuantConfig
from mstar.utils.fused_moe import prefill

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or current_platform.fp8_dtype() is None,
    reason="the fp8 MoE kernels on an AMD gfx942 / gfx950",
)


def _fill(b):
    with torch.no_grad():
        for name, p in b.named_parameters():
            if p.dtype == torch.uint8:
                w = torch.randn(p.shape, device="cuda") * 0.06
                p.copy_(w.to(torch.float8_e4m3fn).view(torch.uint8))
            elif "scale_inv" in name:
                p.uniform_(0.5, 2.0)
            elif name.endswith("e_score_correction_bias"):
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.02)


SHAPES = {"flash": {"H": 4096, "E": 288, "I": 256, "K": 8}, "glm52": {"H": 6144, "E": 256, "I": 256, "K": 8}}


def block(*, model="flash", limit=10.0, seed=0, load=True):
    shape = SHAPES[model]
    if model == "flash":
        cfg, cls = Glm5NextModelConfig.reduced(), Glm5NextSparseMoeBlock
        cfg.swiglu_limit, cfg.moe_quant_kernel = limit, "auto"
    else:
        cfg, cls = Glm52ModelConfig.reduced(), Glm52SparseMoeBlock
    cfg.hidden_size, cfg.n_routed_experts, cfg.num_experts_per_tok = shape["H"], shape["E"], shape["K"]
    cfg.moe_intermediate_size = shape["I"]
    cfg.quantization_config = Fp8BlockQuantConfig(weight_block_size=(128, 128))
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.bfloat16)
    try:
        b = cls(cfg).cuda()
    finally:
        torch.set_default_dtype(torch.float32)
    _fill(b)
    if load:
        b.process_weights_after_loading("cuda")
    return b


def reference(b, x):
    w, ids, _ = b.gate(x)
    if isinstance(b, Glm52SparseMoeBlock):
        return b._dispatch_fp8_reference(x, w, ids) + b.shared_expert(x)
    return b._dispatch_clamped(x, w, ids) + b.shared_expert(x)


@pytest.mark.parametrize("model", ["flash", "glm52"])
def test_the_block_takes_the_grouped_kernels_torch_routing_and_native_fp8(model):
    b = block(model=model)
    assert b._use_fused
    assert not (b._decode_kernels if model == "flash" else b._decode_kernel)
    assert b.gate._route_op is None and b.gate._topk_op is None
    assert b.fp8_dtype == current_platform.fp8_dtype()


@pytest.mark.parametrize("model", ["flash", "glm52"])
def test_an_mi300x_reads_its_moe_fp8_rows(model):
    if device_key(torch.device("cuda", 0)).name != "AMD Instinct MI300X":
        pytest.skip("the moe_fp8 table is tuned on an MI300X")
    entry = prefill.MOE_FP8.lookup(current_platform.fp8_dtype(), SHAPES[model])
    assert entry is not None
    s = SHAPES[model]
    t = prefill.tiles(1, s["E"], 128, hidden=s["H"], inter=s["I"], top_k=s["K"],
                      fp8_dtype=current_platform.fp8_dtype(), device=torch.device("cuda", 0))
    up, down = prefill.row_configs(entry)[0]
    assert t.gate_up == dict(up, BLOCK_SIZE_K=128) and t.down_pair == down


def _dequantized(fp8, scale, fmt):
    return fp8.view(fmt).float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)


@pytest.mark.parametrize("model", ["flash", "glm52"])
def test_loading_keeps_every_expert_value(model):
    """The native bytes and their scales dequantize to the checkpoint's values exactly."""
    b = block(model=model, load=False)
    exp = b.experts
    exp.gate_up_proj_fp8.data[0, 0, :2] = 0x80  # -0 in e4m3fn, NaN in FNUZ
    pairs = ((exp.gate_up_proj_fp8, exp.gate_up_proj_scale_inv), (exp.down_proj_fp8, exp.down_proj_scale_inv))
    experts = (0, 1, b.num_experts - 1)
    before = {e: [_dequantized(w[e], s[e], torch.float8_e4m3fn) for w, s in pairs] for e in experts}
    b.process_weights_after_loading("cuda")
    b.process_weights_after_loading("cuda")  # converts once
    for e, want in before.items():
        for (w, s), ref in zip(pairs, want, strict=True):
            assert torch.equal(_dequantized(w[e], s[e], b.fp8_dtype), ref)


def _rel_err(out, ref):
    return float((out.float() - ref.float()).norm() / ref.float().norm())


def assert_near(out, ref):
    """The kernels quantize activations to fp8 (one scale per 128 columns), the loop keeps them
    bf16: on an MI300X about 4.5 % of the output's norm apart, e4m3fn and FNUZ alike, so an
    elementwise tolerance fails on outputs near zero. A wrong layout, routing or scale is off
    by the whole output, a halved one by half."""
    assert bool(torch.isfinite(out).all())
    assert _rel_err(out, ref) < 0.06
    assert float((out.float() - ref.float()).abs().max()) < 0.08 * float(ref.float().abs().max())


# every row of both MI300X entries, the "*" row included
@pytest.mark.parametrize("model", ["flash", "glm52"])
@pytest.mark.parametrize("tokens", [1, 2, 3, 8, 16, 32, 33, 64, 65, 128, 256, 300, 512, 1024, 2048, 2049])
def test_matches_the_reference_loop(model, tokens):
    b = block(model=model)
    x = torch.randn(tokens, b.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        assert_near(b(x), reference(b, x))


def test_the_clamp_bites():
    """Inputs that push gate/up past GLM-5.3-Flash's limit of 10: the kernels clamp as the loop
    does (a far smaller limit leaves an output that mostly cancels, where fp8's error is no
    longer a few percent of it)."""
    b = block()
    x = torch.randn(64, b.hidden_size, device="cuda", dtype=torch.bfloat16) * 2
    with torch.no_grad():
        out = b(x)
        ref = reference(b, x)
        b.swiglu_limit = 1e9
        unclamped = reference(b, x)
    assert_near(out, ref)
    assert _rel_err(unclamped, ref) > 10 * _rel_err(out, ref)


@pytest.mark.parametrize("model", ["flash", "glm52"])
@pytest.mark.parametrize("tokens", [1, 8, 64, 512])
def test_a_captured_step_replays_new_tokens(model, tokens):
    b = block(model=model)
    x = torch.randn(tokens, b.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        b(x)  # build the align op and compile the kernels outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = b(x)
        for seed in (1, 2):
            torch.manual_seed(seed)
            x.copy_(torch.randn_like(x))
            graph.replay()
            assert_near(out, reference(b, x))
