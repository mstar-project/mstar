"""Wan 2.2's DiT in block FP8 (``linear_dtype: fp8_block``) without a GPU.

Under a step schedule the dit node holds two transformers, the quantized one and its bf16 twin for the bf16 steps.
The node's policy is bf16 with fp32 islands, and a glob rooted at ``transformer.`` alone left the twin's time
embedder, ``scale_shift_table``s and ``norm2`` affines to the bf16 cast, which never refuses a narrowing: the
schedule's bf16 steps would then not run main's bf16 numerics, and nothing would say so."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_precision
from mstar.model.components.diffusion.compile_utils import step_schedule_recompile_limit
from mstar.model.components.fp8_formats import FP8_BLOCK, Fp8BlockFormat
from mstar.model.components.quant_linear import AppliedLinears, QuantLinear, StepDtypes, quant_capability
from mstar.model.wan22 import weight_loader
from mstar.model.wan22.components.dit import FP32_ISLANDS, QUANTIZABLE_LINEARS, Wan22DiT
from mstar.model.wan22.config import Wan22Config
from mstar.model.wan22.submodules import DENOISE_LOOP_NAME, Wan22DitSubmodule
from mstar.model.wan22.wan22_model import Wan22Model

_TINY = Wan22Config(num_attention_heads=1, attention_head_dim=128, num_layers=2, ffn_dim=256, text_dim=128,
                    compile_dit=False)


def test_the_declaration_classifies_every_dit_linear_and_the_shipped_widths_are_whole_blocks():
    with torch.device("meta"):
        dit = Wan22DiT(Wan22Config())
    linears = {name: module for name, module in dit.named_modules() if quant_capability(module) is not None}
    selected = [name for name in linears if QUANTIZABLE_LINEARS.selected(name)]
    assert len(selected) == 30 * 10, "four self-attention, four cross-attention and two feed-forward linears a block"
    assert set(linears) - set(selected) == {
        "condition_embedder.time_embedder.linear_in", "condition_embedder.time_embedder.linear_out",
        "condition_embedder.time_proj", "condition_embedder.text_embedder.linear_in",
        "condition_embedder.text_embedder.linear_out", "proj_out",
    }
    for name in selected:
        FP8_BLOCK.check(*linears[name].weight.shape, torch.bfloat16)


def test_wan_refuses_a_format_it_was_never_measured_in():
    with pytest.raises(ValueError, match=r"mxfp8 is not among the formats it was measured in \(fp8_block\)"):
        Wan22Model(model_path_hf="unused", skip_weight_loading=True, linear_dtype="mxfp8")


def _tiny_dit(config, snapshot, device="cpu", cache_dir=None, dtype=torch.bfloat16):
    """``build_wan22_dit``'s dtypes on a two-block DiT with random weights."""
    torch.manual_seed(0)
    dit = Wan22DiT(_TINY)
    with torch.no_grad():
        for param in dit.parameters():
            param.normal_(0, 0.05)
    return apply_precision(dit, NodePrecision(dtype, fp32_modules=FP32_ISLANDS, autocast=False))


def test_a_quantized_dit_and_its_bf16_twin_both_keep_their_fp32_islands(monkeypatch):
    monkeypatch.setattr(weight_loader, "build_wan22_dit", _tiny_dit)
    monkeypatch.setattr(Fp8BlockFormat, "unavailable_reason", lambda self, device: None)
    model = Wan22Model(model_path_hf="unused", linear_dtype="fp8_block", linear_dtype_steps=2)
    model.config = _TINY
    monkeypatch.setattr(model, "_refresh_checkpoint_defaults", lambda: None)
    sub = apply_loaded_precision(model._create_submodule("dit", "cpu"), model.get_node_precision("dit"))

    quantized = sub.transformer.blocks[0].ffn.linear_in
    assert isinstance(quantized, QuantLinear) and quantized.weight_scale_inv.dtype is torch.float32
    assert isinstance(sub.bf16_transformer.blocks[0].ffn.linear_in, nn.Linear)
    for root in ("transformer", "bf16_transformer"):
        islands = [(name, p.dtype) for name, p in sub.named_parameters() if name.startswith(f"{root}.")
                   and (".norm2." in name or "scale_shift_table" in name or ".time_embedder." in name)]
        assert islands and all(dtype is torch.float32 for _, dtype in islands), f"{root} lost an fp32 island"


class _Recording(nn.Module):
    """The DiT's call signature, counting its calls."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def forward(self, hidden_states, timestep, encoder_hidden_states, shard=None):
        self.calls += 1
        return torch.zeros_like(hidden_states)


def _step(node: Wan22DitSubmodule, k: int) -> None:
    """Denoise step ``k`` of a 64x32x5 request (latent grid 2x2x4) with four input channels."""
    shape = (1, 4, 2, 2, 4)
    info = SimpleNamespace(
        request_id="r", rid_handle="r", graph_walk="video_gen", dynamic_loop_iter_counts={DENOISE_LOOP_NAME: k},
        step_metadata={"num_inference_steps": 4, "guidance_scale": 1.0, "height": 32, "width": 64, "num_frames": 5},
    )
    node.get_device = lambda: torch.device("cpu")
    prepared = node.prepare_inputs("video_gen", info, {
        "latents": [torch.zeros(shape)], "unipc_model_outputs": [torch.zeros(2, *shape)],
        "unipc_last_sample": [torch.zeros(shape)],
        "text_embeds_pos": [torch.zeros(1, 3, 8)], "text_embeds_neg": [torch.zeros(1, 3, 8)],
    })
    engine_inputs = SimpleNamespace(request_ids=["r"], per_request_info={"r": info})
    node.forward("video_gen", engine_inputs=engine_inputs, **node.preprocess("video_gen", engine_inputs, [prepared]))


def test_a_bf16_step_runs_the_twin_and_a_quantized_step_the_quantized_dit():
    quantized, twin = _Recording(), _Recording()
    steps = StepDtypes(("fp8_block", "bf16", "fp8_block"))
    node = Wan22DitSubmodule(
        quantized, Wan22Config(in_channels=4, compile_dit=False), linears=AppliedLinears(("x",), steps, twin),
    )
    _step(node, 1)
    assert (quantized.calls, twin.calls) == (0, 1), "a bf16 step ran the quantized dit"
    _step(node, 2)
    assert (quantized.calls, twin.calls) == (1, 1), "a quantized step ran the bf16 twin"


def test_both_transformers_run_compiled_under_the_schedules_recompile_limit(monkeypatch):
    import torch._dynamo.config as dynamo_config

    seen = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: lambda: seen.append(dynamo_config.recompile_limit))
    steps = StepDtypes(("bf16", "fp8_block"))
    node = Wan22DitSubmodule(
        _Recording(), Wan22Config(in_channels=4), linears=AppliedLinears(("x",), steps, _Recording()),
    )
    with dynamo_config.patch(recompile_limit=8):  # restores by assignment, unlike monkeypatch
        for module in node.transformers:
            module.forward()
        assert dynamo_config.recompile_limit == 8, "the limit stayed raised for every other compiled frame"
    limit = step_schedule_recompile_limit(steps)
    assert seen == [limit, limit], "past the limit a frame runs uncompiled"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gelu_tanh_ffn fuses linear_in only compiled on CUDA")
def test_compiled_gelu_tanh_ffn_runs_a_quantized_linear_in_through_its_forward():
    """Compiled on CUDA, gelu_tanh_ffn runs linear_in as an addmm over its bf16 weight. A ``QuantLinear`` holds e4m3
    with its scales apart, so it has to run its own forward."""
    from mstar.model.components.diffusion.ffn import gelu_tanh_ffn
    from mstar.model.components.mlp import MLP

    if (reason := FP8_BLOCK.unavailable_reason(torch.device("cuda"))) is not None:
        pytest.skip(f"fp8_block is refused on this GPU: {reason}")
    torch.manual_seed(0)
    mlp = MLP(256, 512, activation="gelu_tanh", bias=True).to("cuda", torch.bfloat16)
    mlp.linear_in = QuantLinear.from_linear(mlp.linear_in, FP8_BLOCK)
    x = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.reset()
    out = torch.compile(gelu_tanh_ffn, backend="eager", fullgraph=True)(x, mlp)
    torch.testing.assert_close(out, mlp(x), rtol=1e-4, atol=1e-4)
