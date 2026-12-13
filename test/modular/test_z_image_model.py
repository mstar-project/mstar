"""Dummy-mode tests for the Z-Image-Turbo model declaration (no weights, GPU or network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, ".")

from mstar.conductor.conductor import Conductor  # noqa: E402
from mstar.engine.precision import NodePrecision  # noqa: E402
from mstar.engine.state.adapters import node_resources, state_setup  # noqa: E402
from mstar.graph.base import GraphNode, Loop, Sequential, TensorPointerInfo  # noqa: E402
from mstar.graph.special_destinations import EMIT_TO_CLIENT  # noqa: E402
from mstar.model.z_image.config import DENOISE_LOOP, DIT_ATTN, ZImageConfig  # noqa: E402
from mstar.model.z_image.submodules import ZShape, shape_from_metadata  # noqa: E402
from mstar.model.z_image.z_image_model import ENCODE_TEXT_WALK, IMAGE_GEN_WALK, ZImageModel  # noqa: E402

CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs" / "z_image_turbo.yaml")


class _StubTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        assert enable_thinking and add_generation_prompt and not tokenize
        return f"<u>{messages[0]['content']}<a>"

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=512, **kwargs):
        ids = list(text.encode("utf-8"))[:max_length]
        return {"input_ids": torch.tensor([ids])}


def _make_model(**kwargs) -> ZImageModel:
    model = ZImageModel(model_path_hf="test/z_image", skip_weight_loading=True, **kwargs)
    model.set_config(ZImageConfig())
    model.tokenizer = _StubTokenizer()
    return model


def _info(name, dims):
    return TensorPointerInfo(dims=dims, dtype="torch.int64", nbytes=8, address=0, stride=[1] * len(dims),
                             uuid=f"uuid-{name}", source_session_id="t:0", source_entity="t")


def test_graph_structure():
    model = _make_model()
    walks = model.get_graph_walk_graphs()
    assert set(walks) == {ENCODE_TEXT_WALK, IMAGE_GEN_WALK}
    assert model.nodes == ["dit", "text_encoder", "vae_decoder"]
    text = walks[ENCODE_TEXT_WALK]
    assert isinstance(text, GraphNode) and text.input_names == {"text_inputs"} and text.outputs[0].persist
    gen = walks[IMAGE_GEN_WALK]
    assert isinstance(gen, Sequential)
    loop, decoder = gen.sections
    assert isinstance(loop, Loop) and loop.name == DENOISE_LOOP and loop.max_iters == model.config.max_denoise_steps
    assert loop.section.input_names == {"text_embeds", "latents"}
    assert [(e.name, e.next_node) for e in loop.section.outputs] == [("latents", "dit")]
    assert decoder.outputs[0].next_node == EMIT_TO_CLIENT and decoder.outputs[0].output_modality == "image"
    walks_seen = set()
    for wg in model.get_worker_graphs(CONFIG_PATH):
        walks_seen |= wg.graph_walks
    assert walks_seen == {ENCODE_TEXT_WALK, IMAGE_GEN_WALK}
    assert text.enable_async_scheduling and loop.section.enable_async_scheduling
    assert decoder.enable_async_scheduling  # speculative by default
    slow = _make_model(async_scheduling=False).get_graph_walk_graphs()
    slow_loop, slow_decoder = slow[IMAGE_GEN_WALK].sections
    assert not slow[ENCODE_TEXT_WALK].enable_async_scheduling and not slow_loop.section.enable_async_scheduling
    assert not slow_decoder.enable_async_scheduling  # the knob restores lockstep


def test_resources_and_dummy_mode():
    assert [s.resource_key for s in node_resources(_make_model())] == [DIT_ATTN]
    model = _make_model()
    setup, _ = state_setup({"resources": {DIT_ATTN: {"backend": "sdpa"}}}, model.declare_state())
    assert node_resources(model, setup=setup) == []
    model = _make_model()
    assert all(model.get_submodule(n) is None for n in model.nodes)
    assert all(model.get_node_precision(n) == NodePrecision(torch.bfloat16, autocast=False) for n in model.nodes)
    # QuantLinears keep fp32 tensor scales, so a quantized DiT keeps its build dtypes
    assert _make_model(linear_dtype="nvfp4").get_node_precision("dit") == NodePrecision(None)


def test_process_prompt_and_validation():
    model = _make_model()
    ids = model.process_prompt("a cat", ["text"], ["image"])["text_inputs"][0]
    assert bytes(ids.tolist()) == b"<u>a cat<a>" and ids.dtype == torch.long
    with pytest.raises(ValueError, match="text prompt"):
        model.process_prompt(None, ["text"], ["image"])
    with pytest.raises(ValueError, match="text-to-image only"):
        model.process_prompt("x", ["image", "text"], ["image"])
    with pytest.raises(ValueError, match="multiple of 16"):
        model.process_prompt("x", ["text"], ["image"], height=1000)


def test_steps_past_the_loop_ceiling_are_refused_not_clamped():
    model = _make_model()
    ceiling = model.config.max_denoise_steps
    assert model.get_loop_caps(num_inference_steps=8) == {DENOISE_LOOP: 8}
    conductor = Conductor.__new__(Conductor)
    conductor.model = model
    # read off the graph, so the test also checks the loop's max_iters is the ceiling
    conductor._loop_max_iters = {
        name: loop.max_iters
        for walk in model.get_graph_walk_graphs().values()
        for name, loop in walk.get_loops().items()
    }
    assert conductor._loop_caps({"num_inference_steps": ceiling}) == {DENOISE_LOOP: ceiling}
    with pytest.raises(ValueError, match=f"at most {ceiling}"):
        conductor._loop_caps({"num_inference_steps": ceiling + 1})


def test_schedule_and_caption_bucket_from_token_count():
    model = _make_model()
    plan = model.walk_plan("default", ["text"], ["image"], {"text_inputs": [_info("t", [45])]},
                           {"width": 768, "num_inference_steps": 8})
    assert [step.walk for step in plan] == [ENCODE_TEXT_WALK, IMAGE_GEN_WALK]
    md = plan[0].step_metadata
    assert md["text_len"] == 45 and md["cap_len"] == 64
    assert (md["height"], md["width"]) == (1024, 768)
    shape = shape_from_metadata(model.config, md)
    assert shape == ZShape(grid=(64, 48), cap_len=64) and shape.image_tokens_padded == 3072


@pytest.mark.parametrize("requested", [3, 50])
def test_the_loop_cap_is_the_schedules_step_count(requested):
    """The DiT indexes its schedule by the loop counter, so the loop must end on
    the step count the schedule is built from (past the loop's ceiling the
    conductor refuses the request)."""
    model = _make_model()
    plan = model.walk_plan("default", ["text"], ["image"], {"text_inputs": [_info("t", [45])]},
                           {"num_inference_steps": requested})
    steps = plan[-1].step_metadata["num_inference_steps"]
    assert steps == requested
    assert model.get_loop_caps(num_inference_steps=requested) == {DENOISE_LOOP: steps}


def test_capture_shapes_cover_sizes_times_caption_buckets():
    model = _make_model(capture_sizes=[[1024, 1024]], capture_caption_lengths=[32, 64])
    assert [s.cap_len for _, s in model.capture_buckets()] == [32, 64]
    assert all(s.grid == (64, 64) for _, s in model.capture_buckets())
    assert _make_model(accelerator_graph=False).capture_buckets() == []


def test_disabled_capture_respects_a_small_recompile_limit(monkeypatch):
    from mstar.model.z_image.submodules import ZImageDenoiseSubmodule

    monkeypatch.setenv("MSTAR_RECOMPILE_LIMIT", "16")
    model = _make_model(accelerator_graph=False)
    node = ZImageDenoiseSubmodule(
        None, model.config, loop_name=DENOISE_LOOP, compile_transformer=False,
        capture_buckets=model.capture_buckets(), capture_batch_sizes=model.capture_batch_sizes,
    )
    assert node.transformer_recompile_limit() is None


def test_capture_plan_recompile_limit_covers_all_attention_segments_with_headroom(monkeypatch):
    """Z-Image's refiners and main layers share one block class, so a capture plan needs one
    Dynamo entry per batch size for every distinct attention segment plus uncaptured headroom."""
    from mstar.model.components.quant_linear import StepDtypes
    from mstar.model.z_image.submodules import ZImageDenoiseSubmodule

    monkeypatch.delenv("MSTAR_RECOMPILE_LIMIT", raising=False)

    def limit_for(sizes, caps, batch_sizes, step_dtypes=None):
        model = _make_model(
            capture_sizes=sizes, capture_caption_lengths=caps, capture_batch_sizes=batch_sizes,
        )
        node = ZImageDenoiseSubmodule(
            None, model.config, loop_name=DENOISE_LOOP, compile_transformer=False,
            capture_buckets=model.capture_buckets(), capture_batch_sizes=model.capture_batch_sizes,
            step_dtypes=step_dtypes,
        )
        return node.transformer_recompile_limit()

    # Shipped default: 1 size x 4 caps x 4 bs = 4 * (1 + 4 + 4) = 36 entries; +48 headroom = 84 -> default suffices
    assert limit_for([[1024, 1024]], [32, 64, 96, 128], [1, 2, 4, 8]) is None
    # 1 size x 8 caps x 8 bs: 8 * (1 + 8 + 8) = 136 entries (> 128!), +48 headroom = 184
    assert limit_for([[1024, 1024]], [32 * i for i in range(1, 9)], list(range(1, 9))) == 184
    # 2 disjoint sizes x 4 caps x 8 bs: 8 * (2 + 4 + 8) = 112 entries, +48 headroom = 160
    assert limit_for([[1024, 1024], [512, 512]], [32, 64, 96, 128], list(range(1, 9))) == 160
    # 2 sizes where two joint totals coincide (4032+96 == 4096+32): 8 * (2 + 4 + 6) = 96 + 48 = 144 > 112
    assert limit_for([[1024, 1024], [768, 1344]], [32, 64, 96, 128], list(range(1, 9))) == 144
    # 1 size x 16 caps x 8 bs: 8 * (1 + 16 + 16) = 264 entries (> 256!), +48 headroom = 312
    assert limit_for([[1024, 1024]], [32 * i for i in range(1, 17)], list(range(1, 9))) == 312
    # Step schedule doubles the per-dtype budget
    two_dtypes = StepDtypes(("bf16", "mxfp8"))
    assert limit_for([[1024, 1024]], [32, 64, 96, 128], [1, 2, 4, 8], step_dtypes=two_dtypes) == 168


def test_postprocess_png_and_adapter():
    model = _make_model()
    assert model.postprocess(torch.zeros(1, 3, 16, 16, dtype=torch.uint8), "image")[:4] == b"\x89PNG"
    pytest.importorskip("pydantic")
    from mstar.api_server.openai import adapters

    assert isinstance(adapters.get_adapter("z_image_turbo"), adapters.DiffusionImageAdapter)


def test_text_node_pads_prompts_to_the_reference_length():
    """The pipeline encodes 512-padded prompts; the kernel's accumulation order depends on it."""
    from mstar.conductor.request_info import CurrentForwardPassInfo
    from mstar.model.components.diffusion.qwen3.submodule import TEXT_INPUTS
    from mstar.model.z_image.config import ZImageConfig
    from mstar.model.z_image.submodules import ZImageTextEncoderSubmodule

    config = ZImageConfig()
    node = ZImageTextEncoderSubmodule(None, config)
    rows = []
    for rid, n in (("a", 40), ("b", 7)):
        info = CurrentForwardPassInfo(
            request_id=rid, graph_walk="encode_text", fwd_index=0, random_seed=0, max_tokens=0,
        )
        rows.append(node.prepare_inputs("encode_text", info, {TEXT_INPUTS: [torch.arange(1, n + 1)]}))
    batch = node.preprocess("encode_text", None, rows)
    assert batch[TEXT_INPUTS].shape == (2, config.text_encoder.max_sequence_length) == batch["text_mask"].shape
    assert batch["text_mask"].sum(dim=1).tolist() == [40, 7]
    assert (batch[TEXT_INPUTS][1, 7:] == config.text_encoder.pad_token_id).all()


def test_requests_above_max_image_area_are_rejected():
    """An unbounded size let one request occupy the worker for minutes; the default cap is 2048^2 pixels."""
    import pytest

    from mstar.model.z_image.z_image_model import ZImageModel

    model = ZImageModel(model_path_hf="x")
    model.set_config(ZImageConfig())
    assert model.max_image_area == 2048 * 2048
    kwargs = dict(height=2048, width=2048)
    assert model._resolve_size(kwargs) == (2048, 2048)
    with pytest.raises(ValueError, match="max_image_area"):
        model._resolve_size(dict(height=2048, width=2064))
    small = ZImageModel(model_path_hf="x", max_image_area=1024 * 1024)
    small.set_config(ZImageConfig())
    with pytest.raises(ValueError, match="max_image_area"):
        small._resolve_size(dict(height=1024, width=1040))
    # a side past the rotary table (512 tokens of 16 px) indexed past its end, inside the area cap
    assert model._resolve_size(dict(height=16, width=8192)) == (16, 8192)
    with pytest.raises(ValueError, match="8192"):
        model._resolve_size(dict(height=16, width=8208))


def test_vae_decoder_decodes_unwarmed_shapes_eagerly(monkeypatch):
    """A latent shape the compiled decode was not warmed with goes to the eager decode: an in-request
    max-autotune compile cost 40-100 s on 1024x768 / 512^2 edits."""
    import mstar.model.components.diffusion.decode_utils as subs
    from mstar.model.z_image.config import ZImageConfig
    from mstar.model.z_image.submodules import ZImageVaeDecoderSubmodule

    class RecordingVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.eager, self.compiled = [], []

        @property
        def dtype(self):
            return self.weight.dtype

        def decode(self, x):
            self.eager.append(tuple(x.shape))
            return x

    def fake_compile(vae):
        def compiled(x):
            vae.compiled.append(tuple(x.shape))
            return x
        return compiled

    monkeypatch.setattr(subs, "compile_vae_decode", fake_compile)
    config = ZImageConfig()
    vae = RecordingVae()
    node = ZImageVaeDecoderSubmodule(vae, config, compile_decode=True, warmup_grids=[config.latent_grid(1024, 1024)],
                                     max_batch_size=2)
    c, p = config.transformer.in_channels, config.transformer.patch_size
    h, w = config.latent_grid(1024, 1024)
    assert len(vae.compiled) == 2 and vae.eager == []
    vae.compiled.clear()
    node._vae_decode(torch.zeros(3, c, h * p, w * p))  # warmed grid: compiled chunks of 2 + 1
    assert [s[0] for s in vae.compiled] == [2, 1] and vae.eager == []
    node._vae_decode(torch.zeros(1, c, h * p // 2, w * p))  # unwarmed grid: eager
    assert len(vae.eager) == 1 and [s[0] for s in vae.compiled] == [2, 1]


def test_blank_prompts_are_rejected():
    """An empty or whitespace prompt used to generate an image from an empty caption; it is a 400 now."""
    import pytest

    from mstar.model.z_image.config import ZImageConfig
    from mstar.model.z_image.z_image_model import ZImageModel

    model = ZImageModel(model_path_hf="x")
    model.set_config(ZImageConfig())
    for bad in (None, "", "   "):
        with pytest.raises(ValueError, match="text prompt"):
            model.process_prompt(bad, ["text"], ["image"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_qk_norm_rope_matches_the_eager_modules():
    """The compiled forward's fused q/k norm + rotary rounds where the eager modules do: at most a
    bf16 ulp on a handful of elements (fp32 sum order of the variance)."""
    from mstar.model.z_image.components.qk_norm_rope import fits, qk_norm_rope
    from mstar.model.z_image.components.transformer import ScaledRMSNorm, ZImageRoPE, apply_rotary_complex

    torch.manual_seed(0)
    seq, heads = 300, 4
    q, k, _ = (t.unflatten(-1, (-1, 128)) for t in
               (torch.randn(2, seq, 3 * heads * 128, device="cuda") * 2).to(torch.bfloat16).chunk(3, dim=-1))
    norms = [ScaledRMSNorm(128, 1e-5) for _ in range(2)]
    for norm in norms:
        norm.weight.data = (1 + 0.2 * torch.randn(128)).to(device="cuda", dtype=torch.bfloat16)
    rope = ZImageRoPE(256.0, (32, 48, 48), (1024, 512, 512))
    freqs = rope(torch.stack([torch.arange(seq), torch.arange(seq) % 17, torch.arange(seq) // 17], -1)).cuda()
    assert fits(q, k, norms[0].weight, freqs) and not fits(q, k, norms[0].weight, freqs[1:])
    got = qk_norm_rope(q, k, norms[0].weight, norms[1].weight, freqs, 1e-5)
    with torch.no_grad():
        for x, norm, out in zip((q, k), norms, got, strict=True):
            diff = (apply_rotary_complex(norm(x), freqs).float() - out.float()).abs()
            assert out.is_contiguous() and (diff > 0).float().mean() < 1e-4
            assert diff.max() <= 2 ** -6 * apply_rotary_complex(norm(x), freqs).float().abs().max()
