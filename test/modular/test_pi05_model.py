"""Tests for the Pi0.5 model class.

These tests focus on the structural pieces of the Pi0.5 implementation that
do not require real weights: graph walks, node-to-engine mapping, forward pass
transitions, and worker graph division. Real-weight integration is exercised
separately via end-to-end smoke tests.
"""

import sys

sys.path.insert(0, ".")

from pathlib import Path

import pytest
import torch
import yaml

from mstar.engine.resources.kv.config import KVSpec
from mstar.engine.state.adapters import node_resources
from mstar.graph.base import Sequential, TensorPointerInfo
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.pi05.components.action_expert import Pi05ActionExpert, Pi05AdaRMSNorm, Pi05TimeMLP
from mstar.model.pi05.components.flow_matching import (
    discretize_state,
    euler_step,
    sincos_timestep_embedding,
)
from mstar.model.pi05.config import LLM_KV, Pi05Config
from mstar.model.pi05.pi05_model import Pi05Model
from mstar.model.pi05.submodules import Pi05ActionSubmodule, Pi05LLMSubmodule, Pi05ViTEncoderSubmodule
from mstar.model.submodule_base import ModelInputsFromEngine

CONFIG_PATH = str(
    Path(__file__).resolve().parents[2] / "configs" / "pi05.yaml"
)


def _make_model() -> Pi05Model:
    """Construct a Pi0.5 model without downloading weights or tokenizer."""
    model = object.__new__(Pi05Model)
    model.model_path_hf = "test/pi05"
    model.cache_dir = None
    model.skip_weight_loading = True
    model.config = Pi05Config()
    model.norm_stats = None
    model.tokenizer = None
    model._repo_dir = None
    model._submodule_cache = {}
    model.embed_tokens = None
    model.paligemma = None
    model.action_expert = None
    model.action_in_proj = None
    model.action_out_proj = None
    model.adaln_mlp = None
    model.siglip = None
    return model


@pytest.fixture
def _pi05_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize(
    ("batched", "batch_size"), [(False, 1), (True, 1), (True, 2)],
)
def test_pi05_vision_runs_in_its_own_dtypes_under_engine_autocast(_pi05_cpu_threads, batched, batch_size):
    """The ViT node opts out of the engine's autocast and runs in openpi's
    precision: bfloat16 except the patch and position embeddings."""
    from mstar.engine.accelerator_graph_runner import autocast_scope
    from mstar.engine.precision import apply_precision

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = torch.nn.Module()
            self.embeddings.patch_embedding = torch.nn.Linear(3, 4)
            self.embeddings.position_embedding = torch.nn.Embedding(1, 4)
            self.projection = torch.nn.Linear(4, 8)

        def forward(self, pixels):
            pooled = pixels.mean(dim=(-1, -2)).to(self.embeddings.patch_embedding.weight.dtype)
            embedded = self.embeddings.patch_embedding(pooled)
            return self.projection(embedded.to(self.projection.weight.dtype)).unsqueeze(1)

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(19)
        precision = Pi05Model.get_node_precision(None, "vit_encoder")
        # as the engine manager loads the node
        submodule = apply_precision(Pi05ViTEncoderSubmodule(
            Encoder(), Pi05Config(vit_image_size=4, num_cameras=2),
        ).to("cpu"), precision).eval()
        assert submodule.encoder.embeddings.patch_embedding.weight.dtype == torch.float32
        assert submodule.encoder.projection.weight.dtype == torch.bfloat16
        images = torch.linspace(-1, 1, batch_size * 96).reshape(batch_size, 2, 3, 4, 4)
        engine_inputs = ModelInputsFromEngine(
            request_ids=list(range(batch_size)), per_request_info={},
        )

        with autocast_scope(None, "cpu"):
            reference = submodule.encoder(images.flatten(0, 1)).reshape(batch_size, 2, 8)
        with autocast_scope(torch.bfloat16, "cpu"):
            with autocast_scope(precision.autocast_dtype, "cpu"):
                if batched:
                    outputs = submodule.forward_batched("prefill", engine_inputs, images)
                    actual = torch.stack([outputs[rid]["img_emb"][0] for rid in engine_inputs.request_ids])
                else:
                    actual = submodule.forward("prefill", engine_inputs, images)["img_emb"][0].unsqueeze(0)

        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, reference)


def test_pi05_vision_gets_every_camera():
    """The server hands one [C, H, W] tensor per camera; all of them reach SigLIP, in order."""
    submodule = Pi05ViTEncoderSubmodule(torch.nn.Identity(), Pi05Config(vit_image_size=4, num_cameras=3))
    cameras = [torch.full((3, 4, 4), v) for v in (0.0, 0.5, 1.0)]
    pixels = submodule.prepare_inputs("prefill", None, {"image_inputs": cameras}).tensor_inputs["pixel_values"]
    assert pixels.shape == (3, 3, 4, 4)
    assert torch.equal(pixels, torch.stack(cameras) * 2 - 1)


class _TwoTokensPerImage(torch.nn.Module):
    """Stands in for SigLIP + connector: two tokens per image, from its mean and its first pixel."""

    def forward(self, pixels):
        return torch.stack([pixels.mean(dim=(1, 2, 3)), pixels[:, 0, 0, 0]], dim=1).unsqueeze(-1)


def _encode(submodule, cameras):
    """prepare_inputs, the eager forward and postprocess for one request, as the engine runs them."""
    inputs = submodule.prepare_inputs("prefill", None, {"image_inputs": cameras})
    pixels = submodule.preprocess("prefill", None, [inputs])["pixel_values"]
    outputs = submodule.forward("prefill", None, pixels)
    submodule.postprocess("r", None, outputs, inputs=inputs)
    return inputs, outputs["img_emb"][0]


@pytest.mark.parametrize("num_images", [1, 2, 3])
def test_pi05_vision_pads_missing_cameras_and_drops_their_tokens(num_images):
    """A request with fewer cameras than the deployment's num_cameras fills the
    captured ViT's slots with blank frames, and only its own cameras' tokens reach
    the LLM, as openpi's image mask leaves masked cameras out of the prefix."""
    submodule = Pi05ViTEncoderSubmodule(_TwoTokensPerImage(), Pi05Config(vit_image_size=4, num_cameras=3))
    cameras = [torch.full((3, 4, 4), v) for v in (0.25, 0.5, 1.0)[:num_images]]
    inputs, img_emb = _encode(submodule, cameras)

    pixels = inputs.tensor_inputs["pixel_values"]
    assert pixels.shape == (3, 3, 4, 4)
    assert torch.equal(pixels[:num_images], torch.stack(cameras) * 2 - 1)
    assert pixels[num_images:].eq(-1).all()
    expected = torch.tensor([[v * 2 - 1] * 2 for v in (0.25, 0.5, 1.0)[:num_images]]).reshape(-1, 1)
    assert torch.equal(img_emb, expected)


def test_pi05_vision_batches_requests_with_different_camera_counts():
    """Every request is padded to num_cameras, so a batch can mix camera counts and
    each request still gets only its own cameras' tokens."""
    submodule = Pi05ViTEncoderSubmodule(_TwoTokensPerImage(), Pi05Config(vit_image_size=4, num_cameras=3))
    requests = {"one": [torch.full((3, 4, 4), 0.25)], "two": [torch.full((3, 4, 4), 0.5), torch.zeros(3, 4, 4)]}
    inputs = [submodule.prepare_inputs("prefill", None, {"image_inputs": cams}) for cams in requests.values()]
    assert submodule.can_batch(None, inputs)
    engine_inputs = ModelInputsFromEngine(request_ids=list(requests), per_request_info={})
    pixels = submodule.preprocess("prefill", engine_inputs, inputs)["pixel_values"]
    outputs = submodule.forward_batched("prefill", engine_inputs, pixels)
    for rid, request_inputs in zip(requests, inputs, strict=True):
        submodule.postprocess(rid, None, outputs[rid], inputs=request_inputs)
    assert torch.equal(outputs["one"]["img_emb"][0], torch.tensor([[-0.5], [-0.5]]))
    assert torch.equal(outputs["two"]["img_emb"][0], torch.tensor([[0.0], [0.0], [-1.0], [-1.0]]))


def test_pi05_vision_letterboxes_each_camera_at_its_own_resolution():
    submodule = Pi05ViTEncoderSubmodule(torch.nn.Identity(), Pi05Config(vit_image_size=4, num_cameras=2))
    wide, tall = torch.full((3, 2, 4), 1.0), torch.full((3, 8, 4), 1.0)
    pixels = submodule.prepare_inputs("prefill", None, {"image_inputs": [wide, tall]}).tensor_inputs["pixel_values"]
    assert pixels.shape == (2, 3, 4, 4)
    assert torch.equal(pixels[0], submodule._prepare_one(wide)[0])
    assert torch.equal(pixels[1], submodule._prepare_one(tall)[0])


def test_pi05_vision_postprocess_keeps_the_images_its_inputs_name():
    """postprocess trims by the num_images prepare_inputs recorded, which the KV layout
    was counted for, and has no fallback to keeping every slot."""
    from mstar.model.submodule_base import NodeInputs

    submodule = Pi05ViTEncoderSubmodule(torch.nn.Identity(), Pi05Config(vit_image_size=4, num_cameras=3))
    emb = torch.arange(6.0).reshape(6, 1)  # two tokens per camera slot
    outputs = {"img_emb": [emb]}
    submodule.postprocess("r", None, outputs, inputs=NodeInputs(kwargs={"num_images": 2}))
    assert torch.equal(outputs["img_emb"][0], emb[:4])
    with pytest.raises(KeyError):
        submodule.postprocess("r", None, {"img_emb": [emb]}, inputs=NodeInputs())


def test_pi05_refuses_more_images_than_cameras_before_decoding():
    """The data worker checks file counts against max_input_files before it decodes
    any file, so a fourth image is a 400 rather than a failed SigLIP step."""
    from mstar.model.media_limits import check_file_counts

    model = _make_model()
    assert model.max_input_files() == {"image": model.config.num_cameras} == {"image": 3}
    check_file_counts({"image": 3}, model.max_input_files())
    with pytest.raises(ValueError, match="attaches 4 image files; this model takes at most 3"):
        check_file_counts({"image": 4}, model.max_input_files())


def test_pi05_prefix_scaling_follows_openpi():
    """openpi's and lerobot's embed_prefix: image tokens unscaled, language embeddings times sqrt(hidden)."""
    config = Pi05Config(hidden_size=16)
    embed = torch.nn.Embedding(10, 16)
    llm = Pi05LLMSubmodule(embed, torch.nn.Identity(), config)
    img = torch.randn(6, 16)
    ids = torch.tensor([1, 4, 7])
    with torch.no_grad():
        prefix = llm.prepare_inputs("prefill", None, {"img_emb": [img], "text_inputs": [ids]}).input_embeds
        assert torch.equal(prefix[:6], img)
        assert torch.allclose(prefix[6:], embed(ids) * 4.0)


def test_pi05_load_image_ships_uint8_with_unchanged_vit_input(tmp_path):
    """Cameras travel to the worker as uint8 and normalize to the same ViT
    input as the base class's float [0, 1] encoding."""
    from torchvision.io import write_png

    pixels = torch.arange(3 * 6 * 10, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(3, 6, 10)
    path = tmp_path / "cam.png"
    write_png(pixels, str(path))

    loaded = _make_model().load_image(str(path), "cpu").data
    assert loaded.dtype == torch.uint8
    assert torch.equal(loaded, pixels)

    submodule = Pi05ViTEncoderSubmodule(torch.nn.Identity(), Pi05Config(vit_image_size=8, num_cameras=1))
    from_uint8 = submodule._prepare_one(loaded.unsqueeze(0))
    from_float = submodule._prepare_one(loaded.unsqueeze(0).float() / 255.0)
    torch.testing.assert_close(from_uint8, from_float, rtol=0, atol=1e-6)


# ----------------------------------------------------------------------
# Graph structure
# ----------------------------------------------------------------------


def test_pi05_runs_two_graph_walks():
    assert set(_make_model().get_graph_walk_graphs()) == {
        Pi05Model.CHUNK_WALK,
        Pi05Model.ROLLOUT_WALK,
    }


def test_pi05_chunk_walk_is_vit_then_llm_then_action_expert():
    graphs = _make_model().get_graph_walk_graphs()
    walk = graphs[Pi05Model.CHUNK_WALK]
    assert isinstance(walk, Sequential)
    vit, llm, action = walk.sections
    assert (vit.name, llm.name, action.name) == ("vit_encoder", "LLM", "action_expert")
    assert [(e.next_node, e.name) for e in vit.outputs] == [("LLM", "img_emb")]
    # the robot state is part of text_inputs, per Pi0.5's prompt format
    assert set(llm.input_names) == {"img_emb", "text_inputs"}
    assert [(e.next_node, e.name) for e in llm.outputs] == [("action_expert", "prefix_done")]
    assert set(action.input_names) == {"prefix_done"}
    # the whole denoising loop runs inside this one step
    assert len(action.outputs) == 1
    out = action.outputs[0]
    assert out.next_node == EMIT_TO_CLIENT
    assert out.output_modality == "action"

    rollout_walk = graphs[Pi05Model.ROLLOUT_WALK]
    assert isinstance(rollout_walk, Sequential)
    r_action = rollout_walk.sections[-1]
    assert [(e.next_node, e.name, e.output_modality) for e in r_action.outputs] == [
        (EMIT_TO_CLIENT, "actions", "action"),
        (EMIT_TO_CLIENT, "rollout", "tensor"),
    ]


def test_pi05_kv_cache_config_matches_pi05_config():
    model = _make_model()
    kv_specs = [
        spec for spec in node_resources(model) if isinstance(spec, KVSpec)
    ]
    assert len(kv_specs) == 1
    assert kv_specs[0].nodes == {"LLM", "action_expert"}
    kv = kv_specs[0].config
    assert kv.num_layers == model.config.num_layers
    assert kv.num_kv_heads == model.config.num_kv_heads
    assert kv.head_dim == model.config.head_dim
    assert kv.num_qo_heads == model.config.num_qo_heads


@pytest.mark.parametrize("config_name", ["pi05.yaml", "pi05_droid.yaml", "pi05_libero.yaml"])
def test_pi05_deployments_pin_flashinfer_fa2(config_name):
    """The model keeps FlashInfer's "auto" kernel; the pi05 deployments pin
    FA2, and the override has to reach the LLM node's attention."""
    from mstar.engine.resources import AttentionSpec
    from mstar.engine.resources.spec import apply_yaml_overrides

    specs = node_resources(_make_model())
    attn = next(spec for spec in specs if isinstance(spec, AttentionSpec))
    assert attn.config.flashinfer_backend == "auto"
    apply_yaml_overrides(specs, yaml.safe_load((Path(CONFIG_PATH).parent / config_name).read_text()))
    assert attn.config.flashinfer_backend == "fa2"


# ----------------------------------------------------------------------
# Worker graph division using the YAML config
# ----------------------------------------------------------------------


def test_pi05_worker_graphs_from_yaml():
    model = _make_model()
    worker_graphs = model.get_worker_graphs(CONFIG_PATH)
    assert {tuple(sorted(wg.graph_walks)) for wg in worker_graphs} == {
        (Pi05Model.CHUNK_WALK,),
        (Pi05Model.ROLLOUT_WALK,),
    }


# ----------------------------------------------------------------------
# Walk plan
# ----------------------------------------------------------------------


def _pointer() -> TensorPointerInfo:
    return TensorPointerInfo(dims=[1], dtype=torch.float32, nbytes=0, address=0, stride=[], uuid=0,
                             source_session_id="", source_entity="")


def test_pi05_plan_refuses_a_request_without_images():
    # without the images the prefill could never run
    with pytest.raises(ValueError, match="image_inputs"):
        _make_model().walk_plan("default", ["text"], ["action"], {"text_inputs": [_pointer()]}, {})


def test_pi05_plan_is_one_chunk_walk():
    signals = {"image_inputs": [_pointer()], "text_inputs": [_pointer()]}
    plan = _make_model().walk_plan("default", ["image", "text"], ["action"], signals, {})
    assert [step.walk for step in plan] == [Pi05Model.CHUNK_WALK]


# ----------------------------------------------------------------------
# Postprocess
# ----------------------------------------------------------------------


def test_pi05_postprocess_action_returns_float32_bytes():
    model = _make_model()
    actions = torch.zeros(model.config.action_horizon, model.config.action_dim)
    result = model.postprocess(actions, modality="action")
    expected = (
        model.config.action_horizon * model.config.action_dim * 4
    )  # 4 bytes per float32
    assert isinstance(result, bytes)
    assert len(result) == expected


# ----------------------------------------------------------------------
# Flow matching helpers
# ----------------------------------------------------------------------


def test_sincos_timestep_embedding_shape_and_range():
    t = torch.tensor(0.5)
    dim = 16
    # The caller owns the frequency ladder and the output buffer (both are
    # preallocated once per submodule so the action-gen step is capturable).
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    emb = sincos_timestep_embedding(
        t, dim=dim, fraction=fraction, output_buffer=torch.empty(1, dim)
    )
    assert emb.shape == (1, dim)
    assert torch.all(emb.abs() <= 1.0 + 1e-6)


def test_euler_step_shapes():
    x = torch.zeros(50, 32)
    v = torch.ones(50, 32)
    out = euler_step(x, v, dt=-0.1)
    assert out.shape == (50, 32)
    assert torch.allclose(out, torch.full_like(out, -0.1))


def test_discretize_state_round_trip_within_bin():
    state = torch.linspace(-1.0, 1.0, steps=8)
    indices = discretize_state(state, num_bins=256)
    assert indices.dtype == torch.long
    assert indices.min().item() >= 0
    assert indices.max().item() <= 255
    # Endpoints should map to the extreme bins.
    assert indices[0].item() == 0
    assert indices[-1].item() == 255


# ----------------------------------------------------------------------
# Prompt formatting (matches lerobot's Pi05PrepareStateTokenizerProcessorStep)
# ----------------------------------------------------------------------


# what the data worker hands process_prompt for a one-camera request
_ONE_IMAGE = {"image_inputs": [torch.zeros(3, 4, 4)]}


class _StubTokenizer:
    """Captures the prompt string passed to encode_prompt for assertion."""

    def __init__(self):
        self.last_prompt: str | None = None

    def encode_prompt(self, prompt: str) -> torch.Tensor:
        self.last_prompt = prompt
        # Return a deterministic tensor of length 1; the test only inspects
        # last_prompt.
        return torch.tensor([0], dtype=torch.long)


def test_pi05_refuses_to_start_without_a_tokenizer(monkeypatch):
    """A served model that can't load a tokenizer must fail at load, not take
    the dummy-mode path and fail every request at ingest."""
    import transformers

    def unavailable(repo, **kwargs):
        raise OSError(f"{repo} is gated")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", unavailable)
    model = _make_model()
    model.skip_weight_loading = False
    with pytest.raises(ValueError, match="google/paligemma-3b-pt-224 is gated"):
        model._load_tokenizer()


def test_pi05_process_prompt_formats_state_into_text():
    """Pi05Model.process_prompt should produce the openpi-style template
    ``"Task: <text>, State: <bin0> <bin1> ... <bin31>;\\nAction: "`` and
    pass it as a SINGLE call to the tokenizer's encode_prompt. This matches
    ``lerobot/policies/pi05/processor_pi05.py::Pi05PrepareStateTokenizerProcessorStep``.
    """
    model = _make_model()
    stub = _StubTokenizer()
    model.tokenizer = stub

    state = torch.linspace(-1.0, 1.0, steps=4)  # 4 dims for the test
    result = model.process_prompt(
        prompt="pick up the\nblock",
        input_modalities=["image", "text"],
        output_modalities=["action"],
        tensors={"image_inputs": [torch.zeros(3, 4, 4)]},
        robot_state=state,
    ).new_input_tensors

    # Result is a single text_inputs entry — no separate state_inputs.
    assert set(result.keys()) == {"text_inputs"}
    assert stub.last_prompt is not None
    # Underscores in the task aren't expected here, but newlines are stripped.
    assert "pick up the block" in stub.last_prompt
    # State bins are integers in [0, 255]; check the format prefix/suffix.
    assert stub.last_prompt.startswith("Task: pick up the block, State: ")
    assert stub.last_prompt.endswith(";\nAction: ")
    # 4 state values -> 4 bin numbers, the first should be 0 and last 255.
    assert " 0 " in stub.last_prompt or stub.last_prompt.split("State: ", 1)[1].startswith("0 ")
    assert "255" in stub.last_prompt


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_pi05_process_prompt_refuses_a_non_finite_state(bad):
    """A NaN or inf joint reading would otherwise bin like an ordinary value
    (NaN and +inf as 255, -inf as -1): the request is refused, on every route."""
    model = _make_model()
    stub = _StubTokenizer()
    model.tokenizer = stub
    with pytest.raises(ValueError, match="robot_state must be finite"):
        model.process_prompt(
            prompt="pick up the block", input_modalities=["image", "text"], output_modalities=["action"],
            tensors=_ONE_IMAGE, robot_state=[0.1, bad, 0.3],
        )
    assert stub.last_prompt is None


def test_pi05_process_prompt_without_state_uses_plain_text():
    model = _make_model()
    stub = _StubTokenizer()
    model.tokenizer = stub
    result = model.process_prompt(
        prompt="hello world",
        input_modalities=["image", "text"],
        output_modalities=["action"],
        tensors={"image_inputs": [torch.zeros(3, 4, 4)]},
    ).new_input_tensors
    assert "text_inputs" in result
    assert stub.last_prompt == "hello world"


def test_discretize_state_matches_openpi_digitize():
    """openpi's PaligemmaTokenizer: np.digitize(state, linspace(-1, 1, 257)[:-1]) - 1,
    so -1 below the range, 255 at or above 1, and each bin edge starts its bin."""
    import numpy as np

    edges = np.linspace(-1, 1, 257)[:-1]
    values = np.concatenate([
        np.random.default_rng(0).uniform(-1.5, 1.5, 4096), edges, edges - 1e-12,
        [-1.0, 1.0, -1.0000001, 0.99999, 2.0],
    ])
    got = discretize_state(torch.from_numpy(values), num_bins=256)
    assert got.dtype == torch.long
    np.testing.assert_array_equal(got.numpy(), np.digitize(values, bins=edges) - 1)


def test_pi05_process_prompt_tokenizes_openpi_text():
    """The task keeps its case and the space after "Action:" stays, as openpi
    tokenizes the string it builds."""
    from types import SimpleNamespace

    from mstar.model.pi05.components.tokenization import Pi05Tokenizer

    seen = []

    def hf_tokenizer(text, add_special_tokens):
        seen.append(text)
        return SimpleNamespace(input_ids=[2, 7, 9])

    model = _make_model()
    model.tokenizer = Pi05Tokenizer(hf_tokenizer, model.config)
    result = model.process_prompt(
        "Put_the Cup\naway", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=[0.5, -1.2, 1.0],
    )
    assert seen == ["Task: Put the Cup away, State: 192 -1 255;\nAction: "]
    assert result.new_input_tensors["text_inputs"][0].tolist() == [2, 7, 9]
    # the KV layout's text span counts the tokens of that text
    assert result.metadata["state_layout"][LLM_KV]["main"].spans[1].length == 3


# ----------------------------------------------------------------------
# Deployment norm stats (openpi's quantile normalization)
# ----------------------------------------------------------------------

# A 3-dim robot in openpi's norm_stats.json layout; mean/std are there but unused.
_TINY_STATS = {
    "norm_stats": {
        "state": {"mean": [0.0, 0.0, 0.5], "std": [1.0, 1.0, 0.5],
                  "q01": [-0.8, -2.7, 0.0], "q99": [0.9, -0.45, 0.99]},
        "actions": {"mean": [0.0, 0.0], "std": [0.3, 0.3], "q01": [-0.45, 0.0], "q99": [0.44, 1.0]},
    }
}


def _openpi_state_bins(raw, q01, q99):
    """openpi: transforms.Normalize(use_quantiles=True), then PaligemmaTokenizer's np.digitize."""
    import numpy as np

    raw = np.asarray(raw, dtype=np.float64)
    q01, q99 = np.asarray(q01)[: raw.shape[-1]], np.asarray(q99)[: raw.shape[-1]]
    x = (raw - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    return (np.digitize(x, bins=np.linspace(-1, 1, 257)[:-1]) - 1).tolist()


def _model_with_stats(norm_stats):
    from mstar.model.pi05.components.normalization import load_norm_stats

    model = _make_model()
    model.norm_stats = load_norm_stats(norm_stats)
    model.tokenizer = _StubTokenizer()
    return model


def test_norm_stats_file_and_inline_mapping_agree(tmp_path):
    import json

    from mstar.model.pi05.components.normalization import load_norm_stats

    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps(_TINY_STATS))
    from_file = load_norm_stats(str(path))
    inline = load_norm_stats({k: {"q01": v["q01"], "q99": v["q99"]} for k, v in _TINY_STATS["norm_stats"].items()})
    for a, b in ((from_file.state, inline.state), (from_file.actions, inline.actions)):
        assert torch.equal(a.q01, b.q01) and torch.equal(a.q99, b.q99)
    assert from_file.state.q01.dtype == torch.float64
    assert load_norm_stats(None) is None
    assert load_norm_stats({"state": _TINY_STATS["norm_stats"]["state"]}).actions is None


@pytest.mark.parametrize("bad", [
    {}, {"states": {"q01": [0.0], "q99": [1.0]}}, {"state": {"mean": [0.0], "std": [1.0]}},
    {"state": {"q01": [0.0, 1.0], "q99": [1.0]}}, {"actions": {"q01": [], "q99": []}},
])
def test_norm_stats_rejects_specs_it_cannot_apply(bad):
    from mstar.model.pi05.components.normalization import load_norm_stats

    with pytest.raises(ValueError):
        load_norm_stats(bad)


def test_pi05_process_prompt_normalizes_raw_state_like_openpi():
    import numpy as np

    model = _model_with_stats(_TINY_STATS)
    stats = _TINY_STATS["norm_stats"]["state"]
    rng = np.random.default_rng(0)
    for raw in ([0.1, -1.0, 0.5], [0.95, -2.9, 0.0], *rng.uniform(-3, 3, size=(32, 3)).tolist(), [0.3, -1.2]):
        model.process_prompt("pick up the cup", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=raw)
        bins = model.tokenizer.last_prompt.split("State: ", 1)[1].split(";", 1)[0].split()
        assert [int(b) for b in bins] == _openpi_state_bins(raw, stats["q01"], stats["q99"])


def test_pi05_process_prompt_rejects_state_wider_than_norm_stats():
    model = _model_with_stats(_TINY_STATS)
    with pytest.raises(ValueError, match="robot_state has 4 values"):
        model.process_prompt(
            "pick up the cup", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=[0.0] * 4,
        )


def test_pi05_postprocess_unnormalizes_the_dims_the_action_stats_cover():
    import numpy as np

    model = _model_with_stats(_TINY_STATS)
    actions = torch.rand(model.config.action_horizon, model.config.action_dim) * 2 - 1
    out = np.frombuffer(model.postprocess(actions, modality="action"), dtype=np.float32).reshape(actions.shape)
    q01 = np.asarray(_TINY_STATS["norm_stats"]["actions"]["q01"])
    q99 = np.asarray(_TINY_STATS["norm_stats"]["actions"]["q99"])
    a = actions.numpy().astype(np.float64)
    np.testing.assert_allclose(out[:, :2], (a[:, :2] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(out[:, 2:], actions.numpy()[:, 2:])


def test_pi05_without_norm_stats_bins_state_and_returns_actions_as_given():
    model = _make_model()
    model.tokenizer = _StubTokenizer()
    model.process_prompt("pick up the cup", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=[0.5, -0.25])
    assert model.tokenizer.last_prompt == "Task: pick up the cup, State: 192 96;\nAction: "
    actions = torch.rand(model.config.action_horizon, model.config.action_dim)
    assert model.postprocess(actions, modality="action") == actions.numpy().tobytes()


def test_pi05_norm_stats_come_from_model_kwargs(tmp_path):
    """The serving config's model_kwargs reach Pi05Config and are parsed at startup."""
    import json

    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps(_TINY_STATS))
    model = Pi05Model("unused", skip_weight_loading=True, norm_stats=str(path))
    assert model.norm_stats.state.q01.tolist() == [-0.8, -2.7, 0.0]
    with pytest.raises(FileNotFoundError):
        Pi05Model("unused", skip_weight_loading=True, norm_stats=str(tmp_path / "missing.json"))


def _openpi_padded(stats: dict, width: int = 32) -> dict:
    """openpi's norm_stats.json pads every entry to the model width with zeros."""
    pad = lambda v: list(v) + [0.0] * (width - len(v))  # noqa: E731
    return {"norm_stats": {k: {q: pad(v[q]) for q in ("q01", "q99")} for k, v in stats.items()}}


def test_norm_stats_file_padded_like_openpi_covers_only_the_robot_dims(tmp_path):
    """openpi's own norm_stats.json has q01 == q99 == 0 past the robot's dims, so a
    32-value padded state is refused as it is with the inline stats, and the reply's
    padding dims pass through either way."""
    import json

    import numpy as np

    from mstar.model.pi05.components.normalization import load_norm_stats

    inline = {k: {q: v[q] for q in ("q01", "q99")} for k, v in _TINY_STATS["norm_stats"].items()}
    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps(_openpi_padded(inline)))
    from_file, from_inline = load_norm_stats(str(path)), load_norm_stats(inline)
    for a, b in ((from_file.state, from_inline.state), (from_file.actions, from_inline.actions)):
        assert torch.equal(a.q01, b.q01) and torch.equal(a.q99, b.q99)

    for spec in (str(path), inline):
        model = _model_with_stats(spec)
        with pytest.raises(ValueError, match="robot_state has 32 values"):
            model.process_prompt("pick", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=[0.1] * 32)
        model.process_prompt("pick", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=[0.1, -1.0, 0.5])
        bins = model.tokenizer.last_prompt.split("State: ", 1)[1].split(";", 1)[0].split()
        assert len(bins) == 3
        actions = torch.rand(model.config.action_horizon, model.config.action_dim) * 2 - 1
        out = np.frombuffer(model.postprocess(actions, modality="action"), dtype=np.float32).reshape(actions.shape)
        np.testing.assert_array_equal(out[:, 2:], actions.numpy()[:, 2:])


def test_norm_stats_file_with_no_robot_dims_is_refused(tmp_path):
    import json

    from mstar.model.pi05.components.normalization import load_norm_stats

    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps({"norm_stats": {"state": {"q01": [0.0, 0.0], "q99": [0.0, 0.0]}}}))
    with pytest.raises(ValueError, match="q01 equals q99 in every dim"):
        load_norm_stats(str(path))


def test_inline_norm_stats_keep_a_joint_whose_q01_equals_q99(tmp_path):
    """Only an openpi norm_stats.json is trimmed. Inline stats are the robot's own, so a
    last joint with q01 == q99 still counts: the full state is not a 400, and that
    joint's action goes through the stats."""
    import json

    import numpy as np

    from mstar.model.pi05.components.normalization import load_norm_stats

    stats = {"state": {"q01": [-1.0, 0.5], "q99": [1.0, 0.5]}, "actions": {"q01": [-0.5, 0.25], "q99": [0.5, 0.25]}}
    inline = load_norm_stats(stats)
    assert inline.state.q01.numel() == inline.actions.q01.numel() == 2
    model = _model_with_stats(stats)
    model.process_prompt("pick", ["image", "text"], ["action"], tensors=_ONE_IMAGE, robot_state=[0.0, 0.5])
    bins = model.tokenizer.last_prompt.split("State: ", 1)[1].split(";", 1)[0].split()
    assert [int(b) for b in bins] == _openpi_state_bins([0.0, 0.5], [-1.0, 0.5], [1.0, 0.5])
    actions = torch.zeros(model.config.action_horizon, model.config.action_dim)
    out = np.frombuffer(model.postprocess(actions, modality="action"), dtype=np.float32).reshape(actions.shape)
    np.testing.assert_allclose(out[:, 1], 0.25, atol=1e-6)  # through the stats, not passed through as 0

    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps({"norm_stats": stats}))
    assert load_norm_stats(str(path)).state.q01.numel() == 1  # in a file it is openpi's padding


def test_load_pi05_config_takes_the_action_horizon_from_lerobot_chunk_size():
    from mstar.model.pi05.config import load_pi05_config

    # the scalar keys of lerobot/pi05_droid's config.json that touch the action chunk
    cfg = load_pi05_config({"type": "pi05", "chunk_size": 15, "n_action_steps": 15, "max_action_dim": 32,
                            "max_state_dim": 32, "num_inference_steps": 10, "dtype": "float32"})
    assert (cfg.action_horizon, cfg.action_dim, cfg.num_flow_steps) == (15, 32, 10)
    assert load_pi05_config({"chunk_size": 50}).action_horizon == 50


def _unloaded_model(model_path_hf: str, overrides: dict) -> Pi05Model:
    model = object.__new__(Pi05Model)
    model.model_path_hf, model.cache_dir, model.skip_weight_loading = model_path_hf, None, False
    model._yaml_config_overrides = dict(overrides)
    return model


def test_pi05_droid_yaml_takes_its_horizon_from_the_checkpoint_config(tmp_path, monkeypatch):
    """configs/pi05_droid.yaml sets no action_horizon: lerobot/pi05_droid's config.json
    says chunk_size 15, and a config.json that cannot be read stops the server rather
    than leaving it on the default 50 steps."""
    import json

    import huggingface_hub
    import yaml

    kwargs = yaml.safe_load((Path(CONFIG_PATH).parent / "pi05_droid.yaml").read_text())["model_kwargs"]
    assert "action_horizon" not in kwargs
    repo = kwargs.pop("model_path_hf")
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({"type": "pi05", "chunk_size": 15, "n_action_steps": 15}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, filename, cache_dir=None: str(config_json))
    cfg = _unloaded_model(repo, kwargs)._load_config()
    assert (cfg.action_horizon, cfg.num_cameras) == (15, 2)

    def offline(repo_id, filename, cache_dir=None):
        raise OSError("not in the cache")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(RuntimeError, match="config.json of lerobot/pi05_droid"):
        _unloaded_model(repo, kwargs)._load_config()


@pytest.mark.parametrize("num_images", [1, 2, 3])
def test_pi05_layout_counts_the_cameras_the_request_sent(num_images):
    """The ViT drops the tokens of empty camera slots, so the prefix the KV layout
    declares holds 256 image tokens per camera the request sent."""
    from mstar.model.pi05.config import LLM_KV

    model = _make_model()
    model.tokenizer = _StubTokenizer()
    out = model.process_prompt(
        prompt="pick", input_modalities=["image", "text"], output_modalities=["action"],
        tensors={"image_inputs": [torch.zeros(3, 4, 4)] * num_images},
    )
    image_span, text_span = out.metadata["state_layout"][LLM_KV]["main"].spans
    assert (image_span.length, image_span.advance) == (num_images * 256, num_images * 256)
    assert text_span.length == 1


def test_pi05_refuses_a_request_without_images():
    model = _make_model()
    model.tokenizer = _StubTokenizer()
    with pytest.raises(ValueError, match="at least one camera image"):
        model.process_prompt(prompt="pick", input_modalities=["text"], output_modalities=["action"], tensors={})


# ----------------------------------------------------------------------
# Lerobot -> mstar weight remap (pure-function unit tests)
# ----------------------------------------------------------------------


def test_lerobot_remap_routes_keys_to_llm_wrapper_paths():
    """Verify that ``Pi05Model._lerobot_remap`` translates each LLM-side
    lerobot key to the matching parameter path on the LLM weight container.
    """

    model = Pi05Model.__new__(Pi05Model)  # bypass __init__ — pure-method test
    remap = model._lerobot_remap

    pali = "paligemma_with_expert.paligemma.model"
    ge = "paligemma_with_expert.gemma_expert.model"

    # PaliGemma lm_head -> tied embed_tokens
    assert remap("paligemma_with_expert.paligemma.lm_head.weight") == "embed_tokens.weight"

    # PaliGemma transformer: language_model.* prefix stripped, routed to paligemma.*
    assert remap(f"{pali}.language_model.norm.weight") == "paligemma.norm.weight"
    assert remap(f"{pali}.language_model.layers.0.self_attn.q_proj.weight") == \
        "paligemma.layers.0.self_attn.q_proj.weight"
    assert remap(f"{pali}.language_model.layers.0.mlp.gate_proj.weight") == \
        "paligemma.layers.0.mlp.gate_proj.weight"

    # Vision tower / connector live on the vit_encoder submodule; the LLM
    # remap drops them so _extract_siglip_state_dict can pick them up.
    assert remap(f"{pali}.vision_tower.vision_model.embeddings.patch_embedding.weight") is None
    assert remap(f"{pali}.multi_modal_projector.linear.weight") is None

    # Gemma expert transformer routed to action_expert.*
    assert remap(f"{ge}.layers.0.self_attn.q_proj.weight") == \
        "action_expert.layers.0.self_attn.q_proj.weight"
    assert remap(f"{ge}.layers.0.input_layernorm.dense.weight") == \
        "action_expert.layers.0.input_layernorm.dense.weight"
    assert remap(f"{ge}.norm.dense.bias") == "action_expert.norm.dense.bias"

    # gemma_expert.lm_head is intentionally dropped
    assert remap("paligemma_with_expert.gemma_expert.lm_head.weight") is None

    # Top-level wrappers — names pass through unchanged
    assert remap("action_in_proj.weight") == "action_in_proj.weight"
    assert remap("action_in_proj.bias") == "action_in_proj.bias"
    assert remap("action_out_proj.weight") == "action_out_proj.weight"

    # time_mlp_in/out -> time_mlp.linear_in/out
    assert remap("time_mlp_in.weight") == "time_mlp.linear_in.weight"
    assert remap("time_mlp_in.bias") == "time_mlp.linear_in.bias"
    assert remap("time_mlp_out.weight") == "time_mlp.linear_out.weight"
    assert remap("time_mlp_out.bias") == "time_mlp.linear_out.bias"

    # Unknown keys are dropped
    assert remap("totally.unknown.key") is None


# ----------------------------------------------------------------------
# generation-input contract
# ----------------------------------------------------------------------


def test_pi05_request_kwargs_match_supported_contract():
    model = _make_model()
    # flow steps come from deployment YAML; request kwargs cover state, mask, prompt IDs, and rollout
    assert model.request_kwargs() == {
        "robot_state",
        "camera_mask",
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "rollout",
    }
    assert set(Pi05Model.PREPROCESS_ONLY_KWARGS) == {
        "robot_state",
        "camera_mask",
        "tokenized_prompt",
        "tokenized_prompt_mask",
    }


@pytest.mark.parametrize("state", [
    "0.1 0.2",
    [0.1, "0.2"],
    [True, 0.0],
    [[0.1, 0.2]],
    [],
    [0.0] * 33,
    [float("nan")],
    {"a": 1},
])
def test_pi05_bad_robot_state_is_a_400(state):
    model = _make_model()
    model.tokenizer = _StubTokenizer()
    with pytest.raises(ValueError, match="robot_state"):
        model.process_prompt(
            prompt="pick", input_modalities=["image", "text"], output_modalities=["action"], robot_state=state,
        )


def test_pi05_out_of_range_state_bins_as_openpi_does():
    model = _make_model()
    stub = _StubTokenizer()
    model.tokenizer = stub
    model.process_prompt(
        prompt="pick", input_modalities=["image", "text"], output_modalities=["action"],
        tensors=_ONE_IMAGE, robot_state=[-5.0, 0, 5.0] + [0.5] * 29,
    )
    # below -1 is bin -1 and at or above 1 the last bin (`discretize_state`)
    assert stub.last_prompt.split("State: ", 1)[1].startswith("-1 128 255 192 ")


@pytest.mark.parametrize("policy_saved", [False, True])
def test_lerobot_checkpoint_keys_with_and_without_policy_prefix(tmp_path, policy_saved):
    """lerobot/pi05_droid is a saved PI05Policy: every key sits under ``model.`` and
    PaliGemma's input embedding is stored next to the lm_head it is tied to.
    It must load the same way as lerobot/pi05_base, which has neither."""
    from safetensors.torch import save_file

    lm_head = torch.randn(8, 4)
    base = {
        "paligemma_with_expert.paligemma.lm_head.weight": lm_head,
        "paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.up_proj.weight": torch.randn(4, 4),
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model.post_layernorm.weight": torch.randn(4),
        "paligemma_with_expert.gemma_expert.model.norm.dense.weight": torch.randn(4),
        "action_in_proj.weight": torch.randn(4, 2),
        "time_mlp_in.bias": torch.randn(4),
    }
    saved = dict(base)
    if policy_saved:
        saved = {"model." + k: v for k, v in base.items()}
        saved["model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"] = lm_head.clone()
    save_file(saved, str(tmp_path / "model.safetensors"))

    model = Pi05Model.__new__(Pi05Model)  # bypass __init__: no config or tokenizer download
    model._repo_dir = tmp_path
    model._lerobot_flat = None
    flat = model._ensure_lerobot_flat()

    assert flat.keys() == base.keys()
    assert all(torch.equal(flat[k], v) for k, v in base.items())
    assert model._lerobot_remap("paligemma_with_expert.paligemma.lm_head.weight") == "embed_tokens.weight"
    assert model._lerobot_remap("time_mlp_in.bias") == "time_mlp.linear_in.bias"


def test_pi05_droid_config_serves_the_droid_checkpoint_with_its_stats():
    import yaml

    cfg = yaml.safe_load(Path(CONFIG_PATH).with_name("pi05_droid.yaml").read_text())
    model = Pi05Model(skip_weight_loading=True, **cfg["model_kwargs"])
    assert model.model_path_hf == "lerobot/pi05_droid"
    # the 15-step horizon comes from the checkpoint's config.json, which dummy mode skips
    assert model.config.num_cameras == 2
    # 7 joint positions + gripper for the state, 7 joint velocities + gripper for the actions
    assert model.norm_stats.state.q01.numel() == model.norm_stats.state.q99.numel() == 8
    assert model.norm_stats.actions.q01.numel() == model.norm_stats.actions.q99.numel() == 8


def test_pi05_prefill_buckets_hold_whole_requests():
    """Three 256-token cameras and a 200-token prompt make a 968-token prefix. Each
    captured batch size gets a bucket for that many whole prefixes, and none longer."""
    capture = Pi05LLMSubmodule(None, None, _make_model().config).get_accelerator_graph_configs(torch.device("cpu"))[0]
    assert capture.get_total_tokens(1) == [512, 968]
    assert capture.get_total_tokens(2) == [512, 968, 1936]
    assert capture.get_total_tokens(4) == [512, 968, 1936, 3872]


@pytest.mark.parametrize("action_ranks", [[0], [1]])
def test_pi05_refuses_experts_in_separate_node_groups(action_ranks):
    # on rank 1 the action expert would read an empty KV cache; on rank 0 it would
    # share the cache, but its step would go through the conductor after the prefix
    groups = [{"node_names": ["LLM"], "ranks": [0]}, {"node_names": ["action_expert"], "ranks": action_ranks}]
    with pytest.raises(ValueError, match="one entry"):
        _make_model().validate_config_yaml({"node_groups": groups}, "pi05.yaml")


def test_pi05_shipped_configs_keep_the_experts_together():
    for name in ("pi05.yaml", "pi05_droid.yaml", "pi05_libero.yaml"):
        groups = yaml.safe_load((Path(CONFIG_PATH).parent / name).read_text())["node_groups"]
        assert any({"LLM", "action_expert"} <= set(group["node_names"]) for group in groups)


class _PassThroughExpert(torch.nn.Module):
    """Returns the action tokens unchanged and records, per Euler step, the row each
    adaRMS norm would read from the modulations it is handed."""

    modulations = Pi05ActionExpert.modulations

    def __init__(self, hidden: int, num_layers: int = 2):
        super().__init__()

        def norm(slot):
            return Pi05AdaRMSNorm(hidden, cond_dim=hidden, eps=1e-6, slot=slot)

        self.layers = torch.nn.ModuleList(
            torch.nn.ModuleDict({"input_layernorm": norm(0), "post_attention_layernorm": norm(1)})
            for _ in range(num_layers)
        )
        self.norm = norm(0)
        for module in self.modules():
            if isinstance(module, Pi05AdaRMSNorm):
                torch.nn.init.normal_(module.dense.weight, std=0.1)
                torch.nn.init.normal_(module.dense.bias, std=0.1)
        self.read: list[dict[Pi05AdaRMSNorm, torch.Tensor]] = []

    def forward(self, query_sequence, layer_modulations, final_modulation):
        rows = {self.norm: final_modulation[self.norm.slot]}
        for layer, block in zip(self.layers, layer_modulations, strict=True):
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                rows[norm] = block[norm.slot]
        self.read.append(rows)
        return query_sequence


def _action_submodule(velocity_scale: float = 0.5) -> Pi05ActionSubmodule:
    """An action expert node whose velocity is ``velocity_scale`` times the actions."""
    config = Pi05Config(action_hidden_size=16, action_horizon=3, action_dim=4)
    hidden, dim = config.action_hidden_size, config.action_dim
    action_in_proj = torch.nn.Linear(dim, hidden, bias=False)
    action_out_proj = torch.nn.Linear(hidden, dim, bias=False)
    with torch.no_grad():
        action_in_proj.weight.copy_(torch.eye(hidden, dim))
        action_out_proj.weight.copy_(velocity_scale * torch.eye(dim, hidden))
    return Pi05ActionSubmodule(_PassThroughExpert(hidden), action_in_proj, action_out_proj, Pi05TimeMLP(hidden), config)


@torch.no_grad()
def test_pi05_each_euler_step_conditions_every_norm_on_its_own_time():
    """The loop maps the adaRMS condition of every step before the first. Step ``k``
    runs at t = 1 - k/n, where each norm reads ``dense(time_mlp(sincos(t)))`` through
    its own dense layer."""
    torch.manual_seed(0)
    action = _action_submodule()
    config, fraction = action.config, action._get_timestep_emb_fraction()
    action._denoise(torch.randn(config.action_horizon, config.action_dim), fraction=fraction)
    read = action.action_expert.read
    assert len(read) == config.num_flow_steps
    for k, rows in enumerate(read):
        t = torch.tensor([1.0 - k / config.num_flow_steps])
        time_emb = sincos_timestep_embedding(
            t, dim=config.action_hidden_size, fraction=fraction,
            output_buffer=torch.empty(1, config.action_hidden_size),
            min_period=config.timestep_min_period, max_period=config.timestep_max_period,
        )
        cond = action.time_mlp(time_emb)
        for norm, row in rows.items():
            torch.testing.assert_close(
                row, norm.dense(cond)[0], msg=f"step {k}: a norm read another step's or another norm's modulation",
            )


@torch.no_grad()
def test_pi05_denoising_takes_num_flow_steps_euler_steps_toward_t_0():
    """With a velocity of 0.5 x, ten steps of dt = -1/10 scale the noise by 0.95^10."""
    action = _action_submodule(velocity_scale=0.5)
    config = action.config
    noise = torch.randn(config.action_horizon, config.action_dim)
    actions = action._denoise(noise, fraction=action._get_timestep_emb_fraction())
    torch.testing.assert_close(
        actions, noise * (1 - 0.5 / config.num_flow_steps) ** config.num_flow_steps,
        msg="the loop took another number of steps, or stepped away from t=0",
    )


@torch.no_grad()
def test_pi05_denoises_an_eager_batch_past_the_capture_sizes():
    """A batch one past the largest captured one runs eagerly. The time embedding has a row per
    Euler step rather than per request, so no buffer is sized to the captured batches."""
    action = _action_submodule(velocity_scale=0.5)
    config = action.config
    noise = torch.randn((max(action.ACTION_GEN_CAPTURE_BATCH_SIZES) + 1) * config.action_horizon, config.action_dim)
    actions = action._denoise(noise, fraction=action._get_timestep_emb_fraction())
    torch.testing.assert_close(actions, noise * (1 - 0.5 / config.num_flow_steps) ** config.num_flow_steps)


# ----------------------------------------------------------------------
# Feature #1: Camera mask (camera_mask)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("camera_mask", "kept_vals"),
    [
        ([True, True, False], [0.25, 0.5]),
        ([True, False, True], [0.25, 1.0]),
        ([False, True, True], [0.5, 1.0]),
        ([False, True, False], [0.5]),
    ],
)
def test_pi05_vision_camera_mask_fills_masked_slots_and_drops_tokens(camera_mask, kept_vals):
    submodule = Pi05ViTEncoderSubmodule(_TwoTokensPerImage(), Pi05Config(vit_image_size=4, num_cameras=3))
    cameras = [torch.full((3, 4, 4), v) for v in (0.25, 0.5, 1.0)]
    inputs = submodule.prepare_inputs("prefill", None, {"image_inputs": cameras}, camera_mask=camera_mask)
    pixels = inputs.tensor_inputs["pixel_values"]
    assert pixels.shape == (3, 3, 4, 4)
    for i, keep in enumerate(camera_mask):
        if keep:
            torch.testing.assert_close(pixels[i], cameras[i] * 2 - 1)
        else:
            assert pixels[i].eq(-1.0).all()

    batch_pixels = submodule.preprocess("prefill", None, [inputs])["pixel_values"]
    outputs = submodule.forward("prefill", None, batch_pixels)
    submodule.postprocess("r", None, outputs, inputs=inputs)
    expected = torch.tensor([[v * 2 - 1] * 2 for v in kept_vals]).reshape(-1, 1)
    assert torch.equal(outputs["img_emb"][0], expected)


def test_pi05_vision_camera_mask_fewer_images_and_mixed_batch():
    from mstar.conductor.request_info import CurrentForwardPassInfo

    submodule = Pi05ViTEncoderSubmodule(_TwoTokensPerImage(), Pi05Config(vit_image_size=4, num_cameras=3))
    cams_a = [torch.full((3, 4, 4), v) for v in (0.25, 0.5, 1.0)]
    cams_b = [torch.full((3, 4, 4), v) for v in (0.1, 0.8)]
    fwd_a = CurrentForwardPassInfo(
        "a", Pi05Model.CHUNK_WALK, 0, 1, 1, step_metadata={"camera_mask": [True, False, True]}
    )
    fwd_b = CurrentForwardPassInfo(
        "b", Pi05Model.CHUNK_WALK, 0, 2, 1, step_metadata={"camera_mask": [False, True]}
    )

    inp_a = submodule.prepare_inputs(Pi05Model.CHUNK_WALK, fwd_a, {"image_inputs": cams_a})
    inp_b = submodule.prepare_inputs(Pi05Model.CHUNK_WALK, fwd_b, {"image_inputs": cams_b})
    assert submodule.can_batch(None, [inp_a, inp_b])
    engine_inputs = ModelInputsFromEngine(request_ids=["a", "b"], per_request_info={"a": fwd_a, "b": fwd_b})
    pixels = submodule.preprocess(Pi05Model.CHUNK_WALK, engine_inputs, [inp_a, inp_b])["pixel_values"]
    outputs = submodule.forward_batched(Pi05Model.CHUNK_WALK, engine_inputs, pixels)
    submodule.postprocess("a", fwd_a, outputs["a"], inputs=inp_a)
    submodule.postprocess("b", fwd_b, outputs["b"], inputs=inp_b)

    torch.testing.assert_close(outputs["a"]["img_emb"][0], torch.tensor([[-0.5], [-0.5], [1.0], [1.0]]))
    torch.testing.assert_close(outputs["b"]["img_emb"][0], torch.tensor([[0.6], [0.6]]))


@pytest.mark.parametrize(
    "mask_factory",
    [
        lambda: [True, True, False],
        lambda: (1, 0, 1),
        lambda: __import__("numpy").array([True, False, True]),
        lambda: __import__("numpy").array([0, 1, 1], dtype="int32"),
        lambda: torch.tensor([True, True, False]),
        lambda: torch.tensor([1, 0, 0], dtype=torch.int64),
    ],
)
def test_pi05_process_prompt_and_walk_plan_camera_mask_forms(mask_factory):
    model = _make_model()
    model.tokenizer = _StubTokenizer()
    mask_in = mask_factory()
    out = model.process_prompt(
        "pick", ["image", "text"], ["action"],
        tensors={"image_inputs": [torch.zeros(3, 4, 4)] * 3},
        camera_mask=mask_in,
    )
    expected_mask = [bool(x) for x in (mask_in.tolist() if hasattr(mask_in, "tolist") else mask_in)]
    active = sum(expected_mask)
    image_span, text_span = out.metadata["state_layout"][LLM_KV]["main"].spans
    assert (image_span.length, image_span.advance) == (active * 256, active * 256)
    assert text_span.length == 1
    assert out.metadata["active_camera_mask"] == expected_mask

    plan = model.walk_plan(
        "default", ["image", "text"], ["action"],
        {"image_inputs": [_pointer()], "text_inputs": [_pointer()]},
        {"active_camera_mask": out.metadata["active_camera_mask"]},
    )
    assert [step.walk for step in plan] == [Pi05Model.CHUNK_WALK]
    assert plan[0].step_metadata == {"camera_mask": expected_mask}


@pytest.mark.parametrize(
    "bad_mask",
    [
        [True, False],
        [True, False, True, True],
        [False, False, False],
        [[True, False, True]],
        [1.0, 0.0, 1.0],
        ["1", "0", "1"],
        [2, 0, 1],
        [-1, 1, 1],
        [None, True, True],
        "101",
        torch.tensor([1.0, 0.0, 1.0]),
        torch.tensor([2, 0, 1]),
        torch.tensor([[True, False, True]]),
    ],
)
def test_pi05_process_prompt_rejects_invalid_camera_mask(bad_mask):
    model = _make_model()
    model.tokenizer = _StubTokenizer()
    with pytest.raises(ValueError, match="camera_mask"):
        model.process_prompt(
            "pick", ["image", "text"], ["action"],
            tensors={"image_inputs": [torch.zeros(3, 4, 4)] * 3},
            camera_mask=bad_mask,
        )


# ----------------------------------------------------------------------
# Feature #2: Pre-tokenized prompt IDs (tokenized_prompt, tokenized_prompt_mask)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("use_tokenizer", [False, True])
@pytest.mark.parametrize(
    ("ids_factory", "mask_factory", "expected_ids"),
    [
        (lambda: [2, 10, 20, 108], None, [2, 10, 20, 108]),
        (lambda: (5, 6, 7), [True, True, False], [5, 6]),
        (
            lambda: __import__("numpy").array([9, 8, 7, 0], dtype="int32"),
            lambda: __import__("numpy").array([1, 1, 0, 0], dtype="int64"),
            [9, 8],
        ),
        (
            lambda: torch.tensor([11, 22, 33, 999999], dtype=torch.int32),
            lambda: torch.tensor([True, True, True, False]),
            [11, 22, 33],
        ),
    ],
)
def test_pi05_process_prompt_accepts_tokenized_prompt_and_skips_tokenizer(
    use_tokenizer, ids_factory, mask_factory, expected_ids
):
    model = _make_model()
    stub = _StubTokenizer()
    model.tokenizer = stub if use_tokenizer else None

    ids_in = ids_factory()
    mask_in = mask_factory() if callable(mask_factory) else mask_factory
    out = model.process_prompt(
        prompt=None,
        input_modalities=["image", "text"],
        output_modalities=["action"],
        tensors={"image_inputs": [torch.zeros(3, 4, 4)] * 2},
        tokenized_prompt=ids_in,
        tokenized_prompt_mask=mask_in,
        robot_state=[0.1, -0.2, 0.3],
    )
    assert stub.last_prompt is None
    got_ids = out.new_input_tensors["text_inputs"][0]
    assert got_ids.dtype == torch.long
    assert got_ids.tolist() == expected_ids
    image_span, text_span = out.metadata["state_layout"][LLM_KV]["main"].spans
    assert image_span.length == 2 * 256
    assert text_span.length == len(expected_ids)


@pytest.mark.parametrize(
    ("bad_ids", "bad_mask"),
    [
        ([], None),
        ([[1, 2]], None),
        ([True, False], None),
        (torch.tensor([True, False]), None),
        (torch.tensor([1.0, 2.0]), None),
        ([1.0, 2.0], None),
        (["1", "2"], None),
        ([-1, 5], None),
        ([257152, 5], None),
        (list(range(201)), None),
        (None, [True, False]),
        ([1, 2, 3], [True, True]),
        ([1, 2, 3], [False, False, False]),
        ([1, 2, 3], [False, True, True]),
        ([1, 2, 3], [True, False, True]),
        ([1, 2, 3], [1.0, 1.0, 0.0]),
        ([1, 2, 3], [2, 1, 0]),
    ],
)
def test_pi05_process_prompt_rejects_invalid_tokenized_prompt(bad_ids, bad_mask):
    model = _make_model()
    with pytest.raises(ValueError):
        model.process_prompt(
            prompt=None,
            input_modalities=["image", "text"],
            output_modalities=["action"],
            tensors={"image_inputs": [torch.zeros(3, 4, 4)]},
            tokenized_prompt=bad_ids,
            tokenized_prompt_mask=bad_mask,
        )


def test_pi05_process_prompt_rejects_prefix_exceeding_max_position_embeddings():
    model = _make_model()
    model.config.max_position_embeddings = 300
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model.process_prompt(
            prompt="",
            input_modalities=["image", "text"],
            output_modalities=["action"],
            tensors={"image_inputs": [torch.zeros(3, 4, 4)]},
            tokenized_prompt=list(range(50)),  # 256 + 50 = 306 > 300
        )


# ----------------------------------------------------------------------
# Feature #3: LIBERO config and missing-config.json fallback
# ----------------------------------------------------------------------


def test_pi05_libero_config_constructs_pinned_model():
    cfg = yaml.safe_load(Path(CONFIG_PATH).with_name("pi05_libero.yaml").read_text())
    model = Pi05Model(skip_weight_loading=True, **cfg["model_kwargs"])
    assert model.model_path_hf == "RLinf/RLinf-Pi05-LIBERO-SFT"
    assert model.config.action_horizon == 10
    assert model.config.num_flow_steps == 3
    assert model.config.num_cameras == 3
    assert model.norm_stats is None


def test_pi05_load_config_fallback_for_missing_config_json_only_when_horizon_pinned(tmp_path, monkeypatch):
    import json

    import httpx
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

    libero_kwargs = yaml.safe_load(Path(CONFIG_PATH).with_name("pi05_libero.yaml").read_text())["model_kwargs"]
    repo = libero_kwargs.pop("model_path_hf")

    # Local directory without config.json succeeds when action_horizon is pinned.
    local_dir = tmp_path / "local_libero"
    local_dir.mkdir()
    cfg = _unloaded_model(str(local_dir), libero_kwargs)._load_config()
    assert (cfg.action_horizon, cfg.num_flow_steps, cfg.num_cameras) == (10, 3, 3)

    # Local directory without config.json still refuses when action_horizon is not pinned.
    unpinned = {k: v for k, v in libero_kwargs.items() if k != "action_horizon"}
    with pytest.raises(RuntimeError, match="config.json"):
        _unloaded_model(str(local_dir), unpinned)._load_config()

    # Local directory with config.json reads it and overlays YAML overrides.
    (local_dir / "config.json").write_text(json.dumps({"chunk_size": 50, "num_flow_steps": 10}))
    cfg_local = _unloaded_model(str(local_dir), libero_kwargs)._load_config()
    assert (cfg_local.action_horizon, cfg_local.num_flow_steps) == (10, 3)

    # _ensure_repo returns local directory directly without snapshot_download.
    model = _unloaded_model(str(local_dir), libero_kwargs)
    model._repo_dir = None
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **kw: (_ for _ in ()).throw(AssertionError("snapshot_download must not be called")),
    )
    assert model._ensure_repo() == local_dir

    # HF missing config.json errors (not uncached offline misses) fall back when action_horizon is pinned.
    resp_404 = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/test"))
    for exc in (
        EntryNotFoundError("missing"),
        FileNotFoundError("missing"),
        HfHubHTTPError("404", response=resp_404),
    ):
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, _e=exc, **kw: (_ for _ in ()).throw(_e))
        cfg_fb = _unloaded_model(repo, libero_kwargs)._load_config()
        assert (cfg_fb.action_horizon, cfg_fb.num_flow_steps, cfg_fb.num_cameras) == (10, 3, 3)

    # LocalEntryNotFoundError refuses when no local snapshot exists (offline/uncached), even if pinned.
    with monkeypatch.context() as mp:
        mp.setattr(
            huggingface_hub,
            "hf_hub_download",
            lambda *a, **kw: (_ for _ in ()).throw(LocalEntryNotFoundError("not cached")),
        )
        mp.setattr(
            huggingface_hub,
            "snapshot_download",
            lambda *a, **kw: (_ for _ in ()).throw(LocalEntryNotFoundError("no snapshot")),
        )
        with pytest.raises(RuntimeError, match="config.json"):
            _unloaded_model(repo, libero_kwargs)._load_config()

        # When a local snapshot DOES exist without config.json, pinned horizon falls back and unpinned refuses.
        cached_snap = tmp_path / "cached_configless_snap"
        cached_snap.mkdir()
        mp.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: str(cached_snap))
        cfg_cached = _unloaded_model(repo, libero_kwargs)._load_config()
        assert (cfg_cached.action_horizon, cfg_cached.num_flow_steps, cfg_cached.num_cameras) == (10, 3, 3)
        with pytest.raises(RuntimeError, match="config.json"):
            _unloaded_model(repo, unpinned)._load_config()

    # Non-missing HF errors (500, generic OSError, invalid JSON) must still raise RuntimeError even if pinned.
    resp_500 = httpx.Response(500, request=httpx.Request("GET", "https://huggingface.co/test"))
    for exc in (
        HfHubHTTPError("500", response=resp_500),
        OSError("generic network error"),
    ):
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, _e=exc, **kw: (_ for _ in ()).throw(_e))
        with pytest.raises(RuntimeError, match="config.json"):
            _unloaded_model(repo, libero_kwargs)._load_config()

    bad_json = tmp_path / "bad_config.json"
    bad_json.write_text("{not valid json")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(bad_json))
    with pytest.raises(RuntimeError, match="config.json"):
        _unloaded_model(repo, libero_kwargs)._load_config()
