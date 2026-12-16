"""Image intake, routing, chunked embedding placement and DSpark taps, without checkpoint weights."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.engine.state import ArrayStep, Segment
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.inkling2 import inkling2_model as ink
from mstar.model.inkling2.config import VISION_TOKENS
from mstar.model.inkling2.image_processor import MAX_IMAGE_TOKENS, PATCH_SIZE
from mstar.model.inkling2.prompt import FRAMING, IMAGE_MARKER_ID, IMAGE_SLOT_ID, InklingPrompt
from mstar.model.inkling2.submodules import LLMSubmodule, VisionSubmodule
from mstar.model.multimodal import MEDIA_LAYOUT


@pytest.fixture
def make_model(tmp_path, monkeypatch):
    vision = {
        "native_patch_size": 20, "adapter_merge_size": 2, "text_hidden_size": 3,
        "hidden_size": 16, "num_attention_heads": 2, "num_hidden_layers": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": vision}))
    config = SimpleNamespace(hidden_size=3, stop_token_ids=(0,), unembed_fp32=False)
    prompt = InklingPrompt({t: 256 + i for i, t in enumerate(FRAMING)}, lambda texts: [list(t.encode()) for t in texts])
    monkeypatch.setattr(ink.Inkling2Config, "from_hf", lambda *a: config)
    vocab = {"<|content_image|>": IMAGE_MARKER_ID, "<|unused_200054|>": IMAGE_SLOT_ID}
    tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=vocab.get)
    monkeypatch.setattr(ink.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(InklingPrompt, "from_tokenizer", lambda *a: prompt)
    monkeypatch.setattr(ink, "dspark_drafter", lambda draft, *_: SimpleNamespace(k=7) if draft else None)
    return lambda **kw: ink.Inkling2Model(str(tmp_path), **kw)


def test_vision_reads_the_processor_only_when_enabled(make_model, tmp_path):
    assert "processor_config.json" in ink.Inkling2Model.METADATA_FILES
    settings = {
        "image_token": "<|unused_200054|>",
        "image_processor": {
            "do_convert_rgb": True, "do_rescale": True, "do_normalize": True,
            "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "rescale_factor": 1 / 255,
            "size": {"height": 40, "width": 40},
        },
    }
    path = tmp_path / "processor_config.json"
    path.write_text(json.dumps(settings))
    assert make_model(vision=True).vision_config["text_hidden_size"] == 3
    path.write_text(json.dumps({**settings, "image_token": "<|content_image|>"}))
    with pytest.raises(ValueError, match="image_token"):
        make_model(vision=True)
    for key, value in (("image_processor_type", "Other"),
                       ("do_rescale", False), ("do_normalize", False), ("do_convert_rgb", False),
                       ("image_mean", [0.0, 0.5, 0.5]), ("image_std", [1.0] * 3), ("rescale_factor", 1.0),
                       ("size", {"height": 40, "width": 20})):
        path.write_text(json.dumps({**settings, "image_processor": {**settings["image_processor"], key: value}}))
        with pytest.raises(ValueError, match=key):
            make_model(vision=True)
    path.write_text('{"image_processor": null}')
    with pytest.raises(ValueError, match="image_processor"):
        make_model(vision=True)
    assert not make_model().encoders


def test_image_marker_must_match_the_tokenizer(make_model, monkeypatch):
    tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=lambda token: IMAGE_SLOT_ID)
    monkeypatch.setattr(ink.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    with pytest.raises(ValueError, match="image marker"):
        make_model(vision=True)


@pytest.mark.parametrize("field, value", [
    ("model_type", "other"), ("hidden_act", "silu"), ("num_channels", 1),
    ("text_hidden_size", 4), ("adapter_merge_size", 1), ("rope_theta", 5000),
    ("rope_parameters", {"rope_type": "yarn"}), ("rope_parameters", {"rope_theta": 1234}),
    ("rope_parameters", False), ("rope_parameters", 0), ("rope_parameters", ""), ("rope_parameters", []),
])
def test_incompatible_vision_checkpoint_fails_at_startup(make_model, tmp_path, field, value):
    path = tmp_path / "config.json"
    raw = json.loads(path.read_text())
    raw["vision_config"][field] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision_config"):
        make_model(vision=True)
    assert not make_model().encoders


@pytest.mark.parametrize("rope", [None, {}, {"rope_type": "axial", "rope_theta": 10000}, {"type": "default"}])
def test_supported_vision_rope_parameters(make_model, tmp_path, rope):
    path = tmp_path / "config.json"
    raw = json.loads(path.read_text())
    raw["vision_config"]["rope_parameters"] = rope
    path.write_text(json.dumps(raw))
    assert make_model(vision=True).vision_config["rope_parameters"] == rope


def test_config_image_id_must_match_the_renderer(make_model, tmp_path):
    path = tmp_path / "config.json"
    raw = json.loads(path.read_text())
    path.write_text(json.dumps({**raw, "image_token_id": IMAGE_MARKER_ID}))
    with pytest.raises(ValueError, match="image_token_id"):
        make_model(vision=True)


def test_text_only_keeps_its_walk_and_refuses_images(make_model):
    plain, vision = make_model(), make_model(vision=True)
    assert not plain.encoders and plain.max_input_files()["image"] == 0
    assert plain.get_submodule("vision_encoder") is None
    with pytest.raises(ValueError, match="no image path"):
        plain.process_prompt("look", ["image", "text"], ["text"])
    text = plain.process_prompt("look", ["text"], ["text"])
    other = vision.process_prompt("look", ["text"], ["text"])
    assert text.metadata == other.metadata
    torch.testing.assert_close(text.new_input_tensors, other.new_input_tensors)
    step, _ = vision.walk_plan("main", ["text"], ["text"], other.new_input_tensors, other.metadata)
    assert step.walk == "prefill_text"


def test_vision_is_opt_in_and_only_adds_images(make_model):
    with pytest.raises(ValueError, match="boolean"):
        make_model(vision="false")
    model = make_model(vision=True)
    for modality in ("video", "audio"):
        assert model.max_input_files()[modality] == 0
        with pytest.raises(ValueError, match=f"no {modality} path"):
            model.process_prompt("look", [modality, "text"], ["text"])


@pytest.mark.parametrize("draft", [False, True])
def test_image_prefix_binds_prepared_pixels_and_positions(make_model, draft):
    with pytest.raises(ValueError, match="requires vision"):
        make_model(image_prefix_cache=True)
    with pytest.raises(ValueError, match="boolean"):
        make_model(vision=True, image_prefix_cache=1)
    model = make_model(vision=True, image_prefix_cache=True, draft={"method": "dspark"} if draft else None)
    assert model.prompt_prefix_variant(model.process_prompt("look", ["text"], ["text"])) is None
    model.verify_draft_tokens = model._k  # the intake fixture has no decoder layer declarations
    if not draft:
        assert model.rebuild_policies()["LLM"].max_copy_slots == {"prefill_vision": MAX_IMAGE_TOKENS}
    else:
        assert not model.rebuild_policies()

    def run(*images):
        return model.process_prompt("compare", ["image"] * len(images) + ["text"], ["text"],
                                    {"image_inputs": list(images)})

    x = torch.full((3, 80, 80), 5, dtype=torch.uint8)
    y = torch.full_like(x, 7)
    out = run(x, y)
    root = model.prompt_prefix_variant(out)
    assert root and root == model.prompt_prefix_variant(run(x.clone(), y.clone()))
    # Identical slots. Changed contents, order and grid must each invalidate all pages.
    for other in (run(y, x), run(x, x), run(x.view(3, 40, 160), y)):
        torch.testing.assert_close(out.new_input_tensors["text_inputs"], other.new_input_tensors["text_inputs"])
        assert model.prompt_prefix_variant(other) != root
    assert model.prompt_prefix_variant(run(x[:, :39])) != model.prompt_prefix_variant(run(x[:, :40, :78]))
    layout = out.metadata[MEDIA_LAYOUT]
    size = len(out.new_input_tensors["text_inputs"][0])
    layouts = model.kv_layout(layout, size)
    assert set(layouts) == ({"kv_cache", "draft_kv"} if draft else {"kv_cache"})
    for resource, labels in layouts.items():
        main = labels["main"]
        assert main.keyed_count() == 1 and len(main.spans) == 1
        span, = main.spans
        assert span.kind == "ids" and span.length == span.advance == size
        assert span.walk == "prefill_vision"
        assert model.kv_labels()[resource]["main"].keys.growth == (not draft)
    layout["offset"][0] += 1
    assert model.prompt_prefix_variant(out) != root
    out.new_input_tensors["pixel_values"].pop()
    with pytest.raises(ValueError):
        model.prompt_prefix_variant(out)


def test_limit_counts_padded_image_tokens_across_attachments_before_allocating(make_model):
    thin = torch.empty(3, 1, MAX_IMAGE_TOKENS * PATCH_SIZE, dtype=torch.uint8)
    with pytest.raises(ValueError, match="image tokens per request"):
        make_model(vision=True).process_prompt(None, ["image"] * 2, ["text"], {"image_inputs": [thin, thin]})


class _Encoder(nn.Module):
    """The first RGB pixel of each patch stands for its projected embedding."""

    merge_size = 2

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3))

    def forward(self, pixels, grids):
        assert grids == [(1, 2, 2), (1, 1, 2)]
        return pixels[:, 0, 0].float()


class _Target(nn.Module):
    embed_dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.seen = []

    def embed(self, ids):
        return -ids.float()[:, None].expand(-1, 3)

    def forward(self, embeds, *, label, decode, taps=()):
        assert label == "main" and not decode
        self.seen.append(embeds)
        return (embeds, embeds[:, None, :]) if taps else embeds

    def logits(self, hidden):
        return hidden


class _Draft(nn.Module):
    k = 7
    taps = (0,)

    def __init__(self):
        super().__init__()
        self.seen = []

    def prompted(self, taps, input_ids, sampled):
        self.seen.append(taps[:, 0])


@pytest.mark.parametrize("draft", [False, True])
def test_image_walk_splices_only_slots_even_across_chunk_boundaries(make_model, draft):
    model = make_model(vision=True, draft={"method": "dspark"} if draft else None)
    images = [torch.full((3, 41, 41), 5, dtype=torch.uint8), torch.full((3, 40, 80), 9, dtype=torch.uint8)]
    modalities = ["image", "text", "image"]
    out = model.process_prompt("compare", modalities, ["text"], {"image_inputs": images})
    tensors, meta = out.new_input_tensors, out.metadata
    step, _ = model.walk_plan("main", modalities, ["text"], tensors, meta)
    assert step.walk == "prefill_vision" and step.walk in model.get_chunking_policies()["LLM"][0].walks
    assert not tensors["image_inputs"]
    assert meta["keyed_spans"]["kv_cache"]["main"] == 0
    if draft:
        assert meta["keyed_spans"]["draft_kv"]["main"] == 0
        assert meta["state_layout"]["draft_kv"] == meta["state_layout"]["kv_cache"]
    ids = tensors["text_inputs"][0]
    a, b = meta[MEDIA_LAYOUT]["offset"]
    assert ids[a - 1:a + 4].tolist() == [IMAGE_MARKER_ID] + [IMAGE_SLOT_ID] * 4
    assert ids[b - 1:b + 2].tolist() == [IMAGE_MARKER_ID] + [IMAGE_SLOT_ID] * 2

    info = SimpleNamespace(step_metadata=step.step_metadata, rid_handle=0)
    encoder = VisionSubmodule(_Encoder())
    inp = encoder.prepare_inputs(step.walk, info, tensors)
    declared = encoder.declare_step(step.walk, ["r0"], [inp])
    assert declared.segments == [Segment("r0", "main", 17), Segment("r0", "main", 9)]
    assert declared.state == {VISION_TOKENS: ArrayStep()}
    signals = encoder(step.walk, None, **encoder.preprocess(step.walk, None, [inp]))
    target, drafter = _Target(), _Draft() if draft else None
    node = LLMSubmodule(target, model.config, model.encoders, drafter=drafter, asynchronous=draft)
    captures = {c.capture_graph_walk: c for c in node.get_accelerator_graph_configs(torch.device("cpu"))}
    assert ("mixed" in captures) is not draft
    assert node.MAX_BATCH_TOKENS in captures[step.walk].get_total_tokens(1)
    node.next_position = lambda rid: 0
    node.last_token_hidden = lambda engine, hidden: hidden[-1:]
    node.sample_tokens = lambda engine, logits: logits.argmax(-1)
    row = node.prepare_inputs(step.walk, info, {**signals, "text_inputs": [ids]})
    # A chunk ending inside the first image, another containing the second, then a text-only tail.
    for lo, hi in [(0, a + 2), (a + 2, b + 2), (b + 2, len(ids))]:
        part = node.split_inputs(step.walk, info, row, lo, hi)
        node.forward_batched(step.walk, None, **node.preprocess(step.walk, None, [part]))
    expected = target.embed(ids).clone()
    expected[a:a + 4] = 5
    expected[b:b + 2] = 9
    torch.testing.assert_close(torch.cat(target.seen), expected)
    if draft:
        torch.testing.assert_close(torch.cat(drafter.seen), expected)
        # A drafter that doesn't explicitly support media keeps its startup check.
        with pytest.raises(ValueError, match="text-only node"):
            SampledTokenDecoder(target, model.config, model.encoders, drafter=drafter)
