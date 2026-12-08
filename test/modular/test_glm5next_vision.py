"""GLM-5.3-Flash's image and video input on CPU: the vision tower and node against transformers' tower, the
intake that expands each attachment's placeholder, and the LLM's media prefill through the real ``Engine``.

Tiny random weights. The tower's attention resource is stood in for by per-frame SDPA, which is what the ragged
kernel computes over the segments ``vision_seq_lengths`` plans.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, ".")

import pytest
import torch

pytest.importorskip("transformers.models.glm5_next")
from transformers.models.glm5_next.configuration_glm5_next import (  # noqa: E402
    Glm5NextVisionConfig as HFVisionConfig,
)
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel as HFVisionModel  # noqa: E402

from mstar.communication.tensors import LocalTransferEngine  # noqa: E402
from mstar.conductor.request_info import CurrentForwardPassInfo  # noqa: E402
from mstar.distributed.communication import WorkerParallelGroups  # noqa: E402
from mstar.engine.engine import Engine, ExecutingBatch  # noqa: E402
from mstar.engine.resources import SamplingReqConfig  # noqa: E402
from mstar.engine.resources.kv import manager as kv_mod  # noqa: E402
from mstar.engine.resources.kv.transfer import TransferEngineInfo  # noqa: E402
from mstar.engine.resources.step import StepContext  # noqa: E402
from mstar.model.base import serving_resources  # noqa: E402
from mstar.model.components.diffusion.attention import FrameSDPA  # noqa: E402
from mstar.model.components.qwen3_vit import vision_position_ids, vision_seq_lengths  # noqa: E402
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM  # noqa: E402
from mstar.model.glm5_next.components.vision import Glm5NextVisionModel  # noqa: E402
from mstar.model.glm5_next.config import (  # noqa: E402
    COUNT,
    KDA_STATE,
    KV_CACHE,
    LABEL,
    PROMPT_LEN,
    SAMPLER,
    VISION_TOKENS,
    Glm5NextVisionConfig,
)
from mstar.model.glm5_next.glm5_next_model import (  # noqa: E402
    VISION_WALK,
    Glm5NextModel,
    process_weights_after_loading,
)
from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule  # noqa: E402
from mstar.model.glm5_next.vision import (  # noqa: E402
    Glm5NextVisionEncoderSubmodule,
    frame_group_timestamps,
    video_frames_text,
)
from mstar.model.keys import VISION_ATTN  # noqa: E402
from mstar.model.multimodal import (  # noqa: E402
    MEDIA_LAYOUT,
    TEXT,
    VIDEO,
    BytePatchNormalizer,
    PromptPart,
    normalize_byte_patches,
    vision_encoder,
)
from mstar.model.multimodal_decoder import PreparedMedia  # noqa: E402
from mstar.model.submodule_base import InputMetadata  # noqa: E402
from mstar.testing_utils.resource import StubResource  # noqa: E402
from mstar.utils.device import DeviceCapability  # noqa: E402
from mstar.worker.host_copies import HostCopies, crop_to_spans  # noqa: E402

# two images, and a video's two frame groups, each its own attention segment
GRID = [(1, 4, 6), (1, 2, 4), (1, 4, 4), (1, 4, 4)]


def _towers(dtype: torch.dtype = torch.float32):
    """transformers' tower with random weights, and ours loaded from its state dict with per-frame SDPA."""
    ours_config = Glm5NextVisionConfig.reduced()
    torch.manual_seed(0)
    reference = HFVisionModel(HFVisionConfig(
        depth=ours_config.depth, hidden_size=ours_config.hidden_size, num_heads=ours_config.num_heads,
        intermediate_size=ours_config.intermediate_size, out_hidden_size=ours_config.out_hidden_size,
        projection_intermediate_size=ours_config.projection_intermediate_size,
    )).eval()
    with torch.no_grad():
        for param in reference.parameters():
            param.normal_(0, 0.2)
    reference = reference.to(dtype)
    ours = Glm5NextVisionModel(ours_config).to(dtype)
    loaded = ours.load_weights(reference.state_dict().items(), "")
    assert loaded == {name for name, _ in ours.named_parameters()}
    ours.eval()
    for block in ours.blocks:
        block.attn.bind_resources({VISION_ATTN: FrameSDPA(vision_seq_lengths(GRID))})
    return reference, ours


def _patches(dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(sum(t * h * w for t, h, w in GRID), 3 * 2 * 14 * 14).to(dtype)


def test_tower_matches_transformers():
    reference, ours = _towers()
    pixels = _patches(torch.float32)
    with torch.no_grad():
        want = reference(pixels, grid_thw=torch.tensor(GRID)).pooler_output
        got = ours(pixels, vision_position_ids(GRID, 2))
    assert got.shape == (sum(t * h * w for t, h, w in GRID) // 4, 128)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def _media_step(grids) -> types.SimpleNamespace:
    """A vision walk's step info for a request whose runs have these grids."""
    layout = {"grid": [list(g) for g in grids], "output": ["vision_embeds"] * len(grids)}
    return types.SimpleNamespace(step_metadata={MEDIA_LAYOUT: layout})


def _image_processor():
    from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

    return Glm5NextImageProcessor()


def test_the_vision_node_packs_two_requests_as_transformers_reads_them():
    """One step of the vision node over two requests, two images and a video's two frame groups: byte patches
    through `prepare_inputs`, `preprocess` (packed, normalized) and `forward_batched`, cut back into each request's
    rows. transformers' tower takes the same pixels with the video as one (2, h, w) grid."""
    reference, ours = _towers()
    normalizer = BytePatchNormalizer.from_processor(_image_processor())
    node = Glm5NextVisionEncoderSubmodule(ours, Glm5NextVisionConfig.reduced(), "vision_embeds", normalizer)
    torch.manual_seed(1)
    pixels = torch.randint(0, 256, (sum(t * h * w for t, h, w in GRID), 3 * 2 * 14 * 14), dtype=torch.uint8)
    inputs = [
        node.prepare_inputs(VISION_WALK, _media_step(GRID[:2]), {"pixel_values": [pixels[:32]]}),
        node.prepare_inputs(VISION_WALK, _media_step(GRID[2:]), {"pixel_values": [pixels[32:]]}),
    ]
    engine = types.SimpleNamespace(request_ids=["a", "b"], piecewise_runners={}, piecewise_leases={})
    kwargs = node.preprocess(VISION_WALK, engine, inputs)
    # each image and each frame group attends to itself alone
    assert kwargs["segment_lengths"] == {"main": [24, 8, 16, 16]}
    with torch.no_grad():
        out = node.forward_batched(VISION_WALK, engine, **kwargs)
        want = reference(
            normalize_byte_patches(pixels, normalizer), grid_thw=torch.tensor([*GRID[:2], (2, 4, 4)]),
        ).pooler_output
    a, b = out["a"]["vision_embeds"][0], out["b"]["vision_embeds"][0]
    assert a.shape[0] == b.shape[0] == 8
    torch.testing.assert_close(torch.cat([a, b]), want, rtol=1e-5, atol=1e-5)
    # patches that miss the layout's fail the request before the tower reads them
    with pytest.raises(ValueError, match="31 vision patches for the layout's 32"):
        node.prepare_inputs(VISION_WALK, _media_step(GRID[:2]), {"pixel_values": [pixels[:31]]})


def test_the_vision_node_loads_the_towers_weights(tmp_path, monkeypatch):
    """`_create_vision_submodule` reads the checkpoint's ``model.visual.*`` into the tower (its rope recomputed on
    the device after ``to_empty``), moves the normalizer to the node's device, and refuses a checkpoint missing any
    of the tower's weights."""
    from safetensors.torch import save_file

    reference, _ = _towers()
    weights = {f"model.visual.{k}": v.contiguous() for k, v in reference.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    moved_to = []
    to = BytePatchNormalizer.to
    monkeypatch.setattr(BytePatchNormalizer, "to", lambda self, device: moved_to.append(device) or to(self, device))
    node = _model()._create_vision_submodule(str(tmp_path), "cpu", torch.float32)
    assert moved_to == ["cpu"]
    for block in node.model.blocks:
        block.attn.bind_resources({VISION_ATTN: FrameSDPA(vision_seq_lengths(GRID))})
    pixels = _patches(torch.float32)
    with torch.no_grad():
        want = reference(pixels, grid_thw=torch.tensor(GRID)).pooler_output
        got = node.model(pixels, vision_position_ids(GRID, 2))
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    missing = sorted(weights)[0]
    del weights[missing]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="no weights for 1 vision parameters"):
        _model()._create_vision_submodule(str(tmp_path), "cpu", torch.float32)


def _cached_file(name: str) -> str | None:
    """One of the checkpoint's small files, when the HF cache holds it."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache("zai-org/GLM-5.3-Flash", name)
    return path if isinstance(path, str) else None


@pytest.mark.skipif(_cached_file("config.json") is None, reason="zai-org/GLM-5.3-Flash's config.json is not cached")
def test_the_checkpoints_vision_config_is_the_pinned_one():
    """The full model's vision config is pinned (`Glm5NextVisionConfig()`); the node refuses a checkpoint whose
    config.json says otherwise, so the default serve config would fail at start-up if the two drifted."""
    config = json.loads(Path(_cached_file("config.json")).read_text())
    assert Glm5NextVisionConfig.from_hf_config(config) == Glm5NextVisionConfig()


def test_bf16_tower_stays_close_to_transformers():
    """bf16: the rope tables are rounded to bf16 for the captured block loop's buffers (transformers keeps them
    fp32), and M*'s norms round once rather than twice, so the two agree to bf16's resolution, not bit for bit."""
    reference, ours = _towers(torch.bfloat16)
    pixels = _patches(torch.bfloat16)
    with torch.no_grad():
        want = reference(pixels, grid_thw=torch.tensor(GRID)).pooler_output.float()
        got = ours(pixels, vision_position_ids(GRID, 2)).float()
    cos = torch.nn.functional.cosine_similarity(got, want, dim=-1)
    assert cos.min() > 0.999, cos.min()


# --- intake -----------------------------------------------------------------

SPECIAL = {
    "[gMASK]": 0, "<sop>": 1, "<|user|>": 2, "<|assistant|>": 3, "<think>": 4,
    "<|image|>": 240, "<|begin_of_image|>": 241, "<|end_of_image|>": 242,
    "<|begin_of_video|>": 243, "<|end_of_video|>": 244,
}


class _Tokenizer:
    """A stand-in for the checkpoint's tokenizer: its template writes an image as
    ``<|begin_of_image|><|image|><|end_of_image|>`` and a video as ``<|begin_of_video|><|video|><|end_of_video|>``,
    as GLM-5.3's does; special tokens map to fixed ids and any other character to 100 + its byte value % 100."""

    chat_template = "stand-in"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        out = "[gMASK]<sop>"
        for m in messages:
            out += "<|user|>"
            for item in m["content"]:
                if item["type"] == TEXT:
                    out += item["text"]
                elif item["type"] == "image":
                    out += "<|begin_of_image|><|image|><|end_of_image|>"
                else:
                    out += "<|begin_of_video|><|video|><|end_of_video|>"
        return out + "<|assistant|><think>"

    def __call__(self, text, add_special_tokens):
        ids, i = [], 0
        while i < len(text):
            token = next((s for s in SPECIAL if text.startswith(s, i)), None)
            if token is not None:
                ids.append(SPECIAL[token])
                i += len(token)
            else:
                ids.append(100 + ord(text[i]) % 100)
                i += 1
        return types.SimpleNamespace(input_ids=ids)


def _model() -> Glm5NextModel:
    model = Glm5NextModel("x", config_variant="reduced", vision=True, kda_conv_dtype=torch.float32)
    model._tokenizer = _Tokenizer()
    model._image_processor = _image_processor()
    return model


def _image(h: int, w: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randint(0, 256, (3, h, w), dtype=torch.uint8)


def test_an_image_prompt_expands_each_placeholder_to_its_tokens():
    model = _model()
    parts = [
        PromptPart(modality="image", index=0, role="user"),
        PromptPart(modality=TEXT, text="ab", role="user"),
        PromptPart(modality="image", index=1, role="user"),
    ]
    out = model.process_prompt(
        "ab", ["image", TEXT, "image"], ["text"], {"image_inputs": [_image(140, 168, 0), _image(28, 28, 1)]},
        prompt_parts=parts,
    )
    ids = out.new_input_tensors["text_inputs"][0]
    layout = out.metadata[MEDIA_LAYOUT]
    # 140 x 168 px is a 10 x 12 patch grid; 28 x 28 px, below the 16-token floor, scales up to 112 x 112 (8 x 8)
    assert layout["tokens"] == [30, 16]
    assert layout["grid"] == [[1, 10, 12], [1, 8, 8]]
    assert layout["output"] == [vision_encoder().output] * 2
    for offset, tokens in zip(layout["offset"], layout["tokens"], strict=True):
        assert ids[offset - 1] == SPECIAL["<|begin_of_image|>"] and ids[offset + tokens] == SPECIAL["<|end_of_image|>"]
        assert (ids[offset:offset + tokens] == SPECIAL["<|image|>"]).all()
    assert int((ids == SPECIAL["<|image|>"]).sum()) == 46
    # the tower's inputs: byte patches in prompt order
    pixels = out.new_input_tensors["pixel_values"]
    assert [p.shape for p in pixels] == [(120, 1176), (64, 1176)] and pixels[0].dtype == torch.uint8
    assert out.new_input_tensors["image_inputs"] == []
    # one vision step writes the whole prompt: text and pad runs alternate, none opening a step of its own
    assert "kv_layout" not in out.metadata, "a ported model returns its layout under state_layout"
    layouts = out.metadata["state_layout"]
    spans = layouts[KV_CACHE]["main"].spans
    assert [s.kind for s in spans] == ["ids", "rows", "ids", "rows", "ids"]
    assert [s.opens_step for s in spans] == [True, False, False, False, False]
    assert {s.walk for s in spans} == {VISION_WALK} and sum(s.length for s in spans) == ids.numel()
    # a slot of the KDA state as a text prompt takes, and the prompt's length for the decode steps' checks
    assert set(layouts) == {KV_CACHE, KDA_STATE} and out.metadata[PROMPT_LEN] == ids.numel()


def test_byte_patches_normalize_to_the_processors_pixels():
    """The intake ships the processor's patches as bytes, and the vision node normalizes them on the device: the
    result is the processor's own float pixels."""
    processor = _image_processor()
    image = _image(70, 45, 2).permute(1, 2, 0).numpy()
    want = processor(images=[image], return_tensors="pt", input_data_format="channels_last")["pixel_values"]
    raw = processor(
        images=[image], return_tensors="pt", input_data_format="channels_last", do_rescale=False, do_normalize=False,
    )["pixel_values"]
    normalizer = BytePatchNormalizer.from_processor(processor)
    torch.testing.assert_close(normalize_byte_patches(raw, normalizer), want, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="must be uint8"):
        normalize_byte_patches(want, normalizer)


def test_a_video_prompt_writes_each_frame_group_with_its_time():
    model = _model()
    frames = [0, 3, 6, 9]  # 4 sampled frames: 2 groups
    metadata = {"frames_indices": frames, "fps": 6.0}
    seen = []

    def prepare(video, meta):
        # the processor's patchify is transformers'; here only the layout is checked
        seen.append(meta)
        return PreparedMedia(
            {"pixel_values": torch.zeros(2 * 8, 1176, dtype=torch.uint8)}, [2] * 2, [torch.tensor([1, 2, 4])] * 2,
        )

    model.media = (model.media[0], dataclasses.replace(model.media[1], prepare=prepare))
    parts = [PromptPart(modality=VIDEO, index=0, role="user"), PromptPart(modality=TEXT, text="?", role="user")]
    out = model.process_prompt(
        "?", [VIDEO, TEXT], ["text"], {"video_inputs": [torch.zeros(4, 3, 28, 56, dtype=torch.uint8)]},
        prompt_parts=parts, input_metadata={"video_inputs": [metadata]},
    )
    assert seen == [metadata]
    layout = out.metadata[MEDIA_LAYOUT]
    assert layout["tokens"] == [2] * 2 and layout["grid"] == [[1, 2, 4]] * 2
    # every second sampled frame's time, written as transformers' processor writes it
    times = frame_group_timestamps(frames, 6.0, 2)
    assert times == [0.0, 1.0]
    assert video_frames_text(times, "<|image|>") == (
        "<|begin_of_image|><|image|><|end_of_image|>0.0 seconds<|begin_of_image|><|image|><|end_of_image|>1.0 seconds"
    )
    ids = out.new_input_tensors["text_inputs"][0]
    want = model._tokenizer(
        "[gMASK]<sop><|user|><|begin_of_video|>" + video_frames_text(times, "<|image|>") + "<|end_of_video|>?"
        "<|assistant|><think>", add_special_tokens=False,
    ).input_ids
    # each group's one placeholder expanded to its 2 pads
    expanded = []
    for token in want:
        expanded += [token] * (2 if token == SPECIAL["<|image|>"] else 1)
    assert ids.tolist() == expanded


def _cached_snapshot() -> str | None:
    """The checkpoint's processor and tokenizer files, when the HF cache holds them (no weights needed)."""
    files = [_cached_file(name) for name in ("processor_config.json", "tokenizer.json", "chat_template.jinja")]
    if not all(files):
        return None
    return str(Path(files[0]).parent)


@pytest.mark.skipif(_cached_snapshot() is None, reason="zai-org/GLM-5.3-Flash's processor files are not cached")
def test_prompt_ids_match_the_checkpoints_processor():
    """An image and a video prompt, rendered and expanded here, against transformers' Glm5NextProcessor over the
    same chat: the same ids, the same patches."""
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata

    snapshot = _cached_snapshot()
    processor = AutoProcessor.from_pretrained(snapshot)
    model = Glm5NextModel(snapshot, vision=True)
    image = _image(300, 420, 4)
    torch.manual_seed(5)
    frames = torch.randint(0, 256, (6, 3, 120, 180), dtype=torch.uint8)
    meta = {"total_num_frames": 60, "fps": 10.0, "width": 180, "height": 120, "duration": 6.0,
            "video_backend": "torchcodec", "frames_indices": [0, 10, 20, 30, 40, 50]}
    parts = [
        PromptPart(modality=TEXT, text="Compare ", role="user"),
        PromptPart(modality="image", index=0, role="user"),
        PromptPart(modality=TEXT, text=" with ", role="user"),
        PromptPart(modality=VIDEO, index=0, role="user"),
    ]
    out = model.process_prompt(
        "Compare  with ", [TEXT, "image", TEXT, VIDEO], ["text"],
        {"image_inputs": [image], "video_inputs": [frames]}, prompt_parts=parts,
        input_metadata={"video_inputs": [meta]},
    )
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Compare "}, {"type": "image"}, {"type": "text", "text": " with "},
        {"type": "video"},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    want = processor(
        text=[text], images=[image.permute(1, 2, 0).numpy()], videos=[frames],
        video_metadata=[VideoMetadata(**meta)], do_sample_frames=False, return_tensors="pt",
    )
    assert out.new_input_tensors["text_inputs"][0].tolist() == want["input_ids"][0].tolist()
    normalizer = BytePatchNormalizer.from_processor(processor.image_processor)
    image_patches, video_patches = out.new_input_tensors["pixel_values"]
    assert torch.equal(normalize_byte_patches(image_patches, normalizer), want["pixel_values"])
    assert torch.equal(normalize_byte_patches(video_patches, normalizer), want["pixel_values_videos"])


def test_budgets_cap_an_image_and_a_whole_video():
    """`max_image_tokens` and `max_video_tokens` reach the processors: an image and a video past them are resized
    to fit, as the checkpoint's own budgets would resize larger ones."""
    from transformers.models.glm5_next.video_processing_glm5_next import Glm5NextVideoProcessor
    from transformers.video_utils import VideoMetadata

    model = Glm5NextModel("x", config_variant="reduced", vision=True, kda_conv_dtype=torch.float32,
                          max_image_tokens=64, max_video_tokens=48)
    model._image_processor = _image_processor()
    model._video_processor = Glm5NextVideoProcessor()
    image = model._image_intake(_image(560, 840, 6), {})
    assert sum(image.tokens) <= 64 and sum(_model()._image_intake(_image(560, 840, 6), {}).tokens) > 64
    meta = {"total_num_frames": 8, "fps": 4.0, "width": 336, "height": 224, "duration": 2.0,
            "video_backend": "torchcodec", "frames_indices": list(range(8))}
    torch.manual_seed(7)
    frames = torch.randint(0, 256, (8, 3, 224, 336), dtype=torch.uint8)
    video = model._video_intake(frames, meta)
    assert len(video.tokens) == 4 and sum(video.tokens) <= 48
    # the video's patches ship as bytes too, which normalize to the video processor's own pixels
    want = model._video_processor(
        videos=[frames], video_metadata=[VideoMetadata(**meta)], do_sample_frames=False, return_tensors="pt",
        max_image_tokens=48,
    )["pixel_values_videos"]
    patches = video.inputs["pixel_values"]
    assert patches.dtype == torch.uint8
    normalizer = BytePatchNormalizer.from_processor(model._image_processor)
    torch.testing.assert_close(normalize_byte_patches(patches, normalizer), want, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="max_image_tokens"):
        Glm5NextModel("x", config_variant="reduced", max_image_tokens=8)


def test_a_video_too_short_for_a_frame_is_refused(tmp_path, monkeypatch):
    """The checkpoint's sampler takes 2 frames a second, so none from a video under half a second: a 400 at load,
    before a decode or the processor's division by the frame count."""
    import transformers.video_utils
    from transformers.models.glm5_next.video_processing_glm5_next import Glm5NextVideoProcessor
    from transformers.video_utils import VideoMetadata

    from mstar.model.qwen3_5 import video as video_mod

    def load_video(path, backend, sample_indices_fn):
        # 12 frames at 30 fps: 0.4 s
        sample_indices_fn(VideoMetadata(total_num_frames=12, fps=30.0, width=64, height=48, duration=0.4))
        raise AssertionError("decoded a video with no frame to sample")

    monkeypatch.setattr(transformers.video_utils, "load_video", load_video)
    monkeypatch.setattr(video_mod, "torchcodec_unavailable", lambda: None)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    model = _model()
    model._video_processor = Glm5NextVideoProcessor()
    with pytest.raises(ValueError, match="too short"):
        model.load_video(str(clip), "cpu")
    # and the intake, should metadata without frames reach it
    with pytest.raises(ValueError, match="no sampled frame"):
        model._video_runs(torch.zeros(0, 3, 28, 28, dtype=torch.uint8), {"frames_indices": []})


def test_num_hidden_layers_cuts_the_schedule():
    model = Glm5NextModel("x", num_hidden_layers=4)
    cfg = model.config
    assert cfg.num_hidden_layers == 4 and len(cfg.layer_types) == len(cfg.mlp_layer_types) == 4
    assert cfg.full_attn_layer_indices == (3,) and cfg.kda_layer_indices == (0, 1, 2)
    from mstar.model.glm5_next.weight_loader import build_glm5_next_read_plan

    names = [f"model.language_model.layers.{i}.mlp.down_proj.weight" for i in (0, 3, 4, 45)]
    keys, _ = build_glm5_next_read_plan([*names, "model.language_model.embed_tokens.weight"], cfg, 0, 1)
    assert keys == {names[0], names[1], "model.language_model.embed_tokens.weight"}
    with pytest.raises(ValueError, match="MTP"):
        Glm5NextModel("x", num_hidden_layers=4, mtp_num_draft_tokens=1)
    for bad in (True, 0, 46, "4"):
        with pytest.raises(ValueError, match="num_hidden_layers"):
            Glm5NextModel("x", num_hidden_layers=bad)


def test_a_request_with_nothing_to_prefill_is_refused():
    with pytest.raises(ValueError, match="no text and no attachments"):
        _model().process_prompt(None, [], ["text"])


def test_walk_plan_takes_the_media_walk_by_the_layout():
    model = _model()
    plan = model.walk_plan("default", [TEXT], ["text"], {"text_inputs": [object()]}, {PROMPT_LEN: 9})
    assert plan[0].walk == "prefill"
    vision = model.walk_plan(
        "default", ["image"], ["text"], {"text_inputs": [object()], "pixel_values": [object()]},
        {MEDIA_LAYOUT: {"offset": [3], "tokens": [6], "output": ["vision_embeds"], "grid": [[1, 4, 6]]}, PROMPT_LEN: 9},
    )
    assert vision[0].walk == VISION_WALK and vision[0].step_metadata[MEDIA_LAYOUT]["tokens"] == [6]
    # the decode steps after a media prefill read the prompt's length as a text prompt's do
    assert vision[1].walk == "decode" and vision[1].step_metadata[PROMPT_LEN] == 9
    with pytest.raises(RuntimeError, match="no media layout"):
        model.walk_plan(
            "default", ["image"], ["text"], {"text_inputs": [object()], "pixel_values": [object()]}, {PROMPT_LEN: 9},
        )
    assert MEDIA_LAYOUT in model.INTERNAL_KWARGS and PROMPT_LEN in model.INTERNAL_KWARGS, (
        "a client could set the layout the walk plan places its rows by"
    )


def test_vision_is_opt_in():
    """Off by default, so a deployment written for the text model keeps its walks, node placement and state."""
    for variant in ("full", "reduced"):
        model = Glm5NextModel("x", config_variant=variant, kda_conv_dtype=torch.float32)
        assert model.vision_config is None and set(model.get_graph_walk_graphs()) == {"prefill", "decode"}
        assert model.max_input_files() == {"image": 0, "audio": 0, "video": 0}
        assert all(array.nodes == {"LLM"} for array in model.declare_state())
    with pytest.raises(ValueError, match="vision must be true or false"):
        Glm5NextModel("x", config_variant="reduced", vision="yes")
    on = _model()
    assert set(on.get_graph_walk_graphs()) == {"prefill", VISION_WALK, "decode"}
    assert on.max_input_files() == {"audio": 0}
    assert [array.name for array in on.declare_state() if array.nodes == {"vision_encoder"}] == [VISION_TOKENS]


# --- the LLM's media prefill through the engine -------------------------------


class _GreedySampler(StubResource):
    def sample(self, request_ids, logits, **kwargs):
        return logits.argmax(-1)


class _StubTransfer:
    def __init__(self, *args, **kwargs):
        pass

    def get_kv_transfer_info(self, **kwargs):
        del kwargs

    def cleanup(self):
        pass

    def start_async_retrieve(self, **kwargs):
        del kwargs

    def owns_transfer_info(self, transfer_info, **kwargs):
        del transfer_info, kwargs
        return False

    def remove_request(self, request_id):
        del request_id


@pytest.fixture
def _stubs(monkeypatch):
    fi = types.ModuleType("flashinfer")
    fi.norm = types.SimpleNamespace(
        rmsnorm=lambda x, w, eps=1e-6: (
            x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        ).to(x.dtype) * w.to(x.dtype)
    )
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setattr(kv_mod, "KVTransferManager", _StubTransfer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def _engine(_stubs):
    return _build_engine()


def _build_engine(k: int = 0, std: float = 0.02):
    """The reduced LLM with vision on, through the real Engine on CPU, its state bound from the model's
    declarations (the vision node's array is the tower's, which this engine doesn't place); ``k`` MTP drafts a
    step."""
    torch.manual_seed(0)
    model = Glm5NextModel("x", config_variant="reduced", vision=True, kda_conv_dtype=torch.float32,
                          kda_max_requests=4, mtp_num_draft_tokens=k)
    cfg = model.config
    lm = Glm5NextForCausalLM(cfg)
    # the trunk's parameters come first, so engines with and without MTP draw the same trunk
    torch.manual_seed(0)
    for p in lm.parameters():
        if p.dtype.is_floating_point:
            torch.nn.init.normal_(p, std=std)
    process_weights_after_loading(lm, torch.device("cpu"))
    lm.eval()
    sub = Glm5NextLLMSubmodule(lm, cfg, media=vision_encoder())
    engine = Engine(None)
    engine.load_model(
        {"LLM": sub}, serving_resources(model, {}),
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        device=torch.device("cpu"),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="e", my_session_id="s", transfer_engine=LocalTransferEngine("localhost"),
        ),
        model=model,
    )
    greedy = _GreedySampler()
    engine._resources[SAMPLER] = greedy
    engine._submodules["LLM"].resources[SAMPLER] = greedy
    sub.node_resources[SAMPLER] = greedy
    sub.sampler.resource = greedy
    engine.warmup()
    return engine, sub, lm


def _step(engine: Engine, walk: str, tensors: dict, layouts: dict | None = None) -> dict[str, int]:
    rids = list(tensors)
    infos = {
        rid: CurrentForwardPassInfo(
            request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walk, fwd_index=0, random_seed=0, max_tokens=64,
            resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0)},
            step_metadata={MEDIA_LAYOUT: layouts[rid]} if layouts else {},
        )
        for rid in rids
    }
    batch = ExecutingBatch(
        node_name="LLM", per_request_info=infos, per_request_input_tensors=tensors,
        per_request_input_metadata={rid: InputMetadata(dynamic_loop_iter_counts={}) for rid in rids},
        step_context=StepContext(request_ids=tuple(rids), graph_walk=walk, slot=0, capture=False),
    )
    engine.prepare_inputs(batch)
    assert not batch.failed_requests, batch.failed_requests
    outputs = engine.exec_and_postprocess(batch)
    engine.finalize_batch(batch)
    return {rid: int(outputs.per_rid_outputs[rid]["new_token"][0]) for rid in rids}


def _head(lm, engine: Engine, walk: str, tensors: dict, layouts: dict | None = None) -> tuple[dict, torch.Tensor]:
    """`_step`'s tokens, and the ``lm_head`` rows they were sampled from, one per request in ``tensors``' order."""
    rows = []
    hook = lm.lm_head.register_forward_hook(lambda module, args, out: rows.append(out.detach().float().clone()))
    try:
        got = _step(engine, walk, tensors, layouts)
    finally:
        hook.remove()
    (logits,) = rows
    return got, logits


def test_media_prefill_splices_the_tower_rows_at_the_pads(_engine, _threads):
    """The media walk's logits are a text prefill's whose embeddings get the tower rows at the pads, and not the
    plain text prefill's. The logits, not the token: in this reduced model the greedy token doesn't depend on the
    pads, so it would be the same with no splice or a misplaced one."""
    engine, sub, lm = _engine
    ids = torch.tensor([0, 1, 2, 241, 240, 240, 240, 242, 105, 3], dtype=torch.long)
    layout = {"offset": [4], "tokens": [3], "output": ["vision_embeds"], "grid": [[1, 2, 6]]}
    torch.manual_seed(3)
    rows = torch.randn(3, lm.config.hidden_size)
    for rid in ("img", "ref", "pads", "two"):
        engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0)})
    got, img = _head(lm, engine, VISION_WALK, {"img": {"text_inputs": [ids], "vision_embeds": [rows]}}, {"img": layout})

    # The trunk over the spliced embeddings, by hand: a text prefill of the same ids whose embeddings get the rows at
    # the pads. Its KDA layers run only inside a planned step, so the reference is one too.
    def splice(module, args, out):
        out = out.clone()
        out[4:7] = rows
        return out

    hook = lm.model.embed_tokens.register_forward_hook(splice)
    try:
        want, ref = _head(lm, engine, "prefill", {"ref": {"text_inputs": [ids]}})
    finally:
        hook.remove()
    torch.testing.assert_close(img, ref)
    assert got["img"] == want["ref"]
    _, text = _head(lm, engine, "prefill", {"two": {"text_inputs": [ids]}})
    assert not torch.allclose(img, text), "the tower rows changed nothing the head reads"
    # rows that are the pads' own embeddings prefill exactly as the text walk does
    pads = lm.model.embed_tokens(ids[4:7]).detach()
    tensors = {"pads": {"text_inputs": [ids], "vision_embeds": [pads]}}
    _, media = _head(lm, engine, VISION_WALK, tensors, {"pads": layout})
    torch.testing.assert_close(media, text)
    for rid in ("img", "ref", "pads", "two"):
        engine.remove_request(rid)


def test_a_media_step_of_two_prompts_splices_each_its_own_rows(_engine, _threads):
    """Two media prompts in one prefill step: the step packs their rows and masks in row order, so each prompt's
    pads take its own rows, and each gets the logits it gets alone."""
    engine, sub, lm = _engine
    ids = {
        "a": torch.tensor([0, 1, 2, 241, 240, 240, 240, 242, 105, 3], dtype=torch.long),
        "b": torch.tensor([0, 241, 240, 240, 242, 7, 241, 240, 240, 240, 242, 3], dtype=torch.long),
    }
    layouts = {
        "a": {"offset": [4], "tokens": [3], "output": ["vision_embeds"], "grid": [[1, 2, 6]]},
        "b": {"offset": [2, 7], "tokens": [2, 3], "output": ["vision_embeds"] * 2, "grid": [[1, 2, 4], [1, 2, 6]]},
    }
    torch.manual_seed(4)
    rows = {"a": torch.randn(3, lm.config.hidden_size), "b": torch.randn(5, lm.config.hidden_size)}

    def tensors(rid: str) -> dict:
        return {"text_inputs": [ids[rid]], "vision_embeds": [rows[rid]]}

    for rid in ("a", "b", "a alone", "b alone"):
        engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0)})
    seen = []
    hook = lm.model.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs.get("inputs_embeds")), with_kwargs=True,
    )
    _, got = _head(lm, engine, VISION_WALK, {rid: tensors(rid) for rid in ids}, layouts)
    hook.remove()
    # the trunk's embeddings: each prompt's ids embedded, its pads (240) replaced by its own rows, in row order
    want = []
    with torch.no_grad():
        for rid, prompt in ids.items():
            embeds = lm.model.embed_tokens(prompt)
            embeds[prompt == 240] = rows[rid]
            want.append(embeds)
    (packed,) = [e for e in seen if e is not None]
    torch.testing.assert_close(packed, torch.cat(want))
    # and each prompt gets the logits it gets in a step of its own, the step's rows in its request order
    for row, rid in enumerate(ids):
        alone = f"{rid} alone"
        _, logits = _head(lm, engine, VISION_WALK, {alone: tensors(rid)}, {alone: layouts[rid]})
        torch.testing.assert_close(got[row:row + 1], logits)
    for rid in ("a", "b", "a alone", "b alone"):
        engine.remove_request(rid)


def test_media_prefill_refuses_rows_that_miss_the_pads(_engine):
    engine, sub, lm = _engine
    ids = torch.tensor([0, 241, 240, 240, 242, 3], dtype=torch.long)
    layout = {"offset": [2], "tokens": [2], "output": ["vision_embeds"], "grid": [[1, 2, 4]]}
    engine.add_request("r", {SAMPLER: SamplingReqConfig(temperature=0.0)})
    infos = {"r": CurrentForwardPassInfo(
        request_id="wire-r", rid_handle="r", graph_walk=VISION_WALK, fwd_index=0, random_seed=0, max_tokens=8,
        resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0)}, step_metadata={MEDIA_LAYOUT: layout},
    )}
    batch = ExecutingBatch(
        node_name="LLM", per_request_info=infos,
        per_request_input_tensors={"r": {"text_inputs": [ids], "vision_embeds": [torch.zeros(3, 128)]}},
        per_request_input_metadata={"r": InputMetadata(dynamic_loop_iter_counts={})},
        step_context=StepContext(request_ids=("r",), graph_walk=VISION_WALK, slot=0, capture=False),
    )
    engine.prepare_inputs(batch)
    assert set(batch.failed_requests) == {"r"}
    # refused before the step was declared, so the cache took none of the prompt
    assert engine._resources[KV_CACHE]._streams["r"][LABEL].stored_len == 0
    engine.remove_request("r")


def _generate(engine: Engine, rid: str, ids: torch.Tensor, rows: torch.Tensor | None, layout: dict,
              max_tokens: int) -> list[list[int]]:
    """A request's tokens, as each step emits them: the prefill's (on the vision walk when it brings rows), then
    decode or MTP verify steps until max_tokens, each stop checked off the host copies the worker hands it."""
    engine.add_request(rid, {SAMPLER: SamplingReqConfig(temperature=0.0, ignore_eos=True)})

    def step(walk, tensors, decode_iter):
        metadata = {MEDIA_LAYOUT: layout} if walk == VISION_WALK else {}
        if walk == "decode":
            # the walk plan puts the prompt's length in the decode steps' metadata alone
            metadata = {PROMPT_LEN: len(ids)}
        info = CurrentForwardPassInfo(
            request_id=f"wire-{rid}", rid_handle=rid, graph_walk=walk, fwd_index=0, random_seed=0,
            max_tokens=max_tokens, resource_configs={SAMPLER: SamplingReqConfig(temperature=0.0, ignore_eos=True)},
            step_metadata=metadata, dynamic_loop_iter_counts={"decode_loop": decode_iter},
        )
        batch = ExecutingBatch(
            node_name="LLM", per_request_info={rid: info}, per_request_input_tensors={rid: tensors},
            per_request_input_metadata={rid: InputMetadata(dynamic_loop_iter_counts={"decode_loop": decode_iter})},
            step_context=StepContext(request_ids=(rid,), graph_walk=walk, slot=0, capture=False),
        )
        engine.prepare_inputs(batch)
        assert not batch.failed_requests, batch.failed_requests
        outputs = engine.exec_and_postprocess(batch)
        engine.finalize_batch(batch)
        cpu = torch.device("cpu")
        copies = HostCopies(device=cpu, device_capability=DeviceCapability.of(cpu))
        host, host_rows = copies.prematerialize_for_check_stop(outputs, None, request_ids=batch.request_ids)
        if outputs.output_spans:
            crop_to_spans(outputs)
        stops = engine.check_stop_for_batch(batch, host, host_rows=host_rows)
        assert not batch.failed_requests, batch.failed_requests
        return outputs.per_rid_outputs[rid], stops.get(rid)

    if rows is None:
        out, stop = step("prefill", {"text_inputs": [ids]}, 0)
    else:
        out, stop = step(VISION_WALK, {"text_inputs": [ids], "vision_embeds": [rows]}, 0)
    steps, n = [out["new_token"][0].tolist()], 0
    while not stop:
        # the decode loop's inputs: the next token, and under MTP the count alone (the token stays in the seed)
        out, stop = step("decode", {name: out[name] for name in ("text_inputs", COUNT) if name in out}, n)
        steps.append(out["new_token"][0].reshape(-1).tolist())
        n += 1
    engine.remove_request(rid)
    return steps


@pytest.fixture
def _threads():
    # the comparisons below are argmaxes over different kernel paths, whose sums can depend on the thread count
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("k", [1, 3])
def test_mtp_on_a_media_prompt_drafts_from_its_rows(_stubs, _threads, k):
    """With MTP, a media prompt's greedy output equals the one without drafting, and the MTP pass over the prompt
    pairs each row with the next position's spliced embedding: a tower row where the next token is a pad."""
    ids = torch.tensor([0, 1, 2, 241, 240, 240, 240, 242, 105, 3, 17, 9], dtype=torch.long)
    layout = {"offset": [4], "tokens": [3], "output": ["vision_embeds"], "grid": [[1, 2, 6]]}
    torch.manual_seed(3)
    rows = torch.randn(3, 128) * 0.1
    plain, _, _ = _build_engine(0, std=0.1)
    want = sum(_generate(plain, "ref", ids, rows, layout, 12), [])
    engine, sub, lm = _build_engine(k, std=0.1)
    seen = []
    hook = lm.mtp.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    got = _generate(engine, "img", ids, rows, layout, 12)
    hook.remove()
    assert sum(got, []) == want
    # the prefill's MTP pass is the first: its row i embeds token i + 1, so rows 3..5 are the tower's
    torch.testing.assert_close(seen[0][3:6], rows)
    torch.testing.assert_close(seen[0][6], lm.model.embed_tokens(ids[7:8])[0].detach())
    # rows that are the pads' own embeddings draft and accept exactly as the text walk does, step for step
    pads = lm.model.embed_tokens(ids[4:7]).detach()
    assert _generate(engine, "pads", ids, pads, layout, 12) == _generate(engine, "text", ids, None, layout, 12)
