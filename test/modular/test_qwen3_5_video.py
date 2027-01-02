"""Qwen3.5 video input against transformers, on CPU with no weights.

transformers' ``Qwen3VLProcessor`` / ``Qwen3VLVideoProcessor`` and
``Qwen3_5Model.get_rope_index`` are the reference: the expanded prompt ids
(timestamps, sentinels, pads), the video patches and grids, and the 3D MRoPE
positions of a mixed text + image + video prompt must equal theirs exactly.

The checkpoint is a synthetic one built in ``tmp_path`` (a byte-level
tokenizer with Qwen's special tokens, a minimal chat template, the released
processor configs, a tiny model config), so the suite runs offline. Set
``QWEN3_5_CKPT`` to a Qwen3.5 / Qwen3.8 checkpoint directory (metadata files
suffice) to also run it on the real tokenizer and template.

The model-level tests import the engine, so they need Triton (Linux CI).
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.model.components.sampled_token_decoder import MEDIA_EMBEDS, MEDIA_MASK
from mstar.model.multimodal import (
    MEDIA_LAYOUT,
    TEXT,
    VIDEO,
    PromptPart,
    parts_from_modalities,
)
from mstar.model.qwen3_5.video import (
    expand_video_pads,
    group_timestamps,
    torchcodec_unavailable,
)

transformers = pytest.importorskip("transformers")

# Qwen3VLProcessor owns the outer video wrapper. Compare against its installed
# behavior, including versions that collapse the wrapper before expansion.
_NEW_LAYOUT = int(transformers.__version__.split(".")[0]) >= 6 or tuple(
    int(v) for v in transformers.__version__.split(".")[:2]
) >= (5, 10)
needs_new_layout = pytest.mark.skipif(
    not _NEW_LAYOUT,
    reason=f"transformers {transformers.__version__} predates 5.10's video layout and Qwen3.5 classes",
)

SPECIAL_TOKENS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
    "<think>", "</think>",
]

# What Qwen3.5's template does with content parts (or bare strings), system-message
# placement, and enable_thinking.
CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if loop.index0 > 0 and message.role == 'system' -%}"
    "{{ raise_exception('System message must be at the beginning.') }}"
    "{%- endif -%}"
    "{{ '<|im_start|>' + message.role + '\n' }}"
    "{%- if message.content is string -%}{{ message.content }}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image' -%}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}"
    "{%- elif item.type == 'video' -%}{{ '<|vision_start|><|video_pad|><|vision_end|>' }}"
    "{%- elif item.type == 'text' -%}{{ item.text }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{ '<|im_end|>\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{ '<|im_start|>assistant\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is true -%}{{ '<think>\n' }}{%- endif -%}"
    "{%- endif -%}"
)

# The released checkpoints' processor configs (Qwen/Qwen3.5-0.8B).
_PROCESSOR = {
    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
}
PREPROCESSOR_CONFIG = {
    **_PROCESSOR, "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "image_processor_type": "Qwen2VLImageProcessorFast",
}
VIDEO_PREPROCESSOR_CONFIG = {
    **_PROCESSOR, "size": {"longest_edge": 25165824, "shortest_edge": 4096},
    "video_processor_type": "Qwen3VLVideoProcessor",
}


def tiny_config(token_ids: dict[str, int], vocab_size: int) -> dict:
    """A Qwen3.5 ``config.json`` both mstar and transformers parse; tiny so
    ``Qwen3_5Model`` builds on CPU for ``get_rope_index``."""
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": token_ids["<|image_pad|>"],
        "video_token_id": token_ids["<|video_pad|>"],
        "vision_start_token_id": token_ids["<|vision_start|>"],
        "vision_end_token_id": token_ids["<|vision_end|>"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "attn_output_gate": True,
            "eos_token_id": token_ids["<|endoftext|>"],
            "head_dim": 32, "hidden_size": 64, "intermediate_size": 128,
            "layer_types": ["linear_attention", "full_attention"],
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_value_head_dim": 16,
            "max_position_embeddings": 4096, "rms_norm_eps": 1e-6,
            "vocab_size": vocab_size,
            "rope_parameters": {
                "mrope_interleaved": True, "mrope_section": [2, 1, 1],
                "rope_type": "default", "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5", "deepstack_visual_indexes": [], "depth": 1,
            "hidden_act": "gelu_pytorch_tanh", "hidden_size": 32, "in_channels": 3,
            "intermediate_size": 64, "num_heads": 2, "num_position_embeddings": 16,
            "out_hidden_size": 64, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }


def write_synthetic_checkpoint(root: Path) -> Path:
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    byte_chars = pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(sorted(byte_chars))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
    )
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(root)

    ids = {t: fast.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS}
    (root / "config.json").write_text(json.dumps(tiny_config(ids, len(fast))))
    (root / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR_CONFIG))
    (root / "video_preprocessor_config.json").write_text(json.dumps(VIDEO_PREPROCESSOR_CONFIG))
    return root


CHECKPOINTS = ["synthetic"] + (["real"] if os.environ.get("QWEN3_5_CKPT") else [])


@pytest.fixture(scope="module", params=CHECKPOINTS)
def ckpt(request, tmp_path_factory) -> Path:
    if request.param == "real":
        return Path(os.environ["QWEN3_5_CKPT"])
    return write_synthetic_checkpoint(tmp_path_factory.mktemp("qwen3_5_synthetic"))


@pytest.fixture(scope="module")
def model(ckpt):
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel

    return Qwen3_5DenseModel(str(ckpt))


@pytest.fixture(scope="module")
def processor(ckpt):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(ckpt))


@pytest.fixture(scope="module")
def rope_model():
    """``get_rope_index`` is a method; only the vision config's merge size
    is read, so a tiny random model stands in for any checkpoint."""
    from transformers import Qwen3_5Config, Qwen3_5Model

    config = Qwen3_5Config(**tiny_config(
        {t: i for i, t in enumerate(SPECIAL_TOKENS)}, len(SPECIAL_TOKENS) + 256,
    ))
    return Qwen3_5Model(config).eval()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

# (frames, source fps, height, width): sampled at 2 fps, clamped to [4, 768]
VIDEOS = {
    # 2.5 s -> 5 frames: an odd count, so the last group repeats a frame
    "odd": (25, 10.0, 64, 96),
    # 5 s -> 10 frames, 5 groups
    "even": (40, 8.0, 48, 80),
    # 0.3 s -> under min_frames, so 4 frames, 2 groups
    "short": (9, 30.0, 70, 50),
}


def a_video(name: str) -> tuple[torch.Tensor, float]:
    n, fps, h, w = VIDEOS[name]
    gen = torch.Generator().manual_seed(len(name))
    return torch.randint(0, 256, (n, 3, h, w), dtype=torch.uint8, generator=gen), fps


def sampled(video: torch.Tensor, fps: float, video_processor) -> tuple[torch.Tensor, dict]:
    """What `Qwen3_5DenseModel.load_video` returns for a file of these frames
    (`test_mp4_matches_processor` checks the decode itself)."""
    from transformers.video_utils import VideoMetadata

    from mstar.model.components.media_io import video_metadata_dict

    metadata = VideoMetadata(total_num_frames=video.shape[0], fps=fps)
    indices = video_processor.sample_frames(
        metadata, num_frames=video_processor.num_frames, fps=video_processor.fps,
    )
    metadata.frames_indices = indices
    return video[torch.as_tensor(indices)], video_metadata_dict(metadata)


def an_image() -> torch.Tensor:
    # what the data worker sends (`load_image`): uint8 (C, H, W)
    return torch.randint(0, 256, (3, 40, 56), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))


LAYOUTS = {
    "video_then_question": (["video", "text"], ["odd"]),
    "question_then_video": (["text", "video"], ["even"]),
    "mixed": (["text", "image", "text", "video", "text"], ["odd"]),
    "two_videos_around_image": (["video", "image", "video", "text"], ["short", "even"]),
}


def run_both(model, processor, layout: str):
    """mstar's `process_prompt` and the transformers processor on one prompt."""
    from mstar.model.multimodal import as_uint8_chw

    modalities, video_names = LAYOUTS[layout]
    texts = [f"Question {i}: what happens?" for i in range(modalities.count(TEXT))]
    parts = parts_from_modalities(modalities, texts)
    images = [an_image() for _ in range(modalities.count("image"))]
    videos = [a_video(name) for name in video_names]
    frames, metadata = zip(*(sampled(v, fps, model.video_processor) for v, fps in videos), strict=True)

    out = model.process_prompt(
        "\n".join(texts), modalities, ["text"],
        tensors={"image_inputs": images, "video_inputs": list(frames)},
        prompt_parts=parts,
        input_metadata={"video_inputs": list(metadata)},
    )

    content = [
        {"type": TEXT, "text": p.text} if p.modality == TEXT else {"type": p.modality}
        for p in parts
    ]
    text = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    ref = processor(
        text=[text],
        images=[as_uint8_chw(i, truncate=True).permute(1, 2, 0).numpy() for i in images] or None,
        videos=[v for v, _ in videos] or None,
        video_metadata=[{"total_num_frames": v.shape[0], "fps": fps} for v, fps in videos] or None,
        return_tensors="pt",
    )
    return parts, out, ref


def by_modality(modalities, tensors, layout) -> dict[str, list]:
    """The prompt-ordered tower inputs split back into images and videos, each
    with its grid off the media layout's runs (a video's runs are its temporal
    groups, each a one-frame grid)."""
    split = {"image": ([], []), VIDEO: ([], [])}
    pixels, runs = iter(tensors.get("pixel_values", [])), iter(layout["grid"])
    for m in modalities:
        if m != TEXT:
            p = next(pixels)
            t, h, w = next(runs)
            for _ in range(p.shape[0] // (t * h * w) - 1):
                assert next(runs) == [t, h, w]
            split[m][0].append(p)
            split[m][1].append(torch.tensor([p.shape[0] // (h * w), h, w]))
    assert next(runs, None) is None
    return split


# ---------------------------------------------------------------------------
# Pure helpers (no engine import)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_group_timestamps_match_processor(n):
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    indices = [round(i * 7.3) for i in range(n)]
    ref = Qwen3VLProcessor._calculate_timestamps(None, list(indices), 29.97, 2)
    assert group_timestamps(indices, 29.97, 2) == ref


@pytest.mark.parametrize("grid", [[(1, 6, 10)], [(1, 4, 4), (2, 8, 2)], [(1, 2, 2)]], ids=str)
def test_the_position_resample_matches_interpolate(grid):
    """The learned table resampled onto each frame's grid, as upstream's
    ``F.interpolate(align_corners=True)`` (edge reads, no zero padding),
    in the merger's block order."""
    import torch.nn.functional as F

    from mstar.model.components.qwen3_vit import vision_interpolation

    side, merge, dim = 4, 2, 3
    table = torch.randn(side * side, dim, dtype=torch.float64)
    idx, w = vision_interpolation(grid, side, merge)
    ours = (table[idx] * w[:, :, None].double()).sum(1)
    refs = []
    for t, h, wd in grid:
        img = F.interpolate(
            table.T.reshape(1, dim, side, side), size=(h, wd), mode="bilinear", align_corners=True,
        )[0]
        # raster -> merge blocks: (block row, block col, row in block, col in block)
        blocks = img.reshape(dim, h // merge, merge, wd // merge, merge).permute(1, 3, 2, 4, 0)
        refs.append(blocks.reshape(-1, dim).repeat(t, 1))
    assert torch.allclose(ours, torch.cat(refs), atol=1e-6)


def test_expand_video_pads_writes_a_triple_per_group():
    # Check the per-video text passed to the processor without a tokenizer or a pixel pass.
    def replace(texts, *, videos_replacements):
        (text,) = texts
        first, *tails = text.split("<|video_pad|>")
        pairs = zip(videos_replacements, tails, strict=True)
        return [first + "".join(replacement + tail for replacement, tail in pairs)], {}

    processor = SimpleNamespace(
        video_token="<|video_pad|>", vision_start_token="<|vision_start|>",
        vision_end_token="<|vision_end|>", get_text_with_replacements=replace,
    )
    text = "a<|video_pad|>b<|video_pad|>c"
    out = expand_video_pads(text, processor, [[0.25, 1.5], [3.0]])
    assert out == (
        "a<0.2 seconds><|vision_start|><|video_pad|><|vision_end|>"
        "<1.5 seconds><|vision_start|><|video_pad|><|vision_end|>b"
        "<3.0 seconds><|vision_start|><|video_pad|><|vision_end|>c"
    )
    with pytest.raises(ValueError, match="2 video placeholders for 1 videos"):
        expand_video_pads(text, processor, [[0.0]])


# ---------------------------------------------------------------------------
# Against transformers
# ---------------------------------------------------------------------------


def normalized(model, patches: torch.Tensor) -> torch.Tensor:
    """`process_prompt` ships byte patches; the vision encoder normalizes them
    on the device into the processor's pixels."""
    from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule

    encoder = VisionEncoderSubmodule.__new__(VisionEncoderSubmodule)
    encoder._pixel_normalizer = model.pixel_normalizer()
    assert patches.dtype == torch.uint8
    return VisionEncoderSubmodule._normalize(encoder, patches)


@needs_new_layout
def test_wrapped_and_bare_video_pads_in_one_prompt_match_processor(processor):
    text = "a<|vision_start|><|video_pad|><|vision_end|>b<|video_pad|>c"
    clip = torch.zeros((4, 3, 32, 32), dtype=torch.uint8)
    ref = processor(
        text=[text], videos=[clip, clip],
        video_metadata=[{"total_num_frames": 4, "fps": 2.0} for _ in range(2)], return_tensors="pt",
    )
    # Each four-frame clip has two groups centered at 0.25 and 1.25 seconds.
    expanded = expand_video_pads(text, processor, [[0.25, 1.25], [0.25, 1.25]])
    _, h, w = ref["video_grid_thw"][0].tolist()
    pads = h * w // processor.video_processor.merge_size**2
    ids = processor.tokenizer(expanded.replace("<|video_pad|>", "<|video_pad|>" * pads), return_tensors="pt")
    assert torch.equal(ids["input_ids"], ref["input_ids"])


@needs_new_layout
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_prompt_ids_match_processor(model, processor, layout):
    _, out, ref = run_both(model, processor, layout)
    (ids,) = out.new_input_tensors["text_inputs"]
    assert torch.equal(ids, ref["input_ids"][0])


def test_only_a_text_prompt_is_keyed_for_the_prefix_cache(model, processor):
    """A text prompt's one span is keyed, so the prefix cache serves it. An attachment prompt's
    steps carry tensor inputs, which the prefix cache never cuts, and a keyed span in that walk
    makes the preprocess worker refuse the request."""
    from mstar.engine.state.adapters import kv_layouts
    from mstar.model.base import keyed_labels
    from mstar.model.qwen3_5.config import KV_CACHE

    assert keyed_labels(model) == {KV_CACHE: {"main": model.kv_labels()[KV_CACHE]["main"]}}
    question = "Question 0: what happens?"
    text = model.process_prompt(question, [TEXT], ["text"], prompt_parts=parts_from_modalities([TEXT], [question]))
    layouts = kv_layouts(model.declare_state(), text.metadata["state_layout"], text.metadata.get("keyed_spans", {}))
    assert layouts[KV_CACHE]["main"].keyed_count() == 1
    _, out, _ = run_both(model, processor, "mixed")
    layouts = kv_layouts(model.declare_state(), out.metadata["state_layout"], out.metadata.get("keyed_spans", {}))
    assert layouts[KV_CACHE]["main"].keyed_count() == 0


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_patches_and_grids_match_processor(model, processor, layout):
    _, out, ref = run_both(model, processor, layout)
    tensors = out.new_input_tensors
    split = by_modality(LAYOUTS[layout][0], tensors, out.metadata[MEDIA_LAYOUT])
    assert torch.equal(torch.stack(split[VIDEO][1]), ref["video_grid_thw"])
    assert torch.equal(normalized(model, torch.cat(split[VIDEO][0])), ref["pixel_values_videos"])
    if split["image"][0]:
        assert torch.equal(torch.stack(split["image"][1]), ref["image_grid_thw"])
        assert torch.equal(normalized(model, torch.cat(split["image"][0])), ref["pixel_values"])
    # the raw frames are not kept past preprocessing
    assert tensors["video_inputs"] == []


IMAGE_MARK, VIDEO_MARK = -1.0, -2.0


@needs_new_layout
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_vision_walk_matches_get_rope_index(model, processor, rope_model, layout):
    """The schedule and the LLM's media row, against transformers: the
    spliced row's token order and its 3D positions, plus where decode
    resumes."""
    from mstar.model.multimodal import splice_media
    from mstar.model.qwen3_5.config import KV_CACHE
    from mstar.model.qwen3_5.submodules import LLMSubmodule

    _, out, ref = run_both(model, processor, layout)
    tensors = out.new_input_tensors
    step = model._prefill_step(tensors, out.metadata[MEDIA_LAYOUT])
    assert step.walk == "prefill_vision"

    media = out.metadata[MEDIA_LAYOUT]
    (prompt,) = tensors["text_inputs"]
    marks = torch.cat([
        torch.full((n, 1), VIDEO_MARK if int(prompt[offset]) == model.config.video_token_id else IMAGE_MARK)
        for offset, n in zip(media["offset"], media["tokens"], strict=True)
    ])
    llm = LLMSubmodule(nn.Linear(1, 1), model.config, model.vision_config, model.encoders)
    # the stream's counter is keyed by the worker's handle, not the wire id (AGENTS.md invariant 14)
    start = 5
    llm.kv = SimpleNamespace(positions=SimpleNamespace(position=lambda rid, label: {7: start}.get(rid, 0)))
    fwd_info = SimpleNamespace(request_id="r", rid_handle=7, step_metadata=step.step_metadata)
    row = llm._media_inputs(fwd_info, {"text_inputs": [prompt], "vision_embeds": [marks]})

    expected_row = ref["input_ids"][0].float()
    expected_row[ref["input_ids"][0] == model.config.image_token_id] = IMAGE_MARK
    expected_row[ref["input_ids"][0] == model.config.video_token_id] = VIDEO_MARK
    spliced = splice_media(
        row.input_ids.float()[:, None], row.tensor_inputs[MEDIA_MASK], row.tensor_inputs[MEDIA_EMBEDS],
    )
    assert torch.equal(spliced[:, 0], expected_row)

    positions, _ = rope_model.get_rope_index(
        ref["input_ids"], ref["mm_token_type_ids"],
        image_grid_thw=ref.get("image_grid_thw"), video_grid_thw=ref["video_grid_thw"],
    )
    assert torch.equal(row.custom_pos_ids.long(), positions[:, 0] + start)
    # decode resumes where transformers' rope delta puts it
    assert row.resource_step_info == int(positions.max()) + 1
    spans = out.metadata["state_layout"][KV_CACHE]["main"].spans
    assert sum(span.length for span in spans) == row.input_seq_len
    assert sum(span.advance for span in spans) == row.resource_step_info

    # cut every 7 tokens, some inside an image, the chunks add up to the row, and each moves the counter past the
    # largest position so far
    ends = [*range(7, row.input_seq_len, 7), row.input_seq_len]
    chunks = [
        llm.split_inputs("prefill_vision", fwd_info, row, a, b) for a, b in zip([0, *ends], ends, strict=False)
    ]
    assert torch.equal(torch.cat([c.input_ids for c in chunks]), row.input_ids)
    assert torch.equal(torch.cat([c.custom_pos_ids for c in chunks], dim=-1), row.custom_pos_ids)
    embeds = [c.tensor_inputs[MEDIA_EMBEDS] for c in chunks if c.tensor_inputs]
    assert torch.equal(torch.cat(embeds), row.tensor_inputs[MEDIA_EMBEDS])
    moved = itertools.accumulate(c.resource_step_info for c in chunks)
    assert list(moved) == [int(positions[..., :end].max()) + 1 for end in ends]


@needs_new_layout
def test_image_prompts_share_the_text_prompts_budget(model):
    """Without one, a step holds up to four whole image prompts, more than any step boot measures."""
    policies = model.chunking_policy_of()
    assert policies["LLM", "prefill_vision"] == policies["LLM", "prefill_text"]


def test_mp4_matches_processor(model, processor, tmp_path):
    """The decode itself: an mp4 through `load_video`, against the processor
    reading the same file."""
    if reason := torchcodec_unavailable():
        pytest.skip(f"torchcodec with FFmpeg is the decoder under test; {reason}")
    av = pytest.importorskip("av")

    video, fps = a_video("odd")
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.height, stream.width = video.shape[-2:]
        stream.pix_fmt = "yuv420p"
        for frame in video.permute(0, 2, 3, 1).numpy():
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())

    loaded = model.load_video(str(path), "cpu")
    out = model.process_prompt(
        "What happens?", ["video", "text"], ["text"],
        tensors={"video_inputs": [loaded.data]},
        input_metadata={"video_inputs": [loaded.metadata]},
    )
    ref = processor.video_processor(videos=[str(path)], return_tensors="pt")
    t, h, w = ref["video_grid_thw"][0].tolist()
    assert out.metadata[MEDIA_LAYOUT]["grid"] == [[1, h, w]] * t
    assert torch.equal(normalized(model, out.new_input_tensors["pixel_values"][0]), ref["pixel_values_videos"])


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_more_frame_groups_than_a_replay_holds_is_accepted(model):
    """Many tiny frame groups fit the top patch bucket but overflow a replay's
    segment ceiling; the encoder runs them eagerly, so intake takes them."""
    from mstar.model.qwen3_5.config import VISION_ATTN
    from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule

    limit = model.kernel_settings()[VISION_ATTN]["max_segments_per_step"]
    n = 2 * (limit + 1)
    video = torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8)
    frames, metadata = sampled(video, 2.0, model.video_processor)
    out = model.process_prompt(
        "", ["video"], ["text"],
        tensors={"video_inputs": [frames]},
        input_metadata={"video_inputs": [metadata]},
    )
    grids = out.metadata[MEDIA_LAYOUT]["grid"]
    assert len(grids) > limit
    assert sum(t * h * w for t, h, w in grids) <= VisionEncoderSubmodule.BLOCK_LOOP_PATCH_BUCKETS[-1]


def _encoder(max_segments: int):
    """A vision encoder bound to a ragged attention resource with this ceiling."""
    from mstar.engine.state import Array, Attend, Block, KVEntry, Read
    from mstar.engine.state.adapters import StateSetup, _resolve, build_handle
    from mstar.model.qwen3_5.config import VISION_ATTN, VISION_TOKENS, Qwen3_5VisionConfig
    from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule

    config = Qwen3_5VisionConfig(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=2, in_channels=3,
        patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
        num_position_embeddings=16, out_hidden_size=64,
    )
    encoder = VisionEncoderSubmodule(nn.Linear(1, 1), config, "vision_embeds", (torch.zeros(1), torch.ones(1)))
    array = Array(VISION_TOKENS, nodes={"vision_encoder"}, layers={0}, entry=KVEntry(heads=2, head_dim=16), max_len=0,
                  reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=2))})
    ragged = SimpleNamespace(max_segments_per_step=max_segments, run=lambda *args, **kwargs: None)
    encoder.vision = build_handle(array, {VISION_ATTN: ragged}, _resolve([array], StateSetup()))
    return encoder


def test_the_vision_compile_regions_take_their_start_up_examples():
    """The engine compiles and warms `compile_regions` with these calls at
    start-up, on an accelerator only. Run eagerly here: a call a region
    refuses would first fail a GPU worker's boot, and a merger row unlike the
    block loop's output would compile again on the first image."""
    from mstar.model.qwen3_5.components.vision import Qwen3_5VisionModel
    from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule

    config = _encoder(max_segments=4).config
    encoder = VisionEncoderSubmodule(
        Qwen3_5VisionModel(config), config, "vision_embeds", (torch.zeros(1), torch.ones(1)),
    )
    regions = encoder.compile_regions()
    assert set(regions) == {"model.embed", "model.merger"} | {f"model.blocks.{i}" for i in range(config.depth)}
    with torch.no_grad():
        hidden, _, _ = encoder.model.embed(*regions["model.embed"][0])
        (rows,) = regions["model.merger"][0]
        assert rows.shape == hidden.shape and rows.dtype == hidden.dtype
        encoder.model.merger(rows)


def test_vision_block_loop_leases_only_what_a_replay_holds():
    """The captured block loop declares `can_lease`: a request whose
    segments exceed a replay's plan gets no slot."""
    from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP
    from mstar.model.submodule_base import NodeInputs

    encoder = _encoder(max_segments=4)
    config = encoder.get_piecewise_accelerator_graph_configs(
        torch.device("cpu"), torch.bfloat16,
    )[VISION_BLOCK_LOOP]

    def request(segments: int) -> NodeInputs:
        return NodeInputs(input_seq_len=16 * segments, resource_step_info={"main": (16,) * segments})

    assert config.lease_before_step
    assert config.can_lease([request(4)])
    assert not config.can_lease([request(5)])
    # a batched step replays as one row, so its requests share the ceiling
    assert config.one_row_per_step
    assert config.can_lease([request(2), request(2)])
    assert not config.can_lease([request(2), request(3)])


def test_a_tower_that_runs_in_passes_leases_every_step():
    """Its region plans each pass, so it takes the step whatever its size, and runs what no replay holds eagerly."""
    from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP

    encoder = _encoder(max_segments=4)
    encoder.max_pass_patches = 64
    config = encoder.get_piecewise_accelerator_graph_configs(torch.device("cpu"), torch.bfloat16)[VISION_BLOCK_LOOP]
    assert config.can_lease is None and config.eager_fallback


def test_vision_block_loop_replays_exactly_when_leased():
    """The forward replays when its step leased the region and runs eagerly
    otherwise, whatever the runner's buckets allow: ``can_lease`` may have
    refused a batch that fits one. A replay plans the frames under the one
    label."""
    from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP

    class Runner:
        def run(self, **kwargs):
            self.ran = kwargs
            return SimpleNamespace(get_view=lambda name: "replayed")

    encoder, runner = _encoder(max_segments=4), Runner()
    hidden = cos = sin = torch.zeros(8, 32)

    def replay(leases):
        engine_inputs = SimpleNamespace(
            piecewise_runners={VISION_BLOCK_LOOP: runner}, piecewise_leases=leases, request_ids=["r"],
        )
        return encoder._replay_block_loop(engine_inputs, hidden, cos, sin, {"main": (4, 4)})

    assert replay({}) is None
    assert not hasattr(runner, "ran")
    assert replay({VISION_BLOCK_LOOP: object()}).get_view("hidden") == "replayed"
    assert runner.ran["seq_lens"] == [4, 4]
    assert runner.ran["label_seq_lens"] == {"main": [4, 4]}
    assert not runner.ran["eager"]


def test_a_pass_with_more_segments_than_a_replay_plans_runs_eagerly():
    """Its patches fit a captured bucket, so the region would otherwise replay it."""
    from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP

    encoder, ran = _encoder(max_segments=4), {}
    hidden = torch.zeros(10, 32)
    engine_inputs = SimpleNamespace(
        piecewise_runners={VISION_BLOCK_LOOP: SimpleNamespace(run=lambda **kwargs: ran.update(kwargs))},
        piecewise_leases={VISION_BLOCK_LOOP: object()}, request_ids=["r"],
    )
    encoder._replay_block_loop(engine_inputs, hidden, hidden, hidden, {"main": (2,) * 5})
    assert ran["eager"]


def test_the_replayed_region_declares_what_the_eager_step_would():
    """One declaration serves the eager step and the region: at capture
    (no labels) each label plans the bucket's span, at replay the frames."""
    from mstar.model.components.block_loop_encoder import VISION_BLOCK_LOOP
    from mstar.model.qwen3_5.config import VISION_TOKENS
    from mstar.model.submodule_base import NodeInputs

    encoder = _encoder(max_segments=4)
    region = encoder.get_piecewise_accelerator_graph_configs(
        torch.device("cpu"), torch.bfloat16,
    )[VISION_BLOCK_LOOP]

    def spans(step):
        return [(seg.request_id, seg.label, seg.span) for seg in step.segments]

    eager = encoder.declare_step(
        "prefill_vision", ["r"], [NodeInputs(input_seq_len=8, resource_step_info={"main": (4, 4)})],
    )
    replayed = region.declare_step(["r"], [8], label_seq_lens={"main": [4, 4]})
    assert spans(eager) == spans(replayed) == [("r", "main", 4), ("r", "main", 4)]
    assert set(eager.state) == set(replayed.state) == {VISION_TOKENS}
    assert spans(region.declare_step(["r"], [256])) == [("r", "main", 256)]
    # leased, the region declares the node's whole step
    leased = encoder.declare_step(
        "prefill_vision", ["r"], [NodeInputs(input_seq_len=8, resource_step_info={"main": (4, 4)})],
        piecewise_leases={VISION_BLOCK_LOOP: object()},
    )
    assert leased is None


def test_vision_batch_that_overflows_one_replay_runs_request_by_request():
    """Requests that fit a replay alone but not together are not packed into
    one eager step: ``can_batch`` refuses, and each replays on its own."""
    from mstar.model.qwen3_5.submodules import VisionEncoderSubmodule
    from mstar.model.submodule_base import NodeInputs

    encoder = _encoder(max_segments=4)
    top = VisionEncoderSubmodule.BLOCK_LOOP_PATCH_BUCKETS[-1]

    def request(patches: int, segments: int = 1) -> NodeInputs:
        return NodeInputs(input_seq_len=patches, resource_step_info={"main": (patches // segments,) * segments})

    assert encoder.can_batch(None, [request(top // 2), request(top // 2)])
    assert not encoder.can_batch(None, [request(top // 2), request(top // 2 + 256)])
    assert not encoder.can_batch(None, [request(64, 2), request(64, 3)])


def test_a_vision_request_too_large_for_a_replay_gets_a_step_of_its_own():
    """The scheduler groups vision requests by `cg_key_info`: requests that fit
    a replay alone share steps, and one past the top patch bucket or the
    segment ceiling is a group of its own, so a long video's embeddings are
    not held back for its batch's others. The engine splits a node whose only
    capture is a piecewise region."""
    from mstar.testing_utils.engine import make_engine, make_mgmt

    encoder = _encoder(max_segments=4)

    def info(*grid):
        layout = {"grid": list(grid), "output": [encoder.output] * len(grid)}
        return SimpleNamespace(step_metadata={MEDIA_LAYOUT: layout})

    image, video, frames = info((1, 16, 16)), info((2, 128, 128)), info((5, 16, 16))
    assert encoder.cg_key_info("prefill_vision", {1: image}) is None
    assert encoder.cg_key_info("prefill_vision", {2: video}) == (2,)
    assert encoder.cg_key_info("prefill_vision", {3: frames}) == (3,)

    engine = make_engine(
        _submodules={"vision_encoder": make_mgmt(encoder, piecewise_runners={"vision_block_loop": object()})},
    )
    assert engine.splits_by_capture_key("vision_encoder", "prefill_vision")
    assert engine.capture_group("vision_encoder", "prefill_vision", 2, video) == (2,)
    assert engine.capture_group("vision_encoder", "prefill_vision", 1, image) is None


def test_vision_encoder_refuses_patches_it_would_not_normalize():
    with pytest.raises(ValueError, match="uint8"):
        _encoder(max_segments=4)._normalize(torch.zeros(2, 3))


def test_a_bad_layout_is_refused_before_the_video_is_preprocessed(model, monkeypatch):
    """A literal `<|video_pad|>` in the user's text leaves the prompt with
    more video placeholders than videos; that 400s before the processor
    spends any time resizing frames."""
    video, fps = a_video("odd")
    frames, metadata = sampled(video, fps, model.video_processor)

    def must_not_run(*args, **kwargs):
        raise AssertionError("the video was preprocessed before the layout was checked")

    monkeypatch.setattr(model, "_preprocess_video", must_not_run)
    with pytest.raises(ValueError, match="video placeholders"):
        model.process_prompt(
            "look: <|video_pad|>", ["text", "video"], ["text"],
            tensors={"video_inputs": [frames]},
            input_metadata={"video_inputs": [metadata]},
        )


def test_an_undecodable_video_is_a_client_error(model, tmp_path):
    """A corrupt upload is the client's input: ValueError (a 400), not the
    decoder's RuntimeError (a 500)."""
    if reason := torchcodec_unavailable():
        pytest.skip(f"torchcodec with FFmpeg is the decoder under test; {reason}")
    from mstar.model.qwen3_5.video import sample_video

    path = tmp_path / "broken.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"not a video" * 64)
    with pytest.raises(ValueError, match="could not decode"):
        sample_video(str(path), model.video_processor)


def _header_only_loader(monkeypatch, height, width, total=600, fps=30.0) -> list[int]:
    """transformers' torchcodec reader without torchcodec: a header of this
    size, then the sampler, then a decode recorded as its frame count."""
    from transformers import video_utils
    from transformers.video_utils import VideoMetadata

    from mstar.model.qwen3_5 import video as video_module

    decoded = []

    def load_video(path, backend, sample_indices_fn):
        metadata = VideoMetadata(total_num_frames=total, fps=fps, height=height, width=width)
        indices = sample_indices_fn(metadata=metadata)
        decoded.append(len(indices))
        metadata.frames_indices = indices
        return torch.zeros(len(indices), 3, 1, 1, dtype=torch.uint8), metadata

    monkeypatch.setattr(video_utils, "load_video", load_video)
    monkeypatch.setattr(video_module, "torchcodec_unavailable", lambda: None)
    return decoded


def test_the_video_byte_cap_holds_before_decoding(model, tmp_path, monkeypatch):
    """`MSTAR_MAX_VIDEO_BYTES` counts the frames the processor samples, from
    the header, so a video over it is refused before any frame is decoded."""
    from transformers.video_utils import VideoMetadata

    from mstar.model.qwen3_5.video import sample_video

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"")
    decoded = _header_only_loader(monkeypatch, height=1080, width=1920)
    processor = model.video_processor
    n = len(processor.sample_frames(
        VideoMetadata(total_num_frames=600, fps=30.0), num_frames=processor.num_frames, fps=processor.fps,
    ))

    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(n * 1080 * 1920 * 3))
    sample_video(str(path), processor)
    assert decoded == [n]

    monkeypatch.setenv("MSTAR_MAX_VIDEO_BYTES", str(n * 1080 * 1920 * 3 - 1))
    with pytest.raises(ValueError, match="MSTAR_MAX_VIDEO_BYTES"):
        sample_video(str(path), processor)
    assert decoded == [n]


def test_a_video_with_no_frame_size_is_refused(model, tmp_path, monkeypatch):
    """Without a frame size the decode can't be bounded, so it doesn't start."""
    from mstar.model.qwen3_5.video import sample_video

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"")
    decoded = _header_only_loader(monkeypatch, height=None, width=None)
    with pytest.raises(ValueError, match="no frame size"):
        sample_video(str(path), model.video_processor)
    assert decoded == []


def test_a_video_the_processor_samples_no_frame_from_is_refused(model, tmp_path, monkeypatch):
    """A header of no frames samples none, even with Qwen's floor: refused before any decode."""
    from mstar.model.qwen3_5.video import sample_video

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"")
    decoded = _header_only_loader(monkeypatch, height=48, width=64, total=0)
    with pytest.raises(ValueError, match="too short"):
        sample_video(str(path), model.video_processor)
    assert decoded == []


def test_the_vision_node_boots_on_an_image_processor_the_video_one_disagrees_with(tmp_path):
    """Only a video needs the video processor: a checkpoint whose image
    processor normalizes otherwise than its video processor (one with no video
    config gets the class defaults) still builds the vision node's normalizer,
    and refuses a video."""
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel

    root = write_synthetic_checkpoint(tmp_path)
    (root / "preprocessor_config.json").write_text(json.dumps({**PREPROCESSOR_CONFIG, "image_mean": [0.4] * 3}))
    model = Qwen3_5DenseModel(str(root))
    mean, _ = model.pixel_normalizer()
    assert torch.allclose(mean, torch.full_like(mean, 0.4 * 255))
    with pytest.raises(ValueError, match="image_mean"):
        _ = model.video_processor


@pytest.mark.parametrize("height", [1, 3, 4])
def test_an_image_a_few_pixels_tall_is_read_as_height_width_channels(model, height):
    """Handed HWC without a format, the processor guesses CHW when the first side is 1, 3 or 4."""
    image = torch.randint(0, 256, (3, height, 64), dtype=torch.uint8)
    out = model.process_prompt("Describe.", ["image", "text"], ["text"], tensors={"image_inputs": [image]})
    (_, rows, cols), = out.metadata[MEDIA_LAYOUT]["grid"]
    assert rows < cols, "a wide image's patch grid is wide"


def test_the_served_encoder_runs_in_passes_of_the_largest_image(model, monkeypatch):
    from mstar.model.qwen3_5 import weight_loader

    monkeypatch.setattr(model, "_resolve_weights", lambda: None)
    monkeypatch.setattr(weight_loader, "load_qwen3_5_vision_weights", lambda *args, **kwargs: None)
    served = model._create_submodule("vision_encoder", "cpu", model.get_node_precision("vision_encoder"), None)
    assert served.max_pass_patches == 65536


def test_the_model_pickles_for_its_workers(model):
    """The server pickles the Model into every worker process it spawns."""
    import pickle

    assert len(pickle.loads(pickle.dumps(model)).media) == len(model.media)


def test_the_checkpoint_sampling_defaults_reach_the_sampler(tmp_path):
    """The checkpoint's generation_config applies under the request, and its
    min_p turns the sampler's min-p filter on."""
    from mstar.engine.state.adapters import node_resources, sampling_configs
    from mstar.model.qwen3_5.config import SAMPLER
    from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel

    ckpt = write_synthetic_checkpoint(tmp_path)
    (ckpt / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "top_k": 20, "min_p": 0.05}))
    model = Qwen3_5DenseModel(str(ckpt))
    (spec,) = [s for s in node_resources(model) if s.resource_key == SAMPLER]
    settings = model.get_request_resource_configs([], [], {"min_p": 0.2})
    cfg = sampling_configs(settings, model.declare_state())[SAMPLER]
    cfg.validate(spec)
    assert (spec.enable_min_p, cfg.temperature, cfg.top_k, cfg.min_p) == (True, 0.6, 20, 0.2)


def test_still_refuses_audio(model):
    with pytest.raises(ValueError, match="no audio path"):
        model.process_prompt(
            "hi", ["audio", "text"], ["text"], tensors={"audio_inputs": [torch.zeros(16)]},
        )


def test_video_needs_its_sampling_metadata(model):
    video, fps = a_video("odd")
    frames, _ = sampled(video, fps, model.video_processor)
    with pytest.raises(ValueError, match="sampling metadata"):
        model.process_prompt("hi", ["video", "text"], ["text"], tensors={"video_inputs": [frames]})


def test_the_layout_places_every_pad(model, processor):
    """Each laid-out run covers exactly its pads in the expanded prompt, and
    the runs' tokens sum to the tower's merged tokens."""
    _, out, _ = run_both(model, processor, "two_videos_around_image")
    (ids,) = out.new_input_tensors["text_inputs"]
    layout = out.metadata[MEDIA_LAYOUT]
    pads = set(model._pad_ids().values())
    covered = torch.zeros_like(ids, dtype=torch.bool)
    for offset, n in zip(layout["offset"], layout["tokens"], strict=True):
        assert all(int(t) in pads for t in ids[offset:offset + n])
        covered[offset:offset + n] = True
    assert torch.equal(covered, torch.isin(ids, torch.tensor(sorted(pads))))
    merge = model.vision_config.spatial_merge_size ** 2
    assert sum(layout["tokens"]) == sum(p.shape[0] for p in out.new_input_tensors["pixel_values"]) // merge


def test_image_prompts_and_text_only_walk(model):
    """Text-only stays on `prefill_text`; image-only, bare-string adjacent
    images, and RGBA inputs render as one media row with host-side grids."""
    text_out = model.process_prompt("just text", ["text"], ["text"], tensors={})
    assert model._prefill_step({"text_inputs": list(text_out.new_input_tensors["text_inputs"])}).walk == "prefill_text"

    img_only = model.process_prompt(None, ["image"], ["text"], tensors={"image_inputs": [an_image()]})
    assert len(img_only.metadata[MEDIA_LAYOUT]["grid"]) == 1
    assert len(img_only.new_input_tensors["pixel_values"]) == 1
    assert "image_grid_thw" not in img_only.new_input_tensors
    assert len(img_only.new_input_tensors["text_inputs"]) == 1

    adjacent = model.process_prompt(
        "Compare these.", ["text", "image", "text", "image"], ["text"],
        tensors={"image_inputs": [an_image(), an_image()]},
    )
    assert len(adjacent.metadata[MEDIA_LAYOUT]["offset"]) == 2
    assert len(adjacent.new_input_tensors["text_inputs"]) == 1

    rgba = torch.rand(4, 40, 56, generator=torch.Generator().manual_seed(0))
    rgba_out = model.process_prompt("Describe.", ["image", "text"], ["text"], tensors={"image_inputs": [rgba]})
    assert rgba_out.new_input_tensors["pixel_values"][0].shape[0] > 0


def test_bad_image_and_prompt_inputs_are_refused(model, tmp_path):
    from mstar.api_server.openai.adapters import flatten_messages

    with pytest.raises(ValueError, match="placement mismatch"):
        model.process_prompt(
            "look <|image_pad|>", ["text", "image"], ["text"], tensors={"image_inputs": [an_image()]},
        )
    with pytest.raises(ValueError, match="layout declares"):
        model.process_prompt(
            "Describe these.", ["image", "image", "text"], ["text"], tensors={"image_inputs": [an_image()]},
        )
    with pytest.raises(ValueError, match="no text and no attachments"):
        model.process_prompt(None, ["text"], ["text"])
    with pytest.raises(ValueError, match="nothing to prefill"):
        model.walk_plan("LLM", ["text"], ["text"], {}, {})

    # A misplaced system message reaches the checkpoint's Jinja template and is re-raised as ValueError.
    bad_chat = [
        {"role": "user", "content": "My name is Ada."},
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is my name?"},
    ]
    text, _, in_mods, parts = flatten_messages(bad_chat, tmp_path)
    with pytest.raises(ValueError, match="System message must be at the beginning"):
        model.process_prompt(text, in_mods, ["text"], prompt_parts=parts)


def test_a_two_turn_chat_renders_as_its_template_renders_its_messages(model, tmp_path):
    """Each message reaches the template as its own turn, on both the synthetic
    checkpoint and ``QWEN3_5_CKPT`` when set."""
    from mstar.api_server.openai.adapters import flatten_messages

    chat = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "My name is Ada."},
        {"role": "assistant", "content": "Hello Ada."},
        {"role": "user", "content": "What is my name?"},
    ]
    text, _, in_mods, parts = flatten_messages(chat, tmp_path)
    [ids] = model.process_prompt(text, in_mods, ["text"], prompt_parts=parts).new_input_tensors["text_inputs"]
    rendered = model.tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    assert ids.tolist() == model.tokenizer(rendered)["input_ids"], (
        "the chat reached the template as one user message, its turns glued together"
    )


# ---------------------------------------------------------------------------
# OpenAI adapter
# ---------------------------------------------------------------------------


def test_adapter_maps_video_url_to_a_video_attachment(tmp_path):
    import base64

    from mstar.api_server.openai.adapters import Qwen3_5Adapter
    from mstar.api_server.openai.protocol import ChatCompletionRequest

    data = base64.b64encode(b"\x00\x00\x00\x18ftypmp42").decode()
    req = ChatCompletionRequest(messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What happens?"},
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{data}"}},
            {"type": "text", "text": "Answer briefly."},
        ],
    }])
    args = Qwen3_5Adapter().chat_to_request(req, tmp_path)
    assert args.input_modalities == ["text", "video", "text"]
    assert list(args.file_paths) == ["video"]
    (path,) = args.file_paths["video"]
    assert Path(path).suffix == ".mp4" and Path(path).read_bytes().startswith(b"\x00\x00\x00\x18")
    assert [p.modality for p in args.prompt_parts] == ["text", "video", "text"]
    assert args.prompt_parts[1] == PromptPart(modality="video", index=0, role="user")


@pytest.mark.parametrize("samples", [0, 2])
@pytest.mark.parametrize("layout", ["images", "mixed"])
def test_a_rebuilt_media_prompt_holds_the_slots_and_positions_of_an_uninterrupted_run(model, layout, samples):
    """A dropped chat with images or video is rebuilt from its kept ids and host copies of its encoder output, into
    the slots and pages it held, and decode resumes at the position it left."""
    from test_worker_rebuild import NODE, R, _worker

    from mstar.communication.tensors import LocalTransferEngine
    from mstar.engine.resources import StepAllowance, StepContext
    from mstar.engine.resources.kv.config import KVReqConfig, KVStep, PagedKVConfig
    from mstar.engine.resources.kv.manager import KVManager
    from mstar.engine.resources.kv.transfer import TransferEngineInfo
    from mstar.engine.resources.position.config import PositionConfig, PositionStep
    from mstar.engine.resources.position.manager import RopeManager
    from mstar.engine.resources.step import Segment
    from mstar.engine.state.adapters import kv_layouts
    from mstar.model.qwen3_5.config import KV_CACHE
    from mstar.model.qwen3_5.submodules import LLMSubmodule
    from mstar.worker.executing_batch import build_executing_batch
    from mstar.worker.host_pool import HostPool
    from mstar.worker.micro_scheduler import ScheduledBatch
    from mstar.worker.rebuild import NodeWrites, Rebuilds

    modalities, video_names = {"images": (["text", "image", "text", "image", "text"], []), **LAYOUTS}[layout]
    texts = [f"Question {i}: what happens?" for i in range(modalities.count(TEXT))]
    videos = [sampled(*a_video(name), model.video_processor) for name in video_names]
    out = model.process_prompt(
        "\n".join(texts), modalities, ["text"],
        tensors={"image_inputs": [an_image() for _ in range(modalities.count("image"))],
                 "video_inputs": [frames for frames, _ in videos]},
        prompt_parts=parts_from_modalities(modalities, texts),
        input_metadata={"video_inputs": [metadata for _, metadata in videos]},
    )
    layouts = kv_layouts(model.declare_state(), out.metadata["state_layout"], out.metadata.get("keyed_spans", {}))
    tensors, kv_layout = out.new_input_tensors, layouts[KV_CACHE]["main"]
    step = model._prefill_step(tensors, out.metadata[MEDIA_LAYOUT])
    rows = sum(out.metadata[MEDIA_LAYOUT]["tokens"])
    copied = {"vision_embeds": [torch.full((rows, model.config.hidden_size), IMAGE_MARK)]}
    llm = LLMSubmodule(nn.Linear(1, 1), model.config, model.vision_config, model.encoders)
    rope = RopeManager(PositionConfig(kv_cache="kv"), torch.device("cpu"))
    llm.kv = SimpleNamespace(positions=rope)
    metadata = {"is_prefill": True, **step.step_metadata}
    kv = KVManager(
        cfg=PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=4096, max_num_pages=64, page_size=16),
        name="kv", joint_comm_group=None, device=torch.device("cpu"), dtype=torch.float32,
        transfer_engine_info=TransferEngineInfo("h", "h", LocalTransferEngine("h")),
    )

    def write(walk, row=None):
        """A decode step when ``row`` is None, else a ``step.walk`` row."""
        span = 1 if row is None else row.input_seq_len
        advance = None if row is None else llm.declare_step(walk, [R], [row]).state[KV_CACHE].advance
        segments = (Segment(R, "main", span),)
        kv_step, ctx = KVStep(segments=segments), StepContext((R,), walk, 0, False)
        assert kv.admit(kv_step, ctx).ok
        kv.plan(kv_step, ctx)
        kv.commit(kv_step, ctx)
        rope.commit(PositionStep(segments=segments, advance=advance), ctx)

    config = KVReqConfig()
    config.apply_conductor_config(kv_layout={"main": kv_layout.row()}, loop_caps={"decode_loop": 8})
    kv.ingest_request(R, config)
    rope.ingest_request(R)
    (ids,) = tensors["text_inputs"]
    prefill = llm._media_inputs(
        SimpleNamespace(request_id=R, rid_handle=R, step_metadata=metadata), {"text_inputs": [ids], **copied},
    )
    for walk, row in ((step.walk, prefill), *[("decode", None)] * samples):
        write(walk, row)
    stream = kv._streams[R]["main"]
    held = (stream.stored_len, len(stream.page_indices), rope.position(R, "main"))
    kv.drop(R, held[0])
    rope.drop(R, held[0])
    w, eng = _worker(rebuilds=Rebuilds(
        model.rebuild_policies(), model.get_graph_walk_graphs(), HostPool(1 << 20, torch.device("cpu")),
        StepAllowance(), {NODE: torch.float32},
    ))
    writes = {"kv": {NODE: NodeWrites(frozenset({step.walk, "decode"}), frozenset({"decode_loop"}))}}
    ingested = w._rebuilds.ingest_request(R, writes, {"kv": config.kv_layout.values()}, unpausable=False)
    assert ingested.rebuildable["kv"], (
        "a chat with images or video would be guaranteed"
    )
    prefilled = SimpleNamespace(
        node_name=NODE, request_ids=[R],
        per_request_info={R: SimpleNamespace(graph_walk=step.walk, step_metadata=metadata)},
        per_request_input_tensors={R: {"text_inputs": [ids], **copied}},
        step_context=StepContext((R,), step.walk, 0, False), cached_rids=set(), completion_event=None, chunk_ranges={},
    )
    w._rebuilds.record(prefilled)
    w._rebuilds.flush()
    # the samples before 9 are in the KV, and 9 is the next decode step's input; one is an image pad
    tail = [model._pad_ids()["image"], 8][:samples]
    w._rebuilds.kept(R, NODE).sampled.extend([*tail, 9])
    eng.dropped.append(R)
    assert w._rebuilds.tokens(R, NODE, None) == held[0], "the drop would refuse the request"
    kv.prepare_rebuild(R, w._rebuilds.start(R, NODE, None))
    batch = build_executing_batch(
        w.pipeline._services, ScheduledBatch(NODE, step.walk, {R: 0}, rebuild_rids=frozenset({R})),
    )
    # the stub worker registers no rid handles, and the rope pool here is keyed by the request id
    batch.per_request_info[R].rid_handle = R
    rebuilt = llm._media_inputs(batch.per_request_info[R], batch.per_request_input_tensors[R])
    write(step.walk, rebuilt)

    advance = prefill.resource_step_info
    after = torch.arange(advance, advance + samples).expand(3, -1)
    assert torch.equal(rebuilt.input_ids, torch.cat([ids, torch.tensor(tail, dtype=ids.dtype)])), (
        "the rebuild row would read other ids"
    )
    assert torch.equal(rebuilt.tensor_inputs[MEDIA_EMBEDS], copied["vision_embeds"][0]), (
        "the rebuild row would splice in other encoder output"
    )
    # the ids sampled since take no encoder row, the pad among them included
    unmasked = torch.zeros(samples, dtype=torch.bool)
    assert torch.equal(rebuilt.tensor_inputs[MEDIA_MASK], torch.cat([prefill.tensor_inputs[MEDIA_MASK], unmasked])), (
        "a sampled id would take an encoder row"
    )
    assert torch.equal(rebuilt.custom_pos_ids.long(), torch.cat([prefill.custom_pos_ids.long(), after], dim=1)), (
        "decode would resume at another position"
    )
    stream = kv._streams[R]["main"]
    assert (stream.stored_len, len(stream.page_indices), rope.position(R, "main")) == held, (
        "the rebuilt KV would sit in other slots, or decode would resume at another position"
    )


def test_patch_embed_matmul_matches_its_conv():
    # The patch embed runs its stride=kernel Conv3d as one GEMM over flattened
    # patches; the checkpoint's conv weights must mean the same thing either way.
    from mstar.model.qwen3_5.components.vision import VisionPatchEmbed
    from mstar.model.qwen3_5.config import Qwen3_5VisionConfig

    torch.manual_seed(0)
    config = Qwen3_5VisionConfig(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=2, in_channels=3,
        patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
        num_position_embeddings=16, out_hidden_size=32,
    )
    embed = VisionPatchEmbed(config).double()
    patches = torch.randn(10, 3 * 2 * 4 * 4, dtype=torch.float64)
    proj = embed.proj
    conv = torch.nn.functional.conv3d(patches.view(-1, 3, 2, 4, 4), proj.weight, proj.bias, stride=proj.stride)
    conv = conv.view(-1, 32)
    torch.testing.assert_close(embed(patches), conv)


def test_position_table_resample_matches_bilinear_interpolate():
    # The tower resamples its learned square position table onto each frame's
    # grid by gathering 2x2 taps on the host; that must be the reference's
    # align_corners bilinear interpolate, in merge-block order, per frame.
    import torch.nn.functional as F

    from mstar.model.components.qwen3_vit import vision_interpolation

    side, merge, dim = 6, 2, 3
    table = torch.randn(side, side, dim, dtype=torch.float64)
    grid = [(1, 4, 8), (3, 10, 6), (2, 4, 8)]
    indices, weights = vision_interpolation(grid, side, merge)
    got = (table.reshape(side * side, dim)[indices] * weights[..., None].double()).sum(1)

    expected = []
    for t, h, w in grid:
        frame = F.interpolate(table.permute(2, 0, 1)[None], size=(h, w), mode="bilinear", align_corners=True)
        frame = frame[0].permute(1, 2, 0).reshape(h // merge, merge, w // merge, merge, dim)
        expected.append(frame.permute(0, 2, 1, 3, 4).reshape(h * w, dim).repeat(t, 1))
    torch.testing.assert_close(got, torch.cat(expected), rtol=1e-6, atol=1e-6)


def test_vision_blocks_share_one_compiled_frame():
    # The encoder compiles each block as its own region; that only saves the
    # unrolled loop's trace if every block reuses one Dynamo frame, i.e. no
    # block holds per-instance state Dynamo would guard on.
    from torch._dynamo.testing import CompileCounter

    from mstar.model.qwen3_5.components.vision import VisionBlock
    from mstar.model.qwen3_5.config import VISION_ATTN, Qwen3_5VisionConfig

    config = Qwen3_5VisionConfig(
        depth=3, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3,
        patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
        num_position_embeddings=16, out_hidden_size=16,
    )
    attn = SimpleNamespace(run=lambda q, k, v, label: v)  # one ragged-attention resource, bound into every block
    counter = CompileCounter()
    torch._dynamo.reset()
    try:
        blocks = [VisionBlock(config, VISION_ATTN) for _ in range(config.depth)]
        for block in blocks:
            block.attn.ragged_attn = attn
            block.forward = torch.compile(block.forward, backend=counter, dynamic=True)
        x, cos, sin = torch.randn(8, 16), torch.randn(8, 8), torch.randn(8, 8)
        with torch.no_grad():
            for block in blocks:
                x = block(x, cos, sin)
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()
