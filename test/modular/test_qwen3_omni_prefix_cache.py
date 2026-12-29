"""Qwen3-Omni's Thinker keys its prompt past images and audio, and a hit cuts a walk short."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.conductor.request_info import FINAL_PREFILL
from mstar.engine.resources import PositionStep, StepContext, StepRunner
from mstar.engine.resources.base import CachedPrefix
from mstar.engine.resources.kv.config import PrefixSpan
from mstar.engine.resources.kv.manager import SpanCursor
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.state.adapters import kv_layouts
from mstar.model.qwen3_omni.components.rope import get_rope_index_vision
from mstar.model.qwen3_omni.config import (
    TALKER_KV,
    THINKER_KV,
    THINKER_MIXED,
    THINKER_POS,
    THINKER_TEXT_DECODE,
    Qwen3OmniModelConfig,
)
from mstar.model.qwen3_omni.qwen3_omni_model import (
    SECONDS_PER_GRID,
    TEXT_BEFORE,
    VIDEO_SECONDS_PER_GRID,
    VISION_GRID,
    VISION_GRIDS,
    Qwen3OmniModel,
    ThinkerPrefill,
    image_span,
)
from mstar.model.qwen3_omni.submodules import AudioEncoderSubmodule, ThinkerSubmodule, VisionEncoderSubmodule
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.resource import StubResource

RID = "r0"
NODE = "Thinker"
HIDDEN = 8

class _StubThinker(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, HIDDEN)


class _Holding(StubResource):

    supports_preplan = True

    def __init__(self, tokens: int, position: int):
        self._prefix = CachedPrefix("main", tokens, position)

    def resolve_cached_prefix(self, rid, node_name, graph_walk, inputs):
        return self._prefix


@pytest.fixture
def thinker():
    config = SimpleNamespace(
        im_start_token_id=1, im_end_token_id=8, system_token_id=2, assistant_token_id=3,
        thinker_hidden_size=HIDDEN,
        thinker=SimpleNamespace(
            audio_start_token_id=4, audio_end_token_id=5, vision_start_token_id=6, vision_end_token_id=7,
            position_id_per_seconds=25,
        ),
        vision=SimpleNamespace(spatial_merge_size=2, deepstack_visual_indexes=[1, 2]),
    )
    thinker = ThinkerSubmodule(thinker_model=_StubThinker(), config=config)
    thinker.kv = SimpleNamespace(_check_open=lambda call: None, label="main", positions=RopeManager(
        config=PositionConfig(kv_cache=THINKER_KV), device=torch.device("cpu"), dtype=torch.float32,
    ))
    return thinker


def _prepare(thinker, walk: str, inputs: dict, held: CachedPrefix | None = None, rid: str = RID):
    info = SimpleNamespace(rid_handle=rid, step_metadata={"text_before": 1, VISION_GRID: [1, 4, 6]})
    prepared = thinker.prepare_inputs(walk, info, inputs)
    if held is None:
        return prepared
    engine = make_engine(
        _runner=StepRunner(
            {THINKER_KV: _Holding(held.tokens, held.position), THINKER_POS: thinker.kv.positions},
            node_resources={NODE: [THINKER_KV, THINKER_POS]},
        ),
        _submodules={NODE: make_mgmt(submodule=thinker)},
        _keyed_walks={NODE: {"prefill_text", "prefill_vision", "prefill_audio"}},
    )
    batch = SimpleNamespace(
        node_name=NODE, cached_rids=set(), per_request_info_wrapped={rid: info}, per_request_input_metadata={},
        step_context=StepContext(request_ids=(rid,), graph_walk=walk, slot=0, capture=False),
    )
    return engine._skip_cached_prefix(batch, rid, prepared)


def test_a_cut_text_walk_prepared_again_is_planned_where_the_cache_keyed_it(thinker):
    rope = thinker.kv.positions
    rope._counters[RID] = {"main": 10}
    text = {"text_inputs": [torch.arange(8, 14).repeat(2)]}

    _prepare(thinker, "prefill_text", text, CachedPrefix("main", 6, 16))
    # a refused admit prepares the walk again, after the probe moved the counter
    again = _prepare(thinker, "prefill_text", text, CachedPrefix("main", 6, 16))
    kv_plan = KVPlanOutputs({"main": SimpleNamespace(rows=[(RID, "main", again.input_seq_len)])})
    rope.plan(PositionStep(), StepContext((RID,), "prefill_text", 0, False, plan_results={THINKER_KV: kv_plan}))

    assert again.custom_pos_ids is None and thinker._position_ids_3d([again]).tolist() == [list(range(16, 22))] * 3, (
        "the retried walk's tail runs past the positions the cache keyed it at"
    )


def test_a_cut_vision_walk_cuts_its_masks_and_deepstack_with_the_embeds(thinker):
    image = {
        "vision_embeds": [torch.randn(6, HIDDEN)], "deepstack": [torch.randn(6, HIDDEN)] * 2,
    }
    thinker.kv.positions.ingest_request(RID)
    whole = _prepare(thinker, "prefill_vision", image)

    cut = thinker.split_inputs("prefill_vision", SimpleNamespace(rid_handle=RID), whole, 3, whole.input_seq_len)

    assert cut.tensor_inputs["mrope_pos_advance"] == whole.tensor_inputs["mrope_pos_advance"]
    assert torch.equal(cut.tensor_inputs["masks_for_talker"], whole.tensor_inputs["masks_for_talker"][:, 3:]) and all(
        torch.equal(layer, full[3:])
        for layer, full in zip(cut.tensor_inputs["deepstack"], whole.tensor_inputs["deepstack"], strict=True)
    ), "the Talker masks or deepstack rows kept rows the embeds lost, so they would land on other tokens"


def test_an_images_deepstack_lands_on_its_vision_rows_between_the_text_around_it(thinker):
    thinker.kv.positions._counters[RID] = {"main": 10}
    deepstack = [torch.arange(1, 7, dtype=torch.float)[:, None].expand(6, HIDDEN) * (i + 1) for i in range(2)]
    image = {
        "vision_embeds": [torch.randn(6, HIDDEN)], "deepstack": deepstack,
        "text_inputs": [torch.arange(8, 12), torch.arange(12, 15)],
    }

    row = _prepare(thinker, "prefill_vision", image)

    vision = row.tensor_inputs["masks_for_talker"][0]
    assert vision.nonzero().flatten().tolist() == list(range(5, 11))
    for layer, rows in zip(row.tensor_inputs["deepstack"], deepstack, strict=True):
        assert torch.equal(layer[vision], rows) and not layer[~vision].any(), (
            "deepstack rows landed on the text or the sentinels around the image"
        )


def test_a_cut_row_of_text_around_a_clip_is_the_tail_of_the_whole_row(thinker):
    rope = thinker.kv.positions
    rope._counters[RID] = {"main": 10}
    before, after = torch.arange(8, 12), torch.arange(12, 15)
    clip = {"audio_embeds": [torch.randn(28, HIDDEN)], "text_inputs": [before, after]}
    whole = _prepare(thinker, "prefill_audio", clip)

    # past the text before the clip and most of the clip
    cut = _prepare(thinker, "prefill_audio", clip, CachedPrefix("main", 24, 10))

    assert cut.input_seq_len == whole.input_seq_len - 24
    assert torch.equal(cut.input_embeds, whole.input_embeds[24:])
    assert torch.equal(cut.custom_pos_ids, whole.custom_pos_ids[..., 24:]), (
        "the row's tail would run at other positions than it had when the cache was written"
    )
    assert torch.equal(cut.tensor_inputs["masks_for_talker"], whole.tensor_inputs["masks_for_talker"][:, 24:])
    assert torch.equal(cut.tensor_inputs["text_token_ids"], torch.cat([before, after]))

    step = thinker.declare_step("prefill_audio", [RID], [cut])
    position = PositionStep(segments=step.segments, advance=step.state[THINKER_KV].advance)
    rope.commit(position, StepContext((RID,), "prefill_audio", slot=0, capture=False))
    assert rope.position(RID, "main") == 10 + whole.tensor_inputs["mrope_pos_advance"], (
        "decode would start at another position than it does after the whole row"
    )


def test_each_cut_row_of_a_mixed_step_moves_its_own_counter_past_its_whole_walk(thinker):
    # The cache holds 6 of 12 text tokens, 28 of a clip's 30 slots, and 3 of an image's 8 slots,
    # which advance the counter by 5. A partly held item leaves the counter at its start.
    rope = thinker.kv.positions
    rows = {
        "text": ("prefill_text", {"text_inputs": [torch.arange(8, 14).repeat(2)]}, 10, CachedPrefix("main", 6, 16)),
        "clip": ("prefill_audio", {"audio_embeds": [torch.zeros(28, HIDDEN)]}, 20, CachedPrefix("main", 28, 20)),
        "image": ("prefill_vision", {
            "vision_embeds": [torch.randn(6, HIDDEN)], "deepstack": [torch.randn(6, HIDDEN)] * 2,
        }, 30, CachedPrefix("main", 3, 30)),
    }
    inputs = []
    for rid, (walk, tensors, counter, held) in rows.items():
        rope._counters[rid] = {"main": counter}
        cut = _prepare(thinker, walk, tensors, held, rid=rid)
        cut.graph_walk = walk
        inputs.append(cut)

    step = thinker.declare_step(THINKER_MIXED, list(rows), inputs)
    position = PositionStep(segments=step.segments, advance=step.state[THINKER_KV].advance)
    rope.commit(position, StepContext(tuple(rows), THINKER_MIXED, slot=0, capture=False))

    assert [cut.input_seq_len for cut in inputs] == [6, 2, 5], "a row ran slots the cache already holds"
    assert [rope.position(rid, "main") for rid in rows] == [22, 50, 35], (
        "a row moved its counter by the slots it ran, so its later walks would run at wrong positions"
    )


def test_an_images_span_is_what_its_positions_place():
    grid, start = (1, 30, 40), 7
    positions = get_rope_index_vision(grid, start + 1, position_id_per_seconds=25, spatial_merge_size=2)

    # the end sentinel sits one past the image's last position, and the next walk one past that
    assert image_span(grid, 2) == (positions.shape[1] + 2, int(positions.max()) + 2 - start), (
        "the layout's image span disagrees with the positions its walk places"
    )


@pytest.mark.parametrize("grid, seconds_per_grid", [((1, 8, 12), None), ((4, 8, 12), 2.0)], ids=["image", "video"])
def test_vision_positions_match_transformers(grid, seconds_per_grid):
    hf = pytest.importorskip("transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe")
    start, per_second = 37, 13.0
    ours = get_rope_index_vision(
        grid, start, per_second, spatial_merge_size=2, seconds_per_grid=seconds_per_grid,
    )

    # transformers' get_rope_index: a frame group's temporal index is its time, every axis offset by the start
    t_index = torch.arange(grid[0]).float() * (seconds_per_grid or 1) * per_second
    grids = torch.tensor([grid])
    reference = hf.Qwen3OmniMoePreTrainedModelForConditionalGeneration.get_llm_pos_ids_for_vision(
        None, start, 0, 2, t_index, grids[:, 1], grids[:, 2],
    )
    assert torch.equal(ours, reference)


_SPECIALS = {
    "<|vision_start|>": 151652, "<|vision_end|>": 151653, "<|image_pad|>": 151655, "<|video_pad|>": 151656,
    "<|audio_start|>": 151669, "<|audio_end|>": 151670, "<|audio_pad|>": 151675,
}
_PLACEHOLDERS = {
    "image": "<|vision_start|><|image_pad|><|vision_end|>",
    "audio": "<|audio_start|><|audio_pad|><|audio_end|>",
    "video": "<|vision_start|><|video_pad|><|vision_end|>",
}


class _Tokenizer:
    unk_token_id = 0

    def convert_tokens_to_ids(self, token):
        return _SPECIALS.get(token, 0)

    def __call__(self, text, return_tensors=None):
        for token, id_ in _SPECIALS.items():
            text = text.replace(token, chr(id_))
        return {"input_ids": torch.tensor([[ord(c) for c in text]])}


class _VideoProcessor:
    temporal_patch_size = 2

    def __call__(self, videos, size):
        return {"video_grid_thw": torch.tensor([[2, 4, 6]]), "pixel_values_videos": torch.zeros(1)}


class _Processor:
    video_processor = _VideoProcessor()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        turns = "".join(
            f"<|im_start|>{m['role']}\n" + (m["content"] if isinstance(m["content"], str) else "".join(
                part["text"] if part["type"] == "text" else _PLACEHOLDERS[part["type"]] for part in m["content"]
            )) + "<|im_end|>\n"
            for m in messages
        )
        return turns + "<|im_start|>assistant\n"

    @staticmethod
    def image_processor(images, return_tensors, input_data_format, do_rescale, do_normalize):
        assert input_data_format == "channels_last"
        assert not do_rescale and not do_normalize, "the vision encoder would normalize its patches again"
        height, width, _ = images[0].shape
        return {"pixel_values": torch.zeros(1), "image_grid_thw": torch.tensor([[1, height // 16, width // 16]])}

    @staticmethod
    def feature_extractor(audio, sampling_rate, **kwargs):
        frames = len(audio) // 160
        return {"input_features": torch.zeros(1, 128, frames), "attention_mask": torch.ones(1, frames)}


@pytest.fixture
def model():
    model = Qwen3OmniModel.__new__(Qwen3OmniModel)
    model.tokenizer = _Tokenizer()
    model._processor = _Processor()
    model.config = Qwen3OmniModelConfig()
    # the released checkpoint's speakers: walk_plan refuses a voice outside them
    model.config.talker.speaker_id = {"chelsie": 2301, "ethan": 2302, "aiden": 2303}
    return model


def _converted(model, out) -> dict:
    """The layouts a data worker builds from what ``process_prompt`` returned."""
    return kv_layouts(model.declare_state(), out.metadata["state_layout"], out.metadata.get("keyed_spans", {}))


def _prompt(model, modalities: list[str], tensors: dict | None, **kwargs):
    texts = ["Say what you see."] * modalities.count("text")
    return model.process_prompt(texts, modalities, ["text"], tensors=tensors, **kwargs)


# A 64x96 image is a 4x6 patch grid, 2x3 after the merge, so it writes 8 slots with its sentinels and advances by 5.
_IMAGE = ("prefill_vision", 8, 5)
# A second of audio is 100 feature frames, which the encoder turns into 13, so it writes 15 slots with its sentinels.
_AUDIO = ("prefill_audio", 15, 15)
_PROMPTS = {
    "text, image, text": (["text", "image", "text"], {"image_inputs": [torch.rand(3, 64, 96)]}, [_IMAGE]),
    "audio then text": (["audio", "text"], {"audio_inputs": [torch.zeros(16000)]}, [_AUDIO]),
}


@pytest.mark.parametrize(("modalities", "tensors", "items"), _PROMPTS.values(), ids=_PROMPTS.keys())
def test_the_layout_lists_each_walk_the_schedule_runs_with_the_slots_it_writes(model, modalities, tensors, items):
    out = _prompt(model, modalities, tensors)
    layout = out.metadata["state_layout"][THINKER_KV]["main"].spans

    ((walk, bind, lead, _),) = model._build_thinker_prefill_schedule(modalities)
    segments = out.new_input_tensors[bind["text_inputs"]]
    assert [name for name, value in out.new_input_tensors.items() if name.startswith("text_inputs") and value] == [
        bind["text_inputs"]
    ], "the prompt's text is not all in the one step's signal"
    media = next(iter(items))
    # the text before the attachment, the attachment, the text after it, all in one walk
    expected = [
        *((walk, len(text), None) for text in segments[:lead]), media,
        *((walk, len(text), None) for text in segments[lead:]),
    ]
    assert [(span.walk, span.length, None if span.kind == "ids" else span.advance) for span in layout] == expected, (
        "the layout disagrees with the walks the schedule runs, so the cache would drop it partway through"
    )
    assert [span.source for span in layout if span.kind == "ids"] == [bind["text_inputs"]] * len(segments), (
        "a text span's prefix keys are read off another signal than the one its walk prefills"
    )


@pytest.mark.parametrize("audio", [False, True], ids=["text out", "audio out"])
def test_the_plan_runs_the_thinker_and_with_audio_out_the_talker_and_the_vocoder(model, audio):
    outputs = ["text", "audio"] if audio else ["text"]
    kwargs = {"voice": "Chelsie", "talker_max_output_tokens": 7}
    plans = {
        partition: [(s.walk, dict(s.bind), dict(s.step_metadata))
                    for s in model.walk_plan(partition, ["text"], outputs, {"text_inputs.0": [object()]}, kwargs)]
        for partition in ("Thinker", "Talker", "Code2Wav")
    }
    thinker = {"audio_output": audio}
    prefill = {**thinker, TEXT_BEFORE: 0, FINAL_PREFILL: True}
    talker = {"voice": "Chelsie", "talker_max_tokens": 7}
    assert plans == {
        "Thinker": [("prefill_text", {"text_inputs": "text_inputs.0"}, prefill),
                    ("thinker_decode" if audio else THINKER_TEXT_DECODE, {"text_inputs": "new_token"}, thinker)],
        "Talker": [("talker_prefill", {}, talker), ("talker_last_prefill", {}, talker),
                   ("talker_decode", {}, {"talker_max_tokens": 7})] if audio else [],
        "Code2Wav": [("code2wav_chunk", {}, {})] if audio else [],
    }


def _image(height: int = 64) -> torch.Tensor:
    return torch.rand(3, height, 96)


_VIDEO = torch.zeros(4, 3, 64, 96)
_VIDEO_INPUTS = {"input_metadata": {"video_inputs": [{"video_sample_fps": 2.0}]}}
_CLIP = torch.zeros(16000)
_T, _V, _A = "prefill_text", "prefill_vision", "prefill_audio"
# Each prompt's steps in the order they run, as (walk, how many spans its row writes). Images of two
# sizes, so a span sized by the wrong image fails.
_STEPS = {
    "text": (["text"], {}, {}, [(_T, 1)]),
    "image": (["image"], {"image_inputs": [_image()]}, {}, [(_V, 3)]),
    "image, text": (["image", "text"], {"image_inputs": [_image()]}, {}, [(_V, 3)]),
    "audio, text": (["audio", "text"], {"audio_inputs": [_CLIP]}, {}, [(_A, 3)]),
    "video, text": (["video", "text"], {"video_inputs": [_VIDEO]}, _VIDEO_INPUTS, [(_V, 3)]),
    "text, image": (["text", "image"], {"image_inputs": [_image()]}, {}, [(_V, 3)]),
    "text, image, text": (["text", "image", "text"], {"image_inputs": [_image()]}, {}, [(_V, 3)]),
    "text, audio, text": (["text", "audio", "text"], {"audio_inputs": [_CLIP]}, {}, [(_A, 3)]),
    "text, video, text": (["text", "video", "text"], {"video_inputs": [_VIDEO]}, _VIDEO_INPUTS, [(_V, 3)]),
    "two images back to back": (
        ["image", "image", "text"], {"image_inputs": [_image(), _image(128)]}, {}, [(_V, 2), (_V, 2)],
    ),
    "image, text, image": (
        ["image", "text", "image"], {"image_inputs": [_image(), _image(128)]}, {}, [(_V, 2), (_V, 3)],
    ),
    "image, text, image, text": (
        ["image", "text", "image", "text"], {"image_inputs": [_image(), _image(128)]}, {}, [(_V, 2), (_V, 3)],
    ),
    "three images": (
        ["image", "image", "image", "text"], {"image_inputs": [_image(), _image(128), _image()]}, {},
        [(_V, 2), (_V, 1), (_V, 2)],
    ),
    "image, video, text": (
        ["image", "video", "text"], {"image_inputs": [_image()], "video_inputs": [_VIDEO]}, _VIDEO_INPUTS,
        [(_V, 2), (_V, 2)],
    ),
    "image, audio, text": (
        ["image", "audio", "text"], {"image_inputs": [_image()], "audio_inputs": [_CLIP]}, {}, [(_V, 2), (_A, 2)],
    ),
}


def _row_slots(model, prefill: ThinkerPrefill, out) -> list[int]:
    """What a schedule entry's row writes, piece by piece: its text, and its attachment with two sentinels."""
    signals, bind = out.new_input_tensors, prefill.bind
    texts = [len(ids) for ids in signals[bind["text_inputs"]]]
    if prefill.walk == "prefill_text":
        return texts
    if prefill.walk == "prefill_audio":
        item = model.config.audio_encoder.tokens_for_frames(signals[bind["audio_features"]][0].shape[-1]) + 2
    else:
        grid = out.metadata[VISION_GRIDS][prefill.item.modality][prefill.item.index]
        item = math.prod(grid) // model.config.vision.spatial_merge_size ** 2 + 2
    return [*texts[:prefill.text_before], item, *texts[prefill.text_before:]]


@pytest.mark.parametrize(("modalities", "tensors", "kwargs", "steps"), _STEPS.values(), ids=_STEPS.keys())
def test_the_layout_says_where_each_step_the_schedule_runs_ends(model, modalities, tensors, kwargs, steps):
    out = _prompt(model, modalities, tensors, **kwargs)
    layout = _converted(model, out)[THINKER_KV]["main"]
    schedule = model._build_thinker_prefill_schedule(modalities)
    cursor = SpanCursor(tuple(PrefixSpan(*row) for row in layout.row()[0]))

    assert [prefill.walk for prefill in schedule] == [walk for walk, _ in steps]
    for prefill, (_, count) in zip(schedule, steps, strict=True):
        step = cursor.next_step(prefill.walk)
        assert len(step) == count, f"{prefill.walk} would look up {len(step)} spans where its step writes {count}"
        assert [span.length for span in step] == _row_slots(model, prefill, out), (
            "the lookup would sum other slots than the row writes, and drop the layout"
        )
        cursor.done += len(step)
    assert cursor.done == len(layout.spans)


def test_each_vision_step_carries_its_own_attachments_grid(model):
    modalities = ["image", "video", "text", "audio", "image"]
    tensors = {"image_inputs": [_image(), _image(128)], "video_inputs": [_VIDEO], "audio_inputs": [_CLIP]}
    out = _prompt(model, modalities, tensors, **_VIDEO_INPUTS)

    steps = model.walk_plan("Thinker", modalities, ["text"], out.new_input_tensors, out.metadata)
    vision = [
        {key: step.step_metadata[key] for key in (VISION_GRID, SECONDS_PER_GRID) if key in step.step_metadata}
        for step in steps if step.walk == _V
    ]
    # the video's 2 frames per temporal patch at 2 fps are a second per grid
    assert vision == [
        {VISION_GRID: [1, 4, 6]}, {VISION_GRID: [2, 4, 6], SECONDS_PER_GRID: 1.0}, {VISION_GRID: [1, 8, 6]},
    ], (
        "a vision step got another attachment's grid, so its encoder and positions would size the wrong media"
    )


def test_a_request_holds_no_attachment_as_the_client_sent_it(model):
    sent = {"image_inputs": [_image()], "video_inputs": [_VIDEO], "audio_inputs": [_CLIP]}
    out = _prompt(model, ["image", "video", "audio", "text"], sent, **_VIDEO_INPUTS)
    assert {name: out.new_input_tensors[name] for name in sent} == dict.fromkeys(sent, []), (
        "a decoded file stays in shared memory until the reply ends, and no step reads it"
    )


def test_a_prompt_without_images_or_video_carries_no_grids(model):
    out = _prompt(model, ["audio", "text"], {"audio_inputs": [_CLIP]})
    assert VISION_GRIDS not in out.metadata


def test_a_videos_walk_moves_the_counter_as_far_as_the_layout_says(thinker, model):
    out = _prompt(model, ["video", "text"], {"video_inputs": [_VIDEO]}, **_VIDEO_INPUTS)
    (video,) = [span for span in out.metadata["state_layout"][THINKER_KV]["main"].spans if span.kind == "digest"]
    grids = out.metadata[VISION_GRIDS]
    assert thinker.config.thinker.position_id_per_seconds == model.config.thinker.position_id_per_seconds

    rows = math.prod(grids["video"][0]) // 4
    info = SimpleNamespace(rid_handle=RID, step_metadata={
        TEXT_BEFORE: 0, VISION_GRID: grids["video"][0], SECONDS_PER_GRID: grids[VIDEO_SECONDS_PER_GRID][0],
    })
    thinker.kv.positions.ingest_request(RID)
    row = thinker.prepare_inputs("prefill_vision", info, {
        "vision_embeds": [torch.randn(rows, HIDDEN)], "deepstack": [torch.randn(rows, HIDDEN)] * 2,
    })

    assert int(row.tensor_inputs["mrope_pos_advance"]) == video.advance != rows + 2, (
        "the video's walk and the layout move the position by different amounts"
    )


def test_a_videos_patches_are_sent_in_the_encoders_dtype(model):
    out = _prompt(model, ["video", "text"], {"video_inputs": [_VIDEO]}, **_VIDEO_INPUTS)
    (patches,) = [t for name, sent in out.new_input_tensors.items() if name.startswith("pixel_values") for t in sent]
    assert patches.dtype == model.get_node_precision("vision_encoder").param_dtype, "a clip takes twice the memory"


def test_a_step_writes_its_talker_rows_as_one_span(model):
    tensors = {"audio_inputs": [torch.zeros(16000)]}
    out = model.process_prompt(["Say it."], ["audio", "text"], ["audio"], tensors=tensors)
    thinker = out.metadata["state_layout"][THINKER_KV]["main"].spans
    talker = out.metadata["state_layout"][TALKER_KV]["main"].spans
    assert {span.walk for span in thinker} == {"prefill_audio"}
    assert [span.walk for span in talker] == ["talker_prefill", "talker_last_prefill"], (
        "the Talker gets one item a Thinker step, so its layout has one span a step"
    )


def test_a_prompt_with_a_video_keys_only_its_leading_text(model):
    out = _prompt(
        model, ["text", "video", "text"], {"video_inputs": [torch.zeros(4, 3, 64, 96)]},
        input_metadata={"video_inputs": [{"video_sample_fps": 2.0}]},
    )
    layout = _converted(model, out)[THINKER_KV]["main"]

    assert [span.kind for span in layout.spans[:layout.keyed_count()]] == ["ids"], (
        "a prompt with a video keyed other than its leading text"
    )

@pytest.mark.parametrize("node", ["audio_encoder", "vision_encoder"])
def test_the_encoders_are_not_compiled_while_their_output_is_cached(monkeypatch, node):
    """The engine compiles an item encoder's forward with dynamic=True, and a
    graph compiled for a new size rounds otherwise than the one whose output
    the prefix cache holds. Both encoders capture their block stacks and opt
    out of the compile, so no size compiles a graph of its own."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: compiled.append(fn) or fn)
    cls = {"audio_encoder": AudioEncoderSubmodule, "vision_encoder": VisionEncoderSubmodule}[node]
    engine = make_engine(
        _device=torch.device("cuda"),
        _item_encoders={node},
        _submodules={node: make_mgmt(submodule=object.__new__(cls), forward="eager")},
    )

    engine._compile_submodules()

    assert not compiled and engine._submodules[node].forward == "eager"


@pytest.mark.parametrize("walk", ["prefill_text", "prefill_audio", "prefill_vision"])
def test_a_request_with_no_audio_output_builds_no_talker_masks(thinker, walk):
    inputs = {
        "prefill_text": {"text_inputs": [torch.arange(8, 12)]},
        "prefill_audio": {"audio_embeds": [torch.randn(6, HIDDEN)], "text_inputs": [torch.arange(8, 12)]},
        "prefill_vision": {
            "vision_embeds": [torch.randn(6, HIDDEN)], "deepstack": [torch.randn(6, HIDDEN)] * 2,
            "text_inputs": [torch.arange(8, 12)],
        },
    }[walk]
    thinker.kv.positions._counters[RID] = {"main": 0}
    info = SimpleNamespace(
        rid_handle=RID, step_metadata={"text_before": 1, "audio_output": False, VISION_GRID: [1, 4, 6]},
    )

    row = thinker.prepare_inputs(walk, info, inputs)

    assert "masks_for_talker" not in row.tensor_inputs
    cut = thinker.split_inputs(walk, info, row, 2, row.input_seq_len)
    assert "masks_for_talker" not in cut.tensor_inputs, "a chunk cuts what the row has"
