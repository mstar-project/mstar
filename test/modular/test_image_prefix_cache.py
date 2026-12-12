"""A prompt with images in the prefix cache, on the shared VLM scaffold as Qwen3.5 runs it: one row holds the whole
prompt, its images keyed by their files and the text around them by its ids, and a hit that ends inside an image runs
the rest of the row as a whole prompt would have."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.api_server.data_worker import PreprocessWorkerThread, _file_state
from mstar.engine.chunking import ChunkRange
from mstar.engine.resources import StepContext, StepRunner
from mstar.engine.resources.base import CachedPrefix
from mstar.engine.resources.linear_attn import LinearAttnStep
from mstar.engine.resources.position.config import PositionConfig
from mstar.engine.resources.position.manager import RopeManager
from mstar.engine.resources.recurrent import RecurrentStep
from mstar.engine.resources.step import BucketKey, Segment, SlotLease
from mstar.model.components.sampled_token_decoder import SampledTokenDecoder
from mstar.model.keys import KV_CACHE
from mstar.model.multimodal import (
    MEDIA_EMBEDS,
    MEDIA_LAYOUT,
    MEDIA_MASK,
    MediaRun,
    PromptPart,
    expand_media_pads,
    media_layout,
    vision_encoder,
)
from mstar.model.multimodal_decoder import MediaIntake, PreparedMedia, key_images
from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel
from mstar.model.qwen3_5.submodules import LLMSubmodule
from mstar.model.submodule_base import ChunkingPolicy
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.resource import StubResource

PAGE, PAD, MERGE, HIDDEN = 8, 99, 2, 4
RID, NODE, WALK, POS = 7, "LLM", "prefill_vision", "positions"
VISION = vision_encoder()
# a 6 x 10 patch image: 15 tokens once merged, and 5 positions
GRID, TOKENS, SPAN = [1, 6, 10], 15, 5
HEADER, ASK, OTHER_ASK = [1, 2, 3], [11, 12, 13, 14, 15, 16], [21, 22, 23, 24, 25, 26]


def _model() -> Qwen3_5DenseModel:
    """Qwen3.5 without its checkpoint: what lays out and keys a prompt."""
    model = object.__new__(Qwen3_5DenseModel)
    model.verify_draft_tokens = 0
    model.vision_config = SimpleNamespace(spatial_merge_size=MERGE)
    model.media = (MediaIntake("image", VISION, PAD, None), MediaIntake("video", VISION, PAD + 1, None))
    return model


def _prompt(ask: list[int], sources: tuple = (("image", 0),)):
    """The header, an attachment per source, then ``ask``, as intake expands it."""
    ids = torch.tensor([*HEADER, *[PAD] * len(sources), *ask])
    return expand_media_pads(ids, {PAD: [MediaRun(TOKENS, VISION.output, GRID, source) for source in sources]})


def _keys(tmp_path, ask: list[int], files: list[bytes], sources: tuple | None = None) -> list[bytes] | None:
    """The page keys the preprocess worker sends for a prompt of images with these bytes."""
    model, pads = _model(), _prompt(ask, sources or tuple(("image", i) for i in range(len(files))))
    main = key_images(model.kv_layout(media_layout(pads), pads.ids.numel())[KV_CACHE]["main"], pads)
    paths = []
    for i, content in enumerate(files):
        paths.append(str(tmp_path / f"{ask[0]}-{i}"))
        (tmp_path / f"{ask[0]}-{i}").write_bytes(content)
    worker = SimpleNamespace(
        _keyed_labels=model.kv_labels(), _prefix_page_sizes={KV_CACHE: PAGE}, model=model,
        _digest=lambda *args: PreprocessWorkerThread._digest(worker, *args),
        _page_layout=lambda *args: PreprocessWorkerThread._page_layout(worker, *args),
    )
    sent = PreprocessWorkerThread._prefix_keys(
        worker, {"text_inputs": [pads.ids]}, {KV_CACHE: {"main": main}}, {KV_CACHE: {"main": main.row()}},
        {"image": paths}, {"image": [_file_state(path) for path in paths]},
    )
    return sent["prefix_keys"][KV_CACHE]["main"] if sent else None


def _shared(one: list[bytes], other: list[bytes]) -> int:
    return next((i for i, (a, b) in enumerate(zip(one, other, strict=False)) if a != b), min(len(one), len(other)))


def test_the_same_image_shares_its_pages_up_to_the_question(tmp_path):
    one, other = (_keys(tmp_path, ask, [b"cat"]) for ask in (ASK, OTHER_ASK))

    # the image ends at slot 18, inside page 2, where the questions part
    assert (_shared(one, other), len(one)) == (2, 3)


def test_another_image_with_the_same_ids_shares_no_page_it_touches(tmp_path):
    cat, dog = (_keys(tmp_path, ASK, [content]) for content in (b"cat", b"dog"))

    assert _shared(cat, dog) == 0, "a prompt would be answered from another image's pages"


def test_the_second_of_two_images_keys_apart_from_where_it_starts(tmp_path):
    one, other = (_keys(tmp_path, ASK, [b"cat", content]) for content in (b"cat", b"dog"))

    # the second image starts at slot 18
    assert _shared(one, other) == 2


def test_a_prompt_with_a_video_is_not_keyed(tmp_path):
    assert _keys(tmp_path, ASK, [b"cat"], sources=(("video", 0),)) is None


def test_the_keys_name_the_walk_of_an_image_prompt():
    assert _model().kv_labels()[KV_CACHE]["main"].keys.walks == ("prefill_text", WALK)


class _Served(StubResource):
    """A KV cache that holds ``tokens`` of the row, and leaves the counter at the row's start."""

    supports_preplan = True

    def __init__(self, tokens: int):
        self._tokens = tokens

    def resolve_cached_prefix(self, rid, node_name, graph_walk, inputs):
        return CachedPrefix("main", self._tokens, 0)


@pytest.fixture
def node():
    """Qwen3.5's LLM node without its weights, and its position counter."""
    node = object.__new__(LLMSubmodule)
    nn.Module.__init__(node)
    node._encoders, node._media_walks, node._merge_size, node._drafts = (VISION,), frozenset({WALK}), MERGE, 0
    node.get_device = lambda: torch.device("cpu")
    rope = RopeManager(config=PositionConfig(kv_cache=KV_CACHE), device=torch.device("cpu"), dtype=torch.float32)
    rope._counters[RID] = {"main": 0}
    node.next_position = lambda rid: rope.position(rid, "main")
    node.rope = rope
    return node


def _engine(node, served: int):
    return make_engine(
        _runner=StepRunner({KV_CACHE: _Served(served), POS: node.rope}, node_resources={NODE: [KV_CACHE, POS]}),
        _submodules={NODE: make_mgmt(submodule=node)}, _keyed_walks={NODE: {WALK}},
    )


def _batch(info) -> SimpleNamespace:
    return SimpleNamespace(
        node_name=NODE, cached_rids=set(), per_request_info_wrapped={RID: info}, per_request_input_metadata={},
        step_context=StepContext(request_ids=(RID,), graph_walk=WALK, slot=0, capture=False),
    )


def _row(node, served: int):
    """The prompt's row as the engine hands it to the step, with ``served`` of its tokens in the cache."""
    pads = _prompt(ASK)
    info = SimpleNamespace(rid_handle=RID, step_metadata={MEDIA_LAYOUT: media_layout(pads)})
    row = node.prepare_inputs(WALK, info, {
        "text_inputs": [pads.ids], VISION.output: [torch.arange(TOKENS * HIDDEN).view(TOKENS, HIDDEN).float()],
    })
    return _engine(node, served)._skip_cached_prefix(_batch(info), RID, row)


# a hit before the image, inside it, and past it
@pytest.mark.parametrize("served", [2, 8, 16, 20])
def test_a_row_past_a_hit_is_the_tail_of_the_whole_row(node, served):
    whole = _row(node, 0)
    cut = _row(node, served)

    assert torch.equal(cut.input_ids, whole.input_ids[served:])
    assert torch.equal(cut.custom_pos_ids, whole.custom_pos_ids[:, served:]), "the rest of the prompt moved"
    media = min(max(served - len(HEADER), 0), TOKENS)
    if media < TOKENS:
        assert torch.equal(cut.tensor_inputs[MEDIA_EMBEDS], whole.tensor_inputs[MEDIA_EMBEDS][media:])
        assert torch.equal(cut.tensor_inputs[MEDIA_MASK], whole.tensor_inputs[MEDIA_MASK][served:])
    else:
        assert not cut.tensor_inputs, "a row past the image would splice rows into its text"


@pytest.mark.parametrize("served", [2, 8, 16, 20])
def test_the_reply_starts_at_the_same_position_after_a_hit(node, served):
    """The counter stays where the row starts, so a refused step prepares the same row again, and the row moves it past
    the whole prompt: the header, the image's 5 positions for its 15 tokens, and the question."""
    cut, again = _row(node, served), _row(node, served)

    assert node.next_position(RID) == 0 and torch.equal(cut.custom_pos_ids, again.custom_pos_ids)
    assert cut.resource_step_info == len(HEADER) + SPAN + len(ASK)


def test_the_chunks_of_a_row_past_a_hit_advance_by_the_whole_prompt(node):
    pads = _prompt(ASK)
    info = SimpleNamespace(rid_handle=RID, step_metadata={MEDIA_LAYOUT: media_layout(pads)})
    total = pads.ids.numel()
    engine = _engine(node, served=8)
    engine._chunking = SimpleNamespace(prepared={}, policy=lambda *_: ChunkingPolicy(walks=(WALK,), chunkable=True))
    batch = _batch(info)
    batch.per_request_input_tensors = {
        RID: {"text_inputs": [pads.ids], VISION.output: [torch.zeros(TOKENS, HIDDEN)]},
    }
    batch.final_stream_rids, batch.first_chunk_rids = set(), set()

    chunks = (ChunkRange(8, 16, total, stride=16), ChunkRange(16, total, total, stride=total - 16))
    parts = [engine._prepare_chunk(batch, RID, WALK, chunk) for chunk in chunks]

    assert sum(part.resource_step_info for part in parts) == len(HEADER) + SPAN + len(ASK)


def test_a_model_whose_rows_take_the_counters_positions_is_never_cut(node):
    """Its row would start over at the counter, which a hit leaves at the row's start."""
    assert node.cuts_tensor_inputs
    assert not SampledTokenDecoder.cuts_tensor_inputs.fget(object.__new__(SampledTokenDecoder))


def test_each_image_of_a_request_is_keyed_by_its_own_file():
    """Through the model's own intake: the second image's span names the second file, whatever sits between them."""
    model = _model()
    model.config = SimpleNamespace(max_position_embeddings=64)
    intake = lambda image, metadata: PreparedMedia({"pixel_values": image}, [TOKENS], [GRID])  # noqa: E731
    model.media = (MediaIntake("image", VISION, PAD, intake),)
    model._prompt_ids = lambda parts, raw, **kwargs: torch.tensor([1, PAD, 2, PAD, *ASK])

    out = model.process_prompt(
        "two photos", ["image", "text", "image", "text"], ["text"],
        {"image_inputs": [torch.zeros(1), torch.ones(1)]}, [PromptPart("image", index=0), PromptPart("text", "a"),
                                                            PromptPart("image", index=1), PromptPart("text", "b")],
    )

    spans = out.metadata["state_layout"][KV_CACHE]["main"].spans
    assert [(str(span.kind), span.source, span.offset) for span in spans] == [
        ("ids", "text_inputs", 0), ("digest", ("image", 0), None), ("ids", "text_inputs", 16),
        ("digest", ("image", 1), None), ("ids", "text_inputs", 32),
    ]
    assert "keyed_spans" not in out.metadata, "a prompt of images keys them all"


@pytest.mark.parametrize("rows", [1, 2])
def test_a_captured_step_plans_a_prompt_that_shares_text_before_its_image(rows):
    """The shared text's end, the image's and the prompt's are three boundaries, and a captured step's index holds two
    a row: planned with three, the request failed."""
    import test_gdn_prefix_snapshots as gdn_test

    pool, gdn = gdn_test._build(torch.device("cpu"))
    pool._kv.last_item_end = lambda rid, label: 700
    gdn.build_accelerator_graph_buffers([], max_bs=2, max_seq_len=1024)
    pool.ingest_request("a")
    pool.resolve_cached_prefix("a", "llm", "prefill", None)
    pool.apply_cached_prefix(
        "a", "llm", "prefill", None, pool.cap_cached_prefix("a", "llm", "prefill", CachedPrefix("main", 256, 0)),
    )
    segments = (Segment("a", "main", 1000), Segment("pad", "main", 0))[:rows]
    ctx = StepContext(
        request_ids=("a",), graph_walk="prefill", slot=0, capture=False,
        slot_lease=SlotLease(slot=0, bucket=BucketKey(graph_walk="prefill", bs=rows, num_tokens=1024)),
    )
    ctx.set_padded_rids(tuple(segment.request_id for segment in segments))
    step = RecurrentStep(segments=segments)
    assert pool.admit(step, ctx).ok
    ctx.plan_results[gdn_test.POOL] = pool.plan(step, ctx)

    gdn.plan(LinearAttnStep(segments=segments), ctx)

    assert sorted(key[2] for key in pool._snap_writes) == [256, 896]
