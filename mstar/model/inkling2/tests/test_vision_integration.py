"""Inkling 2's image prompts from intake to the decoder's embeddings, without checkpoint weights."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mstar.engine.resources import StepContext, StepRunner
from mstar.engine.resources.base import CachedPrefix
from mstar.model.inkling2 import inkling2_model as ink
from mstar.model.inkling2.processing import MAX_IMAGE_TOKENS, MAX_REQUEST_IMAGE_TOKENS
from mstar.model.inkling2.prompt import FRAMING, IMAGE_MARKER_ID, IMAGE_SLOT_ID, InklingPrompt
from mstar.model.inkling2.submodules import LLMSubmodule
from mstar.model.keys import KV_CACHE
from mstar.model.multimodal import MEDIA_LAYOUT
from mstar.testing_utils.engine import make_engine, make_mgmt
from mstar.testing_utils.resource import StubResource

RID, NODE, WALK = "r0", "LLM", "prefill_vision"


@pytest.fixture
def make_model(tmp_path, monkeypatch):
    vision = {"native_patch_size": 20, "adapter_merge_size": 2, "text_hidden_size": 3}
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": vision}))
    config = SimpleNamespace(hidden_size=3, stop_token_ids=(0,), unembed_fp32=False)
    vocab = {"<|content_image|>": IMAGE_MARKER_ID, "<|unused_200054|>": IMAGE_SLOT_ID}
    tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=vocab.get)
    prompt = InklingPrompt({t: 256 + i for i, t in enumerate(FRAMING)}, lambda texts: [list(t.encode()) for t in texts])
    monkeypatch.setattr(ink.Inkling2Config, "from_hf", lambda *a: config)
    monkeypatch.setattr(ink.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(InklingPrompt, "from_tokenizer", lambda *a: prompt)
    monkeypatch.setattr(ink, "dspark_drafter", lambda draft, *_: SimpleNamespace(k=7) if draft else None)
    return lambda **kw: ink.Inkling2Model(str(tmp_path), vision=True, **kw)


class _Target(nn.Module):
    """Returns its embeddings as both the hidden states and the taps, and keeps them."""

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


class _Drafter(nn.Module):
    k = 7
    taps = (0,)

    def __init__(self):
        super().__init__()
        self.seen = []

    def prompted(self, taps, input_ids, sampled):
        self.seen.append(taps[:, 0])


class _Holding(StubResource):
    """A cache that holds the walk's first ``tokens``."""

    def __init__(self, tokens: int):
        self._prefix = CachedPrefix("main", tokens, tokens)

    def resolve_cached_prefix(self, rid, node_name, graph_walk, inputs):
        return self._prefix


def _image(rows: int, columns: int, first: int) -> torch.Tensor:
    """An RGB image of whole tiles, each filled with its own value, so a tile in another's place shows."""
    values = torch.arange(first, first + rows * columns, dtype=torch.uint8).view(rows, columns)
    return values.repeat_interleave(40, 0).repeat_interleave(40, 1).expand(3, -1, -1).contiguous()


@pytest.fixture(params=[False, True], ids=["plain", "dspark"])
def prompt(request, make_model):
    """A prompt of six tiles, text and two tiles as the LLM node prepares it, and the embeddings the target must
    see: each tile's value on its slot, the ids' own elsewhere."""
    model = make_model(draft={"method": "dspark"} if request.param else None)
    modalities = ["image", "text", "image"]
    out = model.process_prompt("compare", modalities, ["text"], {"image_inputs": [_image(2, 3, 10), _image(1, 2, 90)]})
    tensors, metadata = out.new_input_tensors, out.metadata
    step, _ = model.walk_plan("main", modalities, ["text"], tensors, metadata)
    assert step.walk == WALK

    target, drafter = _Target(), _Drafter() if request.param else None
    node = LLMSubmodule(target, model.config, model.encoders, drafter=drafter, asynchronous=request.param)
    node.next_position = lambda rid: 0
    node.last_token_hidden = lambda engine, hidden: hidden[-1:]
    node.sample_tokens = lambda engine, logits: logits.argmax(-1)
    # the first pixel of each tile stands for the encoder's row
    tiles = torch.cat(tensors["pixel_values"])[:, 0, 0].float()
    (ids,), info = tensors["text_inputs"], SimpleNamespace(step_metadata=step.step_metadata, rid_handle=RID)
    row = node.prepare_inputs(WALK, info, {"text_inputs": [ids], ink.VISION.output: [tiles]})

    offsets = metadata[MEDIA_LAYOUT]["offset"]
    expected = target.embed(ids).clone()
    for offset, part in zip(offsets, tiles.split([6, 2]), strict=True):
        assert ids[offset - 1] == IMAGE_MARKER_ID
        expected[offset:offset + len(part)] = part

    def ran() -> torch.Tensor:
        seen = torch.cat(target.seen)
        if drafter is not None:
            assert torch.equal(torch.cat(drafter.seen), seen), "the drafter's taps are not the target's rows"
        return seen

    return SimpleNamespace(model=model, node=node, info=info, row=row, offsets=offsets, expected=expected, ran=ran)


def _forward(node, row) -> None:
    node.forward_batched(WALK, None, **node.preprocess(WALK, None, [row]))


def test_chunks_cut_inside_an_image_splice_the_rows_of_the_whole_prompt(prompt):
    first, second = prompt.offsets
    ends = [0, first + 4, second + 1, len(prompt.expected)]
    for start, end in zip(ends, ends[1:], strict=False):
        _forward(prompt.node, prompt.node.split_inputs(WALK, prompt.info, prompt.row, start, end))
    torch.testing.assert_close(prompt.ran(), prompt.expected)


@pytest.mark.parametrize("image, tiles_held", [(0, 4), (1, 1)], ids=["first image", "second image"])
def test_a_prefix_hit_ending_inside_an_image_runs_the_rest_of_it(prompt, image, tiles_held):
    held = prompt.offsets[image] + tiles_held
    engine = make_engine(
        _runner=StepRunner({KV_CACHE: _Holding(held)}, node_resources={NODE: [KV_CACHE]}),
        _submodules={NODE: make_mgmt(submodule=prompt.node)},
        _keyed_walks={NODE: set(prompt.model.kv_labels()[KV_CACHE]["main"].keys.walks)},
    )
    batch = SimpleNamespace(
        node_name=NODE, cached_rids=set(), per_request_info_wrapped={RID: prompt.info}, per_request_input_metadata={},
        step_context=StepContext(request_ids=(RID,), graph_walk=WALK, slot=0, capture=False),
    )

    cut = engine._skip_cached_prefix(batch, RID, prompt.row)

    assert cut.input_seq_len == len(prompt.expected) - held, "the step runs tokens the cache already holds"
    _forward(prompt.node, cut)
    torch.testing.assert_close(prompt.ran(), prompt.expected[held:])


def test_a_chat_can_hold_several_large_images_up_to_the_request_limit(make_model):
    model, count = make_model(), MAX_REQUEST_IMAGE_TOKENS // MAX_IMAGE_TOKENS

    def tokens(images: int) -> list[int]:
        # one pixel high, so an image of the most tokens stays small
        largest = torch.zeros(3, 1, MAX_IMAGE_TOKENS * 40, dtype=torch.uint8)
        out = model.process_prompt(None, ["image"] * images, ["text"], {"image_inputs": [largest] * images})
        return out.metadata[MEDIA_LAYOUT]["tokens"]

    assert tokens(2) == [MAX_IMAGE_TOKENS] * 2
    with pytest.raises(ValueError, match=f"image tokens per request, got {MAX_IMAGE_TOKENS * (count + 1)}"):
        tokens(count + 1)
