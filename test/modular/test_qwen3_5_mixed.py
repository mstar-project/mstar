"""Qwen3.5 text prefill and decode rows ride in one step: the model declares
the combined walk, a mixed step tracks only its prefill rows' prompt tokens,
and the GDN kernel choice follows a packed capture rather than the spans."""
from types import SimpleNamespace

import pytest
import torch

from mstar.engine.resources.linear_attn.gdn import GDNManager
from mstar.engine.resources.recurrent.pool import RecurrentAddressing
from mstar.model.keys import MIXED
from mstar.model.qwen3_5.config import SAMPLER
from mstar.model.qwen3_5.qwen3_5_model import Qwen3_5DenseModel
from mstar.model.qwen3_5.submodules import LLMSubmodule
from mstar.model.submodule_base import ARNodeInputs


def _without_config() -> Qwen3_5DenseModel:
    """The model built without its config, which its state declaration needs: it says instead that its LLM verifies
    no drafts (`MultimodalDecoderModel.verify_draft_tokens`)."""
    model = object.__new__(Qwen3_5DenseModel)
    model.verify_draft_tokens = 0
    return model


def test_text_prefill_and_decode_share_the_mixed_walk():
    assert Qwen3_5DenseModel.get_combined_graph_walks(_without_config()) == {
        "LLM": {MIXED: {"prefill_text", "decode"}},
    }


def test_a_mixed_step_tracks_only_its_prefill_rows_prompt_tokens():
    llm = object.__new__(LLMSubmodule)
    prompt = torch.tensor([5, 6, 7])
    rows = [
        ARNodeInputs(input_seq_len=1, input_ids=torch.tensor([9]), graph_walk="decode"),
        ARNodeInputs(input_seq_len=3, input_ids=prompt, graph_walk="prefill_text"),
    ]

    step = llm.declare_step(MIXED, [0, 1], rows)

    tracked = step.state[SAMPLER].prompt_tokens
    assert list(tracked) == [1] and tracked[1] is prompt


class _Recorder(GDNManager):
    def __init__(self):
        self.kinds = []
        self.config = SimpleNamespace(splits=())
        self._splits = {}

    def _get_wrapper(self, label, is_decode, lease=None, split=False):
        self.kinds.append("decode" if is_decode else "prefill")
        return SimpleNamespace(plan=lambda *args: None)


@pytest.mark.parametrize("force_prefill,spans,kind", [
    (False, [1, 1], "decode"),
    (False, [1, 3], "prefill"),
    (True, [1, 1], "prefill"),  # a packed capture replays mixed steps
])
def test_the_kernel_follows_a_packed_capture_not_the_spans(force_prefill, spans, kind):
    gdn = _Recorder()
    segments = [SimpleNamespace(span=s) for s in spans]
    addressing = RecurrentAddressing(
        slot_indices=torch.zeros(4, dtype=torch.long),
        has_state=torch.zeros(4, dtype=torch.bool),
        num_rows=len(spans),
    )
    ctx = SimpleNamespace(force_prefill=force_prefill, slot_lease=None, graph_walk="decode")

    gdn._build_plan("main", segments, addressing, ctx)

    assert gdn.kinds == [kind]


def test_packed_gdn_rejects_out_of_place_decode_slots():
    gdn = _Recorder()
    addressing = RecurrentAddressing(
        slot_indices=torch.tensor([1], dtype=torch.int32),
        write_slot_indices=torch.tensor([2], dtype=torch.int32),
        has_state=torch.tensor([True]),
        num_rows=1,
    )
    ctx = SimpleNamespace(force_prefill=True, slot_lease=None, graph_walk="decode")
    with pytest.raises(RuntimeError, match="twin slots"):
        gdn._build_plan("main", [SimpleNamespace(span=1)], addressing, ctx)
    assert not gdn.kinds


@pytest.mark.parametrize("walk,inputs,length", [
    ("decode", {}, 1),
    ("prefill_text", {"text_inputs": [torch.zeros(7, dtype=torch.long)]}, 7),
    ("prefill_vision", {"text_inputs": [torch.zeros(7, dtype=torch.long)]}, None),
])
def test_text_and_decode_rows_report_their_length(walk, inputs, length):
    info = object.__new__(LLMSubmodule).get_input_sequence_len(walk, None, inputs)

    assert (info.seq_len if info is not None else None) == length


def test_text_prefill_chunks_under_a_budget_that_fits_the_captures():
    model = _without_config()
    model.config = SimpleNamespace(max_position_embeddings=4096)
    model.vision_config = None
    policies = model.chunking_policy_of()

    assert policies[("LLM", "prefill_text")].chunkable
    assert ("LLM", "prefill_vision") not in policies
    mixed = policies[("LLM", MIXED)]
    assert not mixed.chunkable and mixed.max_batch_tokens == LLMSubmodule.MAX_BATCH_TOKENS
    # decode rows count inside the budget, and a step over a bucket pads to the next one up
    assert LLMSubmodule.MAX_BATCH_TOKENS in LLMSubmodule.PREFILL_TOKEN_BUCKETS

