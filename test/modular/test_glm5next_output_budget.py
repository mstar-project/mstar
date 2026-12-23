"""GLM-5.3-Flash's output budget, decode loop cap and chat-template call. check_stop
enforces a request's ``max_tokens``; the loop's ``max_iters`` is only the runaway guard."""

import pytest
import torch
from jinja2 import TemplateError

from mstar.api_server.openai.adapters import flatten_messages
from mstar.conductor.conductor import Conductor
from mstar.graph.base import Loop
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel


def _model(**kwargs) -> Glm5NextModel:
    # byte tokenizer: no HF IO at construction
    return Glm5NextModel("x", tokenizer_mode="byte", **kwargs)


def _decode(m: Glm5NextModel) -> Loop:
    decode = m.get_graph_walk_graphs()["decode"]
    assert isinstance(decode, Loop)
    return decode


@pytest.mark.parametrize("k", [0, 3])
def test_a_budget_past_the_window_is_refused_not_clamped(k):
    m = _model(mtp_num_draft_tokens=k)
    topk = m.config.index_topk
    # a one-token prompt's context reaches index_topk after topk - 1 iterations; the prefill
    # emits the first token
    assert _decode(m).max_iters == topk - 1
    conductor = Conductor.__new__(Conductor)
    conductor.model = m
    conductor._loop_max_iters = {"decode_loop": _decode(m).max_iters}
    assert conductor._max_output_tokens({"max_output_tokens": 10_000}) == 10_000
    assert conductor._loop_caps({"max_output_tokens": topk}) == {"decode_loop": topk - 1}
    for over in (topk + 1, 10_000):
        with pytest.raises(ValueError, match=f"runs at most {topk - 1}"):
            conductor._loop_caps({"max_output_tokens": over})


def test_mtp_loop_cap_is_held_to_the_context():
    m = _model(mtp_num_draft_tokens=3)
    # every verify step emits a token at least and stores k + 1 cache rows, which the holed pool
    # keeps for each token of the context
    assert _decode(m).max_iters == m.config.context_limit - 1


def test_chat_template_returns_the_bare_ids():
    class ChatTokenizer:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages, **kwargs):
            # transformers 5 returns a BatchEncoding unless return_dict=False
            assert kwargs.get("return_dict") is False
            return torch.tensor([[7, 8, 9]])

    m = Glm5NextModel("x")
    m._tokenizer = ChatTokenizer()
    ids = m.process_prompt("hi", ["text"], ["text"]).new_input_tensors["text_inputs"][0]
    assert ids.tolist() == [7, 8, 9]


def test_long_context_budget_follows_the_window():
    """Under dsa_long_context the budget, set or not, and the loop cap follow max_seq_len."""
    m = _model(dsa_long_context=True, max_seq_len=1 << 20)
    assert m.get_max_output_tokens() == m.get_max_output_tokens(max_output_tokens=None) == 1 << 20
    assert m.get_max_output_tokens(max_output_tokens=5000) == 5000
    assert _decode(m).max_iters == m.config.context_limit - 1 == (1 << 20) - 1


class _RecordingTokenizer:
    chat_template = "{{ messages }}"

    def __init__(self, refuse: bool = False):
        self.messages, self.refuse = None, refuse

    def apply_chat_template(self, messages, **kwargs):
        if self.refuse:
            raise TemplateError("roles must alternate")
        self.messages = messages
        return torch.tensor([[7, 8, 9]])


def test_a_chat_keeps_its_turns_in_their_roles(tmp_path):
    chat = [
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "bonjour"},
        {"role": "user", "content": "how are you?"},
    ]
    text, _, _, parts = flatten_messages(chat, tmp_path)
    m = Glm5NextModel("x")
    m._tokenizer = tok = _RecordingTokenizer()
    m.process_prompt(text, ["text"], ["text"], prompt_parts=parts)
    assert tok.messages == [
        {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "bonjour"}, {"role": "user", "content": "how are you?"},
    ]


def test_a_chat_the_template_refuses_is_a_400():
    m = Glm5NextModel("x")
    m._tokenizer = _RecordingTokenizer(refuse=True)
    with pytest.raises(ValueError, match="refused the chat"):
        m.process_prompt("hi", ["text"], ["text"])
