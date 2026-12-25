"""postprocess emits each token's raw bytes, so a character split across tokens
survives per-token streaming."""

import pytest
import torch

from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
from mstar.model.glm5_next.glm5_next_model import Glm5NextModel
from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule


class _ByteLevelTokenizer:
    # GPT-2 byte-level token strings: "Ã" + "©" are the bytes of "é", "Ġ" is a space
    all_special_ids = [0]
    _tokens = {0: "<|endoftext|>", 1: "Ã", 2: "©", 3: "Ġhi", 4: "</think>"}

    def convert_ids_to_tokens(self, ids):
        return [self._tokens[i] for i in ids]


def test_postprocess_emits_raw_token_bytes():
    m = Glm5NextModel("x")
    m._tokenizer = _ByteLevelTokenizer()
    out = [m.postprocess(torch.tensor([i]), "text") for i in (1, 2)]
    assert out == [b"\xc3", b"\xa9"]
    assert b"".join(out).decode("utf-8") == "é"
    # special tokens drop; added non-special ones stay
    assert m.postprocess(torch.tensor([4, 3, 0]), "text") == b"</think> hi"


@pytest.mark.parametrize(("drafts", "values"), [(0, {"new_token": "new_token"}), (1, {})])
def test_decode_tokens_are_sent_as_values_except_with_mtp(drafts, values):
    """A verify step sends several tokens per chat, and a value holds one."""
    model = Glm5NextModel("x", config_variant="reduced", mtp_num_draft_tokens=drafts)
    llm = Glm5NextLLMSubmodule(Glm5NextForCausalLM(model.config), model.config)
    (edge,) = (e for e in model.get_graph_walk_graphs()["decode"].get_nodes()["LLM"].outputs if e.name == "new_token")

    assert llm.inline_signals("decode") == values
    assert edge.next_node == EMIT_TO_CLIENT and not edge.persist, "only client edges that aren't persisted take values"
