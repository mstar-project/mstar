"""Qwen3.5-2B drafting with its own MTP layer, served (GPU; the weights cached or downloaded).

A greedy reply is the plain server's up to a near tie, since the target verifies every draft: a bfloat16 verify block
and a one-token decode step can break a near tie apart, so where two replies first differ, the plain server's pick
there was a near tie. That holds whatever the drafts are, so the layer's own wiring (its weights, its inputs, the row
each draft pass runs at, the seed) shows only in how many of its drafts are accepted: each decode step streams the
tokens it kept as one chunk.

    pytest test/integration/test_qwen3_5_mtp_real_weights.py -q
"""

from __future__ import annotations

import base64
import json
import math
from typing import NamedTuple

import pytest
import requests
import torch
import yaml
from test_prefill_stop_real_weights import REPO, _load_e2e

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

CONFIG = REPO / "configs" / "qwen3_5_2b_mtp.yaml"
PLAIN = REPO / "configs" / "qwen3_5_2b.yaml"
TOKENS = 96
# what a chat model answers at length and predictably: code and plain prose
PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain how a hash map handles collisions, comparing chaining and open addressing.",
    "List the planets of the solar system in order, one line each, with one fact about each.",
    "Write a bash script that prints the 10 largest files under the current directory.",
)
GREEDY = {"enable_thinking": False, "max_output_tokens": TOKENS, "temperature": 0.0, "ignore_eos": True,
          "return_token_ids": True}
# The plain server's probability of its pick where a drafting reply first differs from it, at most. Two tokens a
# bfloat16 step can swap are both near the top, so the pick has about half the mass at most; one far above the rest
# is no tie.
NEAR_TIE = 0.6


class _Reply(NamedTuple):
    chunks: list[list[int]]  # each streamed chunk's token ids
    logprobs: list[float]  # the server's log-prob of each id, where it reports them

    @property
    def ids(self) -> list[int]:
        return [token for chunk in self.chunks for token in chunk]


def _reply(url: str, prompt: str, logprobs: bool) -> _Reply:
    """One streamed greedy reply."""
    kwargs = {**GREEDY, "return_logprobs": logprobs}
    data = {"text": prompt, "output_modalities": "text", "streaming": "true", "model_kwargs": json.dumps(kwargs)}
    r = requests.post(url + "/generate", data=data, stream=True, timeout=600)
    r.raise_for_status()
    chunks, lps = [], []
    for line in r.iter_lines():
        if line:
            chunk = json.loads(line)
            if chunk["modality"] == "error":
                raise AssertionError(base64.b64decode(chunk["data"]).decode(errors="replace"))
            metadata = chunk.get("metadata") or {}
            if metadata.get("token_ids"):
                chunks.append(metadata["token_ids"])
                lps += metadata.get("logprobs", [])
    return _Reply(chunks, lps)


@pytest.fixture(scope="module")
def replies(tmp_path_factory):
    """Each prompt's greedy reply from the drafting server, then from the plain one with its log-probs."""
    root = tmp_path_factory.mktemp("qwen3_5_mtp")
    plain = yaml.safe_load(PLAIN.read_text())
    # text replies alone: its image warmups fetch from the hub
    del plain["warmup_requests"]
    plain["resources"].setdefault("sampler", {})["enable_logprobs"] = True
    (root / "plain.yaml").write_text(yaml.safe_dump(plain))
    out = {}
    for name, config in (("mtp", CONFIG), ("plain", root / "plain.yaml")):
        with _load_e2e("server").Server(REPO, config, root / f"{name}.log") as url:
            out[name] = [_reply(url, prompt, logprobs=name == "plain") for prompt in PROMPTS]
    return out


def test_a_greedy_reply_is_the_plain_servers_up_to_a_near_tie(replies):
    for prompt, mtp, plain in zip(PROMPTS, replies["mtp"], replies["plain"], strict=True):
        got, want = mtp.ids, plain.ids
        assert len(got) == len(want) == len(plain.logprobs) == TOKENS
        at = next((i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b), None)
        if at is not None:
            p = math.exp(plain.logprobs[at])
            assert p <= NEAR_TIE, (
                f"{prompt!r}: token {at} is {got[at]}, where the plain server picked {want[at]} with p = {p:.2f}"
            )


def test_the_mtp_layers_drafts_are_accepted(replies):
    """Past its first draft too: the 2B keeps 2.81 tokens a step on these greedy prompts (an H200), and 1.78 when
    each draft pass repeats the first draft. The floor leaves 0.31 of margin under 2.81."""
    # the prompt step streams the first token alone, each decode step the tokens it kept
    kept = sum(len(reply.ids) - 1 for reply in replies["mtp"])
    steps = sum(len(reply.chunks) - 1 for reply in replies["mtp"])
    per_step = kept / steps
    assert per_step >= 2.5, f"a decode step keeps {per_step:.2f} tokens of its 3 drafts and the token after"
