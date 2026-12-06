"""How a model on the paged DSA prefills a long prompt.

A prompt longer than one step's tokens prefills in chunks, each landing its latents and index keys before the next
reads them. A chunk's rows fit one sparse plan, so a chunk is `sparse_mla.MAX_ROWS` tokens.

A captured prefill scores each row's index keys against the keys of its own bucket, so it is right only for rows whose
prompt starts in the step. A row whose chunk starts past 0, a later chunk or the first past a cached prefix, reads keys
from before the step, so a prefill step with such a row runs eager. It gets a capture key no capture has,
`EAGER_PREFILL_KEY`, and `prefill_capture_key` gives a step's key from where its rows' chunks start: the engine's
`InputMetadata.chunk_start` for `cg_key_info`, and each row's `NodeInputs.chunk_start` for `declare_step`, so the two
agree.
"""
from __future__ import annotations

from collections.abc import Iterable

from mstar.engine.resources.dsa.sparse_mla import MAX_ROWS

PREFILL_CHUNK_TOKENS = MAX_ROWS
EAGER_PREFILL_KEY = "eager"


def prefill_capture_key(chunk_starts: Iterable[int]) -> str | None:
    """The capture key of a prefill step whose rows' chunks start at ``chunk_starts``. A step whose rows all start
    their prompts gets None, the key every capture is taken under; any other gets `EAGER_PREFILL_KEY`."""
    return EAGER_PREFILL_KEY if any(start > 0 for start in chunk_starts) else None
