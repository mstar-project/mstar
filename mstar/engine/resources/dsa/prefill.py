"""How a model on the paged DSA prefills a long prompt.

A prompt longer than one step's tokens prefills in chunks, each landing its latents and index keys before the next
reads them. A chunk's rows fit one sparse plan, so a chunk is `sparse_mla.MAX_ROWS` tokens.

A captured prefill scores each row's index keys against the keys of its own bucket, so it is right only for rows whose
prompt starts in the step. A row whose chunk starts past 0, a later chunk or the first past a cached prefix, reads keys
from before the step, so a prefill step with such a row runs eager. Under MTP a chunk that stops short of its prompt's
end runs eager too: its MTP pass pairs its last row with the next chunk's first token, an input no capture holds.

Such a step gets a capture key no capture has, `EAGER_PREFILL_KEY`. `prefill_capture_key` gives a step's key from its
rows' chunks: the engine's `InputMetadata` for `cg_key_info`, and each row's `NodeInputs` for `declare_step`, which
carry the same `chunk_start` and `is_final_chunk`, so the two agree.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from mstar.engine.resources.dsa.sparse_mla import MAX_ROWS

PREFILL_CHUNK_TOKENS = MAX_ROWS
EAGER_PREFILL_KEY = "eager"


class _Chunk(Protocol):
    @property
    def chunk_start(self) -> int: ...

    @property
    def is_final_chunk(self) -> bool: ...


def prefill_capture_key(rows: Iterable[_Chunk], *, mid_prompt_eager: bool = False) -> str | None:
    """The capture key of a prefill step over ``rows``. A step whose rows all start their prompts, and with
    ``mid_prompt_eager`` (MTP) also end them, gets None, the key every capture is taken under; any other gets
    `EAGER_PREFILL_KEY`."""
    for row in rows:
        if row.chunk_start > 0 or (mid_prompt_eager and not row.is_final_chunk):
            return EAGER_PREFILL_KEY
    return None
