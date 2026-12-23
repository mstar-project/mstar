"""The token each prompt row pairs with in an MTP pass over a prefill."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mstar.model.submodule_base import InputMetadata, NodeInputs

EAGER_PREFILL_KEY = "eager"


def mtp_prefill_key(rows: Iterable[InputMetadata | NodeInputs]) -> str | None:
    """A nonfinal chunk needs the next chunk's first token, an input no MTP capture holds."""
    return None if all(row.is_final_chunk for row in rows) else EAGER_PREFILL_KEY


def next_ids(input_ids: torch.Tensor, last: torch.Tensor, paired: torch.Tensor) -> torch.Tensor:
    """Each row's next token for an MTP pass over a prefill's ``input_ids``: row i takes token i + 1, and each
    prompt's last row ``last[j]`` takes ``paired[j]``, the token sampled there or the next chunk's first.

    A captured bucket's padding row (span 0) repeats the last index of the row before. Its ``paired`` goes to a sink
    slot past the rows, so it never takes a real row's token, whatever the two hold. Rolled, not shifted into empty
    memory: the padding rows' tokens must be valid ids for the embedding. Device ops only, so a captured replay runs
    it too.
    """
    tokens = input_ids.shape[0]
    real = torch.ones_like(last, dtype=torch.bool)
    real[1:] = last[1:] != last[:-1]
    nxt = torch.cat([torch.roll(input_ids, -1), input_ids[:1]])
    return nxt.index_copy_(0, torch.where(real, last, tokens), paired.to(nxt.dtype))[:tokens]
