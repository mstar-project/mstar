"""The paged arrays of a prompt-sink attention's prompt pass (`AttentionConfig.prompt_sink`).

A query at position q of a request whose prompt is P tokens long sees

    {k <= q : k < P or k > q - W}

for a window of W (Unlimited-OCR's R-SWA). That is two disjoint sets: the
window {q - W < k <= q}, which FlashInfer's ``window_left = W - 1`` runs over
the row's pages, and the prompt behind it, {k < min(P, q - W + 1)}, which this
module plans as a second pass, the prompt pass. The two are merged on their log-sum-exps,
where a query that sees no key in the prompt pass has -inf and an output of 0,
which the merge leaves out.

A row of one query (a decode) sees its first ``min(P, L - W)`` keys, L the
row's length after the step. A row of several queries is a prompt, or a chunk
of one, whose queries all sit within it, where R-SWA is causal attention: its
query q sees its keys up to q - W. FlashInfer's causal mask aligns a row's
queries to the end of its keys, which it defines for a row with at least as
many keys as queries (FA2 0.7.2 masks fewer wrongly), so such a row is planned
as up to two: its queries within W of the row's start (at q < W), which see no
key here, then the rest, causal over the row's first ``L - W`` keys, which
are at least as many. A row of several queries past its prompt (a decode
rebuilt after a drop, or a draft verified in one step) is refused.
"""

from collections.abc import Callable

import numpy as np
import torch

from mstar.engine.resources.kv.plan import HostLens, PagedIndptrs


def _int32(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.int32))


def prompt_behind_window(
    indptrs: PagedIndptrs, prompt_lens: np.ndarray, window: int, page_size: int,
    rows: int | None = None, make: Callable[[np.ndarray], torch.Tensor] | None = None,
) -> PagedIndptrs:
    """The prompt pass's paged arrays over the pages ``indptrs`` names, its rows in the
    order of ``indptrs``' queries (one row each, a prompt row up to two; see the module).
    ``prompt_lens`` holds each row's prompt length, -1 for a row that keeps none (a
    capture's or a replay's padding row), whose queries see nothing here. ``rows`` pads
    the plan with empty rows to that many, for a captured wrapper's fixed batch; ``make``
    turns each host array into the tensor the wrapper plans from (a pinned ring's
    ``take``). Raises ``ValueError`` for a row of several queries past its prompt."""
    make = make or _int32
    qo = indptrs.qo_indptr.numpy().astype(np.int64)
    kv_indptr = indptrs.paged_kv_indptr.numpy().astype(np.int64)
    indices = indptrs.paged_kv_indices.numpy()
    pages = np.diff(kv_indptr)
    if indptrs.kv_lens is not None:
        lens = np.asarray(indptrs.kv_lens.numpy(), dtype=np.int64)
    else:
        # FlashInfer's `get_seq_lens`
        lens = np.maximum(pages - 1, 0) * page_size + indptrs.paged_kv_last_page_len.numpy()
    prompt = np.asarray(prompt_lens, dtype=np.int64)
    kept = prompt >= 0
    queries = np.diff(qo)
    past = kept & (queries > 1) & (lens > prompt)
    if past.any():
        row = int(np.flatnonzero(past)[0])
        raise ValueError(
            f"a prompt-sink attention runs a row of several queries only within its prompt; this one has "
            f"{int(queries[row])} queries ending at {int(lens[row])}, past its prompt of {int(prompt[row])}"
        )
    start = lens - queries
    many = kept & (queries > 1)
    # a prompt row's queries at q < window see none of it here: the first `front` of them
    front = np.where(many, np.minimum(queries, np.maximum(0, window - start)), 0)
    # each row's keys: a decode row's prompt behind its window, a prompt row's keys up to its
    # last query less the window (none for a padding row, or one with no query, whose length
    # the KV plan may give as a page it doesn't hold), never past the row's own pages
    behind = np.where(kept & (queries > 0),
                      np.clip(np.minimum(np.where(many, lens, prompt), lens - window), 0, None), 0)
    behind = np.minimum(behind, pages * page_size)
    # rows of the plan: a split row's front first, with no keys, then the rest (a row
    # whose queries all sit at q < window has no keys here already: it is at most the
    # window long)
    split = (front > 0) & (front < queries)
    sub_queries = np.where(split, queries - front, queries)
    count = len(queries) + int(split.sum())
    q_rows = np.empty(count, dtype=np.int64)
    kv_rows = np.empty(count, dtype=np.int64)
    source = np.empty(count, dtype=np.int64)
    at = np.arange(len(queries)) + np.concatenate([[0], np.cumsum(split)[:-1]])
    q_rows[at + split] = sub_queries
    kv_rows[at + split] = behind
    source[at + split] = np.arange(len(queries))
    q_rows[at[split]] = front[split]
    kv_rows[at[split]] = 0
    source[at[split]] = np.flatnonzero(split)
    if rows is not None:
        if count > rows:
            raise ValueError(f"the prompt pass plans {count} rows, past the {rows} its wrapper holds")
        q_rows = np.concatenate([q_rows, np.zeros(rows - count, dtype=np.int64)])
        kv_rows = np.concatenate([kv_rows, np.zeros(rows - count, dtype=np.int64)])
        source = np.concatenate([source, np.full(rows - count, -1, dtype=np.int64)])
    behind_pages = -(-kv_rows // page_size)
    last = np.where(behind_pages > 0, kv_rows - (behind_pages - 1) * page_size, 0)
    qo_out = np.zeros(len(q_rows) + 1, dtype=np.int64)
    np.cumsum(q_rows, out=qo_out[1:])
    indptr = np.zeros(len(q_rows) + 1, dtype=np.int64)
    np.cumsum(behind_pages, out=indptr[1:])
    # each plan row's pages: the leading ones of the row it came from
    page_row = np.repeat(np.arange(len(q_rows)), behind_pages)
    within = np.arange(int(indptr[-1])) - indptr[page_row]
    picked = indices[kv_indptr[source[page_row]] + within]
    return PagedIndptrs(
        qo_indptr=make(qo_out),
        paged_kv_indptr=make(indptr),
        paged_kv_indices=make(picked),
        paged_kv_last_page_len=make(last),
        kv_lens=_int32(kv_rows).as_subclass(HostLens),
    )
