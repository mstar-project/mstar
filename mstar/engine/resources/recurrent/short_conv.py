"""Ring-buffer addressing and prompt-tail writes for `ShortConv` updates on a `RecurrentStatePool`."""

from __future__ import annotations

from typing import NamedTuple

import torch


class ShortConvAddress(NamedTuple):
    """Per-token ring-buffer addressing for a `ShortConv` step, computed from the pool's row slots, sink slot, ring
    size, kernel width and optional prefix snapshot targets.

    A row's ring keeps its convolution inputs by position, ``p % ring``. Decode and verify steps write directly into
    each live row's ring (each padding row holds the sink and writes slot -1). A prompt or mixed step may span more
    tokens than the ring holds, so its tokens write into the sink's ring while ``tail`` copies each row's last
    ``kernel - 1`` inputs (and any prefix snapshot boundary inputs) into their own rings."""

    pos: torch.Tensor  # (tokens,) int64: each token's position
    seq_idx: torch.Tensor  # (tokens,) int32: each token's row index
    query_start: torch.Tensor  # (tokens,) int32: first token index of each token's row
    block_table: torch.Tensor  # (rows, 1) int32: each row's slot, whose ring its taps are read from
    slot_mapping: torch.Tensor  # (tokens,) int64: slot * ring + pos % ring, or -1 for padding tokens
    tail: torch.Tensor | None  # prompt/mixed step's (3, n) int64 (token, slot, entry) ring-tail copies, else None
    padding: torch.Tensor  # (tokens,) bool: True for bucket-padding tokens that belong to no live row


def address(
    pos: torch.Tensor,
    slots: torch.Tensor,
    sink: int,
    ring: int,
    kernel: int,
    *,
    span: int | None = None,
    last: torch.Tensor | None = None,
    snapshots: torch.Tensor | None = None,
) -> ShortConvAddress:
    """Compute `ShortConvAddress` for tokens at ``pos`` over rows at ``slots`` (rows,), with padding rows on ``sink``.

    Pass ``span`` for a decode or verify step whose rows hold ``span`` tokens each (padding rows too), or ``last``
    (rows,) for a prompt or mixed step where ``last[r]`` is row ``r``'s last token (an empty padding row repeats the
    previous row's) and ``snapshots`` is the pool's ``(n, 3)`` ``(row, offset, snapshot_slot)`` table."""
    if (span is None) == (last is None):
        raise ValueError("ShortConv addressing requires exactly one of span or last")
    tokens = torch.arange(pos.shape[0], device=pos.device)
    if span is not None:
        seq_idx = tokens // span
        slot = slots[seq_idx]
        padding = slot == sink
        slot_mapping = torch.where(padding, -1, slot.long() * ring + pos % ring)
        return ShortConvAddress(pos, seq_idx.int(), (seq_idx * span).int(), slots[:, None], slot_mapping, None, padding)
    cu = torch.cat([last.new_zeros(1), last + 1])
    # each token's row: the rows that end before it
    seq_idx = torch.searchsorted(last, tokens).clamp(max=slots.shape[0] - 1)
    # every live token writes the sink's ring, and bucket padding past the rows writes nowhere
    padding = tokens >= cu[-1]
    slot_mapping = torch.where(padding, -1, sink * ring + pos % ring)
    lags = torch.arange(kernel - 1, device=pos.device)
    back = torch.maximum(last[:, None] - lags, cu[:-1, None]).clamp(max=pos.shape[0] - 1).flatten()
    tail = torch.stack([back, slots.long().repeat_interleave(kernel - 1), pos[back] % ring])
    if snapshots is not None:
        # a snapshot ``offset`` tokens into its row takes the inputs before it; a (0, 0, sink) one writes the sink
        row, offset, snap = snapshots.long().unbind(1)
        before = torch.maximum(
            cu[row, None] + offset[:, None] - 1 - lags, cu[row, None],
        ).clamp(max=pos.shape[0] - 1).flatten()
        tail = torch.cat([tail, torch.stack([before, snap.repeat_interleave(kernel - 1), pos[before] % ring])], dim=1)
    return ShortConvAddress(pos, seq_idx.int(), cu[seq_idx].int(), slots[:, None], slot_mapping, tail, padding)


def store_tail(
    cache: torch.Tensor, *, x: torch.Tensor, tail: torch.Tensor | None, offset: int, width: int,
) -> None:
    """Copy a prompt or mixed step's ring-tail inputs (and any prefix snapshot tails) from ``x`` into ``cache`` at
    ``offset : offset + width`` per head, using ``tail`` from `ShortConvAddress`."""
    if tail is None:
        return
    token, slot, entry = tail
    cache[slot, :, entry, offset : offset + width] = x[token].to(cache.dtype).view(-1, cache.shape[1], width)
