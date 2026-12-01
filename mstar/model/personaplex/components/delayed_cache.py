# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
# Copyright (c) Kyutai, all rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#
# Adapted for M* on 2026-09-28 from NVIDIA/personaplex models/lm.py at
# 3428dfd95309a7f3c84fd93259ded0f810d1ff91: independent integer cache component.
"""Integer state of LMGen, independent of transformers and M* resources.

``DelayedTokenCache`` mirrors the reference one request at a time. ``prepare``
returns False only for token-frame priming (no forward). Otherwise read
``model_input``, ``target`` and ``target_provided``, run the model, and ``commit``
its raw sampled text/audio. Forced depth inputs must use the live target mask.
Commit returns the delayed output and advances the offset.

``prepare_rows`` and ``commit_rows`` are one generate frame of the same logic over
a batch whose rows sit at different offsets, with no host reads, so they can run
inside a captured graph. A generate frame is always past the initial-token refill,
because conditioning runs more than ``MAX_DELAY`` frames first.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from ..config import (
    AUDIO_CODEBOOKS_PER_STREAM,
    AUDIO_INITIAL_TOKEN_ID,
    CACHE_SIZE,
    CONDITIONING_EDGES,
    DELAYS,
    MAX_DELAY,
    NUM_AUDIO_CODEBOOKS,
    NUM_CODEBOOKS,
    SILENCE_FRAMES,
    SILENCE_TOKENS,
    SINE_TOKENS,
    TEXT_INITIAL_TOKEN_ID,
    TEXT_PAD_TOKEN_ID,
    UNGENERATED_TOKEN_ID,
)

_USER_CODEBOOKS = 1 + AUDIO_CODEBOOKS_PER_STREAM


class CacheRows(NamedTuple):
    """The caches of B requests: tokens and forced mask ``[B, 17, 4]``, offsets ``[B]``."""

    tokens: torch.Tensor
    provided: torch.Tensor
    offset: torch.Tensor


class PreparedRows(NamedTuple):
    """One generate frame's inputs: ``model_input`` is ``[B, 17, 1]``, ``target`` and ``forced`` ``[B, 17]``."""

    rows: CacheRows
    model_input: torch.Tensor
    target: torch.Tensor
    forced: torch.Tensor


def _column(offset: torch.Tensor) -> torch.Tensor:
    return (offset % CACHE_SIZE).view(-1, 1, 1).expand(-1, NUM_CODEBOOKS, 1)


def prepare_rows(rows: CacheRows, user: torch.Tensor, delays: torch.Tensor) -> PreparedRows:
    """Write each row's user codes ``[B, 8]`` and read its input and target columns.

    ``delays`` is ``DELAYS`` as a tensor on the rows' device, since a captured graph
    must not build one from host data.
    """
    columns = ((rows.offset[:, None] + delays[_USER_CODEBOOKS:]) % CACHE_SIZE)[:, :, None]
    tokens, provided = rows.tokens.clone(), rows.provided.clone()
    tokens[:, _USER_CODEBOOKS:].scatter_(2, columns, user[:, :, None])
    provided[:, _USER_CODEBOOKS:].scatter_(2, columns, True)
    target_column = _column(rows.offset)
    return PreparedRows(
        CacheRows(tokens, provided, rows.offset),
        tokens.gather(2, _column(rows.offset - 1)),
        tokens.gather(2, target_column)[:, :, 0],
        provided.gather(2, target_column)[:, :, 0],
    )


def commit_rows(
    prepared: PreparedRows, sampled_text: torch.Tensor, sampled_audio: torch.Tensor, delays: torch.Tensor,
) -> tuple[CacheRows, torch.Tensor]:
    """Keep forced values, clear the consumed mask and gather each row's delayed output ``[B, 17, 1]``.

    Same order as ``DelayedTokenCache.commit``: delay-0 tokens from offset-1 and delay-1 from offset.
    """
    rows = prepared.rows
    samples = torch.cat((sampled_text[:, None], sampled_audio), dim=1)
    kept = torch.where(prepared.forced, prepared.target, samples)
    tokens = rows.tokens.scatter(2, _column(rows.offset), kept[:, :, None])
    provided = rows.provided.scatter(2, _column(rows.offset - 1), False)
    output = tokens.gather(2, ((rows.offset[:, None] - MAX_DELAY + delays) % CACHE_SIZE)[:, :, None])
    return CacheRows(tokens, provided, rows.offset + 1), output


class DelayedTokenCache:
    """Mirror [PP] LMGen.prepare_step_input/process_transformer_output.

    Token tensors are int64 on the cache device: agent/user [B,8,1], text
    [B], sampled audio [B,16]. Properties are live views for teacher forcing;
    callers must clone them if they need snapshots after ``commit``.
    """

    def __init__(self, batch_size: int = 1, device: str | torch.device = "cpu"):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.cache = torch.full(
            (batch_size, NUM_CODEBOOKS, CACHE_SIZE), UNGENERATED_TOKEN_ID, dtype=torch.long, device=device
        )
        self.provided = torch.zeros_like(self.cache, dtype=torch.bool)
        self.initial = torch.full(
            (batch_size, NUM_CODEBOOKS, 1), AUDIO_INITIAL_TOKEN_ID, dtype=torch.long, device=device
        )
        self.initial[:, 0] = TEXT_INITIAL_TOKEN_ID
        self.offset = 0
        self._prepared = False
        self._delays = torch.tensor(DELAYS, device=device)

    def _validate(self, name: str, value: torch.Tensor, shape: tuple[int, ...]) -> None:
        if value.shape != shape or value.dtype != torch.long or value.device != self.cache.device:
            raise ValueError(f"{name} must be int64 {shape} on {self.cache.device}")

    def prepare(
        self, *, user: torch.Tensor | None = None, agent: torch.Tensor | None = None, text: torch.Tensor | None = None
    ) -> bool:
        """Write provided tokens before the initial-token refill ([PP] lm.py:741-802).

        At offset 0, delay-0 values are overwritten immediately. Delay-1
        values survive until the offset-1 refill. Missing streams are sampled.
        """
        if self._prepared:
            raise RuntimeError("commit the prepared step before preparing another")
        batch = self.cache.shape[0]
        # Validate all inputs before mutating state.
        for name, tokens in (("user", user), ("agent", agent)):
            if tokens is not None:
                self._validate(name, tokens, (batch, AUDIO_CODEBOOKS_PER_STREAM, 1))
        if text is not None:
            self._validate("text", text, (batch,))
        for start, tokens in ((1 + AUDIO_CODEBOOKS_PER_STREAM, user), (1, agent)):
            if tokens is None:
                continue
            for q in range(AUDIO_CODEBOOKS_PER_STREAM):
                k = start + q
                column = (self.offset + DELAYS[k]) % CACHE_SIZE
                self.cache[:, k, column] = tokens[:, q, 0]
                self.provided[:, k, column] = True
        if text is not None:
            column = (self.offset + DELAYS[0]) % CACHE_SIZE
            self.cache[:, 0, column] = text
            self.provided[:, 0, column] = True
        for k, delay in enumerate(DELAYS):
            if self.offset <= delay:
                self.cache[:, k, self.offset % CACHE_SIZE] = self.initial[:, k, 0]
                self.provided[:, k, self.offset % CACHE_SIZE] = True
        if self.offset == 0:
            self.cache[:, :, 0] = self.initial[:, :, 0]
            self.offset += 1
            return False
        self._prepared = True
        return True

    def prepare_embedding(self) -> None:
        """Prepare dummy tokens exactly as step_embeddings ([PP] lm.py:853-863).

        The first embedding consumes two dummy prepares; later ones consume
        one. Embeddings themselves belong to the temporal transformer.
        """
        dummy = self.initial[:, 1 : 1 + AUDIO_CODEBOOKS_PER_STREAM]
        text = torch.full_like(self.initial[:, 0, 0], TEXT_PAD_TOKEN_ID)
        while not self.prepare(user=dummy, agent=dummy, text=text):
            pass

    def _require_prepared(self) -> None:
        if not self._prepared:
            raise RuntimeError("prepare a forward step first")

    @property
    def model_input(self) -> torch.Tensor:
        self._require_prepared()
        column = (self.offset - 1) % CACHE_SIZE
        return self.cache[:, :, column : column + 1]

    @property
    def target(self) -> torch.Tensor:
        self._require_prepared()
        column = self.offset % CACHE_SIZE
        return self.cache[:, :, column : column + 1]

    @property
    def target_provided(self) -> torch.Tensor:
        self._require_prepared()
        column = self.offset % CACHE_SIZE
        return self.provided[:, :, column : column + 1]

    def target_all_provided(self) -> bool:
        return bool(self.target_provided.all())

    def commit(self, sampled_text: torch.Tensor, sampled_audio: torch.Tensor) -> torch.Tensor | None:
        """Preserve forced values, clear the consumed mask and gather ([PP] lm.py:899-952).

        Gather mixes delay-0 tokens from offset-1 and delay-1 from offset.
        There is no final flush: the last delay-0 samples are never emitted.
        """
        self._require_prepared()
        batch = self.cache.shape[0]
        self._validate("sampled_text", sampled_text, (batch,))
        self._validate("sampled_audio", sampled_audio, (batch, NUM_AUDIO_CODEBOOKS))
        input_column = (self.offset - 1) % CACHE_SIZE
        target_column = self.offset % CACHE_SIZE
        self.provided[:, :, input_column] = False
        samples = torch.cat((sampled_text[:, None], sampled_audio), dim=1)
        self.cache[:, :, target_column] = torch.where(
            self.provided[:, :, target_column], self.cache[:, :, target_column], samples
        )
        output = None
        if self.offset > MAX_DELAY:
            columns = ((self.offset - MAX_DELAY + self._delays) % CACHE_SIZE).view(1, -1, 1)
            output = self.cache.gather(2, columns.expand(batch, -1, 1))
        self.offset += 1
        self._prepared = False
        return output

    def to_rows(self) -> "CacheRows":
        """A copy of this cache as ``CacheRows``; a prepared-but-uncommitted cache is never copied."""
        if self._prepared:
            raise RuntimeError("commit the prepared step before copying the cache")
        offset = torch.full((self.cache.shape[0],), self.offset, dtype=torch.long, device=self.cache.device)
        return CacheRows(self.cache.clone(), self.provided.clone(), offset)

    def load(self, cache: torch.Tensor) -> None:
        """Restore only voice tokens ([PP] lm.py:1031-1038), retaining offset/mask.

        This is the reference .pt replay operation, not a full state restore.
        The preset batch must match the live batch. Broadcasting a real B=1
        preset into a B=2 cache is not supported; batched requests each keep a B=1 cache.
        """
        if self._prepared:
            raise RuntimeError("commit the prepared step before loading a voice cache")
        self._validate("voice cache", cache, tuple(self.cache.shape))
        self.cache.copy_(cache)


class ConditioningInputs(NamedTuple):
    """Each conditioning frame of one request: its input tokens ``model_input [F, 17, 1]``, and the cache after it,
    ``rows`` with a leading frame axis (tokens and forced mask ``[F, 17, 4]``, the mask int64; offsets ``[F]``)."""

    model_input: torch.Tensor
    rows: CacheRows


def conditioning_inputs(num_voice_embeddings: int, persona: Sequence[int], voice_cache: torch.Tensor,
                        ) -> ConditioningInputs:
    """Every conditioning frame of a request, ahead of its first step ([PP] models/lm.py:853-873, 1031-1038 and
    1063-1121): the voice replay, 6 silence frames, the persona's tokens and 6 more.

    Conditioning forces every channel and commits its own targets, so ``DelayedTokenCache`` would only ever store
    what was written: each cell after a frame holds its last write. That is computed for all frames at once (a
    cumulative max over write times) rather than frame by frame, since this runs per request on the intake path.
    The first voice frame takes two prepares (offsets 0 and 1), so frame ``f`` prepares at offset ``f + 1``; the
    voice cache replaces the tokens after the last voice frame's commit."""
    if num_voice_embeddings < 1:
        raise ValueError("conditioning needs at least one voice embedding")
    if voice_cache.shape != (1, NUM_CODEBOOKS, CACHE_SIZE) or voice_cache.dtype != torch.long:
        raise ValueError(f"voice cache must be int64 (1, {NUM_CODEBOOKS}, {CACHE_SIZE})")
    frames = num_voice_embeddings + 2 * SILENCE_FRAMES + len(persona)
    steps = frames + 1
    offsets = torch.arange(steps)
    delays = torch.tensor(DELAYS)
    initial = torch.full((NUM_CODEBOOKS,), AUDIO_INITIAL_TOKEN_ID, dtype=torch.long)
    initial[0] = TEXT_INITIAL_TOKEN_ID

    # What each prepare writes: text, agent (channels 1-8) and user (9-16). Voice frames write the dummy tokens of
    # prepare_embedding; token frames silence, sine and PAD or the persona token.
    streams = torch.full((steps, NUM_CODEBOOKS), AUDIO_INITIAL_TOKEN_ID, dtype=torch.long)
    streams[:, 0] = TEXT_PAD_TOKEN_ID
    tokens_from = num_voice_embeddings + 1
    streams[tokens_from:, 1:_USER_CODEBOOKS] = torch.tensor(SILENCE_TOKENS)
    streams[tokens_from:, _USER_CODEBOOKS:] = torch.tensor(SINE_TOKENS)
    streams[tokens_from + SILENCE_FRAMES : tokens_from + SILENCE_FRAMES + len(persona), 0] = torch.tensor(
        list(persona), dtype=torch.long)

    # Two sub-steps per prepare, in order: its writes (each channel at offset + delay, then the initial-token
    # refill at offsets up to the channel's delay), then its commit (clears the input column's mask) and, after
    # the last voice frame, the voice cache load (tokens only).
    written = torch.nn.functional.one_hot((offsets[:, None] + delays) % CACHE_SIZE, CACHE_SIZE).bool()
    values = streams[:, :, None].expand(-1, -1, CACHE_SIZE).clone()
    for offset in range(MAX_DELAY + 1):
        refilled = delays >= offset
        written[offset, refilled, offset % CACHE_SIZE] = True
        values[offset, refilled, offset % CACHE_SIZE] = initial[refilled]
    loaded = torch.zeros_like(written)
    loaded[num_voice_embeddings] = True
    load_values = torch.zeros_like(values)
    load_values[num_voice_embeddings] = voice_cache[0]
    cleared = torch.nn.functional.one_hot((offsets[:, None] - 1) % CACHE_SIZE, CACHE_SIZE).bool()
    cleared = cleared.expand(-1, NUM_CODEBOOKS, -1)  # offset 0 commits nothing, but its column is still empty

    def last_write(*events: torch.Tensor) -> torch.Tensor:
        """Index of each cell's latest write among the interleaved sub-steps, -1 before the first."""
        order = torch.arange(2 * steps).view(-1, 1, 1)
        happened = torch.stack(events, dim=1).flatten(0, 1)
        return torch.where(happened, order, -1).cummax(dim=0).values

    token_write = last_write(written, loaded)
    tokens = torch.stack((values, load_values), dim=1).flatten(0, 1).gather(0, token_write.clamp(min=0))
    tokens = torch.where(token_write >= 0, tokens, UNGENERATED_TOKEN_ID)
    mask_write = last_write(written, cleared)
    provided = (mask_write >= 0) & (mask_write % 2 == 0)  # the latest event set the mask rather than cleared it

    prepared = offsets[1:]  # frame f prepares at offset f + 1
    after_writes, after_commit = tokens[2 * prepared], 2 * prepared + 1
    input_column = ((prepared - 1) % CACHE_SIZE).view(-1, 1, 1).expand(-1, NUM_CODEBOOKS, 1)
    return ConditioningInputs(
        after_writes.gather(2, input_column),
        CacheRows(tokens[after_commit], provided[after_commit].long(), prepared + 1),
    )


def conditioning_edges(num_voice_embeddings: int, persona: Sequence[int], voice_cache: torch.Tensor,
                       ) -> dict[str, torch.Tensor]:
    """`conditioning_inputs` as the tensors ``CONDITIONING_EDGES`` name, which the LM's conditioning walk reads."""
    built = conditioning_inputs(num_voice_embeddings, persona, voice_cache)
    return dict(zip(CONDITIONING_EDGES, (built.model_input, *built.rows), strict=True))
