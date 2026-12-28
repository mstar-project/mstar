"""The token cut of a node whose decode walk verifies drafts (``TokenStop.verify_walk``).

A verify step emits a run of tokens per row: the ``accepted`` drafts its sampler kept and the token drawn after them
(`mstar.engine.state.verify`). The model hands over the whole block, ``[n, k + 1]``, under its ``TokenStop.buffer``
and as the stop check's `VERIFY_TOKENS`, with `VERIFY_ACCEPTED`. On the host, once the step has landed, the cut ends
each row's run at its first stop id (unless the request's sampler sets ``ignore_eos``) and at the request's token
budget, cuts the row's output to the run, and adds two columns: `VERIFY_STOPPED` for the stop check and
`VERIFY_EMITTED`, each run's length, for the log a dropped request is rebuilt from. The budget is in tokens, while the
decode loop counts steps, so the cut keeps each request's emitted count until its teardown.

The cut is the model's emitted output only. The arrays settle by ``accepted + 1`` in the step itself
(`mstar.engine.state.settle`), whatever the cut emits: a row the cut stops is torn down.

Acceptance is counted on the verifying sampler (`SpecCounts`, its handle's ``spec``), whichever path cuts the rows:
the cut counts its rows there, and so does a model that cuts its own (GLM-5.2's MTP). The worker's ``mstar_spec_*``
metrics read the counts there.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from mstar.model.submodule_base import BatchedModelOutput, HostRows, TokenStop

logger = logging.getLogger(__name__)

# the stop check's buffers of a verify step: the block, the drafts kept per row, and the cut's two columns, how many
# tokens each row emits and whether it stops
VERIFY_TOKENS = "verify_tokens"
VERIFY_ACCEPTED = "verify_accepted"
VERIFY_EMITTED = "verify_emitted"
VERIFY_STOPPED = "verify_stopped"

# seconds between acceptance log lines
_LOG_EVERY_S = 60.0
# drafts seen before a node that keeps under 2% of them is warned about
_LOW_ACCEPTANCE_AFTER = 4096


class SpecCounts:
    """A verifying sampler's acceptance counters: the drafts its verify rows held, the ones they kept, the rows, and
    rows by drafts kept (0..k), each counted before any cut. ``node`` names the sampler's nodes in the log lines."""

    def __init__(self, node: str, k: int):
        if k < 1:
            raise ValueError(f"{node}: a sampler that verifies {k} drafts counts no acceptance")
        self.node = node
        self.k = k
        self.drafted = 0
        self.accepted = 0
        self.verify_rows = 0
        self.accepted_hist = np.zeros(k + 1, dtype=np.int64)
        self._warned_low = False
        # the log window opens at the first verify step, not at load
        self._logged_at: float | None = None
        self._window = (0, 0, 0, self.accepted_hist.copy())

    def count(self, accepted: np.ndarray) -> None:
        """Count a verify step's rows, ``accepted`` the drafts each kept."""
        accepted = np.asarray(accepted, dtype=np.int64)
        k, now = self.k, time.monotonic()
        if self._logged_at is None:
            self._logged_at = now
        self.verify_rows += accepted.size
        self.drafted += accepted.size * k
        self.accepted += int(accepted.sum())
        self.accepted_hist += np.bincount(accepted, minlength=k + 1)[: k + 1]
        if now - self._logged_at >= _LOG_EVERY_S:
            rows0, drafted0, accepted0, hist0 = self._window
            rows, drafted, kept = self.verify_rows - rows0, self.drafted - drafted0, self.accepted - accepted0
            logger.info(
                "speculative decoding on %s, the last %.0f s: %.2f tokens a verify row over %d rows, %.1f%% of "
                "drafts accepted, rows by drafts accepted %s", self.node, now - self._logged_at,
                (kept + rows) / max(rows, 1), rows, 100 * kept / max(drafted, 1), (self.accepted_hist - hist0).tolist(),
            )
            self._logged_at = now
            self._window = (self.verify_rows, self.drafted, self.accepted, self.accepted_hist.copy())
        if not self._warned_low and self.drafted >= _LOW_ACCEPTANCE_AFTER and self.accepted < 0.02 * self.drafted:
            self._warned_low = True
            logger.warning(
                "speculative decoding on %s accepts %.1f%% of %d drafts: a mismatched drafter gives correct output "
                "and no speedup", self.node, 100 * self.accepted / self.drafted, self.drafted,
            )

    def accepted_per_position(self) -> np.ndarray:
        """``[k]``: the rows whose draft at each position was accepted (with every draft before it), ``accepted_hist``
        summed from that position's count up. Its sum is ``accepted``."""
        return np.cumsum(self.accepted_hist[::-1])[::-1][1:]

    def acceptance_length(self) -> float:
        """The mean tokens a verify row emits before any cut, ``accepted + 1``."""
        return (self.accepted + self.verify_rows) / self.verify_rows if self.verify_rows else 0.0


class VerifyCut:
    """One node's token cut, its correction-holding verify runs, and whether its verify walk plans ahead. ``spec``: its
    sampler's acceptance counts, whose ``k`` is the drafts of a verify row."""

    def __init__(
        self, node: str, stop: TokenStop, spec: SpecCounts, *, runs: tuple[object, ...] = (), ahead: bool = False,
    ):
        if stop.verify_walk is None:
            raise ValueError(f"{node}: its TokenStop names no verify_walk")
        self.node = node
        self.walk = stop.verify_walk
        self.k = spec.k
        self.spec = spec
        self.runs = tuple(runs)
        self.ahead = ahead
        self._buffer = stop.buffer
        self._sampler = stop.sampler
        self._stop_ids = np.array(sorted(stop.stop_ids), dtype=np.int64)
        # the reply's first token comes from a prompt walk and counts toward the budget
        self._prompt_tokens = 1 if stop.prefill_walks else 0
        # rid -> tokens its verify steps emitted so far
        self._emitted: dict[int, int] = {}

    def cut_step(
        self, outputs: BatchedModelOutput, host_rows: HostRows | None,
        request_infos: Mapping[int, object],
    ) -> None:
        """Cut a verify step's outputs, once its stop-check rows are on the host and before anything reads them."""
        if host_rows is None or VERIFY_TOKENS not in host_rows.buffers:
            raise RuntimeError(f"{self.node}: a verify step's {VERIFY_TOKENS} never reached the host")
        if self._buffer in host_rows.buffers:
            # its host copy would hold each row's whole block, past stops and the budget
            raise RuntimeError(f"{self.node}: a verify step stages {self._buffer!r} for the stop check; stage "
                               f"{VERIFY_TOKENS} and {VERIFY_ACCEPTED} only")
        counts = self.cut(host_rows, request_infos)
        per_rid = outputs.per_rid_outputs
        for rid, count in zip(host_rows.request_ids, counts.tolist(), strict=False):
            tensors = per_rid.get(rid, {}).get(self._buffer)
            for i, tensor in enumerate(tensors or ()):
                tensors[i] = tensor[..., :count]
        # the row views no longer describe the stored rows
        outputs.row_views = None

    def cut(self, host_rows: HostRows, request_infos: Mapping[int, object]) -> np.ndarray:
        """Each row's run: ``accepted + 1`` tokens, cut at its first stop id and at the budget its request has left.
        Returns the counts, and adds them to ``host_rows`` as `VERIFY_EMITTED`, beside `VERIFY_STOPPED`. A row whose
        request left the step (no info) keeps its whole run and counts toward nothing."""
        request_ids = host_rows.request_ids
        n = len(request_ids)
        tokens = host_rows.buffers[VERIFY_TOKENS].reshape(-1, self.k + 1)[:n].numpy()
        accepted = host_rows.buffers[VERIFY_ACCEPTED].reshape(-1)[:n].numpy().astype(np.int64)
        counts = accepted + 1
        budget = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        ignore = np.zeros(n, dtype=bool)
        live = [i for i, rid in enumerate(request_ids) if rid in request_infos]
        emitted = self._emitted
        for i in live:
            info = request_infos[request_ids[i]]
            budget[i] = info.max_tokens - self._prompt_tokens - emitted.get(request_ids[i], 0)
            ignore[i] = info.resource_configs[self._sampler].ignore_eos
        # a live row has a token left: a one-token reply ends at its prompt step (`TokenStop`), and the cut stops a
        # row whose budget it spends; the floor keeps a row from emitting nothing should that ever break
        np.minimum(counts, np.maximum(budget, 1), out=counts)
        stopped = counts >= budget
        if self._stop_ids.size:
            within = np.arange(self.k + 1)[None, :] < counts[:, None]
            hit = np.isin(tokens, self._stop_ids) & within & ~ignore[:, None]
            rows = hit.any(axis=1)
            if rows.any():
                counts[rows] = hit[rows].argmax(axis=1) + 1
                stopped |= rows
        for i in live:
            rid = request_ids[i]
            emitted[rid] = emitted.get(rid, 0) + int(counts[i])
        host_rows.buffers[VERIFY_EMITTED] = torch.from_numpy(counts)
        host_rows.buffers[VERIFY_STOPPED] = torch.from_numpy(stopped)
        self.spec.count(accepted[live] if len(live) < n else accepted)
        return counts

    def remove_request(self, rid: int) -> None:
        self._emitted.pop(rid, None)
