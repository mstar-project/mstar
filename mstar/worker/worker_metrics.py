"""The engine worker's metrics, built only while metrics are on.

Steps are recorded on the main thread as they finish (two histogram bumps, no
per-request work), and the tensor manager records each edge it reads
(``EdgeTransfers``). Everything else is sampled at most once per status
interval, when the worker sends the conductor one ``WorkerStatus`` with
cumulative snapshots; the conductor forwards them to the API server.

The gauges are live from worker start. The histograms and counters, and the
transfers, start at ``start_counting()``, which the API server triggers after
its warmup requests, as it does for its own families.

Engine families cover only the nodes this rank leads (``components``): the
other ranks of a lockstep instance run the same steps over the same page
counts. Transfers are every rank's own reads (each reads its slice).
Recording never changes what any rank runs.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import astuple, dataclass
from typing import TYPE_CHECKING

from mstar.observability import catalog
from mstar.observability.recorders import (
    Counter,
    EdgeTransfers,
    Gauge,
    Histogram,
    MetricSnapshot,
)
from mstar.utils.ipc_format import WorkerStatus

if TYPE_CHECKING:
    from mstar.engine.engine import Engine
    from mstar.engine.verify_cut import SpecCounts
    from mstar.model.submodule_base import NodeInputs
    from mstar.worker.micro_scheduler import MicroScheduler
    from mstar.worker.rebuild import Rebuilds

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PreemptionCounts:
    """A node's preemptions since its worker started."""
    # `rebuild_tokens`: tokens the rebuild rows prefilled.
    # `returns_preempted`: requests preempted again before they sampled a token since they were last preempted.
    # `take_backs`: victims moved so a guaranteed request takes back pages it lent.
    # `take_back_waits`: waits by guaranteed requests to take back pages they lent, since no request holding them
    #   could move.
    victims: int = 0
    drops: int = 0
    rebuild_tokens: int = 0
    preempted_again: int = 0
    returns_preempted: int = 0
    take_backs: int = 0
    take_back_waits: int = 0


class WorkerMetrics:
    def __init__(
        self,
        worker_id: str,
        interval_s: float,
        components: frozenset[str],
        engine: Engine,
        scheduler: MicroScheduler,
        rebuilds: Rebuilds,
        send: Callable[[WorkerStatus], None],
        *,
        enable_transfers: Callable[[], EdgeTransfers],
        preemptions: Mapping[str, PreemptionCounts],
    ):
        self.worker_id = worker_id
        self.components = components
        self._interval_s = interval_s
        self._next_report = 0.0
        self._report_failed = False
        self._scheduler = scheduler
        self._send = send
        self._enable_transfers = enable_transfers
        # empty until start_counting() swaps in the tensor manager's
        self._transfers = EdgeTransfers("")
        # steps whose time starts from then on are counted
        self._counting_since = math.inf
        # node -> the prefix cache's (looked up, skipped) tokens (`Engine.prefix_tokens`), and their values at
        # start_counting(); None before
        self._prefix_tokens = engine.prefix_tokens
        self._prefix_base: dict[str, tuple[int, int]] | None = None
        # `_preemptions`: the worker's counts per node.
        # `_preemption_base`, `_rebuild_base`: those counts, and each prefix cache's rebuild_pages, at start_counting().
        self._preemptions = preemptions
        self._preemption_base: dict[str, tuple] = {}
        self._rebuild_base: list[dict[str, int]] = []
        # (resource key, its reported nodes, cache); a cache only follower
        # nodes use is left to their lead rank
        self._kv = [
            (kv.key, sorted(kv.nodes & components), kv.cache)
            for kv in engine.paged_kv_caches() if kv.nodes & components
        ]
        # one kept-id pool serves every node here with a rebuild policy, and shows under each of them
        self._host_pool = rebuilds.pool
        self._host_nodes = sorted(rebuilds.nodes & components)
        # when the worker's last step finished postprocessing
        self._last_done = 0.0
        self._step_seconds = Histogram(catalog.STEP_SECONDS)
        self._batch_size = Histogram(catalog.BATCH_SIZE)
        self._kv_used = Gauge(catalog.KV_PAGES_USED)
        self._kv_total = Gauge(catalog.KV_PAGES_TOTAL)
        self._kv_cached = Gauge(catalog.KV_PAGES_CACHED)
        self._kv_lent = Gauge(catalog.KV_PAGES_LENT)
        self._prefix_query = Counter(catalog.PREFIX_CACHE_QUERY_TOKENS)
        self._prefix_hit = Counter(catalog.PREFIX_CACHE_HIT_TOKENS)
        self._pending = Gauge(catalog.COMPONENT_PENDING_STEPS)
        self._preemption_counters = [Counter(family) for family in (
            catalog.KV_PREEMPTIONS, catalog.KV_DROPS, catalog.KV_REBUILD_TOKENS, catalog.KV_PREEMPTED_AGAIN,
            catalog.KV_RETURNS_PREEMPTED, catalog.KV_TAKE_BACKS, catalog.KV_TAKE_BACK_WAITS,
        )]
        self._rebuild_pages = Counter(catalog.KV_REBUILD_CACHED_PAGES)
        self._host_used = Gauge(catalog.REBUILD_HOST_BYTES_USED)
        self._host_total = Gauge(catalog.REBUILD_HOST_BYTES_TOTAL)
        # speculative decoding: the acceptance counts of the verifying nodes this rank leads, and their values at
        # start_counting()
        self._specs = {node: spec for node, spec in engine.spec_counts().items() if node in components}
        self._spec_base: dict[str, tuple[int, int, int]] = {}
        self._spec_counters = [
            Counter(family) for family in (catalog.SPEC_DRAFT_TOKENS, catalog.SPEC_ACCEPTED_TOKENS,
                                           catalog.SPEC_VERIFY_ROWS)
        ]
        self._spec_position_base: dict[str, list[int]] = {}
        self._spec_per_position = Counter(catalog.SPEC_ACCEPTED_PER_POSITION)

    def start_counting(self) -> None:
        """Count the steps whose time starts from now on (see ``step_done``),
        the prefix-cache lookups after this, and the tensors this rank reads
        from now on."""
        self._counting_since = time.perf_counter()
        self._prefix_base = dict(self._prefix_tokens())
        self._preemption_base = {node: astuple(counts) for node, counts in self._preemptions.items()}
        self._rebuild_base = [dict(cache.prefix_cache.rebuild_pages) for _, _, cache in self._kv]
        self._spec_base = {node: _spec_values(spec) for node, spec in self._specs.items()}
        self._spec_position_base = {node: spec.accepted_per_position().tolist() for node, spec in self._specs.items()}
        self._transfers = self._enable_transfers()

    def step_done(
        self, node: str, graph_walk: str, inputs: list[NodeInputs] | None,
        submitted_at: float,
    ) -> None:
        """A step finished postprocessing. Its time counts from
        ``submitted_at`` (the hand-off to the GPU thread) or from the end of
        the worker's previous step if that was later, so pipelined steps are
        not counted twice."""
        now = time.perf_counter()
        start = submitted_at if submitted_at > self._last_done else self._last_done
        self._last_done = now
        # A step whose rows were all declined or served from the prefix cache
        # ran no forward.
        if inputs and node in self.components and start >= self._counting_since:
            labels = (node, graph_walk)
            self._step_seconds.observe(labels, now - start)
            self._batch_size.observe(labels, len(inputs))

    def maybe_report(self) -> None:
        """Send the conductor a ``WorkerStatus`` once per status interval."""
        now = time.perf_counter()
        if now < self._next_report:
            return
        self._next_report = now + self._interval_s
        try:
            self._send(WorkerStatus(worker_id=self.worker_id, metrics=self.snapshot()))
        except Exception:
            # The run loop's error handler would fail the steps in flight; a
            # missed report only leaves the exported values one interval older.
            if not self._report_failed:
                self._report_failed = True
                logger.exception("Worker %s: could not send its metrics", self.worker_id)

    def snapshot(self) -> list[MetricSnapshot]:
        """Every worker family in ``catalog.WORKER_FAMILIES`` order."""
        for key, nodes, cache in self._kv:
            counts = cache.page_counts()
            for node in nodes:
                labels = (node, key)
                self._kv_used.set(labels, counts.used)
                self._kv_total.set(labels, counts.total)
                self._kv_cached.set(labels, counts.cached)
                self._kv_lent.set(labels, counts.lent)
        if self._prefix_base is not None:
            # list() first: the GPU thread adds a node's first lookup while this runs
            for node, (queried, hit) in list(self._prefix_tokens().items()):
                if node in self.components:
                    q0, h0 = self._prefix_base.get(node, (0, 0))
                    # the runner keeps cumulative totals, so these are set, not added
                    self._prefix_query.set((node,), queried - q0)
                    self._prefix_hit.set((node,), hit - h0)
            for node, counts in self._preemptions.items():
                if node in self.components:
                    base = self._preemption_base.get(node, (0,) * len(self._preemption_counters))
                    for counter, now, then in zip(self._preemption_counters, astuple(counts), base, strict=True):
                        counter.set((node,), now - then)
            for (_, _, cache), base in zip(self._kv, self._rebuild_base, strict=True):
                for node, pages in list(cache.prefix_cache.rebuild_pages.items()):
                    if node in self.components:
                        self._rebuild_pages.set((node,), pages - base.get(node, 0))
            for node, spec in self._specs.items():
                # cumulative on the sampler, so set, not added
                for counter, now, then in zip(self._spec_counters, _spec_values(spec), self._spec_base[node],
                                              strict=True):
                    counter.set((node,), now - then)
                for position, (now, then) in enumerate(zip(spec.accepted_per_position().tolist(),
                                                           self._spec_position_base[node], strict=True)):
                    self._spec_per_position.set((node, str(position)), now - then)
        # a rank leading no node reports only its transfers
        pending = self._scheduler.pending_rows() if self.components else {}
        for node in self.components:
            self._pending.set((node,), pending.get(node, 0))
        if self._host_nodes:
            used, total = self._host_pool.nbytes_used(), self._host_pool.nbytes
            for node in self._host_nodes:
                self._host_used.set((node,), used)
                self._host_total.set((node,), total)
        return [
            self._kv_used.snapshot(), self._kv_total.snapshot(), self._kv_cached.snapshot(), self._kv_lent.snapshot(),
            self._step_seconds.snapshot(), self._batch_size.snapshot(),
            self._prefix_query.snapshot(), self._prefix_hit.snapshot(),
            *(counter.snapshot() for counter in self._preemption_counters), self._rebuild_pages.snapshot(),
            self._pending.snapshot(), self._host_used.snapshot(), self._host_total.snapshot(),
            *(counter.snapshot() for counter in self._spec_counters), self._spec_per_position.snapshot(),
            *self._transfers.snapshot(),
        ]


def _spec_values(spec: SpecCounts) -> tuple[int, int, int]:
    """A verifying sampler's cumulative drafts, accepted drafts and verify rows, in the order of ``_spec_counters``."""
    return spec.drafted, spec.accepted, spec.verify_rows
