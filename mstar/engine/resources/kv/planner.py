"""Builds a step's plan over a paged KV cache: for each plan label, the pages of each row's stream."""

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from mstar.engine.resources.kv.arena import PageArena, PlanColumns, columns_from_raw, plan_columns
from mstar.engine.resources.kv.config import KVGroup, KVStep
from mstar.engine.resources.kv.plan import (
    SINK_PAGE,
    HostLens,
    KVPlanOutput,
    KVPlanOutputs,
    PagedIndptrs,
    PinnedIndexRing,
    SequenceView,
    build_paged_indptrs,
    group_by_plan_label,
    segment_on_sink,
)
from mstar.engine.resources.step import Segment, StepContext
from mstar.utils.knobs import kv_pinned_indptrs

if TYPE_CHECKING:
    from mstar.engine.resources.kv.manager import CacheStream


class _ReadonlyPlan(NamedTuple):
    key: tuple
    epoch: int
    outputs: KVPlanOutputs


class KVPlanner:
    """Builds a step's plan from the pool's streams, which it only reads."""

    def __init__(
        self, streams: "Mapping[str, Mapping[str, CacheStream]]", groups: Sequence[KVGroup], arena: PageArena,
        lock: threading.RLock,
    ):
        self._streams = streams
        self._groups = groups
        self._lock = lock
        # page-locked memory for FlashInfer's index arrays
        self._ring = PinnedIndexRing() if kv_pinned_indptrs() and torch.cuda.is_available() else None
        self._arena = arena
        # a run of SINK_PAGE, which plans point their sink rows at
        self._sink_pages = arena.new_stream()
        # The last read-only plan built on each replay slot, since each slot pads with rows of its own. A step that
        # writes nothing (a decoder attending an encoder context, say) plans the same as the last one on its slot with
        # the same segments and bucket, until a stream it reads changes. `_readonly_epoch` moves when one may have,
        # and `_readonly_rows` holds the requests these plans read.
        self._readonly_plans: dict[int | None, _ReadonlyPlan] = {}
        self._readonly_epoch = 0
        self._readonly_rows: frozenset[str] = frozenset()

    def reopen(self, arena: PageArena) -> None:
        """Plan over ``arena`` from now on, with a sink run as long as before."""
        run = len(self._sink_pages)
        self._arena, self._sink_pages = arena, arena.new_stream()
        self.extend_sink(run)

    def extend_sink(self, need: int) -> None:
        # every change to the arena is made under the lock
        with self._lock:
            sink_pages = self._sink_pages
            if len(sink_pages) < need:
                sink_pages.extend([SINK_PAGE] * (need - len(sink_pages)))

    def plan(
        self, step: KVStep, ctx: StepContext, pending: dict[tuple[str, str], tuple[int, int]],
    ) -> KVPlanOutputs:
        """The step's output per plan label, in every group. ``pending`` is each stream's length and generation after
        a fork that hasn't run yet."""
        readonly = self._is_readonly(step, ctx)
        if readonly:
            lease = ctx.slot_lease
            slot, bucket = (None, None) if lease is None else (lease.slot, lease.bucket)
            # an eager write is never staged on the slot, so its plan is kept apart
            key = tuple(step.segments), bucket, step.eager_write
            cached = self._readonly_plans.get(slot)
            if cached is not None and (cached.key, cached.epoch) == (key, self._readonly_epoch):
                return cached.outputs
            # Read before any stream. The main thread can remove a request while a pre-plan builds on the plan thread.
            # That moves the epoch, so the plan isn't reused.
            epoch = self._readonly_epoch
            self._readonly_rows = self._readonly_rows | frozenset(
                seg.request_id for seg in step.segments if not ctx.is_padding_row(seg.request_id)
            )
        # the ring reuses its memory two plans later, and a read-only plan is kept for longer
        ring = None if readonly else self._ring
        if ring is not None:
            ring.begin_plan()
        by_label = group_by_plan_label(step.segments, step.combined_labels)
        by_group = [
            {
                plan_label: self._plan_label(segments, pending, ctx, step.sink, ring, g)
                for plan_label, segments in by_label.items()
            }
            for g in range(len(self._groups))
        ]
        outputs = KVPlanOutputs(
            by_group[0],
            pre_forks=step.pre_forks,
            post_forks=step.post_forks,
            fork_rids=step.fork_rids,
            later_groups=tuple(by_group[1:]),
        )
        if readonly:
            self._readonly_plans[slot] = _ReadonlyPlan(key, epoch, outputs)
        return outputs

    @staticmethod
    def _is_readonly(step: KVStep, ctx: StepContext) -> bool:
        # labels on the sink change a plan, and the key in `plan` doesn't hold them
        return (
            not ctx.capture and bool(step.segments)
            and not step.pre_forks and not step.post_forks and not step.sink
            and all(seg.span == 0 for seg in step.segments)
        )

    def forget(self, rid: str | None = None) -> None:
        """Drop the read-only plans, or with ``rid``, only if one of them reads that request."""
        if rid is not None and rid not in self._readonly_rows:
            return
        # The plan thread may be building one now. It stores that plan with the epoch it read before this, which never
        # matches again. The rows are cleared before the epoch moves, since a build that reads the new one adds its own.
        self._readonly_rows = frozenset()
        self._readonly_epoch += 1
        self._readonly_plans = {}

    def note_writes(self, segments: Sequence[Segment]) -> None:
        """Drop the read-only plans if one of them reads a request these segments wrote to."""
        rows = self._readonly_rows
        if rows and any(seg.span and seg.request_id in rows for seg in segments):
            self.forget()

    def _views(
        self, segments: list[Segment], pending: dict[tuple[str, str], tuple[int, int]], ctx: StepContext,
        sink: frozenset[tuple[str, str]], group: int = 0,
    ) -> list[SequenceView]:
        """One view per segment, of its stream's pages in group ``group``."""
        views = []
        page_size = self._groups[group].page_size
        for s in segments:
            if segment_on_sink(ctx, sink, s):
                # a padding row reads and writes SINK_PAGE, and the engine discards its output
                views.append(SequenceView(
                    request_id=s.request_id, label=s.label,
                    # one entry for each page of span, or the row would write past its own pages
                    page_idxs=[SINK_PAGE] * -(-s.span // page_size),
                    length=s.span, to_compute=s.span,
                ))
                continue
            stream = self._streams[s.request_id][s.label].group(group)
            stored_len, generation = pending.get(
                (s.request_id, s.label), (stream.stored_len, stream.generation)
            )
            # A stream can hold more pages than its tokens need, after a refused admit or a reset that kept its pages.
            # Cut to the length, or the view takes the spare pages for context.
            length = s.span + stored_len
            num_pages = -(-length // page_size)
            views.append(SequenceView(
                request_id=s.request_id,
                label=s.label, page_idxs=stream.page_indices[:num_pages],
                length=length,
                to_compute=s.span,
                generation=generation,
            ))
        return views

    def _plan_label(
        self, segments: list[Segment], pending: dict, ctx: StepContext,
        sink: frozenset[tuple[str, str]], ring: PinnedIndexRing | None, group: int = 0,
    ) -> KVPlanOutput:
        """One plan label's output in group ``group``. Its arrays are built in one call from the rows' columns, and its
        views only if a consumer asks for them.

        A step with pending forks plans from `_views`, since its streams don't hold the forked lengths yet."""
        page_size = self._groups[group].page_size
        if pending:
            views = self._views(segments, pending, ctx, sink, group)
            return KVPlanOutput(cpu_indptrs=build_paged_indptrs(views, page_size, ring=ring), views=views)
        if not ctx.capture and group == 0 and ctx.repeats == 1:
            return self._plan_label_rows(segments, ctx, sink, ring, page_size)
        streams = self._streams
        capture = ctx.capture
        is_pad = ctx.is_padding_row
        sids, lens, spans, gens = [], [], [], []
        sink_rows = []
        decode = bool(segments)
        for i, s in enumerate(segments):
            span = s.span
            spans.append(span)
            if span != 1:
                decode = False
            if capture or is_pad(s.request_id) or (sink and (s.request_id, s.label) in sink):
                # `segment_on_sink`, written out since this runs for every row
                sink_rows.append(i)
                sids.append(0)
                lens.append(span)
                gens.append(0)
                continue
            stream = streams[s.request_id][s.label].group(group)
            sids.append(stream.page_indices.sid)
            # a step that repeats plans its last replay: every page it reaches
            lens.append(span * ctx.repeats + stream.stored_len)
            gens.append(stream.generation)
        if sink_rows:
            sink_pages = self._sink_pages
            need = -(-max(spans[i] for i in sink_rows) // page_size)
            if len(sink_pages) < need:
                self.extend_sink(need)
            # a row reads no more pages than its length needs
            for i in sink_rows:
                sids[i] = sink_pages.sid
        cols = plan_columns(self._arena, sids, lens, spans, page_size)
        return _plan_output(segments, cols, decode, ring, lambda: (lens, gens))

    def _plan_label_rows(
        self, segments: list[Segment], ctx: StepContext, sink: frozenset[tuple[str, str]],
        ring: PinnedIndexRing | None, page_size: int,
    ) -> KVPlanOutput:
        """`_plan_label` in the first group for a step that neither captures nor repeats. Every row is read off its
        stream in one call (`PageArena.plan_rows`)."""
        sink_pages = self._sink_pages
        args = (self._streams, segments, ctx.real_rows(), sink or None, sink_pages.sid, page_size)
        raw, total, all_have, lens_gens, max_sink, decode = self._arena.plan_rows(*args)
        if max_sink and len(sink_pages) * page_size < max_sink:
            self.extend_sink(-(-max_sink // page_size))
            raw, total, all_have, lens_gens, max_sink, decode = self._arena.plan_rows(*args)
        n = len(segments)

        def read() -> tuple[list[int], list[int]]:
            both = np.frombuffer(lens_gens, np.int64).tolist()
            return both[:n], both[n:]

        return _plan_output(segments, columns_from_raw((raw, total, all_have), n), decode, ring, read)


def _plan_output(
    segments: list[Segment], cols: PlanColumns, decode: bool, ring: PinnedIndexRing | None,
    lens_gens: Callable[[], tuple[list[int], list[int]]],
) -> KVPlanOutput:
    """A label's plan from its columns. ``lens_gens`` gives each row's length and generation, for its views."""
    indices, kv_indptr = cols.indices, cols.kv_indptr
    make = ring.take if ring is not None else torch.from_numpy
    # A decode row writes its token into its last page (`addressing._locate`), so every row needs a page.
    write_at = decode and cols.all_have_pages

    def build_views():
        bounds = kv_indptr.tolist()
        lens, gens = lens_gens()
        return [
            SequenceView(
                s.request_id, s.label, indices[bounds[i]:bounds[i + 1]].tolist(),
                lens[i], s.span, 0, gens[i],
            )
            for i, s in enumerate(segments)
        ]

    return KVPlanOutput(
        cpu_indptrs=PagedIndptrs(
            qo_indptr=make(cols.qo_indptr),
            paged_kv_indptr=make(kv_indptr),
            paged_kv_indices=make(indices),
            paged_kv_last_page_len=make(cols.last_page_len),
            kv_lens=torch.from_numpy(cols.kv_lens).as_subclass(HostLens),
        ),
        decode_pages=cols.decode_pages if write_at else None,
        decode_offsets=cols.decode_offsets if write_at else None,
        decode=decode,
        rows=segments,
        view_builder=build_views,
        columns=cols,
    )
