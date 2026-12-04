"""Which verify results each request still has to apply, and when.

A verify step's commit counts all ``k + 1`` tokens of every row (the reserved
length), before its result is known; the graph keeps ``accepted + 1`` on the
device. Postprocess records the result, and the runner applies it at the head
of a later admit (`StepRunner._take_back`), lowering each resource by
``counted - (accepted + 1)``, exactly once.

Results are applied only at admit, and only for the rows of the step being
admitted, because those are the lengths that step reads. A row that isn't
running keeps its results until it next runs or is torn down.

Steps are numbered by the node's commits, which every rank of a lockstep
instance runs in the same order, so the ranks apply the same results at the
same step without a collective. The worker arms step S + 2 only after step
S's postprocess, so in asynchronous mode a row's result is due two steps on.
In synchronous mode the step's rows were post-processed before it was built,
so their last result is due as well.

An offloaded row gives up its resident slot, and nothing on the device holds
its length any more. So everything it holds is due at its first admit back
(`mark_offloaded`), even when that admit is the node's very next commit. Rank 0
offloads only a row whose steps are all recorded, and every rank marks it from
the same journaled offload.
"""
from __future__ import annotations

import threading
from collections.abc import Collection, Iterable, Mapping, Sequence

import numpy as np


class _Entry:
    """One committed verify step. ``rows`` maps each of its live rows to the
    span every corrected resource counted for it (0 where one didn't, so
    nothing is taken back), and, once postprocess has recorded the step
    (``recorded``), to the tokens it gives back: ``span - (accepted + 1)``.
    Dropping a row deletes its key, and the entry goes when ``rows`` is empty."""

    __slots__ = ("seq", "labels", "rows", "recorded")

    def __init__(self, seq: int, labels: dict[str, str], rows: dict[int, int]):
        self.seq = seq
        # resource key -> the label of the stream it committed
        self.labels = labels
        self.rows = rows
        self.recorded = False


class TakeBack:
    """One resource's share of a take-back pass, columnar."""

    __slots__ = ("rids", "counts", "label")

    def __init__(self, label: str):
        self.label = label
        self.rids: list[int] = []
        self.counts: list[int] = []


class VerifyLedger:
    """One verifying node's committed verify steps whose results are not yet
    applied. Written from the GPU thread (commit), the main thread (record,
    removal, offload) and the plan or GPU thread (the take-back pass), each
    under the lock.

    `pending` and `unrecorded` read without it: the resident planner calls
    them per row per step (`ResidentPlanner.pending`, `.unrecorded`), where a
    lock would cost per row. Each is
    one membership test of a dict or set keyed by an int handle, which runs
    atomically under the GIL, and the writers change those containers only
    by inserting, overwriting or deleting one key at a time under the lock, so
    a reader sees a key either present or absent. (A ``_steps_of`` value is a
    set the writers change in place, which a membership test of the dict
    doesn't read.) Two reads that must agree with each other take the lock
    (`pending_not_returning`). `next_step` reads one int.

    Handle-keyed: a removed request's entries and offload mark go with it
    (`remove_request`), so a recycled handle never inherits one."""

    def __init__(self, node: str, synchronous: bool):
        self.node = node
        self.synchronous = synchronous
        self._lock = threading.Lock()
        # steps of the node committed so far; the step being admitted is the next
        self._commits = 0
        self._entries: dict[int, _Entry] = {}
        # rid -> the steps holding it, and how many of them postprocess has not recorded
        self._steps_of: dict[int, set[int]] = {}
        self._unrecorded: dict[int, int] = {}
        # rows offloaded since their last admit: everything they hold is due at the next
        self._returning: set[int] = set()

    @property
    def next_step(self) -> int:
        """The number of the node's next step to commit."""
        return self._commits + 1

    def pending(self, rid: int) -> bool:
        """``rid`` has a committed verify step whose result is not applied:
        its reserved length runs ahead of its verified one, and on a resident
        row the device holds its true length."""
        return rid in self._steps_of

    def returning(self, rid: int) -> bool:
        """``rid`` was offloaded since its last admit, so everything it holds
        is due at its next (`mark_offloaded`). For tests: production reads it
        with `pending`, under the lock (`pending_not_returning`)."""
        return rid in self._returning

    def unrecorded(self, rid: int) -> bool:
        """``rid`` has a committed verify step whose result postprocess has not
        recorded yet: only the device knows how much of it was kept. Also a
        diagnostic for preemption's checks (`Preemption._check_verify_victims`);
        what fails closed is `take_due`, which raises on such a result at the
        row's first admit back, on every rank."""
        return rid in self._unrecorded

    def pending_not_returning(self, rids: Iterable[int]) -> list[int]:
        """Of ``rids``, those holding a result not applied and not marked by an
        offload since their last admit: both read under the lock, so a writer
        between the two reads can't make them disagree."""
        with self._lock:
            return [rid for rid in rids if rid in self._steps_of and rid not in self._returning]

    def unrecorded_rows(self) -> list[int]:
        """Every row with a committed verify step postprocess has not recorded."""
        with self._lock:
            return sorted(self._unrecorded)

    def count_commit(self) -> int:
        """A step of the node committed that records no rows: a step of another
        walk, or a verify step on a node none of whose resources takes back
        (`NodeDraft.committed`). Returns its number."""
        with self._lock:
            self._commits += 1
            return self._commits

    def committed(self, rids: Sequence[int], labels: Mapping[str, str], counted: Sequence[int]) -> int:
        """A verify step of the node committed: its real ``rids`` (one or more),
        per resource key with a take-back its stream's label, and the span they
        counted per row. Returns the step's number."""
        with self._lock:
            self._commits += 1
            seq = self._commits
            self._entries[seq] = _Entry(seq, dict(labels), dict(zip(rids, counted, strict=True)))
            steps_of, unrecorded = self._steps_of, self._unrecorded
            for rid in rids:
                steps_of.setdefault(rid, set()).add(seq)
                unrecorded[rid] = unrecorded.get(rid, 0) + 1
            return seq

    def record(self, seq: int, request_ids: Sequence[int], accepted: np.ndarray) -> None:
        """Postprocess of step ``seq``: the drafts each row accepted, rank 0's,
        in the order the forward ran ``request_ids`` (a padded copy may run
        longer). Rows removed since the commit are dropped."""
        with self._lock:
            entry = self._entries.get(seq)
            if entry is None:
                return  # every row of the step was removed, or the step voided
            if entry.recorded:
                raise RuntimeError(f"verify step {seq} on {self.node} recorded twice")
            of = dict(zip(request_ids, accepted[: len(request_ids)].tolist(), strict=True))
            rows = entry.rows
            missing = [rid for rid in rows if rid not in of]
            if missing:
                raise RuntimeError(f"verify step {seq} on {self.node}: no result for rows {missing}")
            for rid, span in rows.items():
                # a row commit didn't count (KV's, offloaded mid-step) gives back nothing; one that kept
                # more than it counted is refused when it comes due (`_take`)
                rows[rid] = span - (of[rid] + 1) if span else 0
                self._decrement(self._unrecorded, rid)
            entry.recorded = True

    def take_due(self, step: int, step_rids: Collection[int]) -> dict[str, TakeBack]:
        """Pop the results of ``step_rids`` due at the admit of ``step``, as each
        resource's columns, rows that give back nothing left out. A row back
        from an offload (`mark_offloaded`) has everything it holds due. Raises
        when one of theirs is due but was never recorded, which would mean
        postprocess no longer precedes that admit, or a row was offloaded
        before its last step was recorded."""
        with self._lock:
            steps_of, returning = self._steps_of, self._returning
            through = step - 1 if self.synchronous else step - 2
            due: dict[int, set[int]] = {}
            for rid in step_rids:
                held = steps_of.get(rid)
                back = rid in returning
                if back:
                    returning.discard(rid)
                for seq in held or ():
                    if back or seq <= through:
                        due.setdefault(seq, set()).add(rid)
            out: dict[str, TakeBack] = {}
            for seq in sorted(due):
                entry = self._entries[seq]
                if not entry.recorded:
                    raise RuntimeError(
                        f"verify step {seq} on {self.node} is due at step {step}, but its result was never recorded"
                    )
                # in the entry's row order, the same on every rank
                rids = [rid for rid in entry.rows if rid in due[seq]]
                self._take(entry, rids, out)
                for rid in rids:
                    self._drop_row(entry, rid)
            return out

    def mark_offloaded(self, rid: int) -> None:
        """``rid`` was offloaded and gave up its resident slot: everything it
        holds is due at its first admit back (`take_due`). Rank 0 marks it at
        its offload and each follower at its replay of the journaled move, so
        every rank applies its results at the same step. Only the offloading
        node's ledger is marked, though the engine may also release the row's
        slot on another node's planner that shares a resource: a verifying node
        that shares one never runs asynchronous (`agreed_mode`), and the
        synchronous rule makes all its held results due anyway."""
        with self._lock:
            self._returning.add(rid)

    def void(self, seq: int) -> None:
        """Step ``seq`` committed and will never be recorded (it failed between
        commit and postprocess): its rows are torn down, so it is dropped and
        nothing is taken back for it."""
        with self._lock:
            entry = self._entries.get(seq)
            if entry is None or entry.recorded:
                return
            for rid in list(entry.rows):
                self._drop_row(entry, rid)

    def remove_request(self, rid: int) -> None:
        """``rid`` is gone: its unapplied results go with its pages."""
        with self._lock:
            self._returning.discard(rid)
            for seq in list(self._steps_of.get(rid, ())):
                self._drop_row(self._entries[seq], rid)

    # under the lock

    def _take(self, entry: _Entry, rids: Sequence[int], out: dict[str, TakeBack]) -> None:
        """Add the give-backs of ``entry``'s rows ``rids`` (recorded) to each resource's columns in ``out``."""
        rows = entry.rows
        giving = [(rid, rows[rid]) for rid in rids if rows[rid]]
        past = [rid for rid, count in giving if count < 0]
        if past:
            raise RuntimeError(f"verify step {entry.seq} on {self.node}: {past} kept more tokens than they counted")
        for key, label in entry.labels.items():
            take = out.get(key)
            if take is None:
                take = out[key] = TakeBack(label)
            elif take.label != label:
                raise RuntimeError(f"{key!r} took back on {take.label!r} and {label!r}")
            for rid, count in giving:
                take.rids.append(rid)
                take.counts.append(count)

    def _drop_row(self, entry: _Entry, rid: int) -> None:
        """Take ``rid`` out of ``entry``, and the entry out once it holds no row."""
        if not entry.recorded:
            self._decrement(self._unrecorded, rid)
        held = self._steps_of[rid]
        held.discard(entry.seq)
        if not held:
            del self._steps_of[rid]
        del entry.rows[rid]
        if not entry.rows:
            del self._entries[entry.seq]

    @staticmethod
    def _decrement(counts: dict[int, int], rid: int) -> None:
        left = counts[rid] - 1
        if left:
            counts[rid] = left
        else:
            del counts[rid]
