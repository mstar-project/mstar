"""Prefix reuse for a paged KV cache."""

import logging
import math
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from mstar.engine.resources.base import CachedPrefix, KeyedWalks, MoveKind
from mstar.engine.resources.kv.arena import PageArena
from mstar.engine.resources.kv.config import PrefixSpan
from mstar.engine.resources.kv.host_writes import HostWrites
from mstar.engine.resources.kv.keys import fingerprint, page_names
from mstar.engine.resources.kv.prefix_index import PrefixIndex
from mstar.engine.resources.kv.state_pages import StatePages
from mstar.engine.resources.kv.stream import CacheStream, Lease, PrefixChain, SpanCursor
from mstar.engine.resources.step import Segment, StepContext

if TYPE_CHECKING:
    from mstar.engine.resources.kv.manager import KVManager, PublishedKVInfo

logger = logging.getLogger(__name__)


class PrefixCache:
    """The prompts a paged KV cache has seen, and what its requests hold of them.

    A stream's chain (`PrefixChain`) keys its pages. `resolve` looks a prompt's keys up in the index and leases the
    pages it finds, which keeps them from eviction. The step's admit makes the lease the start of the stream
    (`admit_lease`), and each commit files the pages it filled (`file_pages`). Above one rank, rank 0 alone looks up,
    and the other ranks `adopt` the lease it sends.

    The manager opens the index and evicts from it. It also brings back the pages whose copy is on the host.
    """

    def __init__(self, kv: "KVManager"):
        self._kv, self._name, self._config, self._kv_cache = kv, kv.name, kv.config, kv.kv_cache
        self._pool, self._admission, self._planner, self._lock = kv.pool, kv.admission, kv._planner, kv._lock
        self._streams, self._overrides, self._dropped = kv._streams, kv._overrides, kv._dropped
        self._rank, self._world_size = kv._rank, kv._world_size
        self._groups, self._windows = kv._groups, kv._windows
        # Where a hit can end: a boundary of every group's pages.
        self.hit_unit = math.lcm(*(group.page_size for group in self._groups))
        self._arena = kv._arena
        self._index: PrefixIndex | None = None
        self._host_writes: HostWrites | None = None
        self.root: bytes | None = None
        # label -> the walks its keys describe
        self._keyed_walks: dict[str, frozenset[str]] = {}
        # The recurrent states saved in the pool's pages, by recurrent pool. A prefill hit counts only as far as each
        # restores it.
        self.states: dict[str, StatePages] = {}
        # streams whose lease still holds a cached image end for `copy_image_ends` to copy
        self._image_ends: list[tuple[str, CacheStream]] = []
        # Tokens a commit can run ahead of what has been read back and keyed, past
        # the one a step always has: the step in flight's and the one committing's
        # extra replays, 2 * (repeats - 1) for the most this pool has repeated. It
        # only loosens the chain-drop check, so a pool-wide high mark is safe: a gap
        # that never fills still outgrows it and drops the chain, a few tokens later.
        self.run_lag = 0
        # (node, walk) -> (label, stop buffer name) per request, for `extend_batch`; dropped with the request
        self._chain_lookup: dict[str, dict[tuple[str, str], tuple]] = {}
        # nodes already warned that a declared stream reached them unkeyed
        self._warned_unkeyed: set[str] = set()
        # node -> pages a dropped request's rebuild found in the index; read by the worker's metrics
        self.rebuild_pages: dict[str, int] = {}
        # Where rank 0 orders the host copies, the requests whose lease no step has carried to the other ranks yet.
        # Rank 0 would evict around those pages as it starts a copy from the host, and the other ranks wouldn't.
        self.unsent: set[str] = set()

    def set_root(self, root: bytes, walks: dict[str, KeyedWalks] | None = None) -> None:
        """Hash keys under ``root``, and key in each label only its ``walks``."""
        self._keyed_walks = {}
        for label, named in (walks or {}).items():
            keyed = set(named.writes)
            # Above one rank a growth walk isn't keyed, since each rank reads its sampled ids at a
            # different step.
            if self._world_size == 1:
                keyed.update(named.growth)
            self._keyed_walks[label] = frozenset(keyed)
        self.root = root

    def reopen(self, arena: PageArena, index: PrefixIndex | None, host_writes: HostWrites | None) -> None:
        self._arena, self._index, self._host_writes = arena, index, host_writes

    def keep_states(self, name: str, rows: Sequence[torch.Tensor]) -> StatePages:
        """Keep the saved states of the recurrent pool ``name`` in this pool's pages. ``rows`` are one state's
        tensors."""
        states = self.states[name] = StatePages(self._kv, name, rows)
        return states

    def forget(self, rid: str) -> None:
        self._chain_lookup.pop(rid, None)
        self.unsent.discard(rid)

    def allow_repeats(self, repeats: int) -> None:
        """Raise `run_lag` for a step whose stored spans are ``repeats`` of what it declared."""
        self.run_lag = max(self.run_lag, 2 * (repeats - 1))

    def keyed_walks(self, label: str) -> frozenset[str]:
        """The walks whose writes under ``label`` the prefix cache keys."""
        return self._keyed_walks.get(label, frozenset())

    def keyed_label(self, rid: str, node_name: str, graph_walk: str) -> str | None:
        with self._lock:
            return self._keyed_label(rid, node_name, graph_walk)

    def _keyed_label(
        self, rid: str, node_name: str, graph_walk: str,
    ) -> str | None:
        """The one label this request keyed on this node and walk, if any.

        Under `_lock`: `KVManager.remove_request` drops ``rid``'s overrides on another
        thread, and a label read outside it can name a stream already gone.
        """
        if self._index is None:
            return None
        overrides = self._overrides.get(rid)
        if overrides is None or not overrides.prefix_cache:
            return None
        keys = overrides.prefix_keys or {}
        layouts = overrides.kv_layout or {}
        for label in overrides.get_labels(node_name, graph_walk):
            if keys.get(label) and label in layouts:
                return label
        return None

    def _warn_unkeyed(self, rid: str, node_name: str, graph_walk: str) -> None:
        """Say once per node that a stream the model declared arrived with no keys or no layout.

        Nothing else would: an unkeyed request is served in full and never
        reported, so the cache stays empty while every other line looks healthy.
        """
        overrides = self._overrides.get(rid)
        if (
            self._index is None
            or node_name in self._warned_unkeyed
            or overrides is None
            or not overrides.prefix_cache
        ):
            return
        keys = overrides.prefix_keys or {}
        layouts = overrides.kv_layout or {}
        for label in overrides.get_labels(node_name, graph_walk):
            layout = layouts.get(label)
            # a layout that keys no span leaves its request unkeyed on purpose
            if graph_walk in self._keyed_walks.get(label, ()) and not keys.get(label) and (
                layout is None or layout.keyed_spans
            ):
                self._warned_unkeyed.add(node_name)
                logger.warning(
                    "KV %s: requests reach %s with no %s for %s, which the "
                    "model declared for prefix reuse, so nothing will be cached",
                    self._name, node_name, "layout" if layout is None else "keys", label,
                )
                return

    def page_names(self, rid: str, label: str, keys: list[bytes]) -> list[bytes]:
        """The index names of the pages that ``rid``'s prompt ``keys`` for ``label`` cover."""
        layout = self._overrides[rid].layout_of(label)
        total = 0 if layout is None else sum(span.length for span in layout.spans[:layout.keyed_spans])
        return page_names(keys, total, self._config.tokens_per_page, self._config.lookahead)

    def seed(self, rid: str, label: str, stream: CacheStream) -> None:
        """Put this request's chain for ``label`` on its stream."""
        overrides = self._overrides.get(rid)
        keys = None if overrides is None else overrides.keys_of(label)
        # the chain reads the span cursor, which only a label the request opens has
        layout = None if overrides is None else overrides.layout_of(label)
        if not keys or layout is None:
            return
        tail = list((overrides.prefix_tail or {}).get(label) or ())
        stream.chain = PrefixChain.seed(
            self.page_names(rid, label, keys), tail, layout.spans[:layout.keyed_spans], self._config.tokens_per_page,
            root=overrides.prefix_root,
        )
        self._kv.look_up_again(rid)

    def chain_key(self, rid: str, label: str, pages: int) -> bytes | None:
        """The index key of the stream's first ``pages`` pages, or None until
        its chain keys that many whole pages."""
        with self._lock:
            stream = self._streams.get(rid, {}).get(label)
            chain = None if stream is None else stream.chain
            if chain is None or not 0 < pages <= chain.keyed_pages:
                return None
            # The probe rooted the prompt's keys. The prompt's last key can name a
            # page that was partial at the probe, so that key is hashed again.
            if chain.rooted is not None and pages < len(chain.rooted):
                return chain.rooted[pages - 1]
            key = chain.keys[pages - 1]
        return fingerprint(self.root, key)

    def chain_keys(self, rid: str, label: str, pages: int) -> list[bytes]:
        """`chain_key` for each of the stream's first ``pages`` pages, as many as
        its chain keys whole, in one call."""
        with self._lock:
            stream = self._streams.get(rid, {}).get(label)
            chain = None if stream is None else stream.chain
            if chain is None:
                return []
            pages = min(pages, chain.keyed_pages)
            rooted = [] if chain.rooted is None else list(chain.rooted[:min(pages, len(chain.rooted) - 1)])
            rest = chain.keys[len(rooted):pages]
        return rooted + [fingerprint(self.root, key) for key in rest]

    def extend(
        self, rid: str, node_name: str, graph_walk: str, outputs,
    ) -> None:
        """Key what this request generated, once a page of it exists.

        The ids come from the stop check's host copy, which can land after their
        step commits, so a later commit indexes the page.
        """
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            if label is None:
                return
            tensor = (self._overrides[rid].prefix_decode or {}).get(label)
            sampled = outputs.get(tensor) if tensor else None
            if not sampled:
                return
            stream = self._streams.get(rid, {}).get(label)
            if stream is None or stream.chain is None or stream.chain.unkeyed is None:
                return
            if stream.released:
                # past a front release `page_indices[k]` is no longer page k of
                # the chain, and nothing here can say which page a key names
                stream.chain = None
                return
            stream.chain.extend(sampled[0].flatten().tolist(), self._config.tokens_per_page)

    def extend_batch(
        self, request_ids: list[str], node_name: str,
        walk_of: Callable[[str], str] | str, host_rows,
    ) -> None:
        """``extend`` for a step, from the stop check's row
        buffers (``HostRows``: row i of every buffer belongs to
        ``host_rows.request_ids[i]``): one lock, and one ``tolist`` per buffer
        instead of one per request.

        The walk is per row, so a step mixing walks keys each row under its
        own. A step of one walk passes that walk rather than a function."""
        row_of = {rid: i for i, rid in enumerate(host_rows.request_ids)}
        buffers = host_rows.buffers
        rows_of: dict[str, list] = {}
        page_size = self._config.tokens_per_page
        lookup = self._chain_lookup
        # a step of one walk keys every row alike
        step_key = (node_name, walk_of) if isinstance(walk_of, str) else None
        with self._lock:
            for rid in request_ids:
                # the label and buffer name do not change over a request's
                # life (its overrides are set at ingest), so each is looked up
                # once instead of on every decode step
                per_rid = lookup.get(rid)
                if per_rid is None:
                    per_rid = lookup[rid] = {}
                key = step_key or (node_name, walk_of(rid))
                entry = per_rid.get(key)
                if entry is None:
                    walk = key[1]
                    label = self._keyed_label(rid, node_name, walk)
                    tensor = (
                        (self._overrides[rid].prefix_decode or {}).get(label)
                        if label is not None else None
                    )
                    entry = per_rid[key] = (label, tensor)
                label, tensor = entry
                if label is None or not tensor:
                    continue
                rows = rows_of.get(tensor)
                if rows is None:
                    buf = buffers.get(tensor)
                    if not torch.is_tensor(buf) or buf.dim() == 0:
                        continue
                    rows = rows_of[tensor] = buf.reshape(buf.shape[0], -1).tolist()
                i = row_of.get(rid)
                if i is None or i >= len(rows):
                    continue
                stream = self._streams.get(rid, {}).get(label)
                if stream is None or stream.chain is None or stream.chain.unkeyed is None:
                    continue
                if stream.released:
                    stream.chain = None
                    continue
                stream.chain.extend(rows[i], page_size)

    def _root_keys(
        self, keys: list[bytes], spans: list[PrefixSpan],
    ) -> tuple[list[bytes], list[tuple[int, bytes]]]:
        """The prompt's keys, and the keys of images ending inside a page, hashed
        under the root. Called outside the lock: one SHA-256 per page, and
        admit, commit and remove would wait on it."""
        rooted = [fingerprint(self.root, key) for key in keys]
        ends, at = [], 0
        for span in spans:
            at += span.length
            if span.end_key is not None:
                ends.append((at, fingerprint(self.root, span.end_key)))
        return rooted, ends

    def root_chain(self, chain: PrefixChain) -> None:
        """Fill `chain.rooted` and `chain.rooted_ends` once. Called without the lock held."""
        with self._lock:
            if chain.rooted is not None:
                return
            keys, spans = list(chain.keys), chain.spans
        rooted, ends = self._root_keys(keys, spans)
        with self._lock:
            chain.rooted, chain.rooted_ends = rooted, ends

    def root_chains(self, rid: str) -> None:
        """Root ``rid``'s prompts, so that `KVManager.pages_needed` can look them up. The hashing runs without the
        lock."""
        with self._lock:
            chains = [] if self._index is None or self._kv.on_host(rid) else [
                stream.chain for stream in self._streams[rid].values()
                if stream.chain is not None and stream.chain.rooted is None
            ]
        # Requests ask and are removed on one thread only, so no chain is taken from ``rid`` meanwhile.
        for chain in chains:
            self.root_chain(chain)

    def takeable(self, rooted: list[bytes]) -> int:
        """How many of a prompt's page names a hit may take. Matching the whole prompt would leave the walk an empty
        input, since it skips every matched page, so all but the last; where entries read past their position the
        names already stop short of the prompt's end (`page_names`), so all."""
        return len(rooted) if self._config.lookahead else len(rooted) - 1

    def _held_at(self, g: int, end: int) -> list[int]:
        """Group ``g``'s pages, counted from the stream's first token, that a stream holds once it has written
        ``end`` tokens, a multiple of the group's page: all but what its retention has released."""
        group = self._groups[g]
        released = group.retention.released_pages(end, group.page_size)
        return [*range(released.start), *range(released.stop, end // group.page_size)]

    def _ends_on(self, g: int, page: int) -> int:
        """The first group's page that group ``g``'s page ``page`` ends on, both counted from the stream's first
        token."""
        return ((page + 1) * self._groups[g].page_size - 1) // self._config.tokens_per_page

    @staticmethod
    def _window_key(key: bytes, g: int, page: int) -> bytes:
        """The key of group ``g``'s page ``page``: ``key``, the first group's rooted key of the page it ends on
        (`_ends_on`), which commits to every token up to there, then ``g`` and ``page``. No hash, since a match
        looks up a window's worth of these under the lock."""
        return key + bytes((g,)) + page.to_bytes(4, "little")

    def _match(
        self, rooted: list[bytes], limit: int, among: Collection[int] | None = None,
    ) -> tuple[int, list[list[int]]]:
        """The longest boundary within the first ``limit`` of ``rooted``'s pages at which the index holds every
        page each group keeps (`_held_at`), with those pages, group by group. Walks back from the first group's
        run: a window page missing at ``i`` puts the boundary at or below that page's start, scanning backward so
        each window page is probed at most once. With ``among``, a window page outside it counts as missing.
        Doesn't stamp."""
        index, page_size, unit = self._index, self._config.tokens_per_page, self.hit_unit
        run = index.pages_for(rooted[:limit])
        end = len(run) * page_size // unit * unit
        while end:
            groups, lower = [run[:end // page_size]], end
            for g, group in self._windows:
                kept = self._held_at(g, end)
                held: list[int] = []
                for i in reversed(kept):
                    page = index.page_for(self._window_key(rooted[self._ends_on(g, i)], g, i))
                    if page is None or (among is not None and page not in among):
                        lower = min(lower, i * group.page_size // unit * unit)
                        break
                    held.append(page)
                else:
                    held.reverse()
                    groups.append(held)
                    continue
                break
            if lower == end:
                return end, groups
            end = lower
        return 0, [[] for _ in self._groups]

    def _match_capped(self, rooted: list[bytes], limit: int) -> tuple[int, list[list[int]]]:
        """The longest boundary within the first ``limit`` of ``rooted``'s pages that both the KV index
        (including every window group) and every pool's saved state (`states`) can serve."""
        end, groups = self._match(rooted, limit)
        while end and self.states:
            pages = len(groups[0])
            cap = min(states.longest(rooted[:pages]) for states in self.states.values())
            if cap >= pages:
                break
            end, groups = self._match(rooted, cap)
        return end, groups

    def _window_at(self, rooted: list[bytes], at: int, among: Collection[int] | None = None) -> list[int] | None:
        """Every window group's pages a stream holds once it has written ``at`` tokens, when ``at`` is a hit boundary
        and the index holds them all (with ``among``, all among it too), else None. A lease whose first group reaches
        past ``at`` serves a cut there only then."""
        if at % self.hit_unit:
            return None
        pages: list[int] = []
        for g, _ in self._windows:
            for i in self._held_at(g, at):
                page = self._index.page_for(self._window_key(rooted[self._ends_on(g, i)], g, i))
                if page is None or (among is not None and page not in among):
                    return None
                pages.append(page)
        return pages

    def _start_pages(
        self, chain: PrefixChain, end: int, groups: list[list[int]],
        among: Collection[int] | None = None, room: int | None = None,
    ) -> list[int]:
        """The window pages past ``groups`` kept at each walk start under ``end`` the index holds the window at
        (`_window_at`, with ``among``). With ``room``, only the starts whose new pages fit in it, in order. A lease
        holds them too: a later walk the lease doesn't serve (`_drop_layout`, a declined hit) cuts it to the walks
        it did, which must outlive eviction, and above one rank a cut re-matches among the lease's own pages only
        (`_recut`). A walk ending at a start skipped here is cut there (`cap`)."""
        if not self._windows:
            return []
        pages, leased, at = [], {page for group in groups for page in group}, 0
        for span in chain.spans:
            window = self._window_at(chain.rooted, at, among) if span.opens_step and 0 < at < end else None
            if window is not None:
                new = [page for page in dict.fromkeys(window) if page not in leased and page not in pages]
                if room is None or len(new) <= room:
                    pages += new
                    room = None if room is None else room - len(new)
            at += span.length
        return pages

    def _image_end(self, ends: list[tuple[int, bytes]], held: int, total: int) -> tuple[int, bytes] | None:
        """The last image in ``ends`` that finishes inside the page after ``held`` slots, if any. None with windows,
        where the hit would end inside a page of each window group too, and with saved states, which end on pages."""
        if self._windows or self.states:
            return None
        for end, key in reversed(ends):
            if held < end < min(held + self._config.tokens_per_page, total):
                return end, key
        return None

    def hits(
        self, rid: str, asked: int, node_name: str, graph_walk: str, published: "PublishedKVInfo | None",
    ) -> tuple[int, int]:
        """How many whole pages ``rid``'s streams will take from the index, and how many of the
        pages they take are evictable. A stream to be read in takes what `take_published`
        would match, and a stream to be prefilled what the probe would, up to the newest
        recurrent state under it, whose pages count too (`_hit_discount`).

        The engine doesn't probe a walk that writes two labels from one input, since a probe can cut
        only one label's input.
        """
        overrides = self._overrides[rid]
        if self._index is None or not overrides.prefix_cache:
            return 0, 0
        page_size = self._config.tokens_per_page
        reading = {} if published is None else published.get(self._rank)
        needed = overrides.get_labels(node_name, graph_walk)
        evictable = self._index.evictable()
        whole = charged = 0
        for label, stream in self._streams[rid].items():
            chain, cursor = stream.chain, stream.span_cursor
            if chain is None or stream.stored_len or stream.offloaded or stream.lease is not None:
                continue
            if label in reading and label in needed:
                pages = self._index.pages_for(chain.rooted)[:reading[label].seq_len // page_size]
                whole += len(pages)
            elif (
                cursor.done < len(chain.spans) and not stream.read_pending
                and overrides.get_labels(node_name, chain.spans[cursor.done].walk) == [label]
                and self._keyed_label(rid, node_name, chain.spans[cursor.done].walk) == label
            ):
                # The allotment counts a window's pages as the stream's own (`_retain_window_match`), so only the
                # first group's count.
                pages = self._match_capped(chain.rooted, self.takeable(chain.rooted))[1][0]
                whole += len(pages)
                charged += len(pages) - self._hit_discount(asked, chain.rooted, pages)
                total = sum(span.length for span in chain.spans)
                image_end = self._image_end(chain.rooted_ends, len(pages) * page_size, total)
                pages = [] if image_end is None else self._index.pages_for([image_end[1]])
            else:
                continue
            charged += sum(1 for page in pages if page in evictable)
        return whole, charged

    def _hit_discount(self, asked: int, keys: list[bytes], pages: list[int]) -> int:
        """The pages a prefill hit on ``pages``, the first of a prompt with ``keys``, takes off what the request
        asks for: those another request holds, less the recurrent state at the hit's end, which the request holds
        until it has loaded it. A state counts even while another request holds it, since that request lets go as
        soon as it has loaded the state. The result can be below 0, though never so far that a request asking for
        ``asked`` pages could no longer fit the pool."""
        evictable = self._index.evictable()
        lent = sum(page not in evictable for page in pages)
        states = [states.find(keys[len(pages) - 1]) for states in self.states.values()] if pages else []
        for_state = sum(len(state) for state in states if state)
        return lent - min(for_state, max(0, self._config.request_pages - asked + lent))

    def lent_hits(self, rid: str, asked: int, held: int) -> int:
        """The first group's pages of dropped ``rid``'s prompt that another request holds, where ``rid`` asks for
        ``asked`` pages and its KV held ``held`` tokens, up to the lease its rebuild's probe can take (`_take_lease`,
        `_lease_reach`). They can't be evicted, so the probe takes them for nothing, as a prompt's does (`hits`). A
        recurrent state at their end is counted against them (`_hit_discount`)."""
        if self._index is None:
            return 0
        pages = max(held - 1, 0) // self._config.tokens_per_page
        return sum(
            self._hit_discount(
                asked, rooted, self._match_capped(rooted, min(stream.chain.keyed_pages, pages))[1][0],
            )
            for stream in self._streams[rid].values()
            if stream.chain is not None and (rooted := stream.chain.rooted) is not None
        )

    def resolve(
        self, rid: str, node_name: str, graph_walk: str, inputs,
    ) -> CachedPrefix | None:
        """Match this request's prefix against the index and hold what matched.

        The first probe takes one lease for the whole layout, and each walk's
        probe answers its own share of it. A probe is repeated whenever a step
        is prepared again, so it answers the same every time it is asked and
        takes one reference however often that is. A keyed stream the index
        holds nothing of answers 0 tokens, not None, as does one whose layout
        no longer describes the walk: the runner takes the smallest answer,
        and another pool on the node that holds the prompt would otherwise
        have the step skip tokens this one never kept.
        """
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            if label is None:
                self._warn_unkeyed(rid, node_name, graph_walk)
                return None
            stream = self._kv.ensure_label(rid, label)
            chain, cursor = stream.chain, stream.span_cursor
            if chain is None or cursor.done >= len(chain.spans):
                return None
            step = cursor.next_step(graph_walk)
            prompt = sum(span.length for span in chain.spans) if rid not in self._dropped else None
            self._check_positions(step, chain.spans[cursor.done], graph_walk, inputs)
            cursor.custom_positions = inputs.custom_pos_ids is not None
            if disagreement := self._disagreement(stream, graph_walk, inputs):
                # above one rank, rank 0 also asks as it measures the prompt, so the step drops the layout on every
                # rank (`apply`)
                if self._world_size == 1:
                    self._drop_layout(rid, label, stream, disagreement)
                return self._answer(label, cursor, step, 0, prompt)
            if stream.converted:
                return self._answer(label, cursor, step, stream.stored_len, prompt)
            if stream.lease is not None:
                return self._answer(label, cursor, step, self._lease_reach(rid, stream), prompt)
            if stream.stored_len or stream.offloaded or stream.read_pending:
                return None
            if self._world_size > 1:
                # Above one rank, use only the lease taken when rank 0 sent the step. A lookup now
                # would also see this rank's later commits.
                return self._answer(label, cursor, step, 0, prompt)
        if not self._take_lease(rid, node_name, label, stream, chain):
            return None
        with self._lock:
            present = 0 if stream.lease is None else self._lease_reach(rid, stream)
            return self._answer(label, cursor, step, present, prompt)

    def _check_positions(
        self, step: tuple[PrefixSpan, ...], span: PrefixSpan, graph_walk: str, inputs,
    ) -> None:
        # a step of several spans may place its own positions, and `_answer` then moves the counter only past
        # the whole step
        assert len(step) > 1 or span.digest is not None or inputs.custom_pos_ids is None, (
            f"KV {self._name}: {graph_walk} places positions of its own, but "
            "the layout keys it by ids, whose positions are their count"
        )

    def _lease_reach(self, rid: str, stream: CacheStream) -> int:
        """The tokens ``stream``'s lease holds, or for a dropped request at most a hit boundary under the tokens its
        KV held: its rebuild writes only those, and runs at least one."""
        written = self._dropped.get(rid)
        if written is None:
            return stream.lease.end
        unit = self.hit_unit
        return min(stream.lease.end, max(written - 1, 0) // unit * unit)

    @staticmethod
    def _answer(
        label: str, cursor: SpanCursor, step: tuple[PrefixSpan, ...], present: int, prompt: int | None = None,
    ) -> CachedPrefix:
        """This walk's share of the ``present`` tokens the stream holds, with the
        position past that share. Records the span as the one the probe answered for."""
        length = sum(span.length for span in step)
        tokens = min(max(present - cursor.consumed, 0), length)
        position = sum(earlier.advance for earlier in cursor.spans[:cursor.done])
        if tokens == length:
            position += sum(span.advance for span in step)
        elif not cursor.custom_positions and all(span.length == span.advance for span in step):
            position += tokens
        # Otherwise a partly held step doesn't move the position: its walk still runs and advances it.
        cursor.probed = cursor.done
        return CachedPrefix(label, tokens, position, cursor.consumed, prompt)

    @staticmethod
    def _disagreement(stream: CacheStream, graph_walk: str, inputs) -> str | None:
        """How the walk's length differs from the one its layout gives, if it does."""
        chain, cursor = stream.chain, stream.span_cursor
        if chain is None or cursor.done >= len(chain.spans):
            return None
        length = sum(span.length for span in cursor.next_step(graph_walk))
        if length == inputs.input_seq_len:
            return None
        return (
            f"{graph_walk} writes {inputs.input_seq_len} slots where its layout's span {cursor.done} has "
            f"{chain.spans[cursor.done].walk} write {length}"
        )

    def _take_lease(self, rid: str, node_name: str, label: str, stream: CacheStream, chain: PrefixChain) -> bool:
        """Lease what the index holds of the stream's prompt, unless the stream holds a lease already.
        False if the stream was removed while its keys were hashed."""
        self.root_chain(chain)
        with self._lock:
            if self._streams.get(rid, {}).get(label) is not stream:
                return False
            chain.looked_up = True
            self._kv.note_looked_up(rid)
            rooted, ends = chain.rooted, chain.rooted_ends
            total = sum(span.length for span in chain.spans)
            # The lock was dropped to hash, so another thread's probe may have taken the lease already.
            if stream.lease is None:
                limit = self.takeable(rooted)
                written = self._dropped.get(rid)
                if written is not None:
                    # a rebuild writes only what the dropped stream held, and runs at least one token (`_lease_reach`)
                    limit = min(limit, max(written - 1, 0) // self._config.tokens_per_page)
                held, matched = self._match(rooted, limit)
                if self._world_size == 1:
                    self._index.touch([page for group in matched for page in group])
                if self._windows:
                    held, matched = self._retain_window_match(rid, stream, rooted, held, matched)
                else:
                    matched = [self._retain_hit(rid, stream, matched[0])]
                    held = len(matched[0]) * self._config.tokens_per_page
                if self._world_size == 1:
                    # above one rank the owner counts `link` reads can differ between ranks
                    self._index.link(matched[0])
                # If an image ends inside the next page, look up its cached partial page.
                bound = total if written is None else min(total, limit * self._config.tokens_per_page)
                image_end = self._image_end(ends, held, bound)
                image_page = copy_page = None
                if image_end is not None:
                    end, key = image_end
                    cached = self._retain_hit(rid, stream, self._index.lookup([key]))
                    if cached:
                        # The lease isn't on the stream yet, so ``remaining`` still counts its pages as unused.
                        # Check this page against the whole allowance rather than ``remaining``.
                        own = self._kv.grant(rid, label, 1, 0) if self._admission.allowance(rid) > 0 else None
                        if own is None:
                            self._pool.release(rid, stream, cached, windows=())
                        else:
                            image_page, copy_page, held = cached[0], own[0], end
                if written is not None:
                    self.rebuild_pages[node_name] = self.rebuild_pages.get(node_name, 0) + len(matched[0])
                if held:
                    stream.lease = Lease(held, matched, image_page, copy_page)
                    self._pool.recount(rid)
                    # the ask (`hits`) doesn't size for walk-start windows, so they come out of the room left
                    # after recounting the lease's own pages
                    room = max(0, self._admission.window_allowance(rid)) if self._admission.decides else None
                    starts = self._start_pages(chain, held, matched, room=room)
                    if starts:
                        if self._world_size == 1:
                            self._index.touch(starts)
                        self._pool.share(starts)
                        self._arena.retain(starts)
                        stream.lease.starts = starts
                        self._pool.recount(rid)
            return True

    def _retain_hit(self, rid: str, stream: CacheStream, pages: list[int]) -> list[int]:
        """Retain the longest prefix of ``pages`` that ``rid`` can take, and return it.

        A page that isn't evictable is lent and takes no room. An evictable one comes out
        of what ``rid`` was allotted and hasn't used, then out of the room, and the walk
        recomputes the pages neither covers.

        A guaranteed request's evictable pages come out of `KVAdmission.hit_allowance`, and every page is lent.
        """
        if self._admission.decides:
            evictable = self._index.evictable()
            guaranteed = rid in self._pool.guaranteed
            allowance = self._admission.hit_allowance(rid)
            for at, page in enumerate(pages):
                if page in evictable:
                    if allowance <= 0:
                        pages = pages[:at]
                        break
                    allowance -= 1
                if guaranteed or page not in evictable:
                    stream.lent.add(page)
        self._arena.retain(pages)
        return pages

    def _retain_window_match(
        self, rid: str, stream: CacheStream, rooted: list[bytes], end: int, groups: list[list[int]],
    ) -> tuple[int, list[list[int]]]:
        """`retain` for a pool with windows: retain the longest match ``rid`` can take, and return its end
        and pages. The first group's pages are taken as `retain` takes them. A window's are never lent: the
        allotment counts a window's pages as the stream's own (`hits`), since they roll out as it writes and pages it
        takes replace them, so each comes out of `KVAdmission.window_allowance`, a page another stream holds through
        `Pool.shared`."""
        windows = [page for group in groups[1:] for page in group]
        if self._admission.decides:
            page_size, unit = self._config.tokens_per_page, self.hit_unit
            evictable = self._index.evictable()
            guaranteed = rid in self._pool.guaranteed
            allowance, hit_allowance = self._admission.window_allowance(rid), self._admission.hit_allowance(rid)

            def over(first: int, window: int) -> bool:
                # a guaranteed request's first-group pages stay lent until `convert`, so they come out of
                # `hit_allowance` alone, while window pages can use what its allotment holds back from borrowers
                return first + window > allowance or (guaranteed and first > hit_allowance)

            if over(sum(page in evictable for page in groups[0]), len(windows)):
                taken = [0]
                for page in groups[0]:
                    taken.append(taken[-1] + (page in evictable))
                fits = end
                while fits and over(
                    taken[fits // page_size], sum(len(self._held_at(g, fits)) for g, _ in self._windows),
                ):
                    fits -= unit
                # what takes room only grows with the end, so every boundary under ``fits`` fits too
                end, groups = self._match(rooted, fits // page_size)
                windows = [page for group in groups[1:] for page in group]
            stream.lent.update(page for page in groups[0] if guaranteed or page not in evictable)
        self._pool.share(windows)
        self._arena.retain([page for group in groups for page in group])
        return end, groups

    def _recut(self, rid: str, stream: CacheStream, held: int, least: int) -> int:
        """Cut the stream's lease to the longest boundary at or under ``held`` the cache serves, matched again
        there, and return it. A window keeps other pages at a shorter boundary than at the lease's end, which
        the index may still hold. Above one rank only the lease's own pages count: every rank holds the same
        lease, but this rank's index may be ahead of rank 0's. The lease also holds the window at walk starts under
        its end (`_start_pages`), and a walk is served whole only up to one (`cap`), so a cut falls at
        worst to the walk start below it, unless the walks served end where no cut can keep them. Raises if that
        boundary is under ``least``."""
        lease = stream.lease
        among = None if self._world_size == 1 else set(lease.pages())
        end, groups = self._match(stream.chain.rooted, held // self._config.tokens_per_page, among)
        if end < least:
            raise RuntimeError(
                f"KV {self._name}: {rid}'s lease ends at {lease.end} tokens, and the cache doesn't hold what "
                f"a stream holds at {least}"
            )
        kept, leased = {page for group in groups for page in group}, set(lease.pages())
        # window pages only: the first group's at a shorter boundary are the lease's own
        taken = [page for page in kept if page not in leased]
        self._pool.share(taken)
        self._arena.retain(taken)
        if self._world_size == 1:
            self._index.touch(taken)
        starts = self._start_pages(stream.chain, end, groups, set(lease.pages())) if end else []
        stream.lease = Lease(end, groups, starts=starts) if end else None
        kept.update(starts)
        windows = [page for group in lease.groups[1:] for page in group] + lease.starts
        self._pool.release(
            rid, stream, [page for page in lease.pages() if page not in kept],
            windows=[page for page in windows if page not in kept],
        )
        self._pool.recount(rid)
        return end

    def cap(
        self, rid: str, node_name: str, graph_walk: str, prefix: CachedPrefix,
    ) -> CachedPrefix:
        """Cut ``prefix`` to the longest the cache serves at or under it, and the lease with it (`_recut`): a
        window pool's lease holds a window's pages only at its own end and its walk starts. A walk the lease serves
        whole is left alone when it ends where the lease holds the window, or inside a page (which `_drop_layout`
        refuses to cut), since the walks after it use the rest. On another page boundary a later cut could not keep
        the walk, so the lease is cut at or under it now, unless no cut keeps the walks served before it either."""
        if not self._windows:
            # every page boundary under the lease is served, so `apply` cuts it
            return prefix
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            stream = self._streams.get(rid, {}).get(label)
            if stream is None or stream.lease is None or stream.stored_len:
                return prefix
            cursor = stream.span_cursor
            step = cursor.next_step(graph_walk)
            held, page = cursor.consumed + prefix.tokens, self._config.tokens_per_page
            if held >= stream.lease.end:
                return prefix
            among, rooted = set(stream.lease.pages()), stream.chain.rooted
            if prefix.tokens == sum(span.length for span in step) and (
                held % page or self._window_at(rooted, held, among) is not None
                or (cursor.consumed and self._window_at(rooted, cursor.consumed, among) is None)
            ):
                return prefix
            end = self._recut(rid, stream, held, cursor.consumed)
            return self._answer(prefix.label, cursor, step, end, prefix.prompt)

    def lease(self, rid: str, node_name: str, graph_walk: str) -> Lease | None:
        """The stream's lease, taken on the first call and the same until `admit_lease` ends it."""
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            if label is None:
                return None
            stream = self._kv.ensure_label(rid, label)
            chain, cursor = stream.chain, stream.span_cursor
            if stream.lease is not None:
                return self._lease_of(stream)
            if (
                chain is None or cursor.done == len(chain.spans)
                or chain.spans[cursor.done].walk != graph_walk
                or stream.converted or stream.stored_len or stream.offloaded or stream.read_pending
            ):
                return None
        if not self._take_lease(rid, node_name, label, stream, chain):
            return None
        with self._lock:
            if self._host_writes is not None and self._host_writes.ordered:
                self.unsent.add(rid)
            return self._lease_of(stream)

    @staticmethod
    def _lease_of(stream: CacheStream) -> Lease | None:
        """The stream's lease as rank 0 sends it, with the pages of it this rank counts lent."""
        lease = stream.lease
        if lease is None:
            return None
        return replace(lease, lent=[page for page in lease.pages() if page in stream.lent])

    def adopt(
        self, rid: str, node_name: str, graph_walk: str, lease: Lease, caught_up: bool,
    ) -> bool:
        """False while some pages are missing and ``caught_up`` is False, since this rank's commit of
        the step that wrote them can lag rank 0's. Once ``caught_up`` nothing will index a missing
        page, so it raises. It raises too if the index holds other pages under those keys,
        since a sharded prefill gathers cache slots across ranks."""
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            if label is None:
                return True
            stream = self._kv.ensure_label(rid, label)
            chain = stream.chain
            if stream.converted or stream.lease is not None:
                return True
            if chain is None or stream.stored_len:
                raise RuntimeError(
                    f"KV {self._name}: rank 0 leased {len(lease.groups[0])} cached pages for {rid}/{label}, "
                    "whose stream here already holds tokens or has no keys"
                )
        self.root_chain(chain)
        with self._lock:
            if self._streams.get(rid, {}).get(label) is not stream:
                return True
            # above one rank a lease has no cached image end (`_cache_image_end`), so it ends on a page
            end, starts = lease.end, lease.starts
            found, matched = self._match(chain.rooted, end // self._config.tokens_per_page)
            # rank 0's walk starts, which this rank's index may hold more of
            held = set(self._start_pages(chain, end, matched))
            if (found < end or not held.issuperset(starts)) and not caught_up:
                return False
            for g, (here, there) in enumerate(zip(matched, lease.groups, strict=True)):
                if here != there:
                    raise RuntimeError(
                        f"KV {self._name}: prefix index diverged from rank 0 for {rid}/{label}: group {g}'s "
                        f"pages {here[:4]}... here ({len(here)}), {there[:4]}... there ({len(there)})"
                    )
            if not held.issuperset(starts):
                raise RuntimeError(
                    f"KV {self._name}: prefix index diverged from rank 0 for {rid}/{label}: it lacks the window "
                    f"pages {sorted(set(starts) - held)[:4]}... rank 0 keeps at a walk start"
                )
            # the first group's pages rank 0 counts lent, which take no room here either
            stream.lent.update(lease.lent)
            stream.lease = Lease(end, matched, starts=starts)
            self._pool.share([page for group in matched[1:] for page in group] + starts)
            self._arena.retain(stream.lease.pages())
            self._pool.recount(rid)
            return True

    def release(self, rid: str, node_name: str, graph_walk: str) -> None:
        """Does nothing at one rank, where preparing the step again reuses the lease. A lease also
        stays once the cache has served one of the stream's walks, whose KV lives only in the lease."""
        if self._world_size == 1:
            return
        with self._lock:
            self.unsent.discard(rid)
            stream = self._streams.get(rid, {}).get(self._keyed_label(rid, node_name, graph_walk))
            if stream is not None and stream.span_cursor is not None and not stream.span_cursor.done:
                with self.giving_back(rid):
                    self.drop_lease(rid, stream)

    @contextmanager
    def giving_back(self, rid: str) -> Iterator[None]:
        """Above one rank, for giving back what ``rid`` leased for a step that won't run it. Rank 0 can lease a prefix
        and give it back before any other rank has held it, so the pages given back aren't queued for the host. The
        allotment gives up those that another request holds by now. Rank 0 journals that change, and the other ranks
        take it from the journal alone."""
        with self._lock:
            allotment = self._pool.allotments.get(rid)
            pages = 0 if allotment is None else allotment.pages
            writes, self._arena.writes = self._arena.writes, None
            try:
                yield
            finally:
                self._arena.writes = writes
            if allotment is not None and allotment.pages != pages:
                if self._kv.journal is not None:
                    self._kv.journal(MoveKind.ALLOT, rid, allotment.pages - pages)
                else:
                    self._pool.resize(rid, pages - allotment.pages)
            self._pool.recount(rid)

    def apply(
        self, rid: str, node_name: str, graph_walk: str, inputs,
        prefix: CachedPrefix | None,
    ) -> None:
        """Cut this stream's lease down to the agreed prefix.

        A walk the cache serves whole leaves the lease alone, since the walks
        after it use the rest. A walk that arrives with no prefix was not probed
        and is about to write over what the lease holds, so its layout is dropped.
        """
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            if label is None:
                return
            if prefix is None:
                # an unprobed walk never reached the position check in `resolve`
                stream = self._kv.ensure_label(rid, label)
                chain, cursor = stream.chain, stream.span_cursor
                if chain is not None and cursor.done < len(chain.spans):
                    self._check_positions(
                        cursor.next_step(graph_walk), chain.spans[cursor.done], graph_walk, inputs,
                    )
            stream = self._streams.get(rid, {}).get(label)
            if stream is None:
                return
            if self._world_size > 1 and prefix is not None:
                if disagreement := self._disagreement(stream, graph_walk, inputs):
                    self._drop_layout(rid, label, stream, disagreement)
                    return
            if stream.lease is None or stream.stored_len:
                return
            if prefix is None:
                self._drop_layout(rid, label, stream, f"{graph_walk} writes unprobed")
                return
            cursor = stream.span_cursor
            if prefix.tokens == sum(span.length for span in cursor.next_step(graph_walk)):
                return
            held = cursor.consumed + prefix.tokens
            if held < stream.lease.end:
                self._recut(rid, stream, held, held // self._config.tokens_per_page * self._config.tokens_per_page)

    def _drop_layout(
        self, rid: str, label: str, stream: CacheStream, disagreement: str,
    ) -> None:
        """End the chain of a stream whose walks disagree with its layout.

        The KV of the walks already served from the cache lives only in the lease,
        because a served walk never admits. Releasing the lease would have the next
        walk write from token 0 with that KV missing. So the served part is kept
        when it ends on a page boundary. When it ends inside a page the request
        fails, because that page is shared and this stream may not write on it.
        """
        logger.warning(
            "KV %s: %s/%s %s; its chain ends here", self._name, rid, label, disagreement,
        )
        cursor = stream.span_cursor
        if cursor.done and stream.lease is not None:
            if cursor.consumed % self._config.tokens_per_page:
                raise RuntimeError(
                    f"KV {self._name}: {rid}/{label}: the walks the cache served end "
                    f"inside a page ({cursor.consumed} slots), so their KV cannot be kept"
                )
            self._recut(rid, stream, cursor.consumed, cursor.consumed)
            lease, stream.lease = stream.lease, None
            if lease is None:
                lease = Lease(0, [[] for _ in self._groups])
            self._convert(rid, stream, lease.groups, lease.end)
            self._pool.release(rid, stream, lease.starts, windows=lease.starts)
        else:
            self.drop_lease(rid, stream)
        stream.chain = None
        self._pool.recount(rid)

    def complete_walk(self, rid: str, node_name: str, graph_walk: str) -> None:
        with self._lock:
            label = self._keyed_label(rid, node_name, graph_walk)
            if label is None:
                return
            stream = self._streams.get(rid, {}).get(label)
            if stream is None or stream.chain is None:
                return
            cursor = stream.span_cursor
            step = cursor.next_step(graph_walk)
            cursor.consumed += sum(span.length for span in step)
            cursor.done += len(step)

    def lease_tokens(self, rid: str, label: str) -> int:
        """The tokens the stream's prefix lease holds, 0 without one."""
        with self._lock:
            stream = self._streams.get(rid, {}).get(label)
            return stream.lease.end if stream is not None and stream.lease is not None else 0

    def converted(self, rid: str, label: str) -> bool:
        """Whether an admit took the stream's prefix lease onto the stream and no commit followed:
        a refused admit leaves the pages there, for the retry's probe to answer."""
        with self._lock:
            stream = self._streams.get(rid, {}).get(label)
            return stream is not None and stream.converted

    def admit_lease(self, rid: str, label: str, stream: CacheStream) -> None:
        """Make ``stream``'s lease the start of the stream, for the step about to write past it."""
        assert stream.span_cursor.probed == stream.span_cursor.done, (
            f"KV {self._name}: {rid}/{label} admits a walk its lease was never probed for, which would write over the "
            "pages the lease holds for it"
        )
        lease = stream.lease
        # the first group's whole pages, then past a cached image end the page it is copied onto
        copy = [] if lease.copy_page is None else [lease.copy_page]
        groups = [lease.groups[0] + copy, *lease.groups[1:]]
        self._convert(rid, stream, groups, lease.end)
        stream.stored_len = lease.end
        # they came out of the index, so they are already in it
        stream.chain.cursor = len(lease.groups[0])
        # A cached image end stays leased until `copy_image_ends` copies it on the step's stream.
        stream.lease = None
        if lease.image_page is not None:
            stream.lease = Lease(lease.end, [[] for _ in lease.groups], lease.image_page)
            self._image_ends.append((rid, stream))
        self._pool.release(rid, stream, lease.starts, windows=lease.starts)
        stream.converted = True
        self._pool.recount(rid)

    def take_published(
        self, rid: str, stream: CacheStream, published_len: int, rooted: list[bytes] | None,
    ) -> None:
        """Take what this cache already holds of a stream about to be read in.

        The pages a prefill rank published are often pages this rank wrote for
        an earlier request, and moving them again costs a transfer to arrive at
        bytes that are already here. Converted onto the stream rather than
        leased: the read is issued under this same lock, so nothing can come
        between the two.
        """
        if (
            self._index is None
            or not rooted
            or stream.stored_len
            or stream.offloaded
            or stream.chain is None
            # the probe's lease is converted at its walk's admit
            or stream.lease is not None
        ):
            return
        # never past what the other side published, and only whole pages
        matched = self._index.lookup(rooted)[:published_len // self._config.tokens_per_page]
        matched = self._retain_hit(rid, stream, matched)
        if not matched:
            return
        self._convert(rid, stream, [matched], len(matched) * self._config.tokens_per_page)
        stream.chain.cursor = len(matched)
        self._pool.recount(rid)

    def _convert(self, rid: str, stream: CacheStream, groups: list[list[int]], end: int) -> None:
        """Make ``groups``, each group's pages, the whole of a stream that has written nothing yet, as writing
        ``end`` tokens would have left it (`Lease`). The lent pages come off a guaranteed request's allotment, since
        no cut can release them now.

        Any pages the stream already holds are empty ones a refused admit left, so they are released.
        """
        empty = []
        for part, group, held in zip(stream.groups, self._groups, groups, strict=True):
            empty += part.page_indices.tolist()
            part.page_indices.assign(held)
            part.stored_len = len(held) * group.page_size
            if part is not stream:
                part.released = end - part.stored_len
        self._pool.release(rid, stream, empty, windows=())
        if rid in self._pool.guaranteed and rid in self._pool.allotments:
            self._pool.resize(rid, -len(stream.lent.intersection(groups[0])))
        self._planner.forget()

    def drop_lease(self, rid: str, stream: CacheStream, refund: bool = True) -> None:
        """Give back what the stream's lease still holds. The pages `admit_lease` converted are released with
        `page_indices`."""
        lease, stream.lease = stream.lease, None
        if lease is not None:
            self._pool.release(
                rid, stream, lease.pages(), refund,
                windows=[page for group in lease.groups[1:] for page in group] + lease.starts,
            )

    def awaits_image_end(self, streams: Iterable[CacheStream]) -> bool:
        """Whether one of ``streams`` holds a cached image end `copy_image_ends` hasn't copied."""
        return any(stream is pending for stream in streams for _, pending in self._image_ends)

    def copy_image_ends(self) -> None:
        """Copy each cached image end still under lease onto the page its stream writes next."""
        if not self._image_ends:
            return
        with self._lock:
            ends, self._image_ends = self._image_ends, []
            for rid, stream in ends:
                # a stream reset since its admit is no longer converted, and a lease it holds now is a later probe's
                if not stream.converted:
                    continue
                if stream.lease is not None and stream.stored_len:
                    whole, end = divmod(stream.stored_len, self._config.tokens_per_page)
                    self._kv_cache.copy_slots(stream.lease.image_page, stream.page_indices[whole], end)
                # no walk writes the cached image end, so releasing it also shrinks the allotment
                self.drop_lease(rid, stream, refund=False)
                self._pool.recount(rid)

    def file_pages(
        self, segment: Segment, stream: CacheStream, ctx: StepContext,
        touched: list[tuple[int, int]], span: int,
    ) -> None:
        """Offer every page this commit filled to the index. ``touched`` holds
        ``(index, end)`` for each span of the layout this commit wrote into.

        Only whole pages, because the tail is still being written into and a
        second owner would be reading bytes that are still moving. A dummy or
        padded row is left out: its pages hold whatever the capture wrote.
        """
        chain = stream.chain
        if (
            self._index is None
            or ctx.capture
            or not ctx.is_real_row(segment.request_id)
            or chain is None
        ):
            return
        walk = ctx.walk_of(segment.request_id) if ctx.request_walks else ctx.graph_walk
        walks = self._keyed_walks.get(segment.label)
        if walks is not None and walk not in walks:
            # another walk wrote this span (an edit's image, say), which the keys do not describe
            stream.chain = None
            return
        # what was here before this write, not after: a decode step can commit
        # before the token it writes is read back and counted
        if stream.released or stream.stored_len - span > chain.covered_len + self.run_lag:
            stream.chain = None
            return
        ended = None
        for index, end in touched:
            if index >= len(chain.spans):
                break
            span = chain.spans[index]
            if span.walk != walk:
                stream.chain = None
                return
            if end <= stream.stored_len and span.end_key is not None:
                ended = end, span.end_key
        filled = chain.pages_filled(stream.stored_len, self._config.tokens_per_page)
        if stream.retention is not None:
            filled = min(
                filled, stream.retention.protected_prefix // self._config.tokens_per_page
            )
        # the parent by key: after a lost race or a reload this stream holds a copy
        parent = (
            self._index.page_for(
                fingerprint(self.root, chain.keys[chain.cursor - 1])
            )
            if 0 < chain.cursor < filled else None
        )
        start, filed = chain.cursor, []
        while chain.cursor < filled:
            key = fingerprint(self.root, chain.keys[chain.cursor])
            page = stream.page_indices[chain.cursor]
            # Under a parent this stream holds only a copy of, `page` would keep that parent from being evicted
            # until this stream ends.
            held = chain.cursor > 0 and stream.page_indices[chain.cursor - 1] == parent
            inserted = self._index.insert(key, page, parent if held else None)
            if not inserted:
                # another request filled this page first and its copy is the
                # one the index names; ours stays private to this stream
                page = self._index.page_for(key)
            filed.append((key, page if inserted else None))
            parent = page
            chain.cursor += 1
        if filed and self._windows:
            self._index_window_pages(stream, start, filed)
        if ended is not None and not self._windows:
            self._cache_image_end(stream, chain, *ended)

    def _index_window_pages(self, stream: CacheStream, start: int, filed: list[tuple[bytes, int | None]]) -> None:
        """Offer the index each window page that ends on the first group's pages from ``start`` just filed, as
        ``(rooted key, indexed page or None)``, while the stream still holds it. Before the window's release this
        commit, which then leaves the index its owner. Each goes under the first-group page its last token is on
        when this stream filed it, else at the root so every TP rank builds the same tree regardless of that page's
        owner count."""
        page_size = self._config.tokens_per_page
        stop = start + len(filed)
        for g, group in self._windows:
            part = stream.group(g)
            first = part.released // group.page_size
            for i in range(start * page_size // group.page_size, stop * page_size // group.page_size):
                if not first <= i < first + len(part.page_indices):
                    # The window released it before its first-group page filled, so no hit needs it: a hit ends
                    # past that page, where the window has released it too.
                    continue
                key, parent = filed[self._ends_on(g, i) - start]
                self._index.insert(self._window_key(key, g, i), part.page_indices[i - first], parent)

    def _cache_image_end(self, stream: CacheStream, chain: PrefixChain, end: int, key: bytes) -> None:
        """Cache the page up to the image's end. When the text after the image changes,
        a repeat can still reuse it instead of running the walk again."""
        if self._world_size > 1 or self._config.lookahead:
            # Serving a cached image end takes a page on rank 0 alone, so the ranks' pages would differ. Where
            # entries read past their position the end's last entries read a token its key doesn't name.
            return
        page = end // self._config.tokens_per_page
        rooted = fingerprint(self.root, key)
        parent = self._index.page_for(fingerprint(self.root, chain.keys[page - 1])) if page else None
        if (page and parent is None) or self._index.page_for(rooted) is not None:
            return
        # only from free pages. A partial copy isn't worth evicting a full cached page for.
        copy = self._arena.acquire(1)
        if copy is None:
            logger.debug("KV %s: no free page for an image end, so it is not cached", self._name)
            return
        self._kv_cache.copy_slots(stream.page_indices[page], copy[0], end % self._config.tokens_per_page)
        self._index.insert(rooted, copy[0], parent)
        if self._host_writes is not None:
            self._host_writes.keep_off_host(rooted)
        # drop our reference, so the index is the page's one owner and can evict it
        self._arena.release(copy)
