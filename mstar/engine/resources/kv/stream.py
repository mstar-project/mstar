"""What a paged KV cache keeps for each request's label: the stream's pages, the keys that name them, and the cached
prefix it holds."""

from concurrent.futures import Future
from dataclasses import dataclass, field

import torch

from mstar.engine.resources.base import CachedLease
from mstar.engine.resources.kv.arena import StreamPages
from mstar.engine.resources.kv.cache import GroupPages, held_pages
from mstar.engine.resources.kv.config import PrefixSpan, RetentionPolicy, step_end
from mstar.engine.resources.kv.keys import PageItem, page_items, page_key


@dataclass
class PrefixChain:
    """The keys that name a stream's pages, and how far the index holds them."""
    # one key per page of this stream's prompt, from the preprocess worker
    keys: list[bytes]
    # tokens not yet keyed: the prompt tail, then sampled ids, until a page fills
    unkeyed: list[int] | None
    # keys naming a whole page; the prompt's last key names a partial one until generation fills it
    keyed_pages: int
    # tokens the chain accounts for: its prompt, and every token sampled since
    covered_len: int
    # `spans` are the layout's keyed spans, one per write.
    # `unkeyed_items` are the items on the page `unkeyed` fills.
    spans: list[PrefixSpan]
    unkeyed_items: list[PageItem]
    # The prompt's keys hashed under the root, kept from whichever call hashes them first, so a repeated
    # probe hashes nothing.
    # `rooted` has one key per page.
    # `rooted_ends` has one key per image that ends inside a page, with the token the image ends at.
    rooted: list[bytes] | None = None
    rooted_ends: list[tuple[int, bytes]] | None = None
    # set once the copy from the host or the probe has looked the prompt up, so the copy is tried once
    looked_up: bool = False
    # how many of this stream's pages the index already holds
    cursor: int = 0
    # the parent of the first page's key (`KVReqConfig.prefix_root`)
    root: bytes = b""
    # set once this stream has been reported, so a request that is admitted
    # again (a refused admit, a second partition) is still one line
    reported: bool = False
    from_host: int = 0

    @classmethod
    def seed(
        cls, keys: list[bytes], tail: list[int], spans: list[PrefixSpan], page_size: int,
        root: bytes = b"",
    ) -> "PrefixChain":
        total = sum(span.length for span in spans)
        whole = total // page_size
        items = page_items(((span.length, span.digest) for span in spans), page_size)
        # a pool whose entries read past their position names fewer pages than the prompt fills (`page_names`)
        return cls(
            keys=list(keys), unkeyed=tail, keyed_pages=min(whole, len(keys)), covered_len=total,
            spans=list(spans), unkeyed_items=items.get(whole, []), root=root,
        )

    def extend(self, tokens: list[int], page_size: int) -> None:
        self.unkeyed.extend(tokens)
        self.covered_len += len(tokens)
        # Every item on the prompt's partial page ends there, so it takes length - offset of the page's tokens.
        room = page_size - sum(item.length - item.offset for item in self.unkeyed_items)
        while len(self.unkeyed) >= room:
            whole = self.keyed_pages
            key = page_key(
                self.keys[whole - 1] if whole else self.root,
                self.unkeyed[:room], self.unkeyed_items,
            )
            # overwrites the partial key the prompt left here, if any
            if whole < len(self.keys):
                self.keys[whole] = key
            else:
                self.keys.append(key)
            self.keyed_pages = whole + 1
            del self.unkeyed[:room]
            self.unkeyed_items = []
            room = page_size

    def pages_filled(self, stored_len: int, page_size: int) -> int:
        return min(stored_len // page_size, self.keyed_pages)


@dataclass
class SpanCursor:
    """How far a stream is through its request's layout."""
    spans: tuple[PrefixSpan, ...]
    # `done` counts the spans the stream holds, whether written, read in or served from the cache.
    # `consumed` counts the tokens of those spans.
    # `probed` is the span the latest probe answered for, and `custom_positions` whether that
    # probe's row places its own positions (`custom_pos_ids`).
    done: int = 0
    consumed: int = 0
    probed: int | None = None
    custom_positions: bool = False

    def next_step(self, walk: str) -> tuple[PrefixSpan, ...]:
        """The spans from ``done`` on that one step of ``walk`` writes (`step_end`), none when the next span
        is another walk's. A span that opens no step is of the walk of the span before it, which
        ``LabelLayout.row`` checks, so a step never ends early at a change of walk."""
        if self.done == len(self.spans) or self.spans[self.done].walk != walk:
            return ()
        return self.spans[self.done:step_end(self.spans, self.done)]

    def advance(self, start: int, end: int) -> list[tuple[int, int]]:
        """Return ``(index, end)`` for each span a write over ``[start, end)`` touched. A span
        before ``start`` that a probe served or a retrieve read in is passed, not touched."""
        touched = []
        while self.done < len(self.spans) and self.consumed < end:
            span_end = self.consumed + self.spans[self.done].length
            if span_end > start:
                touched.append((self.done, span_end))
            if end < span_end:
                break
            self.consumed = span_end
            self.done += 1
        return touched


@dataclass(slots=True)
class Lease(CachedLease):
    """The cached pages the index matched for a stream and holds for it, from the probe until `PrefixCache.admit_lease`
    makes them the stream's own."""
    # `end` is the tokens the hit covers.
    # `groups` holds, for each group of the pool, the whole pages a stream holds once it has written those tokens
    #   (`PrefixCache._held_at`).
    # `image_page` and `copy_page` are for a hit that ends at a cached image end, inside a page: the cached partial
    #   page, and the page it is copied onto. Only a pool of one group has them. After `admit_lease` the lease holds
    #   `image_page` alone, until `PrefixCache.copy_image_ends` has copied it.
    # `starts` holds the window pages kept at the start of each later walk under `end` (`PrefixCache._start_pages`).
    # `lent` is set in the lease rank 0 sends: the first group's pages that take no room there (`CacheStream.lent`), so
    #   that each follower counts them alike.
    end: int
    groups: list[list[int]]
    image_page: int | None = None
    copy_page: int | None = None
    starts: list[int] = field(default_factory=list)
    lent: list[int] = field(default_factory=list)

    def pages(self) -> list[int]:
        """Every page it holds: each group's, its image end's, then those at its walk starts."""
        image = (page for page in (self.image_page, self.copy_page) if page is not None)
        return [*(page for group in self.groups for page in group), *image, *self.starts]


@dataclass(slots=True)
class CacheStream:
    """(request, label) cache stream metadata. Slotted: the arena's passes
    over a step's rows (`PageArena.admit_rows` and the like) read and move
    ``stored_len``, ``generation``, ``step_in_flight`` and ``offloaded``."""
    # its list in the manager's `PageArena` (no default: a plan reads it from
    # there by id), read like a list; replace it with `.assign`, never by
    # assigning a list
    page_indices: StreamPages
    stored_len: int = 0
    position: int = 0
    # tokens compacted out of the front by `KVManager.release_oldest` so far;
    # the stream's committed content is then `[0, protected_prefix) + the newest
    # (stored_len - protected_prefix)` tokens of what was written
    released: int = 0
    # the first `protected_prefix` committed tokens (a text prefix, say) are
    # never released; set once, after they commit (`KVManager.protect_prefix`)
    protected_prefix: int = 0
    # the policy the stream's layout keeps, from the commit that reaches
    # its prefix: the index caps at its prefix, `reset` clears it
    retention: RetentionPolicy | None = None
    read_pending: bool = False
    read_future: Future | None = None
    # a failed retrieve, latched: the future is consumed once, but every later
    # readiness check has to keep reporting the stream as unusable
    read_error: BaseException | None = None
    # what a client may see of it (no server paths or internal text)
    read_error_text: str = ""
    # None while the stream is unkeyed, and once its keys stop describing it
    chain: PrefixChain | None = None
    # what the index matched for this stream and is holding for it
    lease: Lease | None = None
    # pages held for this stream's probe until its copy from the host lands
    hold: list[int] | None = None
    # set at conversion, cleared at `commit`, so a refused admit's re-probe answers the same
    converted: bool = False
    offloaded: bool = False
    # General mutation epoch used by plans and offload claims. Appends move it.
    generation: int = 0
    # Logical-content epoch exported to remote readers. Unlike generation, an
    # append does not move it; rewinds and whole-stream replacements do.
    reset_generation: int = 0
    # Last remote logical-content epoch this cache observed. None keeps
    # transfer descriptors from before reset_generation compatible.
    remote_reset_generation: int | None = None

    # set from a successful admit until commit: an admitted step already holds
    # addressing into these pages, so an offload in that window must not claim
    # them. read by `KVManager._claim_for_offload`
    step_in_flight: bool = False
    footprint: int | None = None
    span_cursor: SpanCursor | None = None
    # The first group's pages taken from the index while not evictable, because another request held the page or
    # a page below it. A lent page takes no room, so it doesn't count against the allotment. A window's pages are
    # never lent (`Pool.shared`).
    lent: set[int] = field(default_factory=set)
    # kept only under `kv.manager._DEBUG_ASSERTS`
    peak: int = 0
    host_copy: "HostCopy | None" = None
    # Its pages in each group of the pool past the first (`PagedKVConfig.groups`), the same
    # tokens in that group's layers and pages (`KVManager._new_stream`). It holds the first
    # group's itself, so that a pool of one group pays nothing for groups.
    later: "tuple[GroupPages, ...]" = field(default=(), repr=False, compare=False)

    @property
    def groups(self) -> "tuple[CacheStream | GroupPages, ...]":
        """Its pages in each group: itself, then `later`. Not a field, which would make every
        stream a reference cycle."""
        return (self, *self.later)

    def group(self, g: int) -> "CacheStream | GroupPages":
        """Its pages in group ``g``, without building `groups`, for the paths run per row."""
        return self.later[g - 1] if g else self

    def pages(self) -> list[int]:
        """Every page it holds, in each group."""
        return held_pages(self.groups) if self.later else self.page_indices

    def leased(self) -> list[int]:
        """Every page its lease holds."""
        return [] if self.lease is None else self.lease.pages()

    def num_held(self) -> int:
        """How many pages it has, with its lease's and those held for its copy from the host."""
        return len(self.pages()) + len(self.leased()) + len(self.hold or ())

    def restore(self, groups: "tuple[GroupPages, ...]") -> None:
        """Take back each group's pages and lengths from a copy (`on_pages`), as a reload does."""
        for part, back in zip(self.groups, groups, strict=True):
            part.page_indices.assign(back.page_indices)
            part.stored_len, part.released = back.stored_len, back.released

    def free_lists(self) -> None:
        """Drop its page list in each group from the arena, once its pages are released."""
        for part in self.groups:
            part.page_indices.free()

    def reset(self, freed: bool=False, *, content_reset: bool=True):
        self.stored_len = 0
        self.position = 0
        self.released = 0
        self.protected_prefix = 0
        self.retention = None
        self.generation += 1
        if content_reset:
            self.reset_generation += 1
            self.remote_reset_generation = None
        self.step_in_flight = False

        if freed:
            self.page_indices.clear()
        for part in self.later:
            part.stored_len = part.released = 0
            part.generation += 1
            if freed:
                part.page_indices.clear()

    def forget_chain(self):
        """Drop what the chain knows of this stream, and its place in the layout, for a run that starts over.

        Not part of `reset`, which an offload calls too: a reload brings the
        same tokens back, so the chain that describes them has to survive it.
        """
        self.chain = None
        if self.span_cursor is not None:
            self.span_cursor = SpanCursor(self.span_cursor.spans)


@dataclass
class HostCopy:
    """A copy from the host for a readiness check, not yet seen to land.

    No `sync()` follows this copy, as one follows a reload's, so ``pages`` enter
    the index under ``keys`` only once ``event`` completes. Until then the record
    holds a reference on ``pages`` and ``host_pages``.

    ``states`` maps the name of each recurrent state in the copy to its pages, the last of ``pages``. They enter the
    index under ``state_at``, the key of the KV page they end on.
    """
    event: torch.cuda.Event | None
    pages: list[int]
    keys: list[bytes]
    parent: bytes | None
    host_pages: list[int]
    # the host page each of ``pages`` is copied from
    source: list[int]
    rid: str
    stream: CacheStream
    states: dict[bytes, list[int]] = field(default_factory=dict)
    state_at: bytes | None = None
    landed: bool = False


LabelToStream = dict[str, CacheStream]
