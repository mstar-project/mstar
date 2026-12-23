"""FlashInfer's workspaces: the scratch a plan reserves its split-KV partials in."""

import logging
import re
from collections.abc import Callable
from functools import cached_property

import torch

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024

# How a plan reports a short workspace. The paged wrappers can also be asked ahead of a plan
# (`workspace_size`) but the ragged one can't, so this is the report every wrapper shares. A
# FlashInfer that words it differently fails loudly with its own message (`Workspace.plan`).
_OVERFLOW = re.compile(
    r"Buffer overflow when allocating memory for (\w+) with size (\d+) "
    r"and alignment \d+, but only (\d+) bytes available"
)
# What a plan takes from the workspace we pass. The rest of its allocations are in the int
# workspace FlashInfer allocates itself, far larger than a plan's indices.
_FLOAT_ALLOCATIONS = ("tmp_v", "tmp_s", "partial_o", "partial_lse")
# A plan makes at most two allocations here, a partial output and then its log-sum-exp (tmp_v
# and tmp_s, or partial_o and partial_lse), and each plan that runs short grows the workspace
# by the one that failed, so the third plan has room for both.
_PLANS = 3


def _float_overflow(exc: RuntimeError) -> tuple[str, int, int] | None:
    """(allocation, its bytes, the bytes left) when ``exc`` is a plan short of float workspace."""
    match = _OVERFLOW.search(str(exc))
    if match is None or not match[1].endswith(_FLOAT_ALLOCATIONS):
        return None
    return match[1], int(match[2]), int(match[3])


class Workspace:
    """One FlashInfer float workspace, which wrappers plan against through `plan`.

    What a plan needs depends on its rows, segments and heads and on the GPU's SM count, and
    under a graph it is the same for every plan of a wrapper. So a workspace starts small and
    a plan that overflows it grows it. ``tensor`` keeps its identity across that, so every
    wrapper on it moves too, to one buffer as large as the largest plan made on it.

    A captured graph records the buffer's address, so once `seal`ed it can't grow, and a plan
    that doesn't fit raises what it asked for.
    """

    __slots__ = ("tensor", "name", "sealed")

    def __init__(self, tensor: torch.Tensor, name: str):
        self.tensor = tensor
        self.name = name
        self.sealed = False

    def seal(self) -> None:
        self.sealed = True

    def reserve(self, size: int) -> None:
        """Hold at least ``size`` bytes, for a kernel whose plan doesn't report its scratch."""
        if size > self.tensor.numel():
            self._grow(size)

    def plan(self, plan: Callable, *args, **kwargs):
        """``plan(*args, **kwargs)``. One that runs short of room grows this workspace to the
        bytes it had taken plus the allocation that failed, and runs again."""
        short_of = []
        while True:
            try:
                return plan(*args, **kwargs)
            except RuntimeError as exc:
                overflow = _float_overflow(exc)
                if overflow is None:
                    raise
                allocation, size, left = overflow
                asked = self.tensor.numel() - left + size
                short_of.append(f"{allocation} ({size} bytes)")
                if len(short_of) == _PLANS:
                    why = f"{_PLANS} plans ran short, of {', '.join(short_of)}"
                    raise RuntimeError(self._short(asked, why)) from exc
                self._grow(asked, exc)

    def _grow(self, asked: int, cause: RuntimeError | None = None) -> None:
        have = self.tensor.numel()
        if self.sealed:
            why = ("a captured graph can hold its address, so it can't grow. Boot plans every bucket before it "
                   "captures any, and none asked for this much")
            raise RuntimeError(self._short(asked, why)) from cause
        size = -(-asked // _MIB) * _MIB
        device = self.tensor.device
        # allocated before the old buffer goes, so the plans made on that one stay valid if this fails
        try:
            grown = torch.empty(size, dtype=torch.uint8, device=device)
        except torch.cuda.OutOfMemoryError as oom:
            raise RuntimeError(self._short(asked, f"the GPU has no room to grow it: {oom}")) from cause
        if device.type == "cuda":
            # any kernel still reading the old buffer is done before its memory goes back to the allocator
            torch.cuda.synchronize(device)
        self.tensor.data = grown
        logger.info(
            "FlashInfer workspace %s: %d -> %d MiB, to hold %d bytes",
            self.name, have // _MIB, size // _MIB, asked,
        )

    def _short(self, asked: int, why: str) -> str:
        return (
            f"FlashInfer workspace {self.name} needs {asked} bytes ({-(-asked // _MIB)} MiB) "
            f"and holds {self.tensor.numel()} bytes; {why}"
        )


class Workspaces:
    """A resource's two workspaces: ``graph`` for the wrappers graphs are captured over, and
    ``eager`` for the rest, which starts on ``graph``'s buffer and takes its own when it grows.

    Each serves every label, slot and bucket. A plan only computes offsets into it, a
    ``run`` leaves nothing in it for the next, and a resource's runs follow each other on one
    stream.
    """

    def __init__(self, device: torch.device, owner: str = "attention"):
        self._device = device
        self._owner = owner
        # key -> its page list, and the rows and the capacity of each bucket on it
        self._page_lists: dict[tuple, tuple[torch.Tensor, list[tuple[int, Callable[[], int]]]]] = {}

    @cached_property
    def graph(self) -> Workspace:
        return Workspace(torch.empty(_MIB, dtype=torch.uint8, device=self._device), f"{self._owner}/graph")

    @cached_property
    def eager(self) -> Workspace:
        # a tensor of its own over `graph`'s buffer, so that growing it leaves `graph` in place
        return Workspace(self.graph.tensor.data, f"{self._owner}/eager")

    def page_list(self, key: tuple, rows: int, capacity: Callable[[], int]) -> torch.Tensor:
        """The buffer a captured plan of ``rows`` rows puts its page ids in: ``capacity()`` of them, and a sink page a
        row. Every plan at ``key`` shares it, so buckets may share a key only if one step uses it at a time and none of
        them skips a plan."""
        assert not self.graph.sealed, f"a captured graph reads {key}'s page list, so it can't move"
        if key not in self._page_lists:
            self._page_lists[key] = torch.empty(0, dtype=torch.int32, device=self._device), []
        pages, buckets = self._page_lists[key]
        buckets.append((rows, capacity))
        self._fit(pages, buckets)
        return pages

    @staticmethod
    def _fit(pages: torch.Tensor, buckets: list[tuple[int, Callable[[], int]]]) -> None:
        size = max(capacity() + rows for rows, capacity in buckets)
        if size > pages.numel():
            pages.data = pages.new_zeros(size)

    @property
    def page_list_rows(self) -> int:
        """How many ids longer the lists get for each page the pool gains, one a row. An upper bound where the pool
        keeps a window."""
        return sum(max(rows for rows, _ in buckets) for _, buckets in self._page_lists.values())

    def seal(self) -> None:
        """Fix ``graph`` and the page lists at their addresses, for the graphs about to be captured over them."""
        for pages, buckets in self._page_lists.values():
            # the pool may have grown since these buckets were sized
            self._fit(pages, buckets)
        self.graph.seal()
        logger.info("FlashInfer workspace of %s: %d MiB", self._owner, self.graph.tensor.numel() // _MIB)
