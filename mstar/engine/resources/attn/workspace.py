"""FlashInfer's workspace: the scratch a plan reserves its split-KV partials in."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

import torch

from mstar.platforms import current_platform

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
# FlashInfer 0.7.6.post1's MLA wrapper sizes its fa2 and fa3 planners' two allocations before
# it plans and reports both at once, as a ValueError, once for each backend it tried. Under
# backend="auto" a short workspace only moves auto on to its next backend, and it raises when
# none can plan: on SM90 every candidate is fa3 or fa2, so this message comes back, but on
# SM100 auto may plan on trtllm-gen or CuTe DSL instead, and the workspace doesn't grow.
_MLA_SHORT = re.compile(r"\bfa[23] MLA needs (\d+) float workspace bytes for partial outputs and LSE")
# A plan makes at most two allocations here, a partial output and then its log-sum-exp (tmp_v
# and tmp_s, or partial_o and partial_lse), and each plan that runs short grows the workspace
# by the one that failed, so the third plan has room for both.
_PLANS = 3

# What FA2 prefill, the kernel that takes the most, sets aside per SM for an eager plan. It splits a step into at
# most two blocks an SM, and each keeps an fp32 partial output and log-sum-exp for 128 query rows, or for 64 at head
# dim 256 (0.7.6's ``scheduler.cuh``). cuDNN's plan doesn't report its scratch, about 1 MiB in all for up to 4,096
# segments.
_EAGER_BYTES_PER_SM = 2 * 128 * (128 + 1) * 4


def _mib(size: int) -> int:
    """``size`` rounded up to a whole MiB."""
    return -(-size // _MIB) * _MIB


def eager_bytes(device: torch.device, group: int = 1) -> int:
    """The most an eager plan takes on ``device``, however large its step, with ``group`` query heads per KV head."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 0
    if current_platform.is_rocm():
        # AMD's build sets aside a block's rows for each query head of the group, and splits a step into fewer
        # blocks when they don't fit
        sms *= group
    # 1 MiB more, for the rows a plan rounds up
    return _mib(_MIB + sms * _EAGER_BYTES_PER_SM)


def _float_shortfall(exc: Exception, have: int) -> tuple[str, int] | None:
    """(what ran short, the bytes the plan asks for in all) when ``exc`` is a plan short of
    a float workspace of ``have`` bytes."""
    match = _OVERFLOW.search(str(exc))
    if match is not None and match[1].endswith(_FLOAT_ALLOCATIONS):
        return f"{match[1]} ({match[2]} bytes)", have - int(match[3]) + int(match[2])
    asks = [int(need) for need in _MLA_SHORT.findall(str(exc))]
    if asks:
        return f"partial outputs and LSE ({max(asks)} bytes)", max(asks)
    return None


class Workspace:
    """A resource's FlashInfer float workspace, which its wrappers plan against through `plan`.

    One serves every label, slot and bucket. A plan only computes offsets into it, a ``run``
    leaves nothing in it for the next, and a resource's runs follow each other on one stream.

    It starts with room for any eager plan (`for_device`), and a captured one can need more. What
    that takes depends only on its bucket, so boot plans every bucket and the workspace grows to
    the largest. ``tensor`` keeps its identity, so every wrapper on it moves too. Once `seal`ed it
    can't grow, since a captured graph records its address. The page lists of the captured plans
    are kept and sealed with it (`page_list`).
    """

    __slots__ = ("tensor", "name", "sealed", "_page_lists")

    def __init__(self, tensor: torch.Tensor, name: str):
        self.tensor = tensor
        self.name = name
        self.sealed = False
        # key -> its page list, and the rows and the capacity of each bucket on it
        self._page_lists: dict[tuple, tuple[torch.Tensor, list[tuple[int, Callable[[], int]]]]] = {}

    @classmethod
    def for_device(cls, device: torch.device, name: str, group: int = 1) -> Workspace:
        """A workspace with room for any eager plan on ``device``, so that serving never grows it. An
        allocation that fails on one TP rank alone would hang the group."""
        return cls(torch.empty(eager_bytes(device, group), dtype=torch.uint8, device=device), name)

    def seal(self) -> None:
        """Fix the buffer and the page lists at their addresses, for the graphs about to be captured over them."""
        for pages, buckets in self._page_lists.values():
            # the pool may have grown since these buckets were sized
            self._fit(pages, buckets)
        self.sealed = True
        logger.info("FlashInfer workspace of %s: %d MiB", self.name, self.tensor.numel() // _MIB)

    def reserve(self, size: int) -> None:
        """Hold at least ``size`` bytes, for a kernel whose plan doesn't report its scratch."""
        if size > self.tensor.numel():
            self._grow(size)

    def plan(self, plan: Callable, *args, **kwargs):
        """``plan(*args, **kwargs)``. One that runs short of room grows this workspace to what
        it asks for, the bytes it had taken plus the allocation that failed, and runs again."""
        short_of = []
        while True:
            try:
                return plan(*args, **kwargs)
            except (RuntimeError, ValueError) as exc:
                shortfall = _float_shortfall(exc, self.tensor.numel())
                if shortfall is None:
                    raise
                what, asked = shortfall
                short_of.append(what)
                if len(short_of) == _PLANS:
                    why = f"{_PLANS} plans ran short, of {', '.join(short_of)}"
                    raise RuntimeError(self._short(asked, why)) from exc
                self._grow(asked, exc)

    def _grow(self, asked: int, cause: Exception | None = None) -> None:
        have = self.tensor.numel()
        if self.sealed:
            why = ("a captured graph can hold its address, so it can't grow. No bucket asked for this much at boot, "
                   "and `eager_bytes` should cover any eager plan")
            raise RuntimeError(self._short(asked, why)) from cause
        size = _mib(asked)
        device = self.tensor.device
        # allocate first, so that a failure leaves the plans made on the old buffer valid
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
            f"FlashInfer workspace {self.name} needs {asked} bytes ({_mib(asked) // _MIB} MiB) "
            f"and holds {self.tensor.numel()} bytes; {why}"
        )

    def page_list(self, key: tuple, rows: int, capacity: Callable[[], int]) -> torch.Tensor:
        """The buffer a captured plan of ``rows`` rows puts its page ids in: ``capacity()`` of them, and a sink page a
        row. Every plan at ``key`` shares it, so buckets may share a key only if one step uses it at a time and none of
        them skips a plan."""
        assert not self.sealed, f"a captured graph reads {key}'s page list, so it can't move"
        if key not in self._page_lists:
            self._page_lists[key] = torch.empty(0, dtype=torch.int32, device=self.tensor.device), []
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
