"""Where a step writes its tokens: each new token's page in the pool, and its slot in the page."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mstar.engine.resources.kv.plan import SINK_PAGE, KVPlanOutput, PagedIndptrs
from mstar.engine.resources.step import SlotLease
from mstar.utils.h2d import PinnedStager

try:  # rust/src/kv_plan.rs; an older build has none
    from mstar_rust import kv_packed_addressing as _rust_packed_addressing
except ImportError:
    _rust_packed_addressing = None

if TYPE_CHECKING:
    from mstar.engine.resources.context_parallel import ContextParallel


@dataclass
class KVPlanState:
    token_to_page: torch.Tensor
    token_to_cache: torch.Tensor
    total_tokens: int | None = None
    # an eager-write state a pre-plan built on its own stream: the writer waits
    # on it (the replay's plan-done wait comes after an eager write)
    ready: Any = None
    # a captured state: both arrays as one buffer (``token_to_page`` then
    # ``token_to_cache``), staged in one copy, and the slot's buffer it is a
    # view of (``WriteAddressing``)
    staging: torch.Tensor | None = None
    slot_buffer: "_SlotBuffer | None" = None


class _SlotBuffer:
    """A slot and label's captured write addressing, which every capture
    length's state views: the device buffer, and how many of its leading
    elements are known to be zero. ``SINK_PAGE`` is 0, so a step that writes
    nothing needs its length's ``2 * capture_len`` prefix zero, whatever the
    length; once the whole buffer is, such a step needs no copy at all."""

    __slots__ = ("buffer", "zero_prefix")

    def __init__(self, buffer: torch.Tensor) -> None:
        self.buffer = buffer
        self.zero_prefix = buffer.numel()  # allocated zeroed


class WriteAddressing:
    """Builds the write addressing of a pool's steps on the device.

    A captured graph reads the same buffers on every replay, so a step on a replay slot stages its addressing into
    that slot's. An eager step's goes into new tensors."""

    def __init__(self, page_sizes: Sequence[int], device: torch.device, placement: "ContextParallel | None"):
        self._page_sizes = page_sizes  # by group
        self._device = device
        self._placement = placement
        # The longest bucket captured against this pool. A buffer is this long when built, so one serves every bucket
        # of its slot.
        self._max_tokens = 0
        # All three are keyed by replay slot and (label, group): the device buffers, the views of them by capture
        # length, and the plan output each was last staged from.
        self._buffers: dict[tuple[int, tuple[str, int]], _SlotBuffer] = {}
        self._states: dict[tuple[int, tuple[str, int], int], KVPlanState] = {}
        self._staged: dict[tuple[int, tuple[str, int]], KVPlanOutput] = {}
        self._stager = PinnedStager(torch.long)
        self._empty: torch.Tensor | None = None

    def reserve(self, num_tokens: int) -> None:
        """Build every later buffer with room for a bucket of ``num_tokens``."""
        self._max_tokens = max(self._max_tokens, num_tokens)

    def build(
        self, outputs: Mapping[str, KVPlanOutput], group: int, lease: SlotLease | None, *, fence: bool = False,
    ) -> dict[tuple[str, int], KVPlanState]:
        """The addressing of each plan label's writes in ``group``, staged into ``lease``'s buffers, or in new tensors
        without one. A buffer already staged from the same plan is left as it is. ``fence`` puts an event on each
        label's, for a writer on another stream to wait on."""
        page_size = self._page_sizes[group]
        # the placement stripes the first group alone; a window group is whole on every partner
        placement = self._placement if group == 0 else None
        states = {}
        for plan_label, out in outputs.items():
            label = (plan_label, group)
            captured = None if lease is None else self.captured_state(lease.slot, label, lease.bucket.num_tokens)
            if captured is not None and self._staged.get((lease.slot, label)) is out:
                states[label] = captured
                continue
            # computed on the host and sent over in one page-locked copy. Unpacking the indptrs on the device takes
            # four copies and a dozen small kernels, beside a live graph when the step is pre-planned.
            pages, offsets = _locate(out, page_size)
            total = len(pages)
            if placement is not None and total:
                pages, offsets = placement.write_slots(pages, offsets)
            if captured is not None:
                state = self._stage(captured, pages, offsets)
                self._staged[lease.slot, label] = out
            elif total:
                host = np.empty(2 * total, np.int64)
                host[:total], host[total:] = pages, offsets
                both = torch.empty(2 * total, dtype=torch.long, device=self._device)
                self._stager.copy_(both, host)
                state = KVPlanState(token_to_page=both[:total], token_to_cache=both[total:], total_tokens=total)
            else:
                if self._empty is None:
                    self._empty = torch.empty(0, dtype=torch.long, device=self._device)
                state = KVPlanState(token_to_page=self._empty, token_to_cache=self._empty, total_tokens=0)
            if fence and state.token_to_page.is_cuda:
                state.ready = torch.cuda.Event()
                state.ready.record()
            states[label] = state
        return states

    def captured_state(self, slot: int, label: tuple[str, int], capture_len: int) -> KVPlanState:
        """The captured write addressing of a slot's ``capture_len``-token
        buckets. A slot and label keep one buffer: each length's state is its
        first ``2 * capture_len`` slots, the pages then the offsets, so a step
        stages both in one copy. Only one step uses a slot at a time."""
        state = self._states.get((slot, label, capture_len))
        if state is None:
            if capture_len > self._max_tokens:
                raise ValueError(
                    f"a {capture_len}-token bucket is past the captured buffers' {self._max_tokens} tokens"
                )
            base = self._buffers.get((slot, label))
            if base is None:
                base = self._buffers[(slot, label)] = _SlotBuffer(
                    torch.zeros(2 * self._max_tokens, dtype=torch.long, device=self._device),
                )
            if 2 * capture_len > base.buffer.numel():
                # sized by an earlier, shorter `build_accelerator_graph_buffers`
                raise ValueError(
                    f"a {capture_len}-token bucket is past slot {slot}'s "
                    f"{base.buffer.numel() // 2}-token buffer"
                )
            # no fill here: only the stager writes the buffer, and every
            # replay is staged first
            both = base.buffer[:2 * capture_len]
            state = self._states[(slot, label, capture_len)] = KVPlanState(
                token_to_page=both[:capture_len], token_to_cache=both[capture_len:],
                staging=both, slot_buffer=base,
            )
        return state

    def _stage(self, state: KVPlanState, pages: Sequence[int], offsets: Sequence[int]) -> KVPlanState:
        """Stage a step's write addressing into a captured state: its tokens'
        pages and offsets, the rest SINK_PAGE / 0 (the slots the graph scatters
        beyond the real tokens, else they hit another request's KV). One copy,
        and none for a step that writes nothing into a buffer already zero
        there (a decoder's read of a context label it wrote eagerly)."""
        capture_len = state.token_to_page.shape[0]
        n = len(pages)
        if n > capture_len:
            raise ValueError(f"{n} tokens staged into a {capture_len}-token bucket")
        state.total_tokens = n
        slot_buffer = state.slot_buffer
        if n == 0:
            if slot_buffer.zero_prefix < 2 * capture_len:
                self._stager.copy_(state.staging, (), pad_value=0)
                slot_buffer.zero_prefix = 2 * capture_len
            return state
        host = np.empty(2 * capture_len, np.int64)
        host[:n] = pages
        host[n:capture_len] = SINK_PAGE
        host[capture_len:capture_len + n] = offsets
        host[capture_len + n:] = 0
        self._stager.copy_(state.staging, host)
        slot_buffer.zero_prefix = 0
        return state

    def forget(self, slot: int, label: tuple[str, int]) -> None:
        """Forget what the slot's buffer holds, so the next step stages it again."""
        self._staged.pop((slot, label), None)


def _locate(out: KVPlanOutput, page_size: int) -> tuple[Sequence[int], Sequence[int]]:
    if not out.is_decode:
        both = _packed_addressing(out.cpu_indptrs, page_size)
        return both[:len(both) // 2], both[len(both) // 2:]
    if out.decode_pages is not None:
        # a plan built from columns hands its locations. Reading ``views`` would build them eagerly.
        return out.decode_pages, out.decode_offsets
    # Off the stream's page count, not its logical length: that is what
    # `build_paged_indptrs` hands attention, so a stream holding more pages
    # than its length needs stays self-consistent.
    return (
        [view.page_idxs[-1] for view in out.views],
        [(view.last_page_len(page_size) or page_size) - 1 for view in out.views],
    )


def _packed_addressing(indptrs: PagedIndptrs, page_size: int) -> np.ndarray:
    """Each new token's page, then each one's offset in it (``2 * n``
    int64), from the plan's host indptrs: tokens are appended after each
    row's stored length. One Rust call when the extension has it."""
    qo = indptrs.qo_indptr.numpy()
    total = int(qo[-1])
    both = np.empty(2 * total, np.int64)
    if not total:
        # every row reads without writing (a zero-span context label)
        return both
    if _rust_packed_addressing is not None:
        _rust_packed_addressing(
            qo, indptrs.paged_kv_indptr.numpy(), indptrs.paged_kv_indices.numpy(),
            indptrs.paged_kv_last_page_len.numpy(), page_size, both,
        )
        return both
    kvp = indptrs.paged_kv_indptr.numpy()
    spans = np.diff(qo)
    seg = np.repeat(np.arange(len(spans)), spans)
    # each token's position in its stream, after the append
    last = indptrs.paged_kv_last_page_len.numpy()
    kv_after = (np.diff(kvp) - 1) * page_size + last
    # a writing row must hold its tokens in its own pages: a negative page
    # would wrap in numpy and address another row's page
    live = spans > 0
    if not ((kv_after[live] >= spans[live]) & (last[live] <= page_size)).all():
        raise RuntimeError(
            "KV packed plan: a row writes past its own pages "
            f"(spans {spans.tolist()}, kv indptr {kvp.tolist()}, last page lens {last.tolist()})"
        )
    pos = (kv_after - spans - qo[:-1])[seg] + np.arange(total)
    page, both[total:] = np.divmod(pos, page_size)
    both[:total] = indptrs.paged_kv_indices.numpy()[kvp[:-1][seg] + page]
    return both
