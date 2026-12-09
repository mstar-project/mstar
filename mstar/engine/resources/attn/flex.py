"""Attention over a ring KV cache, through a compiled ``flex_attention``.

The visibility of a ring cannot be expressed as a sequence length: the slots a
step may read are scattered across a fixed buffer that is overwritten in place,
so there is no prefix to pass a kernel. FlexAttention's ``BlockMask`` names the
readable KV blocks directly, which is what makes the ring expressible at all.

The mask this builds is query-uniform and full-blocks-only — every query block
sees the same KV blocks, and a visible block is wholly visible — because writes
are whole frames of tokens. That is what makes "capacity must be a multiple of
128" a real constraint here rather than a convenience.
"""

import logging
import os

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import (
    _DEFAULT_SPARSE_BLOCK_SIZE,
    BlockMask,
    flex_attention,
)

from mstar.engine.resources.attn.base import AttentionManager
from mstar.engine.resources.attn.config import AttentionStep, refuse_context_only
from mstar.engine.resources.base import CGSlotSpec
from mstar.engine.resources.kv.config import KVConfig
from mstar.engine.resources.kv.ring.manager import RingPlan
from mstar.engine.resources.step import StepContext

__all__ = ["FlexAttentionManager", "flex_attention_masked", "make_block_mask"]

logger = logging.getLogger(__name__)

# Torch passes FLASH the sparse block size from 2.11; flash-attn-4 cannot infer
# it for every shape and raises during capture on older torch.
_FLASH_MIN_TORCH = "2.11"
_ALLOWED_FLEX_BACKENDS = ("TRITON", "FLASH")


def _flash_unavailable_reason() -> str | None:
    """Why FLASH cannot run in this environment, or None if it can."""
    if torch.__version__ < _FLASH_MIN_TORCH:  # TorchVersion compares as a version
        return f"torch {torch.__version__} < {_FLASH_MIN_TORCH}"
    try:
        import flash_attn.cute  # noqa: F401
    except Exception as exc:  # a broken install raises more than ImportError
        return f"flash-attn-4 (flash_attn.cute) is not importable: {exc!r}"
    return None


def _resolve_flex_backend() -> str:
    """Read once at import. Unset defaults to FLASH and falls back to TRITON,
    bit-for-bit the previous kernel, when FLASH cannot run; an explicit FLASH
    fails instead. See docs/mintlify/installation.mdx#flash-attn-4-waypoint-fa3-sm90-kernel
    for installing flash-attn-4."""
    requested = os.environ.get("MSTAR_FLEX_BACKEND")
    if requested is not None and requested not in _ALLOWED_FLEX_BACKENDS:
        raise ValueError(
            f"MSTAR_FLEX_BACKEND must be one of {_ALLOWED_FLEX_BACKENDS}, got {requested!r}"
        )
    if requested == "TRITON":
        return "TRITON"
    reason = _flash_unavailable_reason()
    if reason is None:
        return "FLASH"
    if requested == "FLASH":
        raise RuntimeError(f"MSTAR_FLEX_BACKEND=FLASH but {reason}")
    logger.warning("flex attention: falling back to TRITON (%s)", reason)
    return "TRITON"


_FLEX_BACKEND = _resolve_flex_backend()


# CORRECTNESS, not speed. Our BlockMask's `mask_mod` is a no-op, so visibility
# lives entirely in the block index lists. The compiled kernel iterates those;
# eager flex evaluates `mask_mod` instead, so it reads every unwritten ring slot
# as zero K/V (measured: eager 2.7e-01 vs compiled 1.2e-07 from a masked-dense
# reference, and nothing raises). So the compile is pinned here, not left to
# `WaypointConfig.compile_dit`.


# FLASH needs a non-trivial `mask_mod`, unlike the TRITON rollback path above.
# `from_kv_blocks(..., mask_mod=None)` substitutes `noop_mask`,
# whose traced graph is a shapeless `aten.full` -- `is_trivial_mask_graph`
# (torch/_inductor/kernel/flex/flex_flash_attention.py:205-216) treats exactly
# that graph as "no block mask" and sets `needs_block_mask=False` (line 394),
# so the FLASH template attends densely over the whole KV instead of the
# visible blocks -> wrong output.
def _flash_mask_mod(b, h, q_idx, kv_idx):
    return kv_idx >= 0


_MASK_MOD = _flash_mask_mod if _FLEX_BACKEND == "FLASH" else None
_FLASH_KERNEL_OPTIONS = {"BACKEND": "FLASH"}


def _flash_flex_attention(q, k, v, *, block_mask, enable_gqa):
    # Batching hands this a ring k/v at batch 1 alongside q (and the
    # BlockMask) at batch B. TRITON broadcasts Bkv=1 over Bq natively
    # but FLASH's flash_attn.cute path does not.
    if k.size(0) == 1 and q.size(0) > 1:
        k = k.expand(q.size(0), *k.shape[1:])
        v = v.expand(q.size(0), *v.shape[1:])
    return flex_attention(
        q, k, v, block_mask=block_mask, enable_gqa=enable_gqa,
        kernel_options=_FLASH_KERNEL_OPTIONS,
    )


flex_attention_masked = torch.compile(
    _flash_flex_attention if _FLEX_BACKEND == "FLASH" else flex_attention,
    dynamic=False,
)


def make_block_mask(q_len: int, kv_len: int, written: Tensor) -> BlockMask:
    """Build the query-uniform, full-blocks-only ``BlockMask`` over ``written``.

    ``written`` is ``[kv_len]`` bool, True where the ring holds valid KV. Both
    lengths must be exact multiples of the 128-token sparse block size and
    ``written`` must be block-aligned -- both hold because writes are whole
    frames of 512 (or 128) tokens.

    Two properties are load-bearing. Every query block sees the same KV blocks,
    so the ``[1, 1, 1, num_kv_blocks]`` row broadcasts over query blocks and
    ``compute_q_blocks=False`` is safe. And every visible block is *full*
    (no partial blocks at all), because frame-granular writes
    mean "any token in the block is written" and "all of them are" coincide.
    """
    block_size = _DEFAULT_SPARSE_BLOCK_SIZE

    if not torch.compiler.is_compiling():
        torch._check(
            q_len % block_size == 0,
            lambda: f"q_len ({q_len}) must be a multiple of block size ({block_size})",
        )
        torch._check(
            kv_len % block_size == 0,
            lambda: f"kv_len ({kv_len}) must be a multiple of block size ({block_size})",
        )

    q_blocks = q_len // block_size
    kv_blocks = kv_len // block_size

    written_blocks = written.view(kv_blocks, block_size)
    block_any = written_blocks.any(-1)
    if not torch.compiler.is_compiling():
        assert torch.equal(block_any, written_blocks.all(-1)), "written must be block-aligned"

    # Reduce and sort the single 1D KV-block row before expanding across query
    # blocks: avoids redundant q_blocks-way sum/sort work and keeps argsort on
    # a contiguous 1D tensor (torch's ROCm GPU sort rejects stride-0 inputs).
    row_num_blocks = block_any.sum(dtype=torch.int32)
    full_kv_num_blocks = row_num_blocks.view(1, 1, 1).expand(1, 1, q_blocks).contiguous()
    # Stable descending argsort: the visited list is this truncated to
    # full_kv_num_blocks, so unwritten blocks sort to the tail and are never
    # read. That is exactly why compacting the global ring is bit-exact.
    row_kv_indices = block_any.argsort(dim=-1, descending=True, stable=True).to(torch.int32)
    full_kv_indices = (
        row_kv_indices.view(1, 1, 1, kv_blocks)
        .expand(1, 1, q_blocks, kv_blocks)
        .contiguous()
    )

    # No partial blocks at all -- these two exist only to satisfy the signature.
    kv_num_blocks = torch.zeros(
        (1, 1, q_blocks), dtype=torch.int32, device=written.device
    )
    kv_indices = torch.zeros(
        (1, 1, q_blocks, kv_blocks), dtype=torch.int32, device=written.device
    )

    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=block_size,
        mask_mod=_MASK_MOD,
        seq_lengths=(q_len, kv_len),
        compute_q_blocks=False,
    )


def _empty_block_mask(q_len: int, kv_len: int, device: torch.device, batch: int) -> BlockMask:
    """Allocate a fixed-address mask whose visible prefix is staged in plan."""
    block_size = _DEFAULT_SPARSE_BLOCK_SIZE
    q_blocks, kv_blocks = q_len // block_size, kv_len // block_size
    full_kv_num_blocks = torch.zeros(
        (batch, 1, q_blocks), dtype=torch.int32, device=device
    )
    full_kv_indices = torch.zeros(
        (batch, 1, q_blocks, kv_blocks), dtype=torch.int32, device=device
    )
    kv_num_blocks = torch.zeros_like(full_kv_num_blocks)
    kv_indices = torch.zeros_like(full_kv_indices)
    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=block_size,
        mask_mod=_MASK_MOD,
        seq_lengths=(q_len, kv_len),
        compute_q_blocks=False,
    )

class FlexAttentionManager(AttentionManager):
    """Attention against a ring KV cache, through ``flex_attention``.

    **Why FlexAttention and not the paged FlashInfer path** that already
    exists here: numerical parity with the reference implementation, which
    runs ``flex_attention`` with a full-block-only ``BlockMask``. A paged
    kernel changes the accumulation order over the KV blocks, so a port on top
    of it could never be compared bit-exactly against the reference — and for
    the model this exists to serve, that comparison is the only check there
    is: a mask or position bug does not raise, it produces plausible, smoothly
    drifting video. The FlashInfer alternative was measured at ~9% on the
    attention kernel, against the 2x that had motivated trying it.

    Stateless across steps. The session state is the ring, and the ring belongs
    to the KV resource this one names in ``depends_on``; nothing here survives
    a call except the label/layer cursors the base class defines.
    """

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: KVConfig,
    ):
        self._kv_cache_name = kv_cache
        self._device = device
        self._dtype = dtype
        self._kv_config = kv_config
        self._planned_masks: dict[tuple[int, tuple[int, int, int], int], BlockMask] = {}
        self._visibility_tables: dict[
            tuple[int, int, int], tuple[Tensor, Tensor, int]
        ] = {}
        # each layer's mask for the step `plan` last staged
        self._step_masks: tuple[BlockMask, ...] | None = None

    @property
    def requires_kv_write(self) -> bool:
        """False: the ring's own write has put this step's K/V in the frame's
        slots.

        A ``@property``, not a class attribute, to keep the base's read-only
        contract: ``AttentionManager.requires_kv_write`` is a property and
        ``DenseAttentionManager`` overrides it as one. Shadowing it with a
        plain ``False`` would work at runtime and quietly make the attribute
        writable on this subclass alone.
        """
        return False

    @staticmethod
    def _geometry(layer) -> tuple[int, int, int]:
        return (layer.ring_frames, layer.ring_buckets, layer.pinned_dilation)

    def _mask_for(
        self,
        slot: int,
        geometry: tuple[int, int, int],
        batch: int,
        *,
        create: bool = False,
    ) -> BlockMask:
        key = (slot, geometry, batch)
        mask = self._planned_masks.get(key)
        if mask is None and create:
            ring_frames, _, _ = geometry
            capacity = (ring_frames + 1) * self._kv_config.tokens_per_frame
            capacity *= self._kv_config.total_sessions
            mask = _empty_block_mask(
                self._kv_config.tokens_per_frame, capacity, self._device, batch
            )
            self._planned_masks[key] = mask
            self._visibility_table_for(geometry)
        if mask is None:
            raise RuntimeError(
                f"FlexAttention mask for slot={slot}, geometry={geometry}, "
                f"batch={batch} was not allocated before accelerator graph capture"
            )
        return mask

    def _visibility_table_for(
        self, geometry: tuple[int, int, int],
    ) -> tuple[Tensor, Tensor, int]:
        """Return immutable device rows for every distinct ring phase.

        Before the first wrap, visibility grows with ``frame_pos``. Once every
        addressable bucket has been written, it is periodic over
        ``ring_buckets * pinned_dilation`` frames. Keeping both the growing and
        periodic phases makes the lookup finite even though rollout clocks are
        not capped by the resource itself.
        """
        existing = self._visibility_tables.get(geometry)
        if existing is not None:
            return existing

        ring_frames, ring_buckets, dilation = geometry
        period = ring_buckets * dilation
        blocks_per_frame = (
            self._kv_config.tokens_per_frame // _DEFAULT_SPARSE_BLOCK_SIZE
        )
        total_blocks = (
            (ring_frames + 1) * blocks_per_frame * self._kv_config.total_sessions
        )
        counts: list[list[int]] = []
        rows: list[list[list[int]]] = []
        for session_idx in range(self._kv_config.total_sessions):
            session_counts = []
            session_rows = []
            for frame_pos in range(2 * period):
                visible = self._visible_blocks_for(
                    geometry, session_idx=session_idx, frame_pos=frame_pos
                )
                session_counts.append(len(visible))
                session_rows.append(visible + [0] * (total_blocks - len(visible)))
            counts.append(session_counts)
            rows.append(session_rows)

        table = (
            torch.tensor(counts, dtype=torch.int32, device=self._device),
            torch.tensor(rows, dtype=torch.int32, device=self._device),
            period,
        )
        self._visibility_tables[geometry] = table
        return table

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
    ) -> None:
        del max_bs, max_seq_len
        geometries = {self._geometry(layer) for layer in self._kv_config.layers}
        for slot, bs in {(spec.slot, spec.bs) for spec in slots}:
            for geometry in geometries:
                self._mask_for(slot, geometry, bs, create=True)

    def _visible_blocks_for(
        self,
        geometry: tuple[int, int, int],
        *,
        session_idx: int,
        frame_pos: int,
    ) -> list[int]:
        tokens = self._kv_config.tokens_per_frame
        blocks_per_frame = tokens // _DEFAULT_SPARSE_BLOCK_SIZE
        ring_frames, ring_buckets, dilation = geometry
        capacity_blocks = (ring_frames + 1) * blocks_per_frame
        session_base = session_idx * capacity_blocks

        committed = range(0, frame_pos, dilation)
        slots = {
            (frame // dilation) % ring_buckets for frame in committed
        }
        if frame_pos % dilation == 0:
            slots.discard((frame_pos // dilation) % ring_buckets)

        visible: list[int] = []
        for ring_slot in sorted(slots):
            start = session_base + ring_slot * blocks_per_frame
            visible.extend(range(start, start + blocks_per_frame))
        scratch = session_base + ring_frames * blocks_per_frame
        visible.extend(range(scratch, scratch + blocks_per_frame))
        return visible

    def _stage(
        self,
        mask: BlockMask,
        geometry: tuple[int, int, int],
        plan: RingPlan,
    ) -> None:
        counts, indices, period = self._visibility_table_for(geometry)
        for b, (w, f) in enumerate(zip(plan.session_idx, plan.frame_pos, strict=True)):
            phase = f if f < period else period + f % period
            mask.full_kv_num_blocks[b].copy_(counts[w, phase])
            mask.full_kv_indices[b].copy_(indices[w, phase])

    def plan(self, step: AttentionStep, ctx: StepContext) -> None:
        """Stage one local/global visibility mask for this frame and slot."""
        refuse_context_only(step, type(self).__name__)
        del step
        self.reset_default_cursors()
        ring_plan = ctx.plan_results.get(self._kv_cache_name)
        if not isinstance(ring_plan, RingPlan):
            raise TypeError(
                f"FlexAttention expected RingPlan from {self._kv_cache_name!r}; "
                f"got {type(ring_plan).__name__}"
            )
        # The padded width, not the real row count: the graph baked the address
        # of the mask captured at the bucket size, and a replay padded below that
        # bucket must stage into that same buffer. `ring_plan` already carries one
        # (session, frame) per padded row, padding rows included.
        B = len(ctx.padded_request_ids)
        geometries = {self._geometry(layer) for layer in self._kv_config.layers}
        staged = {}
        for geometry in geometries:
            mask = staged[geometry] = self._mask_for(ctx.slot, geometry, B, create=not ctx.capture)
            self._stage(mask, geometry, ring_plan)
        # The masks and not the slot: a compiled caller guards on a slot's value, and compiles once per slot.
        self._step_masks = tuple(staged[self._geometry(layer)] for layer in self._kv_config.layers)

    def attend(self, q: Tensor, k: Tensor, v: Tensor, *, enable_gqa: bool, layer_idx: int) -> Tensor:
        """One layer's attention over the ring, through the mask `plan` staged
        for this step's frames.

        ``q`` is ``[B, H_q, T, D]``; ``k``/``v`` are ``[B, H_kv, kv_len, D]``,
        the whole ring view (history slots plus the scratch frame). Which slots
        a query reads is not derivable from a length, which is the entire reason
        this backend exists. Returns ``[B, H_q, T, D]``.
        """
        if self._step_masks is None:
            raise RuntimeError("FlexAttention has no mask staged: attend before the step's plan")
        block_mask = self._step_masks[layer_idx]
        if block_mask.kv_num_blocks.size(0) != q.size(0):
            raise RuntimeError(
                f"FlexAttention staged this step's masks for {block_mask.kv_num_blocks.size(0)} rows, and layer "
                f"{layer_idx} attends {q.size(0)}"
            )
        # `flex_attention_masked`, never bare `flex_attention`: with a no-op
        # `mask_mod` the eager path ignores the block mask entirely and attends
        # to unwritten ring slots. See the note at its definition.
        return flex_attention_masked(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)
