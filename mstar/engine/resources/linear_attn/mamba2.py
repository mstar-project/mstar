"""Mamba-2 (SSD) planned against the recurrent state pool.

Same shape as ``gdn.py``: the pool's addressing arrives through
``ctx.plan_results`` and its per-layer blocks as plain tensor arguments, one
wrapper per (label, walk) plans the batch, and the layer reaches both through
the contract's ``causal_conv`` and ``mamba2``. The conv half reuses
``mstar.utils.causal_conv1d`` and the recurrence uses ``mamba2_kernels``: an
in-place slot-indexed Triton step for decode, vendored vLLM varlen SSD kernels
(``mstar.utils.mamba_ssd``) for CUDA prefill, and the sequential scan on CPU and
split steps.

Both decode and CUDA prefill are CUDA-graph safe: decode reads and updates the
pool in place through per-row slot indices, and prefill stages conv metadata,
varlen chunk layouts, and optional snapshot indices into fixed-address
per-``(bucket, slot, label)`` buffers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from mstar.distributed.communication import gather_sequence
from mstar.engine.resources.base import CGSlotKey, CGSlotSpec, Resource
from mstar.engine.resources.linear_attn.base import (
    LinearAttnManager,
    SplitRows,
    gather_rows,
    scatter_rows,
)
from mstar.engine.resources.linear_attn.config import LinearAttnConfig, LinearAttnStep
from mstar.engine.resources.linear_attn.mamba2_kernels import (
    MAMBA2_PREFILL_CHUNK,
    PAD_SLOT_ID,
    Mamba2Varlen,
    _effective_dt,
    _expand_groups,
    mamba2_scan,
    mamba2_scan_batched,
    mamba2_state_update,
    mamba2_static_chunks,
    mamba2_varlen_layout,
    mamba2_varlen_prefill,
    mamba2_varlen_view,
)
from mstar.engine.resources.linear_attn.wrappers import (
    CONV_BLOCK_M,
    ConvMetadata,
    conv_programs,
)
from mstar.engine.resources.recurrent.config import Mamba2Geometry
from mstar.engine.resources.recurrent.pool import (
    NO_SLOT,
    SINK_SLOT,
    RecurrentAddressing,
    RecurrentStatePool,
    SnapshotTarget,
)
from mstar.engine.resources.sequence_shard import state_passing, ulysses
from mstar.engine.resources.step import Segment, StepContext
from mstar.utils.h2d import PinnedStager
from mstar.utils.mamba_ssm_kernels import resolve_mamba_chunk_scan

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _LiveRow:
    row_idx: int
    start: int
    span: int
    slot: int
    carried: bool


@dataclass
class _Mamba2PrefillBuffers:
    """Static device buffers for one captured ``(bucket, slot, label)`` prefill slot."""

    cu_seqlens: torch.Tensor            # [bs + 1] int32
    conv_block: torch.Tensor            # [2 * conv_cap] int32
    conv_metadata: ConvMetadata
    conv_cap: int
    varlen_layout: torch.Tensor         # int32 flat layout
    has_snapshots: bool
    conv_snap_pos: torch.Tensor | None  # [2 * bs] int32
    conv_snap_slot: torch.Tensor | None  # [2 * bs] int32


@dataclass(frozen=True)
class Mamba2Plan:
    """Where this step's rows live and how long each is."""

    slots: torch.Tensor      # [rows] int32, straight off the pool's addressing
    has_state: torch.Tensor  # [rows] bool, False where the slot reads as zeros
    spans: tuple[int, ...]
    num_rows: int
    snapshots: tuple[SnapshotTarget, ...] = ()
    host_slots: tuple[int, ...] = ()
    host_has_state: tuple[bool, ...] = ()
    force_prefill: bool = False
    cu_seqlens: torch.Tensor | None = None
    conv_metadata: ConvMetadata | None = None
    seqlens_cpu: torch.Tensor | None = None
    varlen: Mamba2Varlen | None = None
    has_initial_states: bool = True
    conv_snap_pos: torch.Tensor | None = None
    conv_snap_slot: torch.Tensor | None = None

    @property
    def is_decode(self) -> bool:
        return not self.force_prefill and bool(self.spans) and all(s == 1 for s in self.spans)


class Mamba2Manager(LinearAttnManager):
    supports_split_steps = True
    # the state is the recurrent pool's, which a drop zeroes
    supports_drop = True

    def __init__(
        self,
        config: LinearAttnConfig,
        geometry: Mamba2Geometry,
        num_layers: int,
        state_dtype: torch.dtype,
        has_sink: bool,
        device: torch.device,
    ):
        self.config = config
        self.geometry = geometry
        self.num_layers = num_layers
        self.state_dtype = state_dtype
        self._device = device
        self._pool_key = config.recurrent_state
        # The pool's slot for rows with no request; the conv kernels skip it.
        # Their default of 0 would skip a real request when the sink is off.
        self._null_slot_id = SINK_SLOT if has_sink else NO_SLOT
        self._time_step_limit = tuple(config.time_step_limit)
        self._pool: RecurrentStatePool | None = None
        # Resolved once at build/bind on CUDA so prefill steps never probe HF Hub lazily.
        self._chunk_scan = resolve_mamba_chunk_scan() if device.type == "cuda" else None

        self._cg_max_bs = 0
        self._cg_prefill: dict[CGSlotKey, _Mamba2PrefillBuffers] = {}
        self._i32_stager = PinnedStager(torch.int32)
        self._conv_taps: torch.Tensor | None = None
        # label -> this step's plan, for `run`/`run_conv` to read
        self._current: dict[str, Mamba2Plan] = {}
        # label -> this rank's share of it, for a label the step splits over SP ranks
        self._split_rows: dict[str, SplitRows] = {}
        # Pre-planning: the plan is a narrow of the pool's addressing plus the
        # spans, so staging it is just caching it.
        self._preplanned = False
        self._cached_plan_output: tuple[dict[str, Mamba2Plan], dict[str, SplitRows]] | None = None

    def bind_dependencies(self, resources: Mapping[str, Resource]) -> None:
        super().bind_dependencies(resources)
        self._pool = resources.get(self._pool_key)
        if self._pool is not None:
            # Mamba-2 writes snapshots directly at arbitrary page boundaries (no chunk buffer).
            self._pool.bind_snapshot_writer(buffered=False, blocks=("ssm", "conv"), chunk=1)
        if self._device.type == "cuda" and self._chunk_scan is None:
            self._chunk_scan = resolve_mamba_chunk_scan()

    def can_capture_step(self, step: LinearAttnStep, spec: CGSlotSpec | None = None) -> bool:
        spans = [max(seg.span, 0) for seg in step.segments or ()]
        if not spans:
            return False
        is_decode = all(s == 1 for s in spans) and (spec is None or spec.max_row_tokens == 1)
        if is_decode:
            return True
        if self._device.type != "cuda":
            return False
        if (
            self._pool is not None
            and self._pool.config.prefix_slots > 0
            and (
                self._null_slot_id < 0
                or (
                    any(self._pool.keyed_walks(seg.label) for seg in step.segments or ())
                    and self._pool.chunk_alignment < self.geometry.conv_kernel_size - 1
                )
            )
        ):
            return False
        return True

    # Step lifecycle

    @property
    def supports_preplan(self):
        return True

    def _snapshot_targets(
        self, label: str, addressing: RecurrentAddressing, ctx: StepContext,
    ) -> tuple[SnapshotTarget, ...]:
        walk = ctx.slot_lease.bucket.graph_walk if ctx.slot_lease is not None else ctx.graph_walk
        if not addressing.snapshot_every or self._pool is None or walk not in self._pool.keyed_walks(label):
            return ()
        return addressing.snapshots

    @staticmethod
    def _make_conv_metadata(
        batch_ptr: torch.Tensor, offset_ptr: torch.Tensor, tot: int, mlist_len: int,
    ) -> ConvMetadata:
        return ConvMetadata(
            nums_dict={
                CONV_BLOCK_M: {
                    "tot": tot,
                    "mlist_len": mlist_len,
                    "mlist": None,
                    "offsetlist": None,
                    "batch_ptr": batch_ptr,
                    "token_chunk_offset_ptr": offset_ptr,
                }
            },
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=offset_ptr,
        )

    def _build_prefill_stage(
        self,
        label: str,
        spans: tuple[int, ...],
        snaps: tuple[SnapshotTarget, ...],
        ctx: StepContext,
    ) -> tuple[torch.Tensor, ConvMetadata, torch.Tensor, Mamba2Varlen, torch.Tensor | None, torch.Tensor | None]:
        """Stage prefill conv metadata, varlen SSD layout, and conv snapshot indices onto device.

        Under a capture lease, reuses fixed-address per-``(bucket, slot, label)`` buffers so
        CUDA graphs replay with updated spans and snapshot targets without reallocating.
        """
        num_rows = len(spans)
        nonneg = [max(s, 0) for s in spans]
        cu = [0]
        for s in nonneg:
            cu.append(cu[-1] + s)
        rows, offsets = conv_programs(nonneg)
        needed = len(rows)

        lease = ctx.slot_lease
        snap_tuples = tuple((t.row, t.offset, t.slot) for t in snaps if t.slot not in (PAD_SLOT_ID, self._null_slot_id))
        conv_width = self.geometry.conv_kernel_size - 1
        use_device_conv_snaps = bool(snap_tuples) and all(off >= conv_width for _, off, _ in snap_tuples)

        need_taps = use_device_conv_snaps or (
            lease is not None and self._pool is not None and self._pool.config.prefix_slots > 0
        )
        if need_taps and (
            self._conv_taps is None
            or self._conv_taps.numel() != conv_width
            or self._conv_taps.device != self._device
        ):
            self._conv_taps = torch.arange(-conv_width, 0, dtype=torch.int64, device=self._device)

        if lease is not None:
            key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
            buf = self._cg_prefill.get(key)
            has_snaps = bool(self._pool is not None and self._pool.config.prefix_slots > 0)
            num_tokens = lease.bucket.num_tokens
            if buf is None:
                conv_cap = max(needed, num_tokens // CONV_BLOCK_M + num_rows, 1)
                cu_buf = torch.zeros(num_rows + 1, dtype=torch.int32, device=self._device)
                conv_block = torch.full((2 * conv_cap,), PAD_SLOT_ID, dtype=torch.int32, device=self._device)
                batch_ptr, offset_ptr = conv_block[:conv_cap], conv_block[conv_cap:]
                conv_meta = self._make_conv_metadata(batch_ptr, offset_ptr, conv_cap, conv_cap)
                n_chunks = mamba2_static_chunks(
                    num_rows, num_tokens, MAMBA2_PREFILL_CHUNK, has_snapshots=has_snaps,
                )
                layout_len = (3 * num_rows + 2) + (4 * num_rows if has_snaps else 0) + 2 * n_chunks
                varlen_buf = torch.zeros(layout_len, dtype=torch.int32, device=self._device)
                snap_pos_buf = (
                    torch.zeros(2 * num_rows, dtype=torch.int32, device=self._device) if has_snaps else None
                )
                snap_slot_buf = (
                    torch.full((2 * num_rows,), self._null_slot_id, dtype=torch.int32, device=self._device)
                    if has_snaps
                    else None
                )
                buf = self._cg_prefill[key] = _Mamba2PrefillBuffers(
                    cu_seqlens=cu_buf,
                    conv_block=conv_block,
                    conv_metadata=conv_meta,
                    conv_cap=conv_cap,
                    varlen_layout=varlen_buf,
                    has_snapshots=has_snaps,
                    conv_snap_pos=snap_pos_buf,
                    conv_snap_slot=snap_slot_buf,
                )

            assert needed <= buf.conv_cap, (needed, buf.conv_cap)
            self._i32_stager.copy_(buf.cu_seqlens, cu)
            conv_host = [PAD_SLOT_ID] * (2 * buf.conv_cap)
            conv_host[:needed] = rows
            conv_host[buf.conv_cap : buf.conv_cap + needed] = offsets
            self._i32_stager.copy_(buf.conv_block, conv_host)

            layout_host = mamba2_varlen_layout(
                nonneg,
                num_tokens=num_tokens,
                chunk=MAMBA2_PREFILL_CHUNK,
                snapshots=snap_tuples if buf.has_snapshots else None,
                null_slot_id=self._null_slot_id,
            )
            assert len(layout_host) == buf.varlen_layout.numel(), (len(layout_host), buf.varlen_layout.numel())
            self._i32_stager.copy_(buf.varlen_layout, layout_host)

            if buf.has_snapshots:
                assert buf.conv_snap_pos is not None and buf.conv_snap_slot is not None
                snap_cap = 2 * num_rows
                assert len(snap_tuples) <= snap_cap, (len(snap_tuples), snap_cap)
                pos_host = [0] * snap_cap
                slot_host = [self._null_slot_id] * snap_cap
                for i, (row_idx, off, slot) in enumerate(snap_tuples):
                    assert off >= conv_width, (
                        f"mamba2 captured conv snapshot offset {off} < conv_width {conv_width}"
                    )
                    pos_host[i] = cu[row_idx] + off
                    slot_host[i] = slot
                self._i32_stager.copy_(buf.conv_snap_pos, pos_host)
                self._i32_stager.copy_(buf.conv_snap_slot, slot_host)

            varlen = mamba2_varlen_view(
                buf.varlen_layout, num_rows, chunk=MAMBA2_PREFILL_CHUNK, has_snapshots=buf.has_snapshots,
            )
            seqlens_cpu = torch.tensor(nonneg, dtype=torch.int32)
            return buf.cu_seqlens, buf.conv_metadata, seqlens_cpu, varlen, buf.conv_snap_pos, buf.conv_snap_slot

        # Eager CUDA prefill: allocate right-sized staged buffers.
        cu_dev = torch.empty(num_rows + 1, dtype=torch.int32, device=self._device)
        self._i32_stager.copy_(cu_dev, cu)
        conv_cap = max(needed, 1)
        conv_block = torch.empty(2 * conv_cap, dtype=torch.int32, device=self._device)
        conv_host = [PAD_SLOT_ID] * (2 * conv_cap)
        conv_host[:needed] = rows
        conv_host[conv_cap : conv_cap + needed] = offsets
        self._i32_stager.copy_(conv_block, conv_host)
        batch_ptr, offset_ptr = conv_block[:conv_cap], conv_block[conv_cap:]
        conv_meta = self._make_conv_metadata(batch_ptr, offset_ptr, conv_cap, needed)
        has_snaps = bool(snap_tuples)
        layout_host = mamba2_varlen_layout(
            nonneg,
            num_tokens=None,
            chunk=MAMBA2_PREFILL_CHUNK,
            snapshots=snap_tuples if has_snaps else None,
            null_slot_id=self._null_slot_id,
        )
        layout_dev = torch.empty(len(layout_host), dtype=torch.int32, device=self._device)
        self._i32_stager.copy_(layout_dev, layout_host)
        varlen = mamba2_varlen_view(
            layout_dev, num_rows, chunk=MAMBA2_PREFILL_CHUNK, has_snapshots=has_snaps,
        )
        conv_snap_pos: torch.Tensor | None = None
        conv_snap_slot: torch.Tensor | None = None
        if use_device_conv_snaps:
            conv_snap_pos = torch.empty(len(snap_tuples), dtype=torch.int32, device=self._device)
            conv_snap_slot = torch.empty(len(snap_tuples), dtype=torch.int32, device=self._device)
            self._i32_stager.copy_(conv_snap_pos, [cu[r] + off for r, off, _ in snap_tuples])
            self._i32_stager.copy_(conv_snap_slot, [slot for _, _, slot in snap_tuples])
        seqlens_cpu = torch.tensor(nonneg, dtype=torch.int32)
        return cu_dev, conv_meta, seqlens_cpu, varlen, conv_snap_pos, conv_snap_slot

    def plan(self, step: LinearAttnStep, ctx: StepContext):
        assert not (self._preplanned and ctx.is_preplan), (
            "mamba2 preplan is already pending; clear_preplan before planning a "
            "different step ahead"
        )
        self.reset_default_cursors()
        if self._preplanned:
            self._current, self._split_rows = self._cached_plan_output
            self.clear_preplan()
            return self._current

        addressing: dict[str, RecurrentAddressing] = ctx.plan_results[self._pool_key]
        self._current, self._split_rows = {}, {}
        for label, segments in self._group_by_label(step.segments or ()).items():
            spans = tuple(seg.span for seg in segments)
            num_rows = len(spans)
            addr = addressing[label]
            snaps = self._snapshot_targets(label, addr, ctx)
            is_decode = not ctx.force_prefill and bool(spans) and all(s == 1 for s in spans)
            split = self._plan_split(label, list(spans), addr, ctx)
            if split is not None:
                self._split_rows[label] = split

            cu_seqlens = conv_meta = seqlens_cpu = varlen = conv_snap_pos = conv_snap_slot = None
            host_slots: tuple[int, ...] = ()
            host_has_state: tuple[bool, ...] = ()
            has_initial_states = True
            if not is_decode and split is None and self._device.type == "cuda":
                cu_seqlens, conv_meta, seqlens_cpu, varlen, conv_snap_pos, conv_snap_slot = (
                    self._build_prefill_stage(label, spans, snaps, ctx)
                )
                if ctx.slot_lease is None and addr.host_has_state is not None:
                    has_initial_states = any(addr.host_has_state[:num_rows])
            elif not is_decode:
                host_slots = (
                    tuple(addr.host_slot_indices[:num_rows])
                    if addr.host_slot_indices is not None
                    else tuple(addr.slot_indices[:num_rows].tolist())
                )
                host_has_state = (
                    tuple(addr.host_has_state[:num_rows])
                    if addr.host_has_state is not None
                    else tuple(addr.has_state[:num_rows].tolist())
                )

            self._current[label] = Mamba2Plan(
                # every row addresses a slot (padding rows keep pointing at the
                # sink, or carry NO_SLOT), so the plan is a narrow of the pool's
                slots=addr.slot_indices[:num_rows],
                has_state=addr.has_state[:num_rows],
                spans=spans,
                num_rows=num_rows,
                snapshots=snaps,
                host_slots=host_slots,
                host_has_state=host_has_state,
                force_prefill=ctx.force_prefill,
                cu_seqlens=cu_seqlens,
                conv_metadata=conv_meta,
                seqlens_cpu=seqlens_cpu,
                varlen=varlen,
                has_initial_states=has_initial_states,
                conv_snap_pos=conv_snap_pos,
                conv_snap_slot=conv_snap_slot,
            )
        if ctx.is_preplan:
            self._preplanned = True
            self._cached_plan_output = self._current, self._split_rows
        return self._current

    def clear_preplan(self):
        self._preplanned = False
        self._cached_plan_output = None

    @staticmethod
    def _group_by_label(segments) -> dict[str, list[Segment]]:
        out: dict[str, list[Segment]] = {}
        for seg in segments:
            out.setdefault(seg.label, []).append(seg)
        return out

    def current_plan(self, label: str | None = None) -> Mamba2Plan:
        if label is None:
            label = self._default_label
        found = self._current.get(label)
        if found is None:
            raise KeyError(
                f"mamba2 has no plan for label {label!r}; this step planned "
                f"{sorted(self._current)}. Every label a forward runs must "
                "carry a segment in the step declaration."
            )
        return found

    # Submodule-level functionality

    @torch.compiler.disable
    def run_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
        label: str | None = None,
    ) -> torch.Tensor:
        """The depthwise causal conv over ``[x | B | C]`` (``[total_tokens,
        conv_dim]``), reading and updating this layer's ``[max_slots, conv_dim,
        width]`` pool block in place. Decode rows go through the single-token
        update, anything else through the varlen kernel."""
        from mstar.utils.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

        plan = self.current_plan(label)
        label = self._default_label if label is None else label
        if label in self._split_rows:
            return self._conv_split(label, x, conv_layer, weight, bias, activation)
        if plan.is_decode:
            return causal_conv1d_update(
                x=x, conv_state=conv_layer, weight=weight, bias=bias,
                activation=activation, conv_state_indices=plan.slots,
                null_block_id=self._null_slot_id,
            )
        if plan.cu_seqlens is not None and plan.conv_metadata is not None:
            saved_init: dict[int, torch.Tensor] | None = None
            cu_host: list[int] | None = None
            if plan.conv_snap_pos is not None and plan.conv_snap_slot is not None:
                assert self._conv_taps is not None
                window = (plan.conv_snap_pos.to(torch.int64)[:, None] + self._conv_taps).clamp_min(0)
                conv_layer.index_copy_(
                    0, plan.conv_snap_slot.to(torch.int64), x[window].transpose(1, 2).to(conv_layer.dtype),
                )
            elif plan.snapshots:
                width = conv_layer.shape[-1]
                cu_host = [0]
                for span in plan.spans:
                    cu_host.append(cu_host[-1] + max(span, 0))
                slots_host = plan.host_slots or tuple(plan.slots.tolist())
                has_host = plan.host_has_state or tuple(plan.has_state.tolist())
                saved_init = {
                    t.row: conv_layer[slots_host[t.row]].clone()
                    for t in plan.snapshots
                    if t.offset < width and has_host[t.row]
                }
            out = causal_conv1d_fn(
                x=x.transpose(0, 1),
                weight=weight, bias=bias,
                conv_states=conv_layer,
                query_start_loc=plan.cu_seqlens,
                cache_indices=plan.slots,
                has_initial_state=plan.has_state,
                activation=activation,
                pad_slot_id=PAD_SLOT_ID,
                null_block_id=self._null_slot_id,
                seqlens_cpu=plan.seqlens_cpu,
                metadata=plan.conv_metadata,
            )
            if saved_init is not None and cu_host is not None:
                self._save_conv_snapshots(x, conv_layer, cu_host, plan.snapshots, saved_init)
            return out.transpose(0, 1)

        cu = [0]
        for span in plan.spans:
            cu.append(cu[-1] + span)
        # Snapshot initial conv states if any snapshot sits within conv_width of a continuation row's start.
        width = conv_layer.shape[-1]
        saved_init: dict[int, torch.Tensor] = {}
        if plan.snapshots:
            slots_host = plan.host_slots or tuple(plan.slots.tolist())
            has_host = plan.host_has_state or tuple(plan.has_state.tolist())
            for target in plan.snapshots:
                if target.offset < width and has_host[target.row] and target.row not in saved_init:
                    saved_init[target.row] = conv_layer[slots_host[target.row]].clone()
        query_start_loc = torch.tensor(cu, dtype=torch.int32, device=x.device)
        out = causal_conv1d_fn(
            x=x.transpose(0, 1),  # the varlen kernel is feature-major
            weight=weight, bias=bias,
            conv_states=conv_layer,
            query_start_loc=query_start_loc,
            cache_indices=plan.slots,
            has_initial_state=plan.has_state,
            activation=activation,
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=self._null_slot_id,
            seqlens_cpu=torch.tensor(plan.spans, dtype=torch.int32),
        )
        if plan.snapshots:
            self._save_conv_snapshots(x, conv_layer, cu, plan.snapshots, saved_init)
        return out.transpose(0, 1)

    def _save_conv_snapshots(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        cu: list[int],
        snapshots: tuple[SnapshotTarget, ...],
        saved_init: dict[int, torch.Tensor],
    ) -> None:
        """Save each snapshot target's causal-conv tail ``[conv_dim, width]`` into ``conv_layer[slot]``."""
        width = conv_layer.shape[-1]
        for target in snapshots:
            if target.slot in (PAD_SLOT_ID, self._null_slot_id):
                continue
            row_start = cu[target.row]
            pos = row_start + target.offset
            if target.offset >= width:
                tail = x[pos - width : pos].transpose(0, 1).to(conv_layer.dtype)
            else:
                need = width - target.offset
                prefix = (
                    saved_init[target.row][:, -need:]
                    if target.row in saved_init
                    else conv_layer.new_zeros(conv_layer.shape[1], need)
                )
                if target.offset > 0:
                    cur = x[row_start:pos].transpose(0, 1).to(conv_layer.dtype)
                    tail = torch.cat([prefix, cur], dim=-1)
                else:
                    tail = prefix
            conv_layer[target.slot].copy_(tail)

    @torch.compiler.disable
    def run(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        ssm_layer: torch.Tensor,
        a_log: torch.Tensor,
        d: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        label: str | None = None,
    ) -> torch.Tensor:
        """One layer's SSD recurrence over this step's packed tokens.

        ``x`` ``[total_tokens, H, P]``, ``dt`` ``[total_tokens, H]`` (raw, the
        bias / softplus / clamp are applied inside), ``b``/``c``
        ``[total_tokens, G, N]``; ``ssm_layer`` is this layer's
        ``[max_slots, H, P, N]`` view of the pool, updated in place. Returns
        ``[total_tokens, H, P]`` in ``x``'s dtype (``D * x`` included).
        """
        plan = self.current_plan(label)
        a = -torch.exp(a_log.float())
        split = self._split_rows.get(self._default_label if label is None else label)
        if split is not None:
            exchange = self._ulysses if self._split_exchange == "ulysses" else self._state_passing
            return exchange(plan, split, x, dt, b, c, ssm_layer, a, d, dt_bias)
        if plan.is_decode:
            return mamba2_state_update(
                x, dt, a, b, c, ssm_layer, plan.slots, d=d, dt_bias=dt_bias,
                dt_softplus=True, time_step_limit=self._time_step_limit,
                pad_slot_id=PAD_SLOT_ID,
            )
        if plan.varlen is not None:
            return mamba2_varlen_prefill(
                x, dt, a, b, c, ssm_layer, plan.slots, plan.has_state, plan.varlen,
                d=d, dt_bias=dt_bias, dt_softplus=True,
                time_step_limit=self._time_step_limit,
                pad_slot_id=PAD_SLOT_ID, null_slot_id=self._null_slot_id,
                has_initial_states=plan.has_initial_states,
            )
        return self._scan_rows(plan, x, dt, b, c, ssm_layer, a, d, dt_bias)

    def _scan_rows(self, plan: Mamba2Plan, x, dt, b, c, ssm_layer, a, d, dt_bias) -> torch.Tensor:
        """Prefill: chunked SSD scan over each row's span, saving any requested prefix
        snapshots into ``ssm_layer[snap_slot]`` and scattering each row's final state into
        ``ssm_layer[slot]``. When multiple live rows carry no snapshots and have similar
        lengths, pads tail tokens with ``dt=-1e4`` (exact zero effective dt when
        ``time_step_limit[0]==0``) to run one fused batched Triton SSD scan."""
        out = torch.zeros_like(x)
        slots = plan.host_slots or tuple(plan.slots.tolist())
        has_state = plan.host_has_state or tuple(plan.has_state.tolist())

        # Group snapshot targets by row, sorted by offset within the row's span.
        row_snaps: dict[int, list[SnapshotTarget]] = {}
        for target in plan.snapshots:
            if target.slot not in (PAD_SLOT_ID, self._null_slot_id):
                row_snaps.setdefault(target.row, []).append(target)
        for targets in row_snaps.values():
            targets.sort(key=lambda t: t.offset)

        # Fast batched path: multi-row prefill without snapshots and with compatible lengths.
        live: list[_LiveRow] = []
        start = 0
        for row_idx, (span, slot, carried) in enumerate(zip(plan.spans, slots, has_state, strict=True)):
            if span > 0 and slot != PAD_SLOT_ID:
                live.append(_LiveRow(row_idx=row_idx, start=start, span=span, slot=slot, carried=carried))
            start += max(span, 0)

        if (
            self._chunk_scan is not None
            and len(live) > 1
            and not row_snaps
            and x.device.type == "cuda"
            and self._time_step_limit[0] == 0.0
        ):
            spans_live = [item.span for item in live]
            max_len = max(spans_live)
            total_live = sum(spans_live)
            if max_len * len(live) <= 2 * total_live:
                bsz = len(live)
                num_heads, head_dim = x.shape[1], x.shape[2]
                num_groups, state_size = b.shape[1], b.shape[2]
                xb = x.new_zeros(bsz, max_len, num_heads, head_dim)
                # -1e4 -> softplus(-1e4 + dt_bias) == 0.0 in fp32 -> exact identity transition on padded tail.
                dtb = dt.new_full((bsz, max_len, num_heads), -1e4)
                bb = b.new_zeros(bsz, max_len, num_groups, state_size)
                cb = c.new_zeros(bsz, max_len, num_groups, state_size)
                any_init = any(item.carried for item in live)
                h0b = (
                    torch.zeros(bsz, num_heads, head_dim, state_size, dtype=torch.float32, device=x.device)
                    if any_init
                    else None
                )
                for idx, item in enumerate(live):
                    xb[idx, : item.span] = x[item.start : item.start + item.span]
                    dtb[idx, : item.span] = dt[item.start : item.start + item.span]
                    bb[idx, : item.span] = b[item.start : item.start + item.span]
                    cb[idx, : item.span] = c[item.start : item.start + item.span]
                    if item.carried and h0b is not None:
                        h0b[idx] = ssm_layer[item.slot].float()
                batched = mamba2_scan_batched(
                    xb, dtb, a, bb, cb, h0b,
                    d=d, dt_bias=dt_bias, dt_softplus=True,
                    time_step_limit=self._time_step_limit,
                    chunk_scan_fn=self._chunk_scan,
                )
                if batched is not None:
                    yb, finals = batched
                    for idx, item in enumerate(live):
                        out[item.start : item.start + item.span] = yb[idx, : item.span]
                        ssm_layer[item.slot].copy_(finals[idx].to(ssm_layer.dtype))
                    return out

        for item in live:
            h = ssm_layer[item.slot] if item.carried else None
            targets = row_snaps.get(item.row_idx)
            if not targets:
                y, final = mamba2_scan(
                    x[item.start : item.start + item.span], dt[item.start : item.start + item.span], a,
                    b[item.start : item.start + item.span], c[item.start : item.start + item.span], h,
                    d=d, dt_bias=dt_bias, dt_softplus=True,
                    time_step_limit=self._time_step_limit,
                    chunk_scan_fn=self._chunk_scan,
                )
                out[item.start : item.start + item.span] = y
                ssm_layer[item.slot].copy_(final.to(ssm_layer.dtype))
                continue

            # Split row at requested snapshot offsets so every snapshot is exact.
            pos = 0
            for target in targets:
                if target.offset > pos:
                    seg_start, seg_end = item.start + pos, item.start + target.offset
                    y_seg, h = mamba2_scan(
                        x[seg_start:seg_end], dt[seg_start:seg_end], a,
                        b[seg_start:seg_end], c[seg_start:seg_end], h,
                        d=d, dt_bias=dt_bias, dt_softplus=True,
                        time_step_limit=self._time_step_limit,
                        chunk_scan_fn=self._chunk_scan,
                    )
                    out[seg_start:seg_end] = y_seg
                    pos = target.offset
                if h is None:
                    ssm_layer[target.slot].zero_()
                else:
                    ssm_layer[target.slot].copy_(h.to(ssm_layer.dtype))
            if pos < item.span:
                seg_start, seg_end = item.start + pos, item.start + item.span
                y_seg, h = mamba2_scan(
                    x[seg_start:seg_end], dt[seg_start:seg_end], a,
                    b[seg_start:seg_end], c[seg_start:seg_end], h,
                    d=d, dt_bias=dt_bias, dt_softplus=True,
                    time_step_limit=self._time_step_limit,
                    chunk_scan_fn=self._chunk_scan,
                )
                out[seg_start:seg_end] = y_seg
            if h is not None:
                ssm_layer[item.slot].copy_(h.to(ssm_layer.dtype))
        return out

    def _ulysses(self, plan: Mamba2Plan, split: SplitRows, x, dt, b, c, ssm_layer, a, d, dt_bias):
        """A split step by head: every token of a block of heads (B/C repeated to one group a
        rank where there are fewer than ranks), the scan over the replica's head block, the
        block's final states gathered into every replica, and the output back by token. It splits
        memory, not time: the scan is a loop over tokens."""
        group = split.seq_range.group
        world = group.world_size
        heads = ssm_layer.shape[1] // world
        lo, hi = group.rank * heads, (group.rank + 1) * heads
        if b.shape[1] % world:
            b, c = (t.repeat_interleave(world // t.shape[1], dim=1) for t in (b, c))

        def run(x, dt, b, c):
            block = ssm_layer[:, lo:hi]
            out = self._scan_rows(
                plan, x, dt, b, c, block, a[lo:hi], None if d is None else d[lo:hi],
                None if dt_bias is None else dt_bias[lo:hi],
            )
            mine = block.index_select(0, plan.slots.long().clamp_min(0))
            scatter_rows(ssm_layer, plan.slots, group.all_gather(mine, dim=1))
            return out

        return ulysses(run, x, dt, b, c, r=split.seq_range)

    def _state_passing(self, plan: Mamba2Plan, split: SplitRows, x, dt, b, c, ssm_layer, a, d, dt_bias):
        """A split step by token (``sequence_shard.state_passing``), as planned (``HandOff``): each
        rank scans every row it holds, from its slot where it starts here and from zeros otherwise,
        and hands off the row it passes on (its final, or for a middle piece its decay
        ``exp(sum dt A)`` and its final from zeros). A row continuing into the rank is then
        corrected in closed form for the state it enters with, ``y_t += C_t . (exp(sum_{s<=t} dt_s
        A) h0)`` and ``final += exp(sum dt A) h0``, and every row's final state is gathered into
        every replica."""
        group, hand = split.seq_range.group, split.hand_off
        decay = _effective_dt(dt, dt_bias, True, self._time_step_limit) * a
        out = torch.zeros_like(x)
        finals: dict[int, torch.Tensor] = {}

        def span(i: int) -> slice:
            return slice(int(hand.offsets[i]), int(hand.offsets[i] + hand.spans[i]))

        for i in hand.rows:
            h0 = None
            if i in hand.starts:
                h0 = gather_rows(ssm_layer, split.slots[i:i + 1], split.has_state[i:i + 1])[0]
            rows = span(i)
            out[rows], finals[i] = mamba2_scan(
                x[rows], dt[rows], a, b[rows], c[rows], h0, d=d, dt_bias=dt_bias, dt_softplus=True,
                time_step_limit=self._time_step_limit, chunk_scan_fn=self._chunk_scan,
            )
        heads, head_dim, state_size = ssm_layer.shape[1:]
        transition = torch.ones(heads, device=x.device)
        offset = torch.zeros(heads, head_dim, state_size, device=x.device)
        if hand.passes is not None:
            last = hand.passes
            transition = decay[span(last)].sum(0).exp() if last not in hand.starts else torch.zeros_like(transition)
            offset = finals[last]
        entering = state_passing(group, transition, offset, lambda state, y: state * y[:, None, None])
        if hand.first is not None:
            first = hand.rows[0]
            rows = span(first)
            carried = decay[rows].cumsum(0).exp()
            cx = _expand_groups(c[rows].float(), heads)
            out[rows] = (out[rows].float() + torch.einsum("lh,hpn,lhn->lhp", carried, entering, cx)).to(out.dtype)
            finals[first] = finals[first] + carried[-1][:, None, None] * entering
        local = [finals[i] for i in hand.rows if i in hand.ends]
        mine = torch.stack(local) if local else offset.new_zeros(0, heads, head_dim, state_size)
        scatter_rows(ssm_layer, hand.ended_slots, gather_sequence(group, mine, hand.counts))
        return out

    # Engine lifecycle

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
    ) -> None:
        del slots, max_seq_len
        self._cg_max_bs = max(self._cg_max_bs, max_bs)

    def cleanup(self):
        self._current.clear()
        self._split_rows.clear()
        self._cg_prefill.clear()
        self._conv_taps = None
