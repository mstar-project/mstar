"""Gated delta rule through FlashInfer's GDN kernels.

One kernel per batch: all-one-token rows take the recurrent decode path, a
verify step (k + 1 tokens a row) the recurrent multi-token path, anything else
the chunked path, which also handles span-1 and zero-span padding.

The pool's plan result arrives through ``ctx.plan_results`` and its per-layer
block as a plain tensor argument to ``run``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType

import torch

from mstar.distributed.communication import gather_sequence
from mstar.engine.resources.base import CGSlotKey, CGSlotSpec, Resource
from mstar.engine.resources.linear_attn.base import (
    Chunk,
    LinearAttnManager,
    SplitRows,
    gather_rows,
    scatter_rows,
)
from mstar.engine.resources.linear_attn.config import LinearAttnConfig, LinearAttnStep, bf16_gdn_state_fits
from mstar.engine.resources.linear_attn.gdn_stage import gdn_stage_applies
from mstar.engine.resources.linear_attn.wrappers import (
    CLOSED_GATE,
    ConvRerun,
    DeltaRerun,
    GDNDecodeWrapper,
    GDNMixedWrapper,
    GDNPrefillWrapper,
    GDNVerifyWrapper,
    GDNWrapper,
    gdn_kernel,
)
from mstar.engine.resources.recurrent.config import DeltaNetGeometry
from mstar.engine.resources.recurrent.pool import (
    NO_SLOT,
    SINK_SLOT,
    RecurrentAddressing,
    RecurrentStatePool,
    checkpoint_rows,
)
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.sequence_shard import state_passing, ulysses
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import Segment, SlotLease, StepContext
from mstar.platforms import current_platform
from mstar.platforms.compile import compiled
from mstar.utils.causal_conv1d import PAD_SLOT_ID

logger = logging.getLogger(__name__)


# Run compiled: eager, the normalize is four full-size passes per tensor (fp32
# copy, norm, divide, cast); compiled, one. Only the token count is dynamic: a
# symbolic head dim made the reduction ~3x slower.
def _l2norm_qk(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Both in one compiled call, so a layer pays one guard check, not two."""
    def norm(t):
        return torch.nn.functional.normalize(t.float(), dim=-1).to(t.dtype)
    return norm(q), norm(k)


# What each arch's chunked prefill kernel will read as its packed state.
# SM90 is fp32 only; Blackwell takes the narrower ones, so a bf16 pool is not
# forced through an fp32 round trip there.
_PREFILL_STATE_DTYPES: dict[int, tuple[torch.dtype, ...]] = {
    9: (torch.float32,),
    10: (
        torch.float32, torch.bfloat16, torch.float16,
        torch.float8_e4m3fn, torch.float8_e5m2,
    ),
    12: (torch.float32,),
}


class GDNManager(LinearAttnManager):
    supports_split_steps = True
    # the state is the recurrent pool's, which a drop zeroes
    supports_drop = True
    # Speculative decoding: walk -> its verify block (k + 1), and the block of the step planned
    # (None for any other step). A manager bound no verify walk never writes the block, so a node that
    # doesn't verify plans without it. A verify step keeps, per layer, what `settle` reruns.
    # The walks and the block are rebound, never mutated, so their class defaults are safe to share; only a
    # verify step's plan gives the instance lists of its own to keep its reruns in.
    _verify_walks: Mapping[str, int] = MappingProxyType({})
    _verify_block: int | None = None
    _cached_verify_block: int | None = None
    # a verify step's reruns, one a layer, in the order its layers ran the conv and the delta rule; each holds
    # the pool view its layer was given, so the rerun needs no layer id
    _kept_conv: list[ConvRerun] | tuple[()] = ()
    _kept_delta: list[DeltaRerun] | tuple[()] = ()

    def __init__(
        self,
        config: LinearAttnConfig,
        geometry: DeltaNetGeometry,
        num_layers: int,
        state_dtype: torch.dtype,
        has_sink: bool,
        device: torch.device,
        max_rows_in_combined: Mapping[str, int | None] | None = None,
        world_size: int = 1,
    ):
        self.config = config
        self._splits = {split.combined_walk: split for split in config.splits}
        self._max_rows_in_combined = max_rows_in_combined or {}
        self.geometry = geometry
        self.num_layers = num_layers
        self.state_dtype = state_dtype
        self._device = device
        self._pool_key = config.recurrent_state
        self._has_sink = has_sink
        # ranks in the node's lockstep instance
        self._world_size = world_size

        major = (
            torch.cuda.get_device_capability(device)[0]
            if device.type == "cuda" else 9
        )
        allowed = _PREFILL_STATE_DTYPES.get(major, (torch.float32,))
        # Cast only where the arch cannot read the pool as is: a bf16 pool on
        # SM90 round-trips through fp32 for prefill (`GDNPrefillWrapper.run`).
        self._prefill_dtype = (
            state_dtype if state_dtype in allowed else torch.float32
        )
        self._check_state_dtype(state_dtype, geometry, has_sink)
        self._stage_prefill = gdn_stage_applies(device, geometry)

        # See `build_cuda_graph_buffers`.
        self._cg_max_bs = 0
        self._cg_max_tokens = 0
        self._cg_wrappers: dict[CGSlotKey, GDNWrapper] = {}
        # The prefills' state checkpoints, sized once to the largest bucket and
        # shared: one forward runs at a time, and each graph holds the address.
        # An eager step fits it (`RecurrentStatePool._checkpoint_every`), and
        # without graphs it grows to the largest step.
        self._checkpoints: torch.Tensor | None = None
        self._pool: RecurrentStatePool | None = None

        # (label, is_decode) -> wrapper
        self._eager_wrappers: dict[tuple[str, bool], GDNWrapper] = {}

        self._current: dict[str, GDNWrapper] = {}
        # label -> this rank's share of it, for a label the step splits over SP ranks
        self._split_rows: dict[str, SplitRows] = {}

        # Pre-planning mutates no live state, so staging is just caching the
        # result.
        self._preplanned = False
        self._cached_plan_output: tuple[dict[str, GDNWrapper], dict[str, SplitRows]] | None = None

    @staticmethod
    def _check_state_dtype(
        state_dtype: torch.dtype, geometry: DeltaNetGeometry, has_sink: bool,
    ) -> None:
        if state_dtype is torch.float32:
            return
        if state_dtype is not torch.bfloat16:
            raise NotImplementedError(
                f"gdn state dtype {state_dtype} is not supported: FlashInfer's "
                "pool decode paths are fp32 and bf16."
            )
        # The bf16 decode kernel is pool-only.
        if not bf16_gdn_state_fits(geometry.head_k_dim, geometry.head_v_dim):
            raise NotImplementedError(
                f"a bf16 gdn state needs K=V=128, got K={geometry.head_k_dim} "
                f"V={geometry.head_v_dim}; declare an fp32 pool instead."
            )
        from flashinfer import gdn_decode

        if not gdn_decode._GDN_DECODE_BF16_STATE_AVAILABLE:
            raise NotImplementedError(
                "a bf16 gdn state needs FlashInfer's bf16 decode backend, "
                "which this build does not have; declare an fp32 pool instead."
            )
        if not has_sink:
            # That kernel writes a -1 index to slot 0, which without a sink
            # belongs to a request.
            raise ValueError(
                "a bf16 gdn state needs the pool's sink slot: its decode "
                "kernel writes padding rows to slot 0 rather than skipping "
                "them. Unset RecurrentStateConfig.disable_sink_slot."
            )

    def max_repeats(self, step, ctx) -> int:
        return ANY_REPEATS  # decode addresses the pool by slot alone

    def resident_refusal(self) -> str | None:
        # Decode and verify address the pool by slot alone, which the pool's table holds; a verify
        # bucket's rows each run its one span, and its rerun replays as captured. Resident decode on a
        # node whose steps split is not tested (a replay runs no split code, but nothing has replayed
        # beside split prefills). From the shard's bind (the group's size and the spec), so every
        # rank of the node decides alike
        if self._shard is None:
            return None
        return (
            f"its steps split over {self._shard.group.world_size} SP ranks, and "
            "resident decode there is untested"
        )

    def bind_dependencies(self, resources: Mapping[str, Resource]) -> None:
        super().bind_dependencies(resources)
        self._pool = resources.get(self._pool_key)

    # Step lifecycle

    @property
    def supports_preplan(self):
        return True

    def plan(self, step: LinearAttnStep, ctx: StepContext):
        assert not (self._preplanned and ctx.is_preplan), (
            "linear-attn preplan is already pending; clear_preplan before "
            "planning a different step ahead"
        )
        if ctx.resident is not None:
            # a replay reads the pool's slots, which its graph gathers; the rest of its wrapper's
            # plan, and a verify step's conv inputs and rerun, are its capture's
            return self._current
        self.reset_default_cursors()
        if self._preplanned:
            self._current, self._split_rows = self._cached_plan_output
            if self._verify_walks:
                self._start_verify_block(self._cached_verify_block)
            self.clear_preplan()
            return self._current

        addressing: dict[str, RecurrentAddressing] = ctx.plan_results[self._pool_key]

        self._current, self._split_rows = {}, {}
        for label, segments in self._group_by_label(step.segments or ()).items():
            wrapper = self._current[label] = self._build_plan(
                label, segments, addressing[label], ctx
            )
            # an eager split walk's step runs its leading decode rows apart (`GDNMixedWrapper`)
            run = wrapper.halves[2] if isinstance(wrapper, GDNMixedWrapper) else 0
            split = self._plan_split(label, [seg.span for seg in segments], addressing[label], ctx, run)
            if split is not None:
                self._split_rows[label] = split
        block = self._verify_walks.get(ctx.graph_walk) if self._verify_walks else None
        if block is not None and any(seg.span != block for seg in step.segments or ()):
            raise ValueError(f"gdn: a verify step's rows run {block} tokens each")
        if block is not None and len(self._current) != 1:
            # what a layer keeps for the rerun, and the result's rows, are one label's
            raise ValueError(f"gdn: a verify step runs one label, not {sorted(self._current)}")
        if ctx.is_preplan:
            self._preplanned = True
            self._cached_plan_output = self._current, self._split_rows
            if self._verify_walks:
                self._cached_verify_block = block
        elif self._verify_walks:
            self._start_verify_block(block)
        return self._current

    def _start_verify_block(self, block: int | None) -> None:
        """The planned step's verify block, and fresh lists for its reruns when it verifies."""
        self._verify_block = block
        if block is not None:
            self._kept_conv, self._kept_delta = [], []

    def clear_preplan(self):
        # The wrappers' plan state is overwritten by whatever plans next, so
        # an abandoned stage leaves nothing to rewind.
        self._preplanned = False
        self._cached_plan_output = None

    @staticmethod
    def _group_by_label(segments) -> dict[str, list[Segment]]:
        out: dict[str, list[Segment]] = {}
        for seg in segments:
            out.setdefault(seg.label, []).append(seg)
        return out

    def _get_wrapper(
        self, label: str, is_decode: bool, lease: SlotLease | None = None,
        split: CombinedSplit | None = None, verify_block: int | None = None,
    ) -> GDNWrapper:
        """The wrapper this (label, walk) plans into, built once and reused.

        Under capture it is keyed per (bucket, slot, label) and sized to the
        bucket, since the graph holds its buffers' addresses.
        """
        if lease is None:
            # both walks can run eagerly under one label
            kind = "split" if split is not None else "verify" if verify_block is not None else is_decode
            key, store = (label, kind), self._eager_wrappers
            bs, tok = None, None
        else:
            key = CGSlotKey(lease.bucket, lease.slot, label)
            store = self._cg_wrappers
            # A split's decode half runs on as many rows as it is sized for,
            # so it takes the bucket's; the floor is for the other wrappers,
            # whose kernels run on the step's rows whatever their buffers hold.
            bs = lease.bucket.bs if split is not None else max(self._cg_max_bs, lease.bucket.bs)
            tok = lease.bucket.num_tokens

        if key not in store:
            null_slot_id = SINK_SLOT if self._has_sink else NO_SLOT
            if split is not None:
                store[key] = GDNMixedWrapper(
                    device=self._device,
                    pad_slot_id=PAD_SLOT_ID,
                    sm_scale=self.config.sm_scale,
                    qk_l2norm=self.config.qk_l2norm,
                    prefill_dtype=self._prefill_dtype,
                    bs=bs,
                    num_tokens=tok,
                    accelerator_graph=lease is not None,
                    has_sink_state=self._has_sink,
                    null_slot_id=null_slot_id,
                    max_prefill_rows=(
                        split.max_prefill_rows(self._max_rows_in_combined, lease.bucket.bs)
                        if lease is not None else None
                    ),
                    stage_inputs=self._stage_prefill,
                )
            elif verify_block is not None:
                store[key] = GDNVerifyWrapper(
                    device=self._device,
                    pad_slot_id=PAD_SLOT_ID,
                    block=verify_block,
                    sm_scale=self.config.sm_scale,
                    qk_l2norm=self.config.qk_l2norm,
                    bs=bs,
                    accelerator_graph=lease is not None,
                    null_slot_id=null_slot_id,
                )
            elif is_decode:
                store[key] = GDNDecodeWrapper(
                    device=self._device,
                    pad_slot_id=PAD_SLOT_ID,
                    sm_scale=self.config.sm_scale,
                    qk_l2norm=self.config.qk_l2norm,
                    bs=bs,
                    accelerator_graph=lease is not None,
                    null_slot_id=null_slot_id,
                )
            else:
                store[key] = GDNPrefillWrapper(
                    device=self._device,
                    pad_slot_id=PAD_SLOT_ID,
                    sm_scale=self.config.sm_scale,
                    qk_l2norm=self.config.qk_l2norm,
                    prefill_dtype=self._prefill_dtype,
                    bs=bs,
                    num_tokens=tok,
                    accelerator_graph=lease is not None,
                    has_sink_state=self._has_sink,
                    null_slot_id=null_slot_id,
                    stage_inputs=self._stage_prefill,
                )
        return store[key]

    def _build_plan(
        self,
        label: str,
        segments: list[Segment],
        addressing: RecurrentAddressing,
        ctx: StepContext,
    ) -> GDNWrapper:
        spans = [seg.span for seg in segments]
        num_rows = len(spans)
        # a narrow, not a gather: padding rows keep pointing at the sink
        slots = addressing.slot_indices[:num_rows]

        # One kernel for the step: the chunked one unless every row is one
        # token, or always under a packed capture, which replays mixed steps.
        # A split walk's step (decode rows beside prompt rows) takes both.
        is_decode = not ctx.force_prefill and bool(spans) and all(s == 1 for s in spans)
        walk = ctx.slot_lease.bucket.graph_walk if ctx.slot_lease is not None else ctx.graph_walk
        split = self._splits.get(walk)
        every = addressing.snapshot_every
        walks = split.prefill_walks if split is not None else (walk,)
        if every and self._pool.keyed_walks(label).isdisjoint(walks):
            # a walk the KV cache doesn't key keeps no snapshots, so its graphs skip the checkpoints too
            every = 0
        assert every or not addressing.snapshots, (
            f"gdn: a {walk!r} step keeps snapshots for {label!r}, which its KV cache doesn't key there"
        )
        block = self._verify_walks.get(walk)
        if block is not None:
            wrapper = self._get_wrapper(label, False, ctx.slot_lease, verify_block=block)
            wrapper.plan(spans, slots)
            return wrapper
        checkpoints = None
        if every and ctx.slot_lease is not None:
            checkpoints = self._checkpoint_buffer(checkpoint_rows(self._cg_max_tokens, self._cg_max_bs, every))
        elif every and addressing.snapshots:
            checkpoints = self._checkpoint_buffer(sum(max(span, 1) // every for span in spans))
        if split is not None and addressing.host_slot_indices is not None:
            wrapper = self._get_wrapper(label, False, ctx.slot_lease, split=split)
            wrapper.plan(
                spans, addressing.host_slot_indices[:num_rows],
                addressing.host_has_state[:num_rows],
                addressing.snapshots, every, checkpoints,
            )
            return wrapper
        wrapper = self._get_wrapper(label, is_decode, ctx.slot_lease)
        if is_decode:
            wrapper.plan(spans, slots)
        else:
            wrapper.plan(
                spans, slots, addressing.has_state[:num_rows],
                addressing.snapshots, every, checkpoints,
            )
        return wrapper

    def _checkpoint_buffer(self, rows: int) -> torch.Tensor:
        if self._checkpoints is None or self._checkpoints.shape[0] < rows:
            geometry = self.geometry
            self._checkpoints = torch.empty(
                (rows, geometry.num_v_heads, geometry.head_v_dim, geometry.head_k_dim),
                dtype=torch.float32, device=self._device,
            )
        return self._checkpoints

    def current_plan(self, label: str | None = None) -> GDNWrapper:
        if label is None:
            label = self._default_label
        found = self._current.get(label)
        if found is None:
            raise KeyError(
                f"gdn has no plan for label {label!r}; this step planned "
                f"{sorted(self._current)}. Every label a forward runs must "
                "carry a segment in the step declaration."
            )
        return found

    # Submodule-level functionality

    @torch.compiler.disable
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        state_layer: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        label: str | None = None,
    ) -> torch.Tensor:
        """One layer's gated delta rule over this step's packed tokens.

        ``q``/``k`` are ``[total_tokens, H, K]``, ``v`` ``[total_tokens, HV,
        V]``, and the return ``[total_tokens, HV, V]``. ``state_layer`` is this
        layer's ``[max_slots, HV, V, K]`` view of the pool, updated in place.

        ``a``/``b`` are the raw gate projections, not the decay and learning
        rate. q and k are L2-normalized here only where the kernel will not do
        it (see `GDNWrapper.qk_l2norm_in_kernel`).
        """
        plan = self.current_plan(label)
        split = self._split_rows.get(self._default_label if label is None else label)
        # a split step's hand-off runs the chunked kernel itself, which normalizes nothing
        in_kernel = plan.qk_l2norm_in_kernel and (split is None or self._split_exchange == "ulysses")
        if self.config.qk_l2norm and not in_kernel:
            q, k = compiled(_l2norm_qk, dynamic_args=(0, 1))(q, k)
        # a split projection gives column views; copy only for a kernel that
        # needs them contiguous
        if not plan.takes_strided_inputs:
            v = v.contiguous()
            a = a.contiguous()
            b = b.contiguous()
        if split is None:
            if self._verify_block is None:
                return plan.run(q, k, v, a, b, state_layer, a_log, dt_bias)
            # the forward leaves the slots as they were, which is what the rerun starts from
            rerun = DeltaRerun()
            self._kept_delta.append(rerun)
            return plan.run(q, k, v, a, b, state_layer, a_log, dt_bias, rerun=rerun)
        decode, prefill, _ = plan.halves if isinstance(plan, GDNMixedWrapper) else (None, plan, 0)
        if split.run:
            # the decode run, copied: every rank runs it on every head, in place on its replica
            decode = decode.run(*self._decode_slab(split, q, k, v, a, b), state_layer, a_log, dt_bias)
        else:
            decode = None
        exchange = self._ulysses if self._split_exchange == "ulysses" else self._state_passing
        out = exchange(prefill, split, q, k, v, a, b, state_layer, a_log, dt_bias)
        if decode is not None:
            # this rank's tokens of the run lead its share
            rank, counts = split.seq_range.group.rank, split.decode_tokens
            start = sum(counts[:rank])
            out[: counts[rank]] = decode[start:start + counts[rank]].to(out.dtype)
        return out

    def _ulysses(self, prefill: GDNWrapper, split: SplitRows, q, k, v, a, b, state_layer, a_log, dt_bias):
        """A split step's prompt rows by head (``sequence_shard.ulysses``): every token of a block
        of heads, the chunked half run on it over the replica's block of the state, and the
        block's final states gathered into every replica. The decode run's tokens ride the
        exchange; the chunked half (planned eagerly past the run) doesn't read them."""
        group = split.seq_range.group
        heads = state_layer.shape[1] // group.world_size
        lo, hi = group.rank * heads, (group.rank + 1) * heads
        front, slots = split.run, split.prompt_slots

        def run(q, k, v, a, b):
            if not split.has_prompt:
                # nothing past the run (from the shared plan, so alike on every rank)
                return torch.zeros_like(v)
            block = state_layer[:, lo:hi]
            out = prefill.run(
                q[front:], k[front:], v[front:], a[front:], b[front:], block, a_log[lo:hi], dt_bias[lo:hi],
            )
            finals = group.all_gather(block.index_select(0, slots.long().clamp_min(0)), dim=1)
            scatter_rows(state_layer, slots, finals)
            return torch.cat([out.new_zeros(front, *out.shape[1:]), out]) if front else out

        return ulysses(run, q, k, v, a, b, r=split.seq_range)

    def _state_passing(self, prefill: GDNWrapper, split: SplitRows, q, k, v, a, b, state_layer, a_log, dt_bias):
        """A split step's prompt rows by token (``sequence_shard.state_passing``), as planned
        (``HandOff``): each rank runs the rows starting on it from their slots, hands off the row it
        passes on (its final, or for a middle piece the piece's transition from the identity with
        no values and its offset from zeros, which needs equal key and value dims), runs a row
        continuing into it from the state it gets, and every row's final state is gathered into
        every replica."""
        group, plan = split.seq_range.group, split.hand_off
        alpha = torch.exp(-torch.exp(a_log.float()) * torch.nn.functional.softplus(a.float() + dt_bias.float()))
        beta = torch.sigmoid(b.float())
        heads, dim_v, dim_k = state_layer.shape[1:]
        out = v.new_zeros(v.shape[0], heads, dim_v)
        finals: dict[int, torch.Tensor] = {}

        def chunked(chunk: Chunk, initial: torch.Tensor, zero_values: bool = False) -> torch.Tensor:
            # the chunked kernel over the chunk's rows here, a sequence each (with `zero_values`, its
            # second half has no values); never on an empty set, on which the kernel deadlocks
            # while the other ranks wait in the hand-off
            values = v.index_select(0, chunk.index)
            if zero_values:
                values[values.shape[0] // 2:] = 0
            got, final = gdn_kernel("chunk_gated_delta_rule", q.device)(
                q=q.index_select(0, chunk.index), k=k.index_select(0, chunk.index), v=values,
                g=alpha.index_select(0, chunk.index), beta=beta.index_select(0, chunk.index),
                scale=self.config.sm_scale, initial_state=initial.to(self._prefill_dtype), output_final_state=True,
                cu_seqlens=chunk.cu, use_qk_l2norm_in_kernel=False,
            )
            if not zero_values:
                start = 0
                for j, i in enumerate(chunk.rows):
                    span, at = int(plan.spans[i]), int(plan.offsets[i])
                    out[at:at + span] = got[start:start + span].to(out.dtype)
                    finals[i] = final[j].float()
                    start += span
            return final.float()

        if plan.fresh is not None:
            chunked(plan.fresh, gather_rows(state_layer, plan.fresh_slots, plan.fresh_has_state))
        identity = torch.eye(dim_k, device=q.device).expand(heads, dim_k, dim_k)
        transition, offset = identity, state_layer.new_zeros(heads, dim_v, dim_k, dtype=torch.float32)
        if plan.middle is not None:
            # its offset from zeros, its transition from the identity with no values
            offset, transition = chunked(plan.middle, torch.stack([torch.zeros_like(identity), identity]), True)
        elif plan.passes is not None:
            transition, offset = torch.zeros_like(identity), finals[plan.passes]
        entering = state_passing(group, transition, offset, torch.matmul)
        if plan.first is not None:
            chunked(plan.first, entering[None])
        local = [finals[i] for i in plan.rows if i in plan.ends]
        mine = torch.stack(local) if local else offset.new_zeros(0, heads, dim_v, dim_k)
        scatter_rows(state_layer, plan.ended_slots, gather_sequence(group, mine, plan.counts))
        return out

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
        """The depthwise conv over ``[q|k|v]``, before the delta rule.

        ``x`` is ``[total_tokens, conv_dim]``, ``weight``
        ``[conv_dim, kernel_size]``, and ``conv_layer`` this layer's
        ``[max_slots, conv_dim, width]`` view of the pool's conv block, updated
        in place. Padding rows carry the pool's null slot, which both conv
        kernels skip.
        """
        label = self._default_label if label is None else label
        if label in self._split_rows:
            return self._conv_split(label, x, conv_layer, weight, bias, activation)
        plan = self.current_plan(label)
        if self._verify_block is not None:
            # the verify conv leaves each window as it was; `settle` rebuilds it from these inputs
            rerun = ConvRerun()
            self._kept_conv.append(rerun)
            return plan.run_conv(
                x=x, conv_layer=conv_layer, weight=weight, bias=bias, activation=activation, rerun=rerun,
            )
        return plan.run_conv(
            x=x, conv_layer=conv_layer, weight=weight, bias=bias,
            activation=activation,
        )

    # Speculative decoding

    def verify_capabilities(self):
        """What the recurrent multi-token kernel can't run: no pool, a state that
        isn't float32, a lockstep instance of more than one rank (no test covers
        the rerun under TP yet), or a worker off CUDA or whose FlashInfer lacks
        the kernel. The first three follow from the deployment, so every rank
        answers alike; the engine agrees the last across the instance."""
        from mstar.engine.resources.spec import VerifyCapabilities

        verify = None
        if self._pool is None:
            verify = "gdn: a verifying node needs its recurrent state pool"
        elif self.state_dtype is not torch.float32:
            verify = (
                f"gdn: a verifying node's state is {self.state_dtype}; the multi-token verify kernel "
                "(flashinfer's gated_delta_rule_mtp) runs on a float32 pool only"
            )
        elif self._world_size > 1:
            verify = (
                f"gdn: a verifying node runs on one rank, not a lockstep instance of {self._world_size}; "
                "the verify rerun has no TP test yet"
            )
        else:
            verify = self._verify_kernel_refusal()
        return VerifyCapabilities(verify_refusal=verify, async_verify_refusal=None)

    @staticmethod
    def _verify_kernel_refusal() -> str | None:
        """Why this worker can't run the multi-token verify kernel, or None."""
        if not current_platform.is_cuda():
            return (
                "gdn: the multi-token verify kernel (flashinfer's gated_delta_rule_mtp) runs on CUDA, "
                f"not {current_platform.name}"
            )
        try:
            from flashinfer.gdn_decode import gated_delta_rule_mtp  # noqa: F401
        except ImportError as e:
            return f"gdn: the multi-token verify kernel (flashinfer's gated_delta_rule_mtp) doesn't import ({e})"
        return None

    def bind_verify_walk(self, walk: str, block: int, slack: int) -> None:
        """``walk`` verifies drafts, ``block`` (k + 1) tokens a row, on the recurrent
        multi-token kernel: its steps leave each row's state and conv window as
        they were, and `settle` reruns the kept tokens once the result is
        known. Compiles every variant a verify step can reach before the node
        serves; what the kernel can't run, `capabilities` refused."""
        del slack
        self._verify_walks = {**self._verify_walks, walk: block}
        if self._device.type == "cuda" and self._verify_kernel_refusal() is None:
            self._warm_verify(block)

    def _warm_verify(self, block: int) -> None:
        """Compile the multi-token kernel for every row count a verify step can run
        (the pool's request slots), forward and rerun. It JITs per tile path, which
        its batch size picks; one variant left for serving would stall a step."""
        import time

        from flashinfer.gdn_decode import gated_delta_rule_mtp

        g, device = self.geometry, self._device
        rows = self._pool.config.usable_slots
        start = time.perf_counter()
        state = torch.zeros(rows + 1, g.num_v_heads, g.head_v_dim, g.head_k_dim, device=device)
        a_log = torch.zeros(g.num_v_heads, device=device)
        for n in range(1, rows + 1):
            q = torch.zeros(n, block, g.num_k_heads, g.head_k_dim, dtype=torch.bfloat16, device=device)
            v = torch.zeros(n, block, g.num_v_heads, g.head_v_dim, dtype=torch.bfloat16, device=device)
            gates = torch.zeros(n, block, g.num_v_heads, dtype=torch.bfloat16, device=device)
            index = torch.arange(1, n + 1, dtype=torch.int32, device=device)
            for frozen in (True, False):
                gated_delta_rule_mtp(
                    q=q, k=q, v=v, initial_state=state, initial_state_indices=index, A_log=a_log, a=gates,
                    dt_bias=a_log, b=gates, scale=self.config.sm_scale, disable_state_update=frozen,
                    use_qk_l2norm=self.config.qk_l2norm,
                )
        torch.cuda.synchronize(device)
        logger.info(
            "gdn: verify kernel compiled for 1-%d rows of %d tokens, forward and rerun (%.1f s)",
            rows, block, time.perf_counter() - start,
        )

    @torch.compiler.disable
    def settle(self, kept: torch.Tensor) -> None:
        """Each layer reruns the delta rule over the block with the rejected
        tokens' gates closed, so its state ends after the kept tokens. Each conv
        window is rebuilt from the kept tokens' inputs.

        The state contract's `settle` on the Value, right after the sampler's
        verify: ``kept`` is (rows,) on the device, padding rows included, and the
        rerun reads the slots the forward left as they were; fixed shapes and no
        host reads, so it captures.

        The Value's step says it verifies, and this resource plans a verify step from its bound verify walks
        (the same walk, `bind_verify_walk` and `drafter_step`): a settle the plan didn't prepare for, or after
        no layer ran, would leave the rejected tokens in the state, so it raises."""
        if self._verify_block is None:
            raise RuntimeError(
                "gdn: settle on a step that doesn't verify: the Value's step says it does, and this resource "
                f"planned none, its walk being none of the bound verify walks {sorted(self._verify_walks)}"
            )
        if not (self._kept_conv or self._kept_delta):
            raise RuntimeError("gdn: settle on a verify step whose layers ran neither the conv nor the delta rule")
        from flashinfer.gdn_decode import gated_delta_rule_mtp

        from mstar.engine.resources.linear_attn.settle_conv import settle_conv

        if len(self._kept_conv) != len(self._kept_delta):
            # a layer's state or its conv window would keep the rejected tokens
            raise RuntimeError(
                f"gdn: a verify step ran run_conv on {len(self._kept_conv)} layers and the delta rule on "
                f"{len(self._kept_delta)}; every layer runs both"
            )
        # every layer's rows and block are the step's
        first = self._kept_delta[0]
        rows, block = first.k.shape[0], first.k.shape[1]
        # a row keeps its last token and the drafts it accepted. A real row's count is the sampler's accepted + 1,
        # already in 1..block; the clamp is for padding rows, whose count is whatever the sampler left there and
        # whose rerun goes to the sink slot, so no request's state depends on it (checking real rows here would
        # need a host read)
        kept = kept[:rows].clamp(min=1, max=block)
        live = (torch.arange(block, device=kept.device)[None, :] < kept[:, None])[..., None]
        closed = torch.full((), CLOSED_GATE, dtype=first.a.dtype, device=kept.device)
        for rerun in self._kept_delta:
            k, a, b = rerun.k, rerun.a, rerun.b
            # the outputs are discarded: k stands in for q
            gated_delta_rule_mtp(
                q=k, k=k, v=rerun.v, initial_state=rerun.state,
                initial_state_indices=rerun.index, A_log=rerun.a_log, a=torch.where(live, a, closed),
                dt_bias=rerun.dt_bias, b=torch.where(live, b, closed), scale=rerun.scale,
                output=rerun.out, disable_state_update=False, use_qk_l2norm=rerun.qk_l2norm,
            )
        for rerun in self._kept_conv:
            settle_conv(rerun.conv, rerun.slots, kept - 1, rerun.x, block, rerun.null_slot_id)
        self._kept_conv, self._kept_delta = [], []

    # Engine lifecycle

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
    ) -> None:
        del slots
        # A floor under every capture wrapper's row count, so none reallocates
        # if a wider layout reaches it; announced before any bucket plans.
        self._cg_max_bs = max(self._cg_max_bs, max_bs)
        self._cg_max_tokens = max(self._cg_max_tokens, max_seq_len)

    def cleanup(self):
        self._cg_wrappers.clear()
        self._eager_wrappers.clear()
        self._current.clear()
        self._split_rows.clear()
        self._checkpoints = None

