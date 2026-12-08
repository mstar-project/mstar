"""Gated delta rule, on the kernels a ``GDNKernels`` names for this platform.

One kernel per batch: all-one-token rows take the recurrent decode path, a
verify step (`LinearAttnStep.speculative`) the recurrent multi-token path,
anything else the prefill path, which also handles span-1 and zero-span padding.

The pool's plan result arrives through ``ctx.plan_results`` and its per-layer
block as a plain tensor argument to ``run``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence

import torch

from mstar.distributed.communication import gather_sequence
from mstar.engine.resources.base import BucketKey, CGSlotKey, CGSlotSpec, Resource
from mstar.engine.resources.linear_attn.base import (
    Chunk,
    LinearAttnManager,
    SplitRows,
    gather_rows,
    scatter_rows,
)
from mstar.engine.resources.linear_attn.config import (
    LinearAttnConfig,
    LinearAttnStep,
    gdn_verify_refusal,
)
from mstar.engine.resources.linear_attn.gdn_kernels import GDNKernels, gdn_kernel
from mstar.engine.resources.linear_attn.wrappers import (
    CLOSED_GATE,
    ConvRerun,
    DeltaRerun,
    GDNDecodeWrapper,
    GDNMixedWrapper,
    GDNPrefillWrapper,
    GDNVerifyWrapper,
    GDNWrapper,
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


class GDNManager(LinearAttnManager):
    supports_split_steps = True
    # the state is the recurrent pool's, which a drop zeroes
    supports_drop = True
    # Speculative decoding. The most tokens a verify step runs a row (`bind_verify`, the Value's verify_span), 1 on a
    # node that never verifies; the block of the step that took its plan last, None unless it verifies; and that
    # step's reruns, one a layer in the order its layers ran the conv and the delta rule, which `settle` runs. Class
    # defaults: only a verify step's plan gives the instance lists of its own.
    _verify_span: int = 1
    _verify_block: int | None = None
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
        kernels: GDNKernels,
        max_rows_in_combined: Mapping[str, int | None] | None = None,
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
        # chosen once, by `LinearAttnManager.build`; every wrapper runs these
        self._kernels = kernels

        # See `build_cuda_graph_buffers`.
        self._cg_max_bs = 0
        self._cg_max_tokens = 0
        self._cg_wrappers: dict[CGSlotKey, GDNWrapper] = {}
        # buckets `can_capture_step` refuses: warmed on the eager wrappers, which run them when serving
        self._eager_buckets: set[BucketKey] = set()
        # each capture bucket a runner gave (`note_capture_buckets`) to the longest row of a bucket a step of a
        # split's walks replays, of that runner's buckets; None where the runner gave none of a split walk
        self._split_walk_tokens: dict[BucketKey, int | None] = {}
        # The prefills' state checkpoints, sized once to the largest bucket and
        # shared: one forward runs at a time, and each graph holds the address.
        # An eager step fits it (`RecurrentStatePool._checkpoint_every`), and
        # without graphs it grows to the largest step.
        self._checkpoints: torch.Tensor | None = None
        self._pool: RecurrentStatePool | None = None

        # (label, kind) -> wrapper, the kind a split, a verify block or whether every row is one token
        self._eager_wrappers: dict[tuple[str, object], GDNWrapper] = {}

        self._current: dict[str, GDNWrapper] = {}
        # label -> this rank's share of it, for a label the step splits over SP ranks
        self._split_rows: dict[str, SplitRows] = {}

        # Pre-planning mutates no live state, so staging is just caching the
        # result, with its verify block.
        self._preplanned = False
        self._cached_plan_output: tuple[dict[str, GDNWrapper], dict[str, SplitRows], int | None] | None = None

    def max_repeats(self, step, ctx) -> int:
        return ANY_REPEATS  # decode addresses the pool by slot alone

    def resident_refusal(self) -> str | None:
        # decode addresses the pool by slot alone, which the pool's table holds. Resident decode on a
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
            # a replayed decode wrapper reads only the pool's slots, which its graph fills
            return self._current
        self.reset_default_cursors()
        if self._preplanned:
            self._current, self._split_rows, block = self._cached_plan_output
            self._start_verify(block)
            self.clear_preplan()
            return self._current

        block = self._verify_block_of(step) if step.speculative else None
        addressing: dict[str, RecurrentAddressing] = ctx.plan_results[self._pool_key]

        self._current, self._split_rows = {}, {}
        for label, segments in self._group_by_label(step.segments or ()).items():
            wrapper = self._current[label] = self._build_plan(
                label, segments, addressing[label], ctx, block,
            )
            # an eager split walk's step runs its leading decode rows apart (`GDNMixedWrapper`)
            run = wrapper.halves[2] if isinstance(wrapper, GDNMixedWrapper) else 0
            split = self._plan_split(label, [seg.span for seg in segments], addressing[label], ctx, run)
            if split is not None:
                self._split_rows[label] = split
        if ctx.is_preplan:
            # the running step keeps its block and reruns until this plan is taken
            self._preplanned = True
            self._cached_plan_output = self._current, self._split_rows, block
        else:
            self._start_verify(block)
        return self._current

    def _verify_block_of(self, step: LinearAttnStep) -> int:
        """The tokens each row of a verify step runs: one label, and one block of 1 to `_verify_span` on every row."""
        if self._verify_span == 1:
            raise ValueError("gdn: a verify step on a Value that declares no verify_span above 1")
        spans = sorted({seg.span for seg in step.segments or ()})
        if len(spans) != 1 or not 1 <= spans[0] <= self._verify_span:
            raise ValueError(f"gdn: a verify step runs one block of 1 to {self._verify_span} tokens a row, and its "
                             f"rows run {spans}")
        labels = sorted({seg.label for seg in step.segments})
        if len(labels) != 1:
            # what a layer keeps for the rerun is one label's
            raise ValueError(f"gdn: a verify step runs one label, not {labels}")
        return spans[0]

    def _start_verify(self, block: int | None) -> None:
        """The step that takes its plan: its verify block, and fresh lists for its reruns when it verifies."""
        if self._verify_span == 1:
            return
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
        bucket, since the graph holds its buffers' addresses. A bucket that is not
        captured runs on the eager wrappers, warm-up included.
        """
        if lease is not None and lease.bucket in self._eager_buckets:
            lease = None
        if lease is None:
            # every walk can run eagerly under one label
            kind = "split" if split is not None else ("verify", verify_block) if verify_block is not None else is_decode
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
                    bs=bs,
                    num_tokens=tok,
                    accelerator_graph=lease is not None,
                    has_sink_state=self._has_sink,
                    null_slot_id=null_slot_id,
                    max_prefill_rows=(
                        split.max_prefill_rows(self._max_rows_in_combined, lease.bucket.bs)
                        if lease is not None else None
                    ),
                    kernels=self._kernels,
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
                    bs=bs,
                    accelerator_graph=lease is not None,
                    null_slot_id=null_slot_id,
                    kernels=self._kernels,
                )
            else:
                store[key] = GDNPrefillWrapper(
                    device=self._device,
                    pad_slot_id=PAD_SLOT_ID,
                    bs=bs,
                    num_tokens=tok,
                    accelerator_graph=lease is not None,
                    has_sink_state=self._has_sink,
                    null_slot_id=null_slot_id,
                    kernels=self._kernels,
                    # a step of the bucket plans its rows (a replay pads to them)
                    rows=lease.bucket.bs if lease is not None else None,
                )
        wrapper = store[key]
        # a captured bucket's wrapper is keyed by its slot alone, and a verify step's graph holds its block's buffers
        built = wrapper.block if isinstance(wrapper, GDNVerifyWrapper) else None
        if built != verify_block:
            raise ValueError(f"gdn: bucket {key} captured with verify block {built}, and a step on it runs "
                             f"{verify_block}: a bucket's steps all verify one block, or none does")
        return wrapper

    def _build_plan(
        self,
        label: str,
        segments: list[Segment],
        addressing: RecurrentAddressing,
        ctx: StepContext,
        verify_block: int | None = None,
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
        if verify_block is not None:
            if split is not None:
                raise ValueError(f"gdn: a verify step on walk {walk!r}, which splits into prompt and decode rows, and "
                                 "every row of a verify step runs one block")
            wrapper = self._get_wrapper(label, False, ctx.slot_lease, verify_block=verify_block)
            wrapper.plan(spans, slots)
            return wrapper
        every = addressing.snapshot_every
        walks = split.prefill_walks if split is not None else (walk,)
        if every and self._pool.keyed_walks(label).isdisjoint(walks):
            # a walk the KV cache doesn't key keeps no snapshots, so its graphs skip the checkpoints too
            every = 0
        assert every or not addressing.snapshots, (
            f"gdn: a {walk!r} step keeps snapshots for {label!r}, which its KV cache doesn't key there"
        )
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
        # A split projection gives column views. A kernel that doesn't read them
        # strided gets each packed, which costs nothing where it already is (q
        # and k out of the L2 norm above).
        if not plan.takes_strided_inputs:
            q, k, v, a, b = (t.contiguous() for t in (q, k, v, a, b))
        if isinstance(plan, GDNVerifyWrapper):
            # the forward leaves the slots as they were, which is what the rerun starts from
            out, rerun = plan.verify(q, k, v, a, b, state_layer, a_log, dt_bias)
            self._kept_delta.append(rerun)
            return out
        if split is None:
            return plan.run(q, k, v, a, b, state_layer, a_log, dt_bias)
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
        exchange; the chunked half (planned eagerly past the run) doesn't read them. FlashInfer's
        kernels only: the block is a view strided along heads, which AITER's prefill won't update
        in place, and the spec refuses every split step on AITER at startup
        (`LinearAttnSpec.split_step_refusals`)."""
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
        every replica. FlashInfer's kernels only: the spec refuses every split step on AITER at
        startup (`LinearAttnSpec.split_step_refusals`)."""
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
                scale=self.config.sm_scale, initial_state=initial.to(self._kernels.prefill_dtype),
                output_final_state=True,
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
        if isinstance(plan, GDNVerifyWrapper):
            # the verify conv leaves each window as it was; `settle` rebuilds it from these inputs
            out, rerun = plan.verify_conv(x=x, conv_layer=conv_layer, weight=weight, bias=bias, activation=activation)
            self._kept_conv.append(rerun)
            return out
        return plan.run_conv(
            x=x, conv_layer=conv_layer, weight=weight, bias=bias,
            activation=activation,
        )

    # Speculative decoding

    def bind_verify(self, span: int) -> None:
        """Verify steps of up to ``span`` tokens a row on the multi-token kernel, from the binding of a Value whose
        ``verify_span`` is ``span``: a step leaves each row's state and conv window as they were, and `settle` reruns
        the kept tokens. Refuses what the kernel can't run, and compiles its variants before the node serves."""
        if span == self._verify_span:
            return
        if self._verify_span != 1:
            raise ValueError(f"gdn: a Value with verify_span {span} on a resource bound to verify {self._verify_span}")
        refusal = self._verify_refusal()
        if refusal is not None:
            raise ValueError(f"gdn: a Value with verify_span {span}, and {refusal}")
        self._verify_span = span
        if self._device.type == "cuda":
            self._warm_verify(span)

    def _verify_refusal(self) -> str | None:
        """Why this rank can't run verify steps, or None. Each cause follows from the deployment, alike on every rank
        of the node; validation reports the state dtype and rank count first (`gdn_verify_refusal`)."""
        # a YAML state_dtype; a declared one is the binding's refusal (`GDN.check`)
        refusal = gdn_verify_refusal(self.state_dtype, self._world_size)
        if refusal is not None:
            return refusal
        if self._pool is not None and self._pool.config.prefix_slots:
            # the settle's kept counts stay on the device, so nothing moves `SlotState.tokens` back to them. Left to
            # the bind: the pool keeps snapshots only where the engine opens its prefix cache (`opening_prefix_caches`,
            # over the built specs and the placement), and zeroes prefix_slots elsewhere
            return (f"the pool keeps {self._pool.config.prefix_slots} prefix snapshots (prefix_slots), placed at each "
                    "row's token count, and the pool's commit counts a verify step's whole block, rejected tokens "
                    "included")
        kernel_refusal = self._kernels.verify_refusal()
        if kernel_refusal is not None:
            return kernel_refusal
        try:
            gdn_kernel("gated_delta_rule_mtp", self._device)
        except ImportError as e:
            return f"the multi-token kernel, FlashInfer's gated_delta_rule_mtp, doesn't import ({e})"
        return None

    def _warm_verify(self, block: int) -> None:
        """Compile the multi-token kernel for a verify step's row counts, forward and rerun: it compiles once per tile
        path, which rows x value heads picks (inline to 128, warp-specialized above), and a variant first met while
        serving stalls a step."""
        import time

        g, device = self.geometry, self._device
        mtp = gdn_kernel("gated_delta_rule_mtp", device)
        start = time.perf_counter()
        counts = sorted({1, 128 // g.num_v_heads + 1})
        state = torch.zeros(counts[-1] + 1, g.num_v_heads, g.head_v_dim, g.head_k_dim, device=device)
        a_log = torch.zeros(g.num_v_heads, device=device)
        for n in counts:
            q = torch.zeros(n, block, g.num_k_heads, g.head_k_dim, dtype=torch.bfloat16, device=device)
            v = torch.zeros(n, block, g.num_v_heads, g.head_v_dim, dtype=torch.bfloat16, device=device)
            gates = torch.zeros(n, block, g.num_v_heads, dtype=torch.bfloat16, device=device)
            index = torch.arange(1, n + 1, dtype=torch.int32, device=device)
            for frozen in (True, False):
                mtp(q=q, k=q, v=v, initial_state=state, initial_state_indices=index, A_log=a_log, a=gates,
                    dt_bias=a_log, b=gates, scale=self.config.sm_scale, disable_state_update=frozen,
                    use_qk_l2norm=self.config.qk_l2norm)
        torch.cuda.synchronize(device)
        logger.info("gdn: verify kernel compiled for %s rows of %d tokens, forward and rerun (%.1f s)",
                    counts, block, time.perf_counter() - start)

    # Why GDN reruns the kept tokens in the step instead of replaying them at the next step, as KDA does. First, a
    # replay keeps each slot's last block in the pool between steps, and needs a kernel that reads it back. KDA's own
    # Triton kernels do. FlashInfer 0.7.2 has one for GDN only on SM100 and SM103, for a float32 state with K = V = 128
    # and blocks of 3 or more tokens (`gated_delta_rule_mtp(cache_replayssm=True)`, then
    # `gated_delta_rule_replayssm_commit`); on any other GPU, and for shorter blocks or other head dims, GDN would
    # need a kernel of its own. Second, the rerun keeps nothing between steps, so the Value stays readable whole, and
    # it runs the kernel the forward already runs.
    @torch.compiler.disable
    def settle(self, kept: torch.Tensor) -> None:
        """Each layer reruns the delta rule over the block with the rejected tokens' gates closed, so its state ends
        after the kept tokens, and each conv window is rebuilt from the kept tokens' inputs. The state contract's
        `settle` on the Value: ``kept`` is (rows,) on the device, padding rows included, and the rerun reads the slots
        the forward left as they were; fixed shapes and no host reads, so it captures. Raises on a step this resource
        didn't plan as a verify step or whose layers didn't all run, which would leave rejected tokens in the state."""
        if self._verify_block is None:
            raise RuntimeError("gdn: settle on a step that doesn't verify: the Value's step says it does, and this "
                               "resource planned no verify step")
        if not self._kept_delta or len(self._kept_conv) != len(self._kept_delta):
            raise RuntimeError(f"gdn: a verify step ran the conv on {len(self._kept_conv)} layers and the delta rule "
                               f"on {len(self._kept_delta)}, and every layer runs both before its settle")
        from mstar.engine.resources.linear_attn.settle_conv import settle_conv

        first = self._kept_delta[0]
        rows, block = first.k.shape[0], first.k.shape[1]
        mtp = gdn_kernel("gated_delta_rule_mtp", kept.device)
        # A real row's count is the verdict's, 1 to block. The clamp is for padding rows, whose count is whatever the
        # sampler left there and whose rerun goes to the sink, so no request's state depends on it.
        kept = kept[:rows].clamp(min=1, max=block)
        live = (torch.arange(block, device=kept.device)[None, :] < kept[:, None])[..., None]
        closed = torch.full((), CLOSED_GATE, dtype=first.a.dtype, device=kept.device)
        for rerun in self._kept_delta:
            # the outputs are discarded: k stands in for q
            mtp(q=rerun.k, k=rerun.k, v=rerun.v, initial_state=rerun.state, initial_state_indices=rerun.index,
                A_log=rerun.a_log, a=torch.where(live, rerun.a, closed), dt_bias=rerun.dt_bias,
                b=torch.where(live, rerun.b, closed), scale=rerun.scale, output=rerun.out,
                disable_state_update=False, use_qk_l2norm=rerun.qk_l2norm)
        for rerun in self._kept_conv:
            settle_conv(rerun.conv, rerun.slots, kept, rerun.x, block, rerun.null_slot_id)
        self._kept_conv, self._kept_delta = [], []

    # Engine lifecycle

    def build_accelerator_graph_buffers(
        self, slots: list[CGSlotSpec], max_bs: int, max_seq_len: int,
    ) -> None:
        eager = [spec for spec in slots if not self._captures(spec)]
        if eager:
            # the runners name the buckets; this says why, once, with the setting that moves the bound
            first = min(eager, key=lambda spec: spec.max_row_tokens)
            logger.info(
                "GDN runs %d capture buckets eagerly: %s", len({spec.bucket for spec in eager}),
                self._kernels.uncapturable_prefill(
                    first.max_row_tokens, self._prefill_rows(first), self._split_walk_bound(first),
                    first.num_tokens,
                ),
            )
        self._eager_buckets.update(spec.bucket for spec in eager)
        # A floor under every capture wrapper's row count, so none reallocates
        # if a wider layout reaches it; announced before any bucket plans.
        self._cg_max_bs = max(self._cg_max_bs, max_bs)
        self._cg_max_tokens = max(self._cg_max_tokens, max_seq_len)

    def can_capture_step(self, step: LinearAttnStep, spec: CGSlotSpec | None = None) -> bool:
        return super().can_capture_step(step, spec) and (spec is None or self._captures(spec))

    def note_capture_buckets(
        self, specs: Sequence[CGSlotSpec], step_tokens: Callable[[CGSlotSpec], int | None],
    ) -> None:
        """Keep, for each bucket given, the longest row of a bucket of the
        same runner that a step of a split's walks replays: a mixed step's and
        its prompts' own (Qwen3.5's ``mixed`` and ``prefill_text``). Of each
        capture and batch size, that is the bucket of the rung
        `apply_token_ladders` would trim its ladder to, the first that holds
        the most tokens such a step runs (``step_tokens``, the step budget), or
        the longest where the steps have no bound. It is the chunked kernel's
        default captured bound (`AiterGDNKernels.captured_prefill_bound`), so a
        longer bucket, one no text step fills or a media prompt prefilled whole
        as one row, runs eagerly.

        An answer about a bucket reads its own runner's bound (None where that
        runner has no split walk's bucket), whatever order the runners prepare
        or ask in. Two runners may not give the same bucket: its bound, its
        place in the eager set and its capture wrappers are kept by bucket,
        not by runner, so one runner's answer would choose the other's kernel.
        No model shares a GDN resource that way (Qwen3.5's is its LLM node's
        alone, captured whole); such a layout fails here, at load."""
        # deferred: the config module imports the resources package
        from mstar.engine.accelerator_graph_config import held_rung

        # each runner gives its buckets once, as it prepares (`cleanup` forgets them)
        shared = {spec.bucket for spec in specs} & self._split_walk_tokens.keys()
        if shared:
            raise ValueError(
                f"two capture runners share this GDN resource and both capture {sorted(map(str, shared))[:3]}: "
                "GDN keeps a bucket's capture answer, eager set and wrappers by bucket, not by runner, so "
                "one runner would replay the kernel the other's answer chose. Give the runners' captures "
                "their own walks or key (additional_key_info)"
            )

        walks = {walk for split in self._splits.values() for walk in (split.combined_walk, *split.prefill_walks)}
        # (capture, batch size) -> one of its buckets, for the step bound, and its rungs, each
        # rung's bucket's longest row
        ladders: dict[tuple[int | None, int], tuple[CGSlotSpec, dict[int, int]]] = {}
        for spec in specs:
            if spec.bucket.graph_walk in walks:
                _, rows = ladders.setdefault((spec.config_idx, spec.bs), (spec, {}))
                # a rung counts the step's tokens, as the ladder `apply_token_ladders` trims does
                rows[spec.num_tokens // spec.config.total_tokens_multiplier] = spec.max_row_tokens
        bound = max((
            rows[held_rung(list(rows), step_tokens(spec))] for spec, rows in ladders.values()
        ), default=None)
        self._split_walk_tokens.update((spec.bucket, bound) for spec in specs)

    def _split_walk_bound(self, spec: CGSlotSpec) -> int | None:
        """The bound `note_capture_buckets` kept for ``spec``'s runner, None for a bucket no runner gave."""
        return self._split_walk_tokens.get(spec.bucket)

    def _captures(self, spec: CGSlotSpec) -> bool:
        # A bucket whose steps take the decode kernel alone captures on every
        # backend: one-token rows (`_build_plan`), outside a packed capture,
        # which forces the prefill kernel, and a split walk, whose fresh
        # one-token rows are prompts. Any other takes a prefill kernel, which
        # captures where the backend can, its cost growing with the longest row.
        decodes = spec.max_row_tokens <= 1 and not spec.forces_prefill and spec.bucket.graph_walk not in self._splits
        return decodes or self._kernels.uncapturable_prefill(
            spec.max_row_tokens, self._prefill_rows(spec), self._split_walk_bound(spec), spec.num_tokens,
        ) is None

    def _prefill_rows(self, spec: CGSlotSpec) -> int:
        """How many rows the prefill kernel of a capture of ``spec`` plans, as
        `_get_wrapper` builds it: a split walk's prefill half
        (`GDNMixedWrapper.prefill_rows`), otherwise the bucket's rows."""
        split = self._splits.get(spec.bucket.graph_walk)
        if split is not None:
            return GDNMixedWrapper.prefill_rows(split.max_prefill_rows(self._max_rows_in_combined, spec.bs))
        return spec.bs

    def cleanup(self):
        self._cg_wrappers.clear()
        self._eager_buckets.clear()
        self._eager_wrappers.clear()
        self._current.clear()
        self._split_rows.clear()
        self._split_walk_tokens.clear()
        self._checkpoints = None
        self._kept_conv, self._kept_delta, self._verify_block = (), (), None

