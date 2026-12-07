"""Per-(bucket, slot, label) state for the two GDN walks.

A wrapper owns the buffers its kernels launch against. A captured graph holds
their addresses, so they are sized to the bucket on first plan and never
reallocated: a `torch.zeros` firing on a later, larger layout means a replay
reads freed memory.
"""
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from mstar.engine.resources.linear_attn.base import gather_rows, scatter_rows
from mstar.engine.resources.linear_attn.gdn_stage import stage_gdn_prefill_inputs
from mstar.platforms.compile import compiled
from mstar.utils.h2d import to_device_nonblocking

# Must match `BLOCK_M` in mstar/utils/causal_conv1d/kernels.py, which passes it
# as an explicit constexpr rather than autotuning it.
_CONV_BLOCK_M = 8


class GDNWrapper(ABC):
    def __init__(
        self,
        device: torch.device,
        pad_slot_id: int,
        sm_scale: float | None=None,
        qk_l2norm: bool=True,
        num_tokens: int | None=None,
        bs: int | None=None,
        accelerator_graph: bool=False,
        null_slot_id: int = 0,
    ):
        if accelerator_graph and (num_tokens is None or bs is None):
            # Every capacity below is `max(this layout, the bucket)`; without
            # the bucket it degrades to the layout and reallocates.
            raise ValueError(
                "a capture-mode GDN wrapper needs its bucket's num_tokens and "
                f"bs to size static buffers; got {num_tokens} and {bs}"
            )
        self._pad_slot_id = pad_slot_id
        # The pool's slot for rows with no request (its sink, or -1 with the
        # sink off). The conv kernels skip rows with this slot; their default
        # of 0 would skip a real request in slot 0 when the sink is off.
        self._null_slot_id = null_slot_id
        self._max_num_tokens = num_tokens
        self._bs = bs
        self._accelerator_graph = accelerator_graph
        self._capacity = -1
        self._sm_scale = sm_scale
        self._qk_l2norm = qk_l2norm
        self._device = device

    # Whether this wrapper's kernel honours its own q/k L2-norm flag. The SM90
    # chunked kernel takes one and ignores it, returning NaN once a sequence is
    # long enough to matter, so the prefill path is normalised by the caller.
    qk_l2norm_in_kernel: bool = False
    # Whether the kernel reads strided `v`/`a`/`b` (column views of the fused
    # projection and conv output) as they are, sparing the caller a copy each.
    takes_strided_inputs: bool = False

    @abstractmethod
    def plan(self, *args, **kwargs):
        pass

    @abstractmethod
    def run_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
    ) -> torch.Tensor:
        pass

    @abstractmethod
    def run(self, *args, **kwargs) -> torch.Tensor:
        pass


@dataclass(frozen=True)
class GDNPrefillPlan:
    """Rows of any span, including 1 and 0."""

    slots: torch.Tensor       # [n] int32
    cu_seqlens: torch.Tensor  # [n + 1] int64
    has_state: torch.Tensor   # [n] bool, False where the slot reads as zeros
    num_rows: int

    # 1 on a real token, 0 on a capture bucket's padded tail. The chunked
    # kernel works a whole 64-token chunk at a time and masks to cu_seqlens
    # afterwards, so a non-finite value in the tail poisons the sum
    token_mask: torch.Tensor  # [padded_tokens] float32


@dataclass(frozen=True)
class ConvMetadata:
    """Launch geometry for the varlen conv kernel, precomputed at plan time.

    The kernel otherwise derives it in its grid lambda with a D2H and H2D,
    which capture forbids.
    """

    nums_dict: dict
    batch_ptr: torch.Tensor
    token_chunk_offset_ptr: torch.Tensor


def gdn_kernel(name: str, device: torch.device):
    """FlashInfer's GDN kernel ``name`` (its chunked prefill, its decode or its multi-token step), or on a CPU
    tensor its torch stand-in (`gdn_cpu`), so the resource's paths run in a test without a GPU; no CUDA tensor
    reaches the stand-in."""
    if device.type == "cpu":
        from mstar.engine.resources.linear_attn import gdn_cpu

        return getattr(gdn_cpu, name)
    if name == "chunk_gated_delta_rule":
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        return chunk_gated_delta_rule
    if name == "gated_delta_rule_mtp":
        from flashinfer.gdn_decode import gated_delta_rule_mtp

        # the function is exported whether or not the kernel under it imported, which the module's flag says:
        # amd-flashinfer 0.6.18 builds no CuTe kernels, and a call raises TypeError
        if not getattr(sys.modules["flashinfer.gdn_decode"], "_MTP_AVAILABLE", True):
            raise ImportError("flashinfer.gdn_decode exports gated_delta_rule_mtp, but the kernel under it didn't "
                              "import (its _MTP_AVAILABLE is False)")
        return gated_delta_rule_mtp
    from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

    return gated_delta_rule_decode_pretranspose


def _conv_programs(spans: Sequence[int]) -> tuple[list[int], list[int]]:
    """The varlen conv kernel's programs over rows ``spans``: one per ``_CONV_BLOCK_M`` chunk of each
    row, as (row, chunk) pairs."""
    rows, offsets = [], []
    for row, span in enumerate(spans):
        chunks = -(-span // _CONV_BLOCK_M)  # ceil
        rows.extend([row] * chunks)
        offsets.extend(range(chunks))
    return rows, offsets


def conv_metadata(spans: Sequence[int], device: torch.device) -> ConvMetadata:
    """``ConvMetadata`` for an eager conv over rows ``spans``, sized to them, uploaded in one copy:
    without it the kernel builds it in its grid lambda, a host sync per call."""
    rows, offsets = _conv_programs(spans)
    block = to_device_nonblocking(np.array(rows + offsets, dtype=np.int32), device)
    needed = len(rows)
    batch_ptr, offset_ptr = block[:needed], block[needed:]
    return ConvMetadata(
        nums_dict={_CONV_BLOCK_M: {
            "tot": needed, "mlist_len": needed, "mlist": None, "offsetlist": None,
            "batch_ptr": batch_ptr, "token_chunk_offset_ptr": offset_ptr,
        }},
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=offset_ptr,
    )


def _with_room(t: torch.Tensor, rows: int) -> torch.Tensor:
    """``t`` with ``rows`` zeroed rows appended along dim 0."""
    return torch.cat((t, t.new_zeros((rows, *t.shape[1:]))), dim=0)


# The chunked path's elementwise work around its kernels, compiled into one
# kernel each: run eagerly, it was a dozen launches per layer and about a
# third of a long prefill's GPU time on Qwen3.5-0.8B. The callers mark only the
# token dim dynamic (``compiled``'s ``dynamic_args``), so the head dim stays static.


def _masked_rows(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``x`` with its rows where ``mask`` is 0 zeroed, by select (they can hold inf)."""
    return torch.where(mask[: x.shape[0], None].bool(), x, torch.zeros((), dtype=x.dtype, device=x.device))


def _chunked_gates(
    a: torch.Tensor, b: torch.Tensor,
    a_log: torch.Tensor, dt_bias: torch.Tensor, mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The decay (exponentiated, as FlashInfer takes it) and the learning
    rate the chunked kernel reads, from the raw gate projections. The decode
    kernel forms them from the same two weights, so the formula lives here
    and there alike. Masked tokens get decay 1 and rate 0."""
    keep = mask[: a.shape[0], None].bool()
    zero = torch.zeros((), dtype=torch.float32, device=a.device)
    g = -torch.exp(a_log.float()) * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float())
    return torch.exp(torch.where(keep, g, zero)), torch.where(keep, beta, zero)


class GDNPrefillWrapper(GDNWrapper):
    def __init__(
        self,
        device: torch.device,
        pad_slot_id: int,
        sm_scale: float | None=None,
        qk_l2norm: bool=True,
        prefill_dtype: torch.dtype = torch.float32,
        num_tokens: int | None=None,
        bs: int | None=None,
        has_sink_state: bool = True,
        accelerator_graph: bool=False,
        null_slot_id: int = 0,
        stage_inputs: bool = False,
    ):
        super().__init__(
            device=device,
            pad_slot_id=pad_slot_id,
            sm_scale=sm_scale,
            qk_l2norm=qk_l2norm,
            num_tokens=num_tokens,
            bs=bs,
            accelerator_graph=accelerator_graph,
            null_slot_id=null_slot_id,
        )
        self._has_sink_state = has_sink_state
        # `gdn_stage_applies`: one kernel prepares q/k/v and the gates. It also
        # normalizes q and k and reads the strided views as they are.
        self._stage_inputs = stage_inputs
        self.qk_l2norm_in_kernel = stage_inputs
        self.takes_strided_inputs = stage_inputs
        # What this arch's chunked kernel reads as its packed state; the
        # manager picks it off the device capability.
        self._prefill_dtype = prefill_dtype

        self._rows_capacity = -1
        self._mask_capacity = -1
        self._cu_buffer: torch.Tensor | None = None
        self._mask: torch.Tensor | None = None
        self._plan_state: GDNPrefillPlan | None = None
        self._plan_borrowed = 0

        # Conv buffers: batch_ptr and offset_ptr are the two halves of one
        # block, staged in one copy
        self._conv_block: torch.Tensor | None = None
        self._batch_ptr: torch.Tensor | None = None
        self._offset_ptr: torch.Tensor | None  = None
        self._conv_metadata: ConvMetadata | None = None
        self._seqlens_cpu: torch.Tensor | None = None
        self._stage = _PinnedIndexStage()

        # Snapshots: the kernel checkpoints every row's state each `_every`
        # tokens, and the ones a row keeps are scattered into snapshot slots.
        # `_snapshot_index` holds, per snapshot, the checkpoint, the token it
        # ends at, and the slot. Padding entries write the sink.
        self._every = 0
        self._checkpoint_cu: torch.Tensor | None = None
        self._snapshot_index: torch.Tensor | None = None
        self._num_snapshots = 0
        self._checkpoints: torch.Tensor | None = None
        self._num_checkpoints = 0
        self._conv_taps: torch.Tensor | None = None

    def _plan_conv(
        self, spans: list[int],
    ):
        # Build Launch geometry for this step's conv; see `ConvMetadata`
        block = _CONV_BLOCK_M
        rows, offsets = _conv_programs(spans)

        needed = len(rows)
        if self._accelerator_graph:
            capacity = max(
                needed, self._max_num_tokens // block + self._bs, 1,
            )
        else:
            capacity = max(needed, 1)

        if capacity > self._capacity:
            self._conv_block = torch.zeros(2 * capacity, dtype=torch.int32, device=self._device)
            self._batch_ptr = self._conv_block[:capacity]
            self._offset_ptr = self._conv_block[capacity:]
            self._capacity = capacity

        # both halves whole, the tail on the pad id, in one copy
        host = np.full(2 * self._capacity, self._pad_slot_id, dtype=np.int32)
        host[:needed] = rows
        host[self._capacity:self._capacity + needed] = offsets
        self._stage.upload("conv", host, self._conv_block)

        self._seqlens_cpu = torch.tensor(spans, dtype=torch.int32)
        self._conv_metadata = ConvMetadata(
            nums_dict={
                block: {
                    # the whole buffer, so the grid does not move between
                    # replays of one bucket
                    "tot": self._capacity,
                    "mlist_len": len(rows),
                    # unread when batch_ptr is set, but the kernel looks them up
                    "mlist": None,
                    "offsetlist": None,
                    "batch_ptr": self._batch_ptr,
                    "token_chunk_offset_ptr": self._offset_ptr,
                }
            },
            batch_ptr=self._batch_ptr,
            token_chunk_offset_ptr=self._offset_ptr,
        )


    def _build_cu_buffer(self, spans: list[int]):
        num_rows = len(spans)
        # Sized to the bucket under capture, not to this layout: one bucket
        # replays at several row counts, and the first one planned is not
        # necessarily the widest.
        capacity = max(num_rows, self._bs) if self._accelerator_graph else num_rows
        if capacity > self._rows_capacity:
            self._cu_buffer = torch.zeros(
                capacity + 1, dtype=torch.int64, device=self._device
            )
            self._rows_capacity = capacity

        cu = np.zeros(num_rows + 1, dtype=np.int64)
        np.cumsum(spans, out=cu[1:])
        self._stage.upload("cu", cu, self._cu_buffer)

    def _build_mask(
        self, total_tokens: int
    ):
        if self._accelerator_graph:
            # `+ _bs` covers the room `run` adds for the padding rows' tokens
            capacity = max(self._max_num_tokens + self._bs, total_tokens)
        else:
            capacity = total_tokens
        if capacity > self._mask_capacity:
            self._mask = torch.zeros(
                capacity, dtype=torch.float32, device=self._device
            )
            self._mask_capacity = capacity
        host = np.zeros(self._mask_capacity, dtype=np.float32)
        host[:total_tokens] = 1.0
        self._stage.upload("mask", host, self._mask)

    def plan(
        self,
        spans: list[int],
        slots: torch.Tensor,
        has_state: torch.Tensor,
        snapshots: Sequence[tuple[int, int, int]] = (),
        every: int = 0,
        checkpoints: torch.Tensor | None = None,
    ):
        # Before the fixup below: the tokens it hands the padding rows sit past
        # the real ones, where the mask zeroes them.
        self._plan_tokens = sum(spans)
        self._plan_borrowed = sum(1 for span in spans if span == 0)
        # A padding row covers no tokens of its own, and a zero-length segment
        # deadlocks the chunked kernel, so give each one a token. `run` pads its
        # buffers by `bs` so these are addressable however full the bucket is.
        spans = [span or 1 for span in spans]

        self._stage.begin()
        try:
            self._plan_conv(spans)
            self._build_cu_buffer(spans)
            # a captured graph checkpoints whether or not the step keeps any
            self._every = every if snapshots or self._accelerator_graph else 0
            if self._every:
                self._plan_snapshots(spans, snapshots, checkpoints)
            self._build_mask(self._plan_tokens)
        finally:
            self._stage.end()  # also on a raise; see `_PinnedIndexStage`
        num_rows = len(spans)
        self._plan_state = GDNPrefillPlan(
            slots=slots,
            cu_seqlens=self._cu_buffer[: len(spans) + 1],
            has_state=has_state[:num_rows],
            num_rows=num_rows,
            token_mask=self._mask,
        )

    def _plan_snapshots(
        self, spans: list[int], snapshots: Sequence[tuple[int, int, int]],
        checkpoints: torch.Tensor | None,
    ):
        every = self._every
        rows = len(spans)
        starts, checkpoint_cu = [0], [0]
        for span in spans:
            starts.append(starts[-1] + span)
            checkpoint_cu.append(checkpoint_cu[-1] + span // every)
        # under capture `rows` is the bucket's row count, and a row keeps at most two snapshots
        capacity = (
            min(2 * rows, self._max_num_tokens // every) if self._accelerator_graph else len(snapshots)
        )
        assert len(snapshots) <= capacity, f"{len(snapshots)} snapshots in a step captured for {capacity}"
        pad = capacity - len(snapshots)
        index = [
            [checkpoint_cu[row] + offset // every - 1 for row, offset, _ in snapshots] + [0] * pad,
            [starts[row] + offset for row, offset, _ in snapshots] + [0] * pad,
            [slot for _, _, slot in snapshots] + [self._null_slot_id] * pad,
        ]

        if self._checkpoint_cu is None or self._checkpoint_cu.numel() < self._rows_capacity + 1:
            self._checkpoint_cu = torch.zeros(self._rows_capacity + 1, dtype=torch.int64, device=self._device)
        if self._snapshot_index is None or self._snapshot_index.shape[1] < capacity:
            self._snapshot_index = torch.zeros((3, capacity), dtype=torch.int64, device=self._device)
        pin = torch.accelerator.is_available()
        self._checkpoint_cu[: rows + 1].copy_(
            torch.tensor(checkpoint_cu, dtype=torch.int64, pin_memory=pin), non_blocking=True,
        )
        self._snapshot_index[:, :capacity].copy_(
            torch.tensor(index, dtype=torch.int64, pin_memory=pin), non_blocking=True,
        )
        self._num_snapshots = capacity
        self._num_checkpoints = checkpoint_cu[-1]
        assert checkpoints is not None, "a step that keeps snapshots was planned without a checkpoint buffer"
        assert self._num_checkpoints <= checkpoints.shape[0], (
            f"{self._num_checkpoints} checkpoints in a buffer of {checkpoints.shape[0]}"
        )
        assert not self._accelerator_graph or self._checkpoints is None or checkpoints is self._checkpoints, (
            "a larger eager step replaced the checkpoint buffer this graph was captured with"
        )
        self._checkpoints = checkpoints

    def _unpadded(self) -> bool:
        """An eager step with no padding row: every token is real, so the
        token mask is all ones and selecting by it is a full-size no-op copy
        (~0.3 ms a layer on a 26k-token prefill)."""
        return not self._accelerator_graph and not self._plan_borrowed

    def run_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
    ):
        from mstar.utils.causal_conv1d import causal_conv1d_fn
        if self._every:
            self._save_conv_snapshots(x, conv_layer)
        # the varlen kernel is feature-major
        out = causal_conv1d_fn(
            x=x.transpose(0, 1),
            weight=weight,
            bias=bias,
            conv_states=conv_layer,
            query_start_loc=self._plan_state.cu_seqlens,
            cache_indices=self._plan_state.slots,
            has_initial_state=self._plan_state.has_state,
            activation=activation,
            null_block_id=self._null_slot_id,
            # precomputed off-stream: the kernel's own path syncs and copies
            # H2D inside its grid lambda, which capture forbids
            seqlens_cpu=self._seqlens_cpu,
            metadata=self._conv_metadata,
        )

        out = out.transpose(0, 1)
        if self._unpadded():
            return out

        # The kernel allocates its output with `empty_like` and writes only the
        # `cu_seqlens` range, so a capture bucket's padded tail keeps whatever
        # the previous replay left in that memory. The stage reads through the
        # same mask, so the tail never reaches a kernel.
        if self._stage_inputs:
            return out
        return compiled(_masked_rows, dynamic_args=(0, 1))(out, self._plan_state.token_mask)

    def _save_conv_snapshots(self, x: torch.Tensor, conv_layer: torch.Tensor):
        """A snapshot's conv state is the inputs before its boundary, the
        window a prefill ending there leaves in its slot."""
        if self._conv_taps is None:
            self._conv_taps = torch.arange(-conv_layer.shape[-1], 0, device=x.device)
        index = self._snapshot_index[:, : self._num_snapshots]
        window = (index[1, :, None] + self._conv_taps).clamp_min(0)
        conv_layer.index_copy_(0, index[2], x[window].transpose(1, 2).to(conv_layer.dtype))

    def run(self, q, k, v, a, b, state, a_log, dt_bias):
        """The chunked delta rule over the plan's sequences. Unstaged, ``q``,
        ``k`` and ``v`` must have the padded tail zeroed, as ``run_conv``'s
        output has under capture (the tail can hold inf; ``run`` zeroes only
        the gates'), and as ``GDNMixedWrapper``'s does, which writes only its
        decode run's rows over it. The stage reads them through the token mask."""
        chunk_gated_delta_rule = gdn_kernel("chunk_gated_delta_rule", q.device)

        slots = self._plan_state.slots.to(torch.int64)

        # SM90 takes packed, sequence-ordered state (`state_indices` is
        # SM100/SM103 only), so gather here and scatter back. A row that starts
        # fresh, or a padding row on -1 (no sink), gathers zeros.
        initial = gather_rows(state, slots, self._plan_state.has_state).to(self._prefill_dtype)

        # One spare row per batch row, so the token `plan` hands each padding
        # row is addressable even when the real batch fills the bucket exactly.
        # Unconditional under capture: capture itself sees no padding rows, so
        # branching on their count would bake the wrong shape into every replay.
        real_len = q.shape[0]
        rows = (
            self._plan_state.num_rows if self._accelerator_graph else self._plan_borrowed
        )
        if self._stage_inputs:
            q, k, v, alpha, beta = stage_gdn_prefill_inputs(
                q, k, v, a, b, a_log, dt_bias, self._plan_state.token_mask, rows,
                normalize=self._qk_l2norm,
            )
        else:
            if rows:
                q, k, v, a, b = (_with_room(t, rows) for t in (q, k, v, a, b))
            # The padded tail is zeroed so inf there can't poison the result: q, k
            # and v by `run_conv`, whose output they are, the gates here.
            alpha, beta = compiled(_chunked_gates, dynamic_args=(0, 1, 4))(
                a, b, a_log, dt_bias, self._plan_state.token_mask,
            )

        snapshot_args = {}
        if self._every:
            checkpoints = self._checkpoints
            snapshot_args = dict(
                state_checkpoints=checkpoints,
                checkpoint_cu_starts=self._checkpoint_cu[: self._plan_state.num_rows + 1],
                checkpoint_every_n_tokens=self._every,
            )
        out, final = chunk_gated_delta_rule(
            q=q, k=k, v=v,
            g=alpha,
            beta=beta,
            scale=self._sm_scale,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=self._plan_state.cu_seqlens,
            # ignored by this kernel (see `qk_l2norm_in_kernel`); q and k are
            # normalised by now
            use_qk_l2norm_in_kernel=False,
            **snapshot_args,
        )

        # static per pool, so safe to branch on under capture: without a sink a
        # padding row carries -1, which `scatter_rows` points at a live row's slot
        if self._has_sink_state:
            state.index_copy_(0, slots, final.to(state.dtype))
        else:
            scatter_rows(state, slots, final)
        if self._every:
            index = self._snapshot_index[:, : self._num_snapshots]
            state.index_copy_(0, index[2], checkpoints.index_select(0, index[0]).to(state.dtype))
        return out[:real_len]


@dataclass(frozen=True)
class GDNDecodePlan:
    """Every row is one token; row i is token i."""

    slots: torch.Tensor  # [n] int32, straight off the pool's addressing
    num_rows: int


class GDNDecodeWrapper(GDNWrapper):
    def __init__(
        self,
        device: torch.device,
        pad_slot_id: int,
        sm_scale: float | None=None,
        qk_l2norm: bool=True,
        bs: int | None=None,
        accelerator_graph: bool=False,
        null_slot_id: int = 0,
    ):
        super().__init__(
            device=device,
            pad_slot_id=pad_slot_id,
            sm_scale=sm_scale,
            qk_l2norm=qk_l2norm,
            num_tokens=bs,
            bs=bs,
            accelerator_graph=accelerator_graph,
            null_slot_id=null_slot_id,
        )

        self._plan_state: GDNDecodePlan | None = None

    # The cutlass decode kernel really does normalise in-kernel, which saves
    # the caller a norm + divide + two casts per q and k, per layer, per step.
    qk_l2norm_in_kernel: bool = True
    # it marks q/k/v/a/b layout-dynamic, so the views go in as they are
    takes_strided_inputs: bool = True

    def plan(
        self, spans: list[int], slots: torch.Tensor
    ):
        # No conv metadata: `causal_conv1d_update` is one step per row and
        # takes the slots directly, so there is no varlen grid to precompute.
        self._plan_state = GDNDecodePlan(slots=slots, num_rows=len(spans))

    def run_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
    ):
        from mstar.utils.causal_conv1d import causal_conv1d_update
        return causal_conv1d_update(
            x=x,
            conv_state=conv_layer,
            weight=weight,
            bias=bias,
            activation=activation,
            conv_state_indices=self._plan_state.slots,
            null_block_id=self._null_slot_id,
        )

    def run(self, q, k, v, g, beta, state, a_log, dt_bias):
        gated_delta_rule_decode_pretranspose = gdn_kernel("gated_delta_rule_decode_pretranspose", q.device)

        # Uninitialized output: the kernel writes every row, except one whose
        # slot is -1 (only with the sink off), which it would leave as found.
        # Its own default is a fresh `torch.zeros`, a fill per layer per step.
        output = (
            torch.empty(
                (q.shape[0], 1, v.shape[1], v.shape[2]),
                dtype=torch.bfloat16, device=q.device,
            )
            if self._null_slot_id >= 0 and q.dtype == torch.bfloat16 else None
        )
        # row i is token i, so the token axis is just unsqueezed
        out, _ = gated_delta_rule_decode_pretranspose(
            q=q.unsqueeze(1), k=k.unsqueeze(1), v=v.unsqueeze(1),
            state=None,
            A_log=a_log,
            a=g.unsqueeze(1),
            dt_bias=dt_bias,
            b=beta.unsqueeze(1),
            scale=self._sm_scale,
            output=output,
            initial_state=state,
            initial_state_indices=self._plan_state.slots,
            use_qk_l2norm=self._qk_l2norm,
        )
        return out.squeeze(1)


# A rejected token's raw gate inputs in the verify rerun: the decay exp(-exp(A_log) softplus(a + dt_bias)) goes to 1
# and the rate sigmoid(b) to 0, so the state passes through the token unchanged. Finite, since -inf gives NaN once
# rows x value heads pass 128: there FlashInfer 0.7.2's gated_delta_rule_mtp runs its warp-specialized kernel, whose
# softplus is branchless (0 x -inf), where the inline kernel below that branches. test_gdn_verify_device's wide-batch
# rerun and its all-closed-gates case run that kernel.
CLOSED_GATE = -1e4


@dataclass(frozen=True, slots=True)
class ConvRerun:
    """What `GDNManager.settle` rebuilds one layer's conv windows from, which `GDNVerifyWrapper.verify_conv` returns
    beside the conv's outputs: the pool view the layer was given, the block's conv input, and the rows' slots."""
    conv: torch.Tensor
    x: torch.Tensor
    slots: torch.Tensor
    null_slot_id: int


@dataclass(frozen=True, slots=True)
class DeltaRerun:
    """What `GDNManager.settle` reruns the delta rule over for one layer, which `GDNVerifyWrapper.verify` returns
    beside the forward's outputs: the pool view the layer was given, the block's k, v and raw gates, the kernel's
    slots, its output buffer and settings."""
    state: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    index: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    out: torch.Tensor
    scale: float | None
    qk_l2norm: bool


class GDNVerifyWrapper(GDNWrapper):
    """A verify step's rows, ``block`` tokens each, through FlashInfer's multi-token kernel (`gated_delta_rule_mtp`),
    and their conv through the multi-token `causal_conv1d_update`. The forward leaves every row's state and conv window
    as they were: `GDNManager.settle` reruns the kept tokens from the state, the rejected ones' gates closed, and
    rebuilds the window; those are the only writes. A padding row (the null slot) goes to the kernel as -1, which it
    neither reads nor writes, and to the conv as the null slot, which it skips: its outputs are whatever the buffers
    held, and reach only its own rows."""

    qk_l2norm_in_kernel: bool = True
    # FlashInfer's multi-token kernel reads the projection's column views of v, a and b as they are
    takes_strided_inputs: bool = True

    def __init__(
        self,
        device: torch.device,
        pad_slot_id: int,
        block: int,
        sm_scale: float | None = None,
        qk_l2norm: bool = True,
        bs: int | None = None,
        accelerator_graph: bool = False,
        null_slot_id: int = 0,
    ):
        super().__init__(
            device=device,
            pad_slot_id=pad_slot_id,
            sm_scale=sm_scale,
            qk_l2norm=qk_l2norm,
            num_tokens=None if bs is None else bs * block,
            bs=bs,
            accelerator_graph=accelerator_graph,
            null_slot_id=null_slot_id,
        )
        self.block = block
        self._plan_state: GDNDecodePlan | None = None
        # each row's slot as the kernel reads it: -1 on a padding row
        self._index: torch.Tensor | None = None
        # the delta rule's outputs at the bucket's rows (a captured step's are its graph's): every layer's forward,
        # and the rerun, write it in turn, each consuming it before the next writes
        self.out: torch.Tensor | None = None

    def plan(self, spans: list[int], slots: torch.Tensor):
        if any(span != self.block for span in spans):
            raise ValueError(f"gdn verify: every row runs {self.block} tokens, got {spans}")
        rows = len(spans)
        self._plan_state = GDNDecodePlan(slots=slots, num_rows=rows)
        if self._index is None or self._index.shape[0] < rows:
            self._index = torch.empty(max(rows, self._bs or 0), dtype=torch.int32, device=self._device)

    def _out(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        buf = self.out
        if buf is None or buf.shape[0] < shape[0] or buf.shape[1:] != shape[1:] or buf.dtype != dtype:
            buf = self.out = torch.zeros((max(shape[0], self._bs or 0), *shape[1:]), dtype=dtype, device=self._device)
        return buf[: shape[0]]

    def run_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
    ) -> torch.Tensor:
        """`verify_conv`'s outputs alone."""
        return self.verify_conv(x, conv_layer, weight, bias, activation)[0]

    def verify_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
    ) -> tuple[torch.Tensor, ConvRerun]:
        """The conv over each row's block with its window left as it was: the outputs, and what `GDNManager.settle`
        rebuilds the window from."""
        from mstar.utils.causal_conv1d import causal_conv1d_update

        rows, block, dim = self._plan_state.num_rows, self.block, x.shape[-1]
        # the layer's own: the k and v cut from it are what the rerun reads after the last layer
        out = torch.empty(rows, block, dim, dtype=x.dtype, device=x.device)
        # [rows, dim, block] views, the channel axis innermost as the kernel reads it
        causal_conv1d_update(
            x=x.reshape(rows, block, dim).transpose(1, 2),
            conv_state=conv_layer,
            weight=weight,
            bias=bias,
            activation=activation,
            conv_state_indices=self._plan_state.slots,
            null_block_id=self._null_slot_id,
            out=out.transpose(1, 2),
            update_state=False,
        )
        rerun = ConvRerun(conv=conv_layer, x=x, slots=self._plan_state.slots, null_slot_id=self._null_slot_id)
        return out.reshape(rows * block, dim), rerun

    def run(self, q, k, v, a, b, state, a_log, dt_bias) -> torch.Tensor:
        """`verify`'s outputs alone."""
        return self.verify(q, k, v, a, b, state, a_log, dt_bias)[0]

    def verify(self, q, k, v, a, b, state, a_log, dt_bias) -> tuple[torch.Tensor, DeltaRerun]:
        """The forward over each row's block from its slot, the state left as it was: the outputs, and what
        `GDNManager.settle` reruns, the block's k, v and raw gates and the rows' kernel slots. The output is the
        wrapper's buffer, which the next layer's forward writes over, and so does the settle's rerun."""
        rows, block = self._plan_state.num_rows, self.block

        def by_row(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(rows, block, *t.shape[1:])

        q, k, v, a, b = (by_row(t) for t in (q, k, v, a, b))
        index = self._index[:rows]
        slots = self._plan_state.slots
        torch.where(slots == self._null_slot_id, torch.full_like(slots, -1), slots, out=index)
        out = self._out(tuple(v.shape), v.dtype)
        gdn_kernel("gated_delta_rule_mtp", q.device)(
            q=q, k=k, v=v, initial_state=state, initial_state_indices=index,
            A_log=a_log, a=a, dt_bias=dt_bias, b=b, scale=self._sm_scale, output=out,
            disable_state_update=True, use_qk_l2norm=self._qk_l2norm,
        )
        rerun = DeltaRerun(state=state, k=k, v=v, a=a, b=b, index=index, a_log=a_log, dt_bias=dt_bias, out=out,
                           scale=self._sm_scale, qk_l2norm=self._qk_l2norm)
        return out.reshape(rows * block, *out.shape[2:]), rerun


class _PinnedIndexStage:
    """Host index arrays a plan uploads, through page-locked staging buffers
    the wrapper owns. A packed step plans inline on the gpu thread behind the
    step still in flight, where a copy out of pageable memory would wait for
    that step to finish. ``done`` is recorded once the copies are issued; the
    next stage waits on it before rewriting the buffers. Callers pair
    ``begin`` with ``end`` in a ``finally``: a plan that raises after an
    upload still has that copy in flight. Device-generic: on any
    accelerator the buffers are pinned and the event recorded, since a
    non-blocking copy is free to read its source after it returns."""

    def __init__(self):
        self._bufs: dict[str, torch.Tensor] = {}
        self._pinned = torch.accelerator.is_available()
        self._done: torch.Event | None = None
        # the accelerator the last stage copied to, if any
        self._device: torch.device | None = None

    def begin(self) -> None:
        if self._done is not None:
            self._done.synchronize()
        self._device = None

    def upload(self, name: str, values: np.ndarray, dst: torch.Tensor) -> None:
        n = len(values)
        buf = self._bufs.get(name)
        if buf is None or buf.shape[0] < n or buf.dtype != dst.dtype:
            buf = self._bufs[name] = torch.empty(
                max(n, 64), dtype=dst.dtype, pin_memory=self._pinned,
            )
        buf.numpy()[:n] = values
        dst[:n].copy_(buf[:n], non_blocking=True)
        if dst.device.type != "cpu":
            self._device = dst.device

    def end(self) -> None:
        device = self._device
        if device is None:
            return
        if self._done is None:
            self._done = torch.Event(device=device)
        self._done.record(torch.accelerator.current_stream(device))


class GDNMixedWrapper(GDNWrapper):
    """A step mixing one-token rows that carry state (decode) with prompt rows.

    The chunked path over every row gathers and scatters each row's whole
    recurrent state (~1 MB a row at 16 heads x 128 x 128 fp32) and runs the
    chunked kernel on rows that need one recurrent update. Here the step's
    leading run of decode rows goes to the decode kernel and every row after
    it to the chunked one, each reading the step's tokens in place: the engine
    orders a split walk's rows decode first (``CombinedSplit``), so row i of
    that run is token i. Both halves run over static shapes. Under capture
    the decode half takes the bucket's first ``bs`` tokens (rows past the run
    on the null slot, outputs dropped), and the chunked half every token: the
    run as one sequence on the null slot, whose outputs the decode half's
    overwrite, ahead of at most ``max_prefill_rows`` prompt rows. Eagerly the
    decode half takes only the run, and the chunked half the tokens after it.

    A one-token row without state (a one-token prompt) ends the run: the
    decode kernel would read the slot as it is, and a fresh slot is not
    cleared. A decode row after the run is a prompt row of one token.
    """

    def __init__(
        self,
        device: torch.device,
        pad_slot_id: int,
        sm_scale: float | None = None,
        qk_l2norm: bool = True,
        prefill_dtype: torch.dtype = torch.float32,
        num_tokens: int | None = None,
        bs: int | None = None,
        has_sink_state: bool = True,
        accelerator_graph: bool = False,
        null_slot_id: int = 0,
        # the chunked half's prompt rows under capture; eagerly, the step's own
        max_prefill_rows: int | None = None,
        stage_inputs: bool = False,
    ):
        super().__init__(
            device=device, pad_slot_id=pad_slot_id, sm_scale=sm_scale,
            qk_l2norm=qk_l2norm, num_tokens=num_tokens, bs=bs,
            accelerator_graph=accelerator_graph, null_slot_id=null_slot_id,
        )
        if accelerator_graph and max_prefill_rows is None:
            raise ValueError("GDNMixedWrapper: a captured split needs max_prefill_rows")
        self._max_prefill_rows = max_prefill_rows
        # A staged chunked half normalises its own q/k and reads the strided
        # views, as the decode half can. Otherwise the caller normalises and
        # copies, and the decode half is built not to normalise again.
        self.qk_l2norm_in_kernel = stage_inputs
        self.takes_strided_inputs = stage_inputs
        # one sequence more than the prompt rows: the decode run's
        self._prefill = GDNPrefillWrapper(
            device=device, pad_slot_id=pad_slot_id, sm_scale=sm_scale,
            qk_l2norm=qk_l2norm, prefill_dtype=prefill_dtype,
            num_tokens=num_tokens, bs=max_prefill_rows + 1 if accelerator_graph else None,
            has_sink_state=has_sink_state, accelerator_graph=accelerator_graph,
            null_slot_id=null_slot_id, stage_inputs=stage_inputs,
        )
        self._decode = GDNDecodeWrapper(
            device=device, pad_slot_id=pad_slot_id, sm_scale=sm_scale,
            qk_l2norm=qk_l2norm and stage_inputs, bs=bs, accelerator_graph=accelerator_graph,
            null_slot_id=null_slot_id,
        )
        self._stage = _PinnedIndexStage()
        self._idx: dict[str, torch.Tensor] = {}
        self._num_rows = 0
        self._num_seqs = 0
        # where the chunked half's tokens start: past the decode run eagerly
        self._front = 0

    @property
    def halves(self) -> tuple[GDNDecodeWrapper, GDNPrefillWrapper, int]:
        """The decode half, the chunked half, and the step's token the chunked half starts at
        (past the decode run eagerly), which a step split over SP ranks runs apart
        (`GDNManager.run`)."""
        return self._decode, self._prefill, self._front

    def _buf(self, name: str, n: int, dtype: torch.dtype) -> torch.Tensor:
        """A device index buffer, sized once to the bucket under capture."""
        buf = self._idx.get(name)
        if buf is None or buf.shape[0] < n:
            if buf is not None and self._accelerator_graph:
                raise RuntimeError(
                    f"GDNMixedWrapper: {name} needs {n} rows past its captured "
                    f"{buf.shape[0]}; a captured graph holds the old buffer"
                )
            buf = self._idx[name] = torch.zeros(n, dtype=dtype, device=self._device)
        return buf

    def plan(
        self,
        spans: list[int],
        host_slots: tuple[int, ...],
        host_has_state: tuple[bool, ...],
        snapshots: Sequence[tuple[int, int, int]] = (),
        every: int = 0,
        checkpoints: torch.Tensor | None = None,
    ):
        null = self._null_slot_id
        span = np.asarray(spans, dtype=np.int64)
        slot = np.asarray(host_slots, dtype=np.int64)
        has = np.asarray(host_has_state, dtype=bool)
        rows = len(span)

        decode = (span == 1) & (has | (slot == null))
        run = rows if decode.all() else int(np.argmin(decode))
        prompt = run + np.flatnonzero(span[run:] > 0)
        cap = self._max_prefill_rows if self._accelerator_graph else len(prompt)
        if len(prompt) > cap:
            raise RuntimeError(
                f"GDNMixedWrapper: {len(prompt)} prompt rows in a step "
                f"captured for {cap}. Possible causes: the scheduler let in more "
                "than max_rows_in_combined allows, a decode row behind a prompt "
                "row (a broken row order), or a CombinedSplit that leaves out a "
                "multi-token walk"
            )
        # Under capture the decode half runs the bucket's rows; eagerly, the run's.
        width = max(self._bs or 0, rows) if self._accelerator_graph else run
        dec_slots = np.full(width, null, dtype=np.int64)
        dec_slots[:run] = slot[:run]
        # Under capture the run's tokens are one sequence of the chunked half,
        # on the null slot, since the sequence count is static; with no run
        # that sequence is a padding row behind the prompt rows (a padding
        # row's borrowed token sits past the step's tokens). Eagerly the
        # chunked half starts after the run, so it checkpoints only the prompt
        # rows, which is what an eager step's checkpoint buffer is sized to.
        lead = 1 if run and self._accelerator_graph else 0
        seqs = cap + 1 if self._accelerator_graph else len(prompt)
        self._front = 0 if self._accelerator_graph else run
        pad = seqs - lead - len(prompt)
        pre_spans = [run] * lead + span[prompt].tolist() + [0] * pad
        pre_slots = np.concatenate([[null] * lead, slot[prompt], np.full(pad, null)])
        pre_has = np.concatenate([[False] * lead, has[prompt], np.zeros(pad, dtype=bool)])

        dslot_buf = self._buf("dec_slots", width, torch.int32)
        dmask_buf = self._buf("dec_mask", width, torch.bool)
        pslot_buf = self._buf("pre_slots", seqs, torch.int32)
        phas_buf = self._buf("pre_has", seqs, torch.bool)
        self._stage.begin()
        try:
            self._stage.upload("dec_slots", dec_slots, dslot_buf)
            self._stage.upload("dec_mask", np.arange(width) < run, dmask_buf)
            self._stage.upload("pre_slots", pre_slots, pslot_buf)
            self._stage.upload("pre_has", pre_has, phas_buf)
        finally:
            self._stage.end()  # also on a raise; see `_PinnedIndexStage`

        self._num_rows = width
        self._num_seqs = seqs
        # each snapshot's row, renumbered by its place in the chunked half
        pre_row = {int(row): lead + i for i, row in enumerate(prompt)}
        pre_snapshots = [(pre_row[row], offset, slot) for row, offset, slot in snapshots]
        if seqs:
            self._prefill.plan(
                pre_spans, pslot_buf[:seqs], phas_buf[:seqs], pre_snapshots, every, checkpoints,
            )
        self._decode.plan([1] * width, dslot_buf[:width])

    def _rows(self, x: torch.Tensor) -> torch.Tensor:
        """The decode half's rows: the step's first tokens, as they are."""
        n = self._num_rows
        if x.shape[0] >= n:
            return x[:n]
        # a bucket with fewer tokens than rows; static under capture
        return torch.cat((x, x.new_zeros((n - x.shape[0], *x.shape[1:]))))

    def _merge(self, out: torch.Tensor | None, decode: torch.Tensor) -> torch.Tensor:
        """The chunked half's ``out`` with the decode run's rows written over it."""
        if self._front:
            # eager: the chunked half took the tokens after the run
            decode = decode[: self._front]
            return decode if out is None else torch.cat((decode.to(out.dtype), out))
        n = min(self._num_rows, out.shape[0])
        mask = self._idx["dec_mask"][:n].view(-1, *([1] * (out.dim() - 1)))
        out[:n] = torch.where(mask, decode[:n].to(out.dtype), out[:n])
        return out

    def run_conv(
        self,
        x: torch.Tensor,
        conv_layer: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = "silu",
    ):
        out = None
        if self._num_seqs:
            out = self._prefill.run_conv(x[self._front:], conv_layer, weight, bias, activation)
        if not self._num_rows:
            return out
        rows = self._decode.run_conv(self._rows(x), conv_layer, weight, bias, activation)
        return self._merge(out, rows)

    def run(self, q, k, v, a, b, state, a_log, dt_bias):
        # Which half runs first doesn't change a run row's state: only under
        # capture does the chunked half run a sequence over the run, and it
        # starts from zero and writes only the null slot (without a sink, a
        # live prompt row's slot, or slot 0 with none live, given that row's
        # own result or what the slot already holds).
        rows = None
        if self._num_rows:
            rows = self._decode.run(
                self._rows(q), self._rows(k), self._rows(v), self._rows(a), self._rows(b),
                state, a_log, dt_bias,
            )
        out = None
        if self._num_seqs:
            f = self._front
            out = self._prefill.run(q[f:], k[f:], v[f:], a[f:], b[f:], state, a_log, dt_bias)
        return out if rows is None else self._merge(out, rows)
