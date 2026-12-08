"""GDN on AMD GPUs through AITER's Triton and FlyDSL kernels.

Every kernel reads and writes the K-last pool in place by slot, so nothing is
gathered, transposed or scattered:

- eager prefill: ``chunk_gated_delta_rule_opt_vk``, its chunk schedule built
  once per step in ``plan`` and shared by every layer. AITER's schedule holds
  the step's chunk count on the host and refuses capture.
- captured prefill: the same chunked kernel on a schedule whose launch bounds
  the bucket fixes and whose device tensors ``plan`` refills
  (``AiterCapturedChunkedPrefill``), where its stages serve the geometry (K = V
  = 128 on gfx942/gfx950) on the AITER release the schedule was checked
  against. Elsewhere ``fused_rearrange_sigmoid_gated_delta_rule``,
  which walks each row's tokens in turn: no host schedule, but its cost grows
  with the longest row, so by default its buckets past 512 tokens stay eager.
  The chunked kernel's default bound is the longest bucket a mixed step's
  walks replay (``max_captured_prefill_tokens`` sets one bound for both
  kernels).
- decode: FlyDSL's ``flydsl_gdr_decode``, or the sequential kernel above where
  FlyDSL cannot serve the geometry or the scale.

AITER is imported on first use, never at module import.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from mstar.engine.resources.linear_attn.config import LinearAttnConfig
from mstar.engine.resources.linear_attn.gdn_kernels import (
    GDNDecodeKernel,
    GDNKernels,
    GDNPrefillKernel,
    GDNPrefillPlan,
    _with_room,
    gdn_gates,
)
from mstar.engine.resources.recurrent.config import DeltaNetGeometry
from mstar.engine.resources.recurrent.pool import SINK_SLOT
from mstar.platforms import current_platform
from mstar.platforms.compile import compiled
from mstar.utils.aiter import UnknownAiterReleaseError, imported_aiter_release, require_aiter, require_flydsl

logger = logging.getLogger(__name__)

# The largest prefill bucket the sequential kernel captures unless the
# deployment sets ``max_captured_prefill_tokens``. Its cost grows with the
# bucket's longest row while an eager step is host-bound and nearly flat in
# length, so on a dense model a longer captured bucket can lose to eager
# prefill; where steps are host-bound, as on a MoE, a larger set bound can pay.
# A set bound also caps the chunked kernel's buckets. That kernel has no such
# slope, so by default it takes every bucket a step of a mixed step's walks
# replays (Qwen3.5's mixed and prefill_text, up to the step budget): past 512
# tokens those would run eagerly and host-bound, and every decoding row in a
# mixed step waits on them. Longer buckets, which no text step fills or a media
# prompt prefilled whole does, stay eager: capturing them lengthens a cold
# start and serves text no faster. With no mixed step known, the chunked kernel
# keeps 512 too.
DEFAULT_MAX_CAPTURED_PREFILL_TOKENS = 512

# Chunk length of AITER's chunked kernels; their HIP and FlyDSL stages are
# built for this one.
_CHUNK = 64

# Architectures FlyDSL's decode kernel is built for.
_FLYDSL_ARCHS = ("gfx942", "gfx950")

# Minimum AITER release providing the GDN eager prefill APIs
# (`build_gated_delta_rule_prefill_metadata` and the `chunk_gated_delta_rule_opt_vk`
# metadata/in-place-state arguments). Known releases older than this fail at the
# first prefill with ImportError or TypeError, so refuse them at build.
_MIN_GDN_AITER = "0.1.24"

# The AITER release whose chunked stages the captured chunked prefill was
# checked against (`AiterCapturedChunkedPrefill`). Its bucket schedule relies on
# how they read AITER's private schedule types: programs past a row's chunks
# exit, extra output slots are masked, and the stages index tokens by
# ``kernel_cu_seqlens``, not by the step's ``cu_seqlens``. A release that reads
# another field, or launches by another bound, would read out of bounds inside
# a replayed graph and give wrong text without an error, so any other release
# captures the sequential kernel until the chunked one is checked against it.
# A public release, as `imported_aiter_release`'s ``public`` spells it.
_CHUNKED_CAPTURE_AITER = "0.1.25"


def _flydsl_prepares(device: torch.device) -> bool:
    """Whether AITER's own check (``gdn_prepare_flydsl_supported``) lets
    FlyDSL's prepare serve bf16 K = V = 128 on ``device``; where it declines,
    AITER runs its Triton prepare pair instead. Besides shapes and dtypes it
    probes the GPU through rocminfo, and a probe that fails declines on any
    GPU. (It also declines a v of 2**31 elements or more, which the bucket
    choice keeps off the chunked kernel; see
    `AiterGDNKernels.chunked_tokens_limit`.)"""
    from aiter.ops.flydsl.linear_attention_prefill_kernels import gdn_prepare_flydsl_supported

    probe = torch.empty((1, 1, 1, 128), dtype=torch.bfloat16, device=device)
    return gdn_prepare_flydsl_supported(probe, probe)


class _FreshSlots:
    """Zeroes the slot of every row that starts fresh, before each layer's
    kernel.

    These kernels take an initial state from every row's slot, where the
    reference reads zeros for a row with no carried state. The index is built
    once per step: a fresh row's own slot, and for a carried row the sink,
    whose contents nothing reads, so it stays one slot per row whatever the
    step's layout and a captured graph can hold it.
    """

    def __init__(self):
        self._index: torch.Tensor | None = None
        self._rows = 0

    def plan(self, plan: GDNPrefillPlan) -> None:
        rows = plan.num_rows
        if self._index is None or self._index.numel() < rows:
            # a capture wrapper's first plan is its widest
            self._index = torch.empty(rows, dtype=torch.int64, device=plan.slots.device)
        index = self._index[:rows]
        index.copy_(plan.slots[:rows])
        index.masked_fill_(plan.has_state[:rows], SINK_SLOT)
        self._rows = rows

    def zero(self, state: torch.Tensor) -> None:
        state.index_fill_(0, self._index[: self._rows], 0)


def _refuse_checkpoints(plan: GDNPrefillPlan) -> None:
    # These kernels update the pool in place and keep no state checkpoints, so
    # they cannot fill the snapshot slots a cached prefix restores from.
    if plan.every:
        raise NotImplementedError(
            "the 'aiter' GDN prefill kernels keep no state checkpoints, so a "
            "recurrent pool over them cannot serve a cached prefix"
        )


class AiterGDNKernels(GDNKernels):
    def __init__(
        self,
        *,
        geometry: DeltaNetGeometry,
        state_dtype: torch.dtype,
        sm_scale: float | None,
        qk_l2norm: bool,
        max_captured_prefill_tokens: int | None,
        flydsl_decode: bool,
        chunked_capture: bool = False,
        pool_rows: int | None = None,
    ):
        self.geometry = geometry
        self.state_dtype = state_dtype
        self.scale = (
            sm_scale if sm_scale is not None else geometry.head_k_dim ** -0.5
        )
        self.qk_l2norm = qk_l2norm
        # the deployment's bound for both captured prefill kernels; None for
        # each kernel's default (`captured_prefill_bound`)
        self.max_captured_prefill_tokens = max_captured_prefill_tokens
        self.flydsl_decode = flydsl_decode
        # whether a captured prefill bucket may run the chunked kernel
        # (`AiterCapturedChunkedPrefill`) rather than the sequential one; a
        # bucket of more rows than the pool has slots (``pool_rows``) may not (see
        # `captured_prefill`)
        self.chunked_capture = chunked_capture
        self.pool_rows = pool_rows
        # dt_bias in the activations' dtype, which FlyDSL's decode takes; see
        # `dt_bias_as`
        self._dt_bias: dict[int, tuple[torch.Tensor, int, torch.Tensor]] = {}
        # [0, 1, ..., n] for one-token rows, grown outside capture
        self._row_offsets: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        config: LinearAttnConfig,
        geometry: DeltaNetGeometry,
        state_dtype: torch.dtype,
        has_sink: bool,
        device: torch.device,
        *,
        compute_dtype: torch.dtype | None = None,
        pool_rows: int | None = None,
    ) -> AiterGDNKernels:
        require_aiter("the 'aiter' linear attention backend")
        # The eager prefill asks AITER for FlyDSL's prepare, and AITER imports
        # flydsl to find out whether it serves, in any build mode. A default
        # (not Triton-only) amd-aiter build also lists flydsl as a dependency,
        # and in 0.1.25 imports it as aiter loads (aiter/__init__.py's
        # topk_select). Say so here, not at the first kernel.
        require_flydsl(
            "the 'aiter' linear attention backend (its prefill asks AITER for "
            "FlyDSL's prepare, which imports flydsl in any AITER build)"
        )
        try:
            release = imported_aiter_release()
        except UnknownAiterReleaseError:
            release = None
        if release is not None:
            from packaging.version import Version

            if Version(release.public) < Version(_MIN_GDN_AITER):
                raise RuntimeError(
                    f"the 'aiter' linear attention backend requires AITER >= {_MIN_GDN_AITER} "
                    f"(got {release}); upgrade amd-aiter "
                    f"({_CHUNKED_CAPTURE_AITER} is checked for captured GDN chunked prefill)"
                )
        if not has_sink:
            # The chunked kernel addresses the pool with every row's slot
            # unguarded, so a padding row needs a real one to land on.
            raise ValueError(
                "the 'aiter' GDN kernels need the pool's sink slot: a -1 "
                "padding row would index the pool out of bounds. Unset "
                "RecurrentStateConfig.disable_sink_slot."
            )
        if state_dtype not in (torch.float32, torch.bfloat16):
            raise NotImplementedError(
                f"gdn state dtype {state_dtype} is not supported: AITER's GDN "
                "kernels keep the state in fp32 or bf16."
            )
        k, v = geometry.head_k_dim, geometry.head_v_dim
        if k > 256 or k & (k - 1) or v % 32:
            raise NotImplementedError(
                f"AITER's GDN kernels need a power-of-two K <= 256 and V a "
                f"multiple of 32, got K={k} V={v}"
            )

        reason = cls._flydsl_decode_unsupported(config, geometry, state_dtype, device)
        if reason is not None:
            logger.info(
                "gdn decode: AITER's sequential kernel, not FlyDSL's (%s)", reason,
            )
        chunked = cls._chunked_capture_unsupported(geometry, device, compute_dtype)
        if chunked is not None:
            logger.info(
                "gdn captured prefill: AITER's sequential kernel, not the "
                "chunked one (%s)", chunked,
            )
        return cls(
            geometry=geometry,
            state_dtype=state_dtype,
            sm_scale=config.sm_scale,
            qk_l2norm=config.qk_l2norm,
            max_captured_prefill_tokens=config.max_captured_prefill_tokens,
            flydsl_decode=reason is None,
            chunked_capture=chunked is None,
            pool_rows=pool_rows,
        )

    @staticmethod
    def _chunked_capture_unsupported(
        geometry: DeltaNetGeometry, device: torch.device, compute_dtype: torch.dtype | None,
    ) -> str | None:
        """Why a captured bucket cannot run the chunked kernel, or None.

        Its bounded schedule is checked against the stages
        `AiterCapturedChunkedPrefill` names, in AITER 0.1.25
        (``_CHUNKED_CAPTURE_AITER``): FlyDSL's prepare and the HIP hidden-state
        stage, which take bf16 K = V = 128 on gfx942/gfx950. The Triton stages
        AITER falls back to elsewhere (fp16 among them) are not, so fp16 or an
        unknown compute dtype keeps the sequential kernel, as does another
        AITER release, and a GPU where AITER's own check declines FlyDSL's
        prepare: its Triton prepare pair also reads v as contiguous rows, where
        the model hands the kernel a column view of its fused projection. The
        release is the imported package's, checked to be the installed
        distribution's own copy (`imported_aiter_release`).
        """
        if compute_dtype is not torch.bfloat16:
            return (
                f"its stages are checked for bf16 activations, and these nodes compute "
                f"in {compute_dtype if compute_dtype is not None else 'differing or unknown dtypes'}"
            )
        k, v = geometry.head_k_dim, geometry.head_v_dim
        if k != 128 or v != 128:
            return f"its prepare and hidden-state stages take K=V=128, got K={k} V={v}"
        if device.type != "cuda" or current_platform.arch(device) not in _FLYDSL_ARCHS:
            return "its prepare stage is built for gfx942 and gfx950 only"
        try:
            release = imported_aiter_release()
        except UnknownAiterReleaseError as e:
            return str(e)
        if release.public != _CHUNKED_CAPTURE_AITER:
            return (
                f"its bucket schedule is checked against AITER {_CHUNKED_CAPTURE_AITER}'s stages, and the "
                f"AITER here is {release}"
            )
        if not _flydsl_prepares(device):
            return (
                "AITER's own check declines FlyDSL's prepare here (it probes the GPU with rocminfo), and the "
                "Triton prepare it runs instead reads v as contiguous rows"
            )
        return None

    @staticmethod
    def _flydsl_decode_unsupported(
        config: LinearAttnConfig,
        geometry: DeltaNetGeometry,
        state_dtype: torch.dtype,
        device: torch.device,
    ) -> str | None:
        """Why FlyDSL's decode cannot serve this deployment, or None."""
        k, v = geometry.head_k_dim, geometry.head_v_dim
        if config.sm_scale is not None and abs(config.sm_scale * k ** 0.5 - 1) > 1e-6:
            return f"its scale is fixed at 1/sqrt(K), and sm_scale={config.sm_scale}"
        # 16-byte state vectors along K, across an 8-lane K group
        vector = 4 if state_dtype is torch.float32 else 8
        if k % (8 * vector) or v % 32:
            return f"K={k} V={v} does not tile its {state_dtype} state"
        if device.type != "cuda" or current_platform.arch(device) not in _FLYDSL_ARCHS:
            return "it is built for gfx942 and gfx950 only"
        return None

    # Kernel objects

    def uncapturable_prefill(
        self, num_tokens: int, rows: int, split_walk_tokens: int | None, bucket_tokens: int | None = None,
    ) -> str | None:
        tokens = num_tokens if bucket_tokens is None else bucket_tokens
        bound = self.captured_prefill_bound(rows, split_walk_tokens, tokens)
        if num_tokens <= bound:
            return None
        if self.max_captured_prefill_tokens is not None:
            whose = f"the captured bound of {bound}"
        elif self.captures_chunked(rows, 0) and not self.captures_chunked(rows, tokens):
            whose = (
                f"the sequential kernel's captured bound of {bound}: the chunked kernel's prepare takes a "
                f"bucket of fewer than {self.chunked_tokens_limit()} tokens"
            )
        elif not self.captures_chunked(rows, tokens):
            whose = f"the sequential kernel's captured bound of {bound}"
        elif bound != split_walk_tokens:
            whose = f"the chunked kernel's captured bound of {bound}, which no mixed step's bucket raises"
        else:
            whose = f"the chunked kernel's captured bound of {bound}, the longest bucket a mixed step's walks replay"
        return f"a {num_tokens}-token GDN prefill bucket is past {whose} (linear_attn.max_captured_prefill_tokens)"

    def captured_prefill_bound(self, rows: int, split_walk_tokens: int | None, tokens: int) -> int:
        """The most tokens a row of a captured prefill bucket of ``tokens``
        whose steps plan ``rows`` rows may hold. The deployment's bound holds
        for both kernels. Without one, a bucket the chunked kernel serves is
        bounded by ``split_walk_tokens``, the longest bucket a step of a split's walks
        replays (a mixed step's and its prompts' own, up to the step budget;
        `GDNManager.note_capture_buckets`): every such bucket captures, and a
        longer one, which no text step fills or a media prompt prefilled whole
        does, runs eagerly. It never drops below 512
        (`DEFAULT_MAX_CAPTURED_PREFILL_TOKENS`), which is the bound with no
        split walk known and for a bucket the sequential kernel serves."""
        if self.max_captured_prefill_tokens is not None:
            return self.max_captured_prefill_tokens
        if self.captures_chunked(rows, tokens) and split_walk_tokens is not None:
            return max(split_walk_tokens, DEFAULT_MAX_CAPTURED_PREFILL_TOKENS)
        return DEFAULT_MAX_CAPTURED_PREFILL_TOKENS

    def verify_refusal(self) -> str | None:
        return "AITER's GDN kernels have no multi-token verify kernel"

    def chunked_prefill(self) -> GDNPrefillKernel:
        return AiterChunkedPrefill(self)

    def captured_prefill(
        self, bs: int, num_tokens: int, rows: int | None = None,
    ) -> GDNPrefillKernel:
        if self.captures_chunked(bs if rows is None else rows, num_tokens):
            return AiterCapturedChunkedPrefill(self, num_tokens=num_tokens)
        return AiterSequentialPrefill(self, bs=bs, num_tokens=num_tokens)

    def captures_chunked(self, rows: int, tokens: int) -> bool:
        """Whether a captured bucket of ``tokens`` whose steps plan ``rows``
        rows runs the chunked kernel: where its stages serve
        (``chunked_capture``), the rows pass its pool check and the bucket is
        shorter than `chunked_tokens_limit`. AITER 0.1.25's hidden-state stage
        requires ``initial_state.size(0) >= rows``, padding rows included,
        although they all address the sink, so a bucket of more rows than the
        pool has slots runs the sequential kernel. (A layer's state also has
        the snapshot slots after them where the engine opens the prefix cache,
        which this bound leaves out.)"""
        return (
            self.chunked_capture and self.pool_rows is not None and rows <= self.pool_rows
            and tokens < self.chunked_tokens_limit()
        )

    def chunked_tokens_limit(self) -> int:
        """The fewest tokens whose v FlyDSL's prepare does not take: AITER's
        own check (``gdn_prepare_flydsl_supported``) declines a v of 2**31
        elements or more, whose counts its launch keeps in 32 bits, and runs
        its Triton prepare instead, which the captured chunked kernel refuses
        (`AiterCapturedChunkedPrefill.run`). The heads are a rank's (the
        geometry is the sharded pool's): 524288 tokens at 32 value heads of 128
        on a rank. A bucket that long takes the sequential kernel. The limit
        is AITER's own constant, private but pinned by the checked release
        (``_CHUNKED_CAPTURE_AITER``), which `chunked_capture` requires."""
        from aiter.ops.flydsl.linear_attention_prefill_kernels import _MAX_FLAT_ELEMS

        return -(-_MAX_FLAT_ELEMS // (self.geometry.num_v_heads * self.geometry.head_v_dim))

    def decode(self, bs: int | None) -> GDNDecodeKernel:
        if self.flydsl_decode:
            return FlyDSLDecode(self)
        return AiterSequentialDecode(self)

    # Shared state

    def dt_bias_as(self, dt_bias: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``dt_bias`` cast to ``dtype``, once per layer.

        Qwen3.5's checkpoint stores it in bf16 and the model widens it to
        fp32, so the cast back is exact there. Cached outside capture: a copy
        made while capturing would live in the graph's pool and be written only
        by replays.
        """
        hit = self._dt_bias.get(id(dt_bias))
        if (
            hit is None or hit[0] is not dt_bias or hit[1] != dt_bias._version
            or hit[2].dtype != dtype
        ):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "gdn decode first saw this layer's dt_bias inside graph "
                    "capture; capture must follow an eager warmup"
                )
            hit = (dt_bias, dt_bias._version, dt_bias.detach().to(dtype))
            self._dt_bias[id(dt_bias)] = hit
        return hit[2]

    def row_offsets(self, rows: int, device: torch.device) -> torch.Tensor:
        """``cu_seqlens`` for ``rows`` one-token rows, from a buffer allocated
        outside capture."""
        if self._row_offsets is None or self._row_offsets.numel() <= rows:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "gdn decode needs more row offsets inside graph capture "
                    "than its eager warmup allocated"
                )
            self._row_offsets = torch.arange(
                max(rows, 128) + 1, dtype=torch.int32, device=device,
            )
        return self._row_offsets[: rows + 1]


class AiterChunkedPrefill(GDNPrefillKernel):
    """``chunk_gated_delta_rule_opt_vk`` with in-place pool slots, for eager
    steps."""

    # the caller normalises q and k (compiled, in GDNManager.run) where the
    # model asks for it, so AITER's own L2 norm stays off
    qk_l2norm_in_kernel = False
    # AITER's output stage (Triton, whichever prepare and hidden-state stages
    # run) reads q and k as packed rows, a row stride of heads x K, and its
    # Triton prepare and hidden-state stages read k that way
    takes_strided_inputs = False

    def __init__(self, kernels: AiterGDNKernels):
        self._kernels = kernels
        self._schedule = None
        self._fresh = _FreshSlots()

    def plan(self, plan: GDNPrefillPlan) -> None:
        _refuse_checkpoints(plan)
        from aiter.ops.triton.gated_delta_net import (
            build_gated_delta_rule_prefill_metadata,
        )

        # Bound to `plan.cu_seqlens` (the object and its version), which every
        # layer of this step passes back unchanged.
        self._schedule = build_gated_delta_rule_prefill_metadata(
            plan.spans, cu_seqlens=plan.cu_seqlens, chunk_size=_CHUNK,
        )
        self._fresh.plan(plan)

    def run(self, plan, q, k, v, a, b, state, a_log, dt_bias):
        from aiter.ops.triton.gated_delta_net import chunk_gated_delta_rule_opt_vk

        # an eager step's buffers are reused and sized to the widest batch
        # seen; a mismatch here reads past the end asynchronously
        assert q.shape[0] == plan.real_tokens, (q.shape, plan.real_tokens)
        self._fresh.zero(state)
        g, beta = gdn_gates(a, b, a_log, dt_bias)
        # the token `plan` gave each zero-span row, past the real ones
        if plan.borrowed:
            q, k, v, g, beta = (
                _with_room(t, plan.borrowed) for t in (q, k, v, g, beta)
            )
        geometry = self._kernels.geometry
        out, _ = chunk_gated_delta_rule_opt_vk(
            q=q.unsqueeze(0), k=k.unsqueeze(0), v=v.unsqueeze(0),
            g=g.unsqueeze(0), beta=beta.unsqueeze(0),
            scale=self._kernels.scale,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=plan.cu_seqlens,
            state_dtype=state.dtype,
            # The prebuilt HIP hidden-state stage takes bf16 K=V=128 only, and
            # (AITER 0.1.25) no more rows than the state has, indexed or not. A
            # bucket the pool refuses to capture warms up here with all its rows
            # on the sink, so a bucket wider than the pool takes the Triton stage.
            use_chunk_hip=(
                q.dtype is torch.bfloat16
                and geometry.head_k_dim == 128 and geometry.head_v_dim == 128
                and plan.num_rows <= state.shape[0]
            ),
            # AITER falls back to Triton where FlyDSL's prepare cannot serve
            use_prepare_flydsl=True,
            prefill_metadata=self._schedule,
            initial_state_indices=plan.slots,
            inplace_final_state=True,
        )
        return out.squeeze(0)[: plan.real_tokens]


class _BucketSchedule:
    """What AITER's chunked stages read from a
    ``GatedDeltaRulePrefillMetadata``, for one capture bucket.

    AITER's own metadata describes one layout and refuses capture in
    ``validate``; this one's host values are bounds the bucket fixes, valid for
    every layout it replays (`AiterCapturedChunkedPrefill`), and its tensors
    are static buffers each plan refills.
    """

    def __init__(self, schedule):
        self.schedule = schedule  # a GatedDeltaRuleChunkSchedule

    def validate(self, **_) -> None:
        """AITER's checks the call against the layout it was built for, which
        a bucket's schedule has none of: the plan checks the step instead."""

    def get_chunk_schedule(self, chunk_size: int, *, num_decodes: int = 0, num_decode_tokens: int = 0):
        assert chunk_size == _CHUNK and not num_decodes and not num_decode_tokens, (
            chunk_size, num_decodes, num_decode_tokens,
        )
        return self.schedule


class AiterCapturedChunkedPrefill(GDNPrefillKernel):
    """``chunk_gated_delta_rule_opt_vk`` over a capture bucket, on a chunk
    schedule whose launch bounds the bucket fixes.

    The eager schedule (``build_gated_delta_rule_prefill_metadata``) carries
    the step's chunk count and longest row on the host and sizes the launches
    by them. Here they are the bucket's: no row is longer than ``num_tokens``
    (``ceil(num_tokens / 64)`` chunks), and its ``rows`` rows make at most
    ``r + (num_tokens - r) // 64`` chunks, r = min(rows, num_tokens). The
    per-step layout lives in four static int32 buffers that `plan` fills from
    the host spans in one copy (each chunk's row and index in it, each row's
    first chunk and first token), and every stage tolerates the bounds:

    - the prepare stage (FlyDSL) runs a program per (chunk, row, head) up to
      the longest row's chunks, and one past its row's last chunk exits;
    - the hidden-state stage (HIP) runs a program per (row, head, value
      block) that walks its row's chunks from the buffers, storing chunk i at
      ``chunk_offsets[row] + i``; the chunk bound only sizes that store;
    - the output stage (Triton) runs a program per listed chunk; the slots
      past the step's chunks are listed as chunks past the last row's end.
      Their token loads and stores are masked by that row's length, and the
      chunk-state tile each still loads at its grid index stays inside the
      hidden states, which are sized by the bucket's chunk bound.

    A row with no tokens (padding, or a row with nothing to extend, which the
    pool sends to its sink) gets an empty span here, where the wrapper's
    ``cu_seqlens`` lends it a token: every stage takes an empty row (the
    hidden-state stage reads its slot and writes it back), so no input needs
    room for lent tokens, and the bucket's padded tail is never read. The
    output there stays zero.
    """

    qk_l2norm_in_kernel = False
    # q and k are made contiguous here (the output stage reads them as rows),
    # v by the prepare stage, FlyDSL's (`run` checks AITER picks it); the gates
    # read a and b in place
    takes_strided_inputs = True

    def __init__(self, kernels: AiterGDNKernels, num_tokens: int):
        from mstar.engine.resources.linear_attn.wrappers import _PinnedIndexStage

        self._kernels = kernels
        self._num_tokens = num_tokens
        self._fresh = _FreshSlots()
        self._stage = _PinnedIndexStage()
        # sized on first plan, to its row count, which every later plan of
        # the bucket repeats (a replay pads to it); a graph holds the buffers
        self._rows = 0
        self._chunks = 0
        self._block: torch.Tensor | None = None
        self._starts: np.ndarray | None = None
        self._schedule: _BucketSchedule | None = None

    def _allocate(self, rows: int, device: torch.device) -> None:
        from aiter.ops.prefill_batch_metadata import ChunkGrid, GatedDeltaRuleChunkSchedule

        t = self._num_tokens
        r = min(rows, t)
        chunks = r + (t - r) // _CHUNK
        # each chunk's row, its index in the row, each row's first chunk and
        # first token; every part starts 16-byte aligned
        lengths = (chunks, chunks, rows + 1, rows + 1)
        starts = np.cumsum((0, *(-(-n // 4) * 4 for n in lengths)))
        block = torch.zeros(int(starts[-1]), dtype=torch.int32, device=device)
        parts = [block[s:s + n] for s, n in zip(starts, lengths, strict=False)]
        grid = ChunkGrid(
            block_size=_CHUNK,
            total_chunks=chunks,
            max_seq_chunks=-(-t // _CHUNK),
            chunk_counts=(),
            sequence_ids=parts[0],
            chunk_ids=parts[1],
        )
        self._schedule = _BucketSchedule(GatedDeltaRuleChunkSchedule(
            chunk_size=_CHUNK,
            num_decodes=0,
            num_decode_tokens=0,
            n_prefill=rows,
            total_prefill_tokens=t,
            grid=grid,
            chunk_offsets=parts[2],
            kernel_cu_seqlens=parts[3],
        ))
        self._rows, self._chunks, self._block = rows, chunks, block
        self._starts = starts

    def plan(self, plan: GDNPrefillPlan) -> None:
        _refuse_checkpoints(plan)
        rows = plan.num_rows
        if self._block is None:
            self._allocate(rows, plan.slots.device)
        spans = np.asarray(plan.real_spans, dtype=np.int64)
        if rows != self._rows or spans.size != rows:
            raise ValueError(
                f"a {rows}-row step in a captured GDN prefill sized for "
                f"{self._rows} rows; a replay pads to its capture's rows"
            )
        if spans.sum() > self._num_tokens:
            raise ValueError(
                f"a step of {int(spans.sum())} tokens does not fit a bucket "
                f"of {self._num_tokens}"
            )
        counts = -(-spans // _CHUNK)
        offsets = np.zeros(rows + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        live, chunks = int(offsets[-1]), self._chunks
        assert live <= chunks, (live, chunks, spans)
        # The slots past the step's chunks continue the last row past its
        # end, so the output stage masks them off.
        seq = np.full(chunks, rows - 1, dtype=np.int64)
        seq[:live] = np.repeat(np.arange(rows), counts)
        index = np.arange(chunks, dtype=np.int64) - offsets[seq]
        cu = np.zeros(rows + 1, dtype=np.int64)
        np.cumsum(spans, out=cu[1:])
        host = np.zeros(self._block.shape[0], dtype=np.int32)
        for start, part in zip(self._starts, (seq, index, offsets, cu), strict=False):
            host[start:start + part.size] = part
        self._stage.begin()
        try:
            self._stage.upload("schedule", host, self._block)
        finally:
            self._stage.end()  # also on a raise; see `_PinnedIndexStage`
        self._fresh.plan(plan)

    def run(self, plan, q, k, v, a, b, state, a_log, dt_bias):
        from aiter.ops.flydsl.linear_attention_prefill_kernels import gdn_prepare_flydsl_supported
        from aiter.ops.triton.gated_delta_net import chunk_gated_delta_rule_opt_vk

        if q.dtype is not torch.bfloat16:
            raise NotImplementedError(
                f"the captured chunked GDN prefill takes bf16 activations, got "
                f"{q.dtype}; its fp16 stages are not checked against a "
                "bucket's schedule"
            )
        q, k, v = q.contiguous().unsqueeze(0), k.contiguous().unsqueeze(0), v.unsqueeze(0)
        # AITER's own check, which `use_prepare_flydsl` asks: where it declines,
        # AITER runs its Triton prepare pair, which reads this v (a column view)
        # as contiguous rows and is not checked against the bucket's schedule.
        # The build keeps a GPU it declines on the sequential kernel
        # (`_chunked_capture_unsupported`), and the bucket choice a bucket
        # whose v is too large (`AiterGDNKernels.captures_chunked`), so this
        # only stops, at warm-up, a v neither foresaw (it never runs at replay).
        if not gdn_prepare_flydsl_supported(k, v):
            raise NotImplementedError(
                f"AITER declines FlyDSL's prepare for this {self._num_tokens}-token GDN prefill bucket (v "
                f"{tuple(v.shape)}), which the build and the bucket choice expected it to serve, and the "
                "Triton prepare it would run instead is not checked against a bucket's schedule. "
                "linear_attn.max_captured_prefill_tokens: 0 runs every GDN prefill bucket eagerly"
            )
        self._fresh.zero(state)
        g, beta = compiled(gdn_gates, dynamic_args=(0, 1))(a, b, a_log, dt_bias)
        # Only the rows' tokens are written; zeros keep the bucket's tail
        # finite for the layers after.
        out = torch.zeros(v.shape, dtype=q.dtype, device=q.device)
        chunk_gated_delta_rule_opt_vk(
            q=q, k=k, v=v,
            o=out,
            g=g.unsqueeze(0), beta=beta.unsqueeze(0),
            scale=self._kernels.scale,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=plan.cu_seqlens,
            state_dtype=state.dtype,
            use_chunk_hip=True,
            use_prepare_flydsl=True,
            prefill_metadata=self._schedule,
            initial_state_indices=plan.slots,
            inplace_final_state=True,
        )
        return out.squeeze(0)


class AiterSequentialPrefill(GDNPrefillKernel):
    """``fused_rearrange_sigmoid_gated_delta_rule`` over a capture bucket.

    The kernel reads a row's initial state from column 0 of a ``[rows,
    tokens]`` slot map and stores the state after token t to column t where it
    is not -1, so each row gets its slot at column 0 and at its last token. A
    row the pool addresses to its sink (padding, or nothing to extend) gets -1
    throughout and is skipped.
    """

    # q/k/v are packed into one [tokens, 2K+V] operand here, and a/b copied
    # by AITER's wrapper
    takes_strided_inputs = True

    def __init__(self, kernels: AiterGDNKernels, bs: int, num_tokens: int):
        self._kernels = kernels
        self.qk_l2norm_in_kernel = kernels.qk_l2norm
        self._bs, self._num_tokens = bs, num_tokens
        self._fresh = _FreshSlots()
        # A captured graph holds the map's address, so it is sized once to the
        # bucket (no row of it is longer than its token count), on first plan.
        self._map: torch.Tensor | None = None
        self._rows = 0

    def _allocate(self, device: torch.device) -> None:
        i32 = dict(dtype=torch.int32, device=device)
        self._map = torch.full((self._bs, self._num_tokens), -1, **i32)
        self._last = torch.empty(self._bs, **i32)
        self._cols = torch.arange(self._num_tokens, **i32)
        self._first = self._cols == 0
        self._none = torch.full((), -1, **i32)

    def plan(self, plan: GDNPrefillPlan) -> None:
        _refuse_checkpoints(plan)
        rows = plan.num_rows
        if rows > self._bs or max(plan.spans, default=0) > self._num_tokens:
            raise ValueError(
                f"a {rows}-row step with spans up to {max(plan.spans, default=0)} "
                f"does not fit a bucket of {self._bs} rows and "
                f"{self._num_tokens} tokens"
            )
        device = plan.slots.device
        if self._map is None:
            self._allocate(device)
        # Each row's last token, from the host; -1 for a row without one, and for
        # a row the pool sends to its sink even if it has a span (a mixed step's
        # decode run), which then never matches. The slots are already on device.
        last = [span - 1 if span else -1 for span in plan.real_spans]
        self._last[:rows].copy_(
            torch.tensor(last, dtype=torch.int32, pin_memory=device.type == "cuda"),
            non_blocking=True,
        )
        ends = torch.where(plan.slots[:rows] == SINK_SLOT, self._none, self._last[:rows])[:, None]
        cells = (self._cols == ends) | (self._first & (ends >= 0))
        torch.where(
            cells, plan.slots[:rows, None], self._none, out=self._map[:rows],
        )
        self._fresh.plan(plan)
        self._rows = rows

    def run(self, plan, q, k, v, a, b, state, a_log, dt_bias):
        from aiter.ops.triton.gated_delta_net import (
            fused_rearrange_sigmoid_gated_delta_rule,
        )

        n = q.shape[0]
        self._fresh.zero(state)
        qkv = torch.cat((q.reshape(n, -1), k.reshape(n, -1), v.reshape(n, -1)), dim=-1)
        # Skipped rows and a bucket's tail past the last row are never written;
        # zeros there keep the tail finite for the layers after.
        out = torch.zeros((n, v.shape[1], v.shape[2]), dtype=q.dtype, device=q.device)
        fused_rearrange_sigmoid_gated_delta_rule(
            A_log=a_log, a=a, b=b, dt_bias=dt_bias, qkv=qkv,
            key_dim=q.shape[1] * q.shape[2], value_dim=v.shape[1] * v.shape[2],
            head_k_dim=q.shape[2], head_v_dim=v.shape[2],
            scale=self._kernels.scale,
            initial_state=state,
            inplace_final_state=True,
            cu_seqlens=plan.cu_seqlens,
            ssm_state_indices=self._map[: self._rows],
            use_qk_l2norm_in_kernel=self._kernels.qk_l2norm,
            core_attn_out=out,
        )
        return out


class FlyDSLDecode(GDNDecodeKernel):
    """FlyDSL's decode: q/k/v/a/b read as the projection's column views, the
    pool updated in place by slot. A -1 slot gets zeros and leaves the pool
    alone (only without a sink, which this backend refuses).

    Compiled on first call per launch shape (strides and a tiling chosen from
    rows x heads), so each capture bucket compiles in its eager warmup.
    """

    takes_strided_inputs = True

    def __init__(self, kernels: AiterGDNKernels):
        self._kernels = kernels
        self.qk_l2norm_in_kernel = kernels.qk_l2norm

    def run(self, plan, q, k, v, a, b, state, a_log, dt_bias):
        from aiter.ops.flydsl.linear_attention_kernels import flydsl_gdr_decode

        n = q.shape[0]
        out = torch.empty((n, 1, v.shape[1], v.shape[2]), dtype=q.dtype, device=q.device)
        # one token per row: the sequence axis is unsqueezed
        flydsl_gdr_decode(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1),
            a.unsqueeze(1), b.unsqueeze(1),
            self._kernels.dt_bias_as(dt_bias, q.dtype), a_log,
            plan.slots, state, out,
            use_qk_l2norm=self._kernels.qk_l2norm,
            need_shuffle_state=False,
        )
        return out.view(n, v.shape[1], v.shape[2])


class AiterSequentialDecode(GDNDecodeKernel):
    """The sequential kernel at one token per row, for geometries or scales
    FlyDSL's decode does not take."""

    takes_strided_inputs = True

    def __init__(self, kernels: AiterGDNKernels):
        self._kernels = kernels
        self.qk_l2norm_in_kernel = kernels.qk_l2norm

    def run(self, plan, q, k, v, a, b, state, a_log, dt_bias):
        from aiter.ops.triton.gated_delta_net import (
            fused_rearrange_sigmoid_gated_delta_rule,
        )

        n = q.shape[0]
        qkv = torch.cat((q.reshape(n, -1), k.reshape(n, -1), v.reshape(n, -1)), dim=-1)
        out = torch.empty((n, v.shape[1], v.shape[2]), dtype=q.dtype, device=q.device)
        fused_rearrange_sigmoid_gated_delta_rule(
            A_log=a_log, a=a, b=b, dt_bias=dt_bias, qkv=qkv,
            key_dim=q.shape[1] * q.shape[2], value_dim=v.shape[1] * v.shape[2],
            head_k_dim=q.shape[2], head_v_dim=v.shape[2],
            scale=self._kernels.scale,
            initial_state=state,
            inplace_final_state=True,
            cu_seqlens=self._kernels.row_offsets(n, q.device),
            # one token per row, so a 1-D map is each row's read and write slot
            ssm_state_indices=plan.slots,
            use_qk_l2norm_in_kernel=self._kernels.qk_l2norm,
            core_attn_out=out,
        )
        return out
