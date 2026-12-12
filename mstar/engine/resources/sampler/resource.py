import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict

import numpy as np
import torch

from mstar.distributed.communication import JointGroups
from mstar.engine.resources.base import CachedPrefix, EngineResourceInfo, Resource
from mstar.engine.resources.resident import CapturedResidentStep, ResidentPlan, ResidentPlanner, ResidentWrites
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.sampler.config import (
    SAMPLED_LOGPROB,
    LoopbackState,
    SamplerSpec,
    SamplerStep,
    SamplingReqConfig,
)
from mstar.engine.resources.sampler.resident import SamplerCells
from mstar.engine.resources.sampler.utils import (
    FUSED_SAMPLE_MAX_VOCAB,
    AcceleratorGraphableSampler,
    FilterOrder,
    FusedDrawArgs,
    GenerationHistory,
    Sampler,
    SamplerBuffers,
    SamplingConfig,
    SamplingRows,
    _rng_offset_stride,
    filters_softmax,
    samples_greedy,
)
from mstar.engine.resources.sampler.verify import (
    DraftArgs,
    draft_seen,
    filtered_probs,
    greedy_verify,
    sampled_verify,
    target_tokens,
    verify_rows,
)
from mstar.engine.resources.step import ASKS, AdmitOutcome, SlotLease, StepContext
from mstar.utils.device import DeviceCapability
from mstar.utils.h2d import PinnedStager
from mstar.utils.knobs import device_loopback_enabled, sampler_ingraph_scatter
from mstar.utils.profiler import PhaseLaps

logger = logging.getLogger(__name__)


class SamplerResource(Resource):
    prefix_skip_safe = True
    # samples the global step, after the layer stack gathered it
    supports_split_steps = True
    # a rebuild row's draw never commits, so a drop has nothing here to discard
    supports_drop = True

    def can_capture(self) -> bool:
        return DeviceCapability.of(self._device).graph_backend is not None

    # TODO: this is  a light wrapper around mstar/engine/resources/sampler/utils.py. In the future,
    # we should rip out the parts we need from sampling.py and discard the rest.
    def __init__(
        self,
        vocab_size: int | None,
        enable_repetition_penalty: bool,
        device: torch.device,
        comm_group: JointGroups | None=None,
        enable_min_p: bool = False,
        loopback_state: Mapping[str, LoopbackState] | None = None,
        max_repetition_window: int = 0,
        min_tokens_stop_ids: tuple[int, ...] = (),
        enable_top_p_first: bool = False,
        enable_logprobs: bool = False,
        enable_processed_logprobs: bool = False,
        greedy_capture: bool | None = None,
        verify_draft_tokens: int = 0,
        unfiltered_lean: bool = False,
    ):
        self.verify_draft_tokens = verify_draft_tokens
        self._unfiltered_lean = unfiltered_lean
        self._track_seen_tokens = enable_repetition_penalty
        self._loopback_state = dict(loopback_state or {})
        self._enable_min_p = enable_min_p
        self._enable_logprobs = enable_logprobs
        self._enable_processed_logprobs = enable_processed_logprobs
        self._vocab_size = vocab_size if self._track_seen_tokens else None
        # A step whose rows all sample greedily runs lean, taking each row's argmax;
        # with ``unfiltered_lean``, one whose rows filter nothing, without the
        # filters (`lean_for`). By default only where the full sampler is the
        # multi-kernel one: a narrower vocabulary draws in one kernel already.
        self.lean_capture = (
            vocab_size is not None and vocab_size > FUSED_SAMPLE_MAX_VOCAB
            if greedy_capture is None else greedy_capture
        )
        self._max_repetition_window = max_repetition_window
        self._enable_top_p_first = enable_top_p_first
        if max_repetition_window < 0:
            raise ValueError(f"max_repetition_window={max_repetition_window} must be >= 0")
        # What each request has generated, for the windowed penalty and the
        # min-tokens floor; shared by the eager and graph samplers, and built
        # only when the spec enables one of them. The filter order needs none.
        self._history: GenerationHistory | None = None
        self._stop_ids: torch.Tensor | None = None
        if max_repetition_window or min_tokens_stop_ids:
            self._history = GenerationHistory(max_repetition_window, device)
        if min_tokens_stop_ids:
            self._stop_ids = torch.tensor(
                sorted(set(min_tokens_stop_ids)), dtype=torch.long, device=device,
            )
        # Decided once for the node, so its eager and captured steps draw through
        # the same kernel: fused_sample (small vocabularies) lacks these processors,
        # so a node that enables one draws through FlashInfer, asked for or not.
        self.fused_draw = not (
            enable_min_p or self._history is not None or enable_top_p_first or enable_processed_logprobs
        )
        self._sampler = Sampler(
            device=device,
            tp_group=comm_group,
            history=self._history,
            stop_ids=self._stop_ids,
            enable_top_p_first=enable_top_p_first,
            fused_draw=self.fused_draw,
        )
        # Two flags, because they have different lifetimes.
        #
        # `_apply_penalty_this_step` is the CAPABILITY: whether the sampling
        # kernel this step runs contains the penalty at all. `APPLY_PENALTY` is
        # a Triton constexpr baked when the graph is captured (see
        # `fused_temperature_softmax`), so a replay cannot toggle it — this has
        # to be the value capture saw, and it is what `sample` forwards.
        #
        # `_penalty_needed_this_step` is the LIVENESS: whether the penalty can
        # change a logit at all right now. With every resident request at
        # `repetition_penalty == 1.0` the baked kernel is
        # `where(x > 0, x / 1.0, x * 1.0)` — an identity map WHATEVER the
        # seen-token mask holds — so the mask may be left stale and every bit of
        # staging/gathering/syncing around it is skippable, bit-exactly. That
        # traffic is bs x [vocab] copies plus a [bs, vocab] gather per step, all
        # off-graph on the GPU thread's critical path, so dropping it when it
        # cannot matter is the whole point of the split.
        self._apply_penalty_this_step: bool = enable_repetition_penalty
        self._apply_filters_this_step: bool = True
        self._penalty_needed_this_step: bool = enable_repetition_penalty
        # Resident requests that asked for a penalty. Held as a set rather than
        # recomputed per step: `admit` is on the per-step path and this only
        # moves on ingest/remove.
        self._penalty_rids: set[str] = set()
        # Resident requests that asked for log-probs: with none, no step's
        # log-prob rows are copied to the host.
        self._logprob_rids: set[str] = set()
        self._logprobs_this_step = False
        # Resident requests that don't sample greedily (`samples_greedy`), so
        # a step over the rest runs lean. Kept like the two sets above, and read
        # per step only when it isn't empty.
        self._sampled_rids: set[str] = set()
        # Resident requests that don't draw from their temperature softmax itself: their top-k, top-p or min-p filters
        # it (`filters_softmax`), or a penalty moves it. With ``unfiltered_lean``, a step over the rest runs lean,
        # without the filters and the penalty.
        self._filtering_rids: set[str] = set()
        # whether the step planned last runs lean: taking each row's argmax, or without the filters
        self._greedy_this_step = False
        self._unfiltered_this_step = False
        self._sampled_this_step = False
        self._device = device
        self._comm_group = comm_group
        # Admission decides at one rank only, as in `RecurrentStatePool`: the ranks
        # of a lockstep instance could otherwise hold a request back on one rank and
        # run it on another. The in-graph rows are fixed, so they need admission;
        # above one rank the masters grow and the scatter runs after the replay.
        self._decides = comm_group is None or comm_group.world_size == 1
        self._cg_buffers: SamplerBuffers | None = None
        self._cg_max_bs = 0
        self._cg_slots = 1

        # This is set during plan in the cuda graph case
        self._cg_sampler: AcceleratorGraphableSampler | None = None
        # pre-planned a step ahead, promoted by the next non-preplan plan
        self._preplan_cg_sampler: AcceleratorGraphableSampler | None = None
        self._preplan_key = None
        self._preplanned = False
        # (cg slot, padded bs) of the step planned last, for the last-token
        # read in ``loopback_tokens``; None on an eager step
        self._step_slot: tuple[int, int] | None = None
        # whether the last sampled token is persisted by slot at all: off until
        # a node that reads the masters registers (``enable_device_loopback_reader``)
        self._keep_last_token = False
        # rid -> the prompt tokens a cache hit kept out of each walk's inputs. Keyed by the
        # position after them, so a repeated probe replaces its own entry.
        self._cached_prefix: dict[str, dict[int, torch.Tensor]] = {}
        # this step's `SamplerStep.kept_rids`, for the eager draw and the in-graph scatter index
        self._kept_rids: frozenset[int] | None = None
        # row indices for `overwrite_rows`, H2D from a ring of pinned buffers
        self._row_stager: PinnedStager | None = None
        # this node's resident rows, once its planner binds this sampler
        self._cells: SamplerCells | None = None
        # (bucket, cg slot) of the step planned last when it is resident, and
        # its sampler rows on the device; None on a host-planned step
        self._step_rows: tuple | None = None
        self._step_index: torch.Tensor | None = None

    @property
    def _penalty_live(self) -> bool:
        """Whether any resident request wants a repetition penalty.

        Resource-level rather than per-step, deliberately. A per-step answer
        would let a request decode for a stretch with its mask un-synced and
        then land in a batch beside a penalised one, at which point the penalty
        would be applied against a mask missing everything generated meanwhile.
        Keyed on residency, the masks are maintained from the moment anyone
        needs them; a request sitting at 1.0 accumulates a stale mask that only
        its own (inert) row ever reads.
        """
        return self._track_seen_tokens and bool(self._penalty_rids)

    @classmethod
    def build(cls, spec: SamplerSpec, info: EngineResourceInfo):
        return cls(
            vocab_size=spec.vocab_size,
            enable_repetition_penalty=spec.enable_repetition_penalty,
            device=info.device,
            comm_group=info.joint_comm_group,
            enable_min_p=spec.enable_min_p,
            loopback_state=spec.loopback_state,
            max_repetition_window=spec.max_repetition_window,
            min_tokens_stop_ids=tuple(spec.min_tokens_stop_ids),
            enable_top_p_first=spec.enable_top_p_first,
            enable_logprobs=spec.enable_logprobs,
            enable_processed_logprobs=spec.enable_processed_logprobs,
            greedy_capture=spec.greedy_capture,
            verify_draft_tokens=spec.verify_draft_tokens,
            unfiltered_lean=spec.unfiltered_lean,
        )

    def build_accelerator_graph_buffers(
        self, slots, max_bs: int, max_seq_len: int
    ):
        del max_seq_len
        cg_slots = max((s.slot for s in slots), default=0) + 1
        # every runner capturing against this node calls in; reallocating would
        # drop the rows already registered, so only grow
        if (
            self._cg_buffers is not None
            and max_bs <= self._cg_max_bs
            and cg_slots <= self._cg_slots
        ):
            return
        self._cg_max_bs = max(max_bs, self._cg_max_bs)
        self._cg_slots = max(cg_slots, self._cg_slots)
        self._cg_buffers = SamplerBuffers.allocate(
            max_batch_size=self._cg_max_bs, device=self._device,
            tp_group=self._comm_group,
            vocab_size=self._vocab_size,
            cg_slots=self._cg_slots,
            ingraph_scatter=self._keep_last_token and sampler_ingraph_scatter() and self._decides,
            loopback_state=self._loopback_state,
            fused_draw=self.fused_draw,
            **self._scalar_options(),
        )
        self._cg_buffers.cells = self._cells

    def _scalar_options(self) -> dict:
        """What decides the scalars a captured sampler reads per row."""
        options = dict(enable_min_p=self._enable_min_p, enable_logprobs=self._enable_logprobs)
        if self._device.type == "cuda":
            # CUDA-only (requests asking for them are refused elsewhere), so
            # another device's captured sampler is left exactly as it was
            options.update(
                history=self._history,
                stop_ids=self._stop_ids,
                enable_top_p_first=self._enable_top_p_first,
                enable_processed_logprobs=self._enable_processed_logprobs,
            )
        return options

    def ingest_request(self, rid: str, overrides: SamplingReqConfig | None=None):
        extra_kwargs = asdict(overrides) if overrides is not None else {}
        self._sampler.add_request(request_id=rid)
        self._sampler.set_config(
            request_id=rid,
            vocab_size=self._vocab_size,
            **extra_kwargs
        )
        # Read off the resolved config rather than `overrides`, so a request
        # that leaves the penalty unset takes the same default the sampler will.
        resolved = self._sampler._sampling_config[rid]
        # written so NaN fails too; NaN would also slip past the `> 0` check below
        if not 0.0 <= resolved.min_p <= 1.0:
            self._sampler.remove_request(rid)
            raise ValueError(
                f"request {rid!r} asks for min_p={resolved.min_p}; it must be in [0, 1]"
            )
        if resolved.min_p > 0 and not self._enable_min_p:
            # the graph-captured sampler has no min-p buffer, so honouring it
            # eagerly but not in graph would make sampling depend on the path
            self._sampler.remove_request(rid)
            raise ValueError(
                f"request {rid!r} asks for min_p={resolved.min_p} but the node's "
                "SamplerSpec has enable_min_p=False"
            )
        problem = self._generation_controls_problem(resolved)
        if problem is not None:
            self._sampler.remove_request(rid)
            raise ValueError(f"request {rid!r} {problem}")
        # after the refusals, so a refused request leaves no stale entry
        if resolved.presence_penalty != 1.0:
            self._penalty_rids.add(rid)
        if resolved.return_logprobs:
            self._logprob_rids.add(rid)
        # a re-ingest replaces the request's config
        if samples_greedy(resolved):
            self._sampled_rids.discard(rid)
        else:
            self._sampled_rids.add(rid)
        if filters_softmax(resolved) or resolved.presence_penalty != 1.0:
            self._filtering_rids.add(rid)
        else:
            self._filtering_rids.discard(rid)
        if self._history is not None:
            self._history.register(rid)
        if self._cg_buffers is not None and not self._cg_buffers.ingraph_scatter:
            # with the in-graph scatter the row is taken at admission (`reserve`)
            self._cg_buffers.register_request(
                rid, sampling_config=self._sampler._sampling_config[rid]
            )

    def _generation_controls_problem(self, cfg: SamplingConfig) -> str | None:
        """Why this node cannot serve ``cfg``'s generation-aware settings, if
        it cannot. Each needs its capability on the spec: the graph-captured
        sampler carries only those, so honouring one eagerly but not in graph
        would make sampling depend on the path."""
        if cfg.repetition_window < 0 or cfg.min_tokens < 0 or cfg.top_p_min_keep < 1:
            return (
                f"asks for repetition_window={cfg.repetition_window}, "
                f"min_tokens={cfg.min_tokens}, top_p_min_keep={cfg.top_p_min_keep}; "
                "the first two must be >= 0 and the last >= 1"
            )
        if cfg.repetition_window > self._max_repetition_window:
            return (
                f"asks for repetition_window={cfg.repetition_window} but the node's "
                f"SamplerSpec has max_repetition_window={self._max_repetition_window}"
            )
        if cfg.repetition_window > 0 and not cfg.repetition_penalty > 0:
            return f"asks for a windowed repetition_penalty={cfg.repetition_penalty}; it must be > 0"
        if cfg.min_tokens > 0 and self._stop_ids is None:
            return (
                f"asks for min_tokens={cfg.min_tokens} but the node's SamplerSpec "
                "has no min_tokens_stop_ids"
            )
        if (cfg.top_p_first or cfg.top_p_min_keep > 1) and not self._enable_top_p_first:
            return (
                f"asks for top_p_first={cfg.top_p_first}, top_p_min_keep="
                f"{cfg.top_p_min_keep} but the node's SamplerSpec has "
                "enable_top_p_first=False"
            )
        if cfg.return_logprobs and not self._enable_logprobs:
            return "asks for return_logprobs but the node's SamplerSpec has enable_logprobs=False"
        processed = cfg.return_logprobs and cfg.logprobs_mode == "processed"
        if processed and not self._enable_processed_logprobs:
            return "asks for processed logprobs but the node's SamplerSpec has enable_processed_logprobs=False"
        if (cfg.uses_history or cfg.uses_filter_order or processed) and self._sampler.device.type != "cuda":
            return (
                "asks for repetition_window, min_tokens, top_p_first, top_p_min_keep or "
                f"processed logprobs, which are CUDA-only (device {self._sampler.device})"
            )
        return None

    def ingest_capture_row(self, rid: str):
        """A capture padding row: default config, no seen-token mask, and the
        trash row in the graph buffers rather than a slot of its own."""
        self._sampler.add_request(request_id=rid)
        if self._cg_buffers is not None:
            self._cg_buffers.register_trash_row(rid)

    def apply_cached_prefix(
        self, rid: str, node_name: str, graph_walk: str,
        inputs, prefix: CachedPrefix | None,
    ) -> None:
        """Keep the tokens the cache is about to skip, for `plan` to fold in.

        A step declares its tracked tokens from inputs the prefix has already
        been cut out of, so without these the mask would hold the prompt's tail
        alone and the penalty would let the model repeat the rest. A walk the
        cache serves whole runs no plan, so its tokens are kept until the next
        walk that does.

        The generation history needs nothing here: it counts generated tokens
        only, and a cached prefix is prompt.
        """
        del node_name, graph_walk
        # a walk that prefills from embeddings has no ids to keep
        if prefix is not None and prefix.tokens > 0 and inputs.input_ids is not None:
            self._cached_prefix.setdefault(rid, {})[prefix.position] = (
                inputs.input_ids[:prefix.tokens]
            )

    def remove_request(self, rid: str):
        self._sampler.remove_request(rid)
        self._penalty_rids.discard(rid)
        self._logprob_rids.discard(rid)
        self._sampled_rids.discard(rid)
        self._filtering_rids.discard(rid)
        self._cached_prefix.pop(rid, None)
        if self._history is not None:
            self._history.unregister(rid)
        if self._cg_buffers is not None:
            self._cg_buffers.unregister_request(rid)

    # Admission: with the in-graph scatter, a request's row in the masters the
    # captured graphs index, of which there are `sampler_slots`. A request takes
    # it before its first step and holds it until it is removed, which waits for
    # the steps still running it, so a row is never handed on while one of them
    # can still write it.

    def ask(self, rid: str, node_name: str, graph_walk: str) -> AdmitOutcome | None:
        bufs = self._cg_buffers
        if bufs is None or not bufs.ingraph_scatter or bufs.has_slot(rid):
            return None
        return ASKS

    def reserve(self, rid: str, node_name: str, graph_walk: str, published: None) -> int | None:
        return self._reserve(rid, 1)

    def reserve_past(self, rid: str, node_name: str, graph_walk: str, published: None) -> int | None:
        """`reserve`, leaving the first waiting request its row."""
        return self._reserve(rid, 2)

    def _reserve(self, rid: str, requests: int) -> int | None:
        """Give ``rid`` a row when there are rows for ``requests`` requests."""
        room = self._cg_buffers.free_rows
        if room < requests:
            return room
        self._cg_buffers.register_request(rid, sampling_config=self._sampler._sampling_config[rid])
        return None

    def unreserve(self, rid: str) -> None:
        self._cg_buffers.unregister_request(rid)

    def grew_since(self, mark: int) -> bool:
        return self._cg_buffers.free_rows > mark

    def _set_penalty_flags(self, step: SamplerStep, ctx: StepContext):
        """Settle this step's two penalty flags (and whether it filters).
        """
        if not ctx.is_preplan:
            self._apply_filters_this_step = step.apply_filters
            self._apply_penalty_this_step = (
                self._track_seen_tokens and step.apply_penalty
            )
            self._penalty_needed_this_step = (
                self._apply_penalty_this_step and self._penalty_live
            )
            if __debug__ and self._apply_penalty_this_step \
                    and not self._penalty_needed_this_step:
                self._assert_penalty_inert(ctx)

    def lean_for(self, rids) -> bool:
        """Whether every one of ``rids`` samples greedily (``samples_greedy``),
        so a step over them may take each row's argmax. With
        ``unfiltered_lean``, whether none of them filters (``filters_softmax``)
        or takes a penalty, so a step over them may leave both out: its verify
        reads each row's temperature softmax, at 0 too, and the filters cost it
        most of its time. From the configs set at ingest, which are the same on
        every rank of a lockstep instance."""
        if self._unfiltered_lean:
            return not self._filtering_rids or self._filtering_rids.isdisjoint(rids)
        return not self._sampled_rids or self._sampled_rids.isdisjoint(rids)

    def lean_captures(self, config_type) -> bool:
        """Batched captures only: there a row is a token, and the sampler a
        sizeable share of the step."""
        from mstar.engine.accelerator_graph_config import AcceleratorGraphConfigType

        return config_type == AcceleratorGraphConfigType.BASIC_BATCHED

    def _set_lean_flags(self, ctx: StepContext) -> None:
        """What this step leaves out where the engine names this sampler lean
        in it, from `lean_for`. A greedy step takes each row's argmax and skips
        the seen-token traffic, as its rows' penalties are all 1.0. With
        ``unfiltered_lean`` the lean step leaves the filters and the penalty
        out, which none of its rows takes; an eager one
        whose rows all sample greedily is a greedy step too, which verifies on
        any device, while a captured one replays its kernels whatever the rows."""
        lean = self.resource_key in ctx.lean
        if lean and not ctx.capture and not self.lean_for(ctx.request_ids):
            # its sampled rows would take the argmax silently, or its filtering rows draw unfiltered
            step, odd, why = (
                ("an unfiltered", self._filtering_rids, "leave their filters off") if self._unfiltered_lean
                else ("a greedy", self._sampled_rids, "sample greedily")
            )
            raise RuntimeError(
                f"sampler: {step} step ({ctx.slot_lease.bucket if ctx.slot_lease is not None else 'eager'}) has "
                f"rows that don't {why}: {sorted(odd.intersection(ctx.request_ids))}"
            )
        self._unfiltered_this_step = lean and self._unfiltered_lean
        self._greedy_this_step = lean and (
            not self._unfiltered_lean
            or (not ctx.capture and ctx.slot_lease is None and self._sampled_rids.isdisjoint(ctx.request_ids))
        )
        if self._unfiltered_this_step:
            self._apply_filters_this_step = self._apply_penalty_this_step = self._penalty_needed_this_step = False
        if self._greedy_this_step:
            self._penalty_needed_this_step = False

    def _assert_penalty_inert(self, ctx: StepContext) -> None:
        """Skipping the mask is sound only while every penalty in the step is 1.0.

        An O(bs) dict walk on the skip path — a rounding error next to the mask
        traffic it guards, and this invariant is subtle enough to be worth
        checking live. `python -O` drops it.
        """
        configs = self._sampler._sampling_config
        penalised = [
            rid for rid in ctx.request_ids
            # the plain attribute first: this runs every step, the property rarely
            if rid in configs and configs[rid].repetition_penalty != 1.0
            and configs[rid].presence_penalty != 1.0
        ]
        assert not penalised, (
            "repetition-penalty bookkeeping was skipped for a step carrying "
            f"penalised requests {penalised}; `_penalty_rids` is out of sync "
            "with the sampler's configs (a mid-request config update?)"
        )

    # Resident planning: the scalars as cells of the planner's rows, by its
    # slot; the rest by this sampler's own rows (`sampler/resident.py`).

    def max_repeats(self, step, ctx) -> int:
        """One for a step whose draws read or update state outside the graph
        (a penalty, a history window, an RNG offset scattered on the host) or
        with a row that wants log-probs or doesn't keep its draw. The rule state
        a forward stores (``loopback_writes``) is overwritten each replay, and
        commit persists the last one, so it doesn't count."""
        bufs = self._cg_buffers
        if (
            bufs is None or not bufs.ingraph_scatter or self._penalty_live or self._history is not None
            or (self._logprob_rids and not self._logprob_rids.isdisjoint(ctx.request_ids))
            or self._kept_rids_of(step, ctx) is not None
        ):
            return 1
        return ANY_REPEATS

    def resident_refusal(self) -> str | None:
        # never holds a node back: without a planner it stages its rows on the host
        return None

    def bind_resident(self, planner: ResidentPlanner, key: str) -> None:
        self._cells = SamplerCells(planner, SamplerBuffers.fields_for(**self._scalar_options()))
        if self._cg_buffers is not None:
            self._cg_buffers.attach_cells(self._cells)
        logger.info(
            "resident planning on %s: sampler %r keeps %s as cells; the RNG offset, last token, "
            "seen-token mask and history stay by its own rows",
            planner.node, key, ", ".join(f.name for f in self._cells.fields),
        )

    def resident_rows(self, rids: Sequence[int], slots: np.ndarray, rows: np.ndarray, writes: ResidentWrites) -> None:
        slot_of = self._cg_buffers.slot_of
        self._cells.rows(rids, slots, [slot_of(rid) for rid in rids], rows)

    def resident_stage(self, plan: ResidentPlan) -> None:
        self._cells.stage(plan)

    def resident_gather(self, step: CapturedResidentStep) -> None:
        if self._cells is None or self._cg_buffers is None:
            return
        self._cells.gather(step)
        # what the capture's sample reads
        self._step_rows = rows = (step.bucket, step.slot)
        self._step_index = self._cells.gather_view(*rows)
        self._cg_sampler = self._cells.sampler_for(self._cg_buffers, *rows)
        self._step_slot = (step.slot, step.bucket.bs)

    def _real_rows_index(self, ctx: StepContext) -> torch.Tensor | None:
        """A resident step's real rows by its own index row; None for a host
        step, whose slot's index row the scatters read."""
        rows = self._step_rows
        return None if rows is None else self._cells.gather_view(*rows, len(ctx.request_ids))

    def _resident_rows(self, ctx: StepContext) -> tuple | None:
        """(bucket, cg slot) of a resident step, which reads its scalars off the cells."""
        if self._cells is None or ctx.resident is None:
            return None
        return ctx.slot_lease.bucket, ctx.slot_lease.slot

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # Per-step gather indices are staged into a reused pinned buffer
        # (``_slot_idx_cpu``) behind an async H2D, so a single-buffered region
        # (a piecewise runner with no pre-plan) races when the host runs ahead.
        return True

    def clear_preplan(self):
        self._preplanned = False
        self._preplan_cg_sampler = None
        self._preplan_key = None

    def _plan_key(self, ctx: StepContext):
        """What identifies the step a pre-plan was staged for: its padded
        request rows and the slot they were leased on, or on a resident step
        the planner's stage, which it promotes only for the step it was built
        for (compared by identity: see ``_preplan_matches``)."""
        if self._resident_rows(ctx) is not None:
            return ctx.resident_plan
        lease = ctx.slot_lease
        return (tuple(ctx.padded_request_ids), lease.slot if lease is not None else None)

    def _preplan_matches(self, ctx: StepContext) -> bool:
        key = self._plan_key(ctx)
        if isinstance(key, ResidentPlan) or isinstance(self._preplan_key, ResidentPlan):
            return key is self._preplan_key
        return key == self._preplan_key

    @staticmethod
    def _kept_rids_of(step: SamplerStep, ctx: StepContext) -> frozenset[int] | None:
        """The rows whose draw commits: ``step.kept_rids`` less any row mid-prefill
        or rebuilding. A non-final chunk's token is not a real sample, so it
        advances no RNG offset and marks no token seen, and a rebuild row's
        request already has the token it draws."""
        mid_prefill, rebuild = ctx.chunk_tokens_after, ctx.rebuild_rids
        if not mid_prefill and not rebuild:
            return step.kept_rids
        kept = frozenset(ctx.request_ids) if step.kept_rids is None else step.kept_rids
        return kept - mid_prefill.keys() - rebuild

    def plan(self, step: SamplerStep, ctx: StepContext):
        laps = PhaseLaps(f"{ctx.plan_phase}.sampler.")
        self._set_penalty_flags(step, ctx)
        if not ctx.is_preplan:
            self._set_lean_flags(ctx)
            self._kept_rids = self._kept_rids_of(step, ctx)
            self._sampled_this_step = False
            # a step of several iterations keeps no log-prob row: `max_repeats` let it
            # repeat because none of its rows asked, and a request ingested since is
            # no row of it. Its one row per request would be the last replay's.
            self._logprobs_this_step = bool(self._logprob_rids) and ctx.repeats == 1
        if not ctx.is_preplan and self._penalty_live:
            configs = self._sampler._sampling_config
            for rid, tokens in step.prefill_tracked_tokens.items():
                # a replay's padding rows are declared too, and hold no mask
                if ctx.is_padding_row(rid):
                    continue
                if configs[rid].penalize_prompt:
                    self._sampler.get_token_mask(rid).add_tokens(tokens)
            # dropped as they are used: `plan` runs on every step of a resident
            # request, and these belong to the one prefill that was cut
            for rid in ctx.request_ids:
                skipped = self._cached_prefix.pop(rid, None)
                if skipped is not None and configs[rid].penalize_prompt:
                    for tokens in skipped.values():
                        self._sampler.get_token_mask(rid).add_tokens(tokens)

        # A step planned ahead promotes here. Its static config was gathered in
        # the preplan; the per-step state (RNG offset + seen-token mask) is NOT
        # double-buffered — it must reflect the previous step's commit, so
        # gather it inline now, on the default stream, after that commit.
        # Only the leased step the plan was staged for may promote it: a
        # different batch reaching the GPU thread first (a new request's
        # eager prefill while a decode step sits pre-planned) plans inline
        # and the staged plan is dropped, exactly as `reset_pre_plan_for_batch`
        # would have done.
        laps.lap("penalty")
        if self._preplanned and not ctx.is_preplan:
            if ctx.slot_lease is None or not self._preplan_matches(ctx):
                self.clear_preplan()
            else:
                self._gather_dynamic(ctx, ctx.slot_lease)
                laps.lap("dynamic")
                self._cg_sampler = self._preplan_cg_sampler
                self._preplan_cg_sampler = None
                self._preplanned = False
                self._step_slot = (ctx.slot_lease.slot, ctx.slot_lease.bucket.bs)
                return

        # invalidated on the inline path here (not in commit, which now runs
        # before output collection); a preplan must leave the in-flight one be
        if not ctx.is_preplan:
            self._cg_sampler = None
            self._step_slot = None
            self._step_rows = self._step_index = None
            self._sampler.logprobs = None
        lease = ctx.slot_lease
        if self._cg_buffers is None or lease is None:
            return

        cg_slot = lease.slot
        padded_bs = lease.bucket.bs
        rows = self._resident_rows(ctx)
        if rows is not None:
            # the graph gathers the scalars off the cells, and the resident
            # stage uploaded the step's rows when its batch changed
            sampler = self._cells.sampler_for(self._cg_buffers, *rows)
            kept = self._kept_rids_of(step, ctx)
            if kept is not None:
                self._cells.drop_draws(*rows, ctx.request_ids, kept)
            laps.lap("resident")
        else:
            # static config only: safe to pre-plan (unchanged step to step). A
            # preplan leases a different slot, so this is disjoint from the in-flight
            # forward's buffers.
            # Real rids: gather_static pads to padded_bs itself (the tail reads
            # slot 0, a defaults row) and gates the scatter-back on the real count.
            self._cg_buffers.gather_static(ctx.request_ids, padded_bs, cg_slot)
            sampler = self._cg_buffers.sampler_for(padded_bs, cg_slot)
            laps.lap("static")
        if ctx.is_preplan:
            self._preplan_cg_sampler = sampler
            self._preplan_key = self._plan_key(ctx)
            self._preplanned = True
        else:
            # fresh inline (capture / no preplan): gather the per-step state too
            self._gather_dynamic(ctx, lease)
            laps.lap("dynamic")
            self._cg_sampler = sampler
            self._step_slot = (cg_slot, padded_bs)

    def _gather_dynamic(self, ctx: StepContext, lease: SlotLease):
        """Gather the per-step RNG offset + seen-token mask (and the
        generation history, if any) into this step's slot, inline so they
        reflect the previous step's committed tokens.

        The mask half is the expensive half and is skipped whenever the penalty
        is inert this step — see the flags in `__init__`. The RNG offset is
        always gathered: it advances in-graph every step regardless."""
        cg_slot = lease.slot
        padded_bs = lease.bucket.bs
        if self._penalty_needed_this_step:
            self._cg_buffers.stage_seen_token_masks(
                request_ids=ctx.request_ids,
                seen_masks=[self._sampler.get_token_mask(rid) for rid in ctx.request_ids]
            )
        rows = self._step_rows = self._resident_rows(ctx)
        if rows is None:
            self._step_index = None
            self._cg_buffers.gather_dynamic(
                ctx.request_ids, padded_bs, cg_slot,
                gather_seen_tokens=self._penalty_needed_this_step, kept=self._kept_rids,
            )
        else:
            self._step_index = self._cells.gather_view(*rows)
            self._cg_buffers.gather_rows(
                self._step_index, padded_bs, cg_slot, gather_seen_tokens=self._penalty_needed_this_step,
            )
        if self._history is not None:
            self._history.gather_step(ctx.request_ids, padded_bs)

    def commit(self, step: SamplerStep, ctx: StepContext):
        # None on an eager step, which never gathered one
        if self._cg_buffers is None or self._cg_sampler is None:
            return
        kept = self._kept_rids_of(step, ctx)
        keep = None if kept is None else [rid in kept for rid in ctx.request_ids]
        keep_gpu = None
        if self._keep_last_token and step.loopback_writes:
            # the forward wrote these per-step rows (``store_loopback_state``)
            keep_gpu = self._cg_buffers.keep_mask(keep)
            index = self._real_rows_index(ctx)
            for name in step.loopback_writes:
                self._cg_buffers.scatter_loopback(name, ctx.slot_lease.slot, keep=keep_gpu, index=index)
        if self._history is not None:
            # gathered and scattered outside the graph, whichever way the offsets go
            if keep_gpu is None:
                keep_gpu = self._cg_buffers.keep_mask(keep)
            self._history.scatter_step(keep_gpu)
        if self._cg_buffers.ingraph_scatter:
            # the captured sample scattered both rows itself, a dropped row's to the trash row
            if self._penalty_needed_this_step:
                self._cg_sampler.sync_seen_token_masks(
                    [self._sampler.get_token_mask(rid) for rid in ctx.request_ids],
                    keep=keep,
                )
            return
        laps = PhaseLaps("res.commit.sampler.")
        if keep_gpu is None:
            keep_gpu = self._cg_buffers.keep_mask(keep)
        index = self._real_rows_index(ctx)
        self._cg_buffers.scatter_offset(ctx.slot_lease.slot, keep=keep_gpu, index=index)
        laps.lap("offset")
        if self._keep_last_token:
            self._cg_buffers.scatter_last_token(ctx.slot_lease.slot, keep=keep_gpu, index=index)
            laps.lap("last_token")
        # Skipped when nothing read the mask this step: there is then nothing to
        # copy back, and the rows go stale only for requests at penalty 1.0,
        # which never read them. See `_penalty_live` for why that stays sound.
        if self._penalty_needed_this_step:
            self._cg_sampler.sync_seen_token_masks(
                [self._sampler.get_token_mask(rid) for rid in ctx.request_ids],
                keep=keep,
            )

    ### Submodule-level functionality

    # Out of the caller's compiled frame: dynamo would guard on the ids it passes on.
    @torch.compiler.disable
    def sample(
        self, request_ids: list[str], logits: torch.Tensor, **kwargs
    ):
        """One token per row of ``logits``, in ``request_ids`` order.

        Called from the forward, so the batch it ran on is the batch to hand
        here: under capture that is the slot's padded rows and its dummy ids,
        which is what the graph sampler's per-row params were gathered for.
        The eager sampler keys off request ids and sees the real batch only.
        """
        if self._enable_logprobs:
            # under capture this fires once, at capture; a replay never calls in
            if self._sampled_this_step:
                raise RuntimeError("log-probs need one sample() per step, and this node's forward samples again")
            self._sampled_this_step = True
        if self.verify_draft_tokens and not self._greedy_this_step:
            return self._draw(request_ids, logits)
        if self._cg_sampler is not None:
            # The capability flag, not the liveness one. Under a replay this
            # argument is inert (the kernel variant was baked at capture), and
            # under capture it has to match what every later replay will run.
            # `_penalty_needed_this_step` only ever suppresses work that cannot
            # change the result, so leaving the kernel on costs nothing.
            return self._cg_sampler.sample(
                request_ids, logits,
                apply_penalty=self._apply_penalty_this_step,
                apply_filters=self._apply_filters_this_step,
                greedy=self._greedy_this_step,
            )
        bufs = self._cg_buffers
        by_slot = bufs is not None and all(bufs.has_slot(rid) for rid in request_ids)
        slots = offsets = None
        if by_slot:
            # draw at the counter captured steps use, so mixing the two never redraws an offset
            slots, offsets = bufs.eager_offsets(request_ids)
        tokens = self._sampler.sample(
            request_ids, logits, apply_penalty=self._apply_penalty_this_step,
            apply_filters=self._apply_filters_this_step, kept_rids=self._kept_rids,
            rand_offset=offsets, greedy=self._greedy_this_step,
        )
        if by_slot:
            self._advance_eager(request_ids, slots, offsets, _rng_offset_stride(logits.device.type, logits.shape[-1]),
                                tokens)
        return tokens

    def _draw(self, request_ids: list[str], logits: torch.Tensor) -> torch.Tensor:
        """A verifying sampler's `sample`: each row's token drawn as `verify` draws its tokens, at the row's own seed
        and offset (`target_tokens`), so a request draws the same token in any batch, its prompt's token as its
        verified ones (`sample`'s FlashInfer draw, past the one-kernel vocabulary, reads row 0's seed and offset)."""
        n = logits.shape[0]
        offset, slots = self._verify_offsets(request_ids, n, logits.device, sampled=True)
        settings = self._verify_settings(request_ids, n, logits.device)
        penalty = self._penalty(request_ids, n, logits)
        target, filtered = self._target(logits, settings, 1, penalty)
        token = self._sampler._broadcast_tokens(target_tokens(target, settings.temperature, settings.seed, offset,
                                                              filtered))
        if penalty is not None:
            self._count(request_ids, token[:, None])
        self._land(request_ids, token, 1, offset, slots)
        return token

    def _target(
        self, logits: torch.Tensor, settings: SamplingRows, width: int,
        penalty: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, bool]:
        """What the draw kernels read for ``logits``, ``width`` rows a request, and whether it is filtered. A step
        that filters (top-k / top-p, or min-p where the node has it) or penalizes (``penalty``: each request's
        repetition penalty and the tokens each row of logits counts) draws from the distribution `sample` draws from,
        through its kernels, as log-probabilities; else the kernels take the logits and apply the temperature
        themselves. A lean step's rows filter nothing."""
        filters = self._apply_filters_this_step and not self._unfiltered_this_step
        if penalty is None and not (filters or (settings.min_p is not None and not self._unfiltered_this_step)):
            return logits, False

        def rows(t: torch.Tensor) -> torch.Tensor:
            # each request's setting on each of its rows of logits, stored: the filters index it by row
            return t[:, None].expand(-1, width).contiguous().view(-1)

        top_k, top_p = settings.top_k, settings.top_p
        if not filters:
            # top-k 0 and top-p 1 are off, as `sample` writes them on a step without the filters
            top_k, top_p = torch.zeros_like(top_k), torch.ones_like(top_p)
        order = settings.order
        return filtered_probs(
            logits, rows(settings.temperature), rows(top_k), rows(top_p),
            None if settings.min_p is None else rows(settings.min_p),
            None if order is None else FilterOrder(rows(order.top_p_first), rows(order.min_keep)),
            None if penalty is None else rows(penalty[0]), None if penalty is None else penalty[1],
        ).log_(), True

    def _penalty(
        self, request_ids: list[str], n: int, logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The step's repetition penalty per row and the tokens each row's mask holds (``[n, V]`` bool), where the step
        applies one: the graph sampler's under capture (inert at 1.0 on a replay whose rows take none), else the eager
        sampler's rows."""
        cg = self._cg_sampler
        if cg is not None:
            if not self._apply_penalty_this_step or cg.seen_tokens_buf is None:
                return None
            return cg.rep_penalty_buf[:n], cg.seen_tokens_buf[:n]
        if not self._penalty_needed_this_step:
            return None
        configs = self._sampler._sampling_config
        penalties = torch.tensor([configs[rid].presence_penalty for rid in request_ids], device=logits.device)
        return penalties, self._sampler.seen_rows(request_ids, logits.shape[1])

    def _count(self, request_ids: list[str], tokens: torch.Tensor, accepted: torch.Tensor | None = None) -> None:
        """The tokens each row emitted (``tokens`` ``[n, w]``, a verify's first ``accepted + 1``) into its seen-token
        mask, which the next step's penalty reads: the graph sampler's rows, which the commit copies back to the
        kept rows' masks (`sync_seen_token_masks`), else each kept row's mask."""
        if accepted is not None:
            # past its emitted run a row repeats its last emitted token, which it holds anyway
            last = tokens.gather(1, accepted[:, None])
            tokens = torch.where(torch.arange(tokens.shape[1], device=tokens.device) <= accepted[:, None], tokens, last)
        cg = self._cg_sampler
        if cg is not None:
            # a scalar scatter, which a capture takes (an indexed assignment isn't)
            cg.seen_tokens_buf[: tokens.shape[0]].scatter_(1, tokens, True)
            return
        for i, rid in enumerate(request_ids):
            if self._kept_rids is None or rid in self._kept_rids:
                self._sampler.get_token_mask(rid).add_tokens(tokens[i])

    def _advance_eager(self, request_ids, slots, offsets, stride: int, tokens: torch.Tensor) -> None:
        """After an eager draw at the slots' counters: the step's kept rows move their offsets by ``stride``, and with
        no per-step row to scatter from, the masters take ``tokens`` by request, so the next step can still read its
        token on the device."""
        bufs, kept = self._cg_buffers, self._kept_rids
        bufs.advance_eager_offsets(
            slots, offsets, stride, keep=None if kept is None else bufs.keep_mask([rid in kept for rid in request_ids]),
        )
        if self._keep_last_token:
            bufs.write_last_tokens(request_ids, tokens, kept_rids=kept)

    def draft_args(self, request_ids: list[str]) -> DraftArgs:
        """Each row's draft parameters for the step (`DraftArgs`): its temperature, seed and offset, as `verify` reads
        them back, so a draft drawn with them is one `verify` recomputes from its logits. The rows of a greedy step
        are at temperature 0, where a draft is the argmax. Moves no offset: the verify that checks the drafts does.
        Called from the forward with its padded rows, once a step, before its `verify`."""
        n = len(request_ids)
        offset, _ = self._verify_offsets(request_ids, n, self._device, sampled=True)
        settings = self._verify_settings(request_ids, n, self._device)
        return DraftArgs(settings.temperature, settings.seed, offset)

    def verify(
        self, request_ids: list[str], logits: torch.Tensor, drafts: torch.Tensor,
        draft_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify ``drafts`` ``[n, k]`` against the target's ``logits`` ``[n * (k + 1), V]`` (row ``i``'s block from
        ``i * (k + 1)``) with each request's own settings, as `sample` would draw from them (`sampler.verify`).
        Returns the tokens ``[n, k + 1]`` and the drafts accepted per row ``[n]``, rank 0's on every rank. The token
        after each row's accepted drafts goes where `sample` puts its token, and each kept row's offset moves by
        ``k + 1``, the numbers a verify row draws. Called from the forward with its padded rows, as `sample` is.

        Drafts drawn with `draft_args` come with ``draft_logits`` ``[n, k, V']``, the logits each was drawn from, over
        the target's vocabulary or its first ``V'`` tokens (the rest then have no draft probability); without them the
        drafts are argmaxes (point masses)."""
        n, k = drafts.shape
        if k != self.verify_draft_tokens or len(request_ids) != n or logits.shape[0] != n * (k + 1):
            raise ValueError(f"sampler {self.resource_key!r} verifies {self.verify_draft_tokens} drafts a row of the "
                             f"step's {len(request_ids)}, and got {k} drafts over {n} rows for {logits.shape[0]} rows "
                             "of logits")
        vocab = logits.shape[1]
        if draft_logits is not None and (
            draft_logits.ndim != 3 or tuple(draft_logits.shape[:2]) != (n, k) or draft_logits.shape[2] > vocab
        ):
            raise ValueError(f"sampler {self.resource_key!r}: sampled drafts come with the logits they were drawn "
                             f"from, [{n}, {k}, V] with V at most the target's {vocab}, and got "
                             f"{tuple(draft_logits.shape)}")
        offset, slots = self._verify_offsets(request_ids, n, logits.device, sampled=not self._greedy_this_step)
        penalty = None
        if self._greedy_this_step:
            tokens, accepted = greedy_verify(logits, drafts)
        else:
            settings = self._verify_settings(request_ids, n, logits.device)
            # row j of a block counts what its request emitted and the j drafts before it, as one-token steps through
            # those drafts would have
            penalty = self._penalty(request_ids, n, logits)
            target, filtered = self._target(
                logits, settings, k + 1, None if penalty is None else (penalty[0], draft_seen(penalty[1], drafts)),
            )
            tokens, accepted = sampled_verify(
                target, drafts, verify_rows(n, k, offset), settings.temperature, settings.seed, draft_logits,
                filtered=filtered,
            )
        # one broadcast for the whole verdict, as `sample` broadcasts its token
        verdict = self._sampler._broadcast_tokens(torch.cat([tokens, accepted[:, None]], 1))
        tokens, accepted = verdict[:, : k + 1], verdict[:, k + 1]
        if penalty is not None:
            self._count(request_ids, tokens, accepted)
        self._land(request_ids, tokens.gather(1, accepted[:, None]).squeeze(1), k + 1, offset, slots)
        return tokens, accepted

    def _verify_offsets(
        self, request_ids: list[str], n: int, device: torch.device, sampled: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Each row's offset, and on an eager step over slots the slots, as `sample` reads them: the graph sampler's
        under capture, the slots' counters on an eager step over slots (so mixing the two never redraws an offset),
        else the eager sampler's, which only a ``sampled`` draw reads."""
        cg, bufs = self._cg_sampler, self._cg_buffers
        if cg is not None:
            if cg.ingraph_scatter:
                cg.gather_in_graph()
            return cg.offset_buf[:n], None
        if bufs is not None and all(bufs.has_slot(rid) for rid in request_ids):
            slots, offset = bufs.eager_offsets(request_ids)
            return offset, slots
        return (self._sampler.step_offsets(request_ids, device) if sampled else None), None

    def _verify_settings(self, request_ids: list[str], n: int, device: torch.device) -> SamplingRows:
        """A sampled verify's per-row settings: the graph sampler's under capture, else the eager sampler's rows."""
        cg = self._cg_sampler
        if cg is None:
            settings = self._sampler.row_settings(request_ids, device)
        else:
            settings = SamplingRows(
                cg.temperature_buf[:n], cg.top_k_buf[:n], cg.top_p_buf[:n],
                None if cg.min_p_buf is None else cg.min_p_buf[:n], cg.seed_buf[:n], cg.order,
            )
        if not self._apply_filters_this_step:
            settings = settings._replace(top_k=torch.zeros_like(settings.top_k), top_p=torch.ones_like(settings.top_p))
        return settings

    def _land(
        self, request_ids: list[str], token: torch.Tensor, stride: int, offset: torch.Tensor | None,
        slots: torch.Tensor | None,
    ) -> None:
        """After a verify draw, agreed across the instance: each row's ``token`` goes where `sample` puts its token,
        and its offset moves by ``stride``, on each of `sample`'s paths. The stride is the node's constant, so every
        rank advances alike, and a draw never meets the next step's."""
        cg = self._cg_sampler
        if cg is not None:
            cg.offset_buf.add_(stride)
            if cg.last_token_buf is not None:
                cg.last_token_buf[: token.shape[0]].copy_(token)
            if cg.ingraph_scatter:
                cg.scatter_in_graph(token)
        elif slots is not None:
            self._advance_eager(request_ids, slots, offset, stride, token)
        else:
            self._sampler.advance_offsets(request_ids, self._kept_rids, stride)

    def step_host_rows(self) -> dict[str, torch.Tensor]:
        """The step's log-prob rows. They assume one ``sample`` per step whose
        token is the row's emitted one, which ``sample`` enforces while
        log-probs are on; a node that samples more than once (a code
        predictor) needs its own path."""
        if not self._logprobs_this_step:
            return {}
        # a replay never calls `sample`: its rows are the slot's static ones
        rows = self._cg_sampler.logprob_buf if self._cg_sampler is not None else self._sampler.logprobs
        return {} if rows is None else {SAMPLED_LOGPROB: rows}

    def enable_device_loopback_reader(self) -> None:
        """A node of this sampler declares it reads its last sampled tokens
        back on the device (``ARNodeSubmodule.device_loopback``). Only then
        are the slot masters kept: the eager-step write behind them is a small
        synchronous host-to-device copy per step, and a node that takes its
        tokens on the host would pay it for nothing. Honours the knob."""
        self._keep_last_token = device_loopback_enabled()

    @property
    def has_slot_masters(self) -> bool:
        """Whether the last sampled token of every request is kept on the
        device by slot (the graph-buffer path): what the device-side
        loop-back needs. False on an eager-only node or with the knob off."""
        return self._cg_buffers is not None and self._keep_last_token

    @torch.compiler.disable
    def fused_draw_args(self) -> FusedDrawArgs | None:
        """This step's per-row parameters, for a kernel in the forward that draws each row's tokens as `sample` would.
        Rows are the batch the forward runs on, as for `sample`. None when `sample` would draw any other way: an eager
        step, the penalty, a kept last token, or a filter, write or broadcast besides the draw. The vocabulary isn't
        checked here: the caller holds it to ``FUSED_DRAW_MAX_VOCAB``. The kernel's caller advances the offsets with
        `advance_offsets`."""
        if self._cg_sampler is None or self._apply_penalty_this_step or self._keep_last_token:
            return None
        return self._cg_sampler.fused_draw_args(self._apply_filters_this_step)

    @torch.compiler.disable
    def advance_offsets(self, draws: int) -> None:
        """Move each row's RNG offset past ``draws`` draws, as that many `sample` calls would."""
        self._cg_sampler.advance_offsets(draws)

    def loopback_tokens(self, request_ids: list[str]) -> torch.Tensor:
        """The last sampled token of each row of this step, as its input ids,
        read on the device. Under a slot lease the planned slot's index row
        orders them (padding rows read slot 0); an eager step looks its
        requests up by slot. Call after ``plan``."""
        bufs = self._cg_buffers
        if bufs is None:
            raise RuntimeError("device loop-back needs the sampler's slot masters")
        if self._cg_sampler is not None and self._step_slot is not None:
            cg_slot, padded_bs = self._step_slot
            return bufs.gather_last_tokens(cg_slot, padded_bs, index=self._step_index)
        return bufs.last_tokens_for(request_ids)

    def loopback_state(self, name: str, request_ids: list[str]) -> torch.Tensor:
        """``[rows, width]``: each row's declared loop-back state ``name``
        (``SamplerSpec.loopback_state``), read like ``loopback_tokens``. A row
        whose slot was just (re)registered reads the state's default. Call
        after ``plan``."""
        bufs = self._cg_buffers
        if bufs is None:
            raise RuntimeError("device loop-back needs the sampler's slot masters")
        if self._cg_sampler is not None and self._step_slot is not None:
            cg_slot, padded_bs = self._step_slot
            return bufs.gather_loopback(name, cg_slot, padded_bs, index=self._step_index)
        return bufs.loopback_for(name, request_ids)

    @torch.compiler.disable
    def store_loopback_state(self, name: str, request_ids: list[str], values: torch.Tensor) -> None:
        """This step's new state ``name`` for every row, from the forward.
        Under a lease it lands in the slot's per-step row (captured with the
        step) and commit persists it, when the step declares it in
        ``SamplerStep.loopback_writes``; an eager step writes the slots by
        request."""
        bufs = self._cg_buffers
        if bufs is None:
            raise RuntimeError("device loop-back needs the sampler's slot masters")
        if self._cg_sampler is not None and self._step_slot is not None:
            cg_slot, padded_bs = self._step_slot
            bufs.loopback[name].slot_view(cg_slot, padded_bs).copy_(values)
        else:
            bufs.write_loopback(name, request_ids, values)

    def overwrite_rows(self, rows: list[int], *updates: tuple[torch.Tensor, torch.Tensor]) -> None:
        """``dst[rows] = src`` for each ``(dst, src)``: the rows of a
        loop-back read whose last step routed their value as a tensor instead
        (a request's first decode step). The row index goes up in one
        non-blocking copy from a pinned buffer the stager holds until it lands."""
        if not rows:
            return
        if self._row_stager is None:
            self._row_stager = PinnedStager(torch.long, numel=64)
        index = torch.empty(len(rows), dtype=torch.long, device=updates[0][0].device)
        self._row_stager.copy_(index, rows)
        for dst, src in updates:
            dst.index_copy_(0, index, src.to(dst.dtype))
