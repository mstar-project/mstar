import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import torch

from mstar.engine.resources import AttentionStep, Segment, SubmoduleStep
from mstar.engine.state.contract import ArrayStep
from mstar.model.submodule_base import ModelInputsFromEngine, NodeInputs
from mstar.model.utils import capture_ladder

logger = logging.getLogger(__name__)

# A compile mode of the engine's own rather than torch.compile's: Inductor's
# defaults in its deterministic mode, which picks each kernel's config by rule
# instead of timing candidates on the device, so every process compiles the
# same kernels and one input gives one output from any server. See
# ``accelerator_graph_runner.compile_kwargs``.
DETERMINISTIC_COMPILE_MODE = "deterministic"

# The batch sizes a capture takes when its config names none.
DEFAULT_CAPTURE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]


def check_compile_mode(mode: str | None) -> str | None:
    """A capture config's ``compile_mode``, refused at build rather than at capture,
    where the per-capture fallback would serve the bucket eager."""
    if mode is None or mode in ("default", DETERMINISTIC_COMPILE_MODE):
        return mode
    if not mode:
        # torch.compile takes a falsy mode for "default"
        raise ValueError("compile_mode is empty; name a mode or leave it None")
    try:
        from torch._inductor import list_mode_options

        options = list_mode_options(mode)
    except Exception as exc:
        raise ValueError(
            f"compile_mode={mode!r} is not a mode this torch.compile accepts: {exc}"
        ) from exc
    if options.get("triton.cudagraphs"):
        # Inductor's own graphs inside the runner's capture fail it
        raise ValueError(
            f"compile_mode={mode!r} turns on Inductor's CUDA graphs inside the runner's "
            "capture; use a -no-cudagraphs mode"
        )
    return mode


def check_inductor_options(options: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A capture config's ``inductor_options``, refused at build: each must name
    an Inductor config entry, and none may turn on Inductor's CUDA graphs."""
    if not options:
        return None
    import torch._inductor.config as inductor_config

    known = inductor_config.get_config_copy()
    unknown = sorted(name for name in options if name not in known)
    if unknown:
        raise ValueError(f"inductor_options names no Inductor config entry: {unknown}")
    if options.get("triton.cudagraphs"):
        # Inductor's own graphs inside the runner's capture fail it
        raise ValueError("inductor_options turns on Inductor's CUDA graphs inside the runner's capture")
    return dict(options)


class AcceleratorGraphConfigType(Enum):
    BASIC_BATCHED = "basic_batched"
    FLASH_INFER_PACKED = "flash_infer_packed"


class AcceleratorGraphConfig(ABC):
    def __init__(
        self,
        capture_graph_walk: str,  # "decode"
        replay_graph_walks: list[str] | None = None, # set to None to be just capture_graph_walk

        # Additional information added to the capture bucket key (e.g., requires_cfg).
        # Must be hashable.
        additional_key_info: Any | None = None,
        compile: bool = True, # whether to run torch.compile before cuda graph capture
        # torch.compile mode for the captured forward; None takes the deployment's
        # compile level (mstar serve -O), a mode opts the config out of it
        compile_mode: str | None = None,
        # Inductor config entries the compile runs under, over the mode's (or
        # the compile level's) own: e.g. which GEMM backends max-autotune may
        # pick, ``{"max_autotune_gemm_backends": "ATEN"}``
        inductor_options: Mapping[str, Any] | None = None,

        # Per-config override for the set of batch sizes to capture (None: the
        # runner's defaults; []: none)
        capture_batch_sizes: list[int] | None = None,
        # Method on the submodule to capture
        capture_forward_method: str = "forward_batched",
        # Whether this config's captured batch sizes also cap the engine's max
        # (eager) batch size for the walk. Default True keeps the conservative
        # behavior: never batch beyond a captured graph size.
        caps_eager_batch_size: bool = True,
        # Maps a static-input key, as returned by the submodule's
        # ``preprocess``, to the dim that varies with the bucket. Overrides
        # the runner's size-matching guess (``CudaGraphRunner._seq_dim``),
        # which can pick the wrong dim when an unrelated axis happens to
        # match the bucket's token count.
        input_seq_dims: dict[str, int] | None = None,
    ):
        self.capture_graph_walk = capture_graph_walk
        self.replay_graph_walks = replay_graph_walks or [capture_graph_walk]
        self.additional_key_info = additional_key_info
        self.compile = compile
        self.compile_mode = check_compile_mode(compile_mode)
        self.inductor_options = check_inductor_options(inductor_options)
        self.capture_batch_sizes = capture_batch_sizes
        self.capture_forward_method = capture_forward_method
        self.caps_eager_batch_size = caps_eager_batch_size
        # How many plan tokens one input token turns into (a step that commits
        # KV under several labels combined into one plan, e.g. classifier-free
        # guidance packing cond + uncond, has 2). Buckets are keyed by plan
        # tokens; the engine asks for a bucket in input tokens and the runner
        # scales by this. Subclasses that support it set it.
        self.total_tokens_multiplier = 1
        self.input_seq_dims = input_seq_dims

    @abstractmethod
    def get_config_type(self) -> AcceleratorGraphConfigType:
        pass

    @abstractmethod
    def get_total_tokens(self, bs: int) -> list[int]:
        pass

    @abstractmethod
    def get_node_inputs(self, bs: int, num_tokens: int) -> list[NodeInputs]:
        pass


class BatchedAcceleratorGraphConfig(AcceleratorGraphConfig):
    def __init__(
        self,
        capture_graph_walk: str,  # "decode"
        single_request_inputs: NodeInputs,
        replay_graph_walks: list[str] | None = None,
        additional_key_info: Any | None = None,
        compile: bool = True,
        capture_batch_sizes: list[int] | None = None,
        capture_forward_method: str = "forward_batched",
        caps_eager_batch_size: bool = True,
        total_tokens_multiplier: int = 1,
        compile_mode: str | None = None,
        input_seq_dims: dict[str, int] | None = None,
        inductor_options: Mapping[str, Any] | None = None,
    ):
        super().__init__(
            capture_graph_walk=capture_graph_walk,
            replay_graph_walks=replay_graph_walks,
            additional_key_info=additional_key_info,
            compile=compile,
            compile_mode=compile_mode,
            capture_batch_sizes=capture_batch_sizes,
            capture_forward_method=capture_forward_method,
            caps_eager_batch_size=caps_eager_batch_size,
            input_seq_dims=input_seq_dims,
            inductor_options=inductor_options,
        )
        self.single_request_inputs = single_request_inputs
        # ``single_request_inputs.input_seq_len`` is also read per-label by the
        # submodule's own ``declare_step`` (e.g. replicated across cond/uncond
        # labels for a combined guidance step), so it must stay a per-label
        # span there. When one request's captured step actually commits KV
        # across more than one label combined into a single plan (batched
        # classifier-free guidance packing cond+uncond into one sequence),
        # the static buffer this bucket allocates has to hold all of them —
        # this multiplier scales the buffer size independently of the
        # per-label span. Default 1 preserves every existing caller.
        self.total_tokens_multiplier = total_tokens_multiplier

    def get_config_type(self) -> AcceleratorGraphConfigType:
        return AcceleratorGraphConfigType.BASIC_BATCHED

    def get_total_tokens(self, bs: int) -> list[int]:
        return [self.single_request_inputs.input_seq_len * bs * self.total_tokens_multiplier]

    def get_node_inputs(self, bs: int, num_tokens: int):
        del num_tokens
        return [
            self.single_request_inputs.clone() for _  in range(bs)
        ]


def geometric_batch_sizes(max_batch_size: int) -> list[int]:
    """Powers of two below ``max_batch_size``, then ``max_batch_size`` itself.

    Startup grows with ``log B`` rather than ``B``; a batch between two sizes
    pads up to the next (or splits into these sizes), and a full batch fits one.
    """
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be at least 1, got {max_batch_size}")
    return [1 << i for i in range((max_batch_size - 1).bit_length())] + [max_batch_size]


def distribute_tokens(total_tokens: int, bs: int) -> list[int]:
    """Split ``total_tokens`` across ``bs`` requests, remainder on the first.
    """
    seq_lens = [total_tokens // bs] * bs
    seq_lens[0] += total_tokens % bs
    return seq_lens


def decode_rows_then_prompt(total_tokens: int, bs: int) -> list[int]:
    """``bs - 1`` one-token rows and a prompt row of the rest: a mixed step's
    layout, for kernels that split rows by span. `distribute_tokens` when
    there are fewer tokens than rows."""
    if total_tokens < bs:
        return distribute_tokens(total_tokens, bs)
    return [1] * (bs - 1) + [total_tokens - (bs - 1)]


class PackedAcceleratorGraphConfig(AcceleratorGraphConfig):
    def __init__(
        self,
        capture_graph_walk: str,
        # a ladder, or ``{min batch size: ladder}``: a batch size takes the
        # ladder of the largest key at or below it, and none if every key is above
        # (a plain ladder is kept as ``{1: ladder}``)
        capture_token_lengths: list[int] | Mapping[int, list[int]],
        # seq len -> NodeInputs
        make_node_input: Callable[[int], NodeInputs],
        replay_graph_walks: list[str] | None = None,
        additional_key_info: Any | None = None,
        compile: bool = True,
        capture_batch_sizes: list[int] | None = None,
        capture_forward_method: str = "forward_batched",
        caps_eager_batch_size: bool = True,
        # ``capture_token_lengths`` count input tokens; a step whose plan
        # carries every input token under several combined labels (batched
        # guidance: cond + uncond in one plan) multiplies them by this, so
        # the resources size their per-bucket buffers for the whole plan.
        total_tokens_multiplier: int = 1,
        compile_mode: str | None = None,
        input_seq_dims: dict[str, int] | None = None,
        inductor_options: Mapping[str, Any] | None = None,
        # (input tokens, bs) -> each capture row's span; `distribute_tokens`
        # by default. A walk whose kernels split rows by span (a mixed step's
        # one-token rows beside a prompt) captures a layout it will replay.
        token_layout: Callable[[int, int], list[int]] | None = None,
    ):
        super().__init__(
            capture_graph_walk=capture_graph_walk,
            replay_graph_walks=replay_graph_walks,
            additional_key_info=additional_key_info,
            compile=compile,
            compile_mode=compile_mode,
            capture_batch_sizes=capture_batch_sizes,
            capture_forward_method=capture_forward_method,
            caps_eager_batch_size=caps_eager_batch_size,
            input_seq_dims=input_seq_dims,
            inductor_options=inductor_options,
        )
        if total_tokens_multiplier < 1:
            raise ValueError("total_tokens_multiplier must be at least 1")
        self.make_node_input = make_node_input
        self.capture_token_lengths = ladders_by_batch_size(capture_token_lengths)
        self.total_tokens_multiplier = total_tokens_multiplier
        self.token_layout = token_layout or distribute_tokens

    def get_config_type(self) -> AcceleratorGraphConfigType:
        return AcceleratorGraphConfigType.FLASH_INFER_PACKED

    def get_total_tokens(self, bs: int) -> list[int]:
        ladder = max(((k, v) for k, v in self.capture_token_lengths.items() if k <= bs), default=(0, []))[1]
        # every real row carries a token, so a bucket with fewer tokens than
        # rows could never serve a step; capturing it would give rows of none
        return [n * self.total_tokens_multiplier for n in ladder if n >= bs]

    def get_node_inputs(self, bs: int, num_tokens: int):
        # ``num_tokens`` is the bucket's plan tokens; the rows get input tokens
        seq_lens = self.token_layout(num_tokens // self.total_tokens_multiplier, bs)
        return [
            self.make_node_input(n) for n in seq_lens
        ]


def ladders_by_batch_size(ladder: Any) -> dict[int, Any]:
    """A ``capture_token_lengths`` or ``prefill_token_buckets`` value as
    ``{min batch size: ladder}``: a plain ladder serves every batch size."""
    return dict(ladder) if isinstance(ladder, Mapping) else {1: ladder}


def check_token_ladder(where: str, ladder: Any) -> None:
    """Refuse a ``prefill_token_buckets`` value that is not a ladder (a
    non-empty list of distinct positive ints) or ``{min batch size: ladder}``
    whose top rungs rise with the batch size: a capture's static buffers are
    sized by its first, largest-batch bucket, so a smaller batch's ladder must
    not reach past it."""
    by_bs = ladders_by_batch_size(ladder)
    if not by_bs or not all(isinstance(k, int) and not isinstance(k, bool) and k > 0 for k in by_bs):
        raise ValueError(
            f"prefill_token_buckets for {where} maps a min batch size (a positive int) to a "
            f"ladder, got {ladder!r}"
        )
    tops = [max(capture_ladder(f"prefill_token_buckets for {where}", by_bs[k])) for k in sorted(by_bs)]
    if tops != sorted(tops):
        raise ValueError(
            f"prefill_token_buckets for {where}: a larger batch size's ladder must reach at least as "
            f"far as a smaller one's, got {ladder!r}"
        )


def trim_ladder(ladder: list[int], most: int | None, at_least: int = 0) -> list[int]:
    """``ladder`` up to its first rung that holds ``most`` and ``at_least``, all of it where ``most`` is None."""
    rungs = sorted(ladder)
    if most is None:
        return rungs
    bound = max(most, at_least)
    held = next((i for i, n in enumerate(rungs) if n >= bound), len(rungs) - 1)
    return rungs[:held + 1]


def apply_batch_ladders(
    node: str, configs: list[AcceleratorGraphConfig], max_requests: int | None,
    batch_sizes: Callable[[AcceleratorGraphConfig], list[int]],
) -> None:
    """End each capture's ``batch_sizes`` at the first that holds ``max_requests``, the most requests ``node`` can run
    at once: a step has a row per request, so none would replay at a larger size. None keeps them all."""
    for config in configs:
        sizes = batch_sizes(config)
        kept = trim_ladder(sizes, max_requests)
        if dropped := sorted(set(sizes) - set(kept)):
            config.capture_batch_sizes = kept
            logger.info(
                "%s/%s: drops batch sizes %s, past the first that holds the %d requests it runs at most",
                node, config.capture_graph_walk, dropped, max_requests,
            )


def apply_token_ladders(
    node: str, configs: list[AcceleratorGraphConfig], ladders: Mapping[str, Any],
    step_tokens: Callable[[str, int], int | None],
    batch_sizes: Callable[[AcceleratorGraphConfig], list[int]],
) -> None:
    """Take a serving config's ``prefill_token_buckets`` for ``node`` (capture
    walk -> ladder or ``{min batch size: ladder}``, which `EngineManager`
    checked) as the ``capture_token_lengths`` of the node's packed captures of
    that walk.

    Every ladder, the model's own included, runs to the first rung that holds
    the most tokens the scheduler gives a step its capture replays
    (``step_tokens`` of each replay walk and the capture's widest batch, of the
    ``batch_sizes`` the runner captures it at: its token budget, or a little
    past it beside decode rows; none where any walk's steps have no bound): a
    rung beyond would never replay. A larger batch size's ladder also runs at
    least as far as a smaller one's, which share its static buffers.

    A walk whose steps only replay another walk's capture is refused, naming
    that walk, as is one the node captures by batch size alone. A walk the
    node captures nothing for here, as a model that turns
    its captures off at runtime does, is logged and skipped: its steps run
    eagerly whatever the ladder.
    """
    packed = [c for c in configs if isinstance(c, PackedAcceleratorGraphConfig)]
    for walk, ladder in ladders.items():
        targets = [c for c in packed if c.capture_graph_walk == walk]
        if not targets:
            replayed_on = sorted({c.capture_graph_walk for c in packed if walk in c.replay_graph_walks})
            if replayed_on:
                raise ValueError(
                    f"prefill_token_buckets names walk {walk!r} of {node}, whose steps replay the "
                    f"captures of {replayed_on}; name that walk"
                )
            if any(walk == c.capture_graph_walk or walk in c.replay_graph_walks for c in configs):
                raise ValueError(
                    f"prefill_token_buckets names walk {walk!r} of {node}, whose capture captures by "
                    "batch size, not tokens"
                )
            logger.warning(
                "%s: no packed capture of walk %r at this deployment, so prefill_token_buckets "
                "for it does nothing", node, walk,
            )
            continue
        for config in targets:
            config.capture_token_lengths = ladders_by_batch_size(ladder)
    for config in packed:
        rows = max(batch_sizes(config), default=0)
        bounds = [step_tokens(w, rows) for w in config.replay_graph_walks]
        bound = None if None in bounds else max(bounds)
        trimmed, top, dropped = {}, 0, []
        for k, rungs in sorted(config.capture_token_lengths.items()):
            trimmed[k] = trim_ladder(rungs, bound, top)
            top = max(trimmed[k], default=top)
            dropped += sorted(set(rungs) - set(trimmed[k]))
        if dropped:
            logger.info(
                "%s/%s: drops token buckets %s, past the first that holds the %d tokens its steps "
                "run at most", node, config.capture_graph_walk, dropped, bound,
            )
        config.capture_token_lengths = trimmed


def _overrides(cls: type, hook: str) -> bool:
    """Whether a submodule class declares its own ``hook``, which the base leaves empty."""
    from mstar.model.submodule_base import NodeSubmodule

    return getattr(cls, hook) is not getattr(NodeSubmodule, hook)


def apply_region_ladders(
    node: str, configs: Mapping[str, "PiecewiseAcceleratorGraphConfig"],
    ladders: Mapping[str, list[int]], walk_ladders: Mapping[str, Any], submodule_cls: type,
) -> None:
    """Take a serving config's ``prefill_token_buckets`` for ``node`` that name
    no walk of it (`EngineManager` split them off) as the ``total_tokens`` of
    its piecewise packed regions, by label.

    A name that is neither a walk nor a region of the node is refused, as is a
    region the config also names as a walk, or one captured by batch size
    alone. A node whose ``submodule_cls`` declares regions (overrides
    `NodeSubmodule.get_piecewise_accelerator_graph_configs`) but returned none
    at this deployment logs and skips. The node's ``walk_ladders`` are refused
    here, naming its regions, where its class captures no walk at all (doesn't
    override `NodeSubmodule.get_accelerator_graph_configs`);
    `apply_token_ladders` takes them otherwise.
    """
    if walk_ladders and not _overrides(submodule_cls, "get_accelerator_graph_configs"):
        regions = f"; its piecewise regions are {sorted(configs)}" if configs else ""
        raise ValueError(
            f"prefill_token_buckets names walks {sorted(walk_ladders)} of {node}, which captures no "
            f"walk{regions}"
        )
    both = sorted(set(configs) & set(walk_ladders))
    if both:
        raise ValueError(
            f"prefill_token_buckets names {both} for {node}, each both a walk and a piecewise "
            "region of it"
        )
    for label, ladder in ladders.items():
        config = configs.get(label)
        if config is None and not configs and _overrides(submodule_cls, "get_piecewise_accelerator_graph_configs"):
            logger.warning(
                "%s: no piecewise region at this deployment, so prefill_token_buckets for %r "
                "does nothing", node, label,
            )
        elif config is None:
            raise ValueError(
                f"prefill_token_buckets names {label!r} for {node}, neither one of its walks nor "
                f"one of its piecewise regions {sorted(configs)}"
            )
        elif not isinstance(config, PiecewisePackedConfig):
            raise ValueError(
                f"prefill_token_buckets names piecewise region {label!r} of {node}, which "
                "captures by batch size, not tokens"
            )
        else:
            config.total_tokens = sorted(ladder)


class PiecewiseConfigType(Enum):
    BATCHED = "batched"
    PACKED = "packed"


@dataclass
class PiecewiseCaptureShape:
    """One piecewise capture bucket.

    Handed to the static-input factory and the step declaration so both
    generalize across config types.
    """
    bs: int
    seq_lens: list[int]  # per-request lengths (uniform for BATCHED, an
                         # arbitrary partition of total_tokens for PACKED)
    total_tokens: int    # sum(seq_lens); == bs * seq_len for BATCHED


@dataclass
class PiecewiseCallInputs:
    """Everything a captured region is handed, at capture and at replay alike.

    Both calls go through here so a region can't accidentally read something
    that only exists on one of the two paths.
    """
    # The runner-owned buffers the graph was captured against. READ from them;
    # reassigning an entry detaches the region from the address the graph holds.
    static_inputs: dict[str, torch.Tensor]
    # The region's own view of the batch: request ids and per-request info
    # padded to the capture bucket, plus the node's resources. At capture the
    # rows are the runner's padding ids.
    engine_inputs: ModelInputsFromEngine
    # ``config.forward_kwargs``, unchanged
    kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def resources(self) -> dict[str, Any]:
        return self.engine_inputs.resources


@dataclass(kw_only=True)
class PiecewiseAcceleratorGraphConfig(ABC):
    """One inner callable of a submodule's forward, captured on its own.

    Unlike ``CudaGraphConfig``, which describes a whole ``forward_batched``
    the engine drives, this describes a SUB-REGION the submodule invokes
    itself while the surrounding preamble stays eager.

    ``kw_only`` so subclasses can add required fields (e.g. ``seq_len``)
    without colliding with the defaulted ones here.
    """
    # The captured callable, taking one PiecewiseCallInputs and returning the
    # region's outputs by name (a bare tensor is accepted for a single output).
    capture_fn: Callable[[PiecewiseCallInputs], dict[str, torch.Tensor]]
    # shape -> the static input buffers the runner owns and copies real inputs
    # into before each replay
    make_static_inputs: Callable[[PiecewiseCaptureShape], dict[str, torch.Tensor]]
    # This region's own resource work, declared over the padded batch. Separate
    # from the submodule's `declare_step` because the region's shape is its
    # own: the runner admits, plans, and commits it per replay.
    # A region whose step plans several ragged layouts also takes an optional
    # keyword ``label_seq_lens`` (label -> spans), passed on a replay given
    # one; capture passes none, so the declaration falls back to ``seq_lens``
    # for every label then.
    declare_step: Callable[..., SubmoduleStep | None] | None = None
    # Take this region's slot before the outer `declare_step` runs, and report
    # it on the step context. The region still declares, plans and commits its
    # own work; the lease only tells the outer declaration which resources are
    # already spoken for, so it can leave them out.
    lease_before_step: bool = False
    # For a `lease_before_step` region: whether this batch may take a slot at
    # all, beyond fitting a captured bucket. For a limit the bucket key does
    # not express, such as how many attention segments a replay's plan holds.
    # A batch it rejects gets no lease, so its forward runs the region eagerly
    # (`ModelInputsFromEngine.piecewise_leases` is what tells it so).
    # None: every batch that fits a bucket, or with ``eager_fallback`` every batch.
    can_lease: Callable[[list[NodeInputs]], bool] | None = None
    # The region replays a whole step, or each part a forward cuts it into, as ONE
    # row, however many requests it carries (a vision tower packing every request's
    # images as segments of one ragged batch), so the runner leases, checks and
    # replays it at batch size 1, under the step's first request. Only for a packed
    # `lease_before_step` region captured at batch size 1 alone.
    one_row_per_step: bool = False
    # static kwargs threaded into capture_fn (e.g. cond_tokens, is_causal)
    forward_kwargs: dict[str, Any] = field(default_factory=dict)
    # None => defer to the runner's default batch-size buckets; [] captures nothing
    capture_batch_sizes: list[int] | None = None
    # A shape with no captured graph runs the region eagerly through ``run``, its
    # step declared, planned and committed over the real rows, rather than raising;
    # the caller then has one path for both. A `lease_before_step` region takes its
    # slot for such a shape too. Off: the caller checks ``can_run``.
    eager_fallback: bool = False
    # Whether to torch.compile capture_fn before capture. Default off; the
    # block loop already benefits from graph capture alone.
    compile: bool = False
    # torch.compile mode for the region; None takes the deployment's compile
    # level (mstar serve -O), a mode opts the config out of it
    compile_mode: str | None = None
    # Every shape is captured or the worker refuses to start: for a region with no
    # eager path, whose state lives only where its captures read and write it, a shape
    # left out (for memory, or failed) would fail its requests at serving time instead.
    required: bool = False

    def __post_init__(self):
        check_compile_mode(self.compile_mode)
        if self.one_row_per_step and (
            self.get_config_type() is not PiecewiseConfigType.PACKED
            or not self.lease_before_step
            or list(self.capture_batch_sizes or ()) != [1]
        ):
            raise ValueError(
                "one_row_per_step needs a packed lease_before_step region "
                "with capture_batch_sizes=[1]"
            )

    def region_step(
        self, request_ids: list[str], seq_lens: list[int],
        label_seq_lens: dict[str, list[int]] | None = None,
    ) -> SubmoduleStep | None:
        """This region's step over the padded batch (``declare_step``); None
        for a region that declares none."""
        if self.declare_step is None:
            return None
        if label_seq_lens is None:
            return self.declare_step(request_ids, seq_lens)
        return self.declare_step(request_ids, seq_lens, label_seq_lens=label_seq_lens)

    @abstractmethod
    def get_config_type(self) -> PiecewiseConfigType:
        ...

    @abstractmethod
    def get_capture_shapes(self, batch_sizes: list[int]) -> list[PiecewiseCaptureShape]:
        """The (bs, seq_lens, total_tokens) buckets to capture.

        ``batch_sizes`` is the resolved list the runner iterates
        (``capture_batch_sizes`` or the runner default).
        """
        ...

    @abstractmethod
    def replay_seq_lens(
        self, shape: PiecewiseCaptureShape, seq_lens: list[int] | None, real_bs: int,
    ) -> list[int]:
        """Per-request lengths to declare at replay, padded to ``shape.bs``."""
        ...

    def largest_eager_shape(self) -> PiecewiseCaptureShape | None:
        """The largest shape the region runs with no graph, None where it declares none. Boot runs it once, to
        leave memory for it."""
        return None


@dataclass(kw_only=True)
class PiecewiseBatchedConfig(PiecewiseAcceleratorGraphConfig):
    """Equal-length batched capture: static input ``[bs, seq_len, D]``."""
    seq_len: int  # tokens per request

    def get_config_type(self) -> PiecewiseConfigType:
        return PiecewiseConfigType.BATCHED

    def get_capture_shapes(self, batch_sizes: list[int]) -> list[PiecewiseCaptureShape]:
        return [
            PiecewiseCaptureShape(
                bs=bs,
                seq_lens=[self.seq_len] * bs,
                total_tokens=self.seq_len * bs,
            )
            for bs in batch_sizes
        ]

    def replay_seq_lens(
        self, shape: PiecewiseCaptureShape, seq_lens: list[int] | None, real_bs: int,
    ) -> list[int]:
        # every row is capture-length, padding included: the captured shape is
        # the batch axis, so the padding rows carry real spans
        del seq_lens, real_bs
        return list(shape.seq_lens)


@dataclass(kw_only=True)
class PiecewisePackedConfig(PiecewiseAcceleratorGraphConfig):
    """Packed variable-length capture: static input ``[total_tokens, D]``.

    One graph per (bs, token bucket). Each bucket is partitioned across ``bs``
    requests for the capture-time plan; real per-request lengths arrive at
    replay.
    """
    # The token-count buckets to capture. Before capture the engine replaces
    # it, on this same config object, with the serving config's
    # ``prefill_token_buckets`` for the region's label where one is named
    # (`apply_region_ladders`), so a submodule that keeps the config it
    # returned may read back the ladder its region was captured on.
    total_tokens: list[int]
    # The attention resource of a region whose rows each attend within
    # themselves. Set with `declare_step` left None, the region declares one
    # non-causal "main" segment per row on it; a `one_row_per_step` region's
    # lengths are all segments of its one row.
    attn_key: str | None = None
    # The same for a node on the state contract: the declared array, whose reads the region runs.
    array: str | None = None
    # The most tokens an ``eager_fallback`` region runs with no graph
    # (`largest_eager_shape`).
    max_eager_tokens: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.attn_key is not None and self.declare_step is not None:
            raise ValueError("attn_key declares the region's step; leave declare_step None")
        if self.array is not None and (self.attn_key is not None or self.declare_step is not None):
            raise ValueError("array declares the region's step; leave attn_key and declare_step None")

    def region_step(
        self, request_ids: list[str], seq_lens: list[int],
        label_seq_lens: dict[str, list[int]] | None = None,
    ) -> SubmoduleStep | None:
        if self.attn_key is None and self.array is None:
            return super().region_step(request_ids, seq_lens, label_seq_lens)
        if self.one_row_per_step:
            (rid,) = request_ids
            request_ids = [rid] * len(seq_lens)
        segments = [
            Segment(request_id=rid, label="main", span=n)
            for rid, n in zip(request_ids, seq_lens, strict=True)
        ]
        if self.array is not None:
            return SubmoduleStep(segments=segments, state={self.array: ArrayStep()})
        return SubmoduleStep(segments=segments, steps={self.attn_key: AttentionStep(causal=False)})

    def get_config_type(self) -> PiecewiseConfigType:
        return PiecewiseConfigType.PACKED

    def get_capture_shapes(self, batch_sizes: list[int]) -> list[PiecewiseCaptureShape]:
        return [
            PiecewiseCaptureShape(
                bs=bs,
                seq_lens=distribute_tokens(total, bs),
                total_tokens=total,
            )
            for bs in batch_sizes
            for total in self.total_tokens
        ]

    def replay_seq_lens(
        self, shape: PiecewiseCaptureShape, seq_lens: list[int] | None, real_bs: int,
    ) -> list[int]:
        if seq_lens is None:
            raise ValueError("packed piecewise replay requires seq_lens")
        # zero-length padding rows keep the planned qo_indptr summing to the
        # real token count, so attention skips the padded tail
        return list(seq_lens) + [0] * (shape.bs - real_bs)

    def largest_eager_shape(self) -> PiecewiseCaptureShape | None:
        n = self.max_eager_tokens
        return None if n is None else PiecewiseCaptureShape(bs=1, seq_lens=[n], total_tokens=n)
