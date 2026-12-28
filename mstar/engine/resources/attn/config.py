"""What a model declares about attention: its backend, its spec, its step.

Kept free of the managers and their kernels so a submodule can declare a step
without pulling FlashInfer in behind it.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal

import torch

from mstar.engine.resources.kv.config import KVConfig, KVLayout, PagedKVConfig
from mstar.engine.resources.spec import CombinedSplit, NodeResourceSpec, parse_yaml_dtype
from mstar.engine.resources.step import ResourceStep

if TYPE_CHECKING:
    from mstar.engine.resources.base import Resource
    from mstar.engine.resources.kv.format import KVFormatName
    from mstar.engine.resources.sequence_shard import SeqShardSpec

logger = logging.getLogger(__name__)


class VerifyBackend(Enum):
    """The kernel a verify step (``AttentionStep.verify``) runs on (`AttentionConfig.verify_backend`)."""
    # FA3 for causal reads and blocks hiding keys where it can run them (on an H200, 1.1 to 9 times as fast per
    # layer as FlashInfer's default prefill kernel at spans 2 to 8), vLLM's draft launch for fixed blocks hiding none
    # (`FlashInferManager._launches_blocks`), FlashInfer's paged kernels elsewhere
    AUTO = "auto"
    # FlashAttention-3's paged kernel (`FA3PagedWrapper`): Hopper and the ``flash_attn_3`` wheel, refused at load
    # where it can't run
    FA3 = "fa3"
    # FlashInfer's paged kernels
    FLASHINFER = "flashinfer"

    @classmethod
    def parse(cls, value: "str | VerifyBackend") -> "VerifyBackend":
        try:
            return cls(value)
        except ValueError:
            raise ValueError(f"verify_backend must be auto, fa3 or flashinfer, not {value!r}") from None


# The widest verify span (k + 1) FA3's paged kernel runs, and the most query rows a span packs per KV
# head (span x GQA group) it runs: over 128-token pages its causal kernel reads past a row's length
# beyond that. `test_fa3_paged_spans.py` checks every span and group they allow, on Hopper.
FA3_VERIFY_MAX_SPAN = 8
FA3_VERIFY_MAX_ROWS = 128


class AttnBackend(Enum):
    # the platform's default, decided when the resource is built
    AUTO = "auto"
    FLASHINFER = "flashinfer"
    DENSE = "dense"
    FLEX = "flex"
    XPU_PAGED = "xpu_paged"
    # Multi-head Latent Attention over a ``KVLayout.MLA`` cache (FlashInfer's
    # ``BatchMLAPagedAttentionWrapper``); queries are the absorbed latent form
    FLASHINFER_MLA = "flashinfer_mla"
    # ROCm: AITER's Triton unified attention over the paged cache
    AITER = "aiter"
    # paged attention with a per-query distance bias and per-query sinks on vLLM's kernels for Inkling 2
    # (`rel_bias.RelBiasAttentionManager`), which AUTO picks for an attention that declares either
    REL_BIAS = "rel_bias"
    # ROCm: Multi-head Latent Attention over a ``KVLayout.MLA`` cache on AITER's Triton MLA
    # kernels; the same absorbed queries as FLASHINFER_MLA
    AITER_MLA = "aiter_mla"


# The narrowest rope part AITER's Triton MLA kernels accept; a NoPE model keeps a zero slot
# this wide when targeting AITER_MLA (+3.1% KV row width at rank 512).
AITER_MLA_MIN_ROPE_DIM = 16


def mla_backend(device: torch.device | None = None) -> AttnBackend:
    """The MLA backend ``AUTO`` resolves to over a ``KVLayout.MLA`` cache on ``device``
    (``None``: for a spec answering before any resource is built, which the conductor and
    data worker do too, so it reads the stack torch was built for rather than counting
    devices). CPU resources keep ``FLASHINFER_MLA`` so tests run its torch fallback even
    on a ROCm host."""
    from mstar.platforms import built_for_platform, current_platform

    rocm = (
        built_for_platform().is_rocm()
        if device is None
        else device.type == "cuda" and current_platform.is_rocm()
    )
    return AttnBackend.AITER_MLA if rocm else AttnBackend.FLASHINFER_MLA


def mla_rope_slot(rope_dim: int, device: torch.device | None = None) -> int:
    """The width of the rope slot an MLA cache row keeps for a model with ``rope_dim``
    decoupled dims, resolved for ``device`` via :func:`mla_backend` (``None`` reads the
    stack torch was built for, avoiding early device discovery on the conductor).

    ``AttnBackend.AITER_MLA`` requires a rope part of at least ``AITER_MLA_MIN_ROPE_DIM``
    (16) columns, so a NoPE model (``rope_dim == 0``) keeps a 16-wide zero slot; a zero
    slot against a zero query part leaves the attention scores unchanged.
    """
    if rope_dim == 0 and mla_backend(device) is AttnBackend.AITER_MLA:
        return AITER_MLA_MIN_ROPE_DIM
    return rope_dim


@dataclass
class AttentionConfig:
    kv_cache: str # name of the KV cache
    backend: AttnBackend = AttnBackend.AUTO
    flashinfer_backend: str = "auto"
    # softmax scale; None means the kernel default (head_dim ** -0.5). MLA must
    # pass the *original* qk head dim's scale, not the latent width's. FlashInfer
    # and MLA read it; the others refuse it at build
    sm_scale: float | None = None
    # FlashInfer only: combined walks whose captured steps run their leading
    # one-token rows on a decode half and their prompt rows on a prefill
    # wrapper sized to them (`FlashInferMixedWrapper`); the engine orders
    # every step of those walks decode first. AITER runs such a step in one
    # launch and ignores them.
    splits: tuple[CombinedSplit, ...] = ()
    # FlashInfer only: run one-token decode rows on the tensor-core kernel.
    # False picks the CUDA-core decode kernel, which can win for MHA and
    # narrow GQA, where the tensor-core kernel pads few query heads per KV
    # head out to a tile.
    decode_tensor_cores: bool = True
    # FlashInfer only: run captured one-token decode rows on trtllm-gen's fmha
    # kernel where one exists for this GPU and geometry (`FmhaDecodeWrapper`),
    # which also drops the paged kernel's per-step plan. Eager steps and prompt
    # rows stay on the paged kernels.
    decode_fmha: bool = False
    # Each query attends to the last ``sliding_window`` positions, its own included, and the
    # pool keeps about that window of K/V per request for this attention's layers and frees
    # the rest (`derive_kv_groups`).
    sliding_window: int | None = None
    # The KV layers a ``sliding_window`` attention runs, which a window shorter than the pool's
    # ``max_seq_len`` needs; the pool's other layers keep every token.
    layers: tuple[int, ...] | None = None
    # dtype the kernel is planned in; None takes the KV cache's, then the nodes'
    dtype: torch.dtype | None = None
    # A non-causal step's queries don't see the last ``hide_last`` keys each row appends (the
    # state contract's `DraftBlock`). FlashInfer cuts them off its host plan; the other backends
    # refuse it at build.
    hide_last: int = 0
    # The most queries a row of a verify step holds: its pool's `Array.verify_span`, which the
    # state contract's binding copies here. 1: the attention runs no verify step.
    verify_span: int = 1
    # Its steps aren't causal: every query of a row sees the same keys, the ones its row holds
    # once the step's are on it (the state contract's `Bidirectional`, or `DraftBlock` with its
    # window counted back from the row's end), as a drafter's block reads them. A fixed block
    # can run on vLLM's draft launch. The state contract sets it only where it changes the plan: a
    # window, or a verify block.
    block_queries: bool = False
    # FlashInfer only: the kernel its verify steps (``AttentionStep.verify``) run on.
    verify_backend: VerifyBackend = VerifyBackend.AUTO
    # The distances of the bias each call passes, sheared as tml-fa4 reads it (``bias_logits``); the
    # key at distance d gains its column after the scale (`Attend.position_bias`). None passes none.
    position_bias: int | None = None
    # Each call passes one more logit per query and head, which joins the softmax and weighs no value.
    sinks: bool = False
    # Each call passes, with its sinks, a gate logit per query and channel: the output is
    # ``out * sigmoid(gate)`` before its one rounding (`Attend.gate`).
    output_gate: bool = False

    def __post_init__(self) -> None:
        if self.output_gate and not self.sinks:
            raise ValueError("output_gate applies with sinks, in one epilogue; declare both")
        if self.position_bias is not None and not (type(self.position_bias) is int and self.position_bias > 0):
            raise ValueError("position_bias must be None or the distances, a positive integer")
        if self.sliding_window is not None and (
            type(self.sliding_window) is not int or self.sliding_window <= 0
        ):
            raise ValueError("sliding_window must be a positive integer or None")
        if type(self.hide_last) is not int or self.hide_last < 0:
            raise ValueError(f"hide_last must be an int >= 0, got {self.hide_last!r}")
        if self.hide_last and self.sliding_window is not None and self.sliding_window <= self.hide_last:
            raise ValueError(
                f"sliding_window ({self.sliding_window}) must be greater than hide_last ({self.hide_last})"
            )
        if self.layers is not None:
            self.layers = tuple(self.layers)
            if self.sliding_window is None:
                raise ValueError("layers names the layers a sliding_window keeps; it needs one")
            if not self.layers or len(set(self.layers)) != len(self.layers):
                raise ValueError(f"layers must be distinct layers, at least one; got {self.layers}")
        if type(self.verify_span) is not int or self.verify_span < 1:
            raise ValueError(f"verify_span must be a positive int, got {self.verify_span!r}")
        self.verify_backend = VerifyBackend.parse(self.verify_backend)
        self.check_verify_backend()

    @property
    def runs_rel_bias(self) -> bool:
        """Whether it runs `AttnBackend.REL_BIAS`: named, or AUTO for an attention that declares a bias or sinks, on
        any device."""
        return self.backend is AttnBackend.REL_BIAS or (
            self.backend is AttnBackend.AUTO and (self.position_bias is not None or self.sinks)
        )

    def check_verify_backend(self) -> None:
        """FA3 named for verify spans past the widest it is checked at is refused before anything builds."""
        if self.verify_backend is VerifyBackend.FA3 and self.verify_span > FA3_VERIFY_MAX_SPAN:
            raise ValueError(
                f"verify_backend fa3 runs verify spans up to {FA3_VERIFY_MAX_SPAN}, and KV {self.kv_cache!r} "
                f"verifies spans of {self.verify_span}: name auto or flashinfer"
            )


# how a split step's tokens reach an attention (`sequence_shard`); "kv_gather" is what one over
# layers every SP rank stores whole takes wherever its node splits, never a deployment's choice
SpExchange = Literal["none", "ulysses", "all_gather", "ring", "kv_gather"]
# the values a sequence shard's ``exchange`` takes besides ``auto``
SP_EXCHANGES: tuple[SpExchange, ...] = ("none", "ulysses", "all_gather", "ring")


@dataclass
class AttentionSpec(NodeResourceSpec):
    config: AttentionConfig
    # the sequence shard over its nodes, if any (`derive`)
    shard_key: str | None = field(default=None, init=False, repr=False)

    def depends_on(self) -> set[str]:
        # the wrappers are planned against the cache's geometry, and it has to
        # be the same KVConfig the KV resource holds
        keys = {self.config.kv_cache}
        if self.shard_key is not None:
            keys.add(self.shard_key)
        return keys

    def derive(self, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
        from mstar.engine.resources.sequence_shard import take_shard_edge

        return take_shard_edge(self, specs)

    @property
    def runs_rel_bias(self) -> bool:
        """Whether its builder runs the rel_bias backend, as its config names it after a deployment's overrides: the
        one decision `AttentionManager.build` and its pool's layout (`derive_kv_groups`) both read."""
        return self.config.runs_rel_bias

    def resolve_exchange(self, specs: Mapping[str, NodeResourceSpec]) -> SpExchange:
        """Its node's sequence shard's ``exchange`` over its pool's storage; over KV every rank
        stores whole (``stores_whole``), ``kv_gather`` wherever the node splits."""
        from mstar.engine.resources.sequence_shard import shard_exchange

        exchange = shard_exchange(self, specs)
        if exchange != "none" and self.stores_whole(specs[self.config.kv_cache]):
            return "kv_gather"
        return exchange

    def splits_eagerly(self, specs: Mapping[str, NodeResourceSpec]) -> bool:
        # the ring's partner plans and kv_gather's own-query plans differ by rank
        return self.resolve_exchange(specs) in ("ring", "kv_gather")

    def stores_whole(self, kv: NodeResourceSpec) -> bool:
        """Whether every rank holds this attention's KV whole: its window layers of a pool placed
        by position, which keeps them whole on every partner so a decode step reads them with no
        collective (`PagedKVConfig.placed_groups`). From raw fields."""
        window = getattr(self.config, "sliding_window", None)
        return kv.storage == "by_position" and window is not None and window < kv.config.max_seq_len

    def split_step_refusals(
        self, node: str, shard: "SeqShardSpec", tp: int, sp: int, specs: Mapping[str, NodeResourceSpec],
    ) -> list[str]:
        if self.config.hide_last:
            # FlashInferManager sets no supports_split_steps for it, which the engine refuses at build
            return [
                f"attention {self.resource_key!r} hides each row's last {self.config.hide_last} keys on its host "
                f"plan, which a split step's per-rank plans don't follow, so node {node!r} can't split its steps"
            ]
        # kv_gather plans each rank's contiguous pieces of a row (`SeqRange.row_pieces`), which a
        # ring's striped step doesn't give it; an axis-1 split the pool stored by position refuses
        if shard.stripe_pool is None or self.resolve_exchange(specs) != "kv_gather":
            return []
        return [
            f"attention {self.resource_key!r} gathers a split step's keys into KV {self.config.kv_cache!r}, which "
            f"every rank stores whole (kv_gather), planning each rank's contiguous pieces of a row, and node "
            f"{node!r}'s sequence shard stripes its steps by KV {shard.stripe_pool!r}'s stored positions (its "
            "exchange ring): split it by all_gather"
        ]

    def combined_splits(self) -> tuple[CombinedSplit, ...]:
        return self.config.splits

    @property
    def resource_class(self) -> "type[Resource]":
        from mstar.engine.resources.attn.base import AttentionManager

        return AttentionManager

    def apply_yaml_overrides(
        self,
        backend: str | AttnBackend | None = None,
        flashinfer_backend: str | None = None,
        decode_tensor_cores: bool | None = None,
        decode_fmha: bool | None = None,
        dtype: str | torch.dtype | None = None,
        verify_backend: str | VerifyBackend | None = None,
    ):
        """Which kernel to run is the deployment's call as much as the
        model's — an image that cannot build FA3 pins FA2 here.

        Cache geometry is not repeated here: it belongs to the KV resource
        this spec depends on, and is tuned under that resource's own block.
        """
        if backend is not None:
            self.config.backend = AttnBackend(backend)
        if flashinfer_backend is not None:
            self.config.flashinfer_backend = flashinfer_backend
        if decode_tensor_cores is not None:
            self.config.decode_tensor_cores = _yaml_bool("decode_tensor_cores", decode_tensor_cores)
        if decode_fmha is not None:
            self.config.decode_fmha = _yaml_bool("decode_fmha", decode_fmha)
        if dtype is not None:
            self.config.dtype = parse_yaml_dtype(dtype)
        if verify_backend is not None:
            self.config.verify_backend = VerifyBackend.parse(verify_backend)
            self.config.check_verify_backend()


# the backends that read the pages of a pool group that keeps a window (`PagedKVConfig.keep_window`)
WINDOW_POOL_BACKENDS = (AttnBackend.AUTO, AttnBackend.FLASHINFER, AttnBackend.REL_BIAS)
# The keys vLLM's decode and verify kernel for the rel_bias backend (`rel_bias_vllm.rel_decode_attention`) loads
# from one page at a time: its 128-key block, or a whole shorter page
REL_BIAS_KEY_BLOCK = 128


def _draft_reader(reader: "AttentionSpec | CrossAttentionSpec", head_dim: int) -> bool:
    """A verify block whose fixed captures can use vLLM and whose other reads can use strided FA2 pages."""
    if type(reader) is not AttentionSpec or reader.runs_rel_bias:
        return False
    config = reader.config
    return (
        config.block_queries and config.verify_span > 1 and not config.hide_last
        and config.backend in (AttnBackend.AUTO, AttnBackend.FLASHINFER)
        and config.verify_backend is VerifyBackend.AUTO and config.flashinfer_backend in ("auto", "fa2")
        and not config.decode_fmha and config.sm_scale in (None, head_dim ** -0.5)
    )


def derive_kv_groups(name: str, cfg: KVConfig, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
    """Pool ``name``'s layout and groups (`PagedKVConfig.keep_window`), from the attentions over
    it, and what about them no pool can serve, before anything builds or sizes from it. A pool
    the rel_bias backend reads lays out each slot and head's key and value side by side
    (`KVLayout.INTERLEAVED`), in pages its decode kernel loads whole (`REL_BIAS_KEY_BLOCK`).
    The attentions whose ``sliding_window`` is shorter than its ``max_seq_len`` (a longer one
    keeps every token) cut its groups; a pool with a problem keeps every token. A pool that
    keeps a window beside a host tier doesn't prefix cache, so its ``prefix_cache`` goes off.
    Run by `KVSpec.derive`."""
    readers = {key: spec for key, spec in specs.items()
               if isinstance(spec, (AttentionSpec, CrossAttentionSpec)) and spec.config.kv_cache == name}
    problems: list[str] = []
    rel_bias = sorted(key for key, reader in readers.items()
                      if isinstance(reader, AttentionSpec) and reader.runs_rel_bias)
    if rel_bias and isinstance(cfg, PagedKVConfig) and cfg.layout is KVLayout.NHD:
        cfg.layout = KVLayout.INTERLEAVED
    paged = isinstance(cfg, PagedKVConfig) and cfg.layout in (KVLayout.NHD, KVLayout.INTERLEAVED)
    window_of: dict[int, int] = {}  # layer -> its window
    reads_full = False
    for key, reader in readers.items():
        window = getattr(reader.config, "sliding_window", None)
        if window is not None and not paged:
            problems.append(f"attention {key!r} declares a sliding_window, which only a paged pool of keys and "
                            "values keeps")
        elif isinstance(reader, AttentionSpec) and (window is None or window >= cfg.max_seq_len):
            reads_full = True
        elif window is not None and reader.config.layers is None:
            problems.append(
                f"attention {key!r} declares a sliding_window without the layers it runs (AttentionConfig.layers)"
            )
        elif window is not None:
            for layer in reader.config.layers:
                if not 0 <= layer < cfg.num_layers:
                    problems.append(f"attention {key!r} declares layer {layer}, past the pool's {cfg.num_layers}")
                elif layer in window_of:
                    problems.append(f"layer {layer} is declared by two attentions")
                else:
                    window_of[layer] = window
    if window_of:
        windows = sorted(set(window_of.values()))
        if len(windows) > 1:
            # a derived page is whole for one window's layers and the rest
            problems.append(f"keeps one window, not the {windows} its attentions declare")
        if not reads_full and len(window_of) < cfg.num_layers:
            problems.append("keeps every token of the layers outside its window, which no attention reads")
        for key, reader in readers.items():
            if isinstance(reader, CrossAttentionSpec):
                problems.append(f"keeps a window, whose pages cross attention {key!r} doesn't read")
            elif reader.config.backend not in WINDOW_POOL_BACKENDS:
                problems.append(
                    f"keeps a window, whose pages only the flashinfer and rel_bias backends read, "
                    f"not attention {key!r}'s {reader.config.backend.value}"
                )
    if not paged:
        return problems
    window, layers = (windows[0], tuple(sorted(window_of))) if window_of and not problems else (None, ())
    verify_span = max((getattr(reader.config, "verify_span", 1) for reader in readers.values()), default=1)
    try:
        cfg.keep_window(window, layers, verify_span=verify_span, key_block=REL_BIAS_KEY_BLOCK if rel_bias else None)
    except ValueError as e:
        problems.append(str(e))
        cfg.keep_window(None, ())
        return problems
    # Never re-page a pool to fit a block kernel. A windowed pool stays on one instance, and its FlashInfer
    # reads already use FA2 on SM10x, which accepts strided K and V for eager and variable-length steps.
    draft = (
        window is not None and cfg.head_dim == 128 and not cfg.context_parallel
        and all(_draft_reader(reader, cfg.head_dim) for reader in readers.values())
        and all(g.page_size % REL_BIAS_KEY_BLOCK == 0 or REL_BIAS_KEY_BLOCK % g.page_size == 0 for g in cfg.groups)
    )
    cfg.draft_span = verify_span if draft else 0
    apart = ", ".join(repr(key) for key in readers if key not in rel_bias)
    if apart and cfg.layout is KVLayout.INTERLEAVED and not draft:
        why = f"the rel_bias backend ({', '.join(map(repr, rel_bias))}) reads" if rel_bias else "its layout declares"
        problems.append(f"has pages that interleave keys and values, as {why}, and is read by {apart}, whose backends "
                        "read them apart")
        cfg.keep_window(None, ())
        return problems
    if window is not None and cfg.prefix_cache and cfg.cpu_offload_pages:
        # a copy from the host walks the first group's keys only, so a window's pages never come back
        why = "keeps a sliding window and a host tier (cpu_offload_pages), whose copies back skip the window's pages"
        if cfg.prefix_cache_given:
            problems.append(f"{why}; drop its prefix_cache: true or its cpu_offload_pages")
            return problems
        logger.info("KV %s %s: its prefix cache is off", name, why)
        cfg.prefix_cache = False
    return problems


@dataclass
class CrossAttentionConfig:
    """Cross-attention against a context written once and never extended.

    ``kv_cache`` names the KV resource holding the encoder context;
    ``query_kv_cache`` names the decoder's KV resource, whose plan defines
    this step's query packing. They may be the same resource when the
    context shares the decoder's head config — the context then lives in it
    under its own ``context_label``. They differ when it does not, which is
    the usual case (an encoder's head count rarely matches the decoder's).

    ``query_kv_cache=None`` covers the query side having no KV cache at all
    (nothing is cached across steps on it): the packing then comes off the
    cross-attention step's own segments, one qo entry per segment in
    declared order.
    """
    kv_cache: str  # name of the KV cache holding the context
    query_kv_cache: str | None = None  # KV cache driving the queries, if any
    context_label: str = "context"
    backend: AttnBackend = AttnBackend.AUTO
    flashinfer_backend: str = "auto"
    # FlashInfer only: a step whose rows each query one token runs the decode
    # kernel; this picks its tensor-core or CUDA-core variant (see
    # ``AttentionConfig``)
    decode_tensor_cores: bool = True
    # dtype the kernel is planned in; None takes the context cache's, then the nodes'
    dtype: torch.dtype | None = None


@dataclass
class CrossAttentionSpec(NodeResourceSpec):
    config: CrossAttentionConfig

    def depends_on(self) -> set[str]:
        # the context cache, whose head config need not match the decoder's
        keys = {self.config.kv_cache}
        if self.config.query_kv_cache is not None:
            keys.add(self.config.query_kv_cache)
        return keys

    def kv_formats(self, key: str, pool: PagedKVConfig) -> frozenset["KVFormatName"] | None:
        # the decoder's pool gives the queries' packing alone, unless it holds the context too
        return super().kv_formats(key, pool) if key == self.config.kv_cache else None

    @property
    def resource_class(self) -> "type[Resource]":
        from mstar.engine.resources.attn.cross import CrossAttentionManager

        return CrossAttentionManager

    def split_step_refusals(
        self, node: str, shard: "SeqShardSpec", tp: int, sp: int, specs: Mapping[str, NodeResourceSpec],
    ) -> list[str]:
        return [f"cross attention {self.resource_key!r} takes no split steps, so node {node!r} can't split them: run "
                "it on TP ranks alone"]

    def apply_yaml_overrides(
        self,
        backend: str | AttnBackend | None = None,
        flashinfer_backend: str | None = None,
        decode_tensor_cores: bool | None = None,
        dtype: str | torch.dtype | None = None,
    ):
        """Which kernel to run against the context cache; see ``AttentionSpec``."""
        if backend is not None:
            self.config.backend = AttnBackend(backend)
        if flashinfer_backend is not None:
            self.config.flashinfer_backend = flashinfer_backend
        if decode_tensor_cores is not None:
            self.config.decode_tensor_cores = _yaml_bool("decode_tensor_cores", decode_tensor_cores)
        if dtype is not None:
            self.config.dtype = parse_yaml_dtype(dtype)


def _yaml_bool(name: str, value) -> bool:
    # the string "false" would otherwise read as true
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


@dataclass(frozen=True)
class AttentionStep(ResourceStep):
    causal: bool = True
    # queries attend to the stream's stored context only, not to the tokens this step appends
    # (a draft block over the context the target has produced so far); the step's own
    # `segments` then carry the query counts, the cache's segments the appended counts.
    # Only the MLA backend reads it; the others refuse it (`refuse_context_only`).
    context_only: bool = False
    # The step's layout follows from its capture bucket alone, so every replay of a
    # bucket plans the layout the bucket was captured with (a DiT's denoise step,
    # where every row, padding rows included, spans its bucket's tokens). Lets a
    # ragged resource capture a kernel that bakes the layout into the graph; the
    # same holds for a draft block whose queries see the same keys (`block_queries`).
    fixed_layout: bool = False
    # A verify step (`ArrayStep.verify`): each row's block of at most the config's ``verify_span``
    # queries. Its mask is ``causal``'s; FlashInfer runs it on its ``verify_backend``, and the
    # others run it as any other step.
    verify: bool = False


def refuse_context_only(step: AttentionStep, manager: str) -> None:
    """For the attention resources that don't read ``context_only``: planned without it,
    the step's queries would attend to the tokens it appends as well."""
    if step.context_only:
        raise ValueError(
            f"{manager} does not read AttentionStep.context_only; only the "
            f"{AttnBackend.FLASHINFER_MLA.value!r} backend does"
        )


@dataclass
class BlockCausalAttentionSpec(AttentionSpec):
    """Self-attention over a paged KV cache in which a row's new tokens attend its
    cache block-causally: a token in block ``b`` (``block_size`` tokens a block, from
    the row's first cached token) attends every key of blocks ``0..b``, so what the
    cache holds never changes and a step runs only new tokens. A step's new tokens
    start on a block. Declared with ``AttentionStep(causal=False)``.

    Its own kind, not a flag on ``AttentionSpec``: one step plans several blocks per
    row, on FlashInfer's prefill kernel only. ``RaggedBlockCausalAttentionSpec`` is the
    same mask over one forward's tokens, with no cache.
    """

    block_size: int = 0

    def __post_init__(self):
        if self.block_size < 1:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.config.position_bias is not None or self.config.sinks:
            raise ValueError("block-causal attention runs on flashinfer, which takes no position_bias or sinks")
        if self.config.hide_last:
            raise ValueError("block-causal attention plans its blocks whole, so it takes no hide_last")

    @property
    def runs_rel_bias(self) -> bool:
        # its builder runs FlashInfer alone (`BlockCausalAttentionManager`), so its pool's pages are laid out for it
        return False

    def derive(self, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
        problems = super().derive(specs)
        # the backend a deployment's overrides leave it, which its builder runs on FlashInfer or not at all
        if self.config.backend not in (AttnBackend.AUTO, AttnBackend.FLASHINFER):
            problems = [*problems, f"block-causal attention runs on flashinfer, not {self.config.backend.value}"]
        return problems

    def split_step_refusals(
        self, node: str, shard: "SeqShardSpec", tp: int, sp: int, specs: Mapping[str, NodeResourceSpec],
    ) -> list[str]:
        # FlashInferBlockCausalManager sets no supports_split_steps, which the engine refuses at build; this says so
        # from the spec, at validation
        return [
            f"block-causal attention {self.resource_key!r} takes no split steps, since its builder sets no sequence "
            f"shard, so node {node!r} can't split them: run it on TP ranks alone"
        ]

    @property
    def resource_class(self) -> "type[Resource]":
        from mstar.engine.resources.attn.block_causal import BlockCausalAttentionManager

        return BlockCausalAttentionManager
