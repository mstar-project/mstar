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
from mstar.engine.resources.spec import CombinedSplit, NodeResourceSpec, ResourceReqConfig, parse_yaml_dtype
from mstar.engine.resources.step import ResourceStep

if TYPE_CHECKING:
    from mstar.engine.resources.base import Resource
    from mstar.engine.resources.sequence_shard import SeqShardSpec

logger = logging.getLogger(__name__)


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
    # With ``sliding_window``: a query also attends every token of its request's prompt, so a
    # query at position q sees {k <= q : k < prompt or k > q - sliding_window} (Unlimited-OCR's
    # R-SWA). The prompt is the request's KV layout's spans (`PromptSinkReqConfig`). The pool
    # keeps every token, and the backend runs the window and the part of the prompt behind it
    # as two passes merged on their log-sum-exp. FlashInfer only.
    prompt_sink: bool = False
    # dtype the kernel is planned in; None takes the KV cache's, then the nodes'
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        if self.sliding_window is not None and (
            type(self.sliding_window) is not int or self.sliding_window <= 0
        ):
            raise ValueError("sliding_window must be a positive integer or None")
        if self.prompt_sink and self.sliding_window is None:
            raise ValueError("prompt_sink keeps a prompt beside a sliding_window; it needs one")
        if self.prompt_sink and self.layers is not None:
            raise ValueError("a prompt_sink attention runs every layer of its pool, which keeps every token")
        if self.layers is not None:
            self.layers = tuple(self.layers)
            if self.sliding_window is None:
                raise ValueError("layers names the layers a sliding_window keeps; it needs one")
            if not self.layers or len(set(self.layers)) != len(self.layers):
                raise ValueError(f"layers must be distinct layers, at least one; got {self.layers}")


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
        # a prompt sink's prompt pages are the placed group's (`AttentionConfig.prompt_sink`)
        return (kv.storage == "by_position" and window is not None and window < kv.config.max_seq_len
                and not getattr(self.config, "prompt_sink", False))

    def split_step_refusals(
        self, node: str, shard: "SeqShardSpec", tp: int, sp: int, specs: Mapping[str, NodeResourceSpec],
    ) -> list[str]:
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

    def request_config(self, model_kwargs: dict | None) -> "PromptSinkReqConfig | None":
        """A prompt-sink attention's request: its prompt's length on each label of its KV
        cache, the sum of the spans `process_prompt` laid out there (``kv_layout``, in the
        wire's row form, a span's length first). A request without a layout for the cache
        is a 400, since its queries would not know where the prompt ends."""
        if not self.config.prompt_sink:
            return None
        layouts = ((model_kwargs or {}).get("kv_layout") or {}).get(self.config.kv_cache)
        if not layouts:
            raise ValueError(
                f"attention {self.resource_key!r} keeps each request's prompt beside its window, "
                f"and this request lays out nothing of KV {self.config.kv_cache!r}"
            )
        # a retained stream releases its oldest pages and compacts the rest, and the prompt
        # pass reads a row's leading pages as its prompt
        retained = sorted(label for label, row in layouts.items() if len(row) > 3 and row[3] is not None)
        if retained:
            raise ValueError(
                f"attention {self.resource_key!r} keeps each request's prompt, and this request's "
                f"labels {retained} of KV {self.config.kv_cache!r} declare a retention"
            )
        # a stream's scratch is written by steps of several queries past the prompt (a
        # denoised window, a verified draft), which the prompt pass can't mask: refused at
        # admission rather than at the step's plan
        scratch = sorted(label for label, row in layouts.items() if (len(row) > 2 and row[2]) or any(
            len(span) > 3 and span[3] for span in row[0]
        ))
        if scratch:
            raise ValueError(
                f"attention {self.resource_key!r} keeps each request's prompt and runs one query a row "
                f"past it, and this request's labels {scratch} of KV {self.config.kv_cache!r} declare "
                "a scratch write"
            )
        return PromptSinkReqConfig(prompt_lens={
            label: sum(int(span[0]) for span in row[0]) for label, row in layouts.items()
        })

    def apply_yaml_overrides(
        self,
        backend: str | AttnBackend | None = None,
        flashinfer_backend: str | None = None,
        decode_tensor_cores: bool | None = None,
        decode_fmha: bool | None = None,
        dtype: str | torch.dtype | None = None,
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


@dataclass
class PromptSinkReqConfig(ResourceReqConfig):
    """A request on a prompt-sink attention (`AttentionConfig.prompt_sink`): label -> its
    prompt's tokens, which every later query attends beside its window."""

    prompt_lens: dict[str, int]

    def validate(self, spec: "NodeResourceSpec | None" = None) -> None:
        if any(type(n) is not int or n < 0 for n in self.prompt_lens.values()):
            raise ValueError(f"prompt lengths must be ints >= 0, got {self.prompt_lens}")


def derive_kv_groups(name: str, cfg: KVConfig, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
    """Pool ``name``'s groups (`PagedKVConfig.keep_window`), from the attentions over it whose
    ``sliding_window`` is shorter than its ``max_seq_len`` (a longer one keeps every token),
    and what about them no pool can serve, before anything builds or sizes from it; a pool
    with a problem keeps every token. A pool that keeps a window doesn't prefix cache yet, so
    its ``prefix_cache`` goes off. Run by `KVSpec.derive`."""
    readers = {key: spec for key, spec in specs.items()
               if isinstance(spec, (AttentionSpec, CrossAttentionSpec)) and spec.config.kv_cache == name}
    paged = isinstance(cfg, PagedKVConfig) and cfg.layout == KVLayout.NHD
    problems: list[str] = []
    window_of: dict[int, int] = {}  # layer -> its window
    reads_full = False
    for key, reader in readers.items():
        window = getattr(reader.config, "sliding_window", None)
        if window is not None and not paged:
            problems.append(f"attention {key!r} declares a sliding_window, which only a paged NHD pool keeps")
        elif isinstance(reader, AttentionSpec) and (
            window is None or window >= cfg.max_seq_len or reader.config.prompt_sink
        ):
            # a prompt sink reads its whole prompt whatever the window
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
    sink = next((key for key, reader in readers.items() if getattr(reader.config, "prompt_sink", False)), None)
    if sink is not None and window_of:
        # it reads every layer (`AttentionConfig.prompt_sink`), and a kept window frees its prompt
        problems.append(
            f"attention {sink!r} keeps each request's prompt on every layer, which a kept window of "
            f"layers {sorted(window_of)} would free"
        )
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
            elif reader.config.backend not in (AttnBackend.AUTO, AttnBackend.FLASHINFER):
                problems.append(
                    f"keeps a window, whose pages only the flashinfer backend reads, "
                    f"not attention {key!r}'s {reader.config.backend.value}"
                )
    if not paged:
        return problems
    window, layers = (windows[0], tuple(sorted(window_of))) if window_of and not problems else (None, ())
    try:
        cfg.keep_window(window, layers)
    except ValueError as e:
        problems.append(str(e))
        cfg.keep_window(None, ())
        return problems
    if window is not None and cfg.prefix_cache:
        if cfg.prefix_cache_given:
            problems.append("keeps a sliding window, which doesn't prefix cache yet; drop its prefix_cache: true")
            return problems
        logger.info("KV %s keeps a sliding window, which doesn't prefix cache yet: its prefix cache is off", name)
        cfg.prefix_cache = False
    # A reply's K/V under a prompt sink is not what a later prompt holding that reply
    # computes (its tokens see their whole prefix there), so no page is shared.
    if sink is not None and cfg.prefix_cache:
        if cfg.prefix_cache_given:
            problems.append(f"attention {sink!r} keeps a prompt sink, which doesn't prefix cache; "
                            "drop its prefix_cache: true")
            return problems
        logger.info("KV %s is read with a prompt sink, which doesn't prefix cache: its prefix cache is off", name)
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
    # other attention resources ignore it.
    fixed_layout: bool = False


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
        if self.config.backend not in (AttnBackend.AUTO, AttnBackend.FLASHINFER):
            raise ValueError(f"block-causal attention runs on flashinfer, not {self.config.backend!r}")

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
