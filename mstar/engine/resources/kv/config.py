"""What a model declares about a KV cache: its shape, its spec, its step.

Kept free of the manager and its kernels so a submodule can declare a step
without pulling FlashInfer in behind it.
"""

import copy
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

from mstar.distributed.base import node_group_axis_sizes
from mstar.engine.resources.kv.format import KV_FORMATS, PLAIN_FORMATS, KVFormatName, KVQuant
from mstar.engine.resources.spec import (
    NodeResourceSpec,
    ResourceReqConfig,
    RoutingContext,
    check_sizes,
    parse_yaml_dtype,
    require_unscaled_dtype,
    split_heads,
)
from mstar.engine.resources.step import ResourceStep

if TYPE_CHECKING:
    from mstar.distributed.communication import JointGroups
    from mstar.engine.resources.base import Resource
    from mstar.engine.resources.context_parallel import ContextParallel
    from mstar.engine.resources.sequence_shard import SeqShardSpec
    from mstar.engine.resources.spec import Storage

logger = logging.getLogger(__name__)


class KVLayout(Enum):
    # ``[num_layers, max_num_pages, 2, page_size, num_kv_heads, head_dim]``: the keys of a page, then its values
    NHD = "NHD"
    # ``[num_layers, max_num_pages, page_size, num_kv_heads, 2, head_dim]``: each slot and head's key, then its value.
    # On SM10x vLLM's decode and verify kernel loads a slot's key and value as one row, for both the rel_bias
    # backend and draft blocks (`derive_kv_groups`).
    INTERLEAVED = "INTERLEAVED"
    # Multi-head Latent Attention: one compressed latent per token per layer,
    # ``[num_layers, max_num_pages, page_size, kv_lora_rank + qk_rope_head_dim]``.
    # No K/V axis and a single (replicated) KV head; only query heads shard.
    MLA = "MLA"


@dataclass(kw_only=True)
class KVConfig(ABC):
    """The model geometry every KV storage strategy needs, and nothing else.

    What a cache *holds* (layers, heads, head dim) is a checkpoint fact and
    lives here; how it is *stored* — paged or ringed, is storage policy and
    lives in a subclass. ``KVSpec`` dispatches on which one it was handed.

    ``kw_only`` is load-bearing, not style: ``num_qo_heads`` carries a default
    here while both subclasses add required fields, which is an invalid
    positional dataclass field order.
    """

    num_layers: int
    num_kv_heads: int
    head_dim: int
    num_qo_heads: int | None = None
    # the dtype K and V enter the cache in, which a plain pool stores. None takes the nodes' resolved dtype.
    dtype: torch.dtype | None = None

    def __post_init__(self):
        if self.num_layers < 1:
            raise ValueError(f"a KV cache must declare a layer; got num_layers={self.num_layers}")
        if self.num_qo_heads is None:
            self.num_qo_heads = self.num_kv_heads
        if self.num_kv_heads < 1 or self.num_qo_heads < 1 or self.num_qo_heads % self.num_kv_heads:
            raise ValueError(
                f"num_qo_heads={self.num_qo_heads} must be a positive multiple of num_kv_heads={self.num_kv_heads}"
            )
        self._unsharded_kv_heads = self.num_kv_heads
        self._unsharded_qo_heads = self.num_qo_heads
        self._head_shards: int | None = None

    def shard(self, num_shards: int) -> None:
        """Narrow the head counts to one rank's slice of ``num_shards`` (``EngineResourceInfo.head_shards``).

        Idempotent because one KVConfig is shared by the KV resource and the
        attention resources planned against it, and each shards on construction;
        a second count is an error, since the cache was sized by the first.
        """
        if self._head_shards not in (None, num_shards):
            raise ValueError(
                f"KV heads already sharded {self._head_shards} ways, and a resource over the pool "
                f"shards them {num_shards} ways: its builders disagree on the node's head shards"
            )
        self.num_qo_heads, self.num_kv_heads = split_heads(
            self._unsharded_qo_heads, self._unsharded_kv_heads, num_shards,
        )
        self._head_shards = num_shards

    @abstractmethod
    def apply_yaml_overrides(self, **kwargs) -> None:
        """Patch this deployment's tunables; see ``NodeResourceSpec``.

        Abstract so each storage policy names exactly what it accepts and lets
        the rest raise — a paged key against a ring config is a typo, and the
        spec's contract is that a typo is loud.
        """

    def _set_dtype(self, dtype: str | torch.dtype) -> None:
        # A quantized dtype is refused here and not only at build, so validation
        # reports it with the deployment's other problems.
        self.dtype = require_unscaled_dtype(parse_yaml_dtype(dtype), "dtype")

    def size_for(self, requests: int) -> None:
        """`NodeResourceSpec.size_for` for a pool of this config. A paged pool is sized in pages, so it does nothing."""
        return

    def capacity_problem(
        self, spec: "KVSpec", requests: int, request: "KVReqConfig | None",
        axis_sizes: Sequence[Mapping[str, int]] = (),
    ) -> str | None:
        """Why ``spec``'s pool can't hold ``requests`` requests at once, each opened with ``request``, on node groups
        of ``axis_sizes`` (as `NodeResourceSpec.capacity_problem` takes them), or None. None by default, for a pool its
        window sizes rather than its requests."""
        return None

    def reserves_footprint(self, rebuilds: bool, shares_node: bool) -> bool:
        """`NodeResourceSpec.reserves_footprint` for a pool of this config. False by default."""
        return False


@dataclass(frozen=True)
class AuxPlanes:
    """Per-token state that lives on the cache's pages beside the KV: ``num_layers`` planes
    of ``width`` values per token, in the cache's dtype. A token's aux rows sit at its KV
    slot, so they share the page table and are allocated, copied and freed with the pages
    (DSA's index keys, for one)."""

    num_layers: int
    width: int


DEFAULT_PAGE_SIZE = 128
# The fewest tokens a page of either group holds when the page size is derived: a window
# keeps up to a page past it, and a smaller page adds page-table entries and plan work a token.
MIN_GROUP_PAGE = 64


@dataclass(kw_only=True)
class PagedKVConfig(KVConfig):
    """Fixed-size pages, appended to as a sequence grows. The default."""

    max_seq_len: int
    # Pages of ``page_size`` tokens of every layer, or of DEFAULT_PAGE_SIZE tokens where
    # ``page_size`` is None: the pool's bytes, whatever page a window derives (`num_units`)
    max_num_pages: int = 2048
    # ``max_num_pages: auto``. The pool opens with one full-length sequence's pages, and the engine grows it into
    # the memory its graph plan leaves (`Engine._grow_pools`).
    grows_at_boot: bool = field(default=False, init=False, compare=False)
    # As declared; None derives the page (`tokens_per_page`)
    page_size: int | None = None
    layout: KVLayout = KVLayout.NHD
    # pages of pinned host memory to keep for offloading, counted as ``max_num_pages`` counts;
    # 0 disables it
    cpu_offload_pages: int = 0
    # folded into the root, not checked at match time
    prefix_cache_salt: str = ""
    prefix_cache: bool = True
    # whether it opens above one rank too, where rank 0 decides each hit for the others; None opens it
    # unless there is a reason not to (`shut_over_ranks`)
    prefix_cache_tp: bool | None = None
    # place token positions over the ranks that would otherwise hold the same KV heads; see `place`
    context_parallel: bool = False
    # MLA only: the latent is ``[ckv (kv_lora_rank) | kpe (qk_rope_head_dim)]``
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None
    # how far past its own position an entry reads tokens (`Array.lookahead`): the prefix index names each
    # page by the key through the last token its entries read (`keys.page_names`), so a hit takes a page
    # only from a request whose tokens agree that far
    lookahead: int = 0
    # MLA: whether num_qo_heads was given. Unset it defaults to the one latent KV head, which
    # the attention backend would plan; a cache only stored (index keys) needs no query heads
    qo_heads_given: bool = field(default=False, init=False, repr=False, compare=False)
    # named per-token planes on the same pages (``AuxPlanes``)
    aux_planes: dict[str, AuxPlanes] = field(default_factory=dict)
    # whether the serving config's ``resources:`` block turned the prefix cache on itself
    prefix_cache_given: bool = field(default=False, init=False, repr=False, compare=False)
    # Derived, never declared: why this deployment keeps the prefix cache shut above one rank when `prefix_cache_tp` is
    # unset, None where it doesn't. The pool stays shut until `mark_pools_shut_over_ranks` reads its placement.
    deployed_shut: str | None = field(default="its placement wasn't read", init=False, repr=False, compare=False)
    # Derived, never declared: the layers cut by page size and retention, the layers no window
    # is kept for first (`keep_window`, which `derive_kv_groups` calls as the specs resolve,
    # before anything builds or sizes from the pool). One group of every layer until then.
    groups: tuple["KVGroup", ...] = field(default=(), init=False, repr=False, compare=False)
    # A pool read only as draft blocks can interleave K/V on SM10x (`derive_kv_groups`).
    draft_span: int = field(default=0, init=False, repr=False, compare=False)
    # the groups as `keep_window` derived them, which a placement re-pages (`placed_groups`)
    _kept_groups: tuple["KVGroup", ...] = field(default=(), init=False, repr=False, compare=False)
    # walk -> the most tokens a step writes of one row of it, for each walk the deployment cuts into chunks
    # (`model.base.bound_window_chunks`): a window group then holds its window and a chunk, not a whole prompt
    max_chunk_tokens: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    # set from ``resources.<key>.quant``. None stores the pool in ``dtype``.
    quant: KVQuant | None = field(default=None, init=False)

    def __post_init__(self):
        self._check_sizes()
        if self.layout == KVLayout.MLA:
            if self.kv_lora_rank is None or self.qk_rope_head_dim is None:
                raise ValueError("KVLayout.MLA needs kv_lora_rank and qk_rope_head_dim")
            self.qo_heads_given = self.num_qo_heads is not None
            # the cache stores one latent per token: a single KV "head" of the
            # latent width, whatever the model's head counts are
            self.num_kv_heads = 1
            self.head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        super().__post_init__()
        self.keep_window(None, ())

    def select_draft_layout(self, device: torch.device, dtype: torch.dtype) -> None:
        """Called by both builders, in either order. Only Blackwell needs K and V adjacent for draft blocks, and a
        quantized pool stays NHD, the only pages that store it (`storable_formats`)."""
        if self.quant is not None or not self.draft_span or dtype != torch.bfloat16 or device.type != "cuda":
            return
        from mstar.platforms import current_platform

        capability = current_platform.cuda_capability(device)
        if capability is not None and capability[0] == 10:
            from mstar.engine.resources.attn.rel_bias_vllm import decode_tile_fits

            if decode_tile_fits(self.draft_span, self.num_qo_heads // self.num_kv_heads):
                self.layout = KVLayout.INTERLEAVED

    def _check_sizes(self) -> None:
        check_sizes({"max_seq_len": self.max_seq_len, "max_num_pages": self.max_num_pages})
        check_sizes({"cpu_offload_pages": self.cpu_offload_pages, "lookahead": self.lookahead}, smallest=0)
        if self.page_size is not None:
            check_sizes({"page_size": self.page_size})

    def keep_window(
        self, window: int | None, layers: tuple[int, ...], verify_span: int = 1, key_block: int | None = None,
    ) -> None:
        """Keep about ``window`` tokens per request of ``layers``, some of the pool's, and every
        token of the rest; ``layers`` empty keeps every token of every layer.

        A page of either group is the same bytes, so both draw from one arena: with F full and
        S sliding layers, a page holds ``tokens_per_page`` tokens of the full layers or
        ``tokens_per_page·F/S`` of the sliding ones. Derived, it is (S/g)·k, g = gcd(F, S), for
        the smallest k that puts at least MIN_GROUP_PAGE tokens in a page of either group.

        ``key_block``: the keys a reading kernel loads from one page at a time, so each group's
        page holds a whole number of them or divides them; a derived page grows k until both
        groups' do, and a declared ``page_size`` whose groups' don't is refused.

        ``verify_span`` adds a retention margin of ``2 * (verify_span - 1)`` tokens so a
        speculative verify commit never evicts visible window pages before ``correct_len``
        rewinds the rejected tail: a stream holds up to ``verify_span - 1`` unsettled entries of
        each verify step whose correction isn't due yet, two of them where the steps are planned
        ahead (`RewindRun.set_lag`), and a resident step reads its window off the device's
        settled length while the host releases by its own (`kv.resident._WindowGroup`)."""
        if type(verify_span) is not int or verify_span < 1:
            raise ValueError(f"verify_span must be a positive int, got {verify_span!r}")
        full = tuple(i for i in range(self.num_layers) if i not in layers)
        if layers and not full:
            raise ValueError("every layer keeps a window; a pool keeps one only beside layers that keep every token")

        def whole_blocks(*pages: int) -> bool:
            return key_block is None or all(page % key_block == 0 or key_block % page == 0 for page in pages)

        if self.page_size is not None:
            tokens = self.page_size
        elif layers:
            g = math.gcd(len(full), len(layers))
            k = -(-MIN_GROUP_PAGE * g // min(len(full), len(layers)))
            while not whole_blocks(len(layers) // g * k, len(full) // g * k):
                k += 1
            tokens = len(layers) // g * k
        else:
            tokens = DEFAULT_PAGE_SIZE
        groups = (KVGroup(full, tokens),)
        if layers:
            step = len(layers) // math.gcd(len(full), len(layers))
            if tokens % step:
                raise ValueError(
                    f"page_size {self.page_size} with {len(full)} full layers gives the "
                    f"{len(layers)} sliding ones {self.page_size * len(full) / len(layers):g}-token "
                    f"pages; use a multiple of {step}"
                )
            page = tokens * len(full) // len(layers)
            # the window plus the largest unsettled verify tails, in whole pages: a stream
            # releases its front pages past it at commit
            budget = window + 2 * max(verify_span - 1, 0)
            groups += (KVGroup(tuple(layers), page, RetentionPolicy(context_budget=-(-budget // page) * page)),)
        if not whole_blocks(*(group.page_size for group in groups)):
            raise ValueError(
                f"page_size {self.page_size} gives {'/'.join(str(group.page_size) for group in groups)}-token pages, "
                f"and its attention's kernel loads a page {key_block} keys at a time, so each must be a multiple of "
                f"{key_block} or divide it; leave page_size unset to derive one"
            )
        self.groups = self._kept_groups = groups

    @property
    def tokens_per_page(self) -> int:
        """Tokens a page of the first group's layers holds: ``page_size``, or where it is None
        DEFAULT_PAGE_SIZE, or with a window the smallest page whole for both groups
        (`keep_window`)."""
        return self.groups[0].page_size

    @property
    def num_units(self) -> int:
        """Arena pages, each a page of one group's layers: the bytes of ``max_num_pages``."""
        return self.units(self.max_num_pages)

    def units(self, pages: int) -> int:
        """Arena pages in the bytes of ``pages`` pages as ``max_num_pages`` counts them."""
        return pages * self._counted_page // self._arena_page

    def pages_of(self, units: int, round_up: bool = False) -> int:
        """``units`` arena pages in pages as ``max_num_pages`` counts them, rounded down (what
        they hold), or with ``round_up`` up (what holds them)."""
        if round_up:
            return -(-units * self._arena_page // self._counted_page)
        return units * self._arena_page // self._counted_page

    @property
    def _counted_page(self) -> int:
        # tokens of every layer in a page as max_num_pages counts it
        return (DEFAULT_PAGE_SIZE if self.page_size is None else self.page_size) * self.num_layers

    @property
    def _arena_page(self) -> int:
        # tokens of every layer in an arena page, a page of the first group's layers
        return self.tokens_per_page * len(self.groups[0].layers)

    @property
    def shut_over_ranks(self) -> str | None:
        """Why the prefix cache stays shut above one rank, None where it opens."""
        if self.prefix_cache_tp is not None:
            return None if self.prefix_cache_tp else "prefix_cache_tp is false"
        return self.deployed_shut

    def keeps_prefix_cache(self, world_size: int, checkpoint_named: bool) -> bool:
        """`NodeResourceSpec.keeps_prefix_cache` for a pool of this config.
        Above one rank only without a reason to stay shut there (`shut_over_ranks`), and a model that names no
        checkpoint needs a salt, or builds that differ only in their weights
        could not be told apart."""
        return (
            self.prefix_cache
            and (world_size == 1 or self.shut_over_ranks is None)
            and (checkpoint_named or bool(self.prefix_cache_salt))
        )

    def reserves_footprint(self, rebuilds: bool, shares_node: bool) -> bool:
        """Where no drop can free a request's pages (no node rebuilds) and no move to the host can, as
        `KVAdmission._ask` decides it. Unpausable output only adds to what reserves, so this asks about a request that
        streams none."""
        host_moves = self.cpu_offload_pages > 0 and not shares_node
        return KVReqConfig(rebuildable=rebuilds).reserves_footprint(host_moves)

    def place(self, joint: "JointGroups | None", pool: str) -> "ContextParallel | None":
        """This rank's placement of the pool, resolved from ``context_parallel``; None when it is off.

        The KV cache holds it (``KVCache.placement``), not this config, which every rank's
        resources share. The partners are the node's SP ranks when it has more than one, and
        otherwise the block of TP ranks holding this rank's KV head (`kv_head_replicas`).
        """
        from mstar.engine.resources.context_parallel import SPPlacement, TPPlacement

        if not self.context_parallel:
            return None
        tp_size, sp_size = (1, 1) if joint is None else (joint.tp_group.world_size, joint.sp_group.world_size)
        # raises on one rank alone, so past here there is a joint group
        size = self.context_parallel_size(pool, tp_size, sp_size)
        self.groups = self.placed_groups(pool, size)
        if sp_size > 1:
            sp = joint.sp_group
            return SPPlacement(size=size, index=sp.rank, group=sp)
        tp = joint.tp_group
        first = tp.rank // size * size
        return TPPlacement(size=size, index=tp.rank % size, group=tp, partners=tuple(range(first, first + size)))

    def paged_for(self, pool: str, tp: int, sp: int) -> "PagedKVConfig":
        """This config as a rank of a node of ``tp`` x ``sp`` ranks pages it (`place`): a copy with
        the groups placed when ``context_parallel`` is on, else this config. What the conductor
        counts a request's pages with, so its count is the worker's."""
        if not self.context_parallel:
            return self
        placed = copy.copy(self)
        placed.groups = self.placed_groups(pool, self.context_parallel_size(pool, tp, sp))
        return placed

    def placed_groups(self, pool: str, size: int) -> "tuple[KVGroup, ...]":
        """The pool's groups (`keep_window`) with its positions placed over ``size`` partners: the
        first group's slots stripe over them, and each window group stays whole on every partner,
        so a decode step attends it with no collective. An arena page then holds ``1/size`` of a
        first-group page's slots a rank, so a window group's page is ``1/size`` of its unplaced
        tokens; its retention (whole unplaced pages) still keeps the window. From the groups
        ``keep_window`` derived, so it can run again."""
        kept = self._kept_groups
        for group in kept[1:]:
            if group.page_size % size:
                raise ValueError(
                    f"KV {pool!r}: context_parallel keeps its sliding-window layers whole on each of its {size} "
                    f"partners in {group.page_size}-token pages, which a partner's 1/{size} of an arena page "
                    f"doesn't hold whole: use a page_size giving them pages of a multiple of {size} tokens"
                )
        return (kept[0], *(replace(group, page_size=group.page_size // size) for group in kept[1:]))

    def context_parallel_size(self, pool: str, tp: int, sp: int) -> int:
        """How many ranks ``context_parallel`` stripes each page over on a node of ``tp`` x ``sp``
        ranks: its SP ranks when it has more than one, else the TP ranks sharing a KV head.
        Raises ``ValueError`` when they can't; ``validate_deployment`` checks it from
        ``node_groups`` before any worker starts."""
        from mstar.distributed.utils import kv_head_replicas

        if sp > 1:
            size = sp
        else:
            heads = self._unsharded_kv_heads
            if heads >= tp or tp % heads:
                raise ValueError(
                    f"KV {pool!r}: context_parallel places positions over the TP ranks that share a "
                    f"KV head, and {heads} KV head(s) over {tp} TP rank(s) "
                    f"{'leave none sharing one' if heads >= tp else 'do not divide evenly'}. Make TP a "
                    "larger multiple of the KV heads, give the node SP ranks, or turn "
                    "context_parallel off."
                )
            size = kv_head_replicas(heads, tp)[1]
        if self.tokens_per_page % size:
            raise ValueError(
                f"KV {pool!r}: context_parallel stripes each page over {size} ranks, "
                f"which doesn't divide page_size {self.tokens_per_page}"
            )
        return size

    @property
    def sequence_units(self) -> int:
        """Arena pages one sequence of ``max_seq_len`` tokens holds, every group's."""
        return sum(-(-self.max_seq_len // group.page_size) for group in self.groups)

    @property
    def running_units(self) -> int:
        """Arena pages that sequence holds as it runs: a window group's are its window and a chunk, where the
        deployment cuts prompts into chunks (``max_chunk_tokens``)."""
        chunk = max(self.max_chunk_tokens.values(), default=self.max_seq_len)
        first, *later = self.groups
        return -(-self.max_seq_len // first.page_size) + sum(
            min(-(-self.max_seq_len // group.page_size), group.retention.max_pages(group.page_size, chunk))
            for group in later
        )

    @property
    def request_pages(self) -> int:
        """Arena pages requests can hold: all but the sink page the KV manager takes at build."""
        return self.num_units - 1

    def block_table_width(self, page_size: int) -> int:
        """The widest row of pages a stream of this pool holds, in pages of ``page_size``: its own
        context or override (not the serving config's top-level ``max_seq_len``), and never more
        than requests can hold, since a stream's pages are distinct pages of the pool. The resident
        block tables (`KVManager.bind_resident`) and FA3's paged table (`FA3PagedWrapper`) are both
        this wide, so the one's row is the other's."""
        return min(-(-self.max_seq_len // page_size), self.request_pages)

    def stream_pages(self, layout: "StreamLayout", caps: Mapping[str, int]) -> int:
        """The most arena pages a stream laid out as ``layout`` holds at ``caps``: its pages in
        every group, each window group's under that group's retention."""
        first, *later = self.groups
        return layout.pages(caps, first.page_size) + sum(
            layout.pages(caps, group.page_size, group.retention, self.max_chunk_tokens) for group in later
        )

    def capacity_problem(
        self, spec: "KVSpec", requests: int, request: "KVReqConfig | None",
        axis_sizes: Sequence[Mapping[str, int]] = (),
    ) -> str | None:
        """Each request holds the pages ``request`` lays out at its caps, or one stream of ``max_seq_len`` where it
        lays out none, next to the sink page."""
        # In arena pages. A stream of max_seq_len holds every token of every group, a window's too, since a one-step
        # prefill keeps its whole prompt until it commits. A pool placed by position over a node group's ranks pages
        # its window groups as `placed_groups` does.
        if self.grows_at_boot:
            # the conductor asks again with the size the workers reach
            return None
        per_request = max(
            request.pages(spec.nodes, request.loop_caps or {}, pool) if request is not None
            else pool.sequence_units
            for pool in (self, *self._placed(spec, axis_sizes))
        )
        need = 1 + requests * per_request
        if need <= self.num_units:
            return None
        if requests == 1:
            return (
                f"a request at full length and the sink page need {self.pages_of(need, round_up=True)} pages of "
                f"resources.{spec.resource_key}, which has {self.max_num_pages}; raise "
                "max_num_pages, or lower the tokens a request may hold"
            )
        return (
            f"{requests} concurrent requests (max_concurrent_requests) need {self.pages_of(need, round_up=True)} pages "
            f"of resources.{spec.resource_key} ({self.pages_of(per_request, round_up=True)} per request and the sink "
            f"page), which has {self.max_num_pages}; raise max_num_pages, or lower max_concurrent_requests or the "
            "tokens a request may hold"
        )

    def _placed(self, spec: "KVSpec", axis_sizes: Sequence[Mapping[str, int]]) -> "list[PagedKVConfig]":
        """This config as each node group of ``axis_sizes`` pages it, where it sets ``context_parallel``.
        A group it can't place on is validation's to report."""
        placed = []
        for sizes in axis_sizes if self.context_parallel else ():
            try:
                placed.append(self.paged_for(spec.resource_key, sizes["tp"], sizes["sp"]))
            except ValueError:
                pass
        return placed

    # the formats NHD pages store: every one
    _NHD_FORMATS = frozenset({*PLAIN_FORMATS, *KV_FORMATS})

    def storable_formats(self, sp: int) -> frozenset[KVFormatName]:
        """The formats this pool's pages can store on a node of ``sp`` SP ranks.

        A quantized format needs NHD pages, the only ones its scatter kernel writes, whose KV heads split over TP
        alone, since each rank takes its TP rank's scale rows. They do on a node of one SP rank, or on a pool that
        places positions over the SP ranks (``context_parallel``). Aux planes are written in the stored dtype with no
        scale, so a pool with them stores plain formats only.
        """
        if self.layout == KVLayout.NHD and not self.aux_planes and (sp == 1 or self.context_parallel):
            return self._NHD_FORMATS
        return frozenset(PLAIN_FORMATS)

    def unstorable(self, sp: int) -> str | None:
        """Why this pool's pages can't store its ``quant`` format on a node of ``sp`` SP ranks, or None when they
        can. Validation and the build both ask it."""
        if self.quant is None or self.quant.format in (storable := self.storable_formats(sp)):
            return None
        pages = f"{self.layout.value} pages" + (" with aux planes" if self.aux_planes else "")
        if sp > 1:
            pages += f" stored {'by position' if self.context_parallel else 'by head'} over {sp} SP ranks"
        return (
            f"quant stores the pool in {self.quant.format}, which its {pages} don't store. They store "
            f"{', '.join(sorted(map(str, storable)))}"
        )

    def _set_dtype(self, dtype: str | torch.dtype) -> None:
        dtype = parse_yaml_dtype(dtype)
        try:
            super()._set_dtype(dtype)
        except ValueError as e:
            if not (dtype.is_floating_point and dtype.itemsize < 2):
                raise
            raise ValueError(
                f"{e}. To store K and V in fp8, set `quant: {{format: fp8_e4m3fn}}` and leave `dtype` as the dtype "
                "they enter the cache in"
            ) from None

    @property
    def latent_dim(self) -> int:
        """Per-token cache width under MLA."""
        assert self.layout == KVLayout.MLA
        return self.kv_lora_rank + self.qk_rope_head_dim

    def apply_yaml_overrides(
        self,
        max_num_pages: int | Literal["auto"] | None = None,
        page_size: int | None = None,
        max_seq_len: int | None = None,
        cpu_offload_pages: int | None = None,
        prefix_cache_salt: str | None = None,
        prefix_cache: bool | None = None,
        prefix_cache_tp: bool | None = None,
        dtype: str | torch.dtype | None = None,
        context_parallel: bool | None = None,
        quant: Mapping[str, object] | None = None,
    ) -> None:
        """How much cache this deployment gets, how it is cut up, its dtype and whether it is quantized."""
        if dtype is not None:
            self._set_dtype(dtype)
        if quant is not None:
            self.quant = KVQuant.from_yaml(quant, self.num_layers, self._unsharded_kv_heads)
        if max_num_pages == "auto":
            # `KVSpec.derive` opens it at one sequence, once the page sizes are known
            self.grows_at_boot, max_num_pages = True, 1
        for name, value in (
            ("max_num_pages", max_num_pages),
            ("page_size", page_size),
            ("max_seq_len", max_seq_len),
            ("cpu_offload_pages", cpu_offload_pages),
            ("prefix_cache_salt", prefix_cache_salt),
            ("prefix_cache", prefix_cache),
            ("prefix_cache_tp", prefix_cache_tp),
            ("context_parallel", context_parallel),
        ):
            if value is not None:
                setattr(self, name, value)
        self._check_sizes()
        if prefix_cache is not None:
            self.prefix_cache_given = prefix_cache
        if page_size is not None:
            # every token kept at this page size until the specs derive the window again
            self.keep_window(None, ())


@dataclass(frozen=True)
class RingKVLayerConfig:
    """One layer's ring geometry. Layers can hold frames at different strides."""

    ring_frames: int
    ring_buckets: int
    pinned_dilation: int


@dataclass(kw_only=True)
class RingKVConfig(KVConfig):
    """A fixed horizon of frame slots per layer, overwritten in place.

    Every layer's storage is allocated once and reused for the life of the process,
    and a write to an occupied slot is the intended behaviour.
    """

    tokens_per_frame: int
    layers: tuple[RingKVLayerConfig, ...]
    # How many sessions are resident at once. NOT a batch.
    num_sessions: int = 1
    # the most frames a request commits, which admit holds it to; None for no cap
    max_frames: int | None = None

    @property
    def total_sessions(self) -> int:
        """Resident sessions plus one shared scratch session for padding rows.

        A replay padded to its capture bucket parks the dummy tail on this session
        (see ``RingKVManager.plan``); it is never handed to a request, so
        resident capacity stays ``num_sessions`` and the deployment knob keeps its
        meaning. The ring buffer and the flex mask both size on this count so the
        padding session is a real, addressable span.
        """
        return self.num_sessions + 1

    def __post_init__(self):
        super().__post_init__()
        if len(self.layers) != self.num_layers:
            raise ValueError(
                f"ring geometry has {len(self.layers)} layers but num_layers is "
                f"{self.num_layers}; each layer's ring is declared separately."
            )
        if (
            not isinstance(self.num_sessions, int)
            or isinstance(self.num_sessions, bool)
            or self.num_sessions < 1
        ):
            raise ValueError(
                f"num_sessions must be a positive int; got {self.num_sessions!r}. A node serving "
                "zero sessions refuses every request at admit."
            )
        if self.max_frames is not None and not (type(self.max_frames) is int and self.max_frames >= 1):
            raise ValueError(f"max_frames must be None or a positive int; got {self.max_frames!r}")

    def size_for(self, requests: int) -> None:
        self.num_sessions = requests

    def capacity_problem(
        self, spec: "KVSpec", requests: int, request: "KVReqConfig | None",
        axis_sizes: Sequence[Mapping[str, int]] = (),
    ) -> str | None:
        """A request holds a session from its first step until it is torn down. Sessions past the cap are allocated
        and never filled, which is only a warning."""
        if requests > self.num_sessions:
            return (
                f"{requests} concurrent requests (max_concurrent_requests) need {requests} sessions of "
                f"resources.{spec.resource_key}, which has {self.num_sessions}; raise num_sessions or lower "
                "max_concurrent_requests"
            )
        if requests < self.num_sessions:
            logger.warning(
                "resources.%s holds %d sessions and max_concurrent_requests is %d, so %d of them are allocated and "
                "never filled", spec.resource_key, self.num_sessions, requests, self.num_sessions - requests,
            )
        return None

    def apply_yaml_overrides(
        self, num_sessions: int | None = None, dtype: str | torch.dtype | None = None, **kwargs,
    ) -> None:
        """``num_sessions`` and ``dtype`` only. Nothing else here is a deployment knob."""
        if kwargs:
            raise TypeError(
                "ring KV geometry is a checkpoint fact, not a deployment tunable; "
                f"got {sorted(kwargs)}"
            )
        if dtype is not None:
            self._set_dtype(dtype)
        if num_sessions is not None:
            if (
                not isinstance(num_sessions, int)
                or isinstance(num_sessions, bool)
                or num_sessions < 1
            ):
                raise ValueError(
                    f"num_sessions must be a positive int; got {num_sessions!r}. A node serving "
                    "zero sessions refuses every request at admit."
                )
            self.num_sessions = num_sessions


class SpanKind(StrEnum):
    """What a span writes: token ``IDS``, a file's KV keyed by its ``DIGEST``, or ``ROWS`` of anything else."""
    IDS = "ids"
    DIGEST = "digest"
    ROWS = "rows"


class Span(NamedTuple):
    """One write to a KV stream. A layout lists them in the order the walks write.

    Each span is one step's row, unless a span sets ``opens_step`` False: the step of
    the span before it then writes it too, in the same row, as text around an attachment is.
    That span is of the same walk, since a step runs one.

    ``length`` is how many KV slots the write fills, and ``advance`` is how far
    it moves the position counter, which is the length for text. ``source`` is
    the tensor an ids span keys, or the file of a digest span as ``(modality,
    index)``. An ids span keys the tensor's next entry, unless one entry holds
    the ids of its whole step: each ids span of the step then keys its own slots
    of that entry. ``params`` are the preprocessing arguments that
    change the tensors made from the file. A ``rows`` span writes KV made from
    anything else, such as another node's outputs, and is never keyed.
    ``scratch`` is the most a non-committing step writes before the span
    commits into those slots, as a denoised window does.
    """
    kind: SpanKind
    walk: str
    length: int
    advance: int
    source: str | tuple[str, int]
    params: tuple = ()
    scratch: int = 0
    opens_step: bool = True


@dataclass(frozen=True)
class PrefixSpan:
    """One write to a keyed stream, as the preprocess worker laid it out.

    ``length`` is how many slots the write fills and ``advance`` is how far it
    moves the position counter. ``kind`` is the span's `Span.kind`. ``digest`` is
    an item's digest, and None for ids. ``end_key`` is set for an item that ends
    inside a page, and keys that page up to the item's end. ``opens_step`` is
    False for a span the step of the span before it writes too, in one row.
    """
    length: int
    advance: int
    walk: str
    scratch: int = 0
    digest: bytes | None = None
    end_key: bytes | None = None
    opens_step: bool = True
    kind: SpanKind = SpanKind.IDS

    def __post_init__(self):
        # a layout row carries the kind as its string
        object.__setattr__(self, "kind", SpanKind(self.kind))


def step_end(spans: Sequence[PrefixSpan], start: int) -> int:
    """Where the step that writes ``spans[start]`` stops. One step writes a span and each span after it in the
    same walk that doesn't open a step, in one row, as text around an attachment is written."""
    end = start + 1
    while end < len(spans) and spans[end].walk == spans[start].walk and not spans[end].opens_step:
        end += 1
    return end


@dataclass
class KVReqConfig(ResourceReqConfig):
    # NOTE: this may need to be refined
    needed_labels: list[str] | None = None
    needed_labels_per_node: dict[str, list[str]] = field(default_factory=dict)
    needed_labels_per_node_walk: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    # None preserves the generic behavior of publishing every stream. A
    # mapping lets a model export only labels that another instance may read;
    # an absent key in an explicit mapping means this step publishes no KV.
    publish_labels_per_node_walk: (
        dict[tuple[str, str], list[str]] | None
    ) = None
    # Stop-time labels are exported once, after the final loop iteration has
    # committed. None and an absent key both mean no stop-time publication.
    final_publish_labels_per_node_walk: (
        dict[tuple[str, str], list[str]] | None
    ) = None
    # label -> one key per page, from the preprocess worker
    prefix_keys: dict[str, list[bytes]] | None = None
    # label -> prompt tokens past the last whole page, keyed once generation fills it
    prefix_tail: dict[str, list[int]] | None = None
    # label -> the output tensor its sampled ids arrive in, if the stream keys generation
    prefix_decode: dict[str, str] | None = None
    # what the request's chains hang from: empty for the base model, a LoRA adapter's
    # root otherwise. The prompt's keys already include it; generation keys a first
    # page with it when the prompt filled none.
    prefix_root: bytes = b""
    prefix_cache: bool = True
    kv_layout: dict[str, "StreamLayout"] | None = None
    loop_caps: dict[str, int] | None = None
    # `unpausable`: the request streams an output that can't pause, set by the conductor.
    # `rebuildable`: a drop on this worker can free its pages, set by the worker before ingest.
    # A pool that decides admission reads both at the request's first `KVManager.ask` and at its admission. A request
    # no drop can free can still turn guaranteed later, at the first page the host pool has no room for.
    unpausable: bool = False
    rebuildable: bool = True

    def reserves_footprint(self, host_moves: bool) -> bool:
        """Whether this request reserves at admission the pages it grows into, not only its prompt's. A request that
        streams an output that can't pause, or that neither a drop here nor a move to the host (``host_moves``) can
        free, would otherwise wait holding its pages once it ran short, so it waits at admission instead.
        `KVAdmission._ask` decides each request by this, and `check_kv_pools_fit` sizes a deployment's pools by it."""
        return self.unpausable or not (self.rebuildable or host_moves)

    def apply_conductor_config(
        self,
        prefix_keys: dict[str, list[bytes]] | None=None,
        prefix_tail: dict[str, list[int]] | None=None,
        prefix_decode: dict[str, str] | None=None,
        prefix_root: bytes | None=None,
        prefix_cache: bool | None=None,
        kv_layout: dict[str, list] | None=None,
        loop_caps: Mapping[str, int] | None=None,
        **kwargs,
    ):
        if prefix_keys is not None:
            self.prefix_keys = prefix_keys
        if prefix_tail is not None:
            self.prefix_tail = prefix_tail
        if prefix_decode is not None:
            self.prefix_decode = prefix_decode
        if prefix_root is not None:
            self.prefix_root = prefix_root
        if prefix_cache is not None:
            self.prefix_cache = prefix_cache
        if kv_layout is not None:
            # a model lays out every label the request could open on any deployment, so keep only the ones it opens
            opened = self.opened_labels()
            self.kv_layout = {
                label: StreamLayout(
                    spans=tuple(PrefixSpan(*row) for row in spans),
                    growth=tuple((loop, slots) for loop, slots in growth),
                    scratch=scratch,
                    retention=None if retention is None else RetentionPolicy(*retention),
                    keyed_spans=keyed_spans,
                    max_growth=max_growth[0] if max_growth else None,
                )
                # a row may leave out the growth bound, as a span row may leave out its later fields
                for label, (spans, growth, scratch, retention, keyed_spans, *max_growth) in kv_layout.items()
                if label in opened
            }
        if loop_caps is not None and self.kv_layout is not None:
            self.loop_caps = {
                loop: loop_caps[loop]
                for layout in self.kv_layout.values() for loop, _ in layout.growth
            }

    def keys_of(self, label: str) -> list[bytes] | None:
        """``label``'s prefix keys, or None when the request keys nothing there, as with ``prefix_cache`` off."""
        return (self.prefix_keys or {}).get(label) if self.prefix_cache else None

    def layout_of(self, label: str) -> "StreamLayout | None":
        return (self.kv_layout or {}).get(label)

    def keyed_layouts(self) -> list["StreamLayout"]:
        """Its layouts, each keying none of its spans where the request has no keys for the label, as with the prefix
        cache off for the request or for the server."""
        return [
            layout if self.keys_of(label) else replace(layout, keyed_spans=0)
            for label, layout in (self.kv_layout or {}).items()
        ]

    def loop_room(self, spec: "KVSpec | None" = None) -> dict[str, int]:
        if spec is None or not isinstance(spec.config, PagedKVConfig):
            return {}
        caps, room = self.loop_caps or {}, {}
        for layout in (self.kv_layout or {}).values():
            if layout.retention is not None and layout.retention.can_release(spec.config.max_seq_len):
                continue
            for loop, slots in layout.growth:
                n = (spec.config.max_seq_len - layout.positions(caps) + slots * caps[loop]) // slots
                room[loop] = min(n, room.get(loop, n))
        pool = spec.config.request_pages
        if self.pages(spec.nodes, caps, spec.config) > pool:
            # each loop's room in pages, searched with the other loops at their caps
            for loop, cap in caps.items():
                low, high = 0, cap
                while low < high:
                    mid = (low + high + 1) // 2
                    if self.pages(spec.nodes, {**caps, loop: mid}, spec.config) <= pool:
                        low = mid
                    else:
                        high = mid - 1
                room[loop] = min(low, room.get(loop, low))
        return room

    def validate(self, spec: "KVSpec | None" = None) -> None:
        """``ValueError`` (a 400) when a label would hold more positions at the request's caps
        than its pool's ``max_seq_len``. A label whose retention can release entries is left out,
        since its positions outrun what it keeps.

        Also when the labels ``spec.nodes`` open would hold more pages at the caps than the pool
        has for requests. The pool reserves only a preemptible request's prompt, so a request this
        large would be admitted and then could not finish even alone in an empty pool.

        ``RuntimeError`` (the model's fault, a 500) when ``spec`` keeps a window and a label's layout has no
        retention."""
        if spec is None or not isinstance(spec.config, PagedKVConfig):
            return
        for label, layout in (self.kv_layout or {}).items():
            if spec.kept_window and layout.retention is None:
                raise RuntimeError(
                    f"{spec.resource_key!r}: label {label!r} is read through a kept window and its layout sizes none, "
                    "so the read would reach every entry; lay the array out through `state_layout`"
                )
            positions = layout.positions(self.loop_caps or {})
            releases = layout.retention is not None and layout.retention.can_release(spec.config.max_seq_len)
            if not releases and positions > spec.config.max_seq_len:
                raise ValueError(
                    f"this request needs {positions} positions of {label!r}, "
                    f"past the model's context of {spec.config.max_seq_len}"
                )
        pages = self.pages(spec.nodes, self.loop_caps or {}, spec.config)
        if pages > spec.config.request_pages:
            # counted in arena pages; the message counts pages of every layer, as max_num_pages does
            raise ValueError(
                f"this request needs {spec.config.pages_of(pages, round_up=True)} pages of "
                f"{spec.resource_key!r} for labels {sorted(self.opened_labels(spec.nodes))}, and the pool "
                f"has {spec.config.pages_of(spec.config.request_pages)}"
            )

    def get_labels(self, node: str, walk: str):
        if (node, walk) in self.needed_labels_per_node_walk:
            return self.needed_labels_per_node_walk[(node, walk)]
        if node in self.needed_labels_per_node:
            return self.needed_labels_per_node[node]
        if self.needed_labels is not None:
            return self.needed_labels
        return ["main"]

    def opened_labels(self, nodes: Collection[str] | None = None) -> set[str]:
        """The labels the request opens on ``nodes``, or on every node when ``nodes`` is None."""
        labels = set(self.needed_labels or ["main"])
        for node, named in self.needed_labels_per_node.items():
            if nodes is None or node in nodes:
                labels.update(named)
        for (node, _), named in self.needed_labels_per_node_walk.items():
            if nodes is None or node in nodes:
                labels.update(named)
        return labels

    def pages(self, nodes: Collection[str] | None, caps: Mapping[str, int], pool: PagedKVConfig) -> int:
        """The most arena pages the request holds in ``pool``, shared by ``nodes``, at ``caps``."""
        layouts = self.kv_layout or {}
        return sum(pool.stream_pages(layouts[label], caps) for label in self.opened_labels(nodes) if label in layouts)

    def rebuilt_pages(self, nodes: Collection[str] | None, caps: Mapping[str, int], pool: PagedKVConfig) -> int:
        """`pages` for the request's rebuild when it is dropped at ``caps``, which writes what the request grew by as
        part of its last span (`StreamLayout.rebuilt`)."""
        layouts, done = self.kv_layout or {}, dict.fromkeys(caps, 0)
        return sum(
            pool.stream_pages(layout.rebuilt(layout.slots(caps)), done) if layout.spans
            else pool.stream_pages(layout, caps)
            for label, layout in layouts.items() if label in self.opened_labels(nodes)
        )

    def get_publish_labels(
        self,
        node: str | None,
        walk: str | None,
        available: list[str],
        *,
        final: bool = False,
    ) -> list[str]:
        mapping = (
            self.final_publish_labels_per_node_walk
            if final else self.publish_labels_per_node_walk
        )
        # Final publication is a new, opt-in hook. Ordinary publication keeps
        # the legacy "all available labels" behavior when its map is absent.
        if final and mapping is None:
            return []
        if mapping is None:
            return available
        if node is None or walk is None:
            return []
        return mapping.get((node, walk), [])



def refuse_undeclared_labels(
    model: str, declared: Mapping[str, tuple[str, ...]], kv_layout: Mapping[str, Mapping],
    configs: Mapping[str, ResourceReqConfig],
) -> None:
    """The model is at fault and not the client, so this raises RuntimeError, which fails the request with a 500."""
    for key in declared.keys() | kv_layout.keys():
        if key in configs and not isinstance(configs[key], KVReqConfig):
            # a pool of no pages, which reads its own row (`RollingKVSpec.request_config`)
            continue
        laid_out = set(kv_layout.get(key, ()))
        if extra := sorted(laid_out - set(declared.get(key, ()))):
            raise RuntimeError(f"{model} returned a kv_layout for {key!r}/{extra[0]!r}, which it does not declare")
        if missing := sorted(configs[key].opened_labels() - laid_out):
            raise RuntimeError(f"{model} returned no kv_layout for {key!r}/{missing[0]!r}, which the request opens")


def rebuild_refusal(layouts: Iterable["StreamLayout"]) -> str | None:
    """Why rebuild rows can't write a request's laid-out labels again, or None.

    The rows write one label, grown by one loop, one row per prefill step its layout lays out, in order. They write
    every span from what its step read, and the ids sampled since at the end of the last span, which must be ids.
    A keyed label is keyed again by extending its keys, which needs them to cover every span. A layout keys only the
    spans its request has keys for (`KVReqConfig.keyed_layouts`).
    """
    laid_out = [layout for layout in layouts if layout.spans]
    if len(laid_out) > 1 or any(len(layout.growth) != 1 for layout in laid_out):
        return "it writes more than one label or growth loop, which its rebuild rows can't lay out again"
    for layout in laid_out:
        if layout.spans[-1].kind != SpanKind.IDS:
            return "its prompt ends on a span of no ids, where the ids it sampled can't follow"
        if 0 < layout.keyed_spans < len(layout.spans):
            return "it keys only part of its prompt, which a rebuild can't key again"
    return None


def mark_unpausable(configs: Mapping[str, ResourceReqConfig], unpausable: bool) -> None:
    """Mark every KV config in ``configs``, since a pause in any pool is heard."""
    for config in configs.values():
        if isinstance(config, KVReqConfig):
            config.unpausable = unpausable


def without_layouts(configs: Mapping[str, ResourceReqConfig]) -> dict[str, ResourceReqConfig]:
    """Only the KV manager's ingest reads the layouts and caps, so they are dropped
    before the configs go out with every frame between workers."""
    return {
        key: replace(config, kv_layout=None, loop_caps=None) if isinstance(config, KVReqConfig) else config
        for key, config in configs.items()
    }


def mark_pools_shut_over_ranks(
    specs: Collection[NodeResourceSpec], node_groups: Iterable[Mapping], keyed: Collection[str],
) -> None:
    """Set each paged pool's `PagedKVConfig.deployed_shut` from where ``node_groups`` place its nodes. ``keyed`` names
    the resources with a keyed label."""
    groups = list(node_groups)
    for spec in specs:
        if isinstance(spec, KVSpec) and isinstance(spec.config, PagedKVConfig):
            mine = [group for group in groups if not spec.nodes.isdisjoint(group["node_names"])]
            spec.config.deployed_shut = _deployed_shut(spec, specs, mine, spec.resource_key in keyed)


def _deployed_shut(
    spec: "KVSpec", specs: Collection[NodeResourceSpec], groups: Sequence[Mapping], keyed: bool,
) -> str | None:
    """Why ``spec``'s cache can't open above one rank, None where it can. ``groups`` are the node groups that place its
    nodes."""
    from mstar.engine.resources.recurrent.config import RecurrentStateSpec
    from mstar.engine.resources.sequence_shard import SeqShardSpec

    if not keyed:
        # nothing is ever cached in it, and an open index still slows each commit (`KVManager.commit`)
        return "none of its labels is keyed"
    # Ranks alone tell instances apart, since validation refuses one set of ranks split at two sizes.
    if len({tuple(group["ranks"]) for group in groups}) > 1:
        return ("its nodes run on different ranks, as prefill and decode apart, so pages reach each rank at their own "
                "time, outside rank 0's order")
    split = set().union(*(other.nodes for other in specs if isinstance(other, SeqShardSpec) and other.splits))
    split &= {node for group in groups if node_group_axis_sizes(group)["sp"] > 1 for node in group["node_names"]}
    recurrent = sorted(
        other.resource_key for other in specs
        if isinstance(other, RecurrentStateSpec) and other.nodes & spec.nodes & split
    )
    if recurrent:
        return f"a step split over SP ranks saves no recurrent state ({', '.join(recurrent)})"
    return None


def instance_size(spec: NodeResourceSpec, instance: Mapping[str, int]) -> int:
    """What `opening_prefix_caches` sizes ``spec`` at: the smallest lockstep
    instance of its nodes in ``instance``, 1 where it has none."""
    return min((instance[node] for node in spec.nodes if node in instance), default=1)


def unrestorable(specs: Mapping[str, NodeResourceSpec], opened: Collection[str]) -> list[NodeResourceSpec]:
    """The resources that can't restore what a hit skips while ``opened`` open:
    those that set `NodeResourceSpec.restores_prefix` and keep no open cache of
    their own, unless they are over open caches that restore, and those that
    refuse outright (`restore_refusal`). Each keeps every cache on its nodes shut.
    A dependency that plans from the step a hit trimmed
    (``prefix_skip_safe``, a sequence shard's say) holds nothing to restore."""
    def held(spec: NodeResourceSpec) -> set[str]:
        return {dep for dep in spec.depends_on() if not specs[dep].resource_class.prefix_skip_safe}

    return [
        spec for spec in specs.values()
        if spec.restores_prefix and (spec.restore_refusal() is not None or (
            spec.resource_key not in opened and not (
                (deps := held(spec)) and all(dep in opened and specs[dep].restores_prefix for dep in deps)
            )
        ))
    ]


def opening_prefix_caches(
    specs: Iterable[NodeResourceSpec], instance: Mapping[str, int], checkpoint_named: bool,
) -> frozenset[str]:
    """The prefix caches that open: those each spec keeps of its own
    (`NodeResourceSpec.keeps_prefix_cache`), less those a resource on their
    nodes keeps from serving a hit. Every input is fixed at startup, so the
    engines, the conductor's routing and the data worker agree.

    ``instance`` is the lockstep instance of each node the caller places
    (`instance_size`). A cache over other caches, such as a recurrent pool's
    snapshots over its KV cache's pages, keeps only where they open on all of
    its nodes. A node carrying a resource that can't restore what a hit skips
    (`unrestorable`) keeps every cache on it shut: a hit there would skip
    tokens its state never saw. Closing one cache can close others, so the rule
    runs until nothing changes.
    """
    by_key = {spec.resource_key: spec for spec in specs}
    opened = {
        key for key, spec in by_key.items() if spec.keeps_prefix_cache(instance_size(spec, instance), checkpoint_named)
    }
    while True:
        kept = {
            key for key in opened
            if all(dep in opened and by_key[key].nodes <= by_key[dep].nodes for dep in by_key[key].depends_on())
        }
        blocked = {node for spec in unrestorable(by_key, kept) for node in spec.nodes}
        now = {key for key in kept if by_key[key].nodes.isdisjoint(blocked)}
        if now == opened:
            return frozenset(now)
        opened = now


def prefix_caches_by_rank(
    specs: Iterable[NodeResourceSpec],
    groups: Iterable[tuple[Sequence[int], int, Collection[str]]],
    checkpoint_named: bool,
) -> dict[int, frozenset[str]]:
    """The caches each rank's engine opens: `opening_prefix_caches` over the
    nodes on the rank, each at its lockstep instance size, as `Engine.load_model`
    evaluates it, less the caches with no node there, which that engine counts at
    one rank for its item encoders but never builds. ``groups`` gives each node
    group's ranks, instance size and nodes."""
    specs = list(specs)
    local: dict[int, dict[str, int]] = {}
    for ranks, size, nodes in groups:
        for rank in ranks:
            local.setdefault(rank, {}).update(dict.fromkeys(nodes, size))
    return {
        rank: opening_prefix_caches(specs, nodes, checkpoint_named)
        & {spec.resource_key for spec in specs if not spec.nodes.isdisjoint(nodes)}
        for rank, nodes in local.items()
    }


@dataclass
class KVSpec(NodeResourceSpec):
    config: KVConfig
    # Under CFG parallel, the node whose pool admits each request. The other nodes' pools hold no
    # more pages per request than the leader's, as long as the leader offloads nothing.
    leader: str | None = None
    # A read attends through a window the pool keeps, which only a retention on each label's layout sizes.
    kept_window: bool = False

    def check_head_shards(self, shards: int) -> None:
        copy.copy(self.config).shard(shards)

    @property
    def resource_class(self) -> "type[Resource]":
        if isinstance(self.config, RingKVConfig):
            from mstar.engine.resources.kv.ring.manager import RingKVManager

            return RingKVManager

        from mstar.engine.resources.kv.manager import KVManager

        return KVManager

    @property
    def storage(self) -> "Storage | None":
        # a paged pool's (`PagedKVConfig.context_parallel`); a ring keeps every position on each rank
        cfg = self.config
        if not isinstance(cfg, PagedKVConfig):
            return None
        return "by_position" if cfg.context_parallel else "by_head"

    def split_step_refusals(
        self, node: str, shard: "SeqShardSpec", tp: int, sp: int, specs: Mapping[str, "NodeResourceSpec"],
    ) -> list[str]:
        # stored by position, a split step's packed tokens are gathered or passed round; stored by
        # head, they trade for heads over every TP and SP rank (Ulysses)
        cfg = self.config
        if isinstance(cfg, RingKVConfig):
            return [f"KV {self.resource_key!r} is a ring, which takes no split steps, so node {node!r} can't split "
                    "them: run it on TP ranks alone"]
        if not isinstance(cfg, PagedKVConfig):
            return []
        if cfg.context_parallel:
            if shard.axis == 1:
                return [
                    f"node {node!r} splits each row of its steps (axis 1) over {sp} SP ranks, and KV "
                    f"{self.resource_key!r} stores them by position (context_parallel), which takes a packed "
                    "split (axis 0) only"
                ]
            return []
        q, kv = cfg._unsharded_qo_heads, cfg._unsharded_kv_heads
        if q % tp or kv % tp or (q // tp) % sp or (kv // tp) % sp:
            return [
                f"node {node!r} splits tokens over {sp} SP ranks, and KV {self.resource_key!r} stores "
                f"{q} query and {kv} KV heads by head, which don't split {sp} ways per TP rank"
            ]
        return []

    def apply_yaml_overrides(self, **kwargs):
        """Forwarded to the config: which keys are legal is a property of the
        storage strategy, so the config answers for them."""
        self.config.apply_yaml_overrides(**kwargs)

    def size_for(self, requests: int) -> None:
        self.config.size_for(requests)

    def capacity_problem(
        self, requests: int, request: ResourceReqConfig | None, axis_sizes: Sequence[Mapping[str, int]] = (),
    ) -> str | None:
        """Forwarded to the config, as `apply_yaml_overrides` is: how requests fill a pool is the storage strategy's."""
        return self.config.capacity_problem(self, requests, request, axis_sizes)

    def reserves_footprint(self, rebuilds: bool, shares_node: bool) -> bool:
        return self.config.reserves_footprint(rebuilds, shares_node)

    def keeps_prefix_cache(self, world_size: int, checkpoint_named: bool) -> bool:
        return isinstance(self.config, PagedKVConfig) and self.config.keeps_prefix_cache(world_size, checkpoint_named)

    @property
    def restores_prefix(self) -> bool:
        # a paged pool holds each token's KV, which it serves a hit only from its own cache: one that keeps none (a
        # drafter's turned off, or off for its window beside a host tier) shuts every cache on its nodes
        # (`unrestorable`), or a hit there would skip tokens it never saw
        return isinstance(self.config, PagedKVConfig)

    def routing_mirror(self, ctx: RoutingContext):
        """A mirror of the prefix cache where it opens and a walk that keys it runs."""
        labels = [label for label, walks in ctx.keyed.items() if ctx.walks.intersection(walks)]
        if not labels or not ctx.prefix_cache_opens:
            return None
        from mstar.engine.resources.kv.routing import KVRoutingMirror

        return KVRoutingMirror(
            ctx.num_replicas, self.config.num_units, self.config.tokens_per_page, labels,
            lookahead=self.config.lookahead,
        )

    def derive(self, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
        # the attentions over a pool decide what it keeps, and their module imports this one
        from mstar.engine.resources.attn.config import derive_kv_groups

        problems = derive_kv_groups(self.resource_key, self.config, specs)
        if isinstance(self.config, PagedKVConfig) and self.config.grows_at_boot:
            # one sequence and the sink page
            self.config.max_num_pages = self.config.pages_of(self.config.sequence_units + 1, round_up=True)
        return problems


def quantized_pools(specs: Iterable[NodeResourceSpec]) -> list[KVSpec]:
    """The paged KV pools in ``specs`` that the deployment quantized (``PagedKVConfig.quant``)."""
    return [
        spec for spec in specs
        if isinstance(spec, KVSpec) and isinstance(spec.config, PagedKVConfig) and spec.config.quant is not None
    ]


def quant_digests(specs: Iterable[NodeResourceSpec]) -> dict[str, str]:
    """Each quantized pool's `KVQuant.digest` in ``specs``, as hex, by resource key."""
    return {pool.resource_key: pool.config.quant.digest.hex() for pool in quantized_pools(specs)}


@dataclass(frozen=True)
class RetentionPolicy:
    """FIFO retention for a stream that keeps committing (windowed / rolling
    generation): once the committed tokens behind ``protected_prefix`` exceed
    ``context_budget``, the oldest unprotected pages are released.

    ``KVManager.commit`` applies it, a request layout's to its
    stream (``LabelLayout.retention``) and a window group's to the group's
    layers, so the release happens between steps as far as every planner is
    concerned: a pre-plan of the next step gates on
    this commit and sees the compacted stream. Whole pages only (the page
    straddling the prefix boundary and a partial tail page stay), so the
    realized context can run over the budget by up to a page; the excess is
    re-offered at the next commit. ``protected_prefix`` tokens at the head (a
    text prompt, say) are never released.
    """
    context_budget: int
    # front tokens the window never releases; only pages within them are indexed
    protected_prefix: int = 0

    def __post_init__(self):
        if self.context_budget <= 0:
            raise ValueError(f"context_budget must be > 0, got {self.context_budget}")
        if self.protected_prefix < 0:
            raise ValueError(f"protected_prefix must be >= 0, got {self.protected_prefix}")

    def can_release(self, length: int) -> bool:
        """Whether a stream of ``length`` entries holds some the window no longer reaches, which a release frees."""
        return self.protected_prefix + self.context_budget < length

    def released_pages(self, written: int, page_size: int) -> range:
        """The pages of ``page_size`` a stream that has written ``written`` tokens no longer holds, once each
        commit has applied this policy (`KVManager._apply_retention`): whole pages from the first past the
        prefix, until what is left past the prefix is under a page over the budget."""
        first = -(-self.protected_prefix // page_size)
        over = (written - self.protected_prefix - self.context_budget) // page_size
        return range(first, first + max(0, min(over, written // page_size - first)))

    def max_pages(self, page_size: int, step: int = 0) -> int:
        """The most pages of ``page_size`` a stream under this policy holds, with a step of
        ``step`` tokens past its prefix. `KVManager._apply_retention` leaves less than a page over
        the budget, so the window peaks at the protected prefix plus the budget, or at the prefix
        rounded up to a page if that is larger, plus a page of overrun and the step."""
        prefix = self.protected_prefix
        window = max(prefix + self.context_budget, -(-prefix // page_size) * page_size)
        return -(-(window + page_size - 1 + step) // page_size)


@dataclass(frozen=True)
class KVGroup:
    """Layers of a paged pool that share a page size and a retention (`PagedKVConfig.groups`)."""
    layers: tuple[int, ...]
    page_size: int
    # applied at each commit: what the group's attention can no longer read goes back to the pool
    retention: RetentionPolicy | None = None


@dataclass(frozen=True)
class StreamLayout:
    """`LabelLayout` as the KV manager holds it."""
    spans: tuple[PrefixSpan, ...] = ()
    growth: tuple[tuple[str, int], ...] = ()
    scratch: int = 0
    retention: RetentionPolicy | None = None
    keyed_spans: int = 0
    max_growth: int | None = None

    def slots(self, caps: Mapping[str, int]) -> int:
        return sum(span.length for span in self.spans) + self._grown(caps)

    def positions(self, caps: Mapping[str, int]) -> int:
        return sum(span.advance for span in self.spans) + self._grown(caps)

    def _grown(self, caps: Mapping[str, int]) -> int:
        grown = sum(slots * caps[loop] for loop, slots in self.growth)
        return grown if self.max_growth is None else min(grown, self.max_growth)

    def steps(self) -> tuple[tuple[PrefixSpan, ...], ...]:
        """The spans grouped by the step that writes them (`step_end`), in walk order."""
        steps, start = [], 0
        while start < len(self.spans):
            end = step_end(self.spans, start)
            steps.append(self.spans[start:end])
            start = end
        return tuple(steps)

    def step_at(self, slots: int) -> tuple[PrefixSpan, ...]:
        """The step that starts where the stream has written ``slots`` slots, () where none does."""
        start = 0
        for step in self.steps():
            if start == slots:
                return step
            start += sum(span.length for span in step)
        return ()

    def rebuilt(self, slots: int) -> "StreamLayout":
        """This layout once a rebuild has written ``slots`` slots into it: the last span, which `rebuild_refusal`
        requires to be ids, grows by the slots past the layout, the ids sampled since it was laid out."""
        grown = slots - sum(span.length for span in self.spans)
        *spans, last = self.spans
        return replace(self, spans=(*spans, replace(last, length=last.length + grown, advance=last.advance + grown)))

    def tail_pages(self, page_size: int, retention: RetentionPolicy) -> int:
        """The window plus the largest growth step or scratch write past the prompt."""
        return retention.max_pages(page_size, max([self.scratch, *(slots for _, slots in self.growth)]))

    def pages(
        self, caps: Mapping[str, int], page_size: int, retention: "RetentionPolicy | None" = None,
        max_chunk_tokens: Mapping[str, int] | None = None,
    ) -> int:
        """The most pages the stream can hold, where ``caps`` gives each growth loop's iterations;
        under ``retention`` (the layout's own where None), its window with the largest step past
        the prefix, at most ``max_chunk_tokens`` of a walk it names (`PagedKVConfig.max_chunk_tokens`)."""
        if retention is None:
            retention = self.retention
        peak, end = self.slots(caps) + self.scratch, 0
        for span in self.spans:
            peak = max(peak, end + span.scratch)
            end += span.length
        pages = -(-peak // page_size)
        if retention is None:
            return pages
        prefix = retention.protected_prefix
        step, start, end, scratch = self.scratch, 0, 0, 0
        for span in self.spans:
            # One step writes a span that opens a step and every span after it that doesn't.
            if span.opens_step:
                start, scratch = end, 0
            chunk = (max_chunk_tokens or {}).get(span.walk, math.inf)
            scratch = max(scratch, min(end - start, chunk) + span.scratch)
            end += span.length
            if max(end, start + scratch) > prefix:
                step = max(step, min(end - start, chunk), scratch)
        step = max([step, *(slots for _, slots in self.growth)])
        return min(pages, retention.max_pages(page_size, step))


@dataclass(frozen=True)
class KVStep(ResourceStep):
    # write: bool # @nsagan: opting to remove this for now bc it's dead code
    commit: bool = True
    # The step writes this cache's planned tokens eagerly, outside any captured
    # graph (e.g. in ``preprocess``, before the replay). Its addressing stays an
    # ordinary plan state rather than the slot's static buffers, which are sized
    # for the bucket's in-graph tokens: a decoder prefill whose encoder context
    # is far longer than its prompt can then replay a graph sized by the prompt.
    eager_write: bool = False

    pre_forks: tuple[tuple[str, str], ...] = ()
    post_forks: tuple[tuple[str, str], ...] = ()
    # the rows the forks apply to; None is every row. A chunked prompt forks
    # on some of its chunks only, e.g. a pre-fork on its first
    fork_rids: frozenset | None = None
    # (request_id, label) pairs that run against SINK_PAGE and hold no pages
    sink: frozenset[tuple[str, str]] = frozenset()
    # Set by the manager when the step commits, while copies to the host are on: its count of commits so far.
    # The submodule doesn't declare it, as it doesn't declare `SubmoduleStep`'s context.
    commits: int = field(default=0, init=False, compare=False, repr=False)


@dataclass(frozen=True, kw_only=True)
class RingKVStep(ResourceStep):
    """A step of a ring: one frame per row, which its commit counts."""
