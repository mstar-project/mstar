"""What a model declares about a pool of recurrent state.

Kept free of the manager so declaring a step does not import a backend. The
pool is ignorant of what the state means: a slot is a fixed number of bytes per
layer, so capacity is a slot count and a fork is a fixed-size copy.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from mstar.engine.resources.spec import NodeResourceSpec, ResourceReqConfig, check_sizes, parse_yaml_dtype
from mstar.engine.resources.step import ResourceStep

if TYPE_CHECKING:
    from mstar.engine.resources.base import EngineResourceInfo, Resource
    from mstar.engine.resources.kv.config import PagedKVConfig
    from mstar.engine.resources.spec import Storage


@dataclass
class RecurrentBlockConfig:
    """One per-slot, per-layer tensor block.

    ``shape`` is opaque to the pool. ``shard_dims`` names the axes divided
    across ranks. A ``dtype`` of None is the engine's compute dtype (what its
    KV caches store), resolved by ``resolved_dtype`` and never written back.

    ``per_layer=False`` holds one tensor per slot for the whole layer stack,
    for what a request carries once rather than per layer (a count, a seed).
    """

    shape: tuple[int, ...]
    dtype: torch.dtype | None
    shard_dims: tuple[int, ...] = ()
    per_layer: bool = True

    def __post_init__(self):
        self.shape = tuple(self.shape)
        self._unsharded_shape = self.shape

    def resolved_dtype(self, info: "EngineResourceInfo", resource_key: str) -> torch.dtype:
        """The dtype the pool stores this block in: its own, else its nodes' common one
        (`EngineResourceInfo.resolve_dtype`). A resource planned against the pool reads
        it here rather than from ``dtype``. A declared fp8 is kept: the linear-attention
        kernels that take one read it as is (GDN on Blackwell), with no scales to lose."""
        if self.dtype is not None:
            return self.dtype
        return info.resolve_dtype(None, resource_key)

    def shard(self, num_shards: int) -> None:
        shape = list(self._unsharded_shape)
        for dim in self.shard_dims:
            if num_shards < 1 or self._unsharded_shape[dim] % num_shards:
                raise ValueError(
                    f"recurrent state shape {self._unsharded_shape} cannot be split over "
                    f"{num_shards} head shards on axis {dim}"
                )
            shape[dim] = self._unsharded_shape[dim] // num_shards
        self.shape = tuple(shape)


class RecurrentGeometry(ABC):
    @abstractmethod
    def to_blocks(self, *args, **kwargs) -> dict[str, RecurrentBlockConfig]:
        pass

    @classmethod
    @abstractmethod
    def from_blocks(
        cls, blocks: dict[str, RecurrentBlockConfig],
    ) -> "RecurrentGeometry":
        pass


@dataclass(frozen=True)
class DeltaNetGeometry(RecurrentGeometry):
    """Head geometry of the delta-net family: gated delta rule (Qwen3.5,
    Qwen3-Next) and Kimi delta attention (Kimi Linear, GLM-5.3).

    Both carry a K-last [HV, V, K] state matrix (FlashInfer's pool layout) and a
    conv window holding every tap but the current token's. ``to_blocks`` and
    ``from_blocks`` are inverses, so a backend reads its geometry off the pool.
    """

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_size: int

    @property
    def conv_dim(self) -> int:
        """The depthwise conv runs over [q | k | v] concatenated."""
        return (
            2 * self.num_k_heads * self.head_k_dim
            + self.num_v_heads * self.head_v_dim
        )

    def to_blocks(
        self,
        state_dtype: torch.dtype | None = torch.float32,
        conv_dtype: torch.dtype = torch.bfloat16,
        speculative_tokens: int = 0,
    ) -> dict[str, RecurrentBlockConfig]:
        """Pool blocks for this geometry; head counts are pre-sharding.

        With ``speculative_tokens = k > 0`` the pool also keeps what a verify
        step of ``k + 1`` tokens leaves for the next, which learns how many were
        accepted: the block's pre-conv inputs, raw gates and betas and the conv
        window before it, on two sides (a step reads one and writes the other),
        and per slot the accepted count (0 after a prefill) and the side holding
        them. ``state`` then holds the state before the accepted tokens.
        """
        blocks = {
            "state": RecurrentBlockConfig(
                shape=(self.num_v_heads, self.head_v_dim, self.head_k_dim),
                dtype=state_dtype,
                shard_dims=(0,),
            ),
            "conv": RecurrentBlockConfig(
                shape=(self.conv_dim, self.conv_kernel_size - 1),
                dtype=conv_dtype,
                shard_dims=(0,),
            ),
        }
        if speculative_tokens > 0:
            k1 = speculative_tokens + 1
            blocks["spec_prefix"] = RecurrentBlockConfig(
                shape=(2, k1, self.conv_dim), dtype=conv_dtype, shard_dims=(2,),
            )
            blocks["spec_g"] = RecurrentBlockConfig(
                shape=(2, k1, self.num_v_heads, self.head_k_dim), dtype=conv_dtype,
                shard_dims=(2,),
            )
            blocks["spec_beta"] = RecurrentBlockConfig(
                shape=(2, k1, self.num_v_heads), dtype=conv_dtype, shard_dims=(2,),
            )
            blocks["spec_conv"] = RecurrentBlockConfig(
                shape=(2, self.conv_dim, self.conv_kernel_size - 1), dtype=conv_dtype,
                shard_dims=(1,),
            )
            for name in ("spec_len", "spec_side"):
                blocks[name] = RecurrentBlockConfig(
                    shape=(1,), dtype=torch.int32, per_layer=False,
                )
        return blocks

    @staticmethod
    def speculative_tokens_of(blocks: dict[str, RecurrentBlockConfig]) -> int:
        """The ``k`` of ``to_blocks(speculative_tokens=k)``, 0 without."""
        prefix = blocks.get("spec_prefix")
        return 0 if prefix is None else prefix.shape[1] - 1

    @classmethod
    def from_blocks(
        cls, blocks: dict[str, RecurrentBlockConfig],
    ) -> "DeltaNetGeometry":
        """Recover head counts from (possibly sharded) block shapes.

        Raises if the shapes are not a delta-net's.
        """
        for name in ("state", "conv"):
            if name not in blocks:
                raise ValueError(
                    f"not a delta-net state pool: no {name!r} block, got "
                    f"{sorted(blocks)}"
                )
        state, conv = blocks["state"].shape, blocks["conv"].shape
        if len(state) != 3:
            raise ValueError(
                f"delta-net 'state' block must be [HV, V, K], got {state}"
            )
        if len(conv) != 2:
            raise ValueError(
                f"delta-net 'conv' block must be [conv_dim, width], got {conv}"
            )
        num_v_heads, head_v_dim, head_k_dim = state
        conv_dim, width = conv

        # conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
        key_span = conv_dim - num_v_heads * head_v_dim
        if key_span <= 0 or key_span % (2 * head_k_dim):
            raise ValueError(
                f"conv block {conv} does not match state block {state}: "
                f"[q|k|v] over {num_v_heads}x{head_v_dim} values leaves "
                f"{key_span} for 2 x num_k_heads x {head_k_dim}"
            )
        return cls(
            num_k_heads=key_span // (2 * head_k_dim),
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_kernel_size=width + 1,
        )


@dataclass(frozen=True)
class Mamba2Geometry(RecurrentGeometry):
    """Head geometry of a Mamba-2 (SSD) layer: Nemotron-H, NVIDIA's Nemotron
    Nano/VoiceChat backbones, Mamba-Codestral.

    Two blocks, like the delta-net family: an ``[H, P, N]`` SSM state per head
    (fp32 by default: it is an exponentially decayed running sum over the whole
    session, and the reference keeps it in fp32) and the conv window over the
    ``[x | B | C]`` projection, every tap but the current token's.

    ``n_groups`` is the number of ``B``/``C`` groups shared by ``H`` heads. It
    is a shape fact (``conv_dim = H * P + 2 * n_groups * N``), so it is
    recoverable from the blocks and ``from_blocks`` inverts ``to_blocks``.
    """

    num_heads: int
    head_dim: int
    state_size: int
    n_groups: int
    conv_kernel_size: int

    @property
    def d_inner(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def conv_dim(self) -> int:
        """The depthwise conv runs over ``[x | B | C]`` concatenated."""
        return self.d_inner + 2 * self.n_groups * self.state_size

    def to_blocks(
        self,
        state_dtype: torch.dtype | None = torch.float32,
        conv_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, RecurrentBlockConfig]:
        """Pool blocks for this geometry; head counts pre-sharding (heads and
        the conv channels both shard on their leading axis)."""
        return {
            "ssm": RecurrentBlockConfig(
                shape=(self.num_heads, self.head_dim, self.state_size),
                dtype=state_dtype,
                shard_dims=(0,),
            ),
            "conv": RecurrentBlockConfig(
                shape=(self.conv_dim, self.conv_kernel_size - 1),
                dtype=conv_dtype,
                shard_dims=(0,),
            ),
        }

    @classmethod
    def from_blocks(
        cls, blocks: dict[str, RecurrentBlockConfig],
    ) -> "Mamba2Geometry":
        """Recover the geometry from block shapes (sharded ones too, since
        every axis involved shards). Raises on shapes that are not a Mamba-2's,
        which is the check that a pool and the resource planning against it
        were built for the same model."""
        for name in ("ssm", "conv"):
            if name not in blocks:
                raise ValueError(
                    f"not a Mamba-2 state pool: no {name!r} block, got {sorted(blocks)}"
                )
        ssm, conv = blocks["ssm"].shape, blocks["conv"].shape
        if len(ssm) != 3:
            raise ValueError(f"Mamba-2 'ssm' block must be [H, P, N], got {ssm}")
        if len(conv) != 2:
            raise ValueError(f"Mamba-2 'conv' block must be [conv_dim, width], got {conv}")
        num_heads, head_dim, state_size = ssm
        conv_dim, width = conv
        bc_span = conv_dim - num_heads * head_dim
        if bc_span <= 0 or bc_span % (2 * state_size):
            raise ValueError(
                f"conv block {conv} does not match ssm block {ssm}: [x|B|C] over "
                f"{num_heads}x{head_dim} leaves {bc_span} for 2 x n_groups x {state_size}"
            )
        return cls(
            num_heads=num_heads,
            head_dim=head_dim,
            state_size=state_size,
            n_groups=bc_span // (2 * state_size),
            conv_kernel_size=width + 1,
        )


@dataclass
class RecurrentStateConfig:
    # The total number of recurrent layers, not total transformer layers
    num_layers: int
    # Named blocks, e.g. what `DeltaNetGeometry.to_blocks` returns; the pool
    # allocates one tensor per block and hands back per-layer views (the whole
    # tensor for a block that is not per layer).
    blocks: dict[str, RecurrentBlockConfig] = field(default_factory=dict)

    # Slots in the pool, including the sink if any. A request holds one per
    # label, so this bounds concurrent requests times labels.
    max_slots: int = 256

    # The labels a request's steps address or fork into. Admission reserves a
    # slot for each, and a step that opens any other label fails its request.
    labels: tuple[str, ...] = ("main",)

    # Whether padding rows address a real sink slot or a -1 sentinel. Kernels
    # disagree on -1: FlashInfer's fp32 GDN decode skips it, its bf16 path
    # writes slot 0, and SM90 prefill masks it itself (`GDNPrefillWrapper.run`).
    # A sink is correct under all three, so it is the default.
    #
    # TODO: derive this from (backend, dtype, ...) automatically.
    disable_sink_slot: bool = False

    # Snapshots kept for prefix reuse, in slots past max_slots: the state a
    # prompt reached at a page boundary of `kv_cache`, under that page's key.
    prefix_slots: int = 0
    kv_cache: str | None = None
    # The other paged pools on its nodes, a drafter's beside `kv_cache`. A hit skips its tokens in each of them too,
    # so the length they agree on ends a page of each only every least common multiple of their pages and
    # `kv_cache`'s: snapshots sit there, still keyed by `kv_cache`'s pages.
    kv_peers: tuple[str, ...] = ()
    # The model's own kernels fill the snapshot slots, as they write the blocks themselves (`ShortConv`): each step's
    # addressing stages its snapshot targets on the device (`RecurrentAddressing.snapshot_rows`), and no resource over
    # the pool writes them.
    caller_snapshots: bool = False

    # The pool this one takes its size from, unless the deployment sizes this one, for state every request holds
    # beside its state there: a paged KV pool, whose pages give this pool a slot per label for each request they could
    # hold, or another recurrent pool, whose max_slots this one takes.
    max_slots_of: str | None = None

    # The step that ends each prompt writes every block whole before any step reads it (a Value's
    # `prefill_rewrites`), so a prefix hit, which skips only steps before that one, restores nothing here.
    prefill_rewrites: bool = False

    def __post_init__(self):
        if not self.blocks:
            raise ValueError("a recurrent state pool must declare a block")
        if not self.labels:
            raise ValueError("a recurrent state pool must declare a label")
        if self.kv_peers and (self.kv_cache is None or self.kv_cache in self.kv_peers):
            raise ValueError(f"kv_peers={self.kv_peers} are the paged pools beside kv_cache={self.kv_cache!r}, "
                             "which must name another")
        for name, block in self.blocks.items():
            # Only a per-layer block of a pool with no layers is never read, so only it may hold an axis of 0.
            smallest = 1 if self.num_layers or not block.per_layer else 0
            if any(dim < smallest for dim in block.shape):
                raise ValueError(f"blocks[{name!r}].shape={block.shape} must have no axis below {smallest}")
        self.check_slots()

    def check_slots(self) -> None:
        """A pool must hold at least one request's state, a slot per label, or
        every admit waits forever."""
        check_sizes({"max_slots": self.max_slots})
        check_sizes({"prefix_slots": self.prefix_slots}, smallest=0)
        if self.usable_slots < len(self.labels):
            raise ValueError(
                f"max_slots={self.max_slots} cannot hold one request's {len(self.labels)} "
                f"label(s)" + ("." if self.disable_sink_slot else
                               ": the sink takes one. Raise it or set disable_sink_slot.")
            )

    @property
    def usable_slots(self) -> int:
        """Slots requests can hold; the sink is not one of them."""
        return self.max_slots - (0 if self.disable_sink_slot else 1)

    def shard(self, num_shards: int) -> None:
        """Narrow every block's sharded axes. Idempotent, so the pool and its
        resource can both shard the shared config."""
        for block in self.blocks.values():
            block.shard(num_shards)

    def size_for(self, requests: int) -> None:
        """A slot per label for each of ``requests`` requests, and the sink."""
        self.max_slots = requests * len(self.labels) + (0 if self.disable_sink_slot else 1)


# the blocks holding a pool's recurrent state, which ``state_dtype`` in YAML retypes
STATE_BLOCKS = ("state", "ssm")


@dataclass
class RecurrentStateSpec(NodeResourceSpec):
    config: RecurrentStateConfig

    def check_head_shards(self, shards: int) -> None:
        deepcopy(self.config).shard(shards)

    @property
    def storage(self) -> "Storage":
        # heads over TP, every SP rank the whole state: decode reads it with no collective, and a
        # split step leaves every replica the same bytes (`linear_attn.base`)
        return "copied"

    @property
    def resource_class(self) -> "type[Resource]":
        from mstar.engine.resources.recurrent.pool import RecurrentStatePool

        return RecurrentStatePool

    def depends_on(self) -> set[str]:
        return {self.config.kv_cache, *self.config.kv_peers} if self.config.kv_cache else set()

    def kv_formats(self, key: str, pool: "PagedKVConfig") -> None:
        # its snapshots are keyed by the pool's pages, whose values it never reads
        return None

    def derive(self, specs: Mapping[str, NodeResourceSpec]) -> list[str]:
        from mstar.engine.resources.kv.config import KVSpec, PagedKVConfig

        state, key = self.config, self.config.max_slots_of
        if key is None:
            return []
        other = specs.get(key)
        if isinstance(other, KVSpec) and isinstance(other.config, PagedKVConfig):
            if other.config.grows_at_boot:
                return [f"max_slots_of names {key!r}, which sizes itself at boot (max_num_pages: auto); give this pool "
                        f"a max_slots, or {key!r} a page count"]
            # a request holds at least one of its pages
            state.size_for(other.config.max_num_pages)
        elif isinstance(other, RecurrentStateSpec):
            follows, seen = other.config.max_slots_of, {self.resource_key, key}
            while isinstance(specs.get(follows), RecurrentStateSpec):
                if follows in seen:
                    return [f"max_slots_of names {key!r}, whose size comes back to {follows!r}"]
                seen.add(follows)
                follows = specs[follows].config.max_slots_of
            # the pool it follows takes its size first, whatever order the specs derive in
            if other.derive(specs):
                return [f"max_slots_of names {key!r}, which can't take its own size"]
            state.max_slots = other.config.max_slots
        else:
            return [f"max_slots_of names {key!r}, which is neither a paged KV pool nor a recurrent state pool"]
        return []

    def keeps_prefix_cache(self, world_size: int, checkpoint_named: bool) -> bool:
        # snapshots are keyed by `kv_cache`'s pages, so they keep only where that cache opens:
        # above one rank, only where rank 0 decides its hits (`PagedKVConfig.shut_over_ranks`) and leases
        # the snapshot with them
        del world_size, checkpoint_named
        return bool(self.config.prefix_slots) and self.config.kv_cache is not None

    @property
    def writes_prefix_snapshots(self) -> bool:
        # its own snapshots, which the model's kernels write beside its blocks
        return self.config.caller_snapshots

    @property
    def restores_prefix(self) -> bool:
        return not self.config.prefill_rewrites

    def size_for(self, requests: int) -> None:
        self.config.size_for(requests)

    def capacity_problem(
        self, requests: int, request: ResourceReqConfig | None, axis_sizes: Sequence[Mapping[str, int]] = (),
    ) -> str | None:
        """A request keeps a slot for each label until it is torn down, and offloading frees none."""
        state = self.config
        need = requests * len(state.labels)
        if need <= state.usable_slots:
            return None
        return (
            f"{requests} concurrent requests (max_concurrent_requests) need {need} slots of resources."
            f"{self.resource_key} ({len(state.labels)} per request), which leaves {state.usable_slots} of its "
            f"{state.max_slots} to requests; raise max_slots or lower max_concurrent_requests"
        )

    def apply_yaml_overrides(
        self, max_slots: int | None = None, state_dtype: str | None = None,
        prefix_slots: int | None = None, max_slots_of: str | None = None,
    ):
        """How many slots this deployment gets, or the pool it takes them
        from, the state's dtype, and how many snapshots it keeps for prefix
        reuse. A ``max_slots`` here wins over ``max_slots_of``.

        Block shapes are the model's and not tunable. The dtype trades
        accumulated precision against bandwidth and decides which kernels the
        backend can reach.
        """
        if max_slots_of is not None:
            self.config.max_slots_of = max_slots_of
        if max_slots is not None:
            self.config.max_slots, self.config.max_slots_of = max_slots, None
        if prefix_slots is not None:
            self.config.prefix_slots = prefix_slots
        self.config.check_slots()
        if state_dtype is not None:
            dtype = parse_yaml_dtype(state_dtype)
            # the recurrent state: DeltaNet's "state", Mamba2's "ssm"
            name = next((n for n in STATE_BLOCKS if n in self.config.blocks), None)
            if name is None:
                raise ValueError(
                    "state_dtype was set but this pool has no state block "
                    f"({' or '.join(map(repr, STATE_BLOCKS))}); it has {sorted(self.config.blocks)}"
                )
            self.config.blocks[name] = replace(self.config.blocks[name], dtype=dtype)


@dataclass(frozen=True)
class RecurrentStep(ResourceStep):
    """One step's work against the pool.

    No ``commit`` flag, unlike ``KVStep``: a backend writes the pool in place,
    so a non-committing reader needs two labels, reading one and writing another.

    Forks mirror ``KVStep``'s: ``(from_label, to_label)`` pairs, reserved at
    admit and copied at plan (pre) or commit (post).
    """

    pre_forks: tuple[tuple[str, str], ...] = ()
    post_forks: tuple[tuple[str, str], ...] = ()
    # the rows the forks apply to; None is every row (as KVStep.fork_rids)
    fork_rids: frozenset | None = None
