"""What a model declares about the state it keeps between steps.

Declarations are values: mappings are read-only, sets are frozensets, and everything hashes.

A node may also keep a session store: values one request leaves for a later request that names the same session. It is
keyed by the client's session id, held in the node's process, bounded by count and by idle time, and an entry is pinned
while a request uses it. Nothing else outlives a request. A lost entry is refused once, at the resuming request's first
step, and a request naming a session (`Model.session_affinity`) routes deterministically within the node's routing unit
and is refused when that node spans more than one distinct routing unit.
"""

from collections.abc import Iterator, Mapping
from dataclasses import KW_ONLY, dataclass
from typing import ClassVar, Literal, NamedTuple, get_args, get_origin

import torch

from mstar.engine.resources.attn.config import SP_EXCHANGES
from mstar.engine.resources.kv.config import Span
from mstar.engine.resources.kv.format import PLAIN_FORMATS, KVFormatName, require_formats
from mstar.engine.resources.position.config import LongRoPE
from mstar.engine.resources.step import Segment


class FrozenMap(Mapping):
    """A read-only copy of a mapping, in its order, that hashes, which `MappingProxyType` doesn't."""

    __slots__ = ("_items",)

    def __init__(self, items=()):
        self._items = dict(items)

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self) -> Iterator:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(frozenset(self._items.items()))

    def __repr__(self) -> str:
        return f"FrozenMap({self._items!r})"


EMPTY = FrozenMap()


def _is_positive(value) -> bool:
    return type(value) is int and value >= 1


def _is_host_type(kind) -> bool:
    if get_origin(kind) is tuple:
        return all(arg is Ellipsis or _is_host_type(arg) for arg in get_args(kind))
    return kind in (int, float, bool, str, bytes)


@dataclass(frozen=True)
class Size:
    """An axis each request sets: ``scale`` times its size ``name``, from the request's `Layout.sizes`."""

    name: str
    _: KW_ONLY
    scale: int = 1

    def __post_init__(self):
        if not _is_positive(self.scale):
            raise ValueError(f"Size.scale must be a positive int, got {self.scale!r}")


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int | Size, ...]    # global, before sharding; () is one scalar per entry; a `Size` in a sized Value
    _: KW_ONLY
    dtype: torch.dtype | None    # math dtype, None is the engine's compute dtype
    shard: int | None = None     # axis split across TP ranks, None is replicated


@dataclass(frozen=True)
class Entry:
    tensors: Mapping[str, TensorType]
    _: KW_ONLY
    host: Mapping[str, type] = EMPTY    # int, float, bool, str, bytes, or tuples of these

    def __post_init__(self):
        object.__setattr__(self, "tensors", FrozenMap(self.tensors))
        object.__setattr__(self, "host", FrozenMap(self.host))


def KVEntry(*, heads: int, head_dim: int, dtype: torch.dtype | None = None) -> Entry:
    """One token's keys and values, each of shape (``heads``, ``head_dim``) and sharded on its heads."""
    t = TensorType((heads, head_dim), dtype=dtype, shard=0)
    return Entry({"k": t, "v": t})


def LatentEntry(*, rank: int, rope_dim: int, dtype: torch.dtype | None = None) -> Entry:
    """One token's MLA latent: ``ckv`` of ``rank`` entries and, with ``rope_dim`` above 0, the decoupled RoPE key
    ``kpe``, both in ``dtype``. Every query head reads both, so neither is sharded."""
    if not _is_positive(rank):
        raise ValueError(f"LatentEntry.rank must be a positive int, got {rank!r}")
    if not (type(rope_dim) is int and rope_dim >= 0):
        raise ValueError(f"LatentEntry.rope_dim must be an int >= 0, got {rope_dim!r}")
    tensors = {"ckv": TensorType((rank,), dtype=dtype)}
    if rope_dim:
        tensors["kpe"] = TensorType((rope_dim,), dtype=dtype)
    return Entry(tensors)


class Mask:
    """Which entries a read at log position q sees. An entry's index is its log position."""

    # whether what a read sees depends on its query's log position, which another array's queries don't carry here
    uses_query_position: ClassVar[bool]
    # whether a read sees a row's adds of each step as a whole, so splitting them across steps changes what it sees
    sees_step_whole: ClassVar[bool]

    def split_step_change(self) -> str:
        """What splitting a row's adds across steps changes for a read through a mask that `sees_step_whole`."""
        return f"{type(self).__name__} sees each step's adds as a whole"


@dataclass(frozen=True)
class Causal(Mask):
    """Sees {k : k <= q}."""

    uses_query_position = True
    sees_step_whole = False


@dataclass(frozen=True)
class Window(Mask):
    """Sees {k : q - size < k <= q}. On a bounded array, a read through `Attend` may pass ``distance_bias``, (rows,
    q_heads, T, size), whose entry d is added to the score of the key at distance d before the op's scale; on a paged
    array the `Attend` declares a bias instead (`Attend.position_bias`), added after it."""

    uses_query_position = True
    sees_step_whole = False

    size: int


@dataclass(frozen=True)
class Block(Mask):
    """Sees the entries of q's own segment in this step, on an array with ``max_len`` 0."""

    uses_query_position = False
    sees_step_whole = True


@dataclass(frozen=True)
class Bidirectional(Mask):
    """Sees {k : k < n}, where n is the length of q's row on this array after this layer's latest add: every entry the
    row keeps and every entry this step adds for it. For a read with ``queries``, q's row is the row paired with q's
    segment, on this array's label. It uses no query position. On an array that keeps entries; ``Block`` is the
    within-step form.

    With ``kept_window``, the entries the row kept before this step are cut to the first ``sink`` and the last
    ``window`` of them, sizes the request's layout gives per read in ``Layout.kept_windows``, or on an unbounded array
    ``Array.kept_windows`` grown by the length of the row's start. There the read takes ``distance_bias``, (rows,
    q_heads, T, R), whose entry d + T - 1 adds to the score of the key at distance d, negative for the step's later
    entries. With ``last_first`` each step's adds join the kept entries last-first, so a cut keeps the entries a step
    adds first the longest; the mask ignores their order, which shows only in what the window keeps.

    With ``whole_pages`` too, the cut falls on the pages the array is stored in. The row loses whole pages from the
    first one past ``sink``, while more than ``window`` entries would stay behind ``sink``, and sees every entry it
    still holds: under a page more than ``window`` in all. The entries that share the last page of ``sink`` are never
    lost and count among them, so the latest entries it sees can fall that many short of ``window``."""

    uses_query_position = False
    sees_step_whole = True

    _: KW_ONLY
    kept_window: bool = False
    whole_pages: bool = False
    last_first: bool = False

    def __post_init__(self):
        for name in ("kept_window", "whole_pages", "last_first"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Bidirectional.{name} must be a bool, got {getattr(self, name)!r}")
        if self.whole_pages and not self.kept_window:
            raise ValueError("Bidirectional.whole_pages cuts a kept window, and kept_window is False")
        if self.last_first and not self.kept_window:
            raise ValueError("Bidirectional.last_first orders what a kept window cuts, and kept_window is False")


@dataclass(frozen=True)
class DraftBlock(Mask):
    """Sees {k : k < n - hide_last} (and, with ``window``, {k : n - hide_last - window <= k < n - hide_last}), where
    n is the length of q's row on this array after this layer's latest add: every entry the row keeps (its last
    ``window`` of them), and this step's adds but their last ``hide_last``, both ways. A block drafter's mask: its
    block of mask tokens sees itself whole, every query the same entries, and the last ``hide_last`` rows only pad
    the block to the step's span. Each row's step adds at least ``hide_last`` entries, and the row sees at least
    one."""

    uses_query_position = False
    sees_step_whole = True

    _: KW_ONLY
    hide_last: int
    window: int | None = None

    def __post_init__(self):
        if self.window is not None and not _is_positive(self.window):
            raise ValueError(f"DraftBlock.window must be None or a positive int, got {self.window!r}")
        if self.window is None:
            if not _is_positive(self.hide_last):
                raise ValueError(f"DraftBlock.hide_last must be a positive int, got {self.hide_last!r}; with none "
                                 "hidden it sees what Bidirectional() sees, so declare that")
        elif type(self.hide_last) is not int or self.hide_last < 0:
            raise ValueError(f"DraftBlock.hide_last must be an int >= 0, got {self.hide_last!r}")
        elif self.hide_last >= self.window:
            raise ValueError(f"DraftBlock.window ({self.window}) must be greater than hide_last ({self.hide_last})")


@dataclass(frozen=True)
class FrameWindow(Mask):
    """Frames are runs of ``tokens`` entries, and q is in frame f = q // ``tokens``. Sees every entry of frame f, and of
    each earlier frame g with f - g < ``frames`` and g a multiple of ``stride``."""

    uses_query_position = True
    sees_step_whole = True

    tokens: int
    _: KW_ONLY
    frames: int
    stride: int = 1

    def __post_init__(self):
        for name in ("tokens", "frames", "stride"):
            if not _is_positive(getattr(self, name)):
                raise ValueError(f"FrameWindow.{name} must be a positive int, got {getattr(self, name)!r}")
        if self.frames % self.stride:
            raise ValueError(f"FrameWindow.frames must be a multiple of stride {self.stride}, got {self.frames}")

    def split_step_change(self) -> str:
        return "A step boundary inside a frame cuts what the frame's queries see"


@dataclass(frozen=True)
class BlockCausal(Mask):
    """Blocks are runs of ``size`` entries from the row's first, and q is in block b = q // ``size``. Sees every entry
    of blocks 0 to b. On an array with ``max_len`` 0, q's row is its segment in this step."""

    uses_query_position = True
    sees_step_whole = True

    size: int

    def __post_init__(self):
        if not _is_positive(self.size):
            raise ValueError(f"BlockCausal.size must be a positive int, got {self.size!r}")

    def split_step_change(self) -> str:
        return "A step boundary inside a block cuts what the block's queries see"


@dataclass(frozen=True)
class Selected(Mask):
    """Sees the positions ``selected`` picks for q's row that are at most q. ``selected`` is what the `TopK` or
    `KPoolTopK` read of the array ``of`` names returned, (tokens, n) int32, -1 where a row picks fewer than n, and no
    position twice in a row; with ``selected`` None it sees what `Causal` sees. The picks are opaque: only this read
    interprets them, so the model passes them through unchanged. The array ``of`` names holds an entry at each of this
    array's positions."""

    uses_query_position = True
    sees_step_whole = False

    of: str

    def __post_init__(self):
        if not (isinstance(self.of, str) and self.of):
            raise ValueError(f"Selected.of must be a non-empty str, got {self.of!r}")


class Op:
    """A kernel the engine plans before the step and runs on an array's entries.

    ``reads`` and ``writes`` name the entry fields it reads and overwrites in place, ``adds`` the fields of the entries
    it appends, and ``mutates`` the arguments of its call that it changes in place.
    """

    reads: ClassVar[tuple[str, ...]] = ()
    writes: ClassVar[tuple[str, ...]] = ()
    adds: ClassVar[tuple[str, ...]] = ()
    mutates: ClassVar[tuple[str, ...]] = ()

    def check(self, where: str, entry: Entry) -> None:
        """Raise if the kernel can't run as configured on ``entry``, in a message that opens with ``where``. ``entry``
        holds every field the op names."""


@dataclass(frozen=True)
class Attend(Op):
    """Attention with the model's query heads. With ``position_bias=E``, each read also passes a learned relative
    position, ``bias_logits``: the score of the key at distance d (the query's position minus the key's) gains its
    bias after ``scale``, for d < E, and nothing past. The bias comes sheared as tml-fa4 reads it, (tokens + 128,
    q_heads, E + 256), distance d of token t at column ``bias_columns(t) - d``
    (`mstar.engine.resources.attn.rel_bias_reference.bias_columns`), from the rows the step's read attends
    (`read_rows`). With ``sinks``, each read passes ``sinks``, (tokens, q_heads): one more logit per query that joins
    the softmax and weighs no value. With ``gate`` too, each read passes ``gate``, (tokens, q_heads * v's head_dim),
    and returns ``out * sigmoid(gate)``, rounded once. Each runs only on an array that keeps entries in pages, through
    `Causal` or `Window`."""

    reads = ("k", "v")
    q_heads: int    # a multiple of the heads of the entry's k and v
    _: KW_ONLY
    scale: float | None = None    # the softmax scale; None: head_dim ** -0.5
    position_bias: int | None = None    # the distances each read's bias spans; None: no bias
    sinks: bool = False    # each read passes a sink logit per query and head
    gate: bool = False    # with sinks: each read passes an output gate logit per query channel

    def check(self, where: str, entry: Entry) -> None:
        if not _is_positive(self.q_heads):
            raise ValueError(f"{where}.q_heads must be a positive int, got {self.q_heads!r}")
        if self.scale is not None and not (type(self.scale) in (int, float) and self.scale > 0):
            raise ValueError(f"{where}.scale must be None or a positive number, got {self.scale!r}")
        if self.position_bias is not None and not _is_positive(self.position_bias):
            raise ValueError(f"{where}.position_bias must be None or the distances, a positive int, got "
                             f"{self.position_bias!r}")
        if type(self.sinks) is not bool:
            raise ValueError(f"{where}.sinks must be a bool, got {self.sinks!r}")
        if type(self.gate) is not bool or (self.gate and not self.sinks):
            raise ValueError(f"{where}.gate must be a bool, and True only with sinks (the kernels apply both in one "
                             f"epilogue), got gate={self.gate!r} with sinks={self.sinks!r}")
        k, v = entry.tensors["k"], entry.tensors["v"]
        if len(k.shape) != 2 or len(v.shape) != 2 or k.shape[0] != v.shape[0]:
            raise ValueError(f"{where}: Attend needs entry fields k (h, d_k) and v (h, d_v)")
        if k.dtype != v.dtype or k.shard != v.shard or k.shard not in (0, None):
            raise ValueError(f"{where}: Attend needs k and v of one dtype and one shard, 0 or None; "
                             f"got {k.dtype}, {v.dtype} and {k.shard}, {v.shard}")
        if self.q_heads % k.shape[0]:
            raise ValueError(f"{where}: q_heads {self.q_heads} is not a multiple of k's {k.shape[0]} heads")

    @property
    def read_args(self) -> frozenset[str]:
        """The arguments beyond ``q`` that each read through this op passes."""
        return frozenset(({"bias_logits"} if self.position_bias is not None else set())
                         | ({"sinks"} if self.sinks else set()) | ({"gate"} if self.gate else set()))


@dataclass(frozen=True, kw_only=True)
class CausalConv(Op):
    reads = ("conv",)
    writes = ("conv",)
    activation: Literal["silu"] | None = "silu"

    def check(self, where: str, entry: Entry) -> None:
        if len(entry.tensors["conv"].shape) != 2:
            raise ValueError(f"{where}: CausalConv needs entry field conv of shape (channels, kernel - 1)")


@dataclass(frozen=True, kw_only=True)
class GatedDeltaNet(Op):
    reads = ("state",)
    writes = ("state",)
    qk_l2norm: bool = True
    scale: float | None = None    # None: head_k_dim ** -0.5

    def check(self, where: str, entry: Entry) -> None:
        if len(entry.tensors["state"].shape) != 3:
            raise ValueError(f"{where}: GatedDeltaNet needs entry field state of shape (h_v, d_k, d_v)")


@dataclass(frozen=True)
class LatentAttend(Op):
    """Absorbed multi-head latent attention. Head h scores a reached entry by ``q[h] . ckv`` plus ``q_pe[h] . kpe``,
    times ``scale``, and returns the softmax-weighted sum of ``ckv``, (tokens, q_heads, rank). It reads ``kpe`` where
    the entry has it. The caller folds the key up-projection into ``q`` and applies the value up-projection to the
    result."""

    # the field every latent entry holds
    reads = ("ckv",)
    q_heads: int
    _: KW_ONLY
    scale: float    # the original query-key head dim's, which the absorbed width doesn't give

    def check(self, where: str, entry: Entry) -> None:
        if not _is_positive(self.q_heads):
            raise ValueError(f"{where}.q_heads must be a positive int, got {self.q_heads!r}")
        if not (isinstance(self.scale, float) and self.scale > 0):
            raise ValueError(f"{where}.scale must be a positive float, got {self.scale!r}")
        ckv, kpe = entry.tensors["ckv"], entry.tensors.get("kpe")
        for name, tensor in (("ckv", ckv), ("kpe", kpe)):
            if tensor is not None and (len(tensor.shape) != 1 or tensor.shard is not None):
                raise ValueError(f"{where}: LatentAttend needs entry field {name} 1-D and unsharded, since every query "
                                 f"head reads it, and it is {tensor.shape} with shard {tensor.shard}")
        if kpe is not None and kpe.dtype != ckv.dtype:
            raise ValueError(f"{where}: LatentAttend needs ckv and kpe of one dtype, and they are {ckv.dtype} and "
                             f"{kpe.dtype}")


@dataclass(frozen=True)
class TopK(Op):
    """DSA's indexer. Query row t scores each reached entry by the sum over heads h of ``weights[t, h] * relu(q[t, h] .
    k)``, in fp32, and picks its ``count`` best, (tokens, count) int32, ties to the earlier position, -1 past the
    entries it reaches. The picks are opaque, the input of the `Selected` read that names this array. ``q`` is (tokens,
    heads, head_dim), ``weights`` (tokens, heads). Another score is another op."""

    reads = ("k",)
    count: int
    _: KW_ONLY
    heads: int

    def check(self, where: str, entry: Entry) -> None:
        for name in ("count", "heads"):
            if not _is_positive(getattr(self, name)):
                raise ValueError(f"{where}.{name} must be a positive int, got {getattr(self, name)!r}")
        k = entry.tensors["k"]
        if len(k.shape) != 1 or k.shard is not None:
            raise ValueError(f"{where}: TopK needs entry field k 1-D and unsharded, since every head scores it, and it "
                             f"is {k.shape} with shard {k.shard}")


@dataclass(frozen=True)
class KPoolTopK(Op):
    """GLM-5.3's k-pool indexer, which scores pools of ``pool`` consecutive entries from position 0. A complete pool's
    key is the sum of its members' ``k`` weighted, per channel, by the softmax over the members of their ``gate`` plus
    the layer's ``prior``, a learned (pool, head_dim) tensor `add` takes beside the entry's fields, as `read` takes
    ``weights``, the softmax in fp32. Query row t scores each complete pool it reaches by the sum over heads h of
    ``weights[t, h] * relu(q[t, h] . key)``, in fp32, keeps its ``count // pool`` best, ties to the earlier pool, and
    picks their members, then the entries of the incomplete pool it ends in, which it always picks. A row that reaches
    no more than ``count // pool`` complete pools picks every entry it reaches. ``q`` is (tokens, heads, head_dim),
    ``weights`` (tokens, heads).

    The read returns (tokens, count + pool - 1) int32 picks, -1 past each row's, opaque like `TopK`'s: the input of the
    `Selected` read that names this array."""

    reads = ("k", "gate")
    count: int
    _: KW_ONLY
    heads: int
    pool: int

    def check(self, where: str, entry: Entry) -> None:
        for name in ("count", "heads"):
            if not _is_positive(getattr(self, name)):
                raise ValueError(f"{where}.{name} must be a positive int, got {getattr(self, name)!r}")
        if not _is_positive(self.pool) or self.pool < 2:
            raise ValueError(f"{where}.pool must be an int of at least 2, since a pool of 1 scores each entry's own "
                             f"key, which is TopK; got {self.pool!r}")
        if self.count % self.pool:
            raise ValueError(f"{where}.count {self.count} must be a multiple of pool {self.pool}, since it picks whole "
                             "pools")
        k, gate = entry.tensors["k"], entry.tensors["gate"]
        for name, tensor in (("k", k), ("gate", gate)):
            if len(tensor.shape) != 1 or tensor.shard is not None:
                raise ValueError(f"{where}: KPoolTopK needs entry field {name} 1-D and unsharded, since every head "
                                 f"scores the pools, and it is {tensor.shape} with shard {tensor.shard}")
        if gate.shape != k.shape or gate.dtype != k.dtype:
            raise ValueError(f"{where}: KPoolTopK needs gate of k's shape and dtype, one weight per channel, and they "
                             f"are {gate.shape} {gate.dtype} and {k.shape} {k.dtype}")


@dataclass(frozen=True, kw_only=True)
class KimiDelta(Op):
    """Kimi delta attention over each row's ``conv`` window, (3 * heads * head_dim, kernel - 1), and ``state``, (heads,
    d_k, d_v) with both of head_dim, as one update: the causal conv of the step's q, k and v, the delta rule with a
    per-channel forget gate ``lower_bound * sigmoid(...)``, and, unless ``full_rank_gate``, the output gate and its
    RMSNorm."""

    reads = ("conv", "state")
    writes = ("conv", "state")
    lower_bound: float
    full_rank_gate: bool = False    # the output gate is one full-rank projection, which the caller applies

    def check(self, where: str, entry: Entry) -> None:
        if not (type(self.lower_bound) is float and self.lower_bound < 0):
            raise ValueError(f"{where}.lower_bound must be a negative float, got {self.lower_bound!r}")
        conv, state = entry.tensors["conv"].shape, entry.tensors["state"].shape
        if len(conv) != 2 or len(state) != 3 or state[1] != state[2]:
            raise ValueError(f"{where}: KimiDelta needs entry fields conv (channels, kernel - 1) and state (h, d, d)")
        if conv[0] != 3 * state[0] * state[1]:
            raise ValueError(f"{where}: KimiDelta's conv runs over q, k and v, so its channels must be 3 * "
                             f"{state[0]} * {state[1]}, and they are {conv[0]}")


@dataclass(frozen=True, kw_only=True, eq=False)
class KimiDeltaWeights:
    """One layer's weights for `kimi_delta`, on this rank. Under ``full_rank_gate`` the caller applies the output gate
    and its norm, and ``g_b`` and ``norm_weight`` are None."""

    conv: torch.Tensor      # (3 * heads * head_dim, kernel): q | k | v
    a_log: torch.Tensor     # (heads,) fp32
    dt_bias: torch.Tensor   # (heads * head_dim,) fp32
    f_b: torch.Tensor       # the forget gate's up-projection, (heads * head_dim, head_dim)
    g_b: torch.Tensor | None = None
    norm_weight: torch.Tensor | None = None
    norm_eps: float = 1e-5


@dataclass(frozen=True, kw_only=True)
class Mamba2(Op):
    """Mamba-2's SSD recurrence over each row's ``ssm`` state, (heads, head_dim, state_size), updated in place. Its
    conv is a separate `CausalConv` update on the same Value."""

    reads = ("ssm",)
    writes = ("ssm",)
    time_step_limit: tuple[float, float] = (0.0, float("inf"))    # dt's clamp after softplus, HF's time_step_limit

    def check(self, where: str, entry: Entry) -> None:
        if len(entry.tensors["ssm"].shape) != 3:
            raise ValueError(f"{where}: Mamba2 needs entry field ssm of shape (heads, head_dim, state_size)")
        limit = self.time_step_limit
        if not (type(limit) is tuple and len(limit) == 2 and all(type(t) in (int, float) for t in limit)
                and 0.0 <= limit[0] < limit[1]):
            raise ValueError(f"{where}.time_step_limit must be a tuple (low, high) with 0 <= low < high, got {limit!r}")


@dataclass(frozen=True, kw_only=True)
class ShortConv(Op):
    """A short causal convolution of ``kernel`` taps whose inputs a row keeps by position: ``conv``, (heads, ring,
    width), holds the input at position p in entry ``p % ring``, its channels head-major. The caller's kernels write
    each token's input at its position and read the ``kernel - 1`` before it there (vLLM's conv-state cache layout,
    one cache block per row), in place using the ring addressing `short_conv_address` computes (`short_conv`,
    `short_conv_store_tail`).

    Nothing settles a verify step: a rejected token's entry lies past the row's length, where the next step writes
    before any read. So ``ring`` must hold a verify block and the taps before it, ``verify_span + kernel - 1``
    entries, or a block's writes would land on the taps it reads.

    ``writes_snapshots``: `short_conv_address` includes the prefix snapshot targets a prompt step keeps in its
    ``tail``, so the pool keeps them, keyed by the pages of the paged array on its nodes, and a prefix hit restores
    the ring. Off, the pool keeps none, needs no paged array, and a prefix cache on its nodes stays shut."""

    reads = ("conv",)
    writes = ("conv",)
    kernel: int
    writes_snapshots: bool = False

    def check(self, where: str, entry: Entry) -> None:
        if not (_is_positive(self.kernel) and self.kernel >= 2):
            raise ValueError(f"{where}.kernel must be an int >= 2, got {self.kernel!r}")
        if type(self.writes_snapshots) is not bool:
            raise ValueError(f"{where}.writes_snapshots must be a bool, got {self.writes_snapshots!r}")
        if len(entry.tensors["conv"].shape) != 3:
            raise ValueError(f"{where}: ShortConv needs entry field conv of shape (heads, ring, width), got "
                             f"{entry.tensors['conv'].shape}")


@dataclass(frozen=True, kw_only=True)
class Read:
    """A view of the entries a row has kept. ``mask`` says which entries each query can still reach, so the engine
    can free the rest and tell when two requests can share a prefix. A read leaves the entries as they were."""

    mask: Mask
    op: Op | None = None
    layers: frozenset[int] | None = None    # None: all of the array's layers
    walks: frozenset[str] | None = None     # None: all walks
    queries: str | None = None              # the array whose segments lay out the queries; None: this array
    # queries may come as (tokens, heads, head_dim). False: only as (rows, T, heads, head_dim), each row's span first
    # and the rest of its T padding.
    packed: bool = True
    segmented: bool = False                 # a request's segments lie end to end in one row
    # Reads only this step's scratch adds (`add(..., keep=False)`) beside the entries the row keeps, and nothing it
    # returns feeds an add the step keeps: a drafter's read, which a verifying array may then see the step whole
    # through. The handle refuses a read of a layer whose latest add in the step isn't scratch; the rest is the model's.
    scratch_only: bool = False

    def __post_init__(self):
        if not isinstance(self.mask, Mask):
            raise ValueError(f"Read.mask must be a Mask, got {self.mask!r}")
        if type(self.scratch_only) is not bool:
            raise ValueError(f"Read.scratch_only must be a bool, got {self.scratch_only!r}")
        unset = [name for name in Mask.__annotations__ if not hasattr(type(self.mask), name)]
        if unset:
            raise ValueError(f"Read.mask: {type(self.mask).__name__} leaves {unset} unset, which every mask declares")
        if not (self.op is None or isinstance(self.op, Op)):
            raise ValueError(f"Read.op must be None or an Op, got {self.op!r}")
        if self.op is not None and (self.op.writes or self.op.adds):
            raise ValueError(f"Read.op: a read changes no field, and {type(self.op).__name__} writes "
                             f"{list(self.op.writes)} and adds {list(self.op.adds)}")
        if self.segmented and (self.packed or self.queries is not None or not isinstance(self.mask, Block)):
            raise ValueError(f"Read.segmented lays a request's segments end to end in one row, which takes Block(), "
                             f"packed=False and no queries, and got mask={self.mask!r}, packed={self.packed}, "
                             f"queries={self.queries!r}")
        for name in ("layers", "walks"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, frozenset(getattr(self, name)))


@dataclass(frozen=True, kw_only=True)
class Rope:
    theta: float = 10000.0
    rotary_dim: int | None = None              # None: head_dim
    interleave: bool = False
    scale: float = 1.0
    # Llama 3.1 scaling: all three or none
    low_freq_factor: float | None = None
    high_freq_factor: float | None = None
    old_context_len: int | None = None
    dtype: torch.dtype | None = None           # None: q's
    table_dtype: torch.dtype | None = None     # None: angles in the kernel
    longrope: LongRoPE | None = None           # None: one table for every request

    def __post_init__(self):
        llama31 = (self.low_freq_factor, self.high_freq_factor, self.old_context_len)
        if self.longrope is not None and (self.scale != 1.0 or any(f is not None for f in llama31)):
            raise ValueError(
                f"Rope.longrope divides the frequencies by its own factors, so it takes scale 1.0 and no Llama 3.1 "
                f"factors, and got scale={self.scale}, (low_freq_factor, high_freq_factor, old_context_len)={llama31}"
            )
        factors = None if self.longrope is None else len(self.longrope.short_factor)
        if factors is not None and self.rotary_dim is not None and factors != self.rotary_dim // 2:
            raise ValueError(
                f"Rope.longrope needs {self.rotary_dim // 2} factors per set for rotary_dim {self.rotary_dim}, "
                f"and got {factors}"
            )


@dataclass(frozen=True, kw_only=True)
class Positions:
    """Each row's position on the array, which the model rotates or embeds its next tokens at. It reads no entries,
    and it lives on the host and moves when a step is planned: by the row's span, by ``ArrayStep.advance`` or by
    ``ArrayStep.position_ids``, and back by a verify step's settle. It forks and takes prefix hits with its array."""

    rope: Rope | None = None    # None: a counter only


@dataclass(frozen=True)
class Array:
    """Per request, per label and per declared layer, entries at log positions 0 to n - 1, with n <= ``max_len``.

    An append-only array only grows, and a rewritable one also takes writes in place. All layers of an array have
    the same length at the end of every step. ``nodes`` lists who may touch the array, and the engine places it.
    ``updates`` are kernels that replace a Value's entry with its next version. The version they overwrite is gone,
    so prefix caching and undo save a copy before one runs.
    With ``max_len`` 0 an array keeps nothing between steps, so every add is scratch, and one with no reads only lays
    out the queries of a read that names it.
    With ``max_len`` None the log has no bound, and the engine keeps what the reads can still reach. Its rows may begin
    from starts the handle holds (`set_starts`), entries kept once and read where they live, of the lengths
    ``start_lengths`` allows, and each step names each row's (`ArrayStep.starts`).
    A Value with ``largest`` is sized: its fields' `Size` axes take each request's sizes from its layout, and the
    engine holds each request's tensors from admission to its end. A request whose fields take more bytes than at
    ``largest`` is refused at intake, whatever each size is.
    An append-only array whose entry at a position is computed from the tokens up to ``lookahead`` positions past it,
    as a layer that embeds the next token beside its own position's hidden state is (EAGLE-3, MTP), declares that. Its
    pool names each cached page by the key through the last token the page's entries read, so a prefix hit takes a
    page only from a request whose tokens agree that far, and a page whose entries read past its prompt is never
    shared. Its keys stop at the prompt. An array that verifies and keys its prompt declares it, 0 included, since the
    layers that read ahead are drafters', which join a verifying array.
    A Value with ``prefill_rewrites`` is written whole by the step that ends each prompt, before any step reads it, as
    MTP's draft seed is. A prefix hit skips only steps before that one, so it needs nothing of the Value restored, and
    the prefix caches on its nodes can open beside it.
    """

    name: str
    _: KW_ONLY
    nodes: frozenset[str]
    layers: frozenset[int]
    entry: Entry
    max_len: int | None
    reads: Mapping[str, Read] = EMPTY    # empty: read whole, or with max_len 0 only lay out another read's queries
    updates: Mapping[str, Op] = EMPTY
    rewritable: bool = False
    labels: frozenset[str] = frozenset({"main"})
    positions: Positions | None = None
    start_lengths: range | None = None                 # with max_len None: the lengths a row's start may have
    kept_windows: Mapping[str, "KeptWindow"] = EMPTY   # with max_len None: by read key, each kept window's base
    verify_span: int = 1    # the most entries one verify step adds per row (1: no verify step)
    # A final verify may write temporary entries beyond max_len. Only for models whose positions support it.
    verify_past_end: bool = False
    largest: Mapping[str, int] = EMPTY    # a sized Value: the sizes of the request whose fields take the most bytes
    lookahead: int | None = None    # how far past its own position an entry reads tokens (None: undeclared, as 0)
    prefill_rewrites: bool = False    # a Value each prompt's last step writes whole before any read of it

    def __post_init__(self):
        object.__setattr__(self, "largest", FrozenMap(self.largest))
        object.__setattr__(self, "nodes", frozenset(self.nodes))
        object.__setattr__(self, "layers", frozenset(self.layers))
        object.__setattr__(self, "labels", frozenset(self.labels))
        object.__setattr__(self, "reads", FrozenMap(self.reads))
        object.__setattr__(self, "updates", FrozenMap(self.updates))
        object.__setattr__(self, "kept_windows", FrozenMap(self.kept_windows))
        where = f"Array {self.name!r}"
        if not self.nodes:
            raise ValueError(f"{where}.nodes must be non-empty")
        if not all(type(layer) is int and layer >= 0 for layer in self.layers):
            raise ValueError(f"{where}.layers must be ints >= 0, got {sorted(self.layers, key=repr)}")
        if not self.layers and not is_value(self):
            raise ValueError(f"{where}.layers is empty, and only a Value may declare no layers")
        if not self.labels:
            raise ValueError(f"{where}.labels must be non-empty")
        if not (self.max_len is None or type(self.max_len) is int and self.max_len >= 0):
            raise ValueError(f"{where}.max_len must be None or an int >= 0, got {self.max_len!r}")
        if not _is_positive(self.verify_span):
            raise ValueError(f"{where}.verify_span must be a positive int, got {self.verify_span!r}")
        if self.verify_span > 1 and self.max_len == 0:
            raise ValueError(f"{where}.verify_span: max_len 0 keeps nothing for a verify step to settle")
        if self.verify_past_end and (self.verify_span == 1 or self.rewritable or not self.max_len):
            raise ValueError(f"{where}.verify_past_end needs a bounded, append-only array that verifies")
        if not (self.lookahead is None or type(self.lookahead) is int and self.lookahead >= 0):
            raise ValueError(f"{where}.lookahead must be None or an int >= 0, got {self.lookahead!r}")
        if self.lookahead and (self.rewritable or self.max_len == 0):
            raise ValueError(f"{where}.lookahead: only an append-only array that keeps its entries has prefix pages")
        self._check_entry()
        self._check_starts()
        self._check_prefill_rewrites()
        for key, read in self.reads.items():
            self._check_read(key, read)
        for key, update in self.updates.items():
            self._check_update(key, update)

    def _check_entry(self) -> None:
        # a layer reads nothing from an array with no layers and no reads, so an axis may be 0
        least = 1 if self.layers or self.reads else 0
        for name, tensor in self.entry.tensors.items():
            where = f"Array {self.name!r}.entry.tensors[{name!r}]"
            if not (isinstance(tensor.shape, tuple) and all(
                (type(axis) is int and axis >= least) or isinstance(axis, Size) for axis in tensor.shape
            )):
                raise ValueError(f"{where}.shape must be a tuple of ints >= {least}, got {tensor.shape!r}")
            if tensor.shard is not None and not (type(tensor.shard) is int and 0 <= tensor.shard < len(tensor.shape)):
                raise ValueError(f"{where}.shard must be None or an axis of shape {tensor.shape}, got {tensor.shard!r}")
        self._check_sizes()
        if self.entry.host and not is_value(self):
            raise ValueError(f"Array {self.name!r}.entry.host: only a Value (rewritable, max_len 1) holds host fields")
        for name, kind in self.entry.host.items():
            if not _is_host_type(kind):
                raise ValueError(f"Array {self.name!r}.entry.host[{name!r}] must be int, float, bool, str, bytes or a "
                                 f"tuple of these, got {kind!r}")

    def _check_starts(self) -> None:
        where = f"Array {self.name!r}"
        if (self.start_lengths is not None or self.kept_windows) and self.max_len is not None:
            raise ValueError(f"{where}: start_lengths and kept_windows size an unbounded array's kept window, and "
                             f"max_len is {self.max_len}")
        lengths = self.start_lengths
        if lengths is not None and not (isinstance(lengths, range) and lengths.step == 1 and lengths
                                        and lengths.start >= 0):
            raise ValueError(f"{where}.start_lengths must be a non-empty range of step 1 over lengths >= 0, got "
                             f"{lengths!r}")
        for key, kept in self.kept_windows.items():
            if not isinstance(kept, KeptWindow):
                raise ValueError(f"{where}.kept_windows[{key!r}] must be a KeptWindow, got {kept!r}")

    def _check_prefill_rewrites(self) -> None:
        if not self.prefill_rewrites:
            return
        where = f"Array {self.name!r}.prefill_rewrites"
        if not is_value(self):
            raise ValueError(f"{where}: only a Value (rewritable, max_len 1) is written whole in one step")
        if self.updates:
            # a delta rule or a conv continues the version the skipped steps wrote
            raise ValueError(f"{where}: an update reads the version before it, which a prefix hit's skipped steps "
                             f"wrote; {sorted(self.updates)} need it restored")
        if self.largest:
            raise ValueError(f"{where}: a sized Value's store takes no prefix hits yet")

    def _check_read(self, key: str, read: Read) -> None:
        where = f"Array {self.name!r}.reads[{key!r}]"
        if not isinstance(read, Read):
            raise ValueError(f"{where} must be a Read, got {read!r}")
        for name in ("layers", "walks"):
            if getattr(read, name) is not None and not getattr(read, name):
                raise ValueError(f"{where}.{name} must be None or non-empty")
        if read.layers is not None and not read.layers <= self.layers:
            raise ValueError(f"{where}.layers has {sorted(read.layers - self.layers)}, outside the array's layers")
        if isinstance(read.mask, Window) and not _is_positive(read.mask.size):
            raise ValueError(f"{where}.mask.size must be a positive int, got {read.mask.size!r}")
        if read.queries is not None and read.mask.uses_query_position:
            raise ValueError(f"{where}.queries: a read of another array's queries takes a mask that uses no query "
                             f"position, and {type(read.mask).__name__} does")
        if read.queries is not None and read.op is None:
            raise ValueError(f"{where}.queries: a read with no op lays out no queries")
        if read.queries == self.name:
            raise ValueError(f"{where}.queries names this array, and a read without queries lays out its own queries; "
                             "leave it None")
        if read.op is not None:
            self._check_op(f"{where}.op", read.op)

    def _check_sizes(self) -> None:
        where = f"Array {self.name!r}"
        tensors = self.entry.tensors
        named = {axis.name for tensor in tensors.values() for axis in tensor.shape if isinstance(axis, Size)}
        if not self.largest:
            if named:
                raise ValueError(f"{where}.entry.tensors name the sizes {sorted(named)}, and only a Value that "
                                 "declares largest takes a Size axis")
            return
        if not is_value(self):
            raise ValueError(f"{where}.largest: only a Value (rewritable, max_len 1) is sized by its requests")
        if named != self.largest.keys():
            raise ValueError(f"{where}.largest gives {sorted(self.largest)}, and its fields' Size axes name "
                             f"{sorted(named)}")
        if not all(_is_positive(size) for size in self.largest.values()):
            raise ValueError(f"{where}.largest must give positive ints, got {dict(self.largest)}")
        if self.entry.host:
            raise ValueError(f"{where}.entry.host: a sized Value holds tensors only")
        for name, tensor in tensors.items():
            if tensor.dtype is None:
                raise ValueError(f"{where}.entry.tensors[{name!r}].dtype is None, and a sized field's bytes are "
                                 "counted before any worker resolves the compute dtype")
            if tensor.shard is not None:
                raise ValueError(f"{where}.entry.tensors[{name!r}].shard is {tensor.shard}, and the store holds each "
                                 "request's tensors whole, on one rank")

    def _check_update(self, key: str, update: Op) -> None:
        where = f"Array {self.name!r}.updates[{key!r}]"
        if not is_value(self):
            raise ValueError(f"{where}: only a Value (rewritable, max_len 1) takes an update")
        if not isinstance(update, Op):
            raise ValueError(f"{where} must be an Op, got {update!r}")
        if not update.writes or update.adds:
            raise ValueError(f"{where}: an update overwrites fields in place, and {type(update).__name__} writes "
                             f"{list(update.writes)} and adds {list(update.adds)}")
        self._check_op(where, update)

    def _check_op(self, where: str, op: Op) -> None:
        missing = sorted({*op.reads, *op.writes, *op.adds} - self.entry.tensors.keys())
        if missing:
            raise ValueError(f"{where}: {type(op).__name__} needs entry fields {missing}")
        op.check(where, self.entry)


def is_value(array: Array) -> bool:
    return array.rewritable and array.max_len == 1


def read_layers(array: Array, read: Read) -> frozenset[int]:
    """The layers ``read`` reads of ``array``: its own, or all of the array's."""
    return read.layers or array.layers


def Value(name, *, nodes, layers, entry, updates=EMPTY, verify_span=1, largest=EMPTY, prefill_rewrites=False) -> Array:
    """A rewritable array of one entry."""
    return Array(
        name, nodes=nodes, layers=layers, entry=entry, updates=updates, max_len=1, rewritable=True,
        verify_span=verify_span, largest=largest, prefill_rewrites=prefill_rewrites,
    )


@dataclass(frozen=True)
class Sampler:
    name: str
    _: KW_ONLY
    nodes: frozenset[str]
    vocab_size: int
    penalty: bool = True
    min_p: bool = False
    eos_ids: tuple[int, ...] = ()    # the ids min_tokens bars
    draws: int = 1                   # draws in each step that lists it
    repetition_window: int = 0       # the longest repetition_window a request may set
    top_p_first: bool = False        # whether a request may set top_p_first or top_p_min_keep
    verify: int = 0                  # the drafts a `verify` call checks per row; 0: the sampler only samples
    # A verifying sampler's lean capture twin, one per batched capture, serves steps whose rows filter nothing (no
    # top-k, top-p or min-p), greedy or not, and verifies them against each row's temperature softmax; by default it
    # serves steps whose rows all sample greedily, and verifies them by the argmax. One twin can't do both: a model
    # whose requests sample unfiltered by default takes this one, and its greedy steps replay the rejection kernels.
    unfiltered_lean: bool = False

    def __post_init__(self):
        object.__setattr__(self, "nodes", frozenset(self.nodes))
        object.__setattr__(self, "eos_ids", tuple(self.eos_ids))
        if not self.nodes:
            raise ValueError(f"Sampler {self.name!r}.nodes must be non-empty")
        if not (type(self.repetition_window) is int and self.repetition_window >= 0):
            raise ValueError(f"Sampler {self.name!r}.repetition_window must be an int >= 0, got "
                             f"{self.repetition_window!r}")
        if not (type(self.verify) is int and self.verify >= 0):
            raise ValueError(f"Sampler {self.name!r}.verify must be an int >= 0, got {self.verify!r}")
        if self.unfiltered_lean and not self.verify:
            raise ValueError(f"Sampler {self.name!r}.unfiltered_lean is a verifying sampler's lean step; it verifies "
                             "no drafts")
        if self.verify and (self.eos_ids or self.repetition_window):
            # each reads the tokens a row emitted one draw at a time, and a verify draw emits several (its penalty
            # counts the drafts before each row of the block itself, `SamplerResource.verify`)
            raise ValueError(f"Sampler {self.name!r}: a sampler that verifies drafts takes no eos_ids or "
                             f"repetition_window; got eos_ids={self.eos_ids}, "
                             f"repetition_window={self.repetition_window}")


@dataclass(frozen=True)
class SeqShard:
    """A node's steps may split over its SP ranks: per step, the engine decides from the step whether ``labels``'
    tokens split, each rank running the token-local layers on its share, or are copied. A layer stack calls
    `scatter` before and `gather` after; at one SP rank, and on a copied step, both pass their inputs through. Reads
    and updates of the node's arrays exchange what a split step needs by themselves.

    ``labels`` are the labels the shard splits. An array on ``nodes`` opens each of them unless the shard is
    ``independent``, and a step that opens several plans them as one combined label, which the shard's handle
    brackets. The shard cuts a label's tensors as the node's reads take queries on it: packed tokens or a request's
    segments in one row contiguously, rows of one span (``Read.packed`` False, not ``segmented``) each row alike; the
    reads take one of the two. ``walks`` are the walks whose steps may split, as a row's walk (a combined walk splits
    where a walk it combines is listed); None: every walk.
    ``exchange`` is the author's default for how a split step reaches the node's paged attentions, which the
    deployment's ``resources:`` block overrides under the shard's name: ``auto`` (Ulysses over KV stored by head,
    copied over KV stored by position), ``none`` (never split), ``ulysses``, ``all_gather`` or ``ring``.

    ``independent`` declares that no op on ``nodes`` mixes the label's units (a video decoder's clips), so no array
    there opens the label, and the shard lists one label, since no array plans several as one. A split step then
    exchanges none of them, and a rank may get none. The shard splits the segments the node's steps declare, each
    request's units as one row, so the requests of a step hold one count each, which the step's plan checks.
    ``exchange`` is then ``auto`` or ``none``, the switch that stops it splitting.
    """

    name: str
    _: KW_ONLY
    nodes: frozenset[str]
    labels: frozenset[str] = frozenset({"main"})
    walks: frozenset[str] | None = None
    exchange: Literal["auto", "none", "ulysses", "all_gather", "ring"] = "auto"
    independent: bool = False

    def __post_init__(self):
        where = f"SeqShard {self.name!r}"
        # a string would split into characters, which name no label or walk
        for name in ("nodes", "labels", "walks"):
            if isinstance(getattr(self, name), str):
                raise ValueError(f"{where}.{name} must be a collection of names, not a string")
        object.__setattr__(self, "nodes", frozenset(self.nodes))
        object.__setattr__(self, "labels", frozenset(self.labels))
        if self.walks is not None:
            object.__setattr__(self, "walks", frozenset(self.walks))
        for name in ("nodes", "labels", "walks"):
            if getattr(self, name) is not None and not getattr(self, name):
                raise ValueError(f"{where}.{name} must be non-empty")
        if self.exchange not in ("auto", *SP_EXCHANGES):
            raise ValueError(f"{where}.exchange must be one of auto, {', '.join(SP_EXCHANGES)}; got {self.exchange!r}")
        if self.independent and self.exchange not in ("auto", "none"):
            raise ValueError(f"{where}.exchange: an independent shard exchanges nothing, so it takes auto or none, not "
                             f"{self.exchange!r}")
        if self.independent and len(self.labels) > 1:
            raise ValueError(f"{where}.labels: {sorted(self.labels)} are several, and an independent shard's handle "
                             "brackets one, since no array plans several as one")


@dataclass(frozen=True, kw_only=True)
class SampleSettings:
    """A request's settings for one sampler, keyed by the sampler's name in `get_request_resource_configs`."""

    temperature: float = 0.6
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    repetition_window: int = 0
    penalize_prompt: bool = True
    min_tokens: int = 0
    ignore_eos: bool = False
    top_p_first: bool = False
    top_p_min_keep: int = 1
    return_logprobs: bool = False
    logprobs_mode: str = "raw"


@dataclass(frozen=True, kw_only=True)
class Fork:
    src: str
    dst: str
    at: Literal["start", "end"]           # before the step plans or writes, or at commit
    rows: frozenset[int] | None = None    # None: every row

    def __post_init__(self):
        if self.at not in ("start", "end"):
            raise ValueError(f"Fork.at must be 'start' or 'end', got {self.at!r}")


@dataclass(frozen=True, kw_only=True)
class ArrayStep:
    """What one step does to one array, under `SubmoduleStep.state`."""

    segments: tuple[Segment, ...] | None = None    # None: the step's segments
    keep: bool = True                              # False: every add this step is scratch
    forks: tuple[Fork, ...] = ()
    placeholders: frozenset[tuple[int, str]] = frozenset()    # (row, label): holds a place, reads and keeps nothing
    eager_add: bool = False                        # this step's calls on the array run outside the captured graph
    fixed_layout: bool = False                     # replays of its capture bucket plan the capture's layout
    advance: tuple[int, ...] | None = None         # positions per row; None: the span
    position_ids: torch.Tensor | None = None       # explicit ids, (tokens,) in segment order
    host: Mapping[tuple[int, str, int], Mapping[str, object]] = EMPTY    # (row, label, layer) -> fields, at commit
    starts: Mapping[int, int] = EMPTY              # row -> the index of the start it begins from
    verify: bool = False                           # each row's adds are a verify block, which `settle` cuts


@dataclass(frozen=True, kw_only=True)
class SampleStep:
    """What one step does with one sampler, under `SubmoduleStep.state`."""

    apply_penalty: bool = True
    apply_filters: bool = True
    prompt_tokens: Mapping[int, torch.Tensor] = EMPTY    # row -> ids the penalty counts
    kept_rows: frozenset[int] | None = None              # None: every row's sample is kept


@dataclass(frozen=True)
class KeptWindow:
    """A kept-window read's sizes in entries: for one request and label, or on an unbounded array the base that each
    row's start length adds to, on the side ``grows`` names."""

    sink: int
    _: KW_ONLY
    window: int
    grows: Literal["sink", "window"] | None = None

    def __post_init__(self):
        for name in ("sink", "window"):
            value = getattr(self, name)
            if not (type(value) is int and value >= 0):
                raise ValueError(f"KeptWindow.{name} must be an int >= 0, got {value!r}")
        if not self.sink + self.window:
            raise ValueError("KeptWindow keeps nothing: its sink and its window are both 0")
        if self.grows not in (None, "sink", "window"):
            raise ValueError(f"KeptWindow.grows must be None, 'sink' or 'window', got {self.grows!r}")


@dataclass(frozen=True, kw_only=True)
class Layout:
    """What a request writes to one label of one array, from `process_prompt`'s ``state_layout``."""

    spans: tuple[Span, ...] = ()
    growth: tuple[tuple[str, int], ...] = ()    # (loop, entries kept per iteration); a verify step's are what it
                                                # keeps, and the array's storage adds what its block writes past them
    scratch: int = 0                            # most one scratch step writes past the kept length
    max_growth: int | None = None                     # most entries the growth reserves; None: the loops' caps
    kept_windows: Mapping[str, KeptWindow] = EMPTY    # by read key, each kept-window read's sizes
    sizes: Mapping[str, int] = EMPTY                  # a sized Value's sizes for this request and label


@dataclass(frozen=True, kw_only=True)
class PagedFormat:
    """A page layout a state op's kernel can address, for pools in the KV formats ``kv_formats`` names and on the
    devices ``devices`` names."""

    kv_formats: frozenset[KVFormatName] = frozenset(PLAIN_FORMATS)
    devices: frozenset[str] | None = None    # None: any

    def __post_init__(self):
        object.__setattr__(self, "kv_formats", require_formats(self.kv_formats, f"{type(self).__name__}.kv_formats"))
        if self.devices is not None:
            object.__setattr__(self, "devices", frozenset(self.devices))

    def matches(self, name: KVFormatName, device: str) -> bool:
        """Whether the kernel takes pages in the format ``name`` on a device of type ``device``."""
        return name in self.kv_formats and (self.devices is None or device in self.devices)


class PagedNHD(PagedFormat):
    """Pages of (tokens, heads, head_dim)."""


@dataclass(frozen=True, kw_only=True)
class PagedLatent(PagedFormat):
    """Pages of MLA latents, (tokens, rank + rope_dim)."""

    rope_table: bool = False    # the kernel rotates with the table of the array's `Rope`, which must declare one


class PagedNHDTarget(NamedTuple):
    """Where a state op writes this step's entries on one layer of a `PagedNHD` array."""

    cache: torch.Tensor
    page_of_token: torch.Tensor
    slot_of_token: torch.Tensor
    count: int    # tokens to write


class PagedLatentTarget(NamedTuple):
    """Where a state op writes this step's entries on one layer of a `PagedLatent` array."""

    cache: torch.Tensor                 # the layer's pages, (pages, page_size, rank + rope_dim)
    page_of_token: torch.Tensor
    slot_of_token: torch.Tensor
    count: int                          # tokens to write
    rope_table: torch.Tensor | None     # the positions' cos and sin rows, where the array's `Rope` has a table


@dataclass(frozen=True)
class Reached:
    """What a read with no op returns, tensors the caller owns: writing them changes no state. Each field's reached
    entries packed by row, and where each row starts. A Value's row r holds its one entry at index r."""

    fields: Mapping[str, torch.Tensor]    # field -> (entries, *shape on this rank), in the field's declared dtype
    _: KW_ONLY
    row_offsets: torch.Tensor             # (rows + 1,) int32 on the device


@dataclass(frozen=True)
class RowTensors:
    """What a sized Value's read hands over: the row's tensor for each field, None where nothing is written. The
    engine keeps none of them until the step writes them back."""

    fields: Mapping[str, torch.Tensor | None]
