"""What a model declares for DeepSeek sparse attention (DSA): its config, spec and step.

Kept free of the manager so a submodule can declare a step without importing it.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mstar.engine.resources.spec import NodeResourceSpec
from mstar.engine.resources.step import ResourceStep

if TYPE_CHECKING:
    from mstar.engine.resources.base import Resource

# the MLA cache's aux planes (``PagedKVConfig.aux_planes``) that hold the index keys
INDEX_PLANES = "dsa_index"


@dataclass(frozen=True)
class IndexRow:
    """A row of the cache's ``INDEX_PLANES``, one per token at its latent's slot. With ``kpool`` 1 it is the token's
    key. With ``kpool > 1`` it is ``[key | gate | key of the pool ending at the token]``, ``head_dim`` columns each,
    and a pool's key sits in its last token's row. The key storage, the torch paths and the kernels all take the
    layout from here."""

    head_dim: int
    kpool: int = 1

    @property
    def width(self) -> int:
        return self.head_dim if self.kpool == 1 else 3 * self.head_dim

    @property
    def gate(self) -> int:
        """The gate's first column, with ``kpool > 1``."""
        return self.head_dim

    @property
    def pool_key(self) -> int:
        """The first column of a pool's key, in the row of its last token: the token's own key with ``kpool`` 1."""
        return 0 if self.kpool == 1 else 2 * self.head_dim


@dataclass
class DSAConfig:
    # the paged MLA cache: the step's rows come from its plan; its pages hold the latents and,
    # in aux_planes[INDEX_PLANES], the index keys
    kv_cache: str
    # the keys a query attends once it sees more: its top ``topk`` by the indexer's score
    topk: int
    # tokens per pooled key (GLM-5.3's k-pool indexer); 1 scores every token's key
    kpool: int = 1
    # the absorbed MLA's softmax scale, which every sparse attention runs at
    sm_scale: float | None = None
    # attend densely while no row sees more than topk keys (there, the same computation): such
    # a step plans no sparse attention
    dense_below_topk: bool = False
    # the indexer's key width, from which `row` lays out an INDEX_PLANES row
    index_head_dim: int | None = None
    # the indexer's query heads, every one scoring every key
    index_heads: int | None = None
    # bytes of fp32 scores an eager prefill's selection holds per launch: a chunk of rows is
    # as wide as its last row's pools
    prefill_score_bytes: int = 256 << 20
    # under TP, each rank selects a block of a long prefill's rows and the blocks are
    # all-gathered, instead of every rank selecting every row
    shard_prefill: bool = False
    # a prefill's selection shards across TP ranks from this many rows per rank
    shard_min_rows: int = 64
    # MiB each FlashInfer workspace of its sparse plans starts at (one per walk and capture
    # slot, one for eager steps); a plan that needs more grows it until captures are sealed
    workspace_mb: int = 128

    @property
    def row(self) -> IndexRow:
        """The layout of an ``INDEX_PLANES`` row."""
        if self.index_head_dim is None:
            raise ValueError("DSA lays out its index rows from index_head_dim: declare it")
        return IndexRow(self.index_head_dim, self.kpool)


@dataclass
class DSASpec(NodeResourceSpec):
    config: DSAConfig

    def depends_on(self) -> set[str]:
        return {self.config.kv_cache}

    @property
    def resource_class(self) -> "type[Resource]":
        from mstar.engine.resources.dsa.manager import DSAManager

        return DSAManager

    def apply_yaml_overrides(self, workspace_mb: int | None = None,
                             prefill_score_bytes: int | None = None,
                             shard_min_rows: int | None = None,
                             shard_prefill: bool | None = None):
        """What the box decides, not the model: the memory its plans and score chunks may
        take, whether a prefill's selection splits across ranks, and the rows from which that
        pays."""
        if shard_prefill is not None:
            # bool("false") is True
            if not isinstance(shard_prefill, bool):
                raise ValueError(f"shard_prefill must be true or false, got {shard_prefill!r}")
            self.config.shard_prefill = shard_prefill
        for name, value in (("workspace_mb", workspace_mb),
                            ("prefill_score_bytes", prefill_score_bytes),
                            ("shard_min_rows", shard_min_rows)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
            setattr(self.config, name, value)


@dataclass(frozen=True)
class DSAStep(ResourceStep):
    pass
