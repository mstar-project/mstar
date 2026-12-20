"""The model-facing state contract. ``__all__`` is its whole surface, and after release the surface only grows."""

from mstar.engine.resources.dsa.prefill import (
    PREFILL_CHUNK_TOKENS,  # noqa: F401
    prefill_capture_key,  # noqa: F401
)
from mstar.engine.resources.kv.config import Span
from mstar.engine.resources.kv.format import KVFormatName
from mstar.engine.resources.position.config import (
    MAX_POSITION_KWARG,  # noqa: F401
    LongRoPE,
)
from mstar.engine.resources.recurrent.short_conv import ShortConvAddress  # noqa: F401
from mstar.engine.resources.sampler.utils import FusedDrawArgs  # noqa: F401
from mstar.engine.resources.sampler.verify import DraftArgs  # noqa: F401
from mstar.engine.resources.step import (
    Segment,
    SlotLease,
    SubmoduleStep,  # noqa: F401
)
from mstar.engine.state.calls import (
    add_read,
    at_last_token,
    causal_conv,
    draft_args,  # noqa: F401
    drew,  # noqa: F401
    fused_draw_args,  # noqa: F401
    gated_delta_net,
    gather,
    host,
    kernel_setting,  # noqa: F401
    kimi_delta,
    last_sampled,
    mamba2,
    openable,
    position,
    positions,
    read_rows,  # noqa: F401
    rope,
    sample,
    scatter,
    selects,
    settle,
    short_conv,
    short_conv_address,  # noqa: F401
    short_conv_store_tail,  # noqa: F401
    split_range,
    verify,
    verify_sampled,  # noqa: F401
)
from mstar.engine.state.contract import (
    Array,
    ArrayStep,
    Attend,
    Bidirectional,
    Block,
    BlockCausal,
    Causal,
    CausalConv,
    DraftBlock,
    Entry,
    Fork,
    FrameWindow,
    GatedDeltaNet,
    KeptWindow,
    KimiDelta,
    KimiDeltaWeights,
    KPoolTopK,
    KVEntry,
    LatentAttend,
    LatentEntry,
    Layout,
    Mamba2,
    PagedFormat,
    PagedLatent,
    PagedLatentTarget,
    PagedNHD,
    PagedNHDTarget,
    Positions,
    Reached,
    Read,
    Rope,
    RowTensors,
    Sampler,
    SampleSettings,
    SampleStep,
    Selected,
    SeqShard,
    ShortConv,
    Size,
    TensorType,
    TopK,
    Value,
    Window,
)
from mstar.engine.state.state_op import state_op

# `kernel_setting`, `SubmoduleStep` and the fused draw stay out of `__all__`, whose names can't be removed after
# release. `kernel_setting` is temporary. `SubmoduleStep` is the engine's own dataclass, and the rebuild after release
# replaces its `steps`, `cg_key_info` and `_ctx`. One model uses the fused draw: `FusedDrawArgs`, `fused_draw_args`,
# `drew`, `draw_row` and `draw_row_layout`. They're frozen together once a second model draws in place, or a state op
# on a sampler replaces `drew`. One model draws its drafts in its forward, with `draft_args`, `DraftArgs`, and
# `verify_sampled`, frozen once a second drafter does. `MAX_POSITION_KWARG` stays out too: it names the prompt length
# a `LongRoPE` request
# picks its table by, until the engine reads that length off the request's layout. `prefill_capture_key` and
# `PREFILL_CHUNK_TOKENS`, a sparse-attention prefill's capture key and chunk, go with `cg_key_info`. One model lays a
# read's bias out by the rows its kernel attends, with `read_rows`, frozen once a second does. `ShortConvAddress`,
# `short_conv_address` and `short_conv_store_tail` stay out beside `read_rows` until the engine owns a ring layout.
__all__ = [
    "Array",
    "ArrayStep",
    "Attend",
    "Bidirectional",
    "Block",
    "BlockCausal",
    "Causal",
    "CausalConv",
    "DraftBlock",
    "Entry",
    "Fork",
    "FrameWindow",
    "GatedDeltaNet",
    "KPoolTopK",
    "KVEntry",
    "KVFormatName",
    "KeptWindow",
    "KimiDelta",
    "KimiDeltaWeights",
    "LatentAttend",
    "LatentEntry",
    "Layout",
    "LongRoPE",
    "Mamba2",
    "PagedFormat",
    "PagedLatent",
    "PagedLatentTarget",
    "PagedNHD",
    "PagedNHDTarget",
    "Positions",
    "Reached",
    "Read",
    "Rope",
    "RowTensors",
    "SampleSettings",
    "SampleStep",
    "Sampler",
    "Segment",
    "Selected",
    "SeqShard",
    "ShortConv",
    "Size",
    "SlotLease",
    "Span",
    "TensorType",
    "TopK",
    "Value",
    "Window",
    "add_read",
    "at_last_token",
    "causal_conv",
    "gated_delta_net",
    "gather",
    "host",
    "kimi_delta",
    "last_sampled",
    "mamba2",
    "openable",
    "position",
    "positions",
    "rope",
    "sample",
    "scatter",
    "selects",
    "settle",
    "short_conv",
    "split_range",
    "state_op",
    "verify",
]


def __getattr__(name: str):
    # imported on first use, so that importing the contract doesn't import Gluon
    if name in ("draw_row", "draw_row_layout"):
        from mstar.engine.resources.sampler import fused_draw

        return fused_draw.draw_row if name == "draw_row" else fused_draw.layout
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
