"""The attention resource's shared machinery: the spec-time factory and the
custom op every backend attends through.

The backends are sibling modules (`flashinfer`, `aiter`, `cross`, `dense`,
`flex`), and `AttentionManager.build` reaches them by deferred import, so
naming a backend in a spec does not load the others.
"""

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from mstar.engine.resources.attn.config import (
    AttentionSpec,
    AttnBackend,
    SpExchange,
    VerifyBackend,
    mla_backend,
)
from mstar.engine.resources.attn.workspace import WorkspacePool
from mstar.engine.resources.attn.wrappers import (
    FlashInferDecodeWrapper,
    FlashInferPrefillWrapper,
    PagedKernel,
)
from mstar.engine.resources.base import AttentionResource, EngineResourceInfo
from mstar.engine.resources.context_parallel import (
    OneSlotPages,
    SPContextParallelWrapper,
    SPPlacement,
    TPContextParallelWrapper,
    TPPlacement,
)
from mstar.engine.resources.kv.config import KVConfig, KVGroup, KVLayout, PagedKVConfig, RingKVConfig
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.plan import HostLens, PagedIndptrs
from mstar.engine.resources.sequence_shard import (
    SeqRange,
    SeqShardPlan,
    SequenceShard,
    all_gather,
    check_shard_plan,
    head_slice,
    kv_gather,
    ring,
    ulysses,
)
from mstar.platforms import current_platform

if TYPE_CHECKING:
    from mstar.engine.resources.context_parallel import (
        ContextParallel,
        ContextParallelWrapper,
        OwnTokensKernel,
        ShareCapture,
    )

logger = logging.getLogger(__name__)
_BACKEND_KV_CONFIG: dict[AttnBackend, type[KVConfig]] = {
    AttnBackend.DENSE: PagedKVConfig,
    AttnBackend.FLASHINFER: PagedKVConfig,
    AttnBackend.FLASHINFER_MLA: PagedKVConfig,
    AttnBackend.FLEX: RingKVConfig,
    AttnBackend.XPU_PAGED: PagedKVConfig,
    AttnBackend.AITER: PagedKVConfig,
    AttnBackend.REL_BIAS: PagedKVConfig,
    AttnBackend.AITER_MLA: PagedKVConfig,
}


def resolve_attn_backend(
    backend: AttnBackend, device: torch.device, page_size: int | None = None,
    flashinfer_for: str | None = None,
) -> AttnBackend:
    """The concrete backend for ``backend`` on ``device``.

    ``AUTO`` becomes the platform's default. A backend named in the spec or
    YAML is returned as is. On ROCm, ``page_size`` (the paged cache's, if there
    is one) decides between AITER and FlashInfer (see ``_rocm_paged_backend``),
    and ``flashinfer_for`` names what of the attention AITER's manager can't
    serve (``aiter_paged_refusal``), which picks FlashInfer: AMD's build, refused
    here if it doesn't import.
    """
    if backend is not AttnBackend.AUTO:
        return backend
    if current_platform.is_rocm():
        if flashinfer_for is None:
            return _rocm_paged_backend(page_size)
        from mstar.engine.resources.attn import aiter as rocm

        reason = rocm.flashinfer_rocm_unavailable_reason()
        if reason is not None:
            # here, not in `flashinfer_kwargs`, whose advice to name 'aiter' or 'auto' is for a
            # config naming 'flashinfer'
            raise RuntimeError(
                f"attention backend 'auto' on ROCm runs AMD's FlashInfer build for {flashinfer_for}, "
                f"which AITER's unified attention can't serve, and that build is not importable "
                f"({reason}). Install amd-flashinfer."
            )
    return AttnBackend.FLASHINFER


def sp_split_ranks(spec, info: EngineResourceInfo) -> int:
    """The SP ranks a step of ``spec``'s node may split over, 1 where every step runs copied. As the
    engine decides which nodes split (``splitting`` in ``Engine.__init__``): the node's sequence
    shard splits (``SeqShardSpec.splits``, which reads only how the pools store KV, so it is True on
    a node storing by head at any SP size) and its joint group has more than one SP rank."""
    if spec.shard_key is None or not info.dependency(spec.shard_key).splits:
        return 1
    joint = info.joint_comm_group
    return 1 if joint is None else joint.sp_group.world_size


def aiter_paged_refusal(spec: AttentionSpec, kv_config: KVConfig, info: EngineResourceInfo) -> str | None:
    """What of this attention AITER's paged manager can't serve and FlashInfer's can, or None: a
    sliding window (declared, or kept by the pool; AITER reads no windowed pool), a pool placed
    over ranks (``supports_context_parallel``), a node whose steps split over its SP ranks
    (``supports_split_steps``, ``sp_split_ranks``), an ``sm_scale``, or a ``hide_last``. ``AUTO``
    on ROCm is FlashInfer for these, so only a config naming ``aiter`` meets the engine's refusal."""
    paged = isinstance(kv_config, PagedKVConfig)
    if spec.config.sliding_window is not None or (paged and len(kv_config.groups) > 1):
        return "a sliding window"
    if paged and kv_config.context_parallel:
        return "a context-parallel pool"
    ranks = sp_split_ranks(spec, info)
    if ranks > 1:
        return f"steps split over {ranks} SP ranks"
    if spec.config.sm_scale is not None:
        return "an sm_scale"
    if spec.config.hide_last:
        return "a hide_last"
    return None


def _rocm_paged_backend(page_size: int | None) -> AttnBackend:
    """AITER's unified attention, unless AITER reads page tails unmasked at this
    page size, where AMD's FlashInfer build (which masks them) runs instead and
    has to be installed."""
    from mstar.engine.resources.attn import aiter as rocm

    aiter_reason = rocm.aiter_paged_unavailable_reason()
    flashinfer_reason = rocm.flashinfer_rocm_unavailable_reason()
    tails_safe = page_size is None or rocm.nan_safe_page_size(page_size)
    if aiter_reason is None and tails_safe:
        return AttnBackend.AITER
    if flashinfer_reason is None:
        return AttnBackend.FLASHINFER
    if aiter_reason is None:
        # nothing zeroes a reused page's tail yet: capture's dummy rows leave non-finite
        # K/V there, which AITER's paged decode read back as NaN on an MI300X
        raise RuntimeError(
            f"AITER's unified attention reads the tail of a row's last page unmasked at "
            f"page_size {page_size}, where a non-finite K/V an earlier owner left there "
            "reaches the output, and AMD's FlashInfer build, which masks it, is not "
            f"importable ({flashinfer_reason}). Install amd-flashinfer, or set the KV "
            "pool's page_size: 128."
        )
    raise RuntimeError(
        "No paged attention backend on this ROCm install: AITER's unified "
        f"attention is not importable ({aiter_reason}), nor is AMD's FlashInfer "
        f"build ({flashinfer_reason}). Install amd-aiter (AITER) or amd-flashinfer."
    )


def flashinfer_kwargs(kv_config: KVConfig, backend: str, decode_tensor_cores: bool = True) -> dict:
    """The FlashInfer managers' platform arguments for a spec naming ``backend``
    and ``decode_tensor_cores`` (``AttentionConfig``'s choice of decode kernel).

    On ROCm only AMD's FlashInfer build runs. Its ``auto`` can't use an AITER
    kernel at page 128 (it falls back to fa2 after a failed attempt, or gathers
    per token for prefill), so ``auto`` is pinned to fa2 there. Decode skips
    tensor cores, the faster path on ROCm, for the GQA groups that kernel
    dispatches, whatever the spec asked for.
    """
    if not current_platform.is_rocm():
        return {"backend": backend, "decode_tensor_cores": decode_tensor_cores}
    from mstar.engine.resources.attn import aiter as rocm

    reason = rocm.flashinfer_rocm_unavailable_reason()
    if reason is not None:
        raise RuntimeError(
            "attention backend 'flashinfer' on ROCm needs AMD's FlashInfer build "
            f"(amd-flashinfer), which is not importable ({reason}); name backend "
            "'aiter' or 'auto' instead"
        )
    group = kv_config.num_qo_heads // kv_config.num_kv_heads
    return {
        "backend": "fa2" if backend == "auto" else backend,
        "decode_tensor_cores": group not in rocm.FLASHINFER_ROCM_DECODE_GROUPS,
    }


# backends whose kernels take 16-bit floats only: FlashInfer, and FlashAttention-3
# (AITER on ROCm), or FlashInfer where it can't run, for dense
HALF_ONLY_BACKENDS = frozenset({
    AttnBackend.FLASHINFER, AttnBackend.FLASHINFER_MLA, AttnBackend.AITER_MLA, AttnBackend.DENSE, AttnBackend.REL_BIAS,
})


def refuse_kernel_dtype(dtype: torch.dtype, backend: AttnBackend, resource_key: str, device: torch.device) -> None:
    """Refuse at load an attention dtype its backend has no kernel for, which would
    otherwise fail at the first plan. Only accelerators run these kernels, so CPU
    stand-ins are not checked."""
    if device.type == "cpu" or backend not in HALF_ONLY_BACKENDS:
        return
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"attention {resource_key!r} is planned in {dtype}, but the {backend.value} backend "
            "has kernels for float16 and bfloat16 only; set `dtype` (bfloat16 or float16) on "
            "the attention or on its KV cache"
        )


def vllm_decode_geometry_refusal(device: torch.device, head_dim: int, dtype: torch.dtype) -> str | None:
    """The device and pages vLLM's decode launch takes, for a draft block as for a read with a bias."""
    if current_platform.cuda_capability(device) is None:
        return "vLLM's decode kernels run on NVIDIA GPUs"
    if dtype is not torch.bfloat16:
        return f"vLLM's decode kernels read bf16 pages, not {dtype}"
    if head_dim != 128:
        return f"vLLM's decode kernels are checked at head_dim 128, not {head_dim}"
    return None


class AttentionManager(AttentionResource):
    prefix_skip_safe = True
    # its spec's key, set by `build`, for a refusal that names the attention to change
    _resource_key: str | None = None
    # the sequence shard over its node (`AttentionSpec.derive`), set by `build`; and the shard
    # itself where it can split (`bind_dependencies`)
    _shard_key: str | None = None
    _shard: SequenceShard | None = None
    # how split steps reach it (`AttentionSpec.resolve_exchange`), set by `build`
    _split_exchange: SpExchange = "ulysses"
    # the group of the pool's layers it reads (`PagedKVConfig.groups`); a placement stripes the
    # first alone, and a window group is whole on every partner
    _group_idx: int = 0

    def step_exchanges(self, label: str | None = None) -> bool:
        """Whether a call for ``label`` (the current one by default) goes through `exchange`: on a node
        whose steps may split over SP ranks, so a copied step's heads are sliced over a pool stored by
        head too. A pool stored by position (`PlacedAttention`) exchanges only a step that splits
        the label, which a copied step attends as a node without a shard does."""
        return self._shard is not None

    # Remains abstract except for build; will build based
    # on the attention backend

    # Label / layer cursors come from `AttentionResource`; `run` resolves them.

    def depends_on(self):
        keys = {self._kv_cache_name}
        if self._shard_key is not None:
            keys.add(self._shard_key)
        return keys

    def bind_dependencies(self, resources) -> None:
        if self._shard_key is None or not resources[self._shard_key].can_split:
            return
        # stored by head, heads over every TP and SP rank: a split step's tokens trade for heads, a
        # copied step's heads are sliced. Stored by position, heads over TP: every rank attends a
        # copied step, and a split step's tokens are gathered or passed round. A window's layers,
        # whole on every rank, heads over TP: a copied step runs as is, a split one gathers its
        # keys (`exchange`)
        shard = self._shard = resources[self._shard_key]
        kv = resources[self._kv_cache_name]
        kv.bind_sequence_shard(shard)
        # a placement stripes the pool's first group alone (`PlacedAttention.bind_dependencies`)
        placed = kv.placement is not None and self._group_idx == 0
        split = self._split_exchange
        if split == "ring":
            # every rank binds the same resources in the same order
            shard.group.connect_pairs(self._device)
        logger.info(
            "attention over KV %r takes split steps over %d SP ranks: split labels by %s, copied ones %s",
            self._kv_cache_name, shard.group.world_size, split,
            "as is" if split == "kv_gather" else "over the placed pool" if placed else "by head slice",
        )

    @torch.compiler.disable
    def exchange(self, run, q, k, v, label: str | None = None):
        """``run(q, k, v)`` (a K/V write and the attention, ``q=None`` the write alone) for this
        step's ``label`` through the exchange its pool takes: of a split label's tokens, or of a
        copied label's heads at a ``tp * sp`` geometry (`sequence_shard`)."""
        label = self._default_label if label is None else label
        shard = self._shard
        r = shard.split_range(label)
        # the paged run and K/V writes refuse a call reached outside it (`check_bypass`)
        shard.exchanging = True
        try:
            if r is not None:
                shard.check_scattered(label)
            return self._exchange_over_pool(run, q, k, v, r)
        finally:
            shard.exchanging = False

    def _exchange_over_pool(self, run, q, k, v, r):
        """``exchange``'s ``run`` over KV this attention doesn't read striped by position. Stored by
        head, heads over every TP and SP rank: a split step's tokens (range ``r``) trade for heads, a
        copied step's heads are sliced. Whole on every rank (``kv_gather``: a window's layers of a
        pool placed by position), heads over TP: a copied step runs as is, a split one gathers its
        keys."""
        if self._split_exchange == "kv_gather":
            return run(q, k, v) if r is None else kv_gather(run, q, k, v, r)
        return head_slice(run, q, k, v, self._shard.group) if r is None else ulysses(run, q, k, v, r=r)

    def _check_sequence_shard(self, ctx) -> SeqShardPlan | None:
        """At plan: the step declares the node's sequence shard, whose plan this returns where the
        shard can split."""
        if self._shard_key is None:
            return None
        plan = check_shard_plan(f"attention over KV {self._kv_cache_name!r}", self._shard_key, ctx)
        return plan if self._shard is not None else None

    def fingerprint(self) -> bytes:
        # the class, not the declared backend: `build` moves dense to another
        # kernel where the FA3 one is unusable, and they do not agree bit for bit
        return fingerprint(type(self).__name__)

    @staticmethod
    def _check_window_pool(spec: AttentionSpec, device: torch.device) -> str:
        """The FlashInfer kernel to read a pool that keeps a window with. Only the kernels that
        take any page size read its per-group page sizes and strided pages: FA2, and FA3 on
        SM90 only. ``auto`` picks one of them below SM100, and from SM100 can send short rows
        without a window to cuDNN, so there it becomes FA2. What doesn't depend on the device
        is refused before any build (`derive_kv_groups`)."""
        kernel = spec.config.flashinfer_backend
        capability = current_platform.cuda_capability(device)
        sm100 = capability is not None and capability >= (10, 0)
        # FlashInfer has fa3 for SM90 only
        fa3 = capability is not None and capability[0] == 9
        allowed = ("auto", "fa2", "fa3") if fa3 else ("auto", "fa2")
        if kernel not in allowed:
            raise ValueError(
                f"KV {spec.config.kv_cache!r} keeps a window, whose pages only FlashInfer's fa2 and fa3 "
                f"(SM90 only) kernels read, so flashinfer_backend={kernel!r} can't on this GPU; "
                f"use {' or '.join(allowed)}"
            )
        return "fa2" if sm100 and kernel == "auto" else kernel

    @staticmethod
    def _refuse_unread(spec: AttentionSpec, backend: AttnBackend) -> None:
        """A backend that ignores ``sliding_window``, ``sm_scale``, ``hide_last``, ``position_bias``
        or ``sinks`` would attend with the wrong mask, scale or scores, and one that ignores
        ``verify_backend`` would run a kernel the deployment didn't name; refuse the spec instead."""
        reads_scale = (AttnBackend.FLASHINFER, AttnBackend.FLASHINFER_MLA, AttnBackend.AITER_MLA, AttnBackend.REL_BIAS)
        reads_bias = (AttnBackend.REL_BIAS,)
        for name, set_, readers in (
            ("sliding_window", spec.config.sliding_window is not None, (AttnBackend.FLASHINFER, AttnBackend.REL_BIAS)),
            ("sm_scale", spec.config.sm_scale is not None, reads_scale),
            ("hide_last", bool(spec.config.hide_last), (AttnBackend.FLASHINFER,)),
            ("verify_backend", spec.config.verify_backend is not VerifyBackend.AUTO, (AttnBackend.FLASHINFER,)),
            ("position_bias", spec.config.position_bias is not None, reads_bias),
            ("sinks", spec.config.sinks, reads_bias),
        ):
            if set_ and backend not in readers:
                raise ValueError(
                    f"attention backend {backend!r} ignores {name}; only "
                    f"{', '.join(repr(b.value) for b in readers)} read it "
                    f"(KV resource {spec.config.kv_cache!r})"
                )

    @staticmethod
    def _planned_dtype(spec: AttentionSpec, info: EngineResourceInfo, kv_config) -> torch.dtype:
        # planned against the pages, so the cache's dtype before the nodes'
        declared = spec.config.dtype if spec.config.dtype is not None else kv_config.dtype
        return info.resolve_dtype(declared, spec.resource_key)

    @classmethod
    def build(cls, spec: AttentionSpec, info: EngineResourceInfo):
        manager = cls._build_backend(spec, info)
        manager._resource_key = spec.resource_key
        manager._shard_key = spec.shard_key
        manager._split_exchange = spec.resolve_exchange(info.dependencies)
        return manager

    @classmethod
    def _build_backend(cls, spec: AttentionSpec, info: EngineResourceInfo):
        if spec.runs_rel_bias:
            return cls._build_rel_bias(spec, info)
        window = spec.config.sliding_window
        if spec.config.backend is not AttnBackend.AUTO:
            # a named backend that would ignore the window or the scale is refused before
            # the pool is read, as before AUTO read it
            cls._refuse_unread(spec, spec.config.backend)
        # the KV resource's own config, not a copy; per-rank head counts, and
        # `shard` is idempotent so both builders can call it
        kv_config = info.dependency(spec.config.kv_cache).config
        windowed = isinstance(kv_config, PagedKVConfig) and len(kv_config.groups) > 1
        mla = isinstance(kv_config, PagedKVConfig) and kv_config.layout == KVLayout.MLA
        if spec.config.backend is AttnBackend.AUTO and mla:
            # an MLA cache has one kernel family per platform, whatever its page size or scale
            backend = mla_backend(info.device)
        else:
            # AUTO on ROCm picks by the cache's page size and by what AITER can't serve, once, so
            # a declared window or scale resolves to FlashInfer before `_refuse_unread` reads it
            flashinfer_for = None
            if spec.config.backend is AttnBackend.AUTO and current_platform.is_rocm():
                flashinfer_for = aiter_paged_refusal(spec, kv_config, info)
                if flashinfer_for is not None:
                    logger.info(
                        "attention %r: AUTO is FlashInfer on ROCm for %s, which AITER's manager can't serve",
                        spec.resource_key, flashinfer_for,
                    )
            backend = resolve_attn_backend(
                spec.config.backend, info.device, getattr(kv_config, "tokens_per_page", None),
                flashinfer_for=flashinfer_for,
            )
        if spec.config.backend is AttnBackend.AUTO:
            cls._refuse_unread(spec, backend)
        keeps_window = isinstance(kv_config, PagedKVConfig) and window is not None and window < kv_config.max_seq_len
        if keeps_window and not windowed:
            # the pool derives its window from its attentions, which resolving the specs does
            raise ValueError(
                f"attention {spec.resource_key!r} declares a sliding_window, but KV {spec.config.kv_cache!r} "
                "keeps no window: resolve the specs (resolve_spec_dependencies) before building them"
            )
        flashinfer_backend = spec.config.flashinfer_backend
        if windowed:
            # the backend as resolved for this device; `derive_kv_groups` refuses a declared one
            # earlier, so validation reports it
            if backend != AttnBackend.FLASHINFER:
                raise ValueError(
                    f"KV {spec.config.kv_cache!r} keeps a window, whose pages only the flashinfer "
                    f"and rel_bias backends read, not attention {spec.resource_key!r}'s {backend.value}"
                )
            flashinfer_backend = cls._check_window_pool(spec, info.device)
            if flashinfer_backend != spec.config.flashinfer_backend:
                logger.info(
                    "attention %r reads KV %r, which keeps a window: flashinfer_backend=%r "
                    "runs as %r on this GPU",
                    spec.resource_key, spec.config.kv_cache, spec.config.flashinfer_backend, flashinfer_backend,
                )
        # Before `shard`, so a mismatch is reported rather than half-applied to
        # a config the KV resource also holds.
        if backend not in _BACKEND_KV_CONFIG:
            raise ValueError(f"Unknown attention backend {backend!r}")
        required = _BACKEND_KV_CONFIG[backend]
        if not isinstance(kv_config, required):
            raise TypeError(
                f"attention backend {backend.value!r} requires a "
                f"{required.__name__}, but KV resource {spec.config.kv_cache!r} "
                f"holds a {type(kv_config).__name__}. "
            )
        # `shard` lives on the KVConfig base, so this is unchanged for both.
        kv_config.shard(info.head_shards)
        dtype = cls._planned_dtype(spec, info, kv_config)
        refuse_kernel_dtype(dtype, backend, spec.resource_key, info.device)
        if isinstance(kv_config, PagedKVConfig) and kv_config.context_parallel:
            # the backends whose partials' lse base the merge is known to read right
            lse_known = ("auto", "fa2", "fa3")
            unsupported = [name for name, refused in (
                # a window kept in its own group is whole on every partner (`PagedKVConfig.placed_groups`)
                (
                    "sliding_window",
                    spec.config.sliding_window is not None
                    and not spec.stores_whole(info.dependency(spec.config.kv_cache)),
                ),
                # before it degrades to FlashInfer on some hosts, so a config loads on none
                (f"backend {backend.value!r}", backend == AttnBackend.DENSE),
                (f"flashinfer_backend {flashinfer_backend!r}", flashinfer_backend not in lse_known),
                # each partner plans its own share of a row's keys, which the cut doesn't follow
                ("hide_last", bool(spec.config.hide_last)),
            ) if refused]
            if unsupported:
                raise ValueError(
                    f"attention {spec.resource_key!r}: {', '.join(unsupported)} is unsupported over KV pool "
                    f"{spec.config.kv_cache!r}, which sets context_parallel"
                )
        if backend == AttnBackend.DENSE:
            # A dense backend runs on FlashAttention-3 (AITER on ROCm). Where
            # that has no kernel for the GPU or does not import, the same pass
            # runs on FlashInfer's ragged prefill, and where FlashInfer cannot
            # run either it degrades to the paged backend AUTO picks rather
            # than failing to serve.
            # All three are drop-in for each other: the step declaration is
            # identical (see DenseAttentionManager) and `requires_kv_write`
            # tells the layer which one it is talking to.
            from mstar.engine.resources.attn.dense import (
                DenseAttentionManager,
                _dense_unavailable_reason,
                _warn_dense_fallback,
            )
            from mstar.engine.resources.attn.ragged.base import dense_or_flashinfer
            from mstar.engine.resources.attn.ragged.dense_wrappers import DensePrefixedPrefillWrapper
            from mstar.engine.resources.attn.ragged.wrappers import FlashInferPrefixedPrefillWrapper

            reason = _dense_unavailable_reason(info.device)
            if reason is None:
                return DenseAttentionManager(
                    kv_cache=spec.config.kv_cache,
                    device=info.device,
                    dtype=dtype,
                    kv_config=kv_config,
                    wrapper_class=dense_or_flashinfer(
                        info.device, DensePrefixedPrefillWrapper, FlashInferPrefixedPrefillWrapper, "Attention",
                    ),
                    flashinfer_backend=spec.config.flashinfer_backend,
                )
            # AUTO's pick for this spec, so a node that splits its steps over SP ranks (the one
            # `aiter_paged_refusal` case a named 'dense' gets this far with) lands on FlashInfer
            backend = resolve_attn_backend(
                AttnBackend.AUTO, info.device, kv_config.tokens_per_page,
                flashinfer_for=aiter_paged_refusal(spec, kv_config, info) if current_platform.is_rocm() else None,
            )
            _warn_dense_fallback(reason, backend)

        if backend == AttnBackend.AITER_MLA:
            if not current_platform.is_rocm() or info.device.type == "cpu":
                raise RuntimeError(
                    "attention backend 'aiter_mla' runs on AMD GPUs (ROCm); this "
                    f"resource targets {info.device} on {current_platform.name}"
                )
            # the kernels return no log-sum-exp to merge partials with
            if kv_config.context_parallel or sp_split_ranks(spec, info) > 1:
                raise ValueError(
                    f"attention {spec.resource_key!r}: backend 'aiter_mla' serves neither a "
                    "context-parallel pool nor steps split over SP ranks"
                )
            from mstar.engine.resources.attn.aiter_mla import AiterMLAManager

            return AiterMLAManager(
                kv_cache=spec.config.kv_cache,
                device=info.device,
                dtype=dtype,
                kv_config=kv_config,
                sm_scale=spec.config.sm_scale,
            )
        if backend == AttnBackend.FLASHINFER_MLA:
            if current_platform.is_rocm() and info.device.type != "cpu":
                # FlashInfer's MLA kernels JIT-build for NVIDIA only (CPU uses its torch fallback)
                raise RuntimeError(
                    f"attention {spec.resource_key!r}: backend 'flashinfer_mla' runs on NVIDIA GPUs; "
                    "on ROCm name 'auto' or 'aiter_mla'"
                )
            from mstar.engine.resources.attn.flashinfer_mla import FlashInferMLAManager

            return FlashInferMLAManager(
                kv_cache=spec.config.kv_cache,
                device=info.device,
                dtype=dtype,
                kv_config=kv_config,
                backend=spec.config.flashinfer_backend,
                sm_scale=spec.config.sm_scale,
            )
        if backend == AttnBackend.FLASHINFER:
            from mstar.engine.resources.attn.flashinfer import FlashInferManager

            return FlashInferManager(
                kv_cache=spec.config.kv_cache,
                device=info.device,
                dtype=dtype,
                kv_config=kv_config,
                splits=spec.config.splits,
                max_rows_in_combined=info.max_rows_in_combined,
                sliding_window=spec.config.sliding_window,
                decode_fmha=spec.config.decode_fmha,
                layers=spec.config.layers,
                sm_scale=spec.config.sm_scale,
                hide_last=spec.config.hide_last,
                verify_span=spec.config.verify_span,
                verify_backend=spec.config.verify_backend,
                block_queries=spec.config.block_queries,
                # A draft launch reads the pool's pages even where the attention overrides its own dtype.
                node_dtype=info.compute_dtype,
                **flashinfer_kwargs(
                    kv_config, flashinfer_backend, spec.config.decode_tensor_cores,
                ),
            )

        if backend == AttnBackend.AITER:
            if not current_platform.is_rocm():
                raise RuntimeError(
                    "attention backend 'aiter' runs on AMD GPUs (ROCm); this "
                    f"process runs on {current_platform.name}"
                )
            from mstar.engine.resources.attn.aiter import AiterPagedAttentionManager

            return AiterPagedAttentionManager(
                kv_cache=spec.config.kv_cache,
                device=info.device,
                dtype=dtype,
                kv_config=kv_config,
            )

        if backend == AttnBackend.FLEX:
            from mstar.engine.resources.attn.flex import FlexAttentionManager

            return FlexAttentionManager(
                kv_cache=spec.config.kv_cache,
                device=info.device,
                dtype=dtype,
                kv_config=kv_config,
            )

        if backend == AttnBackend.XPU_PAGED:
            from mstar.engine.resources.attn.xpu import (
                XPUPagedAttentionManager,
                _xpu_paged_unavailable_reason,
            )

            if info.device.type != "xpu":
                raise RuntimeError(
                    "attention backend 'xpu_paged' requires an XPU device; "
                    f"got {info.device}"
                )
            reason = _xpu_paged_unavailable_reason()
            if reason is not None:
                raise RuntimeError(
                    "attention backend 'xpu_paged' requires a working "
                    f"vllm-xpu-kernels installation ({reason})"
                )
            return XPUPagedAttentionManager(
                kv_cache=spec.config.kv_cache,
                device=info.device,
                kv_config=kv_config,
            )
        raise ValueError(f"Unknown attention backend {backend!r}")

    @classmethod
    def _build_rel_bias(cls, spec: AttentionSpec, info: EngineResourceInfo):
        """`AttnBackend.REL_BIAS`, which AUTO is for an attention that declares a distance bias or
        sinks: the one backend whose kernels take them, on NVIDIA GPUs (`rel_bias`)."""
        kv_config = info.dependency(spec.config.kv_cache).config
        paged = isinstance(kv_config, PagedKVConfig)
        if not paged or kv_config.layout is not KVLayout.INTERLEAVED:
            held = f"layout {kv_config.layout.value}" if paged else type(kv_config).__name__
            raise TypeError(f"attention backend 'rel_bias' reads a paged pool of interleaved keys and values, which "
                            f"`derive_kv_groups` lays out for it, and KV resource {spec.config.kv_cache!r} holds a "
                            f"{held}")
        # the GPU, the head size and the dtype each kernel takes are refused as the kernels resolve, below
        refused = [name for name, set_ in (
            ("splits", bool(spec.config.splits)),
            ("decode_fmha", spec.config.decode_fmha),
            ("hide_last (a DraftBlock read)", bool(spec.config.hide_last)),
            ("verify_backend", spec.config.verify_backend is not VerifyBackend.AUTO),
            ("context_parallel on its pool", kv_config.context_parallel),
            ("a sequence shard over its node", spec.shard_key is not None),
        ) if set_]
        if refused:
            raise ValueError(f"attention {spec.resource_key!r} runs the rel_bias backend, which takes none of: "
                             f"{', '.join(refused)}")
        kv_config.shard(info.head_shards)
        refuse_kernel_dtype(cls._planned_dtype(spec, info, kv_config), AttnBackend.REL_BIAS, spec.resource_key,
                            info.device)
        from mstar.engine.resources.attn.rel_bias import (
            RelBiasAttentionManager,
            resolve_decode_kernel,
            resolve_prefill_backend,
        )

        # the kernels read the pages in the pool's dtype, as the KV resource stores them, whatever the attention
        # declares; a query in another dtype is cast to it
        pages = info.resolve_dtype(kv_config.dtype, spec.config.kv_cache)
        geometry = (info.device, kv_config.head_dim, pages, spec.config.position_bias, spec.config.sliding_window)
        group = kv_config.num_qo_heads // kv_config.num_kv_heads
        fa4 = resolve_prefill_backend(spec.resource_key, *geometry, group)
        decode = resolve_decode_kernel(spec.resource_key, *geometry, spec.config.sinks, spec.config.output_gate)
        return RelBiasAttentionManager(
            kv_cache=spec.config.kv_cache,
            device=info.device,
            dtype=pages,
            kv_config=kv_config,
            position_bias=spec.config.position_bias,
            sinks=spec.config.sinks,
            output_gate=spec.config.output_gate,
            sliding_window=spec.config.sliding_window,
            layers=spec.config.layers,
            sm_scale=spec.config.sm_scale,
            verify_span=spec.config.verify_span,
            fa4=fa4,
            decode=decode,
        )

    @property
    def requires_kv_write(self) -> bool:
        """Whether a layer must write this step's K/V through the KV resource
        before calling ``run``.

        False only for backends that take the fresh K/V straight into the
        kernel (the dense one). A layer therefore reads

            if self.attn.requires_kv_write:
                self.kv.write_kv(k, v, layer_idx=i, label=label)
            out = self.attn.run(q, label, kv.layer_view(i), k=k, v=v, layer_idx=i)

        and stays correct whichever backend the spec named. Whether ``run`` also
        reads ``k``/``v`` is ``reads_step_kv``, which a fused write path asks.
        """
        return True

    @torch.compiler.disable
    def reads_step_kv(self, label: str | None = None) -> bool:
        """Whether this step's ``run`` under ``label`` attends the ``k``/``v`` it is passed rather
        than only the pages (whether the layer writes them is ``requires_kv_write``). A layer whose
        fused kernel writes the K/V but leaves ``k`` unrotated rotates it in place first when this
        is True. (Where ``step_exchanges(label)``, it doesn't fuse the write at all: the call goes through the
        exchange, which writes this rank's share.)

        Every step of a backend that takes the fresh K/V straight into the kernel. Fixed once the
        step is planned, so a captured bucket replays the same answer.
        """
        return not self.requires_kv_write

    def qo_indptr_buf(self, label: str = "main") -> torch.Tensor | None:
        """The current plan's query offsets per request, for backends that plan them."""
        raise NotImplementedError(f"{type(self).__name__} plans no query offsets (qo_indptr_buf)")

    def read_rows(self, label: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The current plan's query offsets and each row's key count as the kernel attends them, for a read whose
        arguments the model lays out by row (`Attend.position_bias`)."""
        raise NotImplementedError(f"{type(self).__name__} exposes no rows (read_rows); position_bias runs on rel_bias")

    # Eager as a whole: a break inside it leaves a compiled frame that holds the
    # bucket's static token count beside its row count, which captured forwards
    # recompile per prefill bucket until Dynamo's recompile limit.
    @torch.compiler.disable
    def select_last_hidden(self, hidden: torch.Tensor, label: str = "main") -> torch.Tensor:
        """Each request's last row of ``hidden``, used for sampling from prefill,
        for a backend whose ``qo_indptr_buf`` holds the plan's query offsets."""
        last = (self.qo_indptr_buf(label)[1:] - 1).long()
        return hidden.index_select(0, last)


class PlacedAttention(AttentionManager):
    """What a backend supplies to attend a placed pool, the one object placed attention builds its
    kernels from: its paged kernel, and the kernel a step's own tokens run on, one-slot pages over
    it unless the backend has a better one for the rows. The rest (the split of the own tokens, the
    exchanges, the merge) is ``ContextParallelWrapper``'s."""

    supports_context_parallel = True
    # the KV pool's placement, and the attention it takes (`bind_dependencies`)
    _placement: "ContextParallel | None" = None
    _placed: "type[ContextParallelWrapper] | None" = None

    def __init__(self, kv_cache: str, device: torch.device, dtype: torch.dtype, kv_config: KVConfig):
        self._kv_cache_name, self._device, self._dtype, self._kv_config = kv_cache, device, dtype, kv_config
        self._workspaces = WorkspacePool(device, owner=kv_cache)
        # label to the wrapper it attends on, this step's and a step planned ahead's
        self._current_plan_states: dict = {}
        self._preplan_states: dict = {}
        self._preplanned = False

    def bind_dependencies(self, resources) -> None:
        super().bind_dependencies(resources)
        # a placement stripes the pool's first group alone; a window group is whole on every partner
        placement = resources[self._kv_cache_name].placement if self._group_idx == 0 else None
        if placement is not None:
            self._placement = placement
            wrappers = {SPPlacement: SPContextParallelWrapper, TPPlacement: TPContextParallelWrapper}
            self._placed = wrappers[type(placement)]
            cfg = self._kv_config
            self._bind_placement(self._placed.local_geometry(placement, cfg.tokens_per_page, cfg.num_qo_heads))

    @abstractmethod
    def _bind_placement(self, geometry: dict[str, int]) -> None:
        """Takes on this rank's ``page_size`` and ``num_qo_heads`` over the pool."""

    @abstractmethod
    def paged_kernel(
        self, workspace: torch.Tensor, decode: bool, kwargs: dict, max_total_tokens: int | None,
    ) -> PagedKernel:
        """The paged kernel over this rank's slots, for a one-token-a-row step or not, from the
        backend's wrapper arguments ``kwargs`` with the placed geometry; or, with ``page_size`` 1,
        over pages of one slot. A captured one's sizes are ``batch_size``, ``max_num_pages`` and
        ``max_total_tokens``."""

    def own_tokens_kernel(
        self, workspace: torch.Tensor, kwargs: dict, captured: "ShareCapture | None", whole: bool,
    ) -> "OwnTokensKernel":
        """The kernel a multi-token step attends its own tokens on, at this rank's own heads: for
        rows ``whole`` (each over its own tokens, TP placement) or not (SP's zigzag share, whose two
        chunks' keys overlap), sized for ``captured``. One-slot pages over ``paged_kernel``, which
        take any rows with no copy."""
        kwargs = {**kwargs, "page_size": 1, "num_qo_heads": self._kv_config.num_qo_heads}
        if captured is None:
            return OneSlotPages(self.paged_kernel(workspace, False, kwargs, None), self._dtype)
        # a row's keys are at most the bucket's, and a zigzag row has two chunks; the padding and
        # leftover rows' one key each fit in the batch_size spare indices the kernel adds
        kwargs.update(batch_size=captured.rows, max_num_pages=2 * captured.tokens)
        return OneSlotPages(self.paged_kernel(workspace, False, kwargs, captured.queries), self._dtype, captured)

    def _context_parallel_wrapper(
        self, label: str, slot: int, decode: bool, kwargs: dict, max_total_tokens: int | None = None,
    ):
        """The ``ContextParallelWrapper`` a step attends a placed pool on: the context's kernel and,
        for a step that isn't one token a row, its own tokens'.

        Both take the label's workspace although both are planned for the one step: a FlashInfer
        wrapper keeps its plan in an int workspace of its own, and uses this one only for the
        split-KV partials of a ``run``, which it merges within that ``run``; the two run one after
        the other on one stream."""
        workspace = self._workspaces.get(label, slot)
        context = self.paged_kernel(workspace, decode, kwargs, max_total_tokens)
        if not isinstance(context, PagedKernel):
            raise ValueError(f"attention over a placed pool takes a PagedKernel, not a {type(context).__name__}")
        new = None if decode else self._placed.own_tokens(
            self, self._placement, self._device, workspace, kwargs, max_total_tokens,
        )
        return self._placed(
            self._placement, self._kv_config.tokens_per_page, self._dtype, context, new, self._device,
            kwargs.get("batch_size"), max_total_tokens,
        )

    def step_exchanges(self, label: str | None = None) -> bool:
        if not super().step_exchanges(label):
            return False
        return self._placement is None or self._shard.split_range(label or self._default_label) is not None

    def _exchange_over_pool(self, run, q, k, v, r):
        if self._placement is None:
            return super()._exchange_over_pool(run, q, k, v, r)
        # stored by position, heads over TP: every rank attends a copied step, and a split step's
        # tokens are gathered or passed round
        if r is None:
            return run(q, k, v)
        return (ring if self._split_exchange == "ring" else all_gather)(run, q, k, v, r)

    @torch.compiler.disable
    def reads_step_kv(self, label: str | None = None) -> bool:
        # over a placed pool, a step that attends its own tokens apart from the pool
        if self._placement is not None:
            return self._current_plan_states[label or self._default_label].reads_step_kv
        return super().reads_step_kv(label)

    def clear_preplan(self):
        if self._placement is not None:
            # the dropped plan's H2Ds went on the plan stream, which the step that runs instead
            # waits on no event from, so its own-token wrappers must not skip their plans
            for wrapper in self._preplan_states.values():
                wrapper.forget_plan()
        # rebind rather than clear: a consumed preplan dict is the live one
        self._preplanned = False
        self._preplan_states = {}

    @torch.compiler.disable
    def _attend_placed(
        self, label: str, q: torch.Tensor, kv_cache_layer: torch.Tensor, k: torch.Tensor | None, v: torch.Tensor | None,
    ) -> torch.Tensor:
        """``run`` over a placed pool (``ContextParallelWrapper.attend``)."""
        if self._shard is not None:
            self._shard.check_bypass(label, "attention run")
        return self._current_plan_states[label].attend(q, kv_cache_layer, k, v)


def own_queries(indptrs: PagedIndptrs, r: SeqRange, page_size: int, causal: bool) -> PagedIndptrs:
    """A split label's plan under ``kv_gather`` over layers every rank stores whole: this rank's
    piece of each row it holds any of (``SeqRange.row_pieces``), over the row's stored context and
    the step's keys up to the piece's end (causal; the row's whole length otherwise),
    bottom-right aligned, as the logical plan ``indptrs`` lays the row's pages out."""
    qo = indptrs.qo_indptr.numpy().astype(np.int64)
    spans = np.diff(qo)
    stored = indptrs.kv_lens.numpy().astype(np.int64) - spans
    pieces = r.row_pieces(spans.tolist())
    mine = pieces[r.group.rank]
    rows = np.flatnonzero(mine)
    ends = (stored + (pieces[: r.group.rank + 1].sum(0) if causal else spans))[rows]
    pages = -(-ends // page_size)
    kv_start = indptrs.paged_kv_indptr.numpy().astype(np.int64)[rows]
    indices = indptrs.paged_kv_indices.numpy()
    return PagedIndptrs(
        qo_indptr=torch.from_numpy(np.concatenate([[0], np.cumsum(mine[rows])]).astype(np.int32)),
        paged_kv_indptr=torch.from_numpy(np.concatenate([[0], np.cumsum(pages)]).astype(np.int32)),
        paged_kv_indices=torch.from_numpy(np.concatenate(
            [indices[start:start + n] for start, n in zip(kv_start, pages, strict=True)],
        ).astype(np.int32)),
        paged_kv_last_page_len=torch.from_numpy((ends - (pages - 1) * page_size).astype(np.int32)),
        kv_lens=torch.from_numpy(ends.astype(np.int32)).as_subclass(HostLens),
    )


class PlanCacheKey(NamedTuple):
    """Fingerprint of a wrapper ``plan`` call's inputs. When it is unchanged
    between steps the re-plan is skippable."""
    q_seq_lens: tuple
    # the int32 arrays' bytes; the indptr says which pages are whose
    page_indptr: bytes
    page_indices: bytes
    last_page_lens: bytes


class EagerSlotKey(NamedTuple):
    """One eager wrapper — the counterpart of ``CGSlotKey``, slotted for the
    same reason (FlashInfer's plan stages into a pinned buffer per wrapper)."""
    label: str
    slot: int
    # decode and prefill take different wrapper classes
    is_decode: bool = False
    # a ring step's (`RingAttentionWrapper`), beside the label's copied one
    ring: bool = False


AttentionWrapper = FlashInferPrefillWrapper | FlashInferDecodeWrapper


def captured_page_capacity(
    num_rows: int, num_tokens: int, kv_config: PagedKVConfig, group: KVGroup | None = None,
) -> int:
    """Page ids a captured wrapper's index buffer holds for a bucket of ``num_rows`` rows and
    ``num_tokens`` tokens, in pages of ``group`` (the pool's first by default).

    Per row, since rows that matched one cached prefix all name its pages, and at least the
    bucket's own sink pages. In a pool that keeps a window, the window's group names a window
    a row plus the step; any other group's rows share cached prefixes too, so each names at
    most a whole sequence."""
    group = group or kv_config.groups[0]
    step_pages = -(-num_tokens // group.page_size)
    if group.retention is not None:
        # a page more per row, which a row's share of the step can cross into
        return num_rows * (group.retention.max_pages(group.page_size) + 1) + step_pages
    if len(kv_config.groups) > 1:
        per_row = min(kv_config.num_units, -(-kv_config.max_seq_len // group.page_size))
        return max(num_rows * per_row, step_pages + num_rows)
    return max(num_rows * kv_config.max_num_pages, step_pages + num_rows)


def one_token_rows(rows: int, tokens: int, force_prefill: bool) -> bool:
    """Whether a step is the decode kernel's kind, every row querying one token: from a captured
    bucket's shape (fixed for its graph) or an eager plan's."""
    return not force_prefill and rows == tokens

