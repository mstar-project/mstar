"""Paged attention through FlashInfer's prefill/decode wrappers."""

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch

from mstar.engine.resources.attn.base import (
    AttentionWrapper,
    EagerSlotKey,
    PlacedAttention,
    captured_page_capacity,
    one_token_rows,
    own_queries,
    vllm_decode_geometry_refusal,
)
from mstar.engine.resources.attn.config import (
    FA3_VERIFY_MAX_ROWS,
    FA3_VERIFY_MAX_SPAN,
    AttentionStep,
    VerifyBackend,
    refuse_context_only,
)
from mstar.engine.resources.attn.workspace import Workspace
from mstar.engine.resources.attn.wrappers import (
    FlashInferDecodeWrapper,
    FlashInferMixedWrapper,
    FlashInferPrefillWrapper,
    FmhaBlockWrapper,
    FmhaDecodeWrapper,
    check_flashinfer_head_dim,
    fmha_decode_applies,
)
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.context_parallel import KeyRows, OwnTokensKernel, RingAttentionWrapper, SPPlacement
from mstar.engine.resources.kv.cache import kv_planes
from mstar.engine.resources.kv.config import KVLayout, PagedKVConfig
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.plan import KVPlanOutputs, PagedIndptrs
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import BucketKey, SlotLease, StepContext
from mstar.platforms import current_platform
from mstar.utils.h2d import PinnedStager, to_device_nonblocking
from mstar.utils.profiler import PhaseLaps

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper
    from mstar.engine.resources.attn.rel_bias import TritonBlockWrapper
    from mstar.engine.resources.context_parallel import ShareCapture
    from mstar.engine.resources.resident import CapturedResidentStep


class FlashInferManager(PlacedAttention):
    supports_split_steps = True
    supports_drop = True

    def __init__(
        self,
        kv_cache: str,
        device: torch.device,
        dtype: torch.dtype,
        kv_config: PagedKVConfig,
        backend: str="auto",
        splits: tuple[CombinedSplit, ...] = (),
        max_rows_in_combined: Mapping[str, int | None] | None = None,
        decode_tensor_cores: bool = True,
        sliding_window: int | None = None,
        decode_fmha: bool = False,
        layers: tuple[int, ...] | None = None,
        sm_scale: float | None = None,
        hide_last: int = 0,
        verify_span: int = 1,
        verify_backend: VerifyBackend = VerifyBackend.AUTO,
        block_queries: bool = False,
        node_dtype: torch.dtype | None = None,
    ):
        super().__init__(kv_cache, device, dtype, kv_config)
        # the keys each row appends that its queries don't see (`AttentionConfig.hide_last`), cut off the host plan
        self._hide_last = hide_last
        if hide_last:
            # a split step plans each rank's share of a row, which the cut doesn't follow
            self.supports_split_steps = False
        self._splits = {split.combined_walk: split for split in splits}
        self._max_rows_in_combined = max_rows_in_combined or {}
        # False where decode without tensor cores is faster (FlashInfer on
        # ROCm, see `flashinfer_kwargs`)
        self._decode_tensor_cores = decode_tensor_cores
        # FlashInfer counts preceding positions; M* counts the current token too.
        self._window_left = -1 if sliding_window is None else sliding_window - 1
        # The index of the group of the pool's layers this reads (`PagedKVConfig.groups`): the
        # group of the layers it declares, else the first, the layers no window is kept for.
        groups = kv_config.groups
        self._group_idx = next(g for g, group in enumerate(groups) if layers[0] in group.layers) if layers else 0
        self._group = groups[self._group_idx]
        # the layers it runs, where the pool's layers are in more than one group: the ones it
        # declares, or the first group's
        self._layers = None
        if len(groups) > 1:
            self._layers = frozenset(layers or self._group.layers)

        # persistent, because constructing one allocates FlashInfer's own
        # workspaces and is far from free per step
        self._eager_plan_states: dict[EagerSlotKey, AttentionWrapper] = {}
        self._cg_plan_states: dict[CGSlotKey, AttentionWrapper] = {}

        check_flashinfer_head_dim(kv_config.head_dim, device)     # at load, not at the first plan
        self._wrapper_kv_kwargs = dict(
            num_qo_heads=kv_config.num_qo_heads,
            num_kv_heads=kv_config.num_kv_heads,
            head_dim=kv_config.head_dim,
            page_size=self._group.page_size,
            max_num_pages=kv_config.num_units,
            device=device,
            backend=backend,
            sm_scale=sm_scale,
        )
        self._decode_fmha = (
            decode_fmha and dtype == torch.bfloat16 and sliding_window is None
            and fmha_decode_applies(device)
        )
        self._sm_scale = sm_scale

        # The step's query offsets by request where its plan's rows aren't its requests, for `select_last_hidden`: a
        # split label's whole step (`kv_gather` plans this rank's queries alone), and a step planned a query a row
        # (`PagedIndptrs.per_query`), a capture's in a buffer of its own (`_query_offsets`). A pre-plan's apart, as
        # its wrappers are.
        self._step_qo: dict[str, torch.Tensor] = {}
        self._preplan_qo: dict[str, torch.Tensor] = {}
        self._cg_qo: dict[CGSlotKey, torch.Tensor] = {}
        # walk -> whether its captured decode kernels see a row's length per replay
        self._repeat_walks: dict[str, bool] = {}

        self._verify_span = verify_span
        # whether every query of a row sees the same keys (`AttentionConfig.block_queries`)
        self._block_queries = block_queries
        page_dtype = kv_config.dtype or node_dtype or dtype
        kv_config.select_draft_layout(device, page_dtype)
        self._block_fmha = self._block_kernel(verify_backend, page_dtype)
        self._block_stager: PinnedStager | None = None
        # whether causal verify steps or ones hiding keys run on FA3's paged kernel, and its eager wrappers
        self._verify_fa3 = verify_span > 1 and self._verify_on_fa3(verify_backend, verify_span, sliding_window)
        self._verify_wrappers: dict[tuple[str, int], "FA3PagedWrapper"] = {}
        # the resident captures (bucket, slot) whose graph fills its block wrapper's plan (`resident_gather`): per slot,
        # since each slot's capture decided its own wrapper (`_block_wrapper`)
        self._graph_planned: set[tuple[BucketKey, int]] = set()

    @property
    def _block_without_hidden_keys(self) -> bool:
        return self._block_queries and not self._hide_last

    def _block_kernel(
        self, backend: VerifyBackend, page_dtype: torch.dtype,
    ) -> "type[FmhaBlockWrapper | TritonBlockWrapper] | None":
        """The wrapper for captured verify blocks whose queries see the same keys, or None for the paged kernels.
        Both wrappers plan in the graph off their group's tables, so the walk's verify can plan ahead."""
        if self._verify_span == 1 or not self._block_without_hidden_keys:
            return None
        if fmha_decode_applies(self._device) and self._kv_config.layout is KVLayout.NHD:
            # trtllm-gen reads a row's keys once per query. On SM10x only interleaved pages support
            # vLLM's launch, which reads the keys once per block.
            if self._dtype != torch.bfloat16:
                return None
            kernel = FmhaBlockWrapper
        else:
            if backend is not VerifyBackend.AUTO:
                return None
            reason = self._triton_block_refusal(page_dtype)
            if reason is not None:
                logger.info("attention over KV %r: verify blocks stay on the paged kernels, since %s",
                            self._kv_cache_name, reason)
                return None
            from mstar.engine.resources.attn.rel_bias import TritonBlockWrapper

            kernel = TritonBlockWrapper
        logger.info("attention over KV %r group %d: fixed verify blocks use %s where the capture can run it",
                    self._kv_cache_name, self._group_idx, kernel.__name__)
        return kernel

    def _triton_block_refusal(self, page_dtype: torch.dtype) -> str | None:
        # Check the device before importing the NVIDIA kernels.
        kv = self._kv_config
        reason = vllm_decode_geometry_refusal(self._device, kv.head_dim, page_dtype)
        if reason is not None:
            return reason
        if self._sm_scale is not None and self._sm_scale != kv.head_dim ** -0.5:
            return f"the draft launch takes the default scale, not sm_scale {self._sm_scale}"
        from mstar.engine.resources.attn.rel_bias_vllm import decode_tile_fits

        # Fitting the whole block in the decode tile also fits one token's heads in the Triton tile.
        group = kv.num_qo_heads // kv.num_kv_heads
        if not decode_tile_fits(self._verify_span, group):
            return f"the decode tile doesn't hold verify span {self._verify_span} x GQA group {group}"
        return None

    def _verify_on_fa3(self, backend: VerifyBackend, span: int, sliding_window: int | None) -> bool:
        """Whether verify steps run on FA3's paged kernel. ``auto`` takes it wherever it can run
        this pool's verify steps and FlashInfer elsewhere; ``fa3`` is refused here, at load, where it can't."""
        if backend is VerifyBackend.FLASHINFER:
            return False
        reason = self._fa3_verify_refusal(span, sliding_window)
        if reason is None:
            return True
        if backend is VerifyBackend.FA3:
            raise ValueError(
                f"attention over KV {self._kv_cache_name!r}: verify_backend fa3, but {reason}: name auto or flashinfer"
            )
        if self._block_fmha:
            return False
        # on Hopper, where FA3 measured faster than FlashInfer's default kernel, the reason is worth acting on
        log = logger.warning if current_platform.cuda_capability(self._device) == (9, 0) else logger.info
        log("attention over KV %r: verify steps run on FlashInfer, since FA3's paged kernel can't: %s",
            self._kv_cache_name, reason)
        return False

    def _fa3_verify_refusal(self, span: int, sliding_window: int | None) -> str | None:
        """Why FA3's paged kernel can't run this pool's verify steps of up to ``span`` queries, or None."""
        if self._block_without_hidden_keys:
            return "a non-causal block that hides no keys never runs on FA3"
        from mstar.engine.resources.attn.fa3_paged import fa3_paged_unavailable_reason

        cfg = self._kv_config
        group = cfg.num_qo_heads // cfg.num_kv_heads
        reason = fa3_paged_unavailable_reason(self._device, cfg.head_dim, self._dtype)
        if reason is not None:
            return reason
        if self._sm_scale is not None:
            return f"the wrapper runs the kernel's default scale, not sm_scale {self._sm_scale}"
        if sliding_window is not None:
            return "the wrapper plans no sliding window"
        if cfg.context_parallel:
            return "the pool is placed over ranks (context_parallel)"
        if span > FA3_VERIFY_MAX_SPAN:
            return f"verify span {span} is past the widest it is checked at, {FA3_VERIFY_MAX_SPAN}"
        if span * group > FA3_VERIFY_MAX_ROWS:
            return (f"over 128-token pages its causal kernel reads past a row's length once span x GQA group "
                    f"passes {FA3_VERIFY_MAX_ROWS}, and verify span {span} x group {group} is {span * group}")
        return None

    def bind_dependencies(self, resources) -> None:
        # the pool, built, has paged its groups for its placement (`PagedKVConfig.placed_groups`)
        self._group = self._kv_config.groups[self._group_idx]
        self._wrapper_kv_kwargs["page_size"] = self._group.page_size
        super().bind_dependencies(resources)
        # every attention over the pool: a window's layers are whole on every partner, so not placed,
        # but they prefill in the same node's lockstep steps
        if isinstance(resources[self._kv_cache_name].placement, SPPlacement):
            self._check_fa2_over_sp()

    def _check_fa2_over_sp(self) -> None:
        """Over an SP-placed pool: one such server hung at its first 32k prefill on fa2 and the cause
        isn't known (#1363), so a prefill on fa2 is warned of. Read from the config and the GPU, so
        every rank of the node decides alike."""
        capability = current_platform.cuda_capability(self._device)
        # FlashInfer has fa3 for SM90 only (`_check_window_pool`)
        fa3 = capability is not None and capability[0] == 9
        backend = self._wrapper_kv_kwargs["backend"]
        # an explicit fa2 on any GPU; `auto` where the capability says FlashInfer has no fa3
        on_fa2 = (backend == "fa2" and self._device.type == "cuda") or (
            backend == "auto" and capability is not None and not fa3
        )
        if on_fa2:
            logger.warning(
                "attention %r over SP-placed KV pool %r prefills on FlashInfer's fa2 kernel; an unexplained "
                "one-off lockstep hang in an fa2 prefill is still open (#1363)",
                self._resource_key, self._kv_cache_name,
            )

    def _bind_placement(self, geometry: dict[str, int]) -> None:
        if geometry["num_qo_heads"] != self._kv_config.num_qo_heads and not self._decode_tensor_cores:
            # a rank attending every partner's query heads over its one KV head (TP placement) forms
            # a GQA group FlashInfer's CUDA-core decode can have no kernel for
            self._decode_tensor_cores = True
            logger.info(
                "attention over context-parallel KV pool %r decodes on tensor cores although "
                "decode_tensor_cores is off: a TP-placed rank's query heads over its one KV head can form "
                "a group FlashInfer's CUDA-core decode has no kernel for", self._kv_cache_name,
            )
        if self._decode_fmha:
            logger.info(
                "attention over context-parallel KV pool %r decodes on FlashInfer's paged kernel although "
                "decode_fmha is on: the merge needs each partial's lse", self._kv_cache_name,
            )
        capability = current_platform.cuda_capability(self._device)
        if capability is not None and capability >= (10, 0) and self._wrapper_kv_kwargs["backend"] == "auto":
            # from SM100 auto can send short rows to cuDNN, whose lse the merge isn't known to
            # read right (`_check_window_pool` resolves it the same way)
            self._wrapper_kv_kwargs["backend"] = "fa2"
            logger.info(
                "attention over context-parallel KV pool %r plans on fa2 for flashinfer_backend 'auto'",
                self._kv_cache_name,
            )
        self._wrapper_kv_kwargs.update(geometry)
        cfg = self._kv_config
        self._new_kwargs = dict(
            num_qo_heads=cfg.num_qo_heads, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim,
            device=self._device, backend=self._wrapper_kv_kwargs["backend"], q_data_type=self._dtype,
            sm_scale=self._sm_scale,
        )

    def max_repeats(self, step, ctx) -> int:
        """Whether every wrapper of the walk's captures sees each replay's lengths
        (`supports_repeats`)."""
        walk = ctx.graph_walk
        allowed = self._repeat_walks.get(walk)
        if allowed is None:
            wrappers = [w for key, w in self._cg_plan_states.items() if key.bucket.graph_walk == walk]
            allowed = self._repeat_walks[walk] = bool(wrappers) and all(w.supports_repeats for w in wrappers)
        return ANY_REPEATS if allowed else 1

    def resident_refusal(self) -> str | None:
        # Fixed blocks hiding no keys read their group's tables on trtllm-gen (NHD on SM10x) or, under auto, vLLM's
        # block kernel (`_block_kernel`). Causal verify and blocks hiding keys read the tables on FA3. FlashInfer's
        # paged kernels plan both kinds of read on the host (`resident_gather`).
        if self._block_fmha:
            return None
        if self._group_idx:
            # a lengths-only plan of the pool (`KVResidentTables.decode_indptrs`) and FA3's gather hold the first
            # group's pages
            return "a group past the first plans its pages on FlashInfer's host plan"
        if self._window_left >= 0:
            return "a causal sliding window plans its pages on FlashInfer's host plan"
        if self._verify_span > 1 and not self._verify_fa3:
            return f"its verify steps of {self._verify_span} entries a row read their pages on FlashInfer's host plan"
        if self._hide_last and not self._verify_fa3:
            return "hide_last cuts each row's keys on the host plan, which a resident step's graph builds itself"
        return None

    def resident_span(self) -> int:
        # The verify kernels read a whole block a row off the tables (`resident_refusal`)
        return self._verify_span

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        # planned per label of its KV cache's plan, so its wrapper is under that stream's label
        pool, stream = self._kv_cache_name, step.streams[self._kv_cache_name]
        wrapper = self._cg_plan_states.get(CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label))
        if self._block_fmha:
            if not isinstance(wrapper, self._block_fmha) or stream.reads or wrapper.span != stream.span:
                # a capture its plan kept on FlashInfer's paged kernels (`_block_wrapper`): planned on the host, off
                # its group's pages, so asynchronous verify refuses the walk, and `auto` verifies synchronously
                step.host_planned = True
                step.host_pages.add(pool)
                return
            group = step.group_tables[pool][self._group_idx]
            wrapper.gather_block(step.store, step.slots, step.buffers.kv_len[pool], group)
            step.reads_tables = True
            # the host plans none of it, even where another resource's plan stays on the host
            self._graph_planned.add((step.bucket, step.slot))
            return
        if stream.span > 1 or self._hide_last:
            from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper

            if not isinstance(wrapper, FA3PagedWrapper) or stream.reads or wrapper.span != stream.span:
                # a host plan of a resident step plans one query a row, and none cuts hidden keys
                raise ValueError(f"attention over KV {pool!r}: a resident step of {stream.span} entries a row on walk "
                                 f"{step.bucket.graph_walk!r}, which only FA3's verify kernel of that span reads")
        if wrapper is not None and wrapper.plans_in_graph and not stream.reads:
            table = step.group_tables[pool][0].table
            wrapper.gather_resident(step.store, step.slots, step.buffers.kv_len[pool], table.stride, table.col)
            step.reads_tables = True
            return
        step.host_planned = True
        if wrapper is not None and wrapper.supports_gather_resident and not stream.reads:
            # the paged arrays come off the tables; the host plans the schedule alone
            table = step.group_tables[pool][0].table
            wrapper.gather_resident(step.store, step.slots, step.buffers.kv_len[pool], table.stride, table.col)
            step.lengths_only.add(pool)
        else:
            step.host_pages.add(pool)

    def _check_layer(self, layer_idx: int) -> None:
        """Over a pool of more than one group, ``layer_idx`` must be a layer this attention runs,
        since its plans address only that group's pages. Checked in Python, so at eager and
        capture time only: warmup and capture raise a miswired layer at startup."""
        if self._layers is not None and layer_idx not in self._layers:
            raise ValueError(
                f"layer {layer_idx} of KV {self._kv_cache_name!r} isn't one this attention runs "
                f"({sorted(self._layers)})"
            )

    @torch.compiler.disable
    def set_default_layer_idx(self, layer_idx: int) -> None:
        self._check_layer(layer_idx)
        self._default_layer_idx = layer_idx

    def fingerprint(self) -> bytes:
        if self._window_left == -1 and self._sm_scale is None and not self._hide_last:
            return super().fingerprint()
        # the window, scale and hidden keys shape every later layer's K/V; hiding none keeps the fingerprint it had
        hidden = (self._hide_last,) if self._hide_last else ()
        return fingerprint(type(self).__name__, self._window_left, self._sm_scale, *hidden)

    def _verify_wrapper(self, label: str, num_rows: int, lease: SlotLease | None, slot: int) -> "FA3PagedWrapper":
        """FA3's paged wrapper for a verify step, of rows of up to the pool's verify span: per (bucket,
        slot, label) among the captured wrappers under a lease, and per (label, slot) eager."""
        # imported here, so a node that never verifies on FA3 never loads flash_attn_3
        from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper

        captured = lease is not None
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label) if captured else (label, slot)
        wrapper = (self._cg_plan_states if captured else self._verify_wrappers).get(key)
        if wrapper is None:
            page_size = self._group.page_size
            # every verify step this attention routes here is one kind: causal, or a draft block's (`hide_last`,
            # which refuses a causal step) over the keys the host plan already cut
            wrapper = FA3PagedWrapper(
                page_size=page_size, table_width=self._kv_config.block_table_width(page_size), device=self._device,
                span=self._verify_span, causal=not self._hide_last, batch_size=num_rows, accelerator_graph=captured,
                dtype=self._dtype, hidden=self._hide_last,
            )
            (self._cg_plan_states if captured else self._verify_wrappers)[key] = wrapper
        if not isinstance(wrapper, FA3PagedWrapper):
            raise ValueError(f"attention over KV {self._kv_cache_name!r}: captured bucket {lease.bucket} plans a "
                             f"verify step at {label!r}, and its graph holds another kind's kernel")
        return wrapper

    def _captured_on_fa3(self, lease: SlotLease, label: str) -> bool:
        """Whether a bucket's graph at ``label`` holds FA3's verify kernel, which no other step may replay."""
        from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper

        captured = self._cg_plan_states.get(CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label))
        return isinstance(captured, FA3PagedWrapper)

    def _cg_wrapper(
        self, lease: SlotLease, label: str, num_rows: int, force_prefill: bool,
    ) -> AttentionWrapper:
        """The captured-graph wrapper for one (bucket, slot, label).

        Built on the first plan for that key rather than up front: which labels
        a walk plans under is the step's to declare, and the first plan for a
        bucket runs during capture, before the graph is recorded, so the wrapper
        is just as persistent either way.

        ``num_rows`` is the qo_indptr row count this label actually plans —
        the FlashInfer batch_size for CUDA-graph mode, which must stay fixed
        for the wrapper's lifetime. It equals ``bucket.bs`` (one row per
        request) for an ordinary label, but a label that combines several
        source labels into one plan (e.g. cond+uncond batched CFG) always
        contributes several rows per request; using ``bucket.bs`` there
        under-allocates the wrapper's fixed buffers and every later plan()
        call overruns them with a "runtime batch size" mismatch.
        """
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        wrapper = self._cg_plan_states.get(key)
        if wrapper is not None:
            return wrapper

        bucket = lease.bucket
        workspace = self._workspaces.get(label, lease.slot)
        kv_kwargs = {
            **self._wrapper_kv_kwargs,
            "max_num_pages": captured_page_capacity(num_rows, bucket.num_tokens, self._kv_config, self._group),
        }
        split = self._splits.get(bucket.graph_walk)
        if self._placement is not None:
            # the mixed wrapper is not used: the context wrapper takes rows of any length
            wrapper = self._context_parallel_wrapper(
                label, lease.slot, one_token_rows(bucket.bs, bucket.num_tokens, force_prefill),
                dict(batch_size=num_rows, accelerator_graph=True, **kv_kwargs), bucket.num_tokens,
            )
        elif split is not None:
            # its own workspaces: both wrappers are planned for the one step
            decode_workspace = self._workspaces.get(f"{label}.split_decode", lease.slot)
            wrapper = FlashInferMixedWrapper(
                decode_workspace=decode_workspace,
                max_pages_per_row=self._kv_config.block_table_width(self._group.page_size),
                prefill_workspace=self._workspaces.get(f"{label}.split_prefill", lease.slot),
                batch_size=num_rows,
                max_total_tokens=bucket.num_tokens,
                max_prefill_rows=split.max_prefill_rows(
                    self._max_rows_in_combined, num_rows,
                ),
                use_tensor_cores=self._decode_tensor_cores,
                decode_wrapper=self._fmha_wrapper(decode_workspace, num_rows),
                **kv_kwargs,
            )
        elif one_token_rows(bucket.bs, bucket.num_tokens, force_prefill):
            wrapper = self._fmha_wrapper(workspace, num_rows) or FlashInferDecodeWrapper(
                workspace_buffer=workspace,
                batch_size=num_rows,
                accelerator_graph=True,
                use_tensor_cores=self._decode_tensor_cores,
                **kv_kwargs,
            )
        else:
            wrapper = FlashInferPrefillWrapper(
                workspace_buffer=workspace,
                batch_size=num_rows,
                max_total_tokens=bucket.num_tokens,
                max_pages_per_row=self._kv_config.block_table_width(self._group.page_size),
                accelerator_graph=True,
                **kv_kwargs,
            )
        self._cg_plan_states[key] = wrapper
        return wrapper

    def _block_wrapper(
        self, lease: SlotLease, label: str, indptrs: PagedIndptrs,
    ) -> "FmhaBlockWrapper | TritonBlockWrapper | None":
        """The block wrapper of a captured verify step (`_block_kernel`), per (bucket, slot, label), or
        None to keep the step on FlashInfer's paged kernels: a bucket that isn't a block of 2 to `verify_span` queries
        a row, a step whose rows add fewer (each query reads the token at its slot of its row's block, and a packed
        step's tokens sit elsewhere), or a geometry trtllm-gen has no kernel for. Decided at the key's first plan,
        which its capture keeps."""
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        wrapper, bucket = self._cg_plan_states.get(key), lease.bucket
        span, rest = divmod(bucket.num_tokens, bucket.bs)
        added = np.diff(indptrs.qo_indptr.numpy())
        rows = np.count_nonzero(added)
        # the bucket's padding rows, past its real ones, add none
        blocks = bool((added[:rows] == span).all()) and not added[rows:].any()
        if self._block_fmha is not FmhaBlockWrapper:
            # The Triton launch holds one row per request, including padding.
            blocks = blocks and len(added) == bucket.bs
        if isinstance(wrapper, self._block_fmha):
            if not blocks:
                raise ValueError(f"attention over KV {self._kv_cache_name!r}: captured bucket {bucket} runs a verify "
                                 f"block of {span} queries a row at {label!r}, and a row of this step adds fewer")
            return wrapper
        if wrapper is not None or rest or not 1 < span <= self._verify_span or not blocks:
            return None
        config = self._kv_config
        if self._block_fmha is FmhaBlockWrapper:
            wrapper = FmhaBlockWrapper(
                workspace_buffer=self._workspaces.get(label, lease.slot), num_qo_heads=config.num_qo_heads,
                num_kv_heads=config.num_kv_heads, head_dim=config.head_dim, page_size=self._group.page_size,
                batch_size=bucket.bs, max_seq_len=config.max_seq_len, device=self._device, span=span,
                window=self._window_left + 1, sm_scale=self._sm_scale,
            )
            if not wrapper.has_kernel(config.head_dim, config.num_qo_heads):
                return None
        else:
            if self._block_stager is None:
                self._block_stager = PinnedStager(torch.int32)
            wrapper = self._block_fmha(config, self._device, self._group.page_size, bucket.bs, span,
                                       self._window_left + 1, self._block_stager)
        self._cg_plan_states[key] = wrapper
        return wrapper

    def _query_offsets(
        self, lease: SlotLease | None, label: str, qo_indptr: torch.Tensor | None = None, span: int = 0,
    ) -> torch.Tensor:
        """``qo_indptr``, a step's query offsets by request, on the device for `select_last_hidden`, where its plan
        has a row a query: a capture's in the buffer its graph's select reads, as many as its first plan's (a combined
        label's outnumber its bucket's rows), which each host plan of it refills. With ``span``, a capture whose every
        row, padding rows too, is a block of that many on any replay (`_block_wrapper`), set once."""
        if lease is None:
            return to_device_nonblocking(qo_indptr, self._device)
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        buf = self._cg_qo.get(key)
        if buf is not None and span:
            return buf
        if span:
            qo_indptr = torch.arange(lease.bucket.bs + 1, dtype=torch.int32) * span
        if buf is None:
            buf = self._cg_qo[key] = torch.empty_like(qo_indptr, device=self._device)
        buf.copy_(to_device_nonblocking(qo_indptr, self._device))
        return buf

    def _fmha_wrapper(self, workspace: Workspace, num_rows: int) -> FmhaDecodeWrapper | None:
        """The fmha decode wrapper for a capture at ``num_rows``, or None to
        stay on the paged decode kernel (not asked for, or none for this geometry)."""
        if not self._decode_fmha:
            return None
        config = self._kv_config
        wrapper = FmhaDecodeWrapper(
            workspace_buffer=workspace,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            page_size=self._group.page_size,
            batch_size=num_rows,
            max_seq_len=config.max_seq_len,
            device=self._device,
            sm_scale=self._sm_scale,
        )
        return wrapper if wrapper.has_kernel(config.head_dim, config.num_qo_heads) else None

    def _ring_wrapper(self, label: str, slot: int):
        """The eager ``RingAttentionWrapper`` a split step of ``label`` plans on ``slot`` under the
        sequence shard's ``exchange: ring``: one context wrapper per partner, over the label's
        workspace (they run one after another on one stream). FlashInfer is the one backend that takes both split
        steps and a placed pool, which a ring needs."""
        key = EagerSlotKey(label=label, slot=slot, ring=True)
        wrapper = self._eager_plan_states.get(key)
        if wrapper is None:
            workspace = self._workspaces.get(label, slot)
            paged = [
                self.paged_kernel(workspace, False, dict(self._wrapper_kv_kwargs), None)
                for _ in range(self._placement.size)
            ]
            wrapper = self._eager_plan_states[key] = RingAttentionWrapper(
                self._placement, self._kv_config.tokens_per_page, self._dtype, paged, self._device,
            )
        return wrapper

    def _eager_wrapper(
        self, label: str, is_decode: bool, slot: int
    ) -> AttentionWrapper:
        """The persistent eager wrapper for one (label, kind, slot).

        Takes the workspace this slot's captured wrappers already hold: the
        two never run at once, since the pipeline retires step N before the
        host stages N+2 and a slot repeats no sooner than that.
        """
        key = EagerSlotKey(label=label, slot=slot, is_decode=is_decode)
        wrapper = self._eager_plan_states.get(key)
        if wrapper is None and self._placement is not None:
            wrapper = self._eager_plan_states[key] = self._context_parallel_wrapper(
                label, slot, is_decode, dict(self._wrapper_kv_kwargs),
            )
        if wrapper is None:
            kwargs = dict(self._wrapper_kv_kwargs)
            if is_decode:
                cls = FlashInferDecodeWrapper
                kwargs["use_tensor_cores"] = self._decode_tensor_cores
            else:
                cls = FlashInferPrefillWrapper
            wrapper = self._eager_plan_states[key] = cls(
                workspace_buffer=self._workspaces.get(label, slot), **kwargs,
            )
        return wrapper

    def paged_kernel(self, workspace, decode, kwargs, max_total_tokens):
        if decode:
            # on tensor cores under TP placement (`_bind_placement`)
            return FlashInferDecodeWrapper(
                workspace_buffer=workspace, use_tensor_cores=self._decode_tensor_cores, **kwargs,
            )
        return FlashInferPrefillWrapper(workspace_buffer=workspace, max_total_tokens=max_total_tokens, **kwargs)

    def own_tokens_kernel(self, workspace, kwargs, captured, whole):
        if not whole:
            return super().own_tokens_kernel(workspace, kwargs, captured, whole)
        # whole rows read their keys as contiguous runs, which the ragged prefill takes 1.06-1.16x
        # faster than one-slot pages on a captured step (H200, FA2 and FA3)
        from mstar.engine.resources.attn.ragged.wrappers import FlashInferRaggedPrefillWrapper

        ragged = FlashInferRaggedPrefillWrapper(
            workspace, max_num_segments=kwargs.get("batch_size"), max_total_tokens=captured and captured.tokens,
            accelerator_graph=kwargs.get("accelerator_graph", False), owns_padding=True, **self._new_kwargs,
        )
        return _WholeRows(ragged, captured)

    @property
    def supports_preplan(self):
        return True

    @property
    def force_double_buffer(self):
        # FlashInfer's plan stages the schedule into a pinned buffer it holds
        # per wrapper and H2Ds it on the stream (scheduler.cuh's
        # cudaMemcpyAsync out of page_locked_int_workspace_buffer), so one
        # wrapper per slot is what keeps plan(N+1) off step N's queued copy.
        return True

    def plan(self, step: AttentionStep, ctx: StepContext):
        if ctx.resident is not None and (
            (capture := (ctx.slot_lease.bucket, ctx.slot_lease.slot)) in ctx.resident.host_plan_free
            or capture in self._graph_planned
        ):
            return
        refuse_context_only(step, type(self).__name__)
        if self._window_left >= 0 and not step.causal and not self._block_queries:
            # FlashInfer counts a window back from each query, which on a non-causal step would see the keys after it
            # as well; only a draft block's window, whose queries see the same keys, plans one (`block_window`)
            raise ValueError("sliding_window requires causal attention, or a draft block's queries (block_queries)")
        if self._hide_last and step.causal:
            raise ValueError("hide_last hides keys of a non-causal step, and this step is causal")
        self.reset_default_cursors()
        lease = ctx.slot_lease
        assert not ctx.is_preplan or lease is not None, (
            "preplan requires a captured graph step: an eager wrapper shares its "
            "workspace with the captured one on the same slot"
        )
        assert not (self._preplanned and ctx.is_preplan), (
            "attention preplan is already pending; clear_preplan before "
            "planning a different step ahead"
        )
        if self._preplanned:
            # the wrappers were planned a step early against this same step's
            # KV plan; nothing left to do but promote them (a leased step, so copied)
            self._current_plan_states = self._preplan_states
            self._preplan_states = {}
            self._step_qo, self._preplan_qo = self._preplan_qo, {}
            self._preplanned = False
            return

        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"Attention Manager expected plan result from {self._kv_cache_name}"
        shard_plan = self._check_sequence_shard(ctx)
        if self._group_idx:
            plan_outputs = plan_outputs.groups[self._group_idx]

        # a preplan leases a different cg slot, so its wrappers and workspaces
        # are disjoint from the ones the in-flight forward reads
        plan_states = self._preplan_states if ctx.is_preplan else self._current_plan_states
        qo_states = self._preplan_qo if ctx.is_preplan else self._step_qo

        plan_states.clear()
        qo_states.clear()
        laps = PhaseLaps(f"{ctx.plan_phase}.attn.")
        # A draft block's window (`block_queries`, `DraftBlock.window`): every query of a row sees the last
        # `sliding_window` keys its row keeps, and FlashInfer counts a window back from each query. So each query plans
        # as a row of its own at its row's end (`PagedIndptrs.per_query`), past the keys `hide_last` cuts (only a
        # non-causal step hides any): a captured step as many rows as its bucket has tokens, which hold any layout of
        # its rows a replay brings. Any other window is causal, counted back from each query as FlashInfer's is.
        block_window = not step.causal and self._block_queries and self._window_left >= 0
        # this capture's pool plan holds lengths and no page ids (`ResidentPlanner.lengths_only`)
        lengths_only = ctx.resident is not None and (
            (lease.bucket, lease.slot, self._kv_cache_name) in ctx.resident.lengths_only
        )
        for label, kv_out in plan_outputs.items():
            # this label's split over the shard's ranks; a copied step (`COPIED`) splits none
            r = None if shard_plan is None else shard_plan.ranges.get(label)
            if block_window and (r is not None or self._placement is not None):
                raise ValueError("a draft block's window plans each query as a row of its own, which a split step or "
                                 "a placed pool doesn't plan")
            indptrs = kv_out.cpu_indptrs
            if self._hide_last:
                # no split step, placed pool or resident step reaches here (`supports_split_steps`,
                # `_build_backend`, `resident_refusal`), whose plans don't go through these indptrs
                indptrs = indptrs.hide_last(self._group.page_size, self._hide_last)
            # Both block kernels take every row of the bucket as one block of a span, which only a capture
            # whose replays keep its layout guarantees (`AttentionStep.fixed_layout`, as a DSpark verify step's rows
            # of k + 1 declare); a verify step's rows may otherwise take any span up to the pool's
            block = (
                self._block_wrapper(lease, label, indptrs)
                if self._block_fmha and lease is not None and step.verify and step.fixed_layout and not step.causal
                and shard_plan is None and self._placement is None else None
            )
            if block is not None:
                if isinstance(block, FmhaBlockWrapper):
                    # trtllm-gen masks a multi-query row causally, so give each query its own row
                    window = self._window_left + 1 if self._window_left >= 0 else self._kv_config.max_seq_len + 1
                    rows = indptrs.per_query(self._group.page_size, window, lease.bucket.num_tokens)
                    block.plan(window_left=self._window_left, **rows.to_kwargs_dict())
                    qo_states[label] = self._query_offsets(lease, label, span=block.span)
                else:
                    qo_states[label] = block.plan(indptrs)
                plan_states[label] = block
                continue
            if block_window:
                qo_states[label] = self._query_offsets(lease, label, indptrs.qo_indptr)
                indptrs = indptrs.per_query(self._group.page_size, self._window_left + 1,
                                            None if lease is None else lease.bucket.num_tokens)
            if r is not None and self._split_exchange == "kv_gather":
                # this rank's own queries over the whole step's keys, every rank storing the
                # group whole (eager only, `SeqShardSpec.eager`)
                assert lease is None, "a leased step split under kv_gather"
                own = own_queries(indptrs, r, self._group.page_size, step.causal)
                wrapper = self._eager_wrapper(label, False, ctx.slot)
                wrapper.plan(causal=step.causal, dtype=self._dtype, window_left=self._window_left,
                             **own.to_kwargs_dict())
                qo_states[label] = to_device_nonblocking(indptrs.qo_indptr, self._device)
                plan_states[label] = wrapper
                continue
            if r is not None and self._split_exchange == "ring":
                assert lease is None, "a leased step split under ring"
                wrapper = self._ring_wrapper(label, ctx.slot)
                wrapper.plan(kv_out, r.counts, causal=step.causal)
                plan_states[label] = wrapper
                continue
            if self._verify_fa3 and step.verify and (step.causal or self._hide_last):
                fa3 = self._verify_wrapper(label, indptrs.qo_indptr.shape[0] - 1, lease, ctx.slot)
                # A resident step's FA3 took its tables and lengths in the graph (`resident_gather`), and where
                # another attention reads the pool lengths-only the plan has no pages to stage
                if not lengths_only:
                    fa3.plan(dtype=self._dtype, **indptrs.to_kwargs_dict())
                plan_states[label] = fa3
                continue
            if self._verify_fa3 and lease is not None and self._captured_on_fa3(lease, label):
                raise ValueError(f"attention over KV {self._kv_cache_name!r}: captured bucket {lease.bucket} "
                                 f"verified on FA3 at {label!r}, and now plans a step that isn't a verify step")
            if lease is not None:
                num_rows = indptrs.qo_indptr.shape[0] - 1
                wrapper = self._cg_wrapper(lease, label, num_rows, ctx.force_prefill)
            else:
                is_decode = one_token_rows(len(indptrs.qo_indptr) - 1, int(indptrs.qo_indptr[-1]), ctx.force_prefill)
                wrapper = self._eager_wrapper(label, is_decode, ctx.slot)

            if self._placement is not None:
                laps.lap("wrapper")
                wrapper.plan(kv_out, causal=step.causal, real_rows=ctx.real_rows())
                laps.lap("wrapper_plan")
                plan_states[label] = wrapper
                continue
            # a placed pool never runs resident (`KVManager.resident_refusal`)
            if lengths_only:
                wrapper.plan_schedule(indptrs.paged_kv_indptr, indptrs.kv_lens)
                laps.lap("schedule")
                plan_states[label] = wrapper
                continue
            kwargs = indptrs.to_kwargs_dict()
            laps.lap("wrapper")
            # TODO: cache the latest plan state
            wrapper.plan(
                causal=step.causal, dtype=self._dtype, window_left=self._window_left,
                **kwargs,
            )
            laps.lap("wrapper_plan")
            plan_states[label] = wrapper

        self._preplanned = ctx.is_preplan

    ### Submodule-level functionality
    @torch.compiler.disable
    def qo_indptr_buf(self, label: str="main") -> torch.Tensor | None:
        if label in self._step_qo:
            return self._step_qo[label]
        if label not in self._current_plan_states:
            return
        # decode wrappers never set one
        return getattr(self._current_plan_states[label], "_qo_indptr_buf", None)

    # Eager as a whole, as AttentionManager.select_last_hidden explains. FlashInfer's
    # own: a label planned as a decode has no query offsets, and a missing one is an error.
    @torch.compiler.disable
    def select_last_hidden(
        self, hidden: torch.Tensor, label: str="main"
    ) -> torch.Tensor:
        """
        Select last token of the hidden vector per request, used for sampling
        from prefill.
        """
        if label not in self._current_plan_states:
            raise RuntimeError(f"FlashInfer: no plan for label {label!r} to select last tokens by")
        qo_indptr_buf = self.qo_indptr_buf(label)
        if qo_indptr_buf is None:
            # an eager step of one-token rows plans the decode wrapper, which
            # keeps no qo_indptr: each row is its own last token
            return hidden
        last_token_indices = (qo_indptr_buf[1:] - 1).long()
        return hidden.index_select(0, last_token_indices)

    def run(
        self, q: torch.Tensor, label: str | None = None,
        kv_cache_layer: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        # The K/V is already in the pages (the layer wrote it through the KV
        # resource) and the planned wrapper carries the layout, so `k`/`v` are
        # read only over a placed pool, where a step's own tokens attend each
        # other from them. Accepted so one layer body serves either backend —
        # see `requires_kv_write`. `layer_idx` matters only over a pool of more
        # than one group (`set_default_layer_idx`).
        if label is None:
            label = self._default_label
        if self._placement is not None:
            return self._attend_placed(label, q, kv_cache_layer, k, v)
        return self._attend(q, label, kv_cache_layer, layer_idx)

    @torch.compiler.disable
    def _attend(
        self, q: torch.Tensor, label: str, kv_cache_layer: torch.Tensor, layer_idx: int | None = None,
    ) -> torch.Tensor:
        if self._shard is not None:
            # every rank stores a kv_gather attention's layers whole, heads over TP
            by_head = self._placement is None and self._split_exchange != "kv_gather"
            self._shard.check_bypass(label, "attention run", by_head=by_head)
        if self._layers is not None:
            # an explicit layer over the cursor, checked as the cursor is
            if layer_idx is not None:
                self._check_layer(layer_idx)
            elif self._default_layer_idx is None:
                raise ValueError(
                    f"KV {self._kv_cache_name!r} has more than one group, so its attention needs the "
                    "layer it runs: set_layer_idx, or run(layer_idx=)"
                )
        wrapper = self._current_plan_states[label]
        if self._kv_config.layout is KVLayout.INTERLEAVED and not (
            self._block_fmha and isinstance(wrapper, self._block_fmha)
        ):
            # FlashInfer's paged wrappers take a pair of strided NHD views. No repacking of the cache.
            kv_cache_layer = kv_planes(kv_cache_layer, self._kv_config.layout)
        o = wrapper.run(q, kv_cache_layer)
        if o.dtype != q.dtype:
            o = o.to(q.dtype)
        return o


class _WholeRows(OwnTokensKernel):
    """FlashInfer's ragged prefill as the own-token kernel for whole rows, each over its own tokens
    (``KeyRows.whole``): their keys are contiguous runs of the step's, which it reads in place. It
    takes no other rows, whose keys would have to be gathered."""

    whole_rows_only = True

    def __init__(self, ragged, captured: "ShareCapture | None"):
        self._ragged, self.captured = ragged, captured

    def plan(self, rows: KeyRows, causal: bool) -> None:
        self._ragged.plan(torch.from_numpy(rows.qo_indptr.astype(np.int32)), causal=causal)

    def run(self, q, k, v):
        return self._ragged.run(q, k, v, return_lse=True)

    def forget_plan(self) -> None:
        # it skips a layout it already holds (`_RaggedPrefillBase.forget_plan`)
        self._ragged.forget_plan()
