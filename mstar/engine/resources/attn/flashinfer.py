"""Paged attention through FlashInfer's prefill/decode wrappers."""

import logging
from collections.abc import Callable, Mapping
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
    FmhaDecodeWrapper,
    check_flashinfer_head_dim,
    fmha_decode_applies,
)
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.context_parallel import KeyRows, OwnTokensKernel, RingAttentionWrapper, SPPlacement
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.format import PLAIN_FORMATS, Fp8KV, KVFormat, PlainKV
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.plan import KVPlanOutputs
from mstar.engine.resources.resident_hooks import ANY_REPEATS
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import SlotLease, StepContext
from mstar.platforms import current_platform
from mstar.utils.h2d import to_device_nonblocking
from mstar.utils.profiler import PhaseLaps

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper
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
        # a manager not yet bound to its pool attends with nothing around its kernel
        self._read = self._attend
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

        # a split label's whole step's qo_indptr, for `select_last_hidden` (`kv_gather` plans this
        # rank's queries alone)
        self._step_qo: dict[str, torch.Tensor] = {}
        # walk -> whether its captured decode kernels see a row's length per replay
        self._repeat_walks: dict[str, bool] = {}

        # whether verify steps (causal, or a draft block's) run on FA3's paged kernel, decided at bind once the pool's
        # format is known, its rows' most queries, and its eager wrappers by (label, slot)
        self._verify_fa3 = False
        self._verify_backend, self._verify_window = verify_backend, sliding_window
        self._verify_span = verify_span
        self._verify_wrappers: dict[tuple[str, int], "FA3PagedWrapper"] = {}

    def _verify_on_fa3(
        self, backend: VerifyBackend, span: int, sliding_window: int | None, stored: torch.dtype,
    ) -> bool:
        """Whether verify steps run on FA3's paged kernel over pages stored in ``stored``. ``auto`` takes it wherever
        it can run this pool's verify steps and FlashInfer elsewhere; ``fa3`` is refused here, at load, where it
        can't."""
        if backend is VerifyBackend.FLASHINFER:
            return False
        reason = self._fa3_verify_refusal(span, sliding_window, stored)
        if reason is None:
            return True
        if backend is VerifyBackend.FA3:
            raise ValueError(
                f"attention over KV {self._kv_cache_name!r}: verify_backend fa3, but {reason}: name auto or flashinfer"
            )
        # on Hopper, where FA3 measured faster than FlashInfer's default kernel, the reason is worth acting on
        log = logger.warning if current_platform.cuda_capability(self._device) == (9, 0) else logger.info
        log("attention over KV %r: verify steps run on FlashInfer, since FA3's paged kernel can't: %s",
            self._kv_cache_name, reason)
        return False

    def _fa3_verify_refusal(self, span: int, sliding_window: int | None, stored: torch.dtype) -> str | None:
        """Why FA3's paged kernel can't run this pool's verify steps of up to ``span`` queries over pages stored in
        ``stored``, or None."""
        from mstar.engine.resources.attn.fa3_paged import fa3_paged_unavailable_reason

        cfg = self._kv_config
        group = cfg.num_qo_heads // cfg.num_kv_heads
        reason = fa3_paged_unavailable_reason(self._device, cfg.head_dim, stored)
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
        fmt = resources[self._kv_cache_name].kv_cache.format
        self._wrapper_kv_kwargs["kv_data_type"] = fmt.stored_dtype
        if self._decode_fmha and fmt.stored_dtype != torch.bfloat16:
            self._decode_fmha = False
            logger.info("attention over KV %r decodes on FlashInfer's paged kernel although decode_fmha is on: the "
                        "fmha wrapper reads bf16 pages, and the pool stores %s", self._kv_cache_name, fmt.name)
        if fmt.name not in PLAIN_FORMATS and self._wrapper_kv_kwargs["backend"] == "auto":
            # FlashInfer's auto plans fa3 on SM90, whose kernels read 16-bit pages only
            self._wrapper_kv_kwargs["backend"] = "fa2"
            logger.info("attention over KV %r plans FlashInfer's fa2, which reads its %s pages", self._kv_cache_name,
                        fmt.name)
        self._verify_fa3 = self._verify_span > 1 and self._verify_on_fa3(
            self._verify_backend, self._verify_span, self._verify_window, fmt.stored_dtype,
        )
        super().bind_dependencies(resources)
        if self._placement is not None and fmt.name not in PLAIN_FORMATS:
            raise ValueError(
                f"attention over KV {self._kv_cache_name!r}: the pool is stored in {fmt.name}, and the reader of a "
                "pool placed over ranks (context_parallel) doesn't fold its scales"
            )
        self._read = _READS[type(fmt)](self, fmt)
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
        if self._window_left >= 0:
            return "a sliding window reads pages a resident row no longer holds"
        if self._verify_span > 1 and not self._verify_fa3:
            return (f"its verify steps of {self._verify_span} entries a row read their pages on FlashInfer's host "
                    "plan; only FA3's verify kernel takes them off the tables")
        if self._hide_last and not self._verify_fa3:
            return "hide_last cuts each row's keys on the host plan, which a resident step's graph builds itself"
        return None

    def resident_span(self) -> int:
        # FA3's verify kernel reads a whole block a row off the tables (`resident_refusal`)
        return self._verify_span

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        # planned per label of its KV cache's plan, so its wrapper is under that stream's label
        pool, stream = self._kv_cache_name, step.streams[self._kv_cache_name]
        wrapper = self._cg_plan_states.get(CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label))
        if stream.span > 1 or self._hide_last:
            from mstar.engine.resources.attn.fa3_paged import FA3PagedWrapper

            if not isinstance(wrapper, FA3PagedWrapper) or stream.reads or wrapper.span != stream.span:
                # a host plan of a resident step plans one query a row, and none cuts hidden keys
                raise ValueError(f"attention over KV {pool!r}: a resident step of {stream.span} entries a row on walk "
                                 f"{step.bucket.graph_walk!r}, which only FA3's verify kernel of that span reads")
        if wrapper is not None and wrapper.plans_in_graph and not stream.reads:
            table = step.block_tables[pool]
            wrapper.gather_resident(step.store, step.slots, step.buffers.kv_len[pool], table.stride, table.col)
            step.reads_tables = True
            return
        step.host_planned = True
        if wrapper is not None and wrapper.supports_gather_resident and not stream.reads:
            # the paged arrays come off the tables; the host plans the schedule alone
            table = step.block_tables[pool]
            wrapper.gather_resident(step.store, step.slots, step.buffers.kv_len[pool], table.stride, table.col)
            step.lengths_only.add(pool)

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
                accelerator_graph=True,
                **kv_kwargs,
            )
        self._cg_plan_states[key] = wrapper
        return wrapper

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
        if ctx.resident is not None and ctx.slot_lease.bucket in ctx.resident.host_plan_free:
            return
        refuse_context_only(step, type(self).__name__)
        if self._window_left >= 0 and not step.causal:
            raise ValueError("sliding_window requires causal attention")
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
            self._preplanned = False
            self._step_qo.clear()
            return

        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"Attention Manager expected plan result from {self._kv_cache_name}"
        shard_plan = self._check_sequence_shard(ctx)
        if self._group_idx:
            plan_outputs = plan_outputs.groups[self._group_idx]

        # a preplan leases a different cg slot, so its wrappers and workspaces
        # are disjoint from the ones the in-flight forward reads
        plan_states = self._preplan_states if ctx.is_preplan else self._current_plan_states

        plan_states.clear()
        if not ctx.is_preplan:
            # not on a pre-plan: the step in flight may still read its own
            self._step_qo.clear()
        laps = PhaseLaps(f"{ctx.plan_phase}.attn.")
        for label, kv_out in plan_outputs.items():
            indptrs = kv_out.cpu_indptrs
            if self._hide_last:
                # no split step, placed pool or resident step reaches here (`supports_split_steps`,
                # `_build_backend`, `resident_refusal`), whose plans don't go through these indptrs
                indptrs = indptrs.hide_last(self._group.page_size, self._hide_last)
            r = None if shard_plan is None else shard_plan.ranges.get(label)
            if r is not None and self._split_exchange == "kv_gather":
                # this rank's own queries over the whole step's keys, every rank storing the
                # group whole (eager only, `SeqShardSpec.eager`)
                assert lease is None, "a leased step split under kv_gather"
                own = own_queries(indptrs, r, self._group.page_size, step.causal)
                wrapper = self._eager_wrapper(label, False, ctx.slot)
                wrapper.plan(causal=step.causal, dtype=self._dtype, window_left=self._window_left,
                             **own.to_kwargs_dict())
                self._step_qo[label] = to_device_nonblocking(indptrs.qo_indptr, self._device)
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
                if ctx.resident is None or (lease.bucket, self._kv_cache_name) not in ctx.resident.lengths_only:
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
            if ctx.resident is not None and (lease.bucket, self._kv_cache_name) in ctx.resident.lengths_only:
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
        return self._read(q, label, kv_cache_layer, layer_idx)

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
        o = self._current_plan_states[label].run(q, kv_cache_layer)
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


class _Folded:
    """A manager's attention over e4m3 pages, made to attend the values they stand for: q times each query head's K
    scale before the kernel, and the output times its V scale after. Each query head takes the scales of the KV head
    it reads, by the heads the manager plans its kernel with."""

    def __init__(self, manager: "FlashInferManager", fmt: Fp8KV):
        qo_heads, kv_heads = (manager._wrapper_kv_kwargs[key] for key in ("num_qo_heads", "num_kv_heads"))
        if fmt.k_scale.shape[1] != kv_heads or qo_heads % kv_heads:
            raise ValueError(
                f"attention over KV {manager._kv_cache_name!r} plans {qo_heads} query heads over {kv_heads} KV "
                f"heads, and the pool's scales are for {fmt.k_scale.shape[1]} KV heads"
            )
        # one [query heads, 1] row per layer
        self._k_rows, self._v_rows = (
            tuple(t.repeat_interleave(qo_heads // kv_heads, dim=1)[:, :, None]) for t in (fmt.k_scale, fmt.v_scale)
        )
        self._manager = manager

    def __call__(self, q, label, kv_cache_layer, layer_idx=None):
        layer = self._manager._default_layer_idx if layer_idx is None else layer_idx
        if layer is None:
            raise ValueError(
                f"KV {self._manager._kv_cache_name!r} is stored in fp8, whose scales are per layer, so its attention "
                "needs the layer it runs: set_default_layer_idx, or run(layer_idx=)"
            )
        o = self._manager._attend(_times(q, self._k_rows[layer]), label, kv_cache_layer, layer_idx)
        return _times(o, self._v_rows[layer])


def _times(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    # out= keeps x's dtype in one kernel: the product is taken in fp32 and rounded once
    return torch.mul(x, rows, out=torch.empty_like(x))


# Each format's read through the kernel, by format class: ``(manager, format) -> read``, bound once at
# `FlashInferManager.bind_dependencies`. A plain pool's read is the kernel's attention itself.
_READS: dict[type[KVFormat], Callable[["FlashInferManager", KVFormat], Callable[..., torch.Tensor]]] = {
    PlainKV: lambda manager, fmt: manager._attend,
    Fp8KV: _Folded,
}
