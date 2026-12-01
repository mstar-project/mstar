"""Paged attention through FlashInfer's prefill/decode wrappers."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch

from mstar.engine.resources.attn.base import (
    AttentionManager,
    AttentionWrapper,
    EagerSlotKey,
    captured_page_capacity,
)
from mstar.engine.resources.attn.config import AttentionStep, PromptSinkReqConfig, refuse_context_only
from mstar.engine.resources.attn.prompt_sink import prompt_behind_window
from mstar.engine.resources.attn.workspace import Workspace, WorkspacePool
from mstar.engine.resources.attn.wrappers import (
    FlashInferDecodeWrapper,
    FlashInferMixedWrapper,
    FlashInferPrefillWrapper,
    FmhaDecodeWrapper,
    check_flashinfer_head_dim,
    fmha_decode_applies,
)
from mstar.engine.resources.base import CGSlotKey
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.keys import fingerprint
from mstar.engine.resources.kv.plan import KVPlanOutputs, PinnedIndexRing
from mstar.engine.resources.spec import CombinedSplit
from mstar.engine.resources.step import SlotLease, StepContext
from mstar.utils.knobs import kv_pinned_indptrs
from mstar.utils.profiler import PhaseLaps

if TYPE_CHECKING:
    from mstar.engine.resources.resident import CapturedResidentStep


class FlashInferManager(AttentionManager):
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
        prompt_sink: bool = False,
    ):
        self._kv_cache_name = kv_cache
        self._splits = {split.combined_walk: split for split in splits}
        self._max_rows_in_combined = max_rows_in_combined or {}
        self._device = device
        self._dtype = dtype
        # FlashInfer counts preceding positions; M* counts the current token too.
        self._window_left = -1 if sliding_window is None else sliding_window - 1
        # `AttentionConfig.prompt_sink`: each label also plans a prompt pass over the prompt
        # behind the window (`prompt_behind_window`), merged with the window's on their
        # log-sum-exps. rid -> label -> prompt tokens, from the request's config.
        if prompt_sink and sliding_window is None:
            raise ValueError("prompt_sink keeps a prompt beside a sliding_window; it needs one")
        self._prompt_sink = prompt_sink
        self._window = sliding_window
        self._prompt_lens: dict[str, dict[str, int]] = {}
        self._prompt_ring = None
        if prompt_sink:
            from flashinfer import merge_state

            self._merge_state = merge_state
            # A rebuilt row recomputes its replies in one prefill, several queries past
            # its prompt, which the prompt pass refuses (see `prompt_sink`).
            self.supports_drop = False
            # the prompt pass's arrays page-locked, as the KV plan's are under the same knob
            if kv_pinned_indptrs() and torch.cuda.is_available():
                self._prompt_ring = PinnedIndexRing()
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

        # label to plan state
        self._current_plan_states: dict[str, AttentionWrapper] = {}

        # persistent, because constructing one allocates FlashInfer's own
        # workspaces and is far from free per step
        self._eager_plan_states: dict[EagerSlotKey, AttentionWrapper] = {}
        self._cg_plan_states: dict[CGSlotKey, AttentionWrapper] = {}

        self._preplan_states: dict[str, AttentionWrapper] = {}
        self._preplanned = False

        # a prompt sink's prompt pass, label to plan state, as the above
        self._current_prompt_states: dict[str, AttentionWrapper] = {}
        self._preplan_prompt_states: dict[str, AttentionWrapper] = {}
        self._eager_prompt_states: dict[EagerSlotKey, AttentionWrapper] = {}
        self._cg_prompt_states: dict[CGSlotKey, AttentionWrapper] = {}

        self._kv_config = kv_config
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
        self._decode_tensor_cores = decode_tensor_cores
        self._decode_fmha = (
            decode_fmha and dtype == torch.bfloat16 and sliding_window is None
            and fmha_decode_applies(device)
        )
        self._sm_scale = sm_scale

        self._workspaces = WorkspacePool(device, owner=kv_cache)

    def depends_on(self):
        return {self._kv_cache_name}

    def ingest_request(self, rid, overrides) -> None:
        if not self._prompt_sink:
            return
        if not isinstance(overrides, PromptSinkReqConfig):
            # its queries past the window would lose the prompt without a word
            raise ValueError(
                f"attention over KV {self._kv_cache_name!r} keeps each request's prompt, and request "
                f"{rid!r} came without its length (PromptSinkReqConfig, from AttentionSpec.request_config)"
            )
        self._prompt_lens[rid] = dict(overrides.prompt_lens)

    def ingest_capture_row(self, rid) -> None:
        # a padding row keeps no prompt; its output is dropped
        return

    def remove_request(self, rid) -> None:
        self._prompt_lens.pop(rid, None)

    def resident_refusal(self) -> str | None:
        if self._window_left >= 0:
            if self._prompt_sink:
                return "a sliding window's prompt sink plans its prompt pass on the host"
            return "a sliding window reads pages a resident row no longer holds"
        return None

    def resident_gather(self, step: "CapturedResidentStep") -> None:
        # planned per label of its KV cache's plan, so its wrapper is under that stream's label
        pool, stream = self._kv_cache_name, step.streams[self._kv_cache_name]
        wrapper = self._cg_plan_states.get(CGSlotKey(bucket=step.bucket, slot=step.slot, label=stream.label))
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
        if self._window_left == -1 and self._sm_scale is None:
            return super().fingerprint()
        # the window, its prompt sink and the scale shape every later layer's K/V
        if self._prompt_sink:
            return fingerprint(type(self).__name__, self._window_left, self._sm_scale, "prompt_sink")
        return fingerprint(type(self).__name__, self._window_left, self._sm_scale)

    def _prompt_pass_rows(self, bucket, num_rows: int, force_prefill: bool) -> int | None:
        """The rows a captured prompt pass plans in a bucket the window plans ``num_rows``
        of: twice them on a prefill or mixed wrapper, since the pass plans a prompt row as
        up to two (`prompt_behind_window`), or None on a decode wrapper, a row a token."""
        if bucket.bs == bucket.num_tokens and not force_prefill and bucket.graph_walk not in self._splits:
            return None
        return 2 * num_rows

    def _cg_wrapper(
        self, lease: SlotLease, label: str, num_rows: int, force_prefill: bool, prompt_pass: bool = False,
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

        ``prompt_pass`` asks for the wrapper of a prompt sink's prompt pass, of the
        same kind, on workspaces of its own: both are planned for the one step. Its
        prefill and mixed wrappers hold the rows (and prompt rows) of
        `_prompt_pass_rows`. (A sliding window turns the fmha decode kernel off.)
        """
        key = CGSlotKey(bucket=lease.bucket, slot=lease.slot, label=label)
        states = self._cg_prompt_states if prompt_pass else self._cg_plan_states
        wrapper = states.get(key)
        if wrapper is not None:
            return wrapper

        bucket = lease.bucket
        space = f"{label}#prompt" if prompt_pass else label
        workspace = self._workspaces.get(space, lease.slot)
        decode = bucket.bs == bucket.num_tokens and not force_prefill
        split = self._splits.get(bucket.graph_walk)
        rows = (prompt_pass and self._prompt_pass_rows(bucket, num_rows, force_prefill)) or num_rows
        kv_kwargs = {
            **self._wrapper_kv_kwargs,
            "max_num_pages": captured_page_capacity(num_rows, bucket.num_tokens, self._kv_config, self._group),
        }
        if split is not None:
            # its own workspaces: both wrappers are planned for the one step
            decode_workspace = self._workspaces.get(f"{space}.split_decode", lease.slot)
            wrapper = FlashInferMixedWrapper(
                decode_workspace=decode_workspace,
                prefill_workspace=self._workspaces.get(f"{space}.split_prefill", lease.slot),
                batch_size=rows,
                max_total_tokens=bucket.num_tokens,
                max_prefill_rows=split.max_prefill_rows(
                    self._max_rows_in_combined, num_rows,
                ) * (rows // num_rows),
                use_tensor_cores=self._decode_tensor_cores,
                decode_wrapper=self._fmha_wrapper(decode_workspace, num_rows),
                **kv_kwargs,
            )
        elif decode:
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
                batch_size=rows,
                max_total_tokens=bucket.num_tokens,
                accelerator_graph=True,
                **kv_kwargs,
            )
        states[key] = wrapper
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

    def _eager_wrapper(
        self, label: str, is_decode: bool, slot: int, prompt_pass: bool = False,
    ) -> AttentionWrapper:
        """The persistent eager wrapper for one (label, kind, slot), or with ``prompt_pass``
        its prompt sink's prompt pass (see `_cg_wrapper`).

        Takes the workspace this slot's captured wrappers already hold: the
        two never run at once, since the pipeline retires step N before the
        host stages N+2 and a slot repeats no sooner than that.
        """
        key = EagerSlotKey(label=label, slot=slot, is_decode=is_decode)
        states = self._eager_prompt_states if prompt_pass else self._eager_plan_states
        wrapper = states.get(key)
        if wrapper is None:
            workspace = self._workspaces.get(f"{label}#prompt" if prompt_pass else label, slot)
            if is_decode:
                wrapper = FlashInferDecodeWrapper(
                    workspace_buffer=workspace,
                    use_tensor_cores=self._decode_tensor_cores,
                    **self._wrapper_kv_kwargs,
                )
            else:
                wrapper = FlashInferPrefillWrapper(workspace_buffer=workspace, **self._wrapper_kv_kwargs)
            states[key] = wrapper
        return wrapper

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
            # KV plan; nothing left to do but promote them
            self._current_plan_states = self._preplan_states
            self._preplan_states = {}
            if self._prompt_sink:
                self._current_prompt_states = self._preplan_prompt_states
                self._preplan_prompt_states = {}
            self._preplanned = False
            return

        plan_outputs: KVPlanOutputs = ctx.plan_results.get(self._kv_cache_name)
        assert plan_outputs is not None, f"Attention Manager expected plan result from {self._kv_cache_name}"
        if self._group_idx:
            plan_outputs = plan_outputs.groups[self._group_idx]

        # a preplan leases a different cg slot, so its wrappers and workspaces
        # are disjoint from the ones the in-flight forward reads
        plan_states = self._preplan_states if ctx.is_preplan else self._current_plan_states
        plan_states.clear()
        if self._prompt_sink:
            prompt_states = self._preplan_prompt_states if ctx.is_preplan else self._current_prompt_states
            prompt_states.clear()
            if self._prompt_ring is not None:
                self._prompt_ring.begin_plan()
        laps = PhaseLaps(f"{ctx.plan_phase}.attn.")
        for label, kv_out in plan_outputs.items():
            indptrs = kv_out.cpu_indptrs
            if lease is not None:
                num_rows = indptrs.qo_indptr.shape[0] - 1
                wrapper = self._cg_wrapper(lease, label, num_rows, ctx.force_prefill)
            else:
                # every row one token: a zero-span row (read-only) needs the prefill kernel
                is_decode = not ctx.force_prefill and bool((np.diff(indptrs.qo_indptr.numpy()) == 1).all())
                wrapper = self._eager_wrapper(label, is_decode, ctx.slot)

            if ctx.resident is not None and (lease.bucket, self._kv_cache_name) in ctx.resident.lengths_only:
                wrapper.plan_schedule(indptrs.paged_kv_indptr, indptrs.kv_lens)
                laps.lap("schedule")
                plan_states[label] = wrapper
                continue
            if self._prompt_sink:
                if lease is not None:
                    prompt_wrapper = self._cg_wrapper(lease, label, num_rows, ctx.force_prefill, prompt_pass=True)
                else:
                    prompt_wrapper = self._eager_wrapper(label, is_decode, ctx.slot, prompt_pass=True)
                # read now: the arrays may sit in a ring a later plan rewrites. A captured
                # prefill or mixed wrapper plans its fixed rows; a decode one a row a token.
                behind = prompt_behind_window(
                    indptrs, self._row_prompt_lens(kv_out), self._window, self._group.page_size,
                    rows=None if lease is None else self._prompt_pass_rows(lease.bucket, num_rows, ctx.force_prefill),
                    make=None if self._prompt_ring is None else self._prompt_ring.take,
                )
            kwargs = indptrs.to_kwargs_dict()
            laps.lap("wrapper")
            # TODO: cache the latest plan state
            wrapper.plan(
                causal=step.causal, dtype=self._dtype, window_left=self._window_left,
                **kwargs,
            )
            laps.lap("wrapper_plan")
            plan_states[label] = wrapper
            if self._prompt_sink:
                prompt_wrapper.plan(causal=step.causal, dtype=self._dtype, **behind.to_kwargs_dict())
                laps.lap("prompt_plan")
                prompt_states[label] = prompt_wrapper

        self._preplanned = ctx.is_preplan

    def _row_prompt_lens(self, kv_out) -> np.ndarray:
        """Each row's prompt length on its label, -1 for a row that keeps none (a padding row)."""
        rows = kv_out.rows
        if rows is None:
            rows = kv_out.views
        out = np.full(len(rows), -1, dtype=np.int64)
        for i, (rid, label, *_) in enumerate(rows):
            prompt = self._prompt_lens.get(rid)
            if prompt is None:
                continue
            if label not in prompt:
                raise ValueError(
                    f"request {rid!r} runs label {label!r} of KV {self._kv_cache_name!r}, "
                    f"whose prompt it didn't lay out (labels {sorted(prompt)})"
                )
            out[i] = prompt[label]
        return out

    def clear_preplan(self):
        # rebind rather than clear: a consumed preplan dict is the live one
        self._preplanned = False
        self._preplan_states = {}
        if self._prompt_sink:
            self._preplan_prompt_states = {}

    ### Submodule-level functionality
    @torch.compiler.disable
    def qo_indptr_buf(self, label: str="main") -> torch.Tensor | None:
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
        # `k`/`v` are the dense backend's; here the K/V is already in the pages
        # (the layer wrote it through the KV resource) and the planned wrapper
        # carries the layout. Accepted and ignored so one layer body serves
        # either backend — see `requires_kv_write`. `layer_idx` matters only over
        # a pool of more than one group (`set_default_layer_idx`).
        del k, v
        if label is None:
            label = self._default_label
        return self._attend(q, label, kv_cache_layer, layer_idx)

    @torch.compiler.disable
    def _attend(
        self, q: torch.Tensor, label: str, kv_cache_layer: torch.Tensor, layer_idx: int | None = None,
    ) -> torch.Tensor:
        if self._layers is not None:
            # an explicit layer over the cursor, checked as the cursor is
            if layer_idx is not None:
                self._check_layer(layer_idx)
            elif self._default_layer_idx is None:
                raise ValueError(
                    f"KV {self._kv_cache_name!r} has more than one group, so its attention needs the "
                    "layer it runs: set_layer_idx, or run(layer_idx=)"
                )
        if self._prompt_sink:
            # the window and the prompt behind it, merged on their log-sum-exps
            o, lse = self._current_plan_states[label].run(q, kv_cache_layer, return_lse=True)
            behind, behind_lse = self._current_prompt_states[label].run(q, kv_cache_layer, return_lse=True)
            o, _ = self._merge_state(o, lse, behind, behind_lse)
        else:
            o = self._current_plan_states[label].run(q, kv_cache_layer)
        if o.dtype != q.dtype:
            o = o.to(q.dtype)
        return o
