"""Cacheless varlen attention through FlashInfer's ragged prefill wrapper."""

import functools
from dataclasses import dataclass

import torch

from mstar.engine.resources.attn.config import AttentionStep, refuse_context_only
from mstar.engine.resources.attn.ragged.base import (
    RaggedBlockCausalAttnManager,
    _RaggedCrossManagerBase,
    _RaggedKeyPrefixManagerBase,
    _RaggedManagerBase,
    _RaggedSelfManagerBase,
)
from mstar.engine.resources.attn.ragged.block_causal import RaggedBlockCausalWrapper
from mstar.engine.resources.attn.ragged.config import RaggedAttentionConfig
from mstar.engine.resources.attn.ragged.wrappers import (
    FlashInferKeyPrefixPrefillWrapper,
    FlashInferPrefixedPrefillWrapper,
    FlashInferRaggedCrossPrefillWrapper,
    FlashInferRaggedPrefillWrapper,
    _RaggedPrefillBase,
    padded_head_dim,
)
from mstar.engine.resources.attn.workspace import Workspace, WorkspacePool
from mstar.engine.resources.step import StepContext


@functools.cache
def _eager_workspace(device: torch.device) -> Workspace:
    # Eager plans can grow the workspace in MiB increments. Start with one.
    return Workspace(torch.empty(1 << 20, dtype=torch.uint8, device=device), "eager varlen")


@dataclass(slots=True)
class _EagerSlot:
    wrapper: FlashInferPrefixedPrefillWrapper
    copy_done: torch.cuda.Event | None = None

    def plan(self, cu_q: torch.Tensor, cu_k: torch.Tensor, causal: bool) -> None:
        # FlashInfer rewrites its pinned schedule on the host. With at most two
        # served steps in flight the copy has already retired on slot reuse,
        # but a direct caller can plan several layouts within one step.
        if self.copy_done is None:
            self.copy_done = torch.cuda.Event()
        else:
            self.copy_done.synchronize()
        try:
            self.wrapper.plan(cu_q, cu_k, causal)
        finally:
            self.copy_done.record(torch.cuda.current_stream(self.wrapper.device))


@functools.cache
def _eager_slots(
    device: torch.device, q_heads: int, kv_heads: int, head_dim: int, dtype: torch.dtype, scale: float | None,
) -> list[_EagerSlot]:
    # The prefixed wrapper also handles self-attention when the layouts coincide.
    return [
        _EagerSlot(FlashInferPrefixedPrefillWrapper(
            _eager_workspace(device), q_heads, kv_heads, head_dim,
            device=device, q_data_type=dtype, sm_scale=scale, backend="auto",
        ))
        for _ in range(2)
    ]


@torch.library.custom_op("mstar::flashinfer_varlen_attention", mutates_args=())
def flashinfer_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Eager ragged prefill with flash-attn's bottom-right causal alignment.

    Serialize calls on one stream per device. Device offsets are read back
    every call. Even with CPU offsets, workspace growth synchronizes the
    device and FlashInfer 0.7.2 auto/CUTLASS reads a device maximum once
    per new plan, shared across layers.
    """
    # Read each distinct device tensor once for both lookup and planning.
    if cu_seqlens_q.is_cuda or cu_seqlens_k.is_cuda:
        q_cpu = cu_seqlens_q.cpu()
        cu_seqlens_k = q_cpu if cu_seqlens_k is cu_seqlens_q else cu_seqlens_k.cpu()
        cu_seqlens_q = q_cpu

    # StepExecutor submits forwards serially on one GPU thread. BAGEL has no
    # side-stream walks, so the same stream orders all uses of the shared
    # workspace. The pre-plan thread never calls this eager op.
    slots = _eager_slots(q.device, q.shape[1], k.shape[1], q.shape[2], q.dtype, softmax_scale)
    layout = _RaggedPrefillBase._layout_key(cu_seqlens_q, cu_seqlens_k, causal)
    for slot in slots:
        if slot.wrapper._planned_layout == layout:
            break
    else:
        # Only a plan writes the schedule. A cache hit leaves the order alone.
        slots.reverse()
        slot = slots[0]
        slot.plan(cu_seqlens_q, cu_seqlens_k, causal)
    return slot.wrapper.run(q, k, v).contiguous()


@flashinfer_varlen_attention.register_fake
def _(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False, softmax_scale=None):
    return q.new_empty(q.shape)


class _FlashInferRaggedManagerBase(_RaggedManagerBase):
    """FlashInfer extras on top of the shared manager: the kernel backend, and a
    workspace per (label, slot) shared by every wrapper on that slot."""

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        config: RaggedAttentionConfig,
        key: str,
        **kwargs,
    ):
        super().__init__(device=device, dtype=dtype, config=config, key=key, **kwargs)
        self._workspaces = WorkspacePool(device, config.workspace_mb, owner=key)
        self._flashinfer_backend = "auto" if config.flashinfer_backend is None else config.flashinfer_backend

    def _build_wrapper(self, label: str, slot: int, **wrapper_kwargs) -> _RaggedPrefillBase:
        return super()._build_wrapper(label, slot, **{
            "workspace_buffer": self._workspaces.get(label, slot), "backend": self._flashinfer_backend,
            **wrapper_kwargs,
        })

    def run(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        label: str | None = None, return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._config.compile_op and not return_lse and torch.compiler.is_compiling():
            # A head dim the kernels lack is padded here, in the traced graph,
            # where the pad fuses into whatever produced q/k/v and the slice
            # into whatever reads the output; inside the op both are
            # full-size copies per layer.
            d = q.shape[-1]
            padded = padded_head_dim(d)
            if padded != d:
                q, k, v = (torch.nn.functional.pad(t, (0, padded - d)) for t in (q, k, v))
                return super().run(q, k, v, label)[..., :d]
        return super().run(q, k, v, label, return_lse)


class FlashInferRaggedManager(_FlashInferRaggedManagerBase, _RaggedSelfManagerBase):
    wrapper_class = FlashInferRaggedPrefillWrapper


class FlashInferRaggedCrossManager(_FlashInferRaggedManagerBase, _RaggedCrossManagerBase):
    wrapper_class = FlashInferRaggedCrossPrefillWrapper


class FlashInferRaggedKeyPrefixManager(_FlashInferRaggedManagerBase, _RaggedKeyPrefixManagerBase):
    wrapper_class = FlashInferKeyPrefixPrefillWrapper


class FlashInferRaggedBlockCausalManager(_FlashInferRaggedManagerBase, RaggedBlockCausalAttnManager):
    """Block-causal self-attention: every label in the step is its own layout,
    each segment attending block-causally within itself."""

    wrapper_class = RaggedBlockCausalWrapper

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        config: RaggedAttentionConfig,
        key: str,
        block_size: int,
    ):
        super().__init__(device=device, dtype=dtype, config=config, key=key)
        self._kwargs["block_size"] = block_size

    def plan(self, step: AttentionStep, ctx: StepContext):
        refuse_context_only(step, type(self).__name__)
        super().plan(step, ctx)

    def _plan_layouts(self, step: AttentionStep, ctx: StepContext, plan_states, shard_plan) -> None:
        # takes no split steps (`supports_split_steps`), so has no shard to read
        if step.causal:
            raise ValueError(
                "block-causal attention is its own mask; declare it with "
                "AttentionStep(causal=False)"
            )
        for label, segments in self._group_segments_by_label(step.segments or ()).items():
            wrapper = self._wrapper_for(ctx.slot_lease, ctx.slot, label)
            wrapper.plan([seg.span for seg in segments])
            plan_states[label] = wrapper
