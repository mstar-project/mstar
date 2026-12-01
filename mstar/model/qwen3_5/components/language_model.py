"""Qwen3.5's hybrid text stack: 3 gated-delta-net layers to 1 full-attention.

Each layer names itself to its state handle by its id in the stack.

TP shards by head (q-heads for attention, k/v-heads for the delta net), and the
engine shards the KV cache and recurrent pool to match, so
``declare_state`` stays unsharded. ``q/k/v``, ``gate/up`` and the delta
net's four projections are each fused into one GEMM, since at decode width they
are latency-bound. ``num_key_value_heads`` is 4 or 2, so past
that TP degree the K/V heads replicate (see ``QKVParallelLinear``).

A MoE checkpoint swaps every layer's MLP for routed experts plus a gated shared
expert (``ParallelSparseMoeBlock``); its experts split over the TP ranks by
intermediate slice, or whole under the node group's ``ep_config``.
"""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide
from mstar.engine.state import add_read, gather, scatter
from mstar.model.components import Attention, DecoderLayer, RMSNorm
from mstar.model.components.decoder_layer import eager_frame, no_cursor, run_layers
from mstar.model.components.distributed import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from mstar.model.components.distributed.linear_attn import ParallelGatedDeltaNet
from mstar.model.components.distributed.mlp import ParallelGatedMLP
from mstar.model.components.linear_attn import GDNProjLayout
from mstar.model.components.moe import ParallelSparseMoeBlock, TopKRouter
from mstar.model.components.moe_parallel import MoeParallelConfig, instantiate_moe_block
from mstar.model.qwen3_5.components.rope import (
    apply_partial_mrope,
    compute_3d_cos_sin,
    compute_inv_freq,
    compute_text_cos_sin,
)
from mstar.model.qwen3_5.config import (
    ATTN,
    GDN_STATE,
    KV_CACHE,
    LINEAR_ATTENTION,
    LLM_SHARD,
    Qwen3_5Config,
)


class RopeCache:
    """This step's cos/sin, shared by every full-attention layer.

    Set once per step, so cos/sin need not be threaded through ``DecoderLayer.forward``.
    """

    def __init__(self):
        self.cos: torch.Tensor | None = None
        self.sin: torch.Tensor | None = None

    def set(self, cos: torch.Tensor | None, sin: torch.Tensor | None) -> None:
        self.cos, self.sin = cos, sin


class Qwen3_5Attention(Attention):
    """Full attention with Qwen3.5's output gate.

    The checkpoint's ``q_proj`` interleaves query and gate **per head**
    (``[q | gate]`` per head block), so the q part of ``qkv_proj`` is chunked
    after the per-head view, never before.
    """

    def __init__(
        self, *, output_gate: bool = True, rope_cache: RopeCache | None = None,
        comm_group: CommGroup | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.output_gate = output_gate
        self.rope_cache = rope_cache
        if comm_group is None:
            comm_group = CommGroup.trivial()
        self.comm_group = comm_group
        tp = comm_group.world_size
        if self.q_norm is not None:
            # Gemma-style, not the parent's Llama-style; head_dim does not shard
            eps = self.q_norm.variance_epsilon
            self.q_norm = RMSNorm(self.head_dim, eps=eps, gemma_mode=True)
            self.k_norm = RMSNorm(self.head_dim, eps=eps, gemma_mode=True)

        qkv_bias = self.q_proj.bias is not None
        o_bias = self.o_proj.bias is not None
        self.total_num_heads = self.num_heads
        self.num_heads = divide(self.num_heads, tp)

        # One GEMM for q, k and v. The gate is inside each query head's block,
        # so q counts as twice the heads and a head shard keeps it intact.
        self.q_proj = self.k_proj = self.v_proj = None
        self.qkv_proj = QKVParallelLinear(
            comm_group=comm_group, hidden_size=self.input_hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads * (2 if output_gate else 1),
            total_num_kv_heads=self.num_kv_heads, bias=qkv_bias,
        )
        self.total_num_kv_heads = self.num_kv_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.o_proj = RowParallelLinear(
            comm_group=comm_group,
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.input_hidden_size, bias=o_bias,
            input_is_parallel=True, reduce_results=True,
        )

    def _apply_rope(self, q, k):
        """Interleaved 3D MRoPE over the partial rotary dim."""
        return apply_partial_mrope(q, k, self.rope_cache.cos, self.rope_cache.sin)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q_dim = self.num_heads * self.head_dim * (2 if self.output_gate else 1)
        kv_dim = self.num_kv_heads * self.head_dim
        q, k, v = self.qkv_proj(hidden_states).split([q_dim, kv_dim, kv_dim], dim=-1)
        if self.output_gate:
            q, gate = torch.chunk(
                q.view(num_tokens, self.num_heads, self.head_dim * 2), 2, dim=-1,
            )
        else:
            q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        q, k = self._apply_qk_norm(q, k)
        q, k = self._apply_rope(q, k)
        out = add_read(self.state, self.layer, q, k=k, v=v).reshape(num_tokens, self.num_heads * self.head_dim)
        if self.output_gate:
            out = out * torch.sigmoid(gate.reshape(num_tokens, -1))
        return self.o_proj(out)


def _norm(config: Qwen3_5Config) -> RMSNorm:
    """Gemma-style RMSNorm (scales by ``1 + weight``); the gated norm is not."""
    return RMSNorm(config.hidden_size, eps=config.rms_norm_eps, gemma_mode=True)


def _build_mlp(
    config: Qwen3_5Config, comm_group: CommGroup, moe_parallel: MoeParallelConfig | None,
) -> nn.Module:
    # fused gate/up (the shared expert's too); see `weight_loader._STACKED_PARAMS`
    if not config.is_moe:
        return ParallelGatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            comm_group=comm_group,
            activation="silu",
        )
    return instantiate_moe_block(
        hidden_size=config.hidden_size,
        num_experts=config.num_experts,
        num_experts_per_tok=config.num_experts_per_tok,
        moe_intermediate_size=config.moe_intermediate_size,
        comm_group=comm_group,
        moe_parallel=moe_parallel,
        # HF's router: softmax in fp32 over bf16 logits, top-k, always renormalized
        router=TopKRouter(
            config.hidden_size, config.num_experts, config.num_experts_per_tok,
            norm_topk_prob=True, fused_softmax_topk=True,
        ),
        shared_expert=ParallelGatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            comm_group=comm_group,
            activation="silu",
        ),
    )


def _build_linear_attn_layer(
    config: Qwen3_5Config, comm_group: CommGroup, layer: int,
    moe_parallel: MoeParallelConfig | None,
) -> DecoderLayer:
    return DecoderLayer(
        self_attn=ParallelGatedDeltaNet(
            hidden_size=config.hidden_size,
            num_k_heads=config.linear_num_key_heads,
            num_v_heads=config.linear_num_value_heads,
            head_k_dim=config.linear_key_head_dim,
            head_v_dim=config.linear_value_head_dim,
            conv_kernel_size=config.linear_conv_kernel_dim,
            layout=GDNProjLayout.SPLIT,
            rms_norm_eps=config.rms_norm_eps,
            state_key=GDN_STATE,
            comm_group=comm_group,
            layer=layer,
        ),
        mlp=_build_mlp(config, comm_group, moe_parallel),
        input_layernorm=_norm(config),
        post_attention_layernorm=_norm(config),
    )


def _build_full_attn_layer(
    config: Qwen3_5Config, rope_cache: RopeCache, comm_group: CommGroup, layer: int,
    moe_parallel: MoeParallelConfig | None,
) -> DecoderLayer:
    return DecoderLayer(
        self_attn=Qwen3_5Attention(
            output_gate=config.attn_output_gate,
            rope_cache=rope_cache,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            qk_norm=True,
            rms_norm_eps=config.rms_norm_eps,
            attn_key=ATTN,
            kv_key=KV_CACHE,
            pos_key=None,
            comm_group=comm_group,
            layer=layer,
        ),
        mlp=_build_mlp(config, comm_group, moe_parallel),
        input_layernorm=_norm(config),
        post_attention_layernorm=_norm(config),
    )


class Qwen3_5LanguageModel(nn.Module):
    def __init__(
        self, config: Qwen3_5Config, comm_group: CommGroup | None = None,
        moe_parallel: MoeParallelConfig | None = None,
    ):
        super().__init__()
        self.config = config
        if comm_group is None:
            comm_group = CommGroup.trivial()
        self.comm_group = comm_group
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, comm_group=comm_group,
        )
        self.rope_cache = RopeCache()
        self.layers = nn.ModuleList(
            _build_linear_attn_layer(config, comm_group, layer, moe_parallel)
            if kind == LINEAR_ATTENTION
            else _build_full_attn_layer(config, self.rope_cache, comm_group, layer, moe_parallel)
            for layer, kind in enumerate(config.layer_types)
        )
        self.register_buffer(
            "inv_freq",
            # on the host whatever device the stack is built on: the same fp32 values as the
            # reference's, which a device `pow` may round differently
            compute_inv_freq(config.rotary_dim, config.rope_theta, device=torch.device("cpu")),
            persistent=False,
        )
        self.norm = _norm(config)

        # Defer each residual add into the next norm: one fused add+norm (under
        # TP, all-reduce+add+norm) per block, so row-parallel outputs return
        # partial sums.
        for layer in self.layers:
            mixer = layer.self_attn
            out = mixer.o_proj if hasattr(mixer, "o_proj") else mixer.out_proj
            out.reduce_results = False
            if isinstance(layer.mlp, ParallelSparseMoeBlock):
                # the norm reduces over this stack's group, so the experts' partial sums
                # must be over the same ranks (EP spans the TP group today)
                if layer.mlp.comm_group.group_members != comm_group.group_members:
                    raise ValueError("the MoE layers' expert group must be the stack's TP group")
                layer.mlp.defer_reduction()  # routed and shared partial sums, one reduction
            else:
                layer.mlp.down_proj.reduce_results = False

    def build_cos_sin(
        self, position_ids_3d: torch.Tensor, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin for ``[3, tokens]`` positions, to hand to ``forward``."""
        return compute_3d_cos_sin(
            position_ids_3d, self.inv_freq, self.config.mrope_section,
            target_dtype=dtype,
        )

    def build_text_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin for text rows' ``[tokens]`` 1D positions (`compute_text_cos_sin`)."""
        return compute_text_cos_sin(positions, self.inv_freq, target_dtype=dtype)

    @eager_frame
    def forward(
        self, query_sequence: torch.Tensor, *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        self.rope_cache.set(*(cos_sin or (None, None)))
        return run_layers(self.layers, query_sequence, self.norm, no_cursor, self.comm_group)


class Qwen3_5ForCausalLM(nn.Module):
    def __init__(
        self, config: Qwen3_5Config, comm_group: CommGroup | None = None,
        moe_parallel: MoeParallelConfig | None = None,
    ):
        super().__init__()
        self.config = config
        self.model = Qwen3_5LanguageModel(config, comm_group, moe_parallel)
        # Gathers the vocab so the sampler is TP-oblivious. Its `[vocab/tp,
        # hidden]` shard matches the embedding's, so the tie works per rank.
        self.lm_head = ColumnParallelLinear(
            comm_group=self.model.comm_group,
            input_size=config.hidden_size,
            output_size=config.vocab_size,
            bias=False,
            gather_output=True,
        )
        if config.tie_word_embeddings:
            # PEFT adapts the head and the embedding apart even when they share a weight
            self.lm_head.weight = self.model.embed_tokens.weight
        # the node's sequence shard, which brackets the layer stack (`bind_state`)
        self.shard = None

    def bind_state(self, handles: dict) -> None:
        """The node's sequence shard, where the model declares one. See ``NodeSubmodule.bind_node_state``."""
        self.shard = handles.get(LLM_SHARD)

    def checkpoint_rules(self):
        """How the checkpoint's text tower lands here (the MTP head and the vision tower
        dropped), for its weight loader and for LoRA adapters."""
        from mstar.model.loader import CheckpointRules
        from mstar.model.qwen3_5.weight_loader import _STACKED_PARAMS, qwen3_5_name_remapper

        return CheckpointRules(stacked_params=tuple(_STACKED_PARAMS), remap=qwen3_5_name_remapper)

    # The decoder contract `SampledTokenDecoder` drives (as `Qwen3DenseLM`).

    @property
    def embed_dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self, input_embeds: torch.Tensor, *, label: str,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``(tokens, hidden)`` in, the stack's normed output out. A step split over the SP ranks
        runs the stack on this rank's range of its tokens, and the attention and recurrent
        resources exchange what they need; identity on a copied step. Each row's label comes
        from the step's segments, so ``label`` goes unread."""
        if self.shard is None:
            return self.model(input_embeds, cos_sin=cos_sin)
        cos, sin = (None, None) if cos_sin is None else cos_sin
        input_embeds, cos, sin = scatter(self.shard, input_embeds, cos, sin)
        hidden = self.model(input_embeds, cos_sin=None if cos_sin is None else (cos, sin))
        return gather(self.shard, hidden)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)
