"""Thinker MoE transformer with FlashInfer paged KV cache for Qwen3-Omni.

Architecture: embed_tokens -> N decoder layers -> final RMSNorm -> lm_head
Each decoder layer: input_layernorm -> attention -> residual -> post_attention_layernorm -> MLP/MoE -> residual

Key differences from Orpheus:
- MoE (``instantiate_moe_block``) on most layers, dense MLP on ``mlp_only_layers``
- QK-norm in attention (handled by ``Qwen3OmniAttention``)
- 3D MRoPE (passed through as ``cos_sin_3d``)
- Captures layer-0 embeddings and layer-N hidden states for Talker conditioning

Weight name prefix: ``thinker.``
  - thinker.model.embed_tokens.weight
  - thinker.model.layers.{i}.input_layernorm.weight
  - thinker.model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
  - thinker.model.layers.{i}.self_attn.{q,k}_norm.weight
  - thinker.model.layers.{i}.block_sparse_moe.gate.weight
  - thinker.model.layers.{i}.block_sparse_moe.experts.{j}.{gate,up,down}_proj.weight
  - thinker.model.layers.{i}.mlp.{gate,up,down}_proj.weight (dense layers)
  - thinker.model.norm.weight
  - thinker.lm_head.weight
"""

import functools
import re
from typing import Optional, Tuple

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.state import gather, scatter
from mstar.model.components import (
    MoeParallelConfig,
    MoeParallelMixin,
    RMSNorm,
    TopKRouter,
    instantiate_moe_block,
)
from mstar.model.components.decoder_layer import no_cursor
from mstar.model.components.distributed import ParallelGatedMLP
from mstar.model.loader.base import CheckpointRules, StackedParamRule
from mstar.model.qwen3_omni.components.attention import Qwen3OmniAttention
from mstar.model.qwen3_omni.config import THINKER_ATTN, THINKER_KV, THINKER_POS, THINKER_SHARD, Qwen3OmniModelConfig


def thinker_remap(name: str) -> str | None:
    """HF checkpoint names (after the ``thinker.`` prefix) as this model's parameters.

    The ``block_sparse_moe`` -> ``mlp`` rename, and each expert's
    ``experts.{N}.{gate,up,down}_proj.weight`` rewritten to
    ``experts.{proj}.__expert{N}__.weight``, which ``thinker_stacked_params`` routes
    into the fused expert tensors with a shard id naming the projection and expert.
    """
    if "rotary_emb" in name:
        return None
    name = name.replace("block_sparse_moe.", "mlp.")
    m = re.match(r"(.*)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", name)
    if m:
        prefix, expert_idx, proj = m.groups()
        return f"{prefix}.experts.{proj}.__expert{expert_idx}__.weight"
    return name


@functools.cache
def thinker_stacked_params(num_experts: int) -> tuple[StackedParamRule, ...]:
    """The fused-parameter routing: per-expert projections into the packed expert
    tensors (first: the dense ``.gate_proj`` suffix would also match a remapped expert
    key, and the first matching rule wins), then dense gate/up and q/k/v."""
    rules = []
    for i in range(num_experts):
        # the source suffix includes ".weight", so the target (a bare parameter, not a
        # Linear) has none
        rules.append(StackedParamRule(".experts.gate_up_proj", f".experts.gate_proj.__expert{i}__.weight", f"gate:{i}"))
        rules.append(StackedParamRule(".experts.gate_up_proj", f".experts.up_proj.__expert{i}__.weight", f"up:{i}"))
        rules.append(StackedParamRule(".experts.down_proj", f".experts.down_proj.__expert{i}__.weight", f"down:{i}"))
    rules += [
        StackedParamRule(".gate_up_proj", ".gate_proj", 0),
        StackedParamRule(".gate_up_proj", ".up_proj", 1),
        StackedParamRule(".qkv_proj", ".q_proj", "q"),
        StackedParamRule(".qkv_proj", ".k_proj", "k"),
        StackedParamRule(".qkv_proj", ".v_proj", "v"),
    ]
    return tuple(rules)


class Qwen3OmniThinkerLayer(nn.Module):
    """Single Thinker decoder layer: attention + MoE/dense MLP.

    Uses the MoE block ``instantiate_moe_block`` picks for ``moe_parallel``
    for most layers, and a dense ``ParallelGatedMLP`` (SiLU SwiGLU) for
    layers in ``mlp_only_layers``.

    Args:
        config: top-level Qwen3-Omni model configuration.
        layer_idx: index of this layer in the stack.
        comm_group: TP communication group for MoE/MLP sharding.
        moe_parallel: TP or EP for the routed experts; TP when None.
    """

    def __init__(
        self, config: Qwen3OmniModelConfig, layer_idx: int,
        comm_group: CommGroup | None = None,
        moe_parallel: MoeParallelConfig | None = None,
    ):
        super().__init__()
        tc = config.thinker_text

        self.hidden_size = tc.hidden_size

        # Pre-attention layernorm
        self.input_layernorm = RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)

        # Self-attention with QK-norm and 3D MRoPE
        self.self_attn = Qwen3OmniAttention(
            hidden_size=tc.hidden_size,
            num_heads=tc.num_attention_heads,
            num_kv_heads=tc.num_key_value_heads,
            head_dim=tc.head_dim,
            rope_theta=tc.rope_theta,
            rms_norm_eps=tc.rms_norm_eps,
            use_mrope=True,
            comm_group=comm_group,
            attn_key=THINKER_ATTN,
            kv_key=THINKER_KV,
            layer=layer_idx,
            pos_key=THINKER_POS
        )

        # Post-attention layernorm
        self.post_attention_layernorm = RMSNorm(
            tc.hidden_size, eps=tc.rms_norm_eps
        )

        # MoE or dense MLP depending on layer index.
        use_moe = (
            layer_idx not in tc.mlp_only_layers
            and tc.num_experts > 0
            and (layer_idx + 1) % tc.decoder_sparse_step == 0
        )
        self.is_moe = use_moe
        if use_moe:
            self.mlp = instantiate_moe_block(
                hidden_size=tc.hidden_size,
                moe_intermediate_size=tc.moe_intermediate_size,
                num_experts=tc.num_experts,
                num_experts_per_tok=tc.num_experts_per_tok,
                norm_topk_prob=tc.norm_topk_prob,
                comm_group=comm_group,
                moe_parallel=moe_parallel,
                router=TopKRouter(
                    tc.hidden_size, tc.num_experts, tc.num_experts_per_tok,
                    norm_topk_prob=tc.norm_topk_prob, fused_softmax_topk=True,
                ),
            )
        else:
            self.mlp = ParallelGatedMLP(
                hidden_size=tc.hidden_size,
                intermediate_size=tc.intermediate_size,
                activation="silu",
                comm_group=comm_group,
            )
        # Under TP, attention and the MLP return partial sums, which the next norm
        # all-reduces in its fused add + RMSNorm.
        self.norm_group = comm_group if comm_group is not None and comm_group.world_size > 1 else None
        if self.norm_group is not None:
            self.self_attn.o_proj.reduce_results = False
            if use_moe:
                # EP's experts must sum over the group the norm reduces over
                assert self.mlp.comm_group is comm_group
                self.mlp.reduce_results = False
            else:
                self.mlp.down_proj.reduce_results = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin_3d: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mrope_section: Optional[list[int]] = None,
        token_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The layer after its input norm, with its residual adds deferred into the
        next norm (FlashInfer's fused add + RMSNorm, in place).

        Args:
            hidden_states: [tokens, hidden_size], the input norm's output.
            residual: [tokens, hidden_size], the residual stream entering the layer.
            cos_sin_3d: (cos, sin) for 3D MRoPE, each [tokens, head_dim].
            mrope_section: section sizes for interleaved 3D MRoPE.
            token_valid: [tokens] bool; False rows are padding the MoE skips.

        Returns:
            (this layer's MLP output, the residual stream before it); under TP the
            output is this rank's partial sum
        """
        hidden_states = self.self_attn(
            hidden_states,
            cos_sin_3d=cos_sin_3d,
            mrope_section=mrope_section,
        )
        hidden_states, residual = self.post_attention_layernorm.forward_residual(
            hidden_states, residual, self.norm_group,
        )
        if token_valid is not None and self.is_moe:
            return self.mlp(hidden_states, token_valid=token_valid), residual
        return self.mlp(hidden_states), residual


class Qwen3OmniThinkerTextModel(nn.Module):
    """Inner text model (maps to ``thinker.model.*`` in HF weights)."""

    def __init__(
        self, config: Qwen3OmniModelConfig, comm_group: CommGroup | None = None,
        moe_parallel: MoeParallelConfig | None = None,
    ):
        super().__init__()
        tc = config.thinker_text
        self.embed_tokens = nn.Embedding(tc.vocab_size, tc.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3OmniThinkerLayer(config, layer_idx=i, comm_group=comm_group, moe_parallel=moe_parallel)
            for i in range(tc.num_hidden_layers)
        ])
        self.norm = RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
        self.norm_group = self.layers[0].norm_group if len(self.layers) else None


class Qwen3OmniThinkerModel(MoeParallelMixin, nn.Module):
    """Thinker: MoE transformer backbone for Qwen3-Omni.

    HF weight layout::

        thinker.model.embed_tokens.weight
        thinker.model.layers.{i}.*
        thinker.model.norm.weight
        thinker.lm_head.weight

    Produces:
    - Final hidden states (after all layers + final norm) for text logits
    - Layer-0 embeddings (before any transformer layers) for Talker conditioning
    - Layer-N hidden states (``accept_hidden_layer``) for Talker conditioning
    """

    def __init__(
        self, config: Qwen3OmniModelConfig, comm_group: CommGroup | None = None,
        moe_parallel: MoeParallelConfig | None = None,
    ):
        super().__init__()
        tc = config.thinker_text

        self.hidden_size = tc.hidden_size
        self.num_layers = tc.num_hidden_layers
        self.num_experts = tc.num_experts
        self.accept_hidden_layer = config.accept_hidden_layer

        self.model = Qwen3OmniThinkerTextModel(config, comm_group=comm_group, moe_parallel=moe_parallel)

        self.lm_head = nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)

        self.init_moe_parallel(moe_parallel)
        # the node's sequence shard, which brackets the layer stack (`bind_state`)
        self.shard = None

    def bind_state(self, handles) -> None:
        """The node's sequence shard, where the model declares one. See ``NodeSubmodule.bind_node_state``."""
        self.shard = handles.get(THINKER_SHARD)

    def checkpoint_rules(self) -> CheckpointRules:
        """How the full model's checkpoint (``thinker.*``) lands here, and where LoRA
        adapters land."""
        return CheckpointRules(
            stacked_params=thinker_stacked_params(self.num_experts), remap=thinker_remap,
            prefix="thinker.",
        )

    def _deepstack_process(
        self, hidden_states: torch.Tensor, visual_embeds: torch.Tensor
    ):
        # NOTE: must ensure that visual_embeds is the same shape as hidden_states,
        # and zero where we do not have visual tokens!!
        hidden_states += visual_embeds
        return hidden_states

    def forward(
        self,
        input_embeds: torch.Tensor,
        cos_sin_3d: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        mrope_section: Optional[list[int]] = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        keep_states: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            input_embeds: [tokens, hidden_size] -- pre-embedded input
                (token embeddings possibly merged with multimodal features).
            cos_sin_3d: (cos, sin) for 3D MRoPE, each [tokens, head_dim].
            mrope_section: section sizes for interleaved 3D MRoPE,
                e.g. [24, 20, 20].
            num_valid_tokens: ``(1,)`` real token count; rows past it are
                CUDA-graph padding. Used only under ``mask_padding``.
            keep_states: False skips the two states below, which only the
                Talker reads.

        Returns:
            hidden_states: [tokens, hidden_size] -- final normed hidden states
            layer_0_embed: [tokens, hidden_size] -- input before any layers
            layer_n_hidden: [tokens, hidden_size] or None -- hidden states
                entering layer ``accept_hidden_layer`` (for Talker conditioning)
        """
        # The fused norms update the residual stream in place, so it starts from
        # a copy: ``input_embeds`` (a captured graph's static input) stays as
        # staged, and is the layer-0 input the Talker takes.
        hidden_states = input_embeds.clone()
        layer_0_embed = input_embeds if keep_states else None
        layer_n_hidden = None
        # over the whole step: its padding rows are its last
        token_valid = self.moe_token_valid(hidden_states, num_valid_tokens)
        shard = self.shard
        if shard is not None:
            # A step split over the SP ranks runs the stack on this rank's range of its
            # tokens; attention exchanges what it needs. Identity on a copied step.
            cos, sin = cos_sin_3d if cos_sin_3d is not None else (None, None)
            hidden_states, cos, sin, token_valid, *deepstack = scatter(
                shard, hidden_states, cos, sin, token_valid, *(deepstack_visual_embeds or ()),
            )
            cos_sin_3d = None if cos is None else (cos, sin)
            deepstack_visual_embeds = deepstack or None

        # The Talker takes transformers' hidden_states[accept_hidden_layer]: index 0 is
        # the embeds, so index k is the stream entering layer k
        accept = self.accept_hidden_layer if keep_states else -1
        group = self.model.norm_group
        residual = None
        for layer_idx, decoder_layer in enumerate(self.model.layers):
            no_cursor(layer_idx, decoder_layer.self_attn)
            # a layer's output is ``residual + hidden_states``, reduced over ``group``
            hidden_states, residual = decoder_layer.input_layernorm.forward_residual(
                hidden_states, residual, group,
            )
            if layer_idx == accept:
                # later norms update the stream in place
                layer_n_hidden = residual.clone()
            hidden_states, residual = decoder_layer(
                hidden_states,
                residual,
                cos_sin_3d=cos_sin_3d,
                mrope_section=mrope_section,
                token_valid=token_valid,
            )

            # add visual features to the stream leaving the first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                residual = self._deepstack_process(
                    residual,
                    deepstack_visual_embeds[layer_idx],
                )

        # Final layer norm
        hidden_states, residual = self.model.norm.forward_residual(hidden_states, residual, group)
        if accept == self.num_layers:
            layer_n_hidden = residual
        if shard is not None:
            # the head, sampling and the Talker's states read every token
            hidden_states, layer_n_hidden = gather(shard, hidden_states, layer_n_hidden)

        return hidden_states, layer_0_embed, layer_n_hidden
