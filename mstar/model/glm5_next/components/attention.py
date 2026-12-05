"""GLM-5.3-Flash's MLA layer: the shared MLA (``components/mla.py``) without decoupled dims, plus
the DSA k-pool indexer each full-attention layer ships. Its KDA layers are the shared
``ParallelKimiDeltaAttention`` (``components/distributed/kda.py``)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.state import pool_prior
from mstar.model.components.mla import MLAAttention
from mstar.model.glm5_next.config import INDEX_KEYS, KV_CACHE, Glm5NextModelConfig

# the reference indexer's k_norm is LayerNorm(head_dim, eps=1e-6) with a bias, not rms_norm_eps
_INDEXER_K_NORM_EPS = 1e-6


class Glm5NextIndexer(nn.Module):
    """DSA k-pool indexer parameters for one full-attention layer."""

    def __init__(self, config: Glm5NextModelConfig) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        self.kpool = config.index_kpool

        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=_INDEXER_K_NORM_EPS)
        # k-pool compression: an additive prior per pool member and the member gate (F.linear, no bias)
        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.kpool, self.head_dim))
        self.index_kpool_compress_gate = nn.Parameter(
            torch.zeros(self.head_dim, config.hidden_size))

    def keys_and_gate(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each token's index key ``(T, D)`` and its pool gate ``(T, D)``."""
        k = self.k_norm(self.wk(hidden_states))
        return k, F.linear(hidden_states, self.index_kpool_compress_gate)

    def query_and_weights(
        self, q_c: torch.Tensor, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The score's query heads ``(T, H, D)`` and fp32 head weights ``(T, H)``, which carry
        the head-count and softmax scales (relu commutes with a positive scale)."""
        q = self.wq_b(q_c).view(q_c.shape[0], self.n_heads, self.head_dim)
        scale = self.n_heads ** -0.5 * self.head_dim ** -0.5
        return q, self.weights_proj(hidden_states).float() * scale


class Glm5NextMLAAttention(MLAAttention):
    """The shared MLA with no decoupled dims (``mla_use_nope``, ``qk_rope_head_dim`` 0), absorbed,
    through the latent array's handle at its model layer id. Under dsa_long_context the layer adds
    its indexer's keys to the key array and attends each row's picks (``_select``)."""

    def __init__(
        self,
        config: Glm5NextModelConfig,
        comm_group: CommGroup | None = None,
        layer_idx: int | None = None,
    ) -> None:
        if not config.mla_absorb:
            raise ValueError(
                "Glm5NextMLAAttention serves the absorbed path only (mla_absorb=True)"
            )
        super().__init__(config, comm_group, layer_idx, kv_key=KV_CACHE)
        # every full-attention layer, the MTP layer's too, ships its own indexer
        self.indexer = Glm5NextIndexer(config)
        # dsa_long_context: the k-pool index keys' handle
        self.keys = None

    def bind_state(self, handles: dict) -> None:
        super().bind_state(handles)
        self.keys = handles.get(INDEX_KEYS)
        if self.keys is not None:
            # each pool's gates add this layer's prior; the handle keeps the parameter, which the weights load into
            pool_prior(self.keys, self.layer, self.indexer.index_kpool_compress_ape)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_states (T, hidden)`` flat engine layout, out the same."""
        return super().forward(hidden_states, None)

    def _selects(self, **sparse) -> bool:
        return self.keys is not None

    def _select(self, hidden_states, q_c, position_ids, **sparse):
        """dsa_long_context: add the step's index keys and gates, then pick each row's pools, prefill rows
        included (each over its own causal prefix); None without the key array."""
        if self.keys is None:
            return None
        k, gate = self.indexer.keys_and_gate(hidden_states)
        self.keys.add(self.layer, k=k, gate=gate)
        q, weights = self.indexer.query_and_weights(q_c, hidden_states)
        return self.keys.read(self.layer, q, weights=weights)

    def forward_block_row(
        self, hidden_states: torch.Tensor, row: int, latents: torch.Tensor,
    ) -> torch.Tensor:
        """``MLAAttention.forward_block_row`` over ``latents (N, block, L)``, the step's
        cache rows so far, which the MTP step allocates."""
        return super().forward_block_row(
            hidden_states, None, row, latents.shape[1], {"latent": latents})
