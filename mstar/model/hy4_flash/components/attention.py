"""Hy4-flash's gated MLA: the shared absorbed MLA (``components/mla.py``) with a learned sink per head, a sigmoid
gate on each head's output, the sandwich norm after ``o_proj`` and, on the sparse layers, the compressed indexer,
whose top-k read picks the positions a query attends. The window layers' reach is their array's `Window` read."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.engine.state import add_read, rope, selects
from mstar.model.components.distributed import ColumnParallelLinear
from mstar.model.components.mla import MLAAttention
from mstar.model.components.norm import RMSNorm
from mstar.model.hy4_flash.config import INDEX, KV_SPARSE, KV_SWA, SPARSE


def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The reference's RMSNorm: normalized in fp32, cast back to ``x``'s dtype, then scaled by ``weight``."""
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    return weight * x32.to(dtype)


class CompressedIndexer(nn.Module):
    """A sparse layer's indexer: each token's key, which the index array keeps, and each query's heads and head
    weights, which its top-k read scores the pooled keys with. ``pool`` is the function the read pools a complete
    group of keys with. Names follow the checkpoint's ``self_attn.compressed_indexer``."""

    def __init__(self, config):
        super().__init__()
        self.n_heads, self.head_dim = config.index_n_heads, config.index_head_dim
        self.rope_dim, self.eps = config.qk_rope_head_dim, config.rms_norm_eps
        d = self.head_dim
        self.query_projection = nn.Linear(config.q_lora_rank, self.n_heads * d, bias=False)
        self.head_weight_projection = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.token_key_projection = nn.Linear(config.hidden_size, d, bias=False)
        self.token_key_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.key_value_projection = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.key_gate_projection = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.key_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.intra_group_ape = nn.Parameter(torch.zeros(config.index_group, d, dtype=torch.float32),
                                            requires_grad=False)
        self.weight_scale = self.n_heads ** -0.5 * d ** -0.5
        # the sparse layers' latent array, whose Rope the indexer rotates with
        self.kv = None

    def _rope_tail(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """``x (T, H, D)`` with its trailing ``rope_dim`` channels rotated at ``positions`` by the sparse array's
        Rope (the kernel rotates a row's leading channels, in place, so the tail is copied out)."""
        head, tail = x.split([x.shape[-1] - self.rope_dim, self.rope_dim], dim=-1)
        tail, _ = rope(self.kv, tail.clone(memory_format=torch.contiguous_format), None, at=positions)
        return torch.cat([head, tail.to(x.dtype)], dim=-1)

    def token_keys(self, x: torch.Tensor) -> torch.Tensor:
        """``(T, D)``: what the index array keeps per token."""
        return ref_rms_norm(self.token_key_projection(x), self.token_key_norm.weight, self.eps)

    def query(self, q_c: torch.Tensor, x: torch.Tensor, positions: torch.Tensor):
        """Each row's index query ``(T, H, D)`` and head weights ``(T, H)`` fp32."""
        q = self.query_projection(q_c).view(q_c.shape[0], self.n_heads, self.head_dim)
        q = self._rope_tail(q, positions)
        with torch.autocast(x.device.type, enabled=False):
            w = self.head_weight_projection(x).float() * self.weight_scale
        return q.float(), w

    def pool(self, keys: torch.Tensor, first_positions: torch.Tensor) -> torch.Tensor:
        """``keys (G, group, D)`` of groups -> their pooled keys ``(G, D)``, rotated at each group's first position.
        The pooling runs in fp32: a softmax over a few slots in bf16 loses near-tie order."""
        dtype = keys.dtype
        with torch.autocast(keys.device.type, enabled=False):
            grouped = keys.float()
            values = self.key_value_projection(grouped)
            gates = self.key_gate_projection(grouped) + self.intra_group_ape
            pooled = (values * gates.softmax(dim=1)).sum(dim=1)
            pooled = ref_rms_norm(pooled, self.key_norm.weight, self.eps).to(dtype)
        return self._rope_tail(pooled.unsqueeze(1), first_positions).squeeze(1)


class Hy4Attention(MLAAttention):
    """One layer's gated MLA on its kind's latent array (``kv_sparse`` or ``kv_swa``)."""

    def __init__(self, config, kind: str, layer_idx: int, comm_group: CommGroup | None = None):
        comm_group = comm_group or CommGroup.trivial()
        geometry = config.attention(kind)
        super().__init__(geometry, comm_group, layer_idx, kv_key=KV_SPARSE if kind == SPARSE else KV_SWA)
        self.kind = kind
        self.comm_group = comm_group
        heads = geometry.num_attention_heads
        self.linear_gate = ColumnParallelLinear(comm_group, config.hidden_size, heads * self.v_head_dim, bias=False)
        self.learnable_sink_param = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32),
                                                 requires_grad=False)
        self.learnable_sink_param.weight_loader = self._load_sinks
        self.post_proj_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # the sandwich norm takes o_proj's partial and reduces it in its kernel
        self.o_proj.reduce_results = False
        self.compressed_indexer = CompressedIndexer(config) if kind == SPARSE else None
        self.index = None

    def _apply(self, fn, recurse=True):
        # a dtype or device move (`to_empty` too) builds new parameters, without the loader
        result = super()._apply(fn, recurse=recurse)
        self.learnable_sink_param.weight_loader = self._load_sinks
        return result

    def _load_sinks(self, param: torch.Tensor, loaded: torch.Tensor) -> None:
        """This rank's heads' sinks."""
        start = self.comm_group.rank * self.num_heads
        param.data.copy_(loaded[start:start + self.num_heads].float())

    def bind_state(self, handles: dict) -> None:
        super().bind_state(handles)
        if self.compressed_indexer is not None:
            self.index = handles.get(INDEX)
            self.compressed_indexer.kv = self.state

    # the indexer queries from q_c, so the picks go through the fused prep
    fused_prep_selects = True

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if not self.mla_absorb:
            raise NotImplementedError("Hy4-flash runs the absorbed MLA only")
        gate = self.linear_gate(hidden_states)
        num_tokens = hidden_states.shape[0]
        fused = F.linear(hidden_states, self.fused_qkv_a_proj_weight)
        attn_latent = self._attend_state(fused, hidden_states, position_ids)
        out = self.gated(self._out(attn_latent), gate)
        world = self.comm_group.world_size
        out = self.o_proj(out.view(num_tokens, -1))
        return self.post_proj_norm(out, self.comm_group if world > 1 else None)

    def gated(self, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Each head's output times the sigmoid of its gate, eager: compiled into one kernel it would round once from
        fp32, where the reference rounds the sigmoid and the product to bf16 each."""
        return out * torch.sigmoid(gate)

    def _sinks(self) -> torch.Tensor:
        return self.learnable_sink_param

    def _selects(self, **sparse) -> bool:
        return True

    def _select(self, hidden_states, q_c, position_ids, **sparse):
        if self.compressed_indexer is None or self.index is None:
            return None
        return self._index_pass(hidden_states, q_c, position_ids)

    def _index_pass(self, hidden_states, q_c, position_ids):
        """Add this layer's token keys, which pools each row's run, and return each row's picks, or None while no row
        reaches past the top-k."""
        indexer = self.compressed_indexer
        self.index.add(self.layer, k=indexer.token_keys(hidden_states), pool=indexer.pool)
        if not selects(self.index):
            return None
        q, weights = indexer.query(q_c, hidden_states, position_ids)
        return self.index.read(self.layer, q, weights=weights)

    def _write_and_attend(self, q, k, v, q_pe=None, *, keep=None, selected=None):
        ckv, kpe = k[:, :self.kv_lora_rank], k[:, self.kv_lora_rank:]
        return add_read(self.state, self.layer, q, keep=keep, ckv=ckv, kpe=kpe, q_pe=q_pe, selected=selected,
                        sinks=self._sinks())
