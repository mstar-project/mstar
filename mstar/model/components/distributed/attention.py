"""TP-aware self- and cross-attention.

Mirrors ``mstar.model.components.Attention`` but with the QKV projection
sharded across heads via ``QKVParallelLinear`` and the output projection
all-reduced via ``RowParallelLinear``. QK-norm (if enabled) and RoPE
each operate on this rank's local slice of heads — no cross-rank
communication beyond the AllReduce hidden inside ``o_proj``.

Worker integration:
  * The per-rank ``num_heads`` / ``num_kv_heads`` come from
    ``self.qkv_proj`` (already computed by ``QKVParallelLinear`` based on
    the comm group's world size and GQA replica count).
  * The KV resource's ``KVConfig`` must carry the per-rank head counts so
    paged attention reads / writes the right slice. ``KVConfig.shard()``
    narrows them to one rank's slice at build time, from the instance
    world size (tp * sp).

For non-standard RoPE (qwen3's 3D MRoPE), subclass and override
``_rotate_state`` on state handles, or ``_apply_rope`` on resources — the
latter the same shape as the non-parallel ``Attention``.
"""
from __future__ import annotations

import torch
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.distributed.utils import divide, kv_head_replicas
from mstar.engine.resources.convenience import AttentionCallable
from mstar.engine.state import add_read, rope
from mstar.model.components.distributed.linear import (
    ColumnParallelLinear,
    KVColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from mstar.model.components.norm import RMSNorm


class ParallelAttention(nn.Module):
    def __init__(
        self,
        *,
        comm_group: CommGroup | None = None,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        qkv_bias: bool = False,
        o_bias: bool = False,
        qk_norm: bool = False,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10_000.0,
        rope_scale: float = 1.0,
        rope_low_freq_factor: float = 1.0,
        rope_high_freq_factor: float = 1.0,
        rope_old_context_len: int = 8192,
        input_hidden_size: int | None = None,
        output_hidden_size: int | None = None,
        attn_key: str = "attn",
        kv_key: str = "kv",
        pos_key: str | None = "rope",
        layer: int | None = None,
        kv_layer_set: str | None = None,
    ):
        super().__init__()
        # resource labels this layer calls; see components/attention.py
        self._attn_key = attn_key
        self._kv_key = kv_key
        self._pos_key = pos_key
        # the KV pool layer set this layer's stack joined, if any (a drafter's): its layer
        # indices are the set's own, which the pool places (`AttentionCallable`)
        self._kv_layer_set = kv_layer_set
        self.attn = None
        self.kv = None
        self.pos = None
        self.layer = None if layer is None else torch.tensor(layer, device="cpu")
        self.state = None
        if comm_group is None:
            comm_group = CommGroup.trivial()
        self.comm_group = comm_group
        self.hidden_size = hidden_size
        self.input_hidden_size = input_hidden_size or hidden_size
        # what o_proj writes back: the input's width unless a layer reads a wider one (EAGLE-3's 2H)
        self.output_hidden_size = output_hidden_size or self.input_hidden_size
        self.head_dim = head_dim
        self.total_num_heads = num_heads
        self.total_num_kv_heads = num_kv_heads

        self.qkv_proj = QKVParallelLinear(
            comm_group=comm_group,
            hidden_size=self.input_hidden_size,
            head_size=head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_kv_heads,
            bias=qkv_bias,
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads

        self.o_proj = RowParallelLinear(
            comm_group=comm_group,
            input_size=num_heads * head_dim,
            output_size=self.output_hidden_size,
            bias=o_bias,
            input_is_parallel=True,
            reduce_results=True,
        )

        self.rope_theta = rope_theta
        self.rope_scale = rope_scale
        self.rope_low_freq_factor = rope_low_freq_factor
        self.rope_high_freq_factor = rope_high_freq_factor
        self.rope_old_context_len = rope_old_context_len

        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def _project_qkv(
        self, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        q_size = self.num_heads * self.head_dim
        k_size = self.num_kv_heads * self.head_dim
        v_size = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, k_size, v_size], dim=-1)
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        return q, k, v

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm is None:
            return q, k
        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(q.reshape(-1, self.head_dim)).view(q_shape)
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(k_shape)
        return q, k

    def bind_resources(self, resources: dict) -> None:
        """Resolve the resources this layer calls. See
        ``NodeSubmodule.bind_node_resources``."""
        self.attn = resources.get(self._attn_key)
        self.kv = resources.get(self._kv_key)
        self.pos = None if self._pos_key is None else resources.get(self._pos_key)
        # see Attention.bind_resources
        self.attend = AttentionCallable(kv=self.kv, attn=self.attn, layer_set=self._kv_layer_set)

    def bind_state(self, handles: dict) -> None:
        """See ``Attention.bind_state``."""
        self.state = None if self._kv_layer_set is not None else handles.get(self._kv_key)

    def _rotate_state(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # see Attention._attend_state
        return (q, k) if self._pos_key is None else rope(self.state, q, k)

    def _attend_state(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # This still rotates in a frame of its own, which `forward` avoids. Its one caller is Command A+'s fused path,
        # which passes q and k as views of one projection with no QK norm, and is safe only because the model sets
        # `disable_torch_compile`.
        q, k = self._rotate_state(q, k)
        return add_read(self.state, self.layer, q, k=k, v=v)

    def _apply_rope(
        self,
        q: torch.Tensor, k: torch.Tensor, label: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard 1D RoPE through the position resource. Override for
        non-standard schemes (3D MRoPE, etc.).

        The llama31 kwargs go through unconditionally, as they did on the old
        cache-handle path — passing them selects flashinfer's llama31 kernel."""
        if self.pos is None:
            return q, k
        return self.pos.apply_qk(
            q, k, label=label,
            rope_theta=self.rope_theta,
            rope_scale=self.rope_scale,
            low_freq_factor=self.rope_low_freq_factor,
            high_freq_factor=self.rope_high_freq_factor,
            old_context_len=self.rope_old_context_len,
        )

    def write_kv(self, hidden_states: torch.Tensor) -> None:
        """``hidden_states``' K/V written into the pool at this layer's cursor without
        attending: context a stack writes but doesn't run (DSpark's). Projected, normed
        and rotated by the unfused ops; the query half is computed and dropped, since q
        and k share the fused projection and the norm. Written as the attention writes
        them, through its exchange where one runs (`AttentionCallable.write_alone`, which
        refuses a backend that writes K/V only inside its own run)."""
        q, k, v = self._project_qkv(hidden_states)
        q, k = self._apply_qk_norm(q, k)
        _, k = self._apply_rope(q, k, self.attend.label)
        self.attend.write_alone(k, v)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Label and layer index come off the resources' cursors; see
        ``Attention.forward``."""
        num_tokens = hidden_states.shape[0]
        q, k, v = self._project_qkv(hidden_states)
        q, k = self._apply_qk_norm(q, k)
        if self.state is not None:
            # Rotate here rather than in `_attend_state`: the break in `add_read` compiles that method as a frame of
            # its own, whose inputs q and k are views of one projection, and rotating those aliased inputs in place
            # fails Inductor's `assert_size_stride` at boot.
            q, k = self._rotate_state(q, k)
            attn_output = add_read(self.state, self.layer, q, k=k, v=v)
        else:
            q, k = self._apply_rope(q, k, self.attend.label)
            attn_output = self.attend(q, k, v)
        attn_output = attn_output.reshape(num_tokens, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class ParallelCrossAttention(nn.Module):
    """Cross-attention split across tensor-parallel ranks.

    Each rank handles a subset of attention heads, then the output projection
    combines their contributions with an all-reduce.
    """

    lora_unservable = dict.fromkeys(("k_proj", "v_proj"), "projects the encoder context, not the step's tokens")

    def __init__(
        self,
        *,
        comm_group: CommGroup | None = None,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        head_dim: int,
        q_bias: bool = True,
        k_bias: bool = False,
        v_bias: bool = True,
        o_bias: bool = True,
        context_kv_key: str,
        layer: int,
    ):
        super().__init__()

        if comm_group is None:
            comm_group = CommGroup.trivial()
        self.comm_group = comm_group

        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        # If no num_kv_heads is specified, we use num_heads.
        self.total_num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads

        tp_size = comm_group.world_size

        assert num_heads >= tp_size, (
            "Parallel cross attention cannot handle head replication over Q."
        )

        inner = num_heads * head_dim
        self.num_heads = divide(num_heads, tp_size)
        self.head_dim = head_dim

        # If num_kv_heads is not specified, num_heads is the number of heads for q,k and v.
        # It is then required to have TP_size <= num_heads; otherwise divide(tp_size, self.total_num_heads)
        # will raise.
        if num_kv_heads is not None:
            self.num_kv_heads, self.num_kv_head_replicas = kv_head_replicas(num_kv_heads, tp_size)
        else :
            self.num_kv_heads = self.num_heads

        self.k_proj = KVColumnParallelLinear(
            comm_group=comm_group,
            input_size=hidden_size,
            head_size=head_dim,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=k_bias,
        )
        self.v_proj = KVColumnParallelLinear(
            comm_group=comm_group,
            input_size=hidden_size,
            head_size=head_dim,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=v_bias,
        )
        self.q_proj = ColumnParallelLinear(
            comm_group=comm_group,
            input_size=hidden_size,
            output_size=inner,
            bias=q_bias,
        )
        self.out_proj = RowParallelLinear(
            comm_group=comm_group,
            input_size=inner,
            output_size=hidden_size,
            bias=o_bias,
            input_is_parallel=True,
            reduce_results=True,
        )

        self._context_kv_key = context_kv_key
        self.layer = torch.tensor(layer, device="cpu")
        self.context = None

    def compute_kv(
        self, encoder_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the encoder context to K/V for the cross-attention pool.

        ``(enc_len, hidden) -> (k, v)``, each ``(enc_len, num_kv_heads, head_dim)``.
        Override to reshape for a model-specific pool layout.
        """
        enc_len = encoder_states.shape[0]
        k = self.k_proj(encoder_states).view(enc_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(encoder_states).view(enc_len, self.num_kv_heads, self.head_dim)
        return k, v

    def bind_state(self, handles: dict) -> None:
        """The context array's handle. Refused on a node that doesn't declare the array."""
        self.context = handles.get(self._context_kv_key)
        if self.context is None:
            raise self._no_context()

    def _no_context(self) -> ValueError:
        # A node with no handles never calls `bind_state`, so the layer refuses again at its first call.
        return ValueError(f"ParallelCrossAttention: layer {int(self.layer)} reads the array {self._context_kv_key!r}, "
                          "which this node doesn't declare")

    def add_context(self, encoder_states: torch.Tensor) -> None:
        """Add this layer's K/V of the encoder output to the context array, on the walk that carries it."""
        if self.context is None:
            raise self._no_context()
        k, v = self.compute_kv(encoder_states)
        self.context.add(self.layer, k=k, v=v)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
        if self.context is None:
            raise self._no_context()
        attn = self.context.read(self.layer, q)
        attn = attn.reshape(num_tokens, self.num_heads * self.head_dim)
        return self.out_proj(attn)
