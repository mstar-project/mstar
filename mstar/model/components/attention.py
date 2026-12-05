"""Multi-head attention with GQA, optional QK-norm, and pluggable RoPE.

Constructed with separate ``q_proj`` / ``k_proj`` / ``v_proj`` Linears
matching the HF checkpoint layout. After loading, call
``consolidate_qkv_weight()`` to fuse them into a single
``qkv_proj_weight`` buffer (one fused GEMM instead of three) and null
out the originals; the forward branches on whether consolidation has
happened.

Variations supported:
  * GQA via ``num_kv_heads`` < ``num_heads``.
  * Optional bias on qkv / o projections.
  * Optional per-head QK-norm (RMSNorm applied to q / k after projection,
    before RoPE) — used by qwen3.
  * Different ``input_hidden_size`` from the model's nominal ``hidden_size``
    (used by pi05's action expert, which shares K/V dims with PaliGemma
    but has its own width).
  * Llama-style RoPE scaling parameters (``rope_scale``,
    ``low_freq_factor``, etc.) for the cache-handle path.

For non-standard RoPE schemes (e.g. qwen3's 3D MRoPE), subclass and
override ``_apply_rope`` rather than going through the position resource.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.resources.convenience import AttentionCallable
from mstar.engine.state import add_read, rope
from mstar.model.components.norm import RMSNorm


class Attention(nn.Module):
    def __init__(
        self,
        *,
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
        attn_key: str = "attn",
        kv_key: str = "kv",
        pos_key: str | None = "rope",
        layer: int | None = None,
        kv_layer_set: str | None = None,
    ):
        super().__init__()
        # Resource labels this layer calls, as the model declared them in
        # ``declare_state`` or ``get_node_resources``. Resolved to objects in
        # ``bind_resources``; ``pos_key=None`` is a model whose positions are
        # baked in elsewhere.
        self._attn_key = attn_key
        self._kv_key = kv_key
        self._pos_key = pos_key
        # the KV pool layer set this layer's stack joined, if any (a drafter's): its layer
        # indices are the set's own, which the pool places (`AttentionCallable`)
        self._kv_layer_set = kv_layer_set
        self.attn = None
        self.kv = None
        self.pos = None
        # the model's id for this layer, a plain attribute that `.to(device)` leaves on the CPU, and its handle where
        # the model declares the array
        self.layer = None if layer is None else torch.tensor(layer, device="cpu")
        self.state = None

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.input_hidden_size = input_hidden_size or hidden_size

        # RoPE configuration: stashed for ``_apply_rope`` to pass through
        # to the cache handle. Subclasses overriding the rope path can
        # ignore these.
        self.rope_theta = rope_theta
        self.rope_scale = rope_scale
        self.rope_low_freq_factor = rope_low_freq_factor
        self.rope_high_freq_factor = rope_high_freq_factor
        self.rope_old_context_len = rope_old_context_len

        q_out = num_heads * head_dim
        kv_out = num_kv_heads * head_dim
        self.q_proj = nn.Linear(self.input_hidden_size, q_out, bias=qkv_bias)
        self.k_proj = nn.Linear(self.input_hidden_size, kv_out, bias=qkv_bias)
        self.v_proj = nn.Linear(self.input_hidden_size, kv_out, bias=qkv_bias)
        self.o_proj = nn.Linear(q_out, self.input_hidden_size, bias=o_bias)

        if qk_norm:
            # Per-head RMSNorm; standard (non-Gemma) mode.
            self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def consolidate_qkv_weight(self) -> None:
        """Fuse ``q_proj``/``k_proj``/``v_proj`` weights into a single
        ``qkv_proj_weight`` buffer and null out the originals. Idempotent.
        """
        if self.q_proj is None:
            return
        if self.q_proj.bias is not None:
            raise NotImplementedError(
                "consolidate_qkv_weight does not yet handle biases."
            )
        qkv = torch.cat(
            (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0,
        ).contiguous()
        self.register_buffer("qkv_proj_weight", qkv, persistent=False)
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None

    def _project_qkv(
        self, hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        if self.q_proj is not None:
            q = self.q_proj(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
            k = self.k_proj(hidden_states).view(num_tokens, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            q_dim = self.num_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            qkv = F.linear(hidden_states, self.qkv_proj_weight)
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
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
        ``NodeSubmodule.bind_node_resources``.

        ``.get``: a layer may be bound on a node that owns only some of them.
        """
        self.attn = resources.get(self._attn_key)
        self.kv = resources.get(self._kv_key)
        self.pos = None if self._pos_key is None else resources.get(self._pos_key)
        # One callable per layer is fine here: unlike cosmos3 it is never passed
        # into a traced function, so nothing specializes on its identity.
        self.attend = AttentionCallable(kv=self.kv, attn=self.attn, layer_set=self._kv_layer_set)

    def bind_state(self, handles: dict) -> None:
        """Take the handle on this layer's array, where the model declares it, whose calls then replace the
        resources'. See ``NodeSubmodule.bind_node_state``. A layer that joins its pool as a layer set (a drafter's)
        reads the pool through the resources, so it takes no handle, though its KV key names the target's array."""
        self.state = None if self._kv_layer_set is not None else handles.get(self._kv_key)

    def _attend_state(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # The declared `Rope` picks the kernel here, so this layer's ``rope_*`` arguments have no effect on this path.
        if self._pos_key is not None:
            q, k = rope(self.state, q, k)
        return add_read(self.state, self.layer, q, k=k, v=v)

    def _apply_rope(
        self,
        q: torch.Tensor, k: torch.Tensor, label: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard 1D RoPE through the position resource.

        Override in subclasses for non-standard schemes (3D MRoPE, etc.).
        """
        if self.pos is None:
            return q, k
        # The llama31 kwargs go through unconditionally, as they did on the
        # old cache-handle path — passing them at all selects flashinfer's
        # llama31 kernel, so dropping them here would change the numerics of
        # every model using this layer.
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
        """The label and layer index are cursors on the resources, set by the
        caller running the layer stack (``attend.bind_step`` once, then
        ``attend.set_layer_idx`` per layer) rather than passed in per call."""
        num_tokens = hidden_states.shape[0]
        q, k, v = self._project_qkv(hidden_states)
        q, k = self._apply_qk_norm(q, k)
        if self.state is not None:
            attn_output = self._attend_state(q, k, v)
        else:
            q, k = self._apply_rope(q, k, self.attend.label)
            attn_output = self.attend(q, k, v)
        attn_output = attn_output.reshape(num_tokens, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class CrossAttention(nn.Module):
    """Multi-head cross-attention over an engine-managed encoder-context KV.

    For encoder-decoder models (Whisper, etc.): the decoder attends to a
    fixed encoder context whose K/V are computed once at prefill and written
    into a KV resource of their own, under the ``context_label`` the model's
    ``CrossAttentionConfig`` names (see issue #160). Q is projected per step;
    K/V projections are exposed via ``compute_kv`` so the submodule can write
    them into that cache at encode time.

    Q/K/V/O are separate ``nn.Linear`` matching the HF layout. Subclasses
    override projection details (bias flags, a ``compute_kv`` that reshapes
    for a model-specific pool layout) as needed; the default matches
    Whisper (q/v/o biased, k unbiased).
    """

    lora_unservable = dict.fromkeys(("k_proj", "v_proj"), "projects the encoder context, not the step's tokens")

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        q_bias: bool = True,
        k_bias: bool = False,
        v_bias: bool = True,
        o_bias: bool = True,
        source: str = "default",
        cross_key: str | None = None,
        context_kv_key: str | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        # ``source`` named a pool on the old facade; each source is its own
        # cross-attention resource now, so it doubles as the default label.
        self.source = source
        self._cross_key = cross_key or source
        self._context_kv_key = context_kv_key
        self.cross = None
        self.context_kv = None
        inner = num_heads * head_dim
        self.q_proj = nn.Linear(hidden_size, inner, bias=q_bias)
        self.k_proj = nn.Linear(hidden_size, inner, bias=k_bias)
        self.v_proj = nn.Linear(hidden_size, inner, bias=v_bias)
        self.out_proj = nn.Linear(inner, hidden_size, bias=o_bias)

    def compute_kv(
        self, encoder_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the encoder context to K/V for the cross-attention pool.

        ``(enc_len, hidden) -> (k, v)``, each ``(enc_len, num_heads, head_dim)``.
        Override to reshape for a model-specific pool layout.
        """
        enc_len = encoder_states.shape[0]
        k = self.k_proj(encoder_states).view(enc_len, self.num_heads, self.head_dim)
        v = self.v_proj(encoder_states).view(enc_len, self.num_heads, self.head_dim)
        return k, v

    def bind_resources(self, resources: dict) -> None:
        """Resolve this source's cross-attention resource and the cache
        holding its context. See ``NodeSubmodule.bind_node_resources``."""
        self.cross = resources[self._cross_key]
        key = self._context_kv_key
        if key is None:
            # the resource already names the cache it attends
            key = self.cross.context_cache_key
        self.context_kv = resources[key]

    # Same cursor API as AttentionCallable, so a layer loop drives self- and
    # cross-attention the same way. Not an AttentionCallable itself: nothing is
    # written here, and the context cache is a different resource.
    def bind_step(self, label: str) -> None:
        self.cross.set_default_label(label)

    def set_layer_idx(self, layer_idx: int) -> None:
        self.context_kv.set_default_layer_idx(layer_idx)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Label and layer index come off the resources' cursors; see
        ``Attention.forward``."""
        num_tokens = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
        # nothing is written here: the context was written once at encode time
        attn = self.cross.run(q, kv_cache_layer=self.context_kv.layer_view())
        attn = attn.reshape(num_tokens, self.num_heads * self.head_dim)
        return self.out_proj(attn)
