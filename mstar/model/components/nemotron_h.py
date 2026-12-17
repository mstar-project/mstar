"""Shared Nemotron-H hybrid Mamba-2 / NoPE-GQA / squared-ReLU MLP backbone.

Used by both ``mstar.model.nemotron_duplex`` (Nano LLM) and ``mstar.model.tlp``
(TLP 4B LM). Layers are heterogeneous, driven by ``config.layer_types``:

    * ``"mamba"``     — Mamba-2 mixer with recurrent (conv + ssm) state in the
      engine's pool via ``causal_conv`` / ``mamba2``
    * ``"attention"`` — NoPE GQA self-attention over a paged KV cache
    * ``"mlp"``       — non-gated squared-ReLU MLP

Also provides engine-free ``offline_forward`` / ``prefill`` / ``decode_step``
reference methods used by Nemotron Duplex's offline and parity paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mstar.engine.state import causal_conv, mamba2
from mstar.model.components.attention import Attention
from mstar.model.components.norm import RMSNorm
from mstar.utils.mamba_ssm_kernels import resolve_gated_rmsnorm, run_triton_gated_rmsnorm


class NemotronHConfigLike(Protocol):
    """Structural config accepted by the shared Nemotron-H backbone."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    rms_norm_eps: float
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attention_bias: bool
    mlp_bias: bool
    mamba_num_heads: int
    mamba_head_dim: int
    d_inner: int
    ssm_state_size: int
    n_groups: int
    conv_kernel: int
    conv_dim: int
    mamba_proj_bias: bool
    use_conv_bias: bool

    @property
    def layer_types(self) -> tuple[str, ...] | list[str]: ...


# ---------------------------------------------------------------------------
# Cached decode state (engine-free O(T) path; additive to offline_forward)
# ---------------------------------------------------------------------------


@dataclass
class NemotronHCache:
    """Per-layer decode cache for the O(T) cached path (single sequence).

    Populated by :meth:`NemotronHLLM.prefill` and mutated in place by
    :meth:`NemotronHLLM.decode_step`. Only the layer kinds that carry state
    have entries:

        * ``attn[layer_idx]``  -> ``[k, v]``, each ``(Lh, num_kv_heads, head_dim)``
        * ``conv[layer_idx]``  -> ``(conv_dim, conv_kernel-1)``
        * ``ssm[layer_idx]``   -> ``(nheads, head_dim, d_state)`` (fp32)
    """

    attn: dict[int, list[Tensor]] = field(default_factory=dict)
    conv: dict[int, Tensor] = field(default_factory=dict)
    ssm: dict[int, Tensor] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Mixers & norms
# ---------------------------------------------------------------------------


def _rms_fp32(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Llama-style RMSNorm in fp32 (offline path — avoids the bf16 fused kernel)."""
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * weight.float()).to(dtype)


class NemotronHAttention(Attention):
    """GQA self-attention with NoPE (Nemotron-H applies no positional encoding)."""

    def _apply_rope(self, q, k, label):  # noqa: ARG002 - override to disable RoPE
        return q, k

    def offline_forward(self, hidden_states: Tensor) -> Tensor:
        """Eager full-sequence causal self-attention for offline inference."""
        L = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(L, self.num_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(hidden_states).view(L, self.num_kv_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(hidden_states).view(L, self.num_kv_heads, self.head_dim).transpose(0, 1)
        n_rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(n_rep, dim=0)
        v = v.repeat_interleave(n_rep, dim=0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(0, 1).reshape(L, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def prefill(self, hidden_states: Tensor):
        """Cached-path prefill returning ``(out (L, H), k, v)``."""
        L = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(L, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(L, self.num_kv_heads, self.head_dim)
        n_rep = self.num_heads // self.num_kv_heads
        kh = k.transpose(0, 1).repeat_interleave(n_rep, dim=0)
        vh = v.transpose(0, 1).repeat_interleave(n_rep, dim=0)
        out = F.scaled_dot_product_attention(q.transpose(0, 1), kh, vh, is_causal=True)
        out = out.transpose(0, 1).reshape(L, self.num_heads * self.head_dim)
        return self.o_proj(out), k.detach(), v.detach()

    def decode_forward(self, x: Tensor, kv_cache_for_layer):
        """Single-token cached decode returning ``(out (1, H), (k_all, v_all))``."""
        k_cache, v_cache = kv_cache_for_layer
        q = self.q_proj(x).view(1, self.num_heads, self.head_dim)
        k_new = self.k_proj(x).view(1, self.num_kv_heads, self.head_dim)
        v_new = self.v_proj(x).view(1, self.num_kv_heads, self.head_dim)
        k_all = torch.cat([k_cache, k_new], dim=0)
        v_all = torch.cat([v_cache, v_new], dim=0)
        n_rep = self.num_heads // self.num_kv_heads
        kh = k_all.transpose(0, 1).repeat_interleave(n_rep, dim=0)
        vh = v_all.transpose(0, 1).repeat_interleave(n_rep, dim=0)
        out = F.scaled_dot_product_attention(q.transpose(0, 1), kh, vh, is_causal=False)
        out = out.transpose(0, 1).reshape(1, self.num_heads * self.head_dim)
        return self.o_proj(out), (k_all.detach(), v_all.detach())


class NemotronHMLP(nn.Module):
    """Non-gated squared-ReLU MLP: ``down_proj(relu(up_proj(x))**2)``."""

    def __init__(self, config: NemotronHConfigLike):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(torch.square(F.relu(self.up_proj(hidden_states))))


class RMSNormGated(nn.Module):
    """Mamba-2 gated RMSNorm (grouped, ``norm_before_gate=False``).

    Computes ``rms_norm_per_group(y * silu(z)) * weight``. Uses the fused Triton
    ``rmsnorm_fn`` kernel on CUDA when available (resolved eagerly via
    :meth:`warmup_kernels` or on first CUDA call, never during CPU/meta build).
    """

    def __init__(self, dim: int, eps: float, group_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.group_size = group_size
        self.n_groups = dim // group_size
        self._triton_fn: Any = None
        self._triton_resolved = False

    def warmup_kernels(self) -> None:
        """Resolve the fused Triton kernel ahead of the first CUDA step."""
        if not self._triton_resolved:
            self._triton_fn = resolve_gated_rmsnorm()
            self._triton_resolved = True

    def forward(self, y: Tensor, z: Tensor) -> Tensor:
        if y.device.type == "cuda":
            if not self._triton_resolved:
                self.warmup_kernels()
            if self._triton_fn is not None:
                return run_triton_gated_rmsnorm(
                    self._triton_fn, y, self.weight, z, self.eps, self.group_size,
                )
        dtype = y.dtype
        yf = y.float() * F.silu(z.float())
        shape = yf.shape
        yf = yf.reshape(*shape[:-1], self.n_groups, self.group_size)
        yf = yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + self.eps)
        yf = yf.reshape(shape)
        return (yf * self.weight.float()).to(dtype)


class Mamba2Mixer(nn.Module):
    """Mamba-2 mixer whose recurrent state lives in the engine's pool.

    Param layout matches HF ``NemotronHMamba2Mixer``:
        in_proj: [z (d_inner) | xBC (conv_dim) | dt (nheads)]
        conv1d: depthwise over conv_dim channels, kernel=conv_kernel (causal)
        A_log, D, dt_bias per head; gated RMSNorm(d_inner); out_proj
    """

    def __init__(self, config: NemotronHConfigLike, layer_idx: int, *, mamba_key: str = "mamba_state"):
        super().__init__()
        self.layer_idx = layer_idx
        self._mamba_key = mamba_key
        self.nheads = config.mamba_num_heads
        self.head_dim = config.mamba_head_dim
        self.d_inner = config.d_inner
        self.d_state = config.ssm_state_size
        self.n_groups = config.n_groups
        self.conv_kernel = config.conv_kernel
        self.conv_dim = config.conv_dim

        in_proj_out = 2 * self.d_inner + 2 * self.n_groups * self.d_state + self.nheads
        self.in_proj = nn.Linear(config.hidden_size, in_proj_out, bias=config.mamba_proj_bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel,
            groups=self.conv_dim,
            padding=self.conv_kernel - 1,
            bias=config.use_conv_bias,
        )
        self.A_log = nn.Parameter(torch.empty(self.nheads))
        self.D = nn.Parameter(torch.empty(self.nheads))
        self.dt_bias = nn.Parameter(torch.empty(self.nheads))
        self.norm = RMSNormGated(
            self.d_inner, eps=config.rms_norm_eps, group_size=self.d_inner // self.n_groups,
        )
        self.out_proj = nn.Linear(self.d_inner, config.hidden_size, bias=config.mamba_proj_bias)
        self.state = None

    def bind_state(self, handles: dict) -> None:
        self.state = handles.get(self._mamba_key)

    def _split_in_proj(self, projected: Tensor):
        z, xBC, dt = torch.split(
            projected, [self.d_inner, self.conv_dim, self.nheads], dim=-1,
        )
        return z, xBC, dt

    def _ssd_scan(self, x, dt, A, B, C, h0=None):
        """Sequential SSD reference scan (standalone/offline path)."""
        L = x.shape[0]
        heads_per_group = self.nheads // self.n_groups
        B = B.repeat_interleave(heads_per_group, dim=1)
        C = C.repeat_interleave(heads_per_group, dim=1)
        dA = torch.exp(dt * A)
        h = (
            h0
            if h0 is not None
            else x.new_zeros(self.nheads, self.head_dim, self.d_state)
        )
        ys = []
        for t in range(L):
            dBx = (dt[t].unsqueeze(-1) * x[t]).unsqueeze(-1) * B[t].unsqueeze(1)
            h = dA[t].view(-1, 1, 1) * h + dBx
            y_t = torch.einsum("hpn,hn->hp", h, C[t])
            ys.append(y_t)
        y = torch.stack(ys, dim=0)
        y = y + self.D.view(1, -1, 1) * x
        return y, h

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Engine forward over packed rows ``[total_tokens, H]``."""
        if self.state is None:
            out, _, _ = self._forward_seq(hidden_states, None, None)
            return out
        n = hidden_states.shape[0]
        z, xBC, dt = self._split_in_proj(self.in_proj(hidden_states))
        xBC = causal_conv(
            self.state, self.layer_idx, xBC, weight=self.conv1d.weight.squeeze(1), bias=self.conv1d.bias,
        )
        x, B, C = torch.split(
            xBC, [self.d_inner, self.n_groups * self.d_state, self.n_groups * self.d_state], dim=-1,
        )
        y = mamba2(
            self.state, self.layer_idx, x.view(n, self.nheads, self.head_dim), dt,
            B.view(n, self.n_groups, self.d_state), C.view(n, self.n_groups, self.d_state),
            self.A_log, self.D, self.dt_bias,
        )
        y = self.norm(y.reshape(n, self.d_inner).to(hidden_states.dtype), z)
        return self.out_proj(y)

    def _forward_seq(self, hidden_states, prev_conv, prev_ssm):
        """One request's standalone full-sequence Mamba over ``hidden_states`` ``[L, H]``."""
        L = hidden_states.shape[0]
        z, xBC, dt = self._split_in_proj(self.in_proj(hidden_states))

        xBC_t = xBC.transpose(0, 1).unsqueeze(0)
        if prev_conv is not None:
            xBC_t = torch.cat([prev_conv.unsqueeze(0), xBC_t], dim=-1)
        conv_out = self.conv1d(xBC_t)[..., : xBC_t.shape[-1]]
        conv_out = conv_out[..., -L:]
        xBC = F.silu(conv_out.squeeze(0).transpose(0, 1))
        raw = xBC_t.squeeze(0)
        k1 = self.conv_kernel - 1
        if raw.shape[-1] >= k1:
            new_conv = raw[:, -k1:].contiguous()
        else:
            pad = raw.new_zeros(self.conv_dim, k1 - raw.shape[-1])
            new_conv = torch.cat([pad, raw], dim=-1)

        x, B, C = torch.split(
            xBC,
            [self.d_inner, self.n_groups * self.d_state, self.n_groups * self.d_state],
            dim=-1,
        )
        x = x.view(L, self.nheads, self.head_dim)
        B = B.view(L, self.n_groups, self.d_state)
        C = C.view(L, self.n_groups, self.d_state)

        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt.float() + self.dt_bias.float())

        y, new_ssm = self._ssd_scan(x.float(), dt, A, B.float(), C.float(), h0=prev_ssm)
        y = y.reshape(L, self.d_inner).to(hidden_states.dtype)
        y = self.norm(y, z)
        return self.out_proj(y), new_conv.detach(), new_ssm.detach()

    def prefill(self, hidden_states: Tensor):
        """Cached-path prefill returning ``(out (L, H), conv_state, ssm_state)``."""
        return self._forward_seq(hidden_states, None, None)

    def decode_step(self, hidden_state: Tensor, conv_state: Tensor, ssm_state: Tensor):
        """Single-token Mamba recurrence from cached conv/ssm state."""
        z, xBC, dt = self._split_in_proj(self.in_proj(hidden_state))
        xBC_new = xBC.transpose(0, 1)
        window = torch.cat([conv_state, xBC_new], dim=-1)
        w = self.conv1d.weight[:, 0, :]
        conv_out = (window * w).sum(-1)
        if self.conv1d.bias is not None:
            conv_out = conv_out + self.conv1d.bias
        new_conv_state = window[:, 1:].contiguous()
        xBC_c = F.silu(conv_out).unsqueeze(0)

        x, B, C = torch.split(
            xBC_c,
            [self.d_inner, self.n_groups * self.d_state, self.n_groups * self.d_state],
            dim=-1,
        )
        x = x.view(1, self.nheads, self.head_dim)
        B = B.view(1, self.n_groups, self.d_state)
        C = C.view(1, self.n_groups, self.d_state)

        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt.float() + self.dt_bias.float())

        y, new_ssm = self._ssd_scan(x.float(), dt, A, B.float(), C.float(), h0=ssm_state)
        y = y.reshape(1, self.d_inner).to(hidden_state.dtype)
        y = self.norm(y, z)
        return self.out_proj(y), new_conv_state.detach(), new_ssm.detach()


# ---------------------------------------------------------------------------
# Block + hybrid backbone
# ---------------------------------------------------------------------------


def _build_mixer(
    config: NemotronHConfigLike,
    kind: str,
    layer_idx: int,
    *,
    attn_key: str,
    kv_key: str,
    mamba_key: str,
) -> nn.Module:
    if kind == "mamba":
        return Mamba2Mixer(config, layer_idx, mamba_key=mamba_key)
    if kind == "attention":
        return NemotronHAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            qk_norm=False,
            rms_norm_eps=config.rms_norm_eps,
            attn_key=attn_key,
            kv_key=kv_key,
            pos_key=None,  # NoPE
            layer=layer_idx,
        )
    if kind == "mlp":
        return NemotronHMLP(config)
    raise ValueError(f"Unknown Nemotron-H layer kind: {kind!r}")


class NemotronHBlock(nn.Module):
    """Pre-norm residual block: ``h + mixer(norm(h))`` (single norm per block)."""

    def __init__(
        self,
        config: NemotronHConfigLike,
        kind: str,
        layer_idx: int,
        *,
        attn_key: str,
        kv_key: str,
        mamba_key: str = "mamba_state",
    ):
        super().__init__()
        self.kind = kind
        self.layer_idx = layer_idx
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = _build_mixer(
            config, kind, layer_idx, attn_key=attn_key, kv_key=kv_key, mamba_key=mamba_key,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        return hidden_states + self.mixer(self.norm(hidden_states))

    def offline_forward(self, hidden_states: Tensor) -> Tensor:
        """Engine-free block for offline inference; ``hidden_states`` is ``(L, H)``."""
        normed = _rms_fp32(hidden_states, self.norm.weight, self.norm.variance_epsilon)
        if self.kind == "attention":
            out = self.mixer.offline_forward(normed)
        else:
            out = self.mixer(normed)
        return hidden_states + out

    def prefill(self, hidden_states: Tensor, cache: NemotronHCache) -> Tensor:
        """Cached-path prefill for one block; populates ``cache`` in place."""
        normed = _rms_fp32(hidden_states, self.norm.weight, self.norm.variance_epsilon)
        if self.kind == "attention":
            out, k, v = self.mixer.prefill(normed)
            cache.attn[self.layer_idx] = [k, v]
        elif self.kind == "mamba":
            out, conv_state, ssm_state = self.mixer.prefill(normed)
            cache.conv[self.layer_idx] = conv_state
            cache.ssm[self.layer_idx] = ssm_state
        else:
            out = self.mixer(normed)
        return hidden_states + out

    def decode_step(self, hidden_state: Tensor, cache: NemotronHCache) -> Tensor:
        """Cached-path single-token decode for one block; mutates ``cache``."""
        normed = _rms_fp32(hidden_state, self.norm.weight, self.norm.variance_epsilon)
        if self.kind == "attention":
            out, new_kv = self.mixer.decode_forward(normed, cache.attn[self.layer_idx])
            cache.attn[self.layer_idx] = [new_kv[0], new_kv[1]]
        elif self.kind == "mamba":
            out, new_conv, new_ssm = self.mixer.decode_step(
                normed, cache.conv[self.layer_idx], cache.ssm[self.layer_idx],
            )
            cache.conv[self.layer_idx] = new_conv
            cache.ssm[self.layer_idx] = new_ssm
        else:
            out = self.mixer(normed)
        return hidden_state + out


class NemotronHLLM(nn.Module):
    """Hybrid Nemotron-H layer stack + final norm (no embeddings)."""

    def __init__(
        self,
        config: NemotronHConfigLike,
        *,
        attn_key: str,
        kv_key: str,
        mamba_key: str = "mamba_state",
    ):
        super().__init__()
        self.config = config
        kinds = config.layer_types
        self.layers = nn.ModuleList(
            [
                NemotronHBlock(
                    config, kinds[i], i, attn_key=attn_key, kv_key=kv_key, mamba_key=mamba_key,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def consolidate_qkv_weights(self) -> None:
        """Consolidate separate q/k/v projections on every attention layer after weight load."""
        for block in self.layers:
            if isinstance(block.mixer, NemotronHAttention):
                block.mixer.consolidate_qkv_weight()

    def warmup_kernels(self) -> None:
        """Eagerly resolve optional CUDA Triton kernels (fused gated RMSNorm) at load time."""
        for block in self.layers:
            if isinstance(block.mixer, Mamba2Mixer):
                block.mixer.norm.warmup_kernels()

    def forward(self, input_embeds: Tensor) -> Tensor:
        """Engine forward over packed rows ``[sum(seq_lens), H]``."""
        hidden = input_embeds
        for block in self.layers:
            hidden = block(hidden)
        return self.norm_f(hidden)

    def offline_forward(self, input_embeds: Tensor) -> Tensor:
        """Engine-free full-sequence forward; ``input_embeds`` is ``(L, H)``."""
        hidden = input_embeds
        for block in self.layers:
            hidden = block.offline_forward(hidden)
        return _rms_fp32(hidden, self.norm_f.weight, self.norm_f.variance_epsilon)

    def prefill(self, input_embeds: Tensor):
        """Cached O(T) prefill returning ``(hidden (L, H), cache)``."""
        cache = NemotronHCache()
        hidden = input_embeds
        for block in self.layers:
            hidden = block.prefill(hidden, cache)
        hidden = _rms_fp32(hidden, self.norm_f.weight, self.norm_f.variance_epsilon)
        return hidden, cache

    def decode_step(self, input_embed: Tensor, cache: NemotronHCache) -> Tensor:
        """Cached O(T) decode of one new token; mutates ``cache`` in place."""
        hidden = input_embed
        for block in self.layers:
            hidden = block.decode_step(hidden, cache)
        return _rms_fp32(hidden, self.norm_f.weight, self.norm_f.variance_epsilon)
