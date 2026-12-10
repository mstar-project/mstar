"""Inkling 2's DSpark drafter (DFlare tap mixing + 3-layer draft transformer + recurrent Markov head).

The checkpoint's ``mtp_config`` and ``mtp.safetensors`` specify a 3-layer block drafter with its own
KV array (``DRAFT_KV``: sliding-window layers 0 and 2, full-attention layer 1, plain rotate-half RoPE
with ``rope_theta = 1e6``) and a per-request ``Value`` (``DRAFT_RNN``) carrying the last kept
position's mixed tap vector ``f_rnn`` for the recurrent Markov head.

A verify step of ``k`` drafts (``k <= block_size - 1``, 7 for Inkling-2-Mini):

    propose   runs ``[embed(anchor), mask_embed x k]`` through the 3 draft layers with scratch K/V
              (``keep=False``) and ``DraftBlock`` reads; positions ``1..k`` (``sample_from_anchor=False``)
              project through the target's ``lm_head`` for base logits, and the recurrent Markov head
              steps left to right with ``f_rnn`` and pre-folded ``lm_head @ hidden_out`` to emit ``[n, k]``
    target    runs ``[anchor, d1 .. dk]`` through Inkling 2 and returns taps at ``target_layer_ids``
    verified  mixes the block's taps per draft layer (DFlare ``mix_rmsnorm``), projects ``kv_proj_ctx``
              + ``k_norm_ctx`` + RoPE into ``DRAFT_KV`` (kept over the scratch slots; settled by
              ``accepted + 1``), and writes each row's last kept position's mixed tap to ``DRAFT_RNN``

A prompt step keeps the prompt's context K/V in ``DRAFT_KV`` and writes each prompt row's last-token
``f_rnn`` to ``DRAFT_RNN`` (``prompted``).

Numerics follow the reference: tap mixing and RMSNorm run in fp32 and round to the activation dtype
(bf16), ``rnn_proj`` accumulates in fp32, the Markov gate rounds each intermediate in bf16, and
``hidden_out`` is folded into ``target.lm_head.weight`` in fp64 at ``finalize()`` before casting back
to the model dtype.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import add_read, at_last_token, positions, rope
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.norm import RMSNorm
from mstar.model.components.qwen3_lm import _plain_theta, qk_norm_rope_add, qk_norm_rope_attend
from mstar.model.inkling2.config import KV_CACHE
from mstar.model.loader.base import StackedParamRule, load_weights_into

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ModuleNotFoundError:
    _HAS_TRITON = False

__all__ = [
    "DRAFT_ATTN_FULL",
    "DRAFT_ATTN_SWA",
    "DRAFT_KV",
    "DRAFT_RNN",
    "Inkling2DSpark",
    "Inkling2DSparkConfig",
    "Inkling2DSparkDrafter",
    "markov_gate",
    "mix_rmsnorm",
]

# State contract names for Inkling 2's drafter
DRAFT_KV = "draft_kv"
DRAFT_ATTN_FULL = "draft_attn_full"
DRAFT_ATTN_SWA = "draft_attn_swa"
DRAFT_RNN = "draft_rnn"

# The one layer of the DRAFT_RNN Value
_RNN_LAYER = 0
# Vocab chunk size when folding lm_head @ hidden_out in fp64 (bounds peak scratch to ~300 MB)
_FOLD_VOCAB_CHUNK = 16384

# Trailing dots keep `.k_proj.` and `.k_proj_ctx.` disjoint in `_StackedMatcher`
_STACKED_PARAMS: list[StackedParamRule] = [
    StackedParamRule(target_suffix=".qkv_proj.", source_suffix=".q_proj.", shard_id="q"),
    StackedParamRule(target_suffix=".qkv_proj.", source_suffix=".k_proj.", shard_id="k"),
    StackedParamRule(target_suffix=".qkv_proj.", source_suffix=".v_proj.", shard_id="v"),
    StackedParamRule(target_suffix=".kv_proj_ctx.", source_suffix=".k_proj_ctx.", shard_id="k"),
    StackedParamRule(target_suffix=".kv_proj_ctx.", source_suffix=".v_proj_ctx.", shard_id="v"),
    StackedParamRule(target_suffix=".gate_up_proj.", source_suffix=".gate_proj.", shard_id="gate"),
    StackedParamRule(target_suffix=".gate_up_proj.", source_suffix=".up_proj.", shard_id="up"),
]


# ---------------------------------------------------------------------------
# Triton kernels + PyTorch fallbacks
# ---------------------------------------------------------------------------


def _mix_rmsnorm_torch(
    taps: torch.Tensor,
    alpha_row: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference fp32 DFlare tap mix + RMSNorm cast to ``taps.dtype``."""
    mixed = (taps.float() * alpha_row.float().view(1, -1, 1)).sum(dim=1)
    var = mixed.pow(2).mean(dim=-1, keepdim=True)
    return (mixed * torch.rsqrt(var + eps) * weight.float()).to(taps.dtype)


def _markov_gate_torch(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference bf16-rounded recurrent Markov gate."""
    dtype = state.dtype
    g, c, o = raw.to(dtype).chunk(3, dim=-1)
    g = torch.sigmoid(g.float()).to(dtype)
    c = torch.tanh(c.float()).to(dtype)
    one_minus_g = (1.0 - g).to(dtype)
    new_state = (g * state + one_minus_g * c).to(dtype)
    latent = torch.tanh(o.float()).to(dtype)
    return new_state, latent


if _HAS_TRITON:

    @triton.jit
    def _mix_rmsnorm_kernel(
        taps_ptr,
        alpha_ptr,
        weight_ptr,
        out_ptr,
        stride_t,
        stride_n,
        stride_o,
        N: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        eps,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < H
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        base = taps_ptr + row * stride_t
        for j in tl.static_range(N):
            a = tl.load(alpha_ptr + j).to(tl.float32)
            x = tl.load(base + j * stride_n + offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * a
        var = tl.sum(acc * acc, axis=0) / H
        w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = acc * tl.rsqrt(var + eps) * w
        tl.store(out_ptr + row * stride_o + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _markov_gate_kernel(
        raw_ptr,
        state_ptr,
        new_state_ptr,
        latent_ptr,
        stride_raw,
        stride_s,
        stride_ns,
        stride_l,
        R: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < R
        out_ty = state_ptr.dtype.element_ty

        raw_row = raw_ptr + row * stride_raw
        g_raw = tl.load(raw_row + offs, mask=mask, other=0.0).to(out_ty).to(tl.float32)
        c_raw = tl.load(raw_row + R + offs, mask=mask, other=0.0).to(out_ty).to(tl.float32)
        o_raw = tl.load(raw_row + 2 * R + offs, mask=mask, other=0.0).to(out_ty).to(tl.float32)
        s = tl.load(state_ptr + row * stride_s + offs, mask=mask, other=0.0).to(out_ty)

        g = tl.sigmoid(g_raw).to(out_ty)
        # Taylor branch avoids catastrophic cancellation of 2*sigmoid(2x) - 1 near 0
        c_f = tl.where(
            tl.abs(c_raw) < 1e-3,
            c_raw - (c_raw * c_raw * c_raw) * (1.0 / 3.0),
            2.0 * tl.sigmoid(2.0 * c_raw) - 1.0,
        )
        o_f = tl.where(
            tl.abs(o_raw) < 1e-3,
            o_raw - (o_raw * o_raw * o_raw) * (1.0 / 3.0),
            2.0 * tl.sigmoid(2.0 * o_raw) - 1.0,
        )
        c = c_f.to(out_ty)
        one_minus_g = (1.0 - g.to(tl.float32)).to(out_ty)
        term1 = (g.to(tl.float32) * s.to(tl.float32)).to(out_ty)
        term2 = (one_minus_g.to(tl.float32) * c.to(tl.float32)).to(out_ty)
        new_s = (term1.to(tl.float32) + term2.to(tl.float32)).to(out_ty)
        latent = o_f.to(out_ty)

        tl.store(new_state_ptr + row * stride_ns + offs, new_s, mask=mask)
        tl.store(latent_ptr + row * stride_l + offs, latent, mask=mask)


@torch.library.custom_op("mstar::inkling2_mix_rmsnorm", mutates_args=())
def mix_rmsnorm(
    taps: torch.Tensor,
    alpha_row: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Weighted sum of ``taps`` ``(tokens, num_taps, hidden)`` by ``alpha_row`` ``(num_taps,)``
    followed by fp32 RMSNorm with ``weight`` ``(hidden,)``, cast to ``taps.dtype``."""
    if not _HAS_TRITON or not taps.is_cuda:
        return _mix_rmsnorm_torch(taps, alpha_row, weight, eps)
    if taps.stride(-1) != 1:
        taps = taps.contiguous()
    alpha_row = alpha_row.contiguous()
    weight = weight.contiguous()
    tokens, num_taps, hidden = taps.shape
    out = taps.new_empty(tokens, hidden)
    if tokens == 0:
        return out
    block = triton.next_power_of_2(hidden)
    num_warps = 8 if block >= 2048 else (4 if block >= 512 else 2)
    _mix_rmsnorm_kernel[(tokens,)](
        taps, alpha_row, weight, out,
        taps.stride(0), taps.stride(1), out.stride(0),
        N=num_taps, H=hidden, BLOCK=block, eps=eps, num_warps=num_warps,
    )
    return out


@mix_rmsnorm.register_fake
def _mix_rmsnorm_fake(
    taps: torch.Tensor, alpha_row: torch.Tensor, weight: torch.Tensor, eps: float,
) -> torch.Tensor:
    del alpha_row, weight, eps
    return taps.new_empty(taps.shape[0], taps.shape[2])


@torch.library.custom_op("mstar::inkling2_markov_gate", mutates_args=())
def markov_gate(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrent Markov gate over ``raw`` ``(rows, 3 * rank)`` fp32 and ``state`` ``(rows, rank)``,
    returning ``(new_state, latent)`` in ``state.dtype`` with exact intermediate rounding."""
    if not _HAS_TRITON or not raw.is_cuda:
        return _markov_gate_torch(raw, state)
    if raw.stride(-1) != 1:
        raw = raw.contiguous()
    if state.stride(-1) != 1:
        state = state.contiguous()
    rows, rank = state.shape
    new_state = torch.empty_like(state)
    latent = torch.empty_like(state)
    if rows == 0:
        return new_state, latent
    block = triton.next_power_of_2(rank)
    num_warps = 4 if block >= 256 else 2
    _markov_gate_kernel[(rows,)](
        raw, state, new_state, latent,
        raw.stride(0), state.stride(0), new_state.stride(0), latent.stride(0),
        R=rank, BLOCK=block, num_warps=num_warps,
    )
    return new_state, latent


@markov_gate.register_fake
def _markov_gate_fake(raw: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    del raw
    return torch.empty_like(state), torch.empty_like(state)


# ---------------------------------------------------------------------------
# Config & spec helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Inkling2DSparkConfig:
    """Inkling 2's DSpark drafter settings, parsed from ``mtp_config`` in ``config.json``."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    unpadded_vocab_size: int
    block_size: int
    markov_rank: int
    target_layer_ids: tuple[int, ...]
    sliding_layers: frozenset[int] = frozenset()
    sliding_window: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 1_048_576
    markov_head_type: str = "rnn_hidden"
    final_logit_softcap: float | None = None

    def __post_init__(self) -> None:
        if self.num_hidden_layers < 1:
            raise ValueError(f"Inkling 2 DSpark needs num_hidden_layers >= 1; got {self.num_hidden_layers}")
        if self.block_size < 2:
            raise ValueError(f"Inkling 2 DSpark needs block_size >= 2 (k = block_size - 1 >= 1); got {self.block_size}")
        if self.markov_rank < 1:
            raise ValueError(f"Inkling 2 DSpark needs markov_rank >= 1; got {self.markov_rank}")
        if self.markov_head_type != "rnn_hidden":
            raise ValueError(
                f"Inkling 2 DSpark supports markov_head_type 'rnn_hidden' only; got {self.markov_head_type!r}"
            )
        if not self.target_layer_ids:
            raise ValueError("Inkling 2 DSpark needs at least one target_layer_ids tap")
        if self.unpadded_vocab_size > self.vocab_size or self.unpadded_vocab_size < 1:
            raise ValueError(
                f"unpadded_vocab_size {self.unpadded_vocab_size} must be in [1, vocab_size={self.vocab_size}]"
            )
        invalid_local = {i for i in self.sliding_layers if not 0 <= i < self.num_hidden_layers}
        if invalid_local:
            raise ValueError(
                f"local_layer_ids {sorted(invalid_local)} outside 0..{self.num_hidden_layers - 1}"
            )

    @property
    def num_layers(self) -> int:
        return self.num_hidden_layers

    @property
    def taps(self) -> tuple[int, ...]:
        """Target visits whose streams feed DFlare mixing (e.g. ``(5, 23, 41, 48)``)."""
        return self.target_layer_ids

    @property
    def max_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def full_layers(self) -> frozenset[int]:
        return frozenset(range(self.num_hidden_layers)) - self.sliding_layers

    @property
    def draft_sliding_window(self) -> int:
        """Sliding window covering the kept window plus the verify block (``sliding_window + block_size``)."""
        return self.sliding_window + self.block_size

    def is_sliding(self, layer: int) -> bool:
        return layer in self.sliding_layers

    @classmethod
    def from_hf(
        cls,
        source: Mapping[str, Any] | str | Path,
        *,
        vocab_size: int | None = None,
        unpadded_vocab_size: int | None = None,
        final_logit_softcap: float | None = None,
    ) -> Inkling2DSparkConfig:
        """Parse ``mtp_config`` from a checkpoint directory, ``config.json`` path, full config dict,
        or a bare ``mtp_config`` dict. Target-shared fields (``vocab_size``, ``unpadded_vocab_size``,
        ``final_logit_softcapping``) are inherited from ``text_config`` when omitted in ``mtp_config``."""
        if isinstance(source, str | Path):
            path = Path(source)
            cfg_path = path / "config.json" if path.is_dir() else path
            raw: Mapping[str, Any] = json.loads(cfg_path.read_text())
        else:
            raw = source

        text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), Mapping) else {}
        if isinstance(raw.get("mtp_config"), Mapping):
            mtp = raw["mtp_config"]
        elif isinstance(text_cfg.get("mtp_config"), Mapping):
            mtp = text_cfg["mtp_config"]
        elif "markov_rank" in raw and "block_size" in raw:
            mtp = raw
        else:
            raise ValueError("Inkling 2 config has no 'mtp_config'")

        if mtp.get("sample_from_anchor", False):
            raise ValueError("Inkling 2 DSpark with sample_from_anchor=True is not supported")
        if mtp.get("attention_bias", False):
            raise ValueError("Inkling 2 DSpark with attention_bias=True is not supported")
        if mtp.get("hidden_act", "silu") != "silu":
            raise ValueError(f"Inkling 2 DSpark with hidden_act {mtp['hidden_act']!r} is not supported")
        rope_cfg = mtp.get("rope_parameters") or mtp.get("rope_scaling") or {}
        rope_type = rope_cfg.get("rope_type", rope_cfg.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"Inkling 2 DSpark with rope scaling {rope_cfg!r} is not supported")

        resolved_vocab = (
            vocab_size
            if vocab_size is not None
            else mtp.get("vocab_size", text_cfg.get("vocab_size", raw.get("vocab_size")))
        )
        if resolved_vocab is None:
            raise ValueError("Inkling 2 DSpark config has no 'vocab_size' (pass vocab_size or full config.json)")
        resolved_unpadded = (
            unpadded_vocab_size
            if unpadded_vocab_size is not None
            else mtp.get(
                "unpadded_vocab_size",
                text_cfg.get("unpadded_vocab_size", raw.get("unpadded_vocab_size", resolved_vocab)),
            )
        )
        resolved_softcap = (
            final_logit_softcap
            if final_logit_softcap is not None
            else mtp.get(
                "final_logit_softcapping",
                mtp.get(
                    "final_logit_softcap",
                    text_cfg.get(
                        "final_logit_softcapping",
                        text_cfg.get("final_logit_softcap", raw.get("final_logit_softcapping")),
                    ),
                ),
            )
        )

        try:
            hidden_size = int(mtp["hidden_size"])
            num_hidden_layers = int(mtp["num_hidden_layers"])
            num_attention_heads = int(mtp["num_attention_heads"])
            num_key_value_heads = int(mtp["num_key_value_heads"])
            head_dim = int(mtp.get("head_dim") or hidden_size // num_attention_heads)
            intermediate_size = int(mtp["intermediate_size"])
            block_size = int(mtp["block_size"])
            markov_rank = int(mtp["markov_rank"])
            target_layer_ids = tuple(int(i) for i in mtp["target_layer_ids"])
        except KeyError as exc:
            raise ValueError(f"Inkling 2 mtp_config has no {exc.args[0]!r}") from None

        return cls(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            vocab_size=int(resolved_vocab),
            unpadded_vocab_size=int(resolved_unpadded),
            block_size=block_size,
            markov_rank=markov_rank,
            target_layer_ids=target_layer_ids,
            sliding_layers=frozenset(int(i) for i in mtp.get("local_layer_ids", ())),
            sliding_window=int(mtp.get("sliding_window_size", 1024)),
            rms_norm_eps=float(mtp.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_cfg.get("rope_theta", mtp.get("rope_theta", 1_000_000.0))),
            max_position_embeddings=int(mtp.get("max_position_embeddings", 1_048_576)),
            markov_head_type=str(mtp.get("markov_head_type", "rnn_hidden")),
            final_logit_softcap=None if resolved_softcap is None else float(resolved_softcap),
        )


@dataclass(frozen=True)
class Inkling2DSpark:
    """Spec helper mirroring `DSpark`: parses ``k`` draft tokens per step, builds the drafter module
    in the node's precision, and loads ``mtp.safetensors`` from the Inkling 2 checkpoint directory."""

    config: Inkling2DSparkConfig
    k: int
    checkpoint_dir: str | Path
    weights_file: str = "mtp.safetensors"

    # Context entries at position p project the target taps at p alone (no lookahead)
    lookahead = 0

    @property
    def num_layers(self) -> int:
        return self.config.num_hidden_layers

    @property
    def taps(self) -> tuple[int, ...]:
        return self.config.target_layer_ids

    def __post_init__(self) -> None:
        max_k = self.config.max_draft_tokens
        if not 1 <= self.k <= max_k:
            raise ValueError(
                f"num_draft_tokens {self.k}: Inkling 2 DSpark drafts 1 to block_size - 1 ({max_k}) tokens a step"
            )

    def build(
        self,
        *,
        array: str = DRAFT_KV,
        rnn: str = DRAFT_RNN,
        device: torch.device | str,
        precision: NodePrecision = NodePrecision(torch.bfloat16),
    ) -> Inkling2DSparkDrafter:
        """Build and materialize `Inkling2DSparkDrafter` on ``device`` in ``precision``, weights unset."""
        with torch.device("meta"):
            module = Inkling2DSparkDrafter(self.config, self.k, array=array, rnn=rnn)
        materialize(module, precision, device, at="drafter")
        module.reset_buffers()
        return module.requires_grad_(False).eval()

    def load(
        self,
        module: Inkling2DSparkDrafter,
        *,
        device: torch.device | str,
        target: nn.Module | None = None,
    ) -> set[str]:
        """Load ``mtp.safetensors`` into ``module`` (strict) and finalize against ``target`` if given."""
        from safetensors import safe_open

        path = Path(self.checkpoint_dir) / self.weights_file
        if not path.is_file():
            raise FileNotFoundError(f"Inkling 2 DSpark weights file not found: {path}")
        with safe_open(str(path), framework="pt", device=str(device)) as handle:
            weights = ((key, handle.get_tensor(key)) for key in handle.keys())
            loaded = module.load_weights(weights)
        if target is not None:
            module.finalize(target)
        return loaded


# ---------------------------------------------------------------------------
# Drafter submodules
# ---------------------------------------------------------------------------


class _DraftAttention(nn.Module):
    """Self-attention for one draft layer with separate context KV projections (``kv_proj_ctx`` + ``k_norm_ctx``)."""

    def __init__(self, config: Inkling2DSparkConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.qkv_proj = FusedColumnLinear(config.hidden_size, {"q": self.q_dim, "k": self.kv_dim, "v": self.kv_dim})
        self.kv_proj_ctx = FusedColumnLinear(config.hidden_size, {"k": self.kv_dim, "v": self.kv_dim})
        self.o_proj = nn.Linear(self.q_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_ctx = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        draft_kv: Any,
        fuse_qk_rope: bool,
        rope_theta: float,
    ) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        q, k, v = self.qkv_proj(hidden_states).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(tokens, self.num_heads, self.head_dim)
        k = k.view(tokens, self.num_kv_heads, self.head_dim)
        v = v.view(tokens, self.num_kv_heads, self.head_dim)
        if fuse_qk_rope:
            attn_out = qk_norm_rope_attend(
                draft_kv,
                self.layer,
                q,
                k,
                v,
                self.q_norm.weight,
                self.k_norm.weight,
                positions(draft_kv),
                rope_theta,
                float(self.q_norm.variance_epsilon),
                float(self.k_norm.variance_epsilon),
                keep=False,
            )
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
            q, k = rope(draft_kv, q, k)
            attn_out = add_read(draft_kv, self.layer, q, k=k, v=v, keep=False)
        return self.o_proj(attn_out.reshape(tokens, self.q_dim))

    def add_context(
        self,
        ctx: torch.Tensor,
        draft_kv: Any,
        fuse_qk_rope: bool,
        rope_theta: float,
    ) -> None:
        """Project mixed target taps into context K/V, apply ``k_norm_ctx`` + RoPE, and keep in ``draft_kv``."""
        tokens = ctx.shape[0]
        k, v = self.kv_proj_ctx(ctx).split((self.kv_dim, self.kv_dim), dim=-1)
        k = k.view(tokens, self.num_kv_heads, self.head_dim)
        v = v.view(tokens, self.num_kv_heads, self.head_dim)
        if fuse_qk_rope:
            qk_norm_rope_add(
                draft_kv,
                self.layer,
                k,
                v,
                self.k_norm_ctx.weight,
                positions(draft_kv),
                rope_theta,
                float(self.k_norm_ctx.variance_epsilon),
            )
        else:
            k = self.k_norm_ctx(k)
            k, _ = rope(draft_kv, k, None)
            draft_kv.add(self.layer, k=k, v=v)


class _DraftMLP(nn.Module):
    """SwiGLU MLP with fused ``gate_up_proj``."""

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        self.gate_up_proj = FusedColumnLinear(
            config.hidden_size, {"gate": config.intermediate_size, "up": config.intermediate_size},
        )
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj((F.silu(gate.float()) * up.float()).to(x.dtype))


class _DraftLayer(nn.Module):
    """One DSpark draft transformer layer plus its DFlare tap normalization."""

    def __init__(self, config: Inkling2DSparkConfig, layer: int):
        super().__init__()
        self.dflare_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _DraftAttention(config, layer=layer)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _DraftMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        draft_kv: Any,
        fuse_qk_rope: bool,
        rope_theta: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward_residual(x, residual)
        x = self.self_attn(x, draft_kv, fuse_qk_rope, rope_theta)
        x, residual = self.post_attention_layernorm.forward_residual(x, residual)
        x = self.mlp(x)
        return x, residual


class _Inkling2MarkovHead(nn.Module):
    """Recurrent Markov head (``markov_head_type == "rnn_hidden"``) with folded output projection."""

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        h = config.hidden_size
        r = self.rank = config.markov_rank
        v_unpadded = config.unpadded_vocab_size

        self.dflare_norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.markov_w1 = nn.Embedding(config.vocab_size, r)
        # Input columns: [state (r), markov_w1(prev) (r), hidden (h), f_rnn (h)]
        self.rnn_proj = nn.Linear(2 * r + 2 * h, 3 * r, bias=True)
        self.hidden_out = nn.Linear(r, h, bias=True)

        # Derived fp32 RNN projections (hoisted & pre-transposed at finalize())
        self.register_buffer("rnn_bias", torch.full((3 * r,), math.nan, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "rnn_w_step_t", torch.full((2 * r, 3 * r), math.nan, dtype=torch.float32), persistent=False,
        )
        self.register_buffer(
            "rnn_w_ctx_t", torch.full((2 * h, 3 * r), math.nan, dtype=torch.float32), persistent=False,
        )
        # Folded lm_head @ hidden_out (computed in fp64 at finalize(), stored in model dtype)
        self.register_buffer("fold_weight", torch.full((v_unpadded, r), math.nan), persistent=False)
        self.register_buffer("fold_bias", torch.full((v_unpadded,), math.nan), persistent=False)

    def quantized_tensors(self) -> dict[str, torch.dtype]:
        """Keep derived fp32 RNN buffers in fp32 across `apply_precision` / `apply_loaded_precision`."""
        return {
            "rnn_bias": torch.float32,
            "rnn_w_step_t": torch.float32,
            "rnn_w_ctx_t": torch.float32,
        }

    def reset_buffers(self) -> None:
        for buf in (self.rnn_bias, self.rnn_w_step_t, self.rnn_w_ctx_t, self.fold_weight, self.fold_bias):
            buf.fill_(math.nan)

    def finalize(self, lm_head_weight: torch.Tensor) -> None:
        """Populate fp32 RNN projection slices and fold ``hidden_out`` into ``lm_head_weight`` in fp64."""
        r = self.rank
        with torch.no_grad():
            self.rnn_bias.copy_(self.rnn_proj.bias.float())
            self.rnn_w_step_t.copy_(self.rnn_proj.weight[:, : 2 * r].float().T)
            self.rnn_w_ctx_t.copy_(self.rnn_proj.weight[:, 2 * r :].float().T)

            out_w = self.hidden_out.weight.to(torch.float64)
            out_b = self.hidden_out.bias.to(torch.float64)
            vocab = lm_head_weight.shape[0]
            for start in range(0, vocab, _FOLD_VOCAB_CHUNK):
                end = min(start + _FOLD_VOCAB_CHUNK, vocab)
                lm_chunk = lm_head_weight[start:end].to(torch.float64)
                self.fold_weight[start:end].copy_((lm_chunk @ out_w).to(self.fold_weight.dtype))
                self.fold_bias[start:end].copy_((lm_chunk @ out_b).to(self.fold_bias.dtype))

    def forward(
        self,
        anchor: torch.Tensor,
        hidden: torch.Tensor,
        f_rnn: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Draft ``[n, k]`` greedy tokens from ``anchor`` ``[n]``, ``hidden`` ``[n, k, H]``,
        ``f_rnn`` ``[n, H]``, and ``base_logits`` ``[n, k, V]``."""
        n, k, h = hidden.shape
        r = self.rank
        ctx_in = torch.cat(
            [hidden.transpose(0, 1), f_rnn.unsqueeze(0).expand(k, n, h)], dim=-1,
        ).reshape(k * n, 2 * h)
        ctx_rnn = torch.addmm(self.rnn_bias, ctx_in.float(), self.rnn_w_ctx_t).view(k, n, 3 * r)

        state = hidden.new_zeros((n, r))
        prev = anchor
        drafts: list[torch.Tensor] = []
        for i in range(k):
            step_in = torch.cat([state, self.markov_w1(prev)], dim=-1)
            raw = torch.addmm(ctx_rnn[i], step_in.float(), self.rnn_w_step_t)
            state, latent = markov_gate(raw, state)
            bias = torch.addmm(self.fold_bias, latent, self.fold_weight.T)
            # softcap * tanh(x / softcap) is monotonic in exact arithmetic; skipping it avoids 7x vocab-wide
            # tanh launches and at most breaks BF16 rounding ties in favor of the higher uncapped logit
            prev = (base_logits[:, i] + bias).argmax(dim=-1)
            drafts.append(prev)
        return torch.stack(drafts, dim=1)


# ---------------------------------------------------------------------------
# Main drafter module
# ---------------------------------------------------------------------------


class Inkling2DSparkDrafter(nn.Module):
    """Inkling 2 DSpark drafter implementing the `DeclaredTokenDecoder` drafter protocol:
    ``propose``, ``prompted``, and ``verified`` over ``DRAFT_KV`` and ``DRAFT_RNN``.

    Parameter names match ``mtp.safetensors`` directly (with stacked ``qkv_proj``, ``kv_proj_ctx``,
    and ``gate_up_proj``). The target model is borrowed via ``attach_target()`` without registering
    its parameters as child submodules so ``state_dict()`` and precision passes stay clean.
    """

    def __init__(
        self,
        config: Inkling2DSparkConfig,
        k: int,
        *,
        array: str = DRAFT_KV,
        rnn: str = DRAFT_RNN,
    ):
        super().__init__()
        if not 1 <= k <= config.max_draft_tokens:
            raise ValueError(
                f"num_draft_tokens {k}: Inkling 2 DSpark drafts 1 to block_size - 1 ({config.max_draft_tokens})"
            )
        self.config = config
        self.k = k
        self.taps = config.target_layer_ids
        self.carries = (rnn,)
        self._array = array
        self._rnn = rnn

        # Non-submodule reference to target (`Inkling2ForCausalLM`), set by `attach_target`
        object.__setattr__(self, "_target", None)

        self.draft_kv: Any = None
        self.draft_rnn: Any = None
        self._last_token_kv: Any = None
        self._rnn_dtype: torch.dtype | None = None
        self._fuse_qk_rope = False
        self._rope_theta = config.rope_theta

        num_taps = len(config.target_layer_ids)
        self.fuse_weight = nn.Parameter(torch.zeros(config.num_hidden_layers + 1, num_taps))
        self.mask_embed = nn.Parameter(torch.zeros(config.hidden_size))
        self.layers = nn.ModuleList([_DraftLayer(config, layer=i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = _Inkling2MarkovHead(config)

        # Precomputed softmax(fuse_weight.float(), dim=-1), populated by `finalize()`
        self.register_buffer(
            "fuse_alpha",
            torch.full((config.num_hidden_layers + 1, num_taps), math.nan, dtype=torch.float32),
            persistent=False,
        )

    @property
    def target(self) -> nn.Module | None:
        return self._target

    def quantized_tensors(self) -> dict[str, torch.dtype]:
        """Keep derived fp32 ``fuse_alpha`` in fp32 across `apply_precision` / `apply_loaded_precision`."""
        return {"fuse_alpha": torch.float32}

    def reset_buffers(self) -> None:
        """Fill derived non-persistent buffers with NaN until `finalize()` populates them."""
        self.fuse_alpha.fill_(math.nan)
        self.markov_head.reset_buffers()

    def attach_target(self, target: nn.Module) -> None:
        """Borrow ``target`` (`Inkling2ForCausalLM`) for ``embed()`` and ``lm_head.weight`` without
        registering it as a child submodule."""
        if not hasattr(target, "embed") or not hasattr(target, "lm_head"):
            raise ValueError("Inkling2DSparkDrafter target must expose embed() and lm_head")
        want_shape = (self.config.unpadded_vocab_size, self.config.hidden_size)
        got_shape = tuple(target.lm_head.weight.shape)
        if got_shape != want_shape:
            raise ValueError(
                f"target.lm_head.weight shape {got_shape} does not match drafter expected {want_shape}"
            )
        object.__setattr__(self, "_target", target)

    def finalize(self, target: nn.Module | None = None) -> None:
        """Precompute fp32 ``fuse_alpha`` and Markov RNN projections, and fold ``hidden_out`` into
        ``target.lm_head.weight`` in fp64."""
        if target is not None:
            self.attach_target(target)
        if self._target is None:
            raise RuntimeError("Inkling2DSparkDrafter.finalize() requires a target via attach_target() or target=")
        with torch.no_grad():
            self.fuse_alpha.copy_(F.softmax(self.fuse_weight.float(), dim=-1))
        self.markov_head.finalize(self._target.lm_head.weight)

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        """Bind ``DRAFT_KV`` and ``DRAFT_RNN`` handles (and target ``KV_CACHE`` for prefill ``at_last_token``)."""
        self.draft_kv = handles.get(self._array)
        self.draft_rnn = handles.get(self._rnn)
        # Target's KV array always plans reads on prefill walks (draft_kv's reads are decode-only)
        self._last_token_kv = handles.get(KV_CACHE, self.draft_kv)
        self._rnn_dtype = (
            self.draft_rnn.block("f_rnn", _RNN_LAYER).dtype
            if self.draft_rnn is not None and hasattr(self.draft_rnn, "block")
            else None
        )
        declared = None if self.draft_kv is None else getattr(getattr(self.draft_kv, "array", None), "positions", None)
        theta = None if declared is None else _plain_theta(declared.rope, self.config.head_dim)
        self._fuse_qk_rope = theta is not None
        self._rope_theta = self.config.rope_theta if theta is None else theta

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Strict load of ``mtp.safetensors`` ``(name, tensor)`` pairs."""
        return load_weights_into(
            self,
            weights,
            stacked_params=_STACKED_PARAMS,
            skip_predicate=lambda key: "rotary_emb" in key,
            strict=True,
        )

    def _as_3d_taps(self, taps: torch.Tensor) -> torch.Tensor:
        num_taps = len(self.taps)
        hidden = self.config.hidden_size
        if taps.ndim == 3:
            if taps.shape[1] != num_taps or taps.shape[2] != hidden:
                raise ValueError(
                    f"expected taps shape (tokens, {num_taps}, {hidden}), got {tuple(taps.shape)}"
                )
            return taps
        if taps.ndim == 2 and taps.shape[1] == num_taps * hidden:
            return taps.view(taps.shape[0], num_taps, hidden)
        raise ValueError(
            f"expected taps of shape (tokens, {num_taps}, {hidden}) or (tokens, {num_taps * hidden}), "
            f"got {tuple(taps.shape)}"
        )

    def _keep_context(self, taps_3d: torch.Tensor) -> None:
        eps = self.config.rms_norm_eps
        for i, layer in enumerate(self.layers):
            ctx = mix_rmsnorm(taps_3d, self.fuse_alpha[i], layer.dflare_norm.weight, eps)
            layer.self_attn.add_context(ctx, self.draft_kv, self._fuse_qk_rope, self._rope_theta)

    def _write_rnn(self, taps_row: torch.Tensor) -> None:
        f_rnn = mix_rmsnorm(
            taps_row,
            self.fuse_alpha[self.config.num_hidden_layers],
            self.markov_head.dflare_norm.weight,
            self.config.rms_norm_eps,
        )
        if self._rnn_dtype is not None and f_rnn.dtype != self._rnn_dtype:
            f_rnn = f_rnn.to(self._rnn_dtype)
        self.draft_rnn.write(_RNN_LAYER, f_rnn=f_rnn)

    def propose(self, anchor: torch.Tensor) -> torch.Tensor:
        """Draft ``[n, k]`` tokens from each row's ``anchor`` ``[n]``."""
        if self._target is None:
            raise RuntimeError("Inkling2DSparkDrafter.propose() called before attach_target() / finalize()")
        anchor_ids = anchor.reshape(-1).long()
        n = anchor_ids.shape[0]
        k = self.k
        block_size = k + 1
        h = self.config.hidden_size

        anchor_emb = self._target.embed(anchor_ids)
        mask_emb = self.mask_embed.to(anchor_emb.dtype).view(1, 1, h).expand(n, k, h)
        x = torch.cat([anchor_emb.unsqueeze(1), mask_emb], dim=1).reshape(n * block_size, h)

        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer(x, residual, self.draft_kv, self._fuse_qk_rope, self._rope_theta)

        hidden, _ = self.norm.forward_residual(x, residual)
        hidden = hidden.view(n, block_size, h)[:, 1:]
        base_logits = F.linear(hidden.reshape(n * k, h), self._target.lm_head.weight).view(n, k, -1)
        f_rnn = self.draft_rnn.read(_RNN_LAYER).fields["f_rnn"]
        return self.markov_head(anchor_ids, hidden, f_rnn, base_logits)

    def prompted(self, taps: torch.Tensor, input_ids: torch.Tensor, sampled: torch.Tensor) -> None:
        """Keep the prompt's context K/V and write each row's last-token ``f_rnn`` to ``DRAFT_RNN``."""
        del input_ids, sampled
        taps_3d = self._as_3d_taps(taps)
        self._keep_context(taps_3d)
        self._write_rnn(at_last_token(self._last_token_kv, taps_3d))

    def verified(self, taps: torch.Tensor, tokens: torch.Tensor, accepted: torch.Tensor) -> None:
        """Keep the verify block's context K/V and write each row's last kept position's ``f_rnn``."""
        del tokens
        taps_3d = self._as_3d_taps(taps)
        self._keep_context(taps_3d)
        n = accepted.shape[0]
        block = self.k + 1
        idx = torch.arange(n, device=accepted.device) * block + accepted.long()
        self._write_rnn(taps_3d.index_select(0, idx))
