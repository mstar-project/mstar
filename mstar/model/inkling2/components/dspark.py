"""Inkling 2's DSpark drafter (DFlare tap mixing + 3-layer draft transformer + recurrent Markov head).

The checkpoint's ``mtp_config`` and ``mtp.safetensors`` specify a 3-layer block drafter with its own
KV array (``DRAFT_KV``: sliding-window layers 0 and 2, full-attention layer 1, plain rotate-half RoPE
with ``rope_theta = 1e6``) and a per-request ``Value`` (``DRAFT_RNN``) carrying the last kept
position's mixed tap vector ``f_rnn`` for the recurrent Markov head.

A verify step of ``k = block_size - 1`` drafts (7 for Inkling-2-Mini; the block's mask positions see each other
both ways, so a shorter block would change every proposal from what the drafter was trained on):

    propose   runs ``[embed(anchor), mask_embed x k]`` through the 3 draft layers with scratch K/V
              (``keep=False``) and ``DraftBlock`` reads; positions ``1..k`` (``sample_from_anchor=False``)
              project through the target's ``lm_head`` for base logits, and the recurrent Markov head
              steps left to right with ``f_rnn`` and pre-folded ``lm_head @ hidden_out``: each step's
              logits, ``softcap(bf16(base + bias))`` rounded to BF16 (the target softcaps in fp32), are
              sampled at the request's temperature with the step's `DraftArgs`, and the sampled token
              feeds the next step; the drafts ``[n, k]`` go to `verify` with the logits they were drawn from
    target    runs ``[anchor, d1 .. dk]`` through Inkling 2 and returns taps at ``target_layer_ids``
    verified  mixes the block's taps per draft layer (DFlare ``mix_rmsnorm``), projects ``kv_proj_ctx``
              + ``k_norm_ctx`` + RoPE into ``DRAFT_KV`` (kept over the scratch slots; settled by
              ``accepted + 1``), and writes each row's last kept position's mixed tap to ``DRAFT_RNN``

A prompt step keeps the prompt's context K/V in ``DRAFT_KV`` and writes each prompt row's last-token
``f_rnn`` to ``DRAFT_RNN`` (``prompted``).

Numerics are vLLM's, through its kernels (`mstar.model.inkling2.ops.dspark`): the tap mix weights are stored in the
model dtype and the mix and its RMSNorm run in fp32; the draft queries and keys are normed per head, rounded to
BF16, and rotated in fp32 against vLLM's fp32 RoPE table; the MLP's SiLU takes precise exp and division;
``rnn_proj`` accumulates in fp32, the Markov gate rounds each intermediate in BF16, ``hidden_out`` is folded into
``target.lm_head.weight`` in fp64 at ``finalize()`` before casting back to the model dtype, and the draft logits are
BF16 (base logits, their sum with the bias, the softcap).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import add_read, at_last_token, positions
from mstar.model.components.linear import FusedColumnLinear
from mstar.model.components.norm import RMSNorm
from mstar.model.inkling2.config import KV_CACHE, Inkling2Config
from mstar.model.inkling2.ops.dspark import (
    add_softcap_,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    rope_cos_sin,
    rope_inv_freq,
    silu_and_mul,
)
from mstar.model.inkling2.ops.linear import linear
from mstar.model.loader.base import StackedParamRule, load_weights_into

__all__ = [
    "DRAFT_ATTN_FULL",
    "DRAFT_ATTN_SWA",
    "DRAFT_KV",
    "DRAFT_RNN",
    "Draw",
    "Inkling2DSpark",
    "Inkling2DSparkConfig",
    "Inkling2DSparkDrafter",
    "argmax_draw",
]

# State contract names for Inkling 2's drafter
DRAFT_KV = "draft_kv"
DRAFT_ATTN_FULL = "draft_attn_full"
DRAFT_ATTN_SWA = "draft_attn_swa"
DRAFT_RNN = "draft_rnn"

# The one layer of the DRAFT_RNN Value
_RNN_LAYER = 0

# draw(logits [n, V], position) -> tokens [n]: how the Markov head picks each draft
Draw = Callable[[torch.Tensor, int], torch.Tensor]


# an op of its own: Dynamo doesn't trace addmm's out_dtype, and the node's forward compiles whole
@torch.library.custom_op("mstar::inkling2_mm_fp32", mutates_args=())
def _mm_fp32(addend: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``addend + x @ weight.T`` in fp32: the products of the model-dtype operands accumulate in fp32 and the result
    isn't rounded back. On CUDA the GEMM reads the operands as stored; elsewhere (the CPU tests) they widen first,
    which forms the same exact products."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        return torch.addmm(addend, x, weight.T, out_dtype=torch.float32)
    return torch.addmm(addend, x.float(), weight.float().T)


@_mm_fp32.register_fake
def _mm_fp32_fake(addend: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    del addend
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


def argmax_draw(logits: torch.Tensor, position: int) -> torch.Tensor:
    """The greedy `Draw`: each row's argmax (the lowest index among equal maxima)."""
    del position
    return logits.argmax(dim=-1)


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
        if any(type(t) is not int or t < 0 for t in self.target_layer_ids):
            raise ValueError(f"Inkling 2 DSpark target_layer_ids must be layer visits, ints >= 0; got "
                             f"{list(self.target_layer_ids)}")
        if self.unpadded_vocab_size > self.vocab_size or self.unpadded_vocab_size < 1:
            raise ValueError(
                f"unpadded_vocab_size {self.unpadded_vocab_size} must be in [1, vocab_size={self.vocab_size}]"
            )
        invalid_local = {i for i in self.sliding_layers if not 0 <= i < self.num_hidden_layers}
        if invalid_local:
            raise ValueError(
                f"local_layer_ids {sorted(invalid_local)} outside 0..{self.num_hidden_layers - 1}"
            )

    def check_taps(self, num_visits: int) -> None:
        """Refuse taps the target can't hand over: each a visit ``0 .. num_visits - 1`` (the stream entering it) or
        ``num_visits`` (the final-norm output)."""
        outside = [t for t in self.target_layer_ids if t > num_visits]
        if outside:
            raise ValueError(f"DSpark target_layer_ids {list(self.target_layer_ids)}: {outside} past Inkling 2's "
                             f"visits 0 to {num_visits} ({num_visits} is the final-norm output)")

    @property
    def draft_tokens(self) -> int:
        """The tokens a step drafts: the block's mask positions, all of them. They attend to each other both ways
        (`DraftBlock`), so a block of fewer would change even the first proposal from what the drafter was trained
        on."""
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
    def from_hf(cls, mtp: Mapping[str, Any], target: Inkling2Config) -> Inkling2DSparkConfig:
        """The drafter's settings from the checkpoint's ``mtp_config``; the vocabulary and the final softcap are the
        ``target``'s, whose embedding and unembedding the drafter shares."""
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
            vocab_size=target.vocab_size,
            unpadded_vocab_size=target.unpadded_vocab_size,
            block_size=block_size,
            markov_rank=markov_rank,
            target_layer_ids=target_layer_ids,
            sliding_layers=frozenset(int(i) for i in mtp.get("local_layer_ids", ())),
            sliding_window=int(mtp.get("sliding_window_size", 1024)),
            rms_norm_eps=float(mtp.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_cfg.get("rope_theta", mtp.get("rope_theta", 1_000_000.0))),
            max_position_embeddings=int(mtp.get("max_position_embeddings", 1_048_576)),
            markov_head_type=str(mtp.get("markov_head_type", "rnn_hidden")),
            final_logit_softcap=target.final_logit_softcap,
        )


@dataclass(frozen=True)
class Inkling2DSpark:
    """Spec helper mirroring `DSpark`: builds the drafter module in the node's precision, and loads
    ``mtp.safetensors`` from the Inkling 2 checkpoint directory. It drafts ``k``, the checkpoint's ``block_size - 1``
    tokens, a step (`Inkling2DSparkConfig.draft_tokens`)."""

    config: Inkling2DSparkConfig
    checkpoint_dir: str | Path
    weights_file: str = "mtp.safetensors"

    @property
    def k(self) -> int:
        return self.config.draft_tokens

    def build(
        self, *, device: torch.device | str, precision: NodePrecision = NodePrecision(torch.bfloat16),
    ) -> Inkling2DSparkDrafter:
        """Build and materialize `Inkling2DSparkDrafter` on ``device`` in ``precision``, weights unset."""
        with torch.device("meta"):
            module = Inkling2DSparkDrafter(self.config)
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

# A step's rows of vLLM's RoPE table, one a token, and the row of each token (`Inkling2DSparkDrafter._rope`)
_Rope = tuple[torch.Tensor, torch.Tensor]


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
        self.eps = config.rms_norm_eps

        self.qkv_proj = FusedColumnLinear(config.hidden_size, {"q": self.q_dim, "k": self.kv_dim, "v": self.kv_dim})
        self.kv_proj_ctx = FusedColumnLinear(config.hidden_size, {"k": self.kv_dim, "v": self.kv_dim})
        self.o_proj = nn.Linear(self.q_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_ctx = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, draft_kv: Any, rope: _Rope) -> torch.Tensor:
        """The block's queries and keys normed and rotated in place in the fused projection, as vLLM's draft
        attention does, its K/V added as scratch (``keep=False``) and read. Its GEMMs, as the drafter's others, go
        through vLLM's `linear`, as vLLM's drafter sends them."""
        tokens = hidden_states.shape[0]
        qkv = linear(hidden_states, self.qkv_proj.weight)
        cos_sin, rows = rope
        qk_norm_rope_(qkv, rows, self.q_norm.weight, self.k_norm.weight, cos_sin, self.num_heads, self.num_kv_heads,
                      self.eps)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        attn_out = add_read(
            draft_kv,
            self.layer,
            q.view(tokens, self.num_heads, self.head_dim),
            k=k.view(tokens, self.num_kv_heads, self.head_dim),
            v=v.view(tokens, self.num_kv_heads, self.head_dim),
            keep=False,
        )
        return linear(attn_out.reshape(tokens, self.q_dim), self.o_proj.weight)

    def add_context(self, ctx: torch.Tensor, draft_kv: Any, rope: _Rope) -> None:
        """Project mixed target taps into context K/V, apply ``k_norm_ctx`` + RoPE, and keep in ``draft_kv``."""
        tokens = ctx.shape[0]
        k, v = linear(ctx, self.kv_proj_ctx.weight).split((self.kv_dim, self.kv_dim), dim=-1)
        k = self.k_norm_ctx(k.reshape(-1, self.head_dim)).view(tokens, self.num_kv_heads, self.head_dim)
        cos_sin, rows = rope
        rope_(k, rows, cos_sin)
        draft_kv.add(self.layer, k=k, v=v.view(tokens, self.num_kv_heads, self.head_dim))


class _DraftMLP(nn.Module):
    """SwiGLU MLP with fused ``gate_up_proj``."""

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        self.gate_up_proj = FusedColumnLinear(
            config.hidden_size, {"gate": config.intermediate_size, "up": config.intermediate_size},
        )
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(silu_and_mul(linear(x, self.gate_up_proj.weight)), self.down_proj.weight)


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
        self, x: torch.Tensor, residual: torch.Tensor | None, draft_kv: Any, rope: _Rope,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward_residual(x, residual)
        x = self.self_attn(x, draft_kv, rope)
        x, residual = self.post_attention_layernorm.forward_residual(x, residual)
        x = self.mlp(x)
        return x, residual


class _Inkling2MarkovHead(nn.Module):
    """Recurrent Markov head (``markov_head_type == "rnn_hidden"``) with folded output projection."""

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        h = config.hidden_size
        r = self.rank = config.markov_rank
        self.vocab = config.unpadded_vocab_size

        self.dflare_norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.markov_w1 = nn.Embedding(config.vocab_size, r)
        # Input columns: [state (r), markov_w1(prev) (r), hidden (h), f_rnn (h)]
        self.rnn_proj = nn.Linear(2 * r + 2 * h, 3 * r, bias=True)
        self.hidden_out = nn.Linear(r, h, bias=True)

        # The RNN projection's bias in fp32, the GEMMs' fp32 addend (set at finalize()); its weight stays in the
        # model dtype, its two column blocks multiplied with fp32 output (`_mm_fp32`)
        self.register_buffer("rnn_bias", torch.full((3 * r,), math.nan, dtype=torch.float32), persistent=False)
        # Folded lm_head @ hidden_out (computed in fp64 at finalize(), stored in model dtype), over the target's padded
        # unembedding: the step's bias GEMV then writes 16-byte aligned rows, 14 vs 66 us at one row and 58 vs 266
        # at 512 on a B300 (over the unpadded rows cuBLAS takes a slow kernel); `forward` reads the unpadded columns
        self.register_buffer("fold_weight", torch.full((config.vocab_size, r), math.nan), persistent=False)
        self.register_buffer("fold_bias", torch.full((config.vocab_size,), math.nan), persistent=False)

    def quantized_tensors(self) -> dict[str, torch.dtype]:
        """Keep the fp32 RNN bias in fp32 across `apply_precision` / `apply_loaded_precision`."""
        return {"rnn_bias": torch.float32}

    def reset_buffers(self) -> None:
        for buf in (self.rnn_bias, self.fold_weight, self.fold_bias):
            buf.fill_(math.nan)

    def finalize(self, lm_head_weight: torch.Tensor) -> None:
        """Set the fp32 RNN bias and fold ``hidden_out`` into ``lm_head_weight`` (the target's padded unembedding,
        every row) in fp64."""
        if lm_head_weight.shape[0] != self.fold_weight.shape[0]:
            raise ValueError(f"lm_head_weight has {lm_head_weight.shape[0]} rows, and the fold holds the padded "
                             f"vocab's {self.fold_weight.shape[0]}")
        with torch.no_grad():
            self.rnn_bias.copy_(self.rnn_proj.bias.float())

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
        softcap: float | None,
        draw: Draw,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft ``[n, k]`` tokens from ``anchor`` ``[n]``, ``hidden`` ``[n, k, H]``, ``f_rnn`` ``[n, H]``, and
        ``base_logits`` ``[n, k, V]``, left to right: step ``i``'s logits, the BF16 sum of its base logits and Markov
        bias softcapped in BF16, go to ``draw(logits, i)``, and the token it draws feeds step ``i + 1``. Returns the
        drafts and the logits ``[n, k, V]`` they were drawn from, written over ``base_logits``, whose step ``i`` no
        later step reads."""
        n, k, h = hidden.shape
        r = self.rank
        ctx_in = torch.cat(
            [hidden.transpose(0, 1), f_rnn.unsqueeze(0).expand(k, n, h)], dim=-1,
        ).reshape(k * n, 2 * h)
        weight = self.rnn_proj.weight
        ctx_rnn = _mm_fp32(self.rnn_bias, ctx_in, weight[:, 2 * r :]).view(k, n, 3 * r)

        state = hidden.new_zeros((n, r))
        prev = anchor
        drafts: list[torch.Tensor] = []
        for i in range(k):
            step_in = torch.cat([state, self.markov_w1(prev)], dim=-1)
            raw = _mm_fp32(ctx_rnn[i], step_in, weight[:, : 2 * r])
            state, latent = markov_gate(raw, state)
            bias = torch.addmm(self.fold_bias, latent, self.fold_weight.T)[:, : self.vocab]
            logits = base_logits[:, i]
            if softcap is None:
                logits.add_(bias)
            else:
                add_softcap_(logits, bias, softcap)
            prev = draw(logits, i)
            drafts.append(prev)
        return torch.stack(drafts, dim=1), base_logits


# ---------------------------------------------------------------------------
# Main drafter module
# ---------------------------------------------------------------------------


class Inkling2DSparkDrafter(nn.Module):
    """Inkling 2 DSpark drafter implementing the `SampledTokenDecoder` drafter protocol:
    ``propose``, ``prompted``, and ``verified`` over ``DRAFT_KV`` and ``DRAFT_RNN``.

    Parameter names match ``mtp.safetensors`` directly (with stacked ``qkv_proj``, ``kv_proj_ctx``,
    and ``gate_up_proj``). The target model is borrowed via ``attach_target()`` without registering
    its parameters as child submodules so ``state_dict()`` and precision passes stay clean.
    """

    def __init__(self, config: Inkling2DSparkConfig):
        super().__init__()
        self.config = config
        self.k = config.draft_tokens
        self.taps = config.target_layer_ids
        self.carries = (DRAFT_RNN,)

        # Non-submodule reference to target (`Inkling2ForCausalLM`), set by `attach_target`
        object.__setattr__(self, "_target", None)

        self.draft_kv: Any = None
        self.draft_rnn: Any = None
        self._last_token_kv: Any = None
        self._rnn_dtype: torch.dtype | None = None

        num_taps = len(config.target_layer_ids)
        self.fuse_weight = nn.Parameter(torch.zeros(config.num_hidden_layers + 1, num_taps))
        self.mask_embed = nn.Parameter(torch.zeros(config.hidden_size))
        self.layers = nn.ModuleList([_DraftLayer(config, layer=i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = _Inkling2MarkovHead(config)

        # softmax(fuse_weight.float(), dim=-1) in the model dtype, as vLLM stores it, set by `finalize()`
        self.register_buffer("fuse_alpha", torch.full_like(self.fuse_weight, math.nan), persistent=False)
        # vLLM's fp32 RoPE frequencies, set by `finalize()`
        self.register_buffer(
            "rope_inv_freq", torch.full((config.head_dim // 2,), math.nan, dtype=torch.float32), persistent=False,
        )

    @property
    def target(self) -> nn.Module | None:
        return self._target

    def quantized_tensors(self) -> dict[str, torch.dtype]:
        """Keep the RoPE frequencies in fp32 across `apply_precision` / `apply_loaded_precision`."""
        return {"rope_inv_freq": torch.float32}

    def reset_buffers(self) -> None:
        """Fill derived non-persistent buffers with NaN until `finalize()` populates them."""
        self.fuse_alpha.fill_(math.nan)
        self.rope_inv_freq.fill_(math.nan)
        self.markov_head.reset_buffers()

    def attach_target(self, target: nn.Module) -> None:
        """Borrow ``target`` (`Inkling2ForCausalLM`) for ``embed()`` and ``lm_head.weight`` (the unembedding padded to
        ``vocab_size`` rows) without registering it as a child submodule."""
        if not hasattr(target, "embed") or not hasattr(target, "lm_head"):
            raise ValueError("Inkling2DSparkDrafter target must expose embed() and lm_head")
        want_shape = (self.config.vocab_size, self.config.hidden_size)
        got_shape = tuple(target.lm_head.weight.shape)
        if got_shape != want_shape:
            raise ValueError(
                f"target.lm_head.weight shape {got_shape} does not match drafter expected {want_shape}"
            )
        object.__setattr__(self, "_target", target)

    def finalize(self, target: nn.Module | None = None) -> None:
        """Set ``fuse_alpha``, the RoPE frequencies and the Markov RNN bias, and fold ``hidden_out`` into
        ``target.lm_head.weight`` in fp64."""
        if target is not None:
            self.attach_target(target)
        if self._target is None:
            raise RuntimeError("Inkling2DSparkDrafter.finalize() requires a target via attach_target() or target=")
        with torch.no_grad():
            self.fuse_alpha.copy_(F.softmax(self.fuse_weight.float(), dim=-1))
            # a new tensor, in fp32 even on a module cast whole (`.to(dtype)`)
            self.rope_inv_freq = rope_inv_freq(self.config.rope_theta, self.config.head_dim, self.fuse_weight.device)
        self.markov_head.finalize(self._target.lm_head.weight)

    def bind_state(self, handles: Mapping[str, Any]) -> None:
        """Bind ``DRAFT_KV`` and ``DRAFT_RNN`` handles (and target ``KV_CACHE`` for prefill ``at_last_token``)."""
        self.draft_kv = handles.get(DRAFT_KV)
        self.draft_rnn = handles.get(DRAFT_RNN)
        # Target's KV array always plans reads on prefill walks (draft_kv's reads are decode-only)
        self._last_token_kv = handles.get(KV_CACHE, self.draft_kv)
        self._rnn_dtype = None if self.draft_rnn is None else self.draft_rnn.block("f_rnn", _RNN_LAYER).dtype

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Strict load of ``mtp.safetensors`` ``(name, tensor)`` pairs."""
        return load_weights_into(
            self,
            weights,
            stacked_params=_STACKED_PARAMS,
            skip_predicate=lambda key: "rotary_emb" in key,
            strict=True,
        )

    def _rope(self, tokens: int) -> _Rope:
        """The rows of vLLM's RoPE table at the step's positions, one a token, without the table, and each token's
        row."""
        pos = positions(self.draft_kv)[:tokens]
        return rope_cos_sin(pos, self.rope_inv_freq), torch.arange(tokens, device=pos.device)

    def _keep_context(self, taps: torch.Tensor) -> None:
        eps = self.config.rms_norm_eps
        rope = self._rope(taps.shape[0])
        for i, layer in enumerate(self.layers):
            ctx = mix_rmsnorm(taps, self.fuse_alpha[i], layer.dflare_norm.weight, eps)
            layer.self_attn.add_context(ctx, self.draft_kv, rope)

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

    def propose(
        self, anchor: torch.Tensor, draw: Draw | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft ``[n, k]`` tokens from each row's ``anchor`` ``[n]``, each drawn by ``draw(logits [n, V], position)``
        from the Markov head's softcapped logits (the step's `DraftArgs.draw`; the argmax where None). Returns the
        drafts and the logits ``[n, k, V]`` they were drawn from, for `verify`."""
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

        rope = self._rope(n * block_size)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer(x, residual, self.draft_kv, rope)

        hidden, _ = self.norm.forward_residual(x, residual)
        hidden = hidden.view(n, block_size, h)[:, 1:]
        # bf16 on purpose, as the reference drafter's base head; only the target's logits are fp32 (`logits`). Over
        # the target's padded unembedding, whose aligned rows take the GEMMs' fast kernels (`Inkling2ForCausalLM`)
        base_logits = linear(hidden.reshape(n * k, h), self._target.lm_head.weight).view(n, k, -1)
        base_logits = base_logits[..., : self.config.unpadded_vocab_size]
        f_rnn = self.draft_rnn.read(_RNN_LAYER).fields["f_rnn"]
        return self.markov_head(
            anchor_ids, hidden, f_rnn, base_logits, self.config.final_logit_softcap, draw or argmax_draw,
        )

    def prompted(self, taps: torch.Tensor, input_ids: torch.Tensor, sampled: torch.Tensor) -> None:
        """Keep the prompt's context K/V and write each row's last-token ``f_rnn`` to ``DRAFT_RNN``, from the
        target's ``taps`` ``(tokens, taps, hidden)``."""
        del input_ids, sampled
        self._keep_context(taps)
        self._write_rnn(at_last_token(self._last_token_kv, taps))

    def verified(self, taps: torch.Tensor, tokens: torch.Tensor, accepted: torch.Tensor) -> None:
        """Keep the verify block's context K/V and write each row's last kept position's ``f_rnn``."""
        del tokens
        self._keep_context(taps)
        n = accepted.shape[0]
        block = self.k + 1
        idx = torch.arange(n, device=accepted.device) * block + accepted.long()
        self._write_rnn(taps.index_select(0, idx))
