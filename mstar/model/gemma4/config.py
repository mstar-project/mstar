"""Gemma 4's resource keys and checkpoint configs.

The text tower's config is shared with LTX-2.5's encoder (`components.gemma4`).
The sliding layers (head_dim 256) and the global ones (``global_head_dim`` 512,
fewer KV heads) can't share a pool, so each kind keeps its own array: the
sliding one under the scaffold's ``KV_CACHE`` key, holding the step's positions,
and the global one under ``GLOBAL_KV``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mstar.model.components.gemma4 import Gemma4TextConfig
from mstar.model.keys import KV_CACHE, SAMPLER  # noqa: F401 (re-exported)

GLOBAL_KV = "kv_global"
SLIDING_ATTN = "attn_sliding"
GLOBAL_ATTN = "attn_global"

# What the stack reads that `Gemma4TextConfig` would otherwise fill with LTX-2.5's 12B values,
# where transformers fills its own (a 512 window, per-layer embeddings on, ...): a config.json
# without one is refused rather than run as some other model.
_REQUIRED_TEXT_KEYS = (
    "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "rms_norm_eps", "sliding_window", "layer_types", "rope_parameters",
    "max_position_embeddings", "hidden_size_per_layer_input",
)
_REQUIRED_MOE_KEYS = ("num_experts", "top_k_experts", "moe_intermediate_size")


def _check_text_config(tc: dict) -> None:
    """Refuse a text config this port would read differently from transformers."""
    missing = [k for k in _REQUIRED_TEXT_KEYS if tc.get(k) is None]
    if tc.get("enable_moe_block"):
        missing += [k for k in _REQUIRED_MOE_KEYS if tc.get(k) is None]
    if missing:
        raise NotImplementedError(f"Gemma 4's text config has no {', '.join(missing)}")
    # transformers makes the last layer global whatever the list says
    if tc["layer_types"][-1] != "full_attention":
        raise NotImplementedError(f"Gemma 4's last layer is global; got {tc['layer_types'][-1]!r}")
    # transformers divides the proportional frequencies by a "factor"
    factor = tc["rope_parameters"].get("full_attention", {}).get("factor", 1.0)
    if factor != 1.0:
        raise NotImplementedError(f"this Gemma 4 port runs the global RoPE at factor 1; got {factor}")


@dataclass(frozen=True)
class Gemma4Config:
    """What the served model reads of a checkpoint's ``config.json``."""

    text: Gemma4TextConfig
    vision: Gemma4VisionConfig | None
    # chat turns end on <turn|> (106); the text config names only <eos>
    stop_token_ids: tuple[int, ...]
    image_token_id: int | None
    boi_token_id: int | None
    eoi_token_id: int | None
    vision_soft_tokens_per_image: int | None

    @property
    def hidden_size(self) -> int:
        return self.text.hidden_size

    @property
    def vocab_size(self) -> int:
        return self.text.vocab_size

    @property
    def max_position_embeddings(self) -> int:
        return self.text.max_position_embeddings

    @classmethod
    def from_hf(cls, local_dir: str | Path) -> Gemma4Config:
        raw = json.loads((Path(local_dir) / "config.json").read_text())
        _check_text_config(raw.get("text_config", raw))
        text = Gemma4TextConfig.from_dict(raw)
        refused = [
            f"{flag}={getattr(text, flag)!r}" for flag, ok in (
                ("hidden_size_per_layer_input", 0), ("num_kv_shared_layers", 0), ("use_double_wide_mlp", False),
                # the output projection returns partial sums its post-norm reduces, so takes no bias
                ("attention_bias", False),
            ) if getattr(text, flag) != ok
        ]
        if text.hidden_activation != "gelu_pytorch_tanh":
            refused.append(f"hidden_activation={text.hidden_activation!r}")
        # "all" makes every layer bidirectional; "vision" changes images' masks only, and no image is served
        if text.use_bidirectional_attention not in (None, "vision"):
            refused.append(f"use_bidirectional_attention={text.use_bidirectional_attention!r}")
        # the loader reads the text tower alone, so an untied head would stay unloaded
        if not text.tie_word_embeddings or raw.get("tie_word_embeddings") is False:
            refused.append("tie_word_embeddings=False")
        if refused:
            # the E2B / E4B layout: per-layer embeddings and KV-shared layers
            raise NotImplementedError(f"this Gemma 4 port does not run {', '.join(refused)} yet")
        eos = raw.get("eos_token_id", raw.get("text_config", {}).get("eos_token_id"))
        eos = (eos,) if isinstance(eos, int) else tuple(eos or ())
        vision = raw.get("vision_config")
        return cls(
            text=text,
            vision=None if vision is None else Gemma4VisionConfig.from_dict(vision),
            stop_token_ids=eos,
            image_token_id=raw.get("image_token_id"),
            boi_token_id=raw.get("boi_token_id"),
            eoi_token_id=raw.get("eoi_token_id"),
            vision_soft_tokens_per_image=raw.get("vision_soft_tokens_per_image"),
        )


@dataclass(frozen=True)
class Gemma4VisionConfig:
    """``vision_config``: a ViT over 16 px patches with 2D RoPE, pooled k x k into soft tokens."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 72
    patch_size: int = 16
    pooling_kernel_size: int = 3
    position_embedding_size: int = 10240
    rms_norm_eps: float = 1e-6
    rope_theta: float = 100.0
    standardize: bool = True
    use_clipped_linears: bool = False
    hidden_activation: str = "gelu_pytorch_tanh"
    default_output_length: int = 280

    @classmethod
    def from_dict(cls, cfg: dict) -> Gemma4VisionConfig:
        rope = cfg.get("rope_parameters") or {}
        names = cls.__dataclass_fields__
        values = {k: v for k, v in cfg.items() if k in names}
        if "rope_theta" in rope:
            values["rope_theta"] = rope["rope_theta"]
        return cls(**values)
