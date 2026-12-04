"""gpt-oss's config, read off the HF ``config.json``."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

from mstar.engine.state import YaRN
from mstar.model import keys

KV_CACHE = keys.KV_CACHE
SAMPLER = keys.SAMPLER
# one read per window over the one cache: the sliding layers and the full ones plan different kernels
ATTN_SLIDING = "attn_sliding"
ATTN_FULL = "attn_full"

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"

# Would load and compute something else: the layer here is built for these values.
_PINNED = {
    "model_type": "gpt_oss",
    "hidden_act": "silu",
    "attention_bias": True,
    "tie_word_embeddings": False,
}
# transformers' GptOssConfig default; config.json doesn't name it
SWIGLU_ALPHA = 1.702


@dataclass(frozen=True)
class GptOssConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    sliding_window: int
    max_position_embeddings: int
    rope_theta: float
    yarn: YaRN
    rms_norm_eps: float
    num_local_experts: int
    num_experts_per_tok: int
    swiglu_limit: float
    stop_token_ids: tuple[int, ...]
    swiglu_alpha: float = SWIGLU_ALPHA

    @property
    def is_sliding(self) -> tuple[bool, ...]:
        return tuple(kind == SLIDING_ATTENTION for kind in self.layer_types)

    @classmethod
    def from_dict(cls, data: dict, generation: dict | None = None) -> GptOssConfig:
        for name, supported in _PINNED.items():
            if data.get(name, supported) != supported:
                raise ValueError(f"gpt-oss's {name} must be {supported!r}; got {data.get(name)!r}")
        quant = data.get("quantization_config") or {}
        if quant.get("quant_method") != "mxfp4":
            raise ValueError(f"only the MXFP4 gpt-oss checkpoints are served; this one's quantization is {quant!r}")
        if set(data["layer_types"]) - {SLIDING_ATTENTION, FULL_ATTENTION}:
            raise ValueError(f"gpt-oss runs sliding and full attention layers; got {sorted(set(data['layer_types']))}")
        if len(data["layer_types"]) != data["num_hidden_layers"]:
            raise ValueError(f"layer_types names {len(data['layer_types'])} layers, not {data['num_hidden_layers']}")
        rope = data.get("rope_scaling") or data.get("rope_parameters") or {}
        if rope.get("rope_type", rope.get("type")) != "yarn":
            raise ValueError(f"gpt-oss rotates with YaRN; the config's rope is {rope!r}")
        factor = float(rope["factor"])
        original = int(rope["original_max_position_embeddings"])
        # transformers scales by the ratio when the config names the original length, which is `factor` here
        if data["max_position_embeddings"] / original != factor:
            raise ValueError(
                f"YaRN factor {factor} is not max_position_embeddings / original_max_position_embeddings "
                f"({data['max_position_embeddings']} / {original})"
            )
        # the amplitude follows from the keys as transformers reads them: 0.1 * ln(factor) + 1 where, as in
        # gpt-oss's, none of attention_factor, mscale and mscale_all_dim is named
        yarn = YaRN(
            factor=factor, original_max_position_embeddings=original,
            beta_fast=float(rope.get("beta_fast", 32.0)), beta_slow=float(rope.get("beta_slow", 1.0)),
            mscale=rope.get("mscale"), mscale_all_dim=rope.get("mscale_all_dim"),
            attention_factor=rope.get("attention_factor"), truncate=bool(rope.get("truncate", True)),
        )
        eos: list[int] = []
        for source in (data.get("eos_token_id"), (generation or {}).get("eos_token_id")):
            for token in source if isinstance(source, list) else [] if source is None else [source]:
                if token not in eos:
                    eos.append(token)
        derived = {
            "layer_types": tuple(data["layer_types"]),
            "yarn": yarn,
            "stop_token_ids": tuple(eos),
            "head_dim": data.get("head_dim") or data["hidden_size"] // data["num_attention_heads"],
            "num_experts_per_tok": data.get("num_experts_per_tok", data.get("experts_per_token")),
            "swiglu_alpha": data.get("swiglu_alpha", SWIGLU_ALPHA),
        }
        return cls(**{f.name: derived.get(f.name, data.get(f.name)) for f in fields(cls)})

    @classmethod
    def from_hf(cls, path: str | Path) -> GptOssConfig:
        path = Path(path)
        gen = path / "generation_config.json"
        return cls.from_dict(
            json.loads((path / "config.json").read_text()),
            json.loads(gen.read_text()) if gen.exists() else None,
        )
