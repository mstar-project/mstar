"""Config and constants for ``nvidia/Kumo-Labs-Tabular-Language-Predictor`` in M*."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

# Resource keys declared by TLPModel (deployment YAMLs tune under `resources:`).
KV_CACHE = "kv_cache"
ATTN = "attn"
MAMBA_STATE = "mamba_state"
MAMBA = "mamba"
MAMBA_CONV = "mamba_conv"

# Graph node names.
ENCODER_NODE = "tabular_encoder"
LLM_NODE = "LLM"

# Graph walk names.
PREDICT_ENCODED = "predict_encoded"              # LLM only (single-row pre-encoded verdict_embeds)
PREDICT_ENCODED_TABLE = "predict_encoded_table"  # LLM only (multi-row whole-table pre-encoded verdicts)
PREDICT = "predict"                              # tabular_encoder -> LLM (single-row end-to-end table request)
PREDICT_TABLE = "predict_table"                  # tabular_encoder -> LLM (multi-row whole-table request)
PREFILL_PREFIX = "prefill_prefix"                # LLM prefix warm walk (optional)

# Default HF repo & revision for the released checkpoint.
DEFAULT_REPO_ID = "nvidia/Kumo-Labs-Tabular-Language-Predictor"
DEFAULT_REVISION = "v1"

# Static soft-prompt token counts (fixed vectors in `tabular.safetensors`).
NUM_TABLE_TOKENS = 4
NUM_COLUMN_TOKENS = 4


def _parse_time_step_limit(raw) -> tuple[float, float]:
    if raw is None:
        return (0.0, float("inf"))
    vals = []
    for item in raw:
        if isinstance(item, dict) and "__float__" in item:
            vals.append(float(item["__float__"]))
        else:
            vals.append(float(item))
    return (vals[0], vals[1])


@dataclass
class TLPConfig:
    """Architecture config parsed from TLP's root ``config.json`` and ``lm/config.json``."""

    # --- TLP top-level ---
    num_views: int = 8
    max_classes: int = 8
    encoder_size: str = "large"

    # --- Nemotron-H 4B LM backbone ---
    num_hidden_layers: int = 42
    hidden_size: int = 3136
    intermediate_size: int = 12544
    vocab_size: int = 131072
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    layers_block_type: tuple[str, ...] = ()

    # Attention (NoPE, GQA, no bias)
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int = 128
    attention_bias: bool = False
    max_position_embeddings: int = 262144

    # Mamba-2 mixer
    mamba_num_heads: int = 96
    mamba_head_dim: int = 80
    ssm_state_size: int = 128
    conv_kernel: int = 4
    n_groups: int = 8
    chunk_size: int = 256
    time_step_limit: tuple[float, float] = (0.0, math.inf)
    use_conv_bias: bool = True
    mamba_proj_bias: bool = False
    mamba_ssm_cache_dtype: str = "float32"

    # MLP (squared-ReLU, non-gated)
    mlp_bias: bool = False

    # Special tokens
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0

    @property
    def d_inner(self) -> int:
        return self.mamba_num_heads * self.mamba_head_dim

    @property
    def conv_dim(self) -> int:
        return self.d_inner + 2 * self.n_groups * self.ssm_state_size

    @property
    def layer_types(self) -> tuple[str, ...]:
        """Normalized per-layer kinds: ``'mamba'``, ``'attention'``, or ``'mlp'``."""
        mapping = {
            "linear_attention": "mamba",
            "mamba": "mamba",
            "full_attention": "attention",
            "attention": "attention",
            "mlp": "mlp",
        }
        return tuple(mapping[t] for t in self.layers_block_type)

    @property
    def attention_layers(self) -> frozenset[int]:
        return frozenset(i for i, k in enumerate(self.layer_types) if k == "attention")

    @property
    def mamba_layers(self) -> frozenset[int]:
        return frozenset(i for i, k in enumerate(self.layer_types) if k == "mamba")

    # Virtual token IDs appended past the tokenizer vocab so static soft prompts
    # live directly inside `embed_tokens` and remain 100% discrete for prefix caching.
    @property
    def table_token_ids(self) -> tuple[int, ...]:
        base = self.vocab_size
        return tuple(range(base, base + NUM_TABLE_TOKENS))

    @property
    def column_token_ids(self) -> tuple[int, ...]:
        base = self.vocab_size + NUM_TABLE_TOKENS
        return tuple(range(base, base + NUM_COLUMN_TOKENS))

    @property
    def verdict_pad_id(self) -> int:
        return self.vocab_size + NUM_TABLE_TOKENS + NUM_COLUMN_TOKENS

    @property
    def total_embed_rows(self) -> int:
        # Vocab + 4 table tokens + 4 column tokens (+ 1 dummy row for verdict_pad_id, overwritten in forward).
        return self.vocab_size + NUM_TABLE_TOKENS + NUM_COLUMN_TOKENS + 1

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> TLPConfig:
        root = Path(model_dir)
        top = json.loads((root / "config.json").read_text())
        lm = json.loads((root / "lm" / "config.json").read_text())
        block_types = lm.get("layers_block_type")
        if block_types is None:
            pat = lm["hybrid_override_pattern"]
            pat_map = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}
            block_types = [pat_map[ch] for ch in pat]
        return cls(
            num_views=int(top.get("num_views", 8)),
            max_classes=int(top.get("max_classes", 8)),
            encoder_size=str((top.get("encoder") or {}).get("size", "large")),
            num_hidden_layers=len(block_types),
            hidden_size=int(lm["hidden_size"]),
            intermediate_size=int(lm["intermediate_size"]),
            vocab_size=int(lm["vocab_size"]),
            rms_norm_eps=float(lm.get("rms_norm_eps", lm.get("layer_norm_epsilon", 1e-5))),
            tie_word_embeddings=bool(lm.get("tie_word_embeddings", False)),
            layers_block_type=tuple(block_types),
            num_attention_heads=int(lm["num_attention_heads"]),
            num_key_value_heads=int(lm["num_key_value_heads"]),
            head_dim=int(lm["head_dim"]),
            attention_bias=bool(lm.get("attention_bias", False)),
            max_position_embeddings=int(lm.get("max_position_embeddings", 262144)),
            mamba_num_heads=int(lm["mamba_num_heads"]),
            mamba_head_dim=int(lm["mamba_head_dim"]),
            ssm_state_size=int(lm["ssm_state_size"]),
            conv_kernel=int(lm["conv_kernel"]),
            n_groups=int(lm["n_groups"]),
            chunk_size=int(lm.get("chunk_size", 256)),
            time_step_limit=_parse_time_step_limit(lm.get("time_step_limit")),
            use_conv_bias=bool(lm.get("use_conv_bias", True)),
            mamba_proj_bias=bool(lm.get("mamba_proj_bias", False)),
            mamba_ssm_cache_dtype=str(lm.get("mamba_ssm_cache_dtype", "float32")),
            mlp_bias=bool(lm.get("mlp_bias", False)),
            bos_token_id=int(lm.get("bos_token_id", 1)),
            eos_token_id=int(lm.get("eos_token_id", 2)),
            pad_token_id=int(lm.get("pad_token_id", 0)),
        )
