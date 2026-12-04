"""Gemma 4's text config and rotary frequencies, shared by the served model
(``mstar.model.gemma4``) and LTX-2.5's prompt encoder
(``components.diffusion.gemma4``).

From ``transformers``' ``configuration_gemma4.py`` and ``modeling_gemma4.py``:
sliding layers rotate their whole ``head_dim`` at ``rope_theta`` 10k; global
layers use "proportional" RoPE, whose first ``partial_rotary_factor`` of the
``global_head_dim // 2`` angles rotate at ``theta^(-2i / global_head_dim)`` and
the rest not at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

SLIDING = "sliding_attention"
FULL = "full_attention"


def gemma4_layer_types(num_layers: int = 48, every: int = 6) -> tuple[str, ...]:
    """Gemma 4's pattern: every ``every``-th layer global, the rest sliding."""
    return tuple(FULL if (i + 1) % every == 0 else SLIDING for i in range(num_layers))


def inv_freq_default(head_dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))


def inv_freq_proportional(head_dim: int, theta: float, partial: float, device=None) -> torch.Tensor:
    """``_compute_proportional_rope_parameters``: the first ``partial`` of the angles
    rotate at ``theta^(-2i / head_dim)``; the rest have frequency 0. fp32."""
    angles = int(partial * head_dim // 2)
    exponents = torch.arange(0, 2 * angles, 2, dtype=torch.int64, device=device).float() / head_dim
    rotated = 1.0 / (theta ** exponents)
    return torch.cat([rotated, torch.zeros(head_dim // 2 - angles, dtype=torch.float32, device=device)])


@dataclass(frozen=True)
class Gemma4TextConfig:
    """A checkpoint's ``text_config`` (``config.json``'s, or a text-only one's
    top level). The defaults are the Gemma-4 12B tower LTX-2.5 ships."""

    hidden_size: int = 3840
    num_hidden_layers: int = 48
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 256
    global_head_dim: int = 512
    num_global_key_value_heads: int = 1
    intermediate_size: int = 15360
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-6
    layer_types: tuple[str, ...] = field(default_factory=gemma4_layer_types)
    sliding_window: int = 1024
    attention_k_eq_v: bool = True
    rope_parameters: dict = field(default_factory=lambda: {
        SLIDING: {"rope_type": "default", "rope_theta": 10000.0},
        FULL: {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
    })
    pad_token_id: int = 0
    hidden_activation: str = "gelu_pytorch_tanh"
    max_position_embeddings: int = 262144
    final_logit_softcapping: float | None = None
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    # "vision": a sliding layer's queries in an image also see the image's later tokens
    use_bidirectional_attention: str | None = None
    # 26B-A4B: a routed expert block beside the dense MLP
    enable_moe_block: bool = False
    num_experts: int | None = None
    top_k_experts: int | None = None
    moe_intermediate_size: int | None = None
    # E2B / E4B: per-layer embeddings, and later layers reusing earlier layers' K/V
    hidden_size_per_layer_input: int = 0
    vocab_size_per_layer_input: int | None = None
    num_kv_shared_layers: int = 0
    use_double_wide_mlp: bool = False

    @property
    def sliding_rope_theta(self) -> float:
        return self.rope_parameters[SLIDING]["rope_theta"]

    @property
    def global_rope_theta(self) -> float:
        return self.rope_parameters[FULL]["rope_theta"]

    @property
    def global_partial_rotary_factor(self) -> float:
        return self.rope_parameters[FULL].get("partial_rotary_factor", 1.0)

    @property
    def is_sliding(self) -> tuple[bool, ...]:
        return tuple(kind == SLIDING for kind in self.layer_types)

    @property
    def sliding_layers(self) -> frozenset[int]:
        return frozenset(i for i, s in enumerate(self.is_sliding) if s)

    @property
    def global_layers(self) -> frozenset[int]:
        return frozenset(i for i, s in enumerate(self.is_sliding) if not s)

    @classmethod
    def from_dict(cls, cfg: dict) -> Gemma4TextConfig:
        """Read ``cfg``'s ``text_config`` (or ``cfg`` itself), refusing a RoPE or
        layer kind this module can't compute."""
        tc = cfg.get("text_config", cfg)
        rope = tc["rope_parameters"]
        if rope[SLIDING]["rope_type"] != "default" or rope[FULL]["rope_type"] != "proportional":
            raise NotImplementedError(f"Gemma 4 implements default/proportional RoPE; got {rope}")
        kinds = set(tc["layer_types"])
        if not kinds <= {SLIDING, FULL}:
            raise NotImplementedError(f"Gemma 4 layer kinds are {SLIDING} and {FULL}; got {sorted(kinds)}")
        names = cls.__dataclass_fields__
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in tc.items() if k in names}
        # absent, transformers' default; the field's default is LTX-2.5's 12B, for direct construction
        values["attention_k_eq_v"] = tc.get("attention_k_eq_v", False)
        values["global_head_dim"], values["num_global_key_value_heads"] = _global_geometry(tc)
        return cls(**values)


_PER_LAYER_KEYS = frozenset({"head_dim", "num_key_value_heads"})


def _global_geometry(tc: dict) -> tuple[int, int]:
    """The global layers' head dim and KV heads, as ``Gemma4TextConfig`` in transformers resolves
    them. A ``per_layer_config`` key (what transformers writes when it saves a checkpoint) is taken
    as given, an empty or null one included: a layer it doesn't name keeps ``head_dim`` and
    ``num_key_value_heads``. Without the key, ``global_head_dim`` (512 when absent), and
    ``num_global_key_value_heads`` only under ``attention_k_eq_v``."""
    if "per_layer_config" not in tc:
        heads = tc.get("num_global_key_value_heads")
        if heads is None or not tc.get("attention_k_eq_v", False):
            heads = tc["num_key_value_heads"]
        return tc.get("global_head_dim") or 512, heads
    full = [i for i, kind in enumerate(tc["layer_types"]) if kind == FULL]
    per_layer = {int(k): v for k, v in (tc["per_layer_config"] or {}).items()}
    if set(per_layer) - set(full):
        raise NotImplementedError(f"Gemma 4 overrides only global layers' geometry; got {sorted(per_layer)}")
    unknown = set().union(*per_layer.values()) - _PER_LAYER_KEYS if per_layer else set()
    if unknown:
        raise NotImplementedError(f"Gemma 4 overrides a layer's {sorted(_PER_LAYER_KEYS)} only; got {sorted(unknown)}")
    found = {
        (per_layer.get(i, {}).get("head_dim", tc["head_dim"]),
         per_layer.get(i, {}).get("num_key_value_heads", tc["num_key_value_heads"]))
        for i in full
    }
    if len(found) > 1:
        raise NotImplementedError(f"Gemma 4's global layers differ in geometry: {sorted(found)}")
    return found.pop() if found else (tc["head_dim"], tc["num_key_value_heads"])
