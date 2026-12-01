"""Hy4-flash architecture + serving config."""

from dataclasses import dataclass, field, replace

from mstar.utils.fp8_block import Fp8BlockQuantConfig

# The declared state of the one LLM node (`Hy4FlashModel.declare_state`): a latent array per attention kind with its
# read, the compressed indexer's token keys and their top-k read, the Engram history and the sampler. Each latent
# array gets its own positions resource, keyed by the array's name with `_kv` replaced by `_pos` (`sparse_pos`,
# `swa_pos`), since the two kinds rotate with different RoPE tables.
KV_SPARSE, KV_SWA = "sparse_kv", "swa_kv"
# read names share one namespace across a model's arrays
SPARSE_ATTN, SWA_ATTN = "sparse_attn", "swa_attn"
INDEX, TOPK = "index", "index_topk"
ENGRAM_HIST, SAMPLER = "engram_hist", "sampler"
KERNELS = ("auto", "reference")

SPARSE, SWA = "sparse", "swa"
# the checkpoint's names for the two layer kinds
_HF_LAYER_TYPES = {"deepseek_sparse_attention": SPARSE, "indexed_attention": SPARSE,
                   "sliding_attention": SWA}


@dataclass(frozen=True)
class MLAGeometry:
    """What `mstar.model.components.mla.MLAAttention` reads off a config, for one attention kind."""

    hidden_size: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rms_norm_eps: float
    mla_absorb: bool
    hidden_act: str = "silu"
    kernels: str = "auto"
    quantization_config: Fp8BlockQuantConfig | None = None

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    @property
    def padded_head_dim(self) -> int:
        for supported in (64, 128, 256):
            if supported >= self.qk_head_dim:
                return supported
        raise ValueError(f"qk_head_dim={self.qk_head_dim} exceeds FlashInfer's largest head_dim, 256")


@dataclass
class Hy4FlashConfig:
    # --- backbone ---
    vocab_size: int = 120832
    hidden_size: int = 3072
    num_hidden_layers: int = 42
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"

    # --- gated MLA, two layer kinds ---
    # per layer "sparse" (attends what the compressed indexer recalls) or "swa" (a sliding window)
    layer_types: tuple[str, ...] = ()
    num_attention_heads: int = 32           # sparse layers
    swa_num_attention_heads: int = 64
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    sliding_window: int = 512               # keys a window read reaches, the query's own included
    rope_theta: float = 10_000_000.0        # sparse layers and the indexer
    swa_rope_theta: float = 10_000.0
    mla_absorb: bool = True

    # --- compressed indexer (sparse layers) ---
    index_n_heads: int = 16
    index_head_dim: int = 128
    index_topk: int = 2048                  # the most positions a sparse read attends
    index_group: int = 4                    # tokens pooled into one indexer key

    # --- identity hyper-connections ---
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0

    # --- MLP / MoE ---
    # per layer "dense" or "sparse"
    mlp_layer_types: tuple[str, ...] = ()
    intermediate_size: int = 13824
    moe_intermediate_size: int = 1536
    moe_hidden_size: int = 1536             # the latent width the routed experts run in
    n_routed_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    routed_scaling_factor: float = 3.998
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0              # routed experts only

    # --- Engram ---
    # 0-based layer ids (the checkpoint's `engram_layer_ids` are 1-based)
    engram_layers: tuple[int, ...] = ()
    engram_max_ngram_size: int = 3
    engram_n_head_per_ngram: int = 8
    engram_n_embed_per_ngram: int = 768
    # 0-based layer id -> per n-gram order, its heads' hash moduli
    engram_head_vocab_sizes: dict[int, tuple[tuple[int, ...], ...]] = field(default_factory=dict)
    engram_pad_id: int = 120002
    # ids with no n-gram of their own, whose positions the memory adds nothing to: the image and video placeholders
    engram_skip_ids: tuple[int, ...] = (120120, 120124)
    engram_seed: int = 0
    engram_lookup_table_size: int = 120818

    # --- tokens / lengths ---
    max_position_embeddings: int = 1_048_576
    bos_token_id: int = 120000
    eos_token_ids: tuple[int, ...] = (120025,)
    pad_token_id: int = 120002
    # the serving window, raised by the ``max_seq_len`` model kwarg; the latent pools are sized to it
    max_seq_len: int = 32768
    max_output_tokens: int | None = None

    # --- serving knobs ---
    # "auto": the tuned kernels; "reference": op by op, the numerics anchor
    kernels: str = "auto"
    # routed experts split whole across the TP group (64 per rank at TP8) rather than by intermediate slice, whose
    # 192-wide shards at TP8 leave the grouped GEMMs mostly padding and the fp8 kernels' 128 alignment unmet
    expert_parallel: bool = True
    # decode replays a CUDA graph per batch bucket; false runs every step eager
    cuda_graphs: bool = True
    # torch.compile each layer's elementwise regions (the submodule's `compile_regions`), which Inductor fuses
    graph_compile: bool = True

    def __post_init__(self):
        n = self.num_hidden_layers
        if not self.layer_types:
            # two sparse layers, then three window layers for every sparse one
            self.layer_types = tuple(SPARSE if i < 2 or (i - 1) % 4 == 0 else SWA for i in range(n))
        if not self.mlp_layer_types:
            self.mlp_layer_types = tuple("dense" if i == 0 else "sparse" for i in range(n))
        self.layer_types, self.mlp_layer_types = tuple(self.layer_types), tuple(self.mlp_layer_types)
        if len(self.layer_types) != n or len(self.mlp_layer_types) != n:
            raise ValueError(f"layer_types and mlp_layer_types need {n} entries")
        if set(self.layer_types) - {SPARSE, SWA}:
            raise ValueError(f"layer_types must be {SPARSE!r} or {SWA!r}, got {sorted(set(self.layer_types))}")
        if self.index_topk % self.index_group:
            raise ValueError(f"index_topk {self.index_topk} must be a multiple of index_group {self.index_group}")
        if self.kernels not in KERNELS:
            raise ValueError(f"kernels must be one of {KERNELS}, got {self.kernels!r}")

    # -- layer sets --

    @property
    def sparse_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == SPARSE)

    @property
    def swa_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == SWA)

    @property
    def tuned_kernels(self) -> bool:
        return self.kernels == "auto"

    def attention(self, kind: str) -> MLAGeometry:
        """The MLA geometry of ``kind``'s layers."""
        return MLAGeometry(
            hidden_size=self.hidden_size,
            num_attention_heads=self.num_attention_heads if kind == SPARSE else self.swa_num_attention_heads,
            q_lora_rank=self.q_lora_rank, kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim, qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim, rms_norm_eps=self.rms_norm_eps, mla_absorb=self.mla_absorb,
            hidden_act=self.hidden_act, kernels=self.kernels,
        )

    @property
    def engram_head_dim(self) -> int:
        return self.engram_n_embed_per_ngram // self.engram_n_head_per_ngram

    @property
    def max_prompt_tokens(self) -> int:
        """The longest prompt served: decode runs at least one step after the prefill, and the next may already be
        scheduled when it stops."""
        return self.max_seq_len - 2

    @classmethod
    def from_hf_config(cls, hf_config: dict) -> "Hy4FlashConfig":
        """Geometry from the checkpoint's config.json (its ``text_config``); serving knobs keep their defaults."""
        text = hf_config.get("text_config", hf_config)
        if text.get("model_type") not in (None, "hy_v4_flash", "hy_v4_flash_text"):
            raise ValueError(f"not a Hy4-flash config: model_type={text.get('model_type')!r}")
        if text.get("n_group", 1) != 1 or text.get("topk_group", 1) != 1:
            raise ValueError("n_group/topk_group != 1: the router is groupless")
        # absent, the reference's default (True)
        if text.get("engram_fp8_embedding", True):
            raise ValueError("engram_fp8_embedding: the fp8 round trip on Engram lookups is not implemented")
        if text.get("quantization_config") or hf_config.get("quantization_config"):
            raise ValueError("an FP8 checkpoint: Hy4-flash serves the bf16 one (tencent/Hy4-flash) for now")
        if text.get("compressed_indexer_key_pooling", "gated") != "gated":
            raise ValueError(f"compressed_indexer_key_pooling={text['compressed_indexer_key_pooling']!r}: only "
                             "'gated' pooling is implemented")
        if not text.get("compressed_indexer_skip_fine_select", True):
            raise ValueError("compressed_indexer_skip_fine_select=False: the fine select stage is not implemented")
        if not text.get("learnable_sink", True) or not text.get("gated_mla", True):
            raise ValueError("Hy4-flash's MLA has sinks and an output gate; this config turns one off")
        rope = text.get("rope_parameters") or {}
        thetas = {}
        for name, params in rope.items():
            kind = _HF_LAYER_TYPES.get(name)
            if kind is None:
                continue
            if params.get("rope_type", "default") != "default":
                raise ValueError(f"rope type {params['rope_type']!r} for {name}: plain RoPE only")
            thetas[kind] = float(params["rope_theta"])
        layer_types = tuple(_HF_LAYER_TYPES[t] for t in text["layer_types"])
        engram_ids = text.get("engram_layer_ids") or ()
        sizes = text.get("engram_layer_head_vocab_sizes") or {}
        eos = text["eos_token_id"]
        moe_hidden = text.get("routed_expert_hidden_size", text.get("moe_hidden_size", 1536))
        swa_dims = {k: text.get(f"swa_{k}", text[k]) for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")}
        if any(swa_dims[k] != text[k] for k in swa_dims):
            raise ValueError(f"SWA head dims {swa_dims} differ from the sparse layers': one MLA geometry is supported")
        return cls(
            vocab_size=text["vocab_size"], hidden_size=text["hidden_size"],
            num_hidden_layers=text["num_hidden_layers"], rms_norm_eps=text["rms_norm_eps"],
            hidden_act=text["hidden_act"],
            layer_types=layer_types,
            num_attention_heads=text["num_attention_heads"],
            swa_num_attention_heads=text.get("swa_num_attention_heads", text["num_attention_heads"]),
            q_lora_rank=text["q_lora_rank"], kv_lora_rank=text["kv_lora_rank"],
            qk_nope_head_dim=text["qk_nope_head_dim"], qk_rope_head_dim=text["qk_rope_head_dim"],
            v_head_dim=text["v_head_dim"],
            sliding_window=text["sliding_window"],
            rope_theta=thetas.get(SPARSE, cls.rope_theta),
            swa_rope_theta=thetas.get(SWA, cls.swa_rope_theta),
            # the reference reads these two; the checkpoint's compressed_indexer_* copies of them it ignores
            index_n_heads=text["index_n_heads"],
            index_head_dim=text["index_head_dim"],
            index_topk=text["index_topk"],
            index_group=text.get("compressed_indexer_compress_ratio", text.get("index_kpool", 4)),
            hc_mult=text["hc_mult"], hc_eps=text["hc_eps"], hc_magnitude=text.get("hc_magnitude", 2.0),
            mlp_layer_types=tuple(text["mlp_layer_types"]),
            intermediate_size=text["intermediate_size"],
            moe_intermediate_size=text["moe_intermediate_size"],
            moe_hidden_size=moe_hidden,
            n_routed_experts=text["n_routed_experts"], n_shared_experts=text["n_shared_experts"],
            num_experts_per_tok=text["num_experts_per_tok"],
            routed_scaling_factor=text["routed_scaling_factor"], norm_topk_prob=text["norm_topk_prob"],
            swiglu_limit=text.get("swiglu_limit", 10.0),
            engram_layers=tuple(i - 1 for i in engram_ids),
            engram_max_ngram_size=text.get("engram_max_ngram_size", 3),
            engram_n_head_per_ngram=text.get("engram_n_head_per_ngram", 8),
            engram_n_embed_per_ngram=text.get("engram_n_embed_per_ngram", 768),
            engram_head_vocab_sizes={
                int(k) - 1: tuple(tuple(order) for order in v) for k, v in sizes.items()
            },
            engram_pad_id=text.get("engram_pad_id", 120002),
            engram_skip_ids=tuple(hf_config[k] for k in ("image_token_id", "video_token_id") if k in hf_config),
            engram_seed=text.get("engram_seed", 0),
            engram_lookup_table_size=text.get("engram_lookup_table_size", 120818),
            max_position_embeddings=text["max_position_embeddings"],
            bos_token_id=text.get("bos_token_id", 120000),
            eos_token_ids=tuple(eos) if isinstance(eos, list) else (eos,),
            pad_token_id=text.get("pad_token_id", 120002),
        )

    @classmethod
    def reduced(cls, **overrides) -> "Hy4FlashConfig":
        """Tiny dims for CPU tests: every mechanism of the full model, random weights."""
        cfg = cls(
            vocab_size=512, hidden_size=64, num_hidden_layers=6,
            layer_types=(SPARSE, SPARSE, SWA, SWA, SWA, SPARSE),
            num_attention_heads=2, swa_num_attention_heads=4,
            q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16,
            sliding_window=8, index_n_heads=2, index_head_dim=32, index_topk=16, index_group=4,
            mlp_layer_types=("dense",) + ("sparse",) * 5,
            intermediate_size=96, moe_intermediate_size=32, moe_hidden_size=48,
            n_routed_experts=8, num_experts_per_tok=2,
            engram_layers=(1, 4), engram_n_head_per_ngram=2, engram_n_embed_per_ngram=16,
            engram_head_vocab_sizes={1: ((101, 103), (107, 109)), 4: ((113, 127), (131, 137))},
            engram_pad_id=2, engram_lookup_table_size=500,
            bos_token_id=0, eos_token_ids=(1,), pad_token_id=2,
            max_position_embeddings=512, max_seq_len=256,
        )
        return replace(cfg, **overrides) if overrides else cfg
