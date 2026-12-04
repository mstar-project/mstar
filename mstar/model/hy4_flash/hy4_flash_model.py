"""Hy4FlashModel: Tencent Hy4-flash (text in, text out).

220B total / ~12B active MoE: gated MLA on two layer kinds (a compressed-indexer sparse read and a 512-token window),
identity hyper-connections, LatentMoE and an Engram n-gram memory. The ViT and the DFly2 drafter the checkpoint
ships are not served yet; their weights are skipped at load.
"""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
from jinja2 import TemplateError

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import FINAL_PREFILL
from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    Array,
    Causal,
    Entry,
    LatentAttend,
    LatentEntry,
    Layout,
    Positions,
    Read,
    Rope,
    Sampler,
    SampleSettings,
    Selected,
    Span,
    TensorType,
    TopK,
    Value,
    Window,
)
from mstar.graph.base import GraphEdge, GraphNode, GraphSection, Loop, TensorPointerInfo
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import KVLabel, Model, ProcessPromptOutput, WalkStep
from mstar.model.components.request_kwargs import SAMPLING_KEYS, generation_config_dir, sampling_defaults
from mstar.model.hy4_flash.config import (
    ENGRAM_HIST,
    INDEX,
    KERNELS,
    KV_SPARSE,
    KV_SWA,
    SAMPLER,
    SPARSE,
    SPARSE_ATTN,
    SWA,
    SWA_ATTN,
    TOPK,
    Hy4FlashConfig,
)
from mstar.model.multimodal import TEXT, PromptPart, chat_turns
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.model.utils import (
    ByteLevelTextOutput,
    check_kv_pools_fit,
    load_snapshot_tokenizer,
    resolve_checkpoint,
)
from mstar.utils.generation_kwargs import normalize_generation_kwargs

logger = logging.getLogger(__name__)

# the card's recommended sampling, for a checkpoint whose generation_config.json is not at hand
DEFAULT_SAMPLING = MappingProxyType({"temperature": 0.9, "top_p": 1.0})
# the chat template's thinking dial: "high" (its default) thinks, "no_think" answers directly
REASONING_EFFORT = "reasoning_effort"
REASONING_EFFORTS = ("high", "no_think")


class Hy4FlashModel(ByteLevelTextOutput, Model):
    """Hy4-flash: one ``LLM`` node, a prefill and an autoregressive decode loop."""

    DECODE_LOOP = "decode_loop"

    # the conductor builds the fused-MoE align op before spawning the workers
    prebuild_fused_moe = True
    sampling_defaults: Mapping[str, object] = DEFAULT_SAMPLING

    def __init__(self, model_path_hf: str, cache_dir: str | None = None, **kwargs):
        self.cache_dir = cache_dir
        self.model_path_hf = kwargs.get("checkpoint_path") or model_path_hf
        variant = kwargs.get("config_variant", "full")
        self.config = Hy4FlashConfig.reduced() if variant == "reduced" else self._checkpoint_config()
        if "num_hidden_layers" in kwargs:
            # serve the first N layers of a deeper checkpoint
            n = int(kwargs["num_hidden_layers"])
            self.config.num_hidden_layers = n
            self.config.layer_types = self.config.layer_types[:n]
            self.config.mlp_layer_types = self.config.mlp_layer_types[:n]
            self.config.engram_layers = tuple(i for i in self.config.engram_layers if i < n)
            if not (self.config.sparse_layers and self.config.swa_layers):
                # each kind's latent array declares its layers, and an array of none is refused
                raise ValueError(f"num_hidden_layers={n} leaves one attention kind; serve layers of both, 3 or more")
        if "max_seq_len" in kwargs:
            self.config.max_seq_len = int(kwargs["max_seq_len"])
        if "kernels" in kwargs:
            if kwargs["kernels"] not in KERNELS:
                raise ValueError(f"kernels must be one of {KERNELS}, got {kwargs['kernels']!r}")
            self.config.kernels = kwargs["kernels"]
        for flag in ("expert_parallel", "cuda_graphs", "graph_compile"):
            if flag in kwargs:
                if not isinstance(kwargs[flag], bool):
                    raise ValueError(f"{flag} must be true or false, got {kwargs[flag]!r}")
                setattr(self.config, flag, kwargs[flag])
        self._tokenizer_mode = kwargs.get("tokenizer_mode", "hf")
        self._tokenizer = None
        self._submodule_cache: dict[str, NodeSubmodule | None] = {}
        defaults = sampling_defaults(generation_config_dir(self.model_path_hf, cache_dir), DEFAULT_SAMPLING)
        # the checkpoint spells "no top-k" as vLLM does, -1; the sampler's is 0
        if defaults.get("top_k") == -1:
            defaults["top_k"] = 0
        self.sampling_defaults = defaults

    def _checkpoint_config(self) -> Hy4FlashConfig:
        """A local checkpoint's config.json geometry, else the published one."""
        if not self.model_path_hf:
            return Hy4FlashConfig()
        config_json = Path(self.model_path_hf) / "config.json"
        if not config_json.is_file() and not Path(self.model_path_hf).exists():
            # a Hub id: the config file alone, not the 440 GB snapshot, which only the workers load
            from huggingface_hub import hf_hub_download

            config_json = Path(hf_hub_download(self.model_path_hf, "config.json", cache_dir=self.cache_dir))
        if not config_json.is_file():
            raise ValueError(f"Hy4-flash needs its checkpoint's config.json (Engram hash moduli and layer kinds); "
                             f"none found for {self.model_path_hf!r}")
        with open(config_json) as f:
            return Hy4FlashConfig.from_hf_config(json.load(f))

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_snapshot_tokenizer(self.model_path_hf, self.cache_dir)
        return self._tokenizer

    # -------------------------------------------------------------------
    # Model ABC: state
    # -------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        cfg = self.config
        nodes = frozenset({"LLM"})
        entry = LatentEntry(rank=cfg.kv_lora_rank, rope_dim=cfg.qk_rope_head_dim)
        scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5

        def rope(theta: float) -> Positions:
            return Positions(rope=Rope(theta=theta, rotary_dim=cfg.qk_rope_head_dim, interleave=True,
                                       table_dtype=torch.float32))

        limit = self.context_limit()
        state: list[Array | Sampler] = [
            Array(KV_SPARSE, nodes=nodes, layers=frozenset(cfg.sparse_layers), entry=entry, max_len=limit,
                  reads={SPARSE_ATTN: Read(mask=Selected(of=INDEX),
                                           op=LatentAttend(q_heads=cfg.num_attention_heads, scale=scale, sinks=True))},
                  positions=rope(cfg.rope_theta)),
            Array(KV_SWA, nodes=nodes, layers=frozenset(cfg.swa_layers), entry=entry, max_len=limit,
                  reads={SWA_ATTN: Read(mask=Window(cfg.sliding_window),
                                        op=LatentAttend(q_heads=cfg.swa_num_attention_heads, scale=scale,
                                                        sinks=True))},
                  positions=rope(cfg.swa_rope_theta)),
            # the compressed indexer's token keys; its top-k read pools them in groups
            Array(INDEX, nodes=nodes, layers=frozenset(cfg.sparse_layers), max_len=limit,
                  entry=Entry({"k": TensorType((cfg.index_head_dim,), dtype=None)}),
                  reads={TOPK: Read(mask=Causal(), op=TopK(count=cfg.index_topk, heads=cfg.index_n_heads,
                                                           group=cfg.index_group))}),
            Sampler(SAMPLER, nodes=nodes, vocab_size=cfg.vocab_size, eos_ids=cfg.eos_token_ids,
                    min_p=bool(self.sampling_defaults.get("min_p"))),
        ]
        if cfg.engram_layers:
            # the token ids before each row's next token, which the Engram n-grams of a step's first tokens reach
            state.append(Value(ENGRAM_HIST, nodes=nodes, layers=frozenset({0}), entry=Entry({
                "ids": TensorType((cfg.engram_max_ngram_size - 1,), dtype=torch.long)})))
        return state

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        # each request's Engram history sits beside its latents, so its pool admits every request theirs can
        return {ENGRAM_HIST: {"max_slots_of": KV_SPARSE}} if self.config.engram_layers else {}

    def validate_config_yaml(self, config: dict, config_path: str) -> None:
        super().validate_config_yaml(config, config_path)
        check_kv_pools_fit(self, config, config_path, logger)

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        label = {"main": KVLabel(growth=(("decode", self.DECODE_LOOP),))}
        return {KV_SPARSE: label, KV_SWA: label}

    # -------------------------------------------------------------------
    # Model ABC: graph walks
    # -------------------------------------------------------------------

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        prefill = GraphNode(
            name="LLM", input_names=["text_inputs"],
            outputs=[GraphEdge(next_node=EMIT_TO_CLIENT, name="new_token", output_modality="text",
                               conductor_new_token=True, persist=True)],
        )
        decode = Loop(
            name=self.DECODE_LOOP,
            section=GraphNode(
                name="LLM", input_names=["text_inputs"],
                outputs=[GraphEdge(next_node="LLM", name="text_inputs"),
                         GraphEdge(next_node=EMIT_TO_CLIENT, name="new_token", output_modality="text")],
            ),
            max_iters=self.max_decode_steps(),
            outputs=[],
        )
        return dict(prefill=prefill, decode=decode)

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        """Prefill packs prompts up to `PREFILL_TOKENS` a step (the MoE's per-token scratch and the gathered attention
        grow with a step's tokens, not its rows) and cuts the one that does not fit: a chunk continues its request as
        a prompt after a cached prefix does (its pages, its DSA runs, which pool once complete, its Engram history),
        and the default ARNode cut serves, Hy4-flash's prefill inputs being its token ids alone."""
        from mstar.model.hy4_flash.submodules import PREFILL_TOKENS

        return {"LLM": (ChunkingPolicy(walks=("prefill",), chunkable=True, max_batch_tokens=PREFILL_TOKENS),)}

    def walk_plan(
        self, partition_name: str, input_modalities: list[str], output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]], model_kwargs: dict,
    ) -> list[WalkStep]:
        return [
            WalkStep("prefill", step_metadata={FINAL_PREFILL: True}),
            WalkStep("decode", bind={"text_inputs": "new_token"}),
        ]

    # -------------------------------------------------------------------
    # Model ABC: prompts
    # -------------------------------------------------------------------

    def process_prompt(
        self, prompt: str | None, input_modalities: list[str], output_modalities: list[str],
        tensors: NameToTensorList | None = None, prompt_parts: list[PromptPart] | None = None, **kwargs,
    ) -> NameToTensorList | ProcessPromptOutput:
        if prompt is None:
            return {}
        # read here, in the data worker: a bad knob is the client's 400 before any work
        self.get_request_resource_configs([], [], kwargs)
        effort = kwargs.get(REASONING_EFFORT)
        if effort is not None and effort not in REASONING_EFFORTS:
            raise ValueError(f"{REASONING_EFFORT} must be one of {REASONING_EFFORTS}, got {effort!r}")
        if self._tokenizer_mode == "byte":
            vocab = self.config.vocab_size
            input_ids = torch.tensor([min(b, vocab - 1) for b in prompt.encode("utf-8")] or [0], dtype=torch.long)
        elif getattr(self.tokenizer, "chat_template", None):
            input_ids = self._render_chat(prompt, prompt_parts, effort)
        else:
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0]
        n = input_ids.numel()
        if n > self.config.max_prompt_tokens:
            raise ValueError(f"prompt is {n} tokens; Hy4-flash is served with at most {self.config.max_prompt_tokens}")
        latent = Layout(spans=(Span("ids", "prefill", n, n, "text_inputs"),), growth=((self.DECODE_LOOP, 1),))
        layouts = {KV_SPARSE: {"main": latent}, KV_SWA: {"main": latent}}
        if self.config.engram_layers:
            layouts[ENGRAM_HIST] = {"main": Layout()}
        return ProcessPromptOutput({"text_inputs": [input_ids.to(torch.long)]}, {"state_layout": layouts})

    def _render_chat(self, prompt: str, prompt_parts: list[PromptPart] | None, effort: str | None) -> torch.Tensor:
        """The chat's turns through the checkpoint's template, which opens the assistant turn."""
        parts = prompt_parts or [PromptPart(modality=TEXT, text=prompt, role="user")]
        messages = [
            {"role": turn.role, "content": "\n".join(p.text or "" for p in turn.parts if p.modality == TEXT)}
            for turn in chat_turns(parts)
        ]
        extra = {} if effort is None else {REASONING_EFFORT: effort}
        try:
            input_ids = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=False, **extra,
            )
        except TemplateError as exc:
            raise ValueError(f"Hy4-flash's chat template refused the chat: {exc}") from exc
        return input_ids[0]

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, SampleSettings]:
        del input_modalities, output_modalities
        model_kwargs = normalize_generation_kwargs(model_kwargs)
        params = {**self.sampling_defaults, **{k: model_kwargs[k] for k in SAMPLING_KEYS if k in model_kwargs}}
        return {SAMPLER: SampleSettings(**params)}

    def request_kwargs(self) -> frozenset[str]:
        return frozenset({"max_output_tokens", REASONING_EFFORT, *SAMPLING_KEYS})

    def context_limit(self) -> int:
        return self.config.max_seq_len

    def max_decode_steps(self) -> int:
        return self.context_limit() - 1

    def get_max_output_tokens(self, **model_kwargs):
        budget = normalize_generation_kwargs(model_kwargs).get("max_output_tokens", self.config.max_output_tokens)
        return self.context_limit() if budget is None else budget

    def postprocess(self, output: torch.Tensor, modality: str, **kwargs) -> bytes:
        if modality == "text":
            return super().postprocess(output, modality, **kwargs)
        raise ValueError(f"Unsupported modality for Hy4-flash: {modality!r}")

    # -------------------------------------------------------------------
    # Model ABC: sharding and submodules
    # -------------------------------------------------------------------

    def get_default_sharding_config(self):
        from mstar.distributed.base import ShardingConfig

        return ShardingConfig(groups=[], tp_enabled_nodes={"LLM"}, shard_dim={})

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """Built bf16 with what the reference keeps in fp32 re-widened by the loader (``restore_fp32_params``), so
        the engine casts nothing, and the forward runs under bf16 autocast; the fp32 parts turn it off themselves."""
        del node_name
        return NodePrecision(None, autocast=torch.bfloat16)

    def get_submodule(self, node_name: str, device: str = "cpu", tp_group=None,
                      precision: NodePrecision = NodePrecision(None)) -> NodeSubmodule | None:
        if node_name not in self._submodule_cache:
            # built in the dtype the forward autocasts to, as the engine's autocast dtype built it before NodePrecision
            self._submodule_cache[node_name] = self._create_submodule(
                node_name, device, tp_group, precision.compute_dtype)
        return self._submodule_cache[node_name]

    def _create_submodule(self, node_name: str, device: str, tp_group=None,
                          dtype: torch.dtype | None = None) -> NodeSubmodule | None:
        if node_name != "LLM":
            return None
        source = resolve_checkpoint(self.model_path_hf, self.cache_dir)
        if source is None:
            logger.info("Hy4FlashModel: no checkpoint resolved for node %r: dummy mode (None).", node_name)
            return None
        from mstar.model.hy4_flash.components.language_model import Hy4FlashForCausalLM
        from mstar.model.hy4_flash.submodules import Hy4FlashLLMSubmodule
        from mstar.model.hy4_flash.weight_loader import load_checkpoint, restore_fp32_params
        from mstar.model.utils import process_weights_after_loading

        with torch.device("meta"):
            language_model = Hy4FlashForCausalLM(self.config, comm_group=tp_group)
        if dtype is not None:
            language_model = language_model.to(dtype)
        restore_fp32_params(language_model)
        language_model.to_empty(device=device)
        load_checkpoint(language_model, self.config, source, device, tp_group)
        process_weights_after_loading(language_model, torch.device(device))
        language_model.eval()
        if self.config.tuned_kernels and tp_group is not None and tp_group.world_size > 1:
            # each block's sandwich norm reduces its TP partial in FlashInfer's fused all-reduce and norm, up to
            # 1 MiB of rows; collective over the TP group, which builds the LLM on every rank here
            dtype = language_model.model.norm.weight.dtype
            tp_group.init_allreduce_fusion(self.config.hidden_size, dtype,
                                           max_tokens=(1 << 20) // (self.config.hidden_size * dtype.itemsize))
        logger.info("Loaded Hy4-flash for %s (%s of %s layers sparse)", node_name,
                    len(self.config.sparse_layers), self.config.num_hidden_layers)
        return Hy4FlashLLMSubmodule(language_model, self.config)


__all__ = ["Hy4FlashModel", "SPARSE", "SWA"]
