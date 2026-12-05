"""
OrpheusModel: Model implementation for Orpheus TTS (streaming).

Orpheus consists of a Llama 3.2 3B LLM that generates custom audio tokens
and a SNAC decoder that converts those tokens to 24kHz PCM audio. The LLM
generates 7 tokens per audio frame; each group of 7 tokens decomposes into
3 SNAC codebook levels which the SNAC model decodes into a waveform chunk.

Architecture (2 nodes, 2 async partitions):
    LLM           (ar)          - Llama 3.2 3B with extended vocab for audio tokens
    snac_decoder  (audio_codec) - SNAC 24kHz decoder

Partitions:
    LLM  — walks: prefill → decode (autoregressive token generation)
    SNAC — walks: snac_chunk (streaming decode, triggered when tokens accumulate)

The LLM and SNAC partitions run asynchronously. The LLM produces tokens that
stream directly to the SNAC worker via StreamingGraphEdge, which releases
windows of frames with left and right context (``OrpheusModelConfig.snac_*``);
the SNAC decoder emits the audio of each window's own frames.
"""

import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import AutoTokenizer

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import FINAL_PREFILL, PartitionDefinition
from mstar.engine.precision import NodePrecision, materialize
from mstar.engine.state import (
    Array,
    Attend,
    Causal,
    KVEntry,
    Layout,
    Positions,
    Read,
    Rope,
    Sampler,
    SampleSettings,
    Span,
)
from mstar.graph.base import GraphEdge, GraphNode, GraphSection, Loop, TensorPointerInfo
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION
from mstar.model.base import KVLabel, Model, PrefixKeys, ProcessPromptOutput, WalkStep
from mstar.model.components.lora.modules import PER_SEGMENT, LoraRoot
from mstar.model.keys import MIXED
from mstar.model.orpheus.config import ATTN, KV_CACHE, SAMPLER, OrpheusModelConfig
from mstar.model.rebuild import RebuildPolicy
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule
from mstar.model.utils import load_generation_defaults
from mstar.streaming.topology import Connection, PartitionTopology, StreamingGraphEdge

if TYPE_CHECKING:
    from mstar.model.loader.reload import CheckpointSnapshot

logger = logging.getLogger(__name__)

# model_kwargs forwarded to the engine sampler; an unset one takes the config's value
SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p",
    "repetition_penalty", "penalize_prompt", "ignore_eos",
)


def _checkpoint_sampling_defaults(model_path_hf: str, cache_dir: str | None) -> dict:
    """Greedy when the checkpoint's generation_config.json sets ``do_sample: false``;
    {} when it is unreachable (the repo is gated).

    The file is Llama-3.2-3B's chat preset (top_p 0.9), not Orpheus's recipe, so
    its knob values are not read and the config's apply on every host.
    """
    if not model_path_hf:
        return {}
    if Path(model_path_hf).is_dir():
        checkpoint_dir = model_path_hf
    else:
        from huggingface_hub import hf_hub_download

        try:
            checkpoint_dir = Path(hf_hub_download(
                model_path_hf, "generation_config.json", cache_dir=cache_dir,
            )).parent
        except Exception as e:
            logger.warning("No generation_config.json for %s (%s); using config defaults", model_path_hf, e)
            return {}
    return load_generation_defaults(checkpoint_dir, switch_only=True)


# What the LLM checkpoint is loaded from (configs, tokenizer, safetensors shards).
# The Orpheus repos also ship optimizer and FSDP state, ~72 GB nobody reads.
LLM_FILES = ["*.json", "*.safetensors"]
TOKENIZER_FILES = ["*.json"]


def _resolve_local_hf_snapshot(
    repo_id: str, cache_dir: str | None = None, allow_patterns: list[str] | None = None,
) -> str:
    from huggingface_hub import snapshot_download

    try:
        local_dir = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            local_files_only=False,
            allow_patterns=allow_patterns,
        )
    except Exception as e:
        logger.warning("Error downloading from huggingface: %s", str(e))
        return repo_id
    return str(Path(local_dir))


def _snapshot_for_reload(local_dir: str) -> "CheckpointSnapshot | str":
    """The loaded checkpoint as a reload is checked against it, or why it could
    not be read; serving goes on either way, only reloads are refused."""
    from mstar.model.loader import HF_DEFAULT_SKIP_FRAGMENTS
    from mstar.model.loader.reload import WeightReloadRefusedError, snapshot_checkpoint

    try:
        return snapshot_checkpoint(local_dir, skip_fragments=HF_DEFAULT_SKIP_FRAGMENTS)
    except WeightReloadRefusedError as exc:
        logger.warning("Orpheus: weight reload disabled, %s", exc)
        return str(exc)


class OrpheusModel(Model):
    """Orpheus TTS model: Llama 3.2 3B + SNAC 24kHz decoder."""

    DECODE_LOOP = "decode_loop"
    # What the LLM's weights were loaded from, read when it is built; a reload
    # is checked against this, not against the directory, which a trainer may
    # since have deleted or saved over. A string says why it could not be read.
    _llm_checkpoint: "CheckpointSnapshot | str | None" = None

    def __init__(
        self,
        model_path_hf: str,
        cache_dir: str | None = None,
        snac_chunk_schedule: list[int] | None = None,
        snac_chunk_frames: int | None = None,
        snac_left_context_frames: int | None = None,
        snac_right_context_frames: int | None = None,
        **kwargs,
    ):
        self.cache_dir = cache_dir
        self.model_path_hf = model_path_hf
        snac_overrides = {
            "snac_chunk_schedule": snac_chunk_schedule,
            "snac_chunk_frames": snac_chunk_frames,
            "snac_left_context_frames": snac_left_context_frames,
            "snac_right_context_frames": snac_right_context_frames,
        }
        self.config = dataclasses.replace(
            OrpheusModelConfig(**{k: v for k, v in snac_overrides.items() if v is not None}),
            **_checkpoint_sampling_defaults(model_path_hf, cache_dir),
        )

        tokenizer_source = _resolve_local_hf_snapshot(
            "canopylabs/orpheus-3b-0.1-pretrained",
            cache_dir=cache_dir,
            allow_patterns=TOKENIZER_FILES,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            cache_dir=cache_dir,
        )

        self._submodule_cache: dict[str, NodeSubmodule | None] = {}


    # -------------------------------------------------------------------
    # Model ABC: graph walk definitions
    # -------------------------------------------------------------------

    def get_combined_graph_walks(self) -> dict[str, dict[str, set[str]]]:
        return {"LLM": {MIXED: {"prefill", "decode"}}}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        from mstar.model.orpheus.submodules import OrpheusLLMSubmodule

        budget = OrpheusLLMSubmodule.MAX_BATCH_TOKENS
        return {"LLM": (
            ChunkingPolicy(walks=(OrpheusLLMSubmodule.PREFILL_WALK,), chunkable=True, max_batch_tokens=budget),
            # carries the budget for the steps that mix a chunk with decode rows
            ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget),
        )}

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        return {"LLM": RebuildPolicy(walks=frozenset({"prefill"}), ids_input="text_inputs", sample_output="new_token",
                                     loop="decode_loop")}

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        prefill = GraphNode(
            name="LLM",
            input_names=["text_inputs"],
            outputs=[
                GraphEdge(
                    next_node=EMPTY_DESTINATION,
                    name="new_token",
                    conductor_new_token=True,
                    persist=True,
                ),
                StreamingGraphEdge(
                    next_node="snac_decoder",
                    name="new_token",
                    target_partition="SNAC",
                ),
            ],
        )

        decode = Loop(
            name="decode_loop",
            section=GraphNode(
                name="LLM",
                input_names=["text_inputs"],
                outputs=[
                    GraphEdge(
                        next_node="LLM",
                        name="text_inputs",
                    ),
                    StreamingGraphEdge(
                        next_node="snac_decoder",
                        name="new_token",
                        target_partition="SNAC",
                    ),
                ],
            ),
            max_iters=self.config.max_position_embeddings,
            outputs=[],
        )

        snac_chunk = GraphNode(
            name="snac_decoder",
            input_names=["new_token"],
            outputs=[
                GraphEdge(
                    next_node=EMIT_TO_CLIENT,
                    name="audio_chunk",
                    output_modality="audio",
                ),
            ],
        )

        return dict(
            prefill=prefill,
            decode=decode,
            snac_chunk=snac_chunk,
        )

    # -------------------------------------------------------------------
    # Partition API: async streaming (LLM + SNAC)
    # -------------------------------------------------------------------

    def get_partition_topology(self) -> PartitionTopology:
        return PartitionTopology(
            partitions=["LLM", "SNAC"],
            connections=[
                Connection(
                    from_partition="LLM",
                    to_partition="SNAC",
                    edge_name="new_token",
                    chunk_policy_factory=self.config.snac_chunk_policy,
                ),
            ],
        )

    def get_partitions(self) -> list[PartitionDefinition]:
        return [
            PartitionDefinition(
                name="LLM",
                graph_walks={"prefill", "decode"},
            ),
            PartitionDefinition(
                name="SNAC",
                graph_walks={"snac_chunk"},
            ),
        ]

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        if partition_name == "LLM":
            return [
                WalkStep("prefill", step_metadata={FINAL_PREFILL: True}),
                WalkStep("decode", bind={"text_inputs": "new_token"}),
            ]
        if partition_name == "SNAC":
            # runs on each window of the LLM's tokens until the worker reports the last
            return [WalkStep("snac_chunk")]
        raise ValueError(f"Unknown partition: {partition_name!r}")

    # -------------------------------------------------------------------
    # Model ABC: prompt processing
    # -------------------------------------------------------------------

    def process_prompt(
        self,
        prompt: str | None,
        input_modalities: list[str],
        output_modalities: list[str],
        tensors: NameToTensorList | None = None,
        **kwargs,
    ) -> ProcessPromptOutput:
        # Orpheus is text-only; raw multimodal tensors are unused.
        # Refused here, where it is a 400 before admission: the LLM's prefill
        # has no input without text, and blank text would generate from the voice
        # prefix alone.
        if prompt is None or not prompt.strip():
            raise ValueError("Orpheus requires a non-empty text prompt")

        voice = kwargs.get("voice", self.config.default_voice)
        if not isinstance(voice, str) or not voice:
            raise ValueError(f"voice must be a non-empty name; got {voice!r}")
        voice = voice.lower()
        if voice not in self.config.available_voices:
            supported = ", ".join(self.config.available_voices)
            raise ValueError(
                f"Unsupported Orpheus voice {voice!r}; supported: {supported}"
            )

        # Format: "{voice}: {text}"
        adapted_prompt = f"{voice}: {prompt}"
        prompt_tokens = self.tokenizer(adapted_prompt, return_tensors="pt")

        # Wrap with special tokens: [128259, ...tokens..., 128009, 128260, 128261, 128257]
        start_token = torch.tensor([self.config.start_token_id], dtype=torch.long)
        end_tokens = torch.tensor(self.config.end_token_ids, dtype=torch.long)
        all_input_ids = torch.cat([start_token, prompt_tokens.input_ids[0], end_tokens])

        length = all_input_ids.numel()
        layout = Layout(
            spans=(Span("ids", "prefill", length, length, "text_inputs"),), growth=(("decode_loop", 1),),
        )
        return ProcessPromptOutput({"text_inputs": [all_input_ids]}, {"state_layout": {KV_CACHE: {"main": layout}}})

    # -------------------------------------------------------------------
    # Model ABC: resources
    # -------------------------------------------------------------------

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        """The LLM's prompt is its token ids. Its generated audio codes never
        come back in a prompt, so they are not keyed."""
        return {KV_CACHE: {"main": KVLabel(
            growth=(("decode", "decode_loop"),),
            keys=PrefixKeys("text_inputs", ("prefill",)),
        )}}

    def checkpoint_path(self) -> str:
        return _resolve_local_hf_snapshot(
            self.model_path_hf, cache_dir=self.cache_dir, allow_patterns=LLM_FILES,
        )

    def lora_roots(self) -> tuple[LoraRoot, ...]:
        """Per-request adapters on the LLM (opt-in): every linear of the Llama stack, the
        LM head (one row per request: the last token's) and the token embedding, placed as
        the weight loader places the checkpoint's own tensors. Adapters saved on the bare
        ``LlamaModel`` (``layers.*``) are read under ``model.``."""
        from mstar.model.orpheus.components.language_model import OrpheusForCausalLM
        return (LoraRoot(
            node="LLM", build=lambda group: OrpheusForCausalLM(self.config, comm_group=group),
            adapter_roots=[("", "model.")], rows={"lm_head": PER_SEGMENT}, embeddings=True,
        ),)

    def declare_state(self) -> list[Array | Sampler]:
        c, scaling = self.config, self.config.rope_scaling
        return [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=frozenset(range(c.num_hidden_layers)),
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim), max_len=c.max_position_embeddings,
                positions=Positions(rope=Rope(
                    theta=c.rope_theta, scale=scaling["factor"], low_freq_factor=scaling["low_freq_factor"],
                    high_freq_factor=scaling["high_freq_factor"],
                    old_context_len=scaling["original_max_position_embeddings"],
                )),
                reads={ATTN: Read(mask=Causal(), op=Attend(q_heads=c.num_attention_heads))},
            ),
            # min_p on only when the recipe sets it (the checkpoint's file can't: it is read
            # switch_only); otherwise a request min_p > 0 is refused
            Sampler(SAMPLER, nodes={"LLM"}, vocab_size=c.vocab_size, penalty=True, min_p=c.min_p > 0),
        ]

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, SampleSettings]:
        del input_modalities, output_modalities
        model_kwargs = model_kwargs or {}
        return {
            SAMPLER: SampleSettings(
                **{
                    k: model_kwargs.get(k, getattr(self.config, k))
                    for k in SAMPLING_KEYS
                }
            )
        }

    def request_kwargs(self) -> frozenset[str]:
        return frozenset({"voice", "max_output_tokens", *SAMPLING_KEYS})

    def get_output_sample_rate(self, modality: str = "audio") -> int:
        return self.config.sample_rate

    def get_voices(self) -> list[str]:
        return list(self.config.available_voices)

    def get_default_voice(self) -> str:
        return self.config.default_voice

    # -------------------------------------------------------------------
    # Model ABC: postprocess
    # -------------------------------------------------------------------

    # -------------------------------------------------------------------
    # Model ABC: sharding
    # -------------------------------------------------------------------

    def get_default_sharding_config(self):
        from mstar.distributed.base import ShardingConfig

        return ShardingConfig(groups=[], tp_enabled_nodes={"LLM"}, shard_dim={})

    # -------------------------------------------------------------------
    # Model ABC: submodule loading
    # -------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        if node_name == "LLM":
            return NodePrecision(torch.bfloat16, autocast=False)
        if node_name == "snac_decoder":
            # fp32 as the reference decoder
            return NodePrecision(torch.float32, autocast=False)
        raise ValueError(f"Unknown Orpheus node {node_name!r}")

    def get_submodule(
        self, node_name: str, device: str = "cpu", tp_group=None,
        precision: NodePrecision = NodePrecision(None),
    ) -> NodeSubmodule | None:
        if node_name in self._submodule_cache:
            return self._submodule_cache[node_name]
        submodule = self._create_submodule(node_name, device, precision, tp_group=tp_group)
        logger.info("Successfully loaded Orpheus submodule for %s", node_name)
        self._submodule_cache[node_name] = submodule
        return submodule

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group=None,
    ) -> NodeSubmodule | None:
        if node_name == "LLM":
            return self._create_llm_submodule(device, precision, tp_group=tp_group)
        elif node_name == "snac_decoder":
            return self._create_snac_submodule(device)
        return None

    def _create_llm_submodule(
        self, device: str, precision: NodePrecision, tp_group=None,
    ) -> NodeSubmodule:
        from mstar.model.loader import load_weights
        from mstar.model.orpheus.components.language_model import OrpheusForCausalLM
        from mstar.model.orpheus.submodules import OrpheusLLMSubmodule

        local_dir = _resolve_local_hf_snapshot(
            self.model_path_hf,
            cache_dir=self.cache_dir,
            allow_patterns=LLM_FILES,
        )

        with torch.device("meta"):
            language_model = OrpheusForCausalLM(self.config, comm_group=tp_group)
        language_model = materialize(language_model, precision, device, at="model")

        load_weights(language_model, local_dir, device=device)
        language_model.eval()
        self._llm_checkpoint = _snapshot_for_reload(local_dir)

        return OrpheusLLMSubmodule(language_model, self.config)

    def reload_weights(
        self, path: str, submodules: dict[str, torch.nn.Module], *, check_only: bool = False,
    ) -> None:
        """Reload the language model in place from an HF Llama checkpoint with
        the loaded one's tensor names and shapes. The SNAC decoder's weights come
        from their own repo and stay as they are."""
        from mstar.model.loader import HF_DEFAULT_SKIP_FRAGMENTS, load_weights
        from mstar.model.loader.reload import WeightReloadRefusedError, check_reload_compatible

        llm = submodules.get("LLM")
        if llm is None:
            return  # this rank hosts only the SNAC decoder
        loaded = self._llm_checkpoint
        if loaded is None:
            # an LLM submodule handed in from outside get_submodule
            raise WeightReloadRefusedError("the Orpheus LLM was not loaded from a checkpoint directory")
        if isinstance(loaded, str):
            raise WeightReloadRefusedError(f"the loaded checkpoint could not be read at startup: {loaded}")
        check_reload_compatible(path, loaded, skip_fragments=HF_DEFAULT_SKIP_FRAGMENTS)
        if check_only:
            return
        # Read on the host: the KV pool may leave no device room for a whole
        # tensor. load_weights routes q/k/v and gate/up into the fused
        # parameters through their weight_loaders, as the startup load does.
        load_weights(llm.model, path, device="cpu")

    def _create_snac_submodule(self, device: str) -> NodeSubmodule:
        from mstar.model.orpheus.components.snac import SNAC
        from mstar.model.orpheus.submodules import SNACDecoderSubmodule

        snac_source = _resolve_local_hf_snapshot(
            self.config.snac_model_id,
            cache_dir=self.cache_dir,
        )
        snac_model = SNAC.from_pretrained(snac_source).eval().to(device)
        return SNACDecoderSubmodule(
            snac_model=snac_model,
            config=self.config,
        )
