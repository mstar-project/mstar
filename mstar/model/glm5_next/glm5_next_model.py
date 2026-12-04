"""Glm5NextModel: Model implementation for GLM-5.3-Flash (text generation)."""

import dataclasses
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import torch
from jinja2 import TemplateError

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import FINAL_PREFILL
from mstar.engine.precision import NodePrecision
from mstar.engine.resources import (
    AttentionConfig,
    AttentionSpec,
    AttnBackend,
    KVLayout,
    KVSpec,
    NodeResourceSpec,
    PagedKVConfig,
    RaggedAttentionConfig,
    RaggedAttentionSpec,
    ResourceReqConfig,
    SamplerSpec,
    SamplingReqConfig,
)
from mstar.engine.resources.linear_attn.config import (
    LinearAttnBackend,
    LinearAttnConfig,
    LinearAttnSpec,
    LinearAttnVariant,
)
from mstar.engine.resources.recurrent.config import (
    DeltaNetGeometry,
    RecurrentBlockConfig,
    RecurrentStateConfig,
    RecurrentStateSpec,
)
from mstar.graph.base import GraphEdge, GraphNode, GraphSection, Loop, Sequential, TensorPointerInfo
from mstar.graph.special_destinations import EMIT_TO_CLIENT
from mstar.model.base import (
    KVLabel,
    LabelLayout,
    Model,
    ProcessPromptOutput,
    Span,
    TensorAndMetadata,
    WalkStep,
)
from mstar.model.components.request_kwargs import (
    SAMPLING_KEYS,
    generation_config_dir,
    sampling_defaults,
)
from mstar.model.glm5_next.config import (
    ATTN,
    KDA,
    KDA_STATE,
    KV_CACHE,
    MTP_DRAFT,
    MTP_HIDDEN,
    SAMPLER,
    Glm5NextModelConfig,
    Glm5NextVisionConfig,
)
from mstar.model.keys import VISION_ATTN
from mstar.model.media_limits import read_image
from mstar.model.multimodal import (
    MEDIA_LAYOUT,
    TEXT,
    VIDEO,
    BytePatchNormalizer,
    PromptPart,
    as_uint8_chw,
    chat_turns,
    media_layout,
    media_walk_name,
    messages_from_parts,
    vision_encoder,
)
from mstar.model.multimodal_decoder import MediaIntake, MediaPrompt, PreparedMedia, media_intake
from mstar.model.submodule_base import NodeSubmodule
from mstar.model.utils import (
    ByteLevelTextOutput,
    capture_ladder,
    check_loaded,
    load_snapshot_tokenizer,
    process_weights_after_loading,
    read_fp8_block_quant_config,
    resolve_checkpoint,
)
from mstar.utils.fast_tokenize import encode_ids
from mstar.utils.generation_kwargs import normalize_generation_kwargs

logger = logging.getLogger(__name__)

# what zai-org/GLM-5.3-Flash's generation_config.json declares, for a checkpoint whose file is
# not at hand
DEFAULT_SAMPLING = MappingProxyType({"temperature": 1.0, "top_p": 0.95})
# The quantized checkpoint format this loader reads itself: fp8 block-scale (dense
# weights dequantized on load, routed experts fp8-resident).
QUANT_METHODS = ("fp8",)
# What the image and video processors read, besides the tokenizer's files
PROCESSOR_FILES = ["config.json", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"]
# the vision tower's node, and the walk a prompt with images or videos prefills on
VISION = vision_encoder()
VISION_WALK = media_walk_name([VISION])
NAME = "GLM-5.3-Flash"


class Glm5NextModel(ByteLevelTextOutput, Model):
    """GLM-5.3-Flash: 320B hybrid KDA/MLA MoE causal LM, text, image and video in / text out.

    A text prompt prefills on ``prefill``. A prompt with images or videos runs ``prefill_vision``: the
    ``vision_encoder`` node encodes every attachment, and the LLM prefills the whole prompt as one row with the
    tower's rows in place of its ``<|image|>`` pads (the VLM scaffold's media walk, `mstar.model.multimodal`).
    """

    DECODE_LOOP = "decode_loop"
    # the conductor builds the fused-MoE align op before spawning the workers
    prebuild_fused_moe = True
    # the checkpoint's sampling defaults, under whatever a request sets (set by
    # `__init__`; a model built without it takes the published recipe)
    sampling_defaults: Mapping[str, object] = DEFAULT_SAMPLING
    # the media walk's layout, which process_prompt sets
    INTERNAL_KWARGS = (MEDIA_LAYOUT,)
    # the ViT, and the image and video intakes that feed it; None and () serve text only
    vision_config: Glm5NextVisionConfig | None = None
    media: tuple[MediaIntake, ...] = ()

    def __init__(
        self,
        model_path_hf: str,
        cache_dir: str | None = None,
        **kwargs,
    ):
        self.cache_dir = cache_dir
        checkpoint_path = kwargs.get("checkpoint_path")
        self.model_path_hf = checkpoint_path or model_path_hf
        self._config_variant = kwargs.get("config_variant", "full")
        if self._config_variant == "reduced":
            self.config = Glm5NextModelConfig.reduced()
        elif self._config_variant == "reduced_fp8":
            self.config = Glm5NextModelConfig.reduced_fp8()
        else:
            self.config = Glm5NextModelConfig()
        if "num_hidden_layers" in kwargs:
            # serve the checkpoint's first N text layers, as glm52 can: a whole-path run on fewer GPUs
            self.config = self._first_layers(kwargs["num_hidden_layers"], kwargs.get("mtp_num_draft_tokens", 0))
        if kwargs.get("dsa_long_context", False):
            # rather than serve a long context densely
            raise NotImplementedError(
                "dsa_long_context needs the k-pool DSA path, which this build does not serve; "
                "serve within index_topk (2048), where dense MLA is exact DSA"
            )
        if "moe_quant_kernel" in kwargs:
            self.config.moe_quant_kernel = str(kwargs["moe_quant_kernel"])
        if "mtp_num_draft_tokens" in kwargs:
            k = kwargs["mtp_num_draft_tokens"]
            # the cache rows are max_seq_len * (k + 1), and a prompt leaves two verify blocks of
            # index_topk free: k must leave room for both
            if (isinstance(k, bool) or not isinstance(k, int) or k < 0
                    or self.config.index_topk - 2 * (k + 1) < 1):
                raise ValueError(
                    f"mtp_num_draft_tokens must be an integer from 0 (off) to "
                    f"{(self.config.index_topk - 3) // 2}, got {k!r}")
            self.config.mtp_num_draft_tokens = k
        if "prefill_graphs" in kwargs:
            # bool("false") is True
            if not isinstance(kwargs["prefill_graphs"], bool):
                raise ValueError(f"prefill_graphs must be true or false, got {kwargs['prefill_graphs']!r}")
            self.config.prefill_graphs = kwargs["prefill_graphs"]
        # an override of the submodule's batch sizes, which **kwargs would otherwise swallow
        if kwargs.get("prefill_capture_batch_sizes") is not None:
            self.config.prefill_capture_batch_sizes = capture_ladder(
                "prefill_capture_batch_sizes", kwargs["prefill_capture_batch_sizes"])
        # Requests that may hold KDA state at once (the decode batch cap). The
        # pool holds one more slot, its sink; a serve YAML sets the pool's
        # size, sink included, under ``resources: kda_state: {max_slots: N}``.
        self.kda_max_requests = int(kwargs.get("kda_max_requests", 32))
        # the KDA conv tail's dtype, which must match the projections' (bf16 at serve; CPU
        # tests pass fp32)
        self.kda_conv_dtype = kwargs.get("kda_conv_dtype", torch.bfloat16)
        # "byte" maps UTF-8 bytes to token ids for reduced serve (no HF IO).
        self._tokenizer_mode = kwargs.get("tokenizer_mode", "hf")
        self._tokenizer = None
        self._submodule_cache: dict[str, NodeSubmodule | None] = {}
        self.sampling_defaults = sampling_defaults(
            generation_config_dir(self.model_path_hf, cache_dir), DEFAULT_SAMPLING)
        # Image and video input, which a deployment turns on with `vision: true` and a vision_encoder node; off,
        # the model serves text only, as a config written before it did keeps doing.
        vision = kwargs.get("vision", False)
        if not isinstance(vision, bool):
            raise ValueError(f"vision must be true or false, got {vision!r}")
        if vision:
            # pinned to the checkpoint like the text config; the vision node checks its config.json
            self.vision_config = (
                Glm5NextVisionConfig() if self._config_variant == "full"
                else Glm5NextVisionConfig.reduced(self.config.hidden_size)
            )
            # images and videos share the pad: a video fills one run per frame group
            pad = self.vision_config.image_token_id
            self.media = (
                MediaIntake("image", VISION, pad, self._image_intake),
                MediaIntake(VIDEO, VISION, pad, self._video_intake, runs=self._video_runs),
            )
        # The most tokens one image, and one whole video, is resized to: the processors' own budgets (8000 and
        # 240000) unless the deployment sets less, as one whose context window is shorter than those does.
        self._media_budgets: dict[str, int] = {}
        for modality, key in (("image", "max_image_tokens"), (VIDEO, "max_video_tokens")):
            budget = kwargs.get(key)
            if budget is None:
                continue
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 16:
                raise ValueError(f"{key} must be an integer of at least 16 (the processors' floor), got {budget!r}")
            self._media_budgets[modality] = budget
        self._image_processor = None
        self._video_processor = None

    def _first_layers(self, n: int, mtp_num_draft_tokens: int) -> Glm5NextModelConfig:
        """This config cut to its first ``n`` text layers (the checkpoint's schedule up to there). The MTP layer
        follows the last of all 45, so a cut model drafts nothing."""
        cfg = self.config
        if isinstance(n, bool) or not isinstance(n, int) or not 0 < n <= cfg.num_hidden_layers:
            raise ValueError(f"num_hidden_layers must be an integer from 1 to {cfg.num_hidden_layers}, got {n!r}")
        if n < cfg.num_hidden_layers and mtp_num_draft_tokens:
            raise ValueError("MTP drafts from the layer after the last of the checkpoint's; serve all its layers")
        return dataclasses.replace(
            cfg, num_hidden_layers=n, layer_types=cfg.layer_types[:n], mlp_layer_types=cfg.mlp_layer_types[:n],
            indexer_types=cfg.indexer_types[:n],
        )

    @property
    def tokenizer(self):
        # loaded on first use, so byte mode never touches HF
        if self._tokenizer is None:
            self._tokenizer = load_snapshot_tokenizer(self.model_path_hf, self.cache_dir)
        return self._tokenizer

    # -------------------------------------------------------------------
    # Model ABC: KV cache config
    # -------------------------------------------------------------------

    def get_node_resources(self) -> list[NodeResourceSpec]:
        """The LLM node's five resources, and with vision the tower's ragged attention."""
        specs = self._llm_resources()
        if self.vision_config is not None:
            from mstar.model.glm5_next.vision import Glm5NextVisionEncoderSubmodule

            v = self.vision_config
            specs.append(RaggedAttentionSpec(
                resource_key=VISION_ATTN, nodes={VISION.node},
                config=RaggedAttentionConfig(
                    num_qo_heads=v.num_heads, num_kv_heads=v.num_heads, head_dim=v.head_dim,
                    max_segments_per_step=Glm5NextVisionEncoderSubmodule.max_segments(v),
                    # the tower is built bf16 (`_create_vision_submodule`) and runs outside autocast
                    dtype=torch.bfloat16,
                ),
            ))
        return specs

    def _llm_resources(self) -> list[NodeResourceSpec]:
        num_kv_layers = len(self.config.full_attn_layer_indices) + (
            1 if self.config.mtp_num_draft_tokens > 0 else 0
        )
        kda_blocks = DeltaNetGeometry(
            num_k_heads=self.config.linear_num_heads,
            num_v_heads=self.config.linear_num_heads,
            head_k_dim=self.config.linear_head_dim,
            head_v_dim=self.config.linear_head_dim,
            conv_kernel_size=self.config.linear_conv_kernel_size,
        ).to_blocks(
            conv_dtype=self.kda_conv_dtype,
            # an MTP decode step verifies k + 1 tokens per request
            speculative_tokens=self.config.mtp_num_draft_tokens,
        )
        if self.config.mtp_num_draft_tokens > 0:
            # the next step's draft seed, in the model's dtype (the KDA projections')
            kda_blocks[MTP_HIDDEN] = RecurrentBlockConfig(
                shape=(self.config.hidden_size,), dtype=self.kda_conv_dtype, per_layer=False,
            )
            kda_blocks[MTP_DRAFT] = RecurrentBlockConfig(
                shape=(1,), dtype=torch.long, per_layer=False,
            )
        return [
            KVSpec(
                resource_key=KV_CACHE,
                nodes={"LLM"},
                config=PagedKVConfig(
                    num_layers=num_kv_layers,
                    num_kv_heads=1,
                    head_dim=self.config.kv_lora_rank + self.config.mla_cache_kpe,
                    max_seq_len=self.config.kv_rows,
                    num_qo_heads=self.config.num_attention_heads,
                    layout=KVLayout.MLA,
                    kv_lora_rank=self.config.kv_lora_rank,
                    qk_rope_head_dim=self.config.mla_cache_kpe,
                    # the LLM runs outside autocast; its latents are in the trunk's dtype
                    dtype=self.kda_conv_dtype,
                ),
            ),
            AttentionSpec(
                resource_key=ATTN,
                nodes={"LLM"},
                config=AttentionConfig(
                    kv_cache=KV_CACHE,
                    backend=AttnBackend.FLASHINFER_MLA,
                    sm_scale=self.config.qk_head_dim ** -0.5,
                ),
            ),
            # min-p only where the checkpoint defaults it; elsewhere a request's
            # min_p > 0 is refused at admission
            SamplerSpec(
                resource_key=SAMPLER,
                nodes={"LLM"},
                vocab_size=self.config.vocab_size,
                enable_repetition_penalty=True,
                enable_min_p=bool(self.sampling_defaults.get("min_p")),
            ),
            RecurrentStateSpec(
                resource_key=KDA_STATE,
                nodes={"LLM"},
                config=RecurrentStateConfig(
                    num_layers=len(self.config.kda_layer_indices),
                    blocks=kda_blocks,
                    max_slots=self.kda_max_requests + 1,  # + the sink
                ),
            ),
            LinearAttnSpec(
                resource_key=KDA,
                nodes={"LLM"},
                config=LinearAttnConfig(
                    recurrent_state=KDA_STATE,
                    variant=LinearAttnVariant.KDA,
                    backend=LinearAttnBackend.TRITON,
                ),
            ),
        ]

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        return {KV_CACHE: {"main": KVLabel(growth=(("decode", "decode_loop"),))}}

    def get_request_resource_configs(
        self, input_modalities: list[str], output_modalities: list[str], model_kwargs: dict,
    ) -> dict[str, ResourceReqConfig]:
        del input_modalities, output_modalities
        model_kwargs = normalize_generation_kwargs(model_kwargs)
        params = {
            **self.sampling_defaults,
            **{k: model_kwargs[k] for k in SAMPLING_KEYS if k in model_kwargs},
        }
        if self.config.mtp_num_draft_tokens > 0 and "temperature" not in model_kwargs:
            # MTP verifies greedily: a request that names no temperature gets 0, and an
            # explicit one > 0 is refused in process_prompt
            params["temperature"] = 0.0
        return {SAMPLER: SamplingReqConfig(**params)}

    # -------------------------------------------------------------------
    # Model ABC: graph walk definitions
    # -------------------------------------------------------------------

    def get_graph_walk_graphs(self) -> dict[str, GraphSection]:
        # MTP keeps this graph: the draft seed lives in the request's KDA slot, and a
        # verify step's tokens leave on new_token like a decode step's
        def first_token() -> GraphEdge:
            return GraphEdge(
                next_node=EMIT_TO_CLIENT,
                name="new_token",
                output_modality="text",
                conductor_new_token=True,
                persist=True,
            )

        prefill = GraphNode(name="LLM", input_names=["text_inputs"], outputs=[first_token()])
        walks: dict[str, GraphSection] = {"prefill": prefill}
        if self.vision_config is not None:
            # the tower, then the LLM over the whole prompt with its rows at the pads
            walks[VISION_WALK] = Sequential([
                GraphNode(
                    name=VISION.node, input_names=list(VISION.inputs),
                    outputs=[GraphEdge(next_node="LLM", name=VISION.output)],
                ),
                GraphNode(name="LLM", input_names=["text_inputs", VISION.output], outputs=[first_token()]),
            ])

        walks["decode"] = Loop(
            name="decode_loop",
            section=GraphNode(
                name="LLM",
                input_names=["text_inputs"],
                outputs=[
                    GraphEdge(
                        next_node="LLM",
                        name="text_inputs",
                    ),
                    GraphEdge(
                        next_node=EMIT_TO_CLIENT,
                        name="new_token",
                        output_modality="text",
                    ),
                ],
            ),
            # Runaway guard; the per-request budget lives in check_stop.
            max_iters=self.max_decode_steps(),
            outputs=[],
        )
        return walks

    # -------------------------------------------------------------------
    # Model ABC: walk plan

    def walk_plan(
        self,
        partition_name: str,
        input_modalities: list[str],
        output_modalities: list[str],
        input_signals: dict[str, list[TensorPointerInfo]],
        model_kwargs: dict,
    ) -> list[WalkStep]:
        # one prefill over the prompt, then decode until the stop check ends it
        layout = model_kwargs.get(MEDIA_LAYOUT) or {}
        if layout.get("output"):
            prefill = WalkStep(VISION_WALK, step_metadata={MEDIA_LAYOUT: layout, FINAL_PREFILL: True})
        elif any(input_signals.get(name) for name in VISION.inputs):
            # a text prefill would drop them; process_prompt always sets the layout, so a 500
            raise RuntimeError(f"{NAME} got {list(VISION.inputs)} with no media layout to place them by")
        else:
            prefill = WalkStep("prefill", step_metadata={FINAL_PREFILL: True})
        return [prefill, WalkStep("decode", bind={"text_inputs": "new_token"})]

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
    ) -> NameToTensorList | ProcessPromptOutput:
        has_media = any(m != TEXT for m in input_modalities)
        if prompt is None and not has_media:
            # here, where it reaches the client as a 400, not in the conductor, where the request would hang
            raise ValueError(f"{NAME} got a request with no text and no attachments; send a prompt")
        # the conductor reads these kwargs; read here first, a bad one is the
        # client's 400 before the request reaches any rank
        kwargs = normalize_generation_kwargs(kwargs)
        sampling = self.get_request_resource_configs([], [], kwargs)[SAMPLER]
        self.get_max_output_tokens(**kwargs)
        if kwargs.get("return_logprobs"):
            # the sampler configs carry none, which the conductor refuses too
            raise ValueError("GLM-5.3 does not report logprobs; leave return_logprobs unset")

        if self.config.mtp_num_draft_tokens > 0:
            # MTP verifies by argmax; refused here, it is the client's 400 rather than a
            # worker's 500
            if sampling.temperature != 0 or sampling.repetition_penalty != 1:
                raise ValueError(
                    f"MTP drafting is greedy only (temperature={sampling.temperature}, "
                    f"repetition_penalty={sampling.repetition_penalty}); serve with mtp_num_draft_tokens: 0"
                )

        prompt_in = None
        if has_media:
            if not self.media:
                # the data worker refuses attachments first (`max_input_files`)
                raise ValueError(f"{NAME} is served text only here (vision: false); send text")
            prompt_in = media_intake(
                NAME, self.media, lambda parts, raw: self._media_prompt_ids(parts, raw, kwargs),
                prompt, input_modalities, tensors, kwargs.get("prompt_parts"), kwargs.get("input_metadata"),
            )
            input_ids = prompt_in.pads.ids
        elif self._tokenizer_mode == "byte":
            # Reduced serve maps UTF-8 bytes directly to token ids, avoiding HF IO.
            vocab = self.config.vocab_size
            byte_ids = [min(b, vocab - 1) for b in prompt.encode("utf-8")] or [0]
            input_ids = torch.tensor(byte_ids, dtype=torch.long)
        elif getattr(self.tokenizer, "chat_template", None):
            input_ids = self._render_chat(prompt, kwargs.get("prompt_parts"))
        else:
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0]

        # Decode runs at least one step, and one more may already be scheduled
        # when it stops, so the prompt leaves two steps' tokens of index_topk
        # free (an MTP step keeps k + 1). A ValueError here reaches the client
        # as a 400.
        limit = self.config.index_topk - 2 * (self.config.mtp_num_draft_tokens + 1)
        if input_ids.numel() > limit:
            media = ""
            if prompt_in is not None:
                media = (
                    f", {sum(prompt_in.pads.tokens)} of them image and video pads; send fewer or smaller images or "
                    "a shorter video, or serve with a lower max_image_tokens or max_video_tokens"
                )
            raise ValueError(
                f"prompt is {input_ids.numel()} tokens; GLM-5.3-Flash is served "
                f"with at most {limit}{media}"
            )
        n = input_ids.numel()
        # a decode step writes one row, or under MTP its whole verify block (the rejected
        # drafts stay as holes), so the KV pool sizes a request at its worst case
        block = self.config.mtp_num_draft_tokens + 1
        budget = kwargs.get("max_output_tokens")
        if block > 1 and budget is not None:
            # MTP decode stops two blocks short of the window (_mtp_check_stop), so a max_tokens
            # past that is refused here rather than cut short
            room = self.config.index_topk - 2 * block + 1 - n
            if budget > room:
                raise ValueError(
                    f"max_tokens={budget} after a {n}-token prompt: GLM-5.3-Flash with MTP "
                    f"emits at most {room} tokens after it"
                )
        if prompt_in is not None:
            return self._media_prompt_output(prompt_in, tensors, block)
        layout = LabelLayout(spans=(Span("ids", "prefill", n, n, "text_inputs"),), growth=(("decode_loop", block),))
        return ProcessPromptOutput(
            {"text_inputs": [input_ids.to(torch.long)]}, {"kv_layout": {KV_CACHE: {"main": layout}}},
        )

    def _media_prompt_output(
        self, prompt_in: MediaPrompt, tensors: NameToTensorList | None, block: int,
    ) -> ProcessPromptOutput:
        """A media prompt's ids, the tower's inputs and the ``MEDIA_LAYOUT`` that places its rows. The whole prompt
        is the one step of the vision walk: an ``ids`` span for the text around each run of pads and a ``rows``
        span for the run, none of them keyed (the label keeps no prefix keys)."""
        layout = media_layout(prompt_in.pads)
        n = int(prompt_in.pads.ids.numel())
        spans, end = [], 0
        for offset, tokens in zip(layout["offset"], layout["tokens"], strict=True):
            if offset > end:
                spans.append(Span("ids", VISION_WALK, offset - end, offset - end, "text_inputs"))
            spans.append(Span("rows", VISION_WALK, tokens, tokens, "text_inputs"))
            end = offset + tokens
        if n > end:
            spans.append(Span("ids", VISION_WALK, n - end, n - end, "text_inputs"))
        # one row writes the whole prompt
        spans[1:] = [span._replace(opens_step=False) for span in spans[1:]]
        kv = LabelLayout(spans=tuple(spans), growth=(("decode_loop", block),), keyed_spans=0)
        # the raw attachments are spent once prepared: don't hold them for the request's life
        spent = {f"{m.modality}_inputs": [] for m in self.media if (tensors or {}).get(f"{m.modality}_inputs")}
        return ProcessPromptOutput(
            {"text_inputs": [prompt_in.pads.ids.to(torch.long)], **spent, **prompt_in.inputs},
            {MEDIA_LAYOUT: layout, "kv_layout": {KV_CACHE: {"main": kv}}},
        )

    def _media_prompt_ids(
        self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], kwargs: dict,
    ) -> torch.Tensor:
        """The chat through the checkpoint's template, each attachment as its content item (an image's
        ``<|begin_of_image|><|image|><|end_of_image|>``), and each video's ``<|video|>`` written out as its frame
        groups, as ``Glm5NextProcessor`` writes them: an ``<|image|>`` per group, which intake expands."""
        from mstar.model.glm5_next.vision import frame_group_timestamps, video_frames_text

        metadata = (kwargs.get("input_metadata") or {}).get("video_inputs") or []
        videos = raw.get(VIDEO, [])
        if len(metadata) != len(videos):
            raise ValueError(
                f"{NAME} got {len(videos)} videos but sampling metadata for {len(metadata)}; videos must come "
                "through `load_video`"
            )
        try:
            text = self.tokenizer.apply_chat_template(
                messages_from_parts(parts), tokenize=False, add_generation_prompt=True,
            )
        except TemplateError as exc:
            # a chat the template refuses is the client's to fix: a 400, not a 500
            raise ValueError(f"GLM-5.3's chat template refused the chat: {exc}") from exc
        if videos:
            pieces = text.split("<|video|>")
            if len(pieces) != len(videos) + 1:
                raise ValueError(
                    f"the rendered prompt has {len(pieces) - 1} video placeholders for {len(videos)} videos")
            text = pieces[0]
            for video, meta, after in zip(videos, metadata, pieces[1:], strict=True):
                times = frame_group_timestamps(meta["frames_indices"], meta.get("fps"), self._video_runs(video, meta))
                text += video_frames_text(times, "<|image|>") + after
        return torch.tensor(encode_ids(self.tokenizer, text), dtype=torch.long)

    # -------------------------------------------------------------------
    # Media intake
    # -------------------------------------------------------------------

    def _snapshot_dir(self) -> str:
        from mstar.utils.hf_snapshot import resolve_snapshot_dir

        return str(resolve_snapshot_dir(self.model_path_hf, self.cache_dir, allow_patterns=PROCESSOR_FILES))

    @property
    def image_processor(self):
        """The checkpoint's ``Glm5NextImageProcessor``, loaded on the first image."""
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            self._image_processor = AutoImageProcessor.from_pretrained(self._snapshot_dir())
        return self._image_processor

    @property
    def video_processor(self):
        """The checkpoint's ``Glm5NextVideoProcessor``, loaded on the first video. The tower normalizes video
        patches with the image processor's settings, so the two must agree."""
        if self._video_processor is None:
            from transformers import AutoVideoProcessor

            video = AutoVideoProcessor.from_pretrained(self._snapshot_dir())
            image = self.image_processor
            for name in ("rescale_factor", "image_mean", "image_std", "temporal_patch_size", "patch_size"):
                if getattr(video, name) != getattr(image, name):
                    raise ValueError(f"{NAME}'s image and video processors disagree on {name}")
            self._video_processor = video
        return self._video_processor

    def max_input_files(self) -> dict[str, int]:
        # an attachment no intake takes, refused before any file is decoded
        taken = {m.modality for m in self.media}
        return {m: 0 for m in ("image", "audio", VIDEO) if m not in taken}

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        """The decoded RGB image, left uint8 ``(C, H, W)`` for the processor (the base class's floats would only
        be turned back into bytes)."""
        return TensorAndMetadata(read_image(filepath, rgb=True).to(device))

    def load_video(self, filepath: str, device: str) -> TensorAndMetadata:
        """Only the frames the checkpoint's video processor samples (2 per second), on the host."""
        from mstar.model.qwen3_5.video import sample_video

        video = sample_video(filepath, self.video_processor, name=NAME)
        return TensorAndMetadata(data=video.frames, metadata=video.metadata)

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        """Resized, padded and patchified by the checkpoint's processor, left as bytes: the vision node rescales
        and normalizes them on the device."""
        out = self.image_processor(
            images=[as_uint8_chw(image, truncate=True).permute(1, 2, 0).numpy()], return_tensors="pt",
            do_rescale=False, do_normalize=False,
            # inferred, a 1, 3 or 4 px tall image would be read as channels first
            input_data_format="channels_last",
            **self._budget("image"),
        )
        grid = out["image_grid_thw"][0]
        merge = self.vision_config.spatial_merge_size
        return PreparedMedia({"pixel_values": out["pixel_values"]}, [int(grid.prod()) // merge ** 2], [grid])

    def _budget(self, modality: str) -> dict[str, int]:
        """The processor kwarg that caps an attachment's tokens, when the deployment sets one; the video processor
        names its whole-video budget as the image processor does."""
        budget = self._media_budgets.get(modality)
        return {} if budget is None else {"max_image_tokens": budget}

    def _video_runs(self, video: torch.Tensor, metadata: dict) -> int:
        """A video's runs of pads: one per frame group of ``temporal_patch_size`` sampled frames."""
        frames = len(metadata["frames_indices"])
        if frames == 0:
            # `load_video` refuses such a video first (`sample_video`)
            raise ValueError(
                f"{NAME} got a video with no sampled frame; one under {1 / self.video_processor.fps:g} s has none")
        t = self.vision_config.temporal_patch_size
        return (frames + t - 1) // t

    def _video_intake(self, frames: torch.Tensor, metadata: dict) -> PreparedMedia:
        """Each frame group is placed like a one-frame image."""
        from transformers.video_utils import VideoMetadata

        out = self.video_processor(
            videos=[frames.cpu()], video_metadata=[VideoMetadata(**metadata)],
            # sampled already, by `load_video`
            do_sample_frames=False,
            # bytes, normalized on the device as images are
            do_rescale=False, do_normalize=False, return_tensors="pt",
            **self._budget(VIDEO),
        )
        t, h, w = (int(n) for n in out["video_grid_thw"][0])
        if t != self._video_runs(frames, metadata):
            raise ValueError(f"the video grid has {t} frame groups for {len(metadata['frames_indices'])} frames")
        merge = self.vision_config.spatial_merge_size
        group = torch.tensor([1, h, w])
        return PreparedMedia({"pixel_values": out["pixel_values_videos"]}, [h * w // merge ** 2] * t, [group] * t)

    def _render_chat(self, prompt: str, prompt_parts: list[PromptPart] | None) -> torch.Tensor:
        """The chat's turns, each in its own role, through the checkpoint's template, which
        adds ``[gMASK]<sop>`` and opens the assistant turn. An entrypoint with no messages
        sends the prompt as one user turn."""
        parts = prompt_parts or [PromptPart(modality=TEXT, text=prompt, role="user")]
        messages = [
            {"role": turn.role,
             "content": "\n".join(p.text or "" for p in turn.parts if p.modality == TEXT)}
            for turn in chat_turns(parts)
        ]
        try:
            input_ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                # transformers 5.x defaults return_dict=True (a BatchEncoding);
                # keep the bare-tensor return so [0] selects the row
                return_dict=False,
            )
        except TemplateError as exc:
            # a chat the template refuses is the client's to fix: a 400, not a 500
            raise ValueError(f"GLM-5.3's chat template refused the chat: {exc}") from exc
        return input_ids[0]

    def max_decode_steps(self) -> int:
        """Decode iterations a one-token prompt can run before its context
        reaches index_topk or its cache rows reach kv_rows (an MTP step stores
        k + 1); check_stop stops every request before either."""
        cfg = self.config
        return min(cfg.index_topk - 1, (cfg.kv_rows - 1) // (cfg.mtp_num_draft_tokens + 1))

    def get_max_output_tokens(self, **model_kwargs):
        # A request that names none runs as far as the decode loop can (under MTP the cache
        # rows bind first), and the conductor fits it to the room its prompt leaves. One that
        # names more than index_topk, which a one-token prompt's window holds, is refused by
        # the conductor: its decode loop cap is past max_iters.
        budget = normalize_generation_kwargs(model_kwargs).get("max_output_tokens", self.config.max_output_tokens)
        if budget is None:
            return min(self.config.index_topk, self.max_decode_steps() + 1)
        return budget

    def request_kwargs(self) -> frozenset[str]:
        return frozenset({"max_output_tokens", *SAMPLING_KEYS})

    # -------------------------------------------------------------------
    # Model ABC: postprocess
    # -------------------------------------------------------------------

    def postprocess(
        self,
        output: torch.Tensor,
        modality: str,
        **kwargs,
    ) -> bytes:
        if modality == "text":
            return super().postprocess(output, modality, **kwargs)
        raise ValueError(f"Unsupported modality for GLM-5.3-Flash: {modality!r}")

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
        """The dtypes the LLM is built and loaded in (bf16, with the params the
        checkpoint stores fp32 re-widened), without autocast: the KDA conv and
        delta rule, the router and mHC run in fp32 on purpose. No load cast also
        keeps the KDA projections views into their fused weight."""
        del node_name
        return NodePrecision(None)

    def get_submodule(
        self, node_name: str, device: str = "cpu", tp_group=None,
        precision: NodePrecision = NodePrecision(None),
    ) -> NodeSubmodule | None:
        if node_name in self._submodule_cache:
            return self._submodule_cache[node_name]
        submodule = self._create_submodule(
            # bf16: the node's policy keeps its build dtypes, so its param dtype is None
            node_name, device, tp_group=tp_group, dtype=precision.param_dtype or torch.bfloat16,
        )
        self._submodule_cache[node_name] = submodule
        return submodule

    def _create_submodule(
        self,
        node_name: str,
        device: str,
        tp_group=None,
        dtype: torch.dtype | None = None,
    ) -> NodeSubmodule | None:
        if node_name not in ("LLM", VISION.node):
            return None

        source = self._resolve_checkpoint()
        if source is None:
            logger.info(
                "Glm5NextModel: no checkpoint resolved for node %r — dummy "
                "mode (None).", node_name,
            )
            return None

        if node_name == VISION.node:
            return self._create_vision_submodule(source, device, dtype)

        self._maybe_apply_checkpoint_quant_config(source)

        from mstar.model.glm5_next.components.causal_lm import Glm5NextForCausalLM
        from mstar.model.glm5_next.submodules import Glm5NextLLMSubmodule

        # built on meta, so nothing is allocated before to_empty; load_weights re-widens the
        # fp32 params (restore_fp32_params)
        with torch.device("meta"):
            language_model = Glm5NextForCausalLM(self.config, comm_group=tp_group)
        if dtype is not None:
            language_model = language_model.to(dtype)
        language_model.to_empty(device=device)
        self._load_checkpoint(language_model, source, device, tp_group)
        process_weights_after_loading(language_model, torch.device(device))
        language_model.eval()
        # The declared conv-tail dtype must match the loaded projections.
        self.kda_conv_dtype = language_model.kda_conv_dtype()

        logger.info("Successfully loaded GLM-5.3-Flash submodule for %s", node_name)
        return Glm5NextLLMSubmodule(
            language_model=language_model, config=self.config,
            media=VISION if self.vision_config is not None else None)

    def _create_vision_submodule(
        self, source: str, device: str, dtype: torch.dtype | None,
    ) -> NodeSubmodule:
        """The ViT and projector, bf16 in the checkpoint (never fp8), on this node's one GPU."""
        from mstar.model.glm5_next.components.vision import Glm5NextVisionModel
        from mstar.model.glm5_next.vision import Glm5NextVisionEncoderSubmodule
        from mstar.model.glm5_next.weight_loader import VISION_PREFIX
        from mstar.model.loader.iterators import iter_safetensors_shards

        if self.vision_config is None:
            raise ValueError(
                f"{NAME} is served text only (vision: false), but the deployment places a {VISION.node} node; "
                "drop it from `node_groups`"
            )
        config_file = Path(source) / "config.json"
        if config_file.is_file() and self._config_variant == "full":
            on_disk = Glm5NextVisionConfig.from_hf_config(json.loads(config_file.read_text()))
            if on_disk != self.vision_config:
                raise ValueError(f"{config_file} does not hold GLM-5.3-Flash's vision tower: {on_disk}")
        dtype = dtype or torch.bfloat16
        with torch.device("meta"):
            tower = Glm5NextVisionModel(self.vision_config)
        # the rope's frequencies are recomputed in fp32 on the device (`VisionRotaryEmbedding(keep_fp32=True)`)
        tower = tower.to(dtype).to_empty(device=device)
        weights = iter_safetensors_shards(source, device=device, prefix=VISION_PREFIX, quant_methods=QUANT_METHODS)
        loaded = tower.load_weights(weights, VISION_PREFIX)
        missing = sorted({name for name, _ in tower.named_parameters()} - loaded)
        if missing:
            raise RuntimeError(f"{source} has no weights for {len(missing)} vision parameters, e.g. {missing[:3]}")
        tower.requires_grad_(False).eval()
        logger.info("Loaded GLM-5.3-Flash's vision tower onto %s", device)
        normalizer = BytePatchNormalizer.from_processor(self.image_processor).to(device)
        return Glm5NextVisionEncoderSubmodule(tower, self.vision_config, VISION.output, normalizer)

    def _load_checkpoint(self, language_model, source: str, device, tp_group) -> None:
        """Load weights, taking the sliced TP fast read path when possible."""
        from mstar.model.glm5_next.weight_loader import build_glm5_next_read_plan
        from mstar.model.loader import load_weights
        from mstar.model.loader.iterators import iter_safetensors_shards

        index_file = Path(source) / "model.safetensors.index.json"
        if not index_file.is_file():
            check_loaded(
                language_model, load_weights(language_model, source, device=device, quant_methods=QUANT_METHODS),
                source,
            )
            return

        with open(index_file) as f:
            checkpoint_keys = list(json.load(f)["weight_map"])
        tp_rank = tp_group.rank if tp_group is not None else 0
        tp_size = tp_group.world_size if tp_group is not None else 1
        keys, specs = build_glm5_next_read_plan(
            checkpoint_keys, self.config, tp_rank, tp_size,
            load_mtp=language_model.mtp is not None,
        )
        logger.info(
            "Glm5NextModel fast read plan: %d/%d keys, %d sliced (tp %d/%d)",
            len(keys), len(checkpoint_keys), len(specs), tp_rank, tp_size,
        )
        weights = iter_safetensors_shards(
            source, device=device, keys=keys, slice_spec=specs.get, quant_methods=QUANT_METHODS,
        )
        check_loaded(language_model, language_model.load_weights(weights), source)

    def _maybe_apply_checkpoint_quant_config(self, source: str) -> None:
        """Adopt the checkpoint's fp8-block quant config from its config.json."""
        if self.config.quantization_config is not None:
            return
        quant = read_fp8_block_quant_config(source)
        if quant is not None:
            logger.info(
                "Glm5NextModel: fp8 %s checkpoint (block %s) — dense dequant on "
                "load, routed experts fp8-resident=%s.",
                quant.fmt, quant.weight_block_size, self.config.moe_fp8_resident,
            )
            self.config.quantization_config = quant

    def _resolve_checkpoint(self) -> str | None:
        return resolve_checkpoint(self.model_path_hf, self.cache_dir)
