"""Thinking Machines' Inkling 2 Mini: a looped mixture-of-experts language model. With ``vision: true`` an
image encoder supplies the embeddings for the prompt's image slots. The reply is text in either case.

24 stored decoder layers, the middle 12 run three times a token, 48 visits in all (see `config`).
Dense weights run in bf16; the checkpoint's NVFP4 and MXFP8 routed experts stay packed in their native
formats — on Blackwell they quantize their activations as the checkpoint requires, and on Hopper they run
Humming on bf16 activations (`weight_loader`, `Inkling2Experts`).

State, per request:

- ``KV_CACHE``: k and v of every visit, read through an `Attend` with a per-query distance bias and
  sinks, causally by the 8 full-attention visits and through a 1024-token window by the 40
  sliding-window ones. One pool keeps every token of the first and a window of the second.
- ``SCONV``: each visit's four short-convolution inputs (key, value, after attention, after the
  MLP) by position, a ring a row that holds a verify block and the taps before it (`ShortConv`),
  which the convolution kernels read and write in place. A prompt step's kernels also write the
  rings of the prefix snapshots it keeps (`ShortConv.writes_snapshots`, `short_conv_address`), so a
  prefix hit restores the ring as a cold run left it at the hit's boundary.

A prompt (text or images) is keyed for the prefix cache, its replies too where nothing drafts. A drafting
deployment's keys stop at the prompt, since a verify step's entries past what it keeps are gone only at the next admit.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from mstar.engine.precision import NodePrecision
from mstar.engine.state import (
    Array,
    Attend,
    Bidirectional,
    Block,
    Causal,
    DraftBlock,
    Entry,
    KVEntry,
    Layout,
    Positions,
    Read,
    Sampler,
    ShortConv,
    Span,
    TensorType,
    Value,
    Window,
)
from mstar.model.base import KVLabel, LabelLayout, PrefixKeys, ProcessPromptOutput, TensorAndMetadata
from mstar.model.inkling2.components.dspark import (
    DRAFT_ATTN_FULL,
    DRAFT_ATTN_SWA,
    DRAFT_KV,
    DRAFT_RNN,
    Inkling2DSpark,
    Inkling2DSparkConfig,
)
from mstar.model.inkling2.config import (
    ATTN_FULL,
    ATTN_SWA,
    KV_CACHE,
    SAMPLER,
    SCONV,
    SHORT_CONV,
    VISION_ATTN,
    VISION_TOKENS,
    Inkling2Config,
)
from mstar.model.inkling2.prompt import IMAGE_SLOT_ID, InklingPrompt
from mstar.model.keys import MIXED, PREFILL_TEXT
from mstar.model.media_limits import read_image
from mstar.model.multimodal import (
    PromptPart,
    as_uint8_chw,
    media_encoders,
    media_walk_name,
    media_walk_names,
    messages_from_parts,
    vision_encoder,
)
from mstar.model.multimodal_decoder import MediaIntake, MultimodalDecoderModel, PreparedMedia
from mstar.model.submodule_base import ChunkingPolicy, NodeSubmodule

logger = logging.getLogger(__name__)

# fp32 in the reference, and fp32 here: the attention residuals' queries and the message queries (fp32 in
# the checkpoint) and their scaled copies, plus the experts' fp32 score bias, NVFP4 scales, and unit output scales.
# The message gates' output projections are bf16 in the checkpoint, and their bf16 GEMMs accumulate in fp32.
_FP32_MODULES = (
    "*.attention_input", "*.mlp_input", "*.final_input", "*.message_input",
    "*.experts.gate_bias", "*.experts.*_amax", "*.experts.*_denominator", "*.experts.ones",
)
_DRAFTER_FP32_MODULES = ("*.rnn_bias", "*.rope_inv_freq")
_VISION_FP32_MODULES = ("*rotary.inv_freq",)
_MAX_IMAGES_PER_STEP = 64
VISION = vision_encoder()


class Inkling2Model(MultimodalDecoderModel):
    NAME = "Inkling 2"
    METADATA_FILES = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "processor_config.json",
        # the unembedding's output precision (`Inkling2Config.from_hf`)
        "hf_quant_config.json",
    )

    def __init__(
        self, model_path_hf: str, cache_dir: str | None = None,
        draft: dict[str, Any] | None = None, vision: bool = False, **kwargs: Any,
    ):
        super().__init__(model_path_hf, cache_dir)
        config = Inkling2Config.from_hf(self.local_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_dir, cache_dir=cache_dir)
        self.prompt = InklingPrompt.from_tokenizer(self.tokenizer)
        # a chat turn ends on the tokenizer's eos, which config.json may not name
        eos = self.tokenizer.eos_token_id
        if eos is not None and eos not in config.stop_token_ids:
            config = replace(config, stop_token_ids=(*config.stop_token_ids, eos))
        logger.info("Inkling 2: %s logits (hf_quant_config.json)", "fp32" if config.unembed_fp32 else "bf16")
        self.config = config
        self._drafter = dspark_drafter(draft, self.local_dir, config)
        self._k = 0 if self._drafter is None else self._drafter.k
        # `auto` plans each verify step while the last one runs where the engine can (`Qwen3Model`), and is faster with
        # the same acceptance
        mode = "synchronous" if draft is None else draft.get("mode", "auto")
        if mode not in ("synchronous", "asynchronous", "auto"):
            raise ValueError(f"draft.mode: 'synchronous', 'asynchronous' or 'auto', got {mode!r}")
        self.asynchronous, self.auto = mode != "synchronous", mode == "auto"
        if not isinstance(vision, bool):
            raise ValueError("Inkling 2's vision setting must be a boolean")
        if vision:
            from mstar.model.inkling2.components.vision import Inkling2VisionConfig
            from mstar.model.inkling2.processing import load_image_settings

            raw = json.loads((Path(self.local_dir) / "config.json").read_text())
            self.vision_config = Inkling2VisionConfig.from_hf(raw)
            if self.vision_config.text_hidden_size != config.hidden_size:
                raise ValueError(
                    f"vision_config.text_hidden_size is {self.vision_config.text_hidden_size}, "
                    f"and the text model's hidden size {config.hidden_size}"
                )
            self._image_settings = load_image_settings(self.local_dir, self.tokenizer, self.vision_config.tile)
            self.media = (MediaIntake("image", VISION, IMAGE_SLOT_ID, self._image_intake),)

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        c, k = self.config, self._k
        # the read applies the output gate and the sink before its one rounding, as vLLM's kernels do
        heads = dict(q_heads=c.num_attention_heads, sinks=True, gate=True)
        # each row's ring of convolution inputs: a verify block and the taps before it, k + kernel entries
        # (`ShortConv`), to a power of two, as vLLM sizes its conv-state cache blocks
        ring = 1 << (k + c.conv_kernel_size - 1).bit_length()
        state: list[Array | Sampler] = [
            Array(
                KV_CACHE, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                entry=KVEntry(heads=c.num_key_value_heads, head_dim=c.head_dim),
                max_len=c.max_position_embeddings, positions=Positions(),
                reads={
                    ATTN_FULL: Read(mask=Causal(), op=Attend(**heads, position_bias=c.rel_extent),
                                    layers=c.full_visits),
                    ATTN_SWA: Read(mask=Window(c.sliding_window), op=Attend(**heads, position_bias=c.sliding_window),
                                   layers=c.sliding_visits),
                },
                verify_span=k + 1, lookahead=0,
            ),
            Value(
                SCONV, nodes={"LLM"}, layers=frozenset(range(c.num_visits)),
                # each KV head's columns: its key and value head, then its share of the attention and MLP streams, in
                # the compute dtype they arrive in (bf16 when served), so the ring holds them exactly at any precision
                entry=Entry({"conv": TensorType((c.num_key_value_heads, ring, c.sconv_width), dtype=None)}),
                # a prompt step's kernels write the snapshot rings too (`Inkling2ForCausalLM.step_inputs`)
                updates={SHORT_CONV: ShortConv(kernel=c.conv_kernel_size, writes_snapshots=True)},
                verify_span=k + 1,
            ),
            Sampler(
                SAMPLER, nodes={"LLM"}, vocab_size=c.unpadded_vocab_size, penalty=not k, verify=k,
                min_p=bool(self.sampling_defaults.get("min_p")),
            ),
        ]
        if self._drafter is not None:
            dc = self._drafter.config
            draft_attend = Attend(q_heads=dc.num_attention_heads)
            draft_reads: dict[str, Read] = {}
            if dc.full_layers:
                draft_reads[DRAFT_ATTN_FULL] = Read(
                    mask=Bidirectional(), op=draft_attend, layers=dc.full_layers,
                    walks=frozenset({"decode"}), scratch_only=True,
                )
            if dc.sliding_layers:
                # every block query sees the last sliding_window + block_size keys, the block's own included, as the
                # checkpoint's drafter was trained
                draft_reads[DRAFT_ATTN_SWA] = Read(
                    mask=DraftBlock(hide_last=0, window=dc.draft_sliding_window), op=draft_attend,
                    layers=dc.sliding_layers, walks=frozenset({"decode"}), scratch_only=True,
                )
            state.extend([
                Array(
                    DRAFT_KV, nodes={"LLM"}, layers=frozenset(range(dc.num_hidden_layers)),
                    entry=KVEntry(heads=dc.num_key_value_heads, head_dim=dc.head_dim),
                    # a counter: the drafter rotates its queries and keys itself, as vLLM's does (`_DraftAttention`)
                    max_len=dc.max_position_embeddings, positions=Positions(),
                    reads=draft_reads, verify_span=k + 1, lookahead=0,
                ),
                Value(
                    DRAFT_RNN, nodes={"LLM"}, layers=frozenset({0}),
                    entry=Entry({"f_rnn": TensorType((dc.hidden_size,), dtype=torch.bfloat16)}),
                    prefill_rewrites=True,
                ),
            ])
        if self.media:
            v = self.vision_config
            state.append(Array(
                VISION_TOKENS, nodes={VISION.node}, layers=frozenset(range(v.num_layers)),
                entry=KVEntry(heads=v.num_heads, head_dim=v.head_dim), max_len=0,
                reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=v.num_heads))},
            ))
        return state

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        settings: dict[str, dict[str, Any]] = {}
        if self._k:
            # the checkpoint samples at temperature 1 with no filters (generation_config.json), so its usual steps skip
            # them
            settings[DRAFT_RNN] = {"max_slots_of": KV_CACHE}
            settings[SAMPLER] = {"unfiltered_lean": True}
        if self.media:
            settings[VISION_ATTN] = {"max_segments_per_step": _MAX_IMAGES_PER_STEP}
        return settings

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        """A prompt (text or image) is cut into steps of at most `LLMSubmodule.MAX_BATCH_TOKENS` tokens; the
        convolution states and the KV carry each row from one chunk to the next."""
        from mstar.model.inkling2.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        walks = (LLMSubmodule.PREFILL_WALK, *media_walk_names(self.encoders))
        policies = [ChunkingPolicy(walks=walks, chunkable=True, max_batch_tokens=budget)]
        if not self._k:
            policies.append(ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget))
        return {"LLM": tuple(policies)}

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # a prompt (text or images) is keyed, and its replies extend the keys where nothing drafts: a verify step's
        # entries past what it keeps are gone only at the next admit, so a drafting deployment's keys stop at the
        # prompt, on both pools
        walks = (PREFILL_TEXT, *media_walk_names(self.encoders))
        label = KVLabel(growth=(("decode", "decode_loop"),),
                        keys=PrefixKeys("text_inputs", walks, growth=not self._k))
        labels = {KV_CACHE: {"main": label}}
        if self._k:
            labels[DRAFT_KV] = {"main": label}
        return labels

    def kv_layout(self, layout: dict, length: int) -> dict:
        # Text prompts use a single `ids` span; vision prompts interleave text `ids` spans with per-image `digest`
        # spans so the prefix cache keys both text and images natively, mirrored onto DRAFT_KV when drafting.
        present = media_encoders(self.encoders, layout)
        if not present:
            out = super().kv_layout(layout, length)
        else:
            walk, spans, end = media_walk_name(present), [], 0
            for idx, (offset, tokens) in enumerate(zip(layout["offset"], layout["tokens"], strict=True)):
                if offset > end:
                    spans.append(Span("ids", walk, offset - end, offset - end, "text_inputs"))
                spans.append(Span("digest", walk, tokens, tokens, ("image", idx)))
                end = offset + tokens
            if length > end:
                spans.append(Span("ids", walk, length - end, length - end, "text_inputs"))
            spans[1:] = [span._replace(opens_step=False) for span in spans[1:]]
            out = {KV_CACHE: {"main": LabelLayout(spans=tuple(spans), growth=(("decode_loop", 1),))}}
        if self._k:
            out[DRAFT_KV] = out[KV_CACHE]
        return out

    def process_prompt(self, *args: Any, **kwargs: Any) -> ProcessPromptOutput:
        out = super().process_prompt(*args, **kwargs)
        out.metadata["state_layout"][SCONV] = {"main": Layout()}
        if self._k:
            out.metadata["state_layout"][DRAFT_RNN] = {"main": Layout()}
        return out

    # -----------------------------------------------------------------------
    # Prompt
    # -----------------------------------------------------------------------

    # a chat's turns, tool fields and continuation (`InklingChatAdapter`), read by `_prompt_ids` alone
    PREPROCESS_ONLY_KWARGS = ("messages", "tools", "tool_choice", "forced_call", "parallel_tool_calls",
                              "continue_final_message")

    def request_kwargs(self) -> frozenset[str]:
        return super().request_kwargs() | {"reasoning_effort", "chat_template_kwargs", *self.PREPROCESS_ONLY_KWARGS}

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        from mstar.model.inkling2.processing import check_image_header, on_checkerboard

        check_image_header(filepath, int(self._image_settings["tile"]))
        # A transparent image is composited on the reference's checkerboard, not on white.
        return TensorAndMetadata(read_image(filepath, rgb=True, composite=on_checkerboard).to(device))

    def _image_intake(self, image: torch.Tensor, metadata: dict) -> PreparedMedia:
        """One image's tiles, bf16 as the reference hands them to the tower, and a token per tile."""
        from mstar.model.inkling2.processing import image_tiles, image_tokens

        s = self._image_settings
        height, width = image.shape[-2:]
        if height <= 0 or width <= 0:
            raise ValueError("Inkling 2 needs an image with positive height and width")
        tile = int(s["tile"])
        image_tokens(height, width, tile)
        tiles, (rows, columns) = image_tiles(as_uint8_chw(image), tile, s["mean"], s["std"], s["rescale"])
        return PreparedMedia({"pixel_values": tiles.to(torch.bfloat16)}, [rows * columns], [(1, rows, columns)])

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        """The chat's prompt (`prompt.InklingPrompt`): ``messages`` where the chat route sends them, else the
        prompt's parts as turns, with the tools, ``tool_choice``'s instruction and the thinking effort."""
        messages = kwargs.get("messages")
        if messages is not None and not isinstance(messages, list):
            raise ValueError("messages must be a list of chat messages")
        images = raw.get("image", ())
        if images:
            from mstar.model.inkling2.processing import MAX_REQUEST_IMAGE_TOKENS, image_tokens

            tile = int(self._image_settings["tile"])
            slots = 0
            for image in images:
                if image.ndim != 3:
                    raise ValueError("Inkling 2 expects an image of shape [C, H, W]")
                h, w = image.shape[1:]
                if h <= 0 or w <= 0:
                    raise ValueError("Inkling 2 needs an image with positive height and width")
                slots += image_tokens(h, w, tile)
            if slots > MAX_REQUEST_IMAGE_TOKENS:
                raise ValueError(f"Inkling 2 accepts at most {MAX_REQUEST_IMAGE_TOKENS} image tokens per request, "
                                 f"got {slots}")
        try:
            # One placeholder per image. media_intake expands each to its prepared grid's slots.
            ids = self.prompt.render(messages or messages_from_parts(parts), kwargs,
                                     image_grids=[(1, 1, 1)] * len(images))
        except RecursionError:
            # a value a client sent nested past Python's recursion: the client's to fix, as a 400
            raise ValueError("Inkling 2's prompt could not render the chat: a value nests too deeply") from None
        return torch.tensor(ids, dtype=torch.long)

    # -----------------------------------------------------------------------
    # Submodules
    # -----------------------------------------------------------------------

    def get_node_precision(self, node_name: str) -> NodePrecision:
        """bf16 weights, no autocast: each fp32 step is explicit in the layers. `_FP32_MODULES` keep the
        parameters the reference keeps in fp32, and `_VISION_FP32_MODULES` the tower's rope frequencies."""
        if node_name == VISION.node:
            return NodePrecision(torch.bfloat16, fp32_modules=_VISION_FP32_MODULES, autocast=False)
        fp32 = _FP32_MODULES + (_DRAFTER_FP32_MODULES if getattr(self, "_drafter", None) is not None else ())
        return NodePrecision(torch.bfloat16, fp32_modules=fp32 if node_name == "LLM" else (),
                             autocast=False)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if tp_group is not None and tp_group.world_size > 1:
            raise ValueError("Inkling 2 runs on one GPU: its nodes have no tensor-parallel layers yet")
        if node_name in (VISION.node, "LLM"):
            from mstar.model.inkling2.components.experts import check_device

            check_device(device)  # before downloading or reading the checkpoint
        if node_name == VISION.node and self.media:
            from mstar.model.inkling2.components.vision import Inkling2VisionTower
            from mstar.model.inkling2.submodules import VisionEncoderSubmodule
            from mstar.model.inkling2.weight_loader import load_inkling2_vision_weights

            v = self.vision_config
            tower = self._build(lambda: Inkling2VisionTower(v, VISION_TOKENS), precision, device, "model")
            load_inkling2_vision_weights(tower, self._resolve_weights(), device=device)
            tower.requires_grad_(False).eval()
            logger.info("Loaded Inkling 2 vision tower onto %s", device)
            return VisionEncoderSubmodule(tower, v, self.encoder(VISION.node).output)
        if node_name != "LLM":
            return None
        from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
        from mstar.model.inkling2.submodules import LLMSubmodule
        from mstar.model.inkling2.weight_loader import detect_expert_formats, load_inkling2_weights

        c = self.config
        weights_dir = self._resolve_weights()
        expert_formats = detect_expert_formats(weights_dir)
        model = self._build(lambda: Inkling2ForCausalLM(c, expert_formats=expert_formats), precision, device, "model")
        load_inkling2_weights(model, weights_dir, device=device)
        for layer in model.model.layers:
            layer.experts.finalize()
        model.model.finalize()
        model.requires_grad_(False).eval()
        logger.info("Loaded Inkling 2 LLM onto %s", device)
        drafter = None
        if self._drafter is not None:
            drafter = self._drafter.build(device=torch.device(device), precision=precision)
            self._drafter.load(drafter, device=torch.device(device), target=model)
            logger.info("Loaded Inkling 2 DSpark drafter (k=%d) onto %s", self._k, device)
        return LLMSubmodule(model, self.config, encoders=self.encoders, drafter=drafter, asynchronous=self.asynchronous,
                            fallback=self.auto)


def dspark_drafter(
    draft: dict[str, Any] | None, local_dir: str | Path, config: Inkling2Config,
) -> Inkling2DSpark | None:
    """The bundled DSpark drafter a deployment's ``draft`` block asks for, from the checkpoint's ``mtp_config``
    alone (no weights), or None without one."""
    if draft is None:
        return None
    if not isinstance(draft, dict):
        raise ValueError(f"draft must be a mapping, got {type(draft).__name__}")
    method = draft.get("method", "dspark")
    if method != "dspark":
        raise ValueError(f"Inkling 2 supports draft.method='dspark' only, got {method!r}")
    unknown = sorted(set(draft) - {"method", "mode"})
    if unknown:
        raise ValueError(f"Inkling 2's draft takes method and mode, got {unknown}: DSpark drafts the checkpoint's "
                         "block_size - 1 tokens a step")
    mtp = json.loads((Path(local_dir) / "config.json").read_text()).get("mtp_config")
    if mtp is None:
        raise ValueError("Inkling 2's config.json has no 'mtp_config', the DSpark drafter's")
    dspark_cfg = Inkling2DSparkConfig.from_hf(mtp, config)
    dspark_cfg.check_taps(config.num_visits)
    return Inkling2DSpark(dspark_cfg, local_dir)
