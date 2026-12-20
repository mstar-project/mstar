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

A text prompt is keyed for the prefix cache, its replies too where nothing drafts. A drafting deployment's keys stop at
the prompt, since a verify step's entries past what it keeps are gone only at the next admit.
"""

from __future__ import annotations

import hashlib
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
    TensorType,
    Value,
    Window,
)
from mstar.model.base import (
    KVLabel,
    LabelLayout,
    PrefixKeys,
    ProcessPromptOutput,
    PromptPrefixVariant,
    Span,
    TensorAndMetadata,
)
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
from mstar.model.multimodal import (
    MEDIA_LAYOUT,
    PromptPart,
    media_walk_name,
    media_walk_names,
    messages_from_parts,
    vision_encoder,
)
from mstar.model.multimodal_decoder import MediaIntake, MultimodalDecoderModel, PreparedMedia
from mstar.model.rebuild import RebuildPolicy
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
VISION = vision_encoder()


def _prepare_image(image: torch.Tensor, metadata: dict) -> PreparedMedia:
    from mstar.model.inkling2.image_processor import prepare_images

    pixels, grids = prepare_images([image])
    return PreparedMedia({"pixel_values": pixels}, [pixels.shape[0]], grids)


class Inkling2Model(MultimodalDecoderModel):
    NAME = "Inkling 2"
    image_prefix_cache = False
    METADATA_FILES = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        # the unembedding's output precision (`Inkling2Config.from_hf`)
        "hf_quant_config.json",
    )
    # planned ahead: +21-39% output tok/s over synchronous at c 1-64, same acceptance (1x B300, throughput_1k, T=1)
    DRAFT_MODE = "auto"

    def __init__(
        self, model_path_hf: str, cache_dir: str | None = None,
        draft: dict[str, Any] | None = None, vision: bool = False,
        image_prefix_cache: bool = False, **kwargs: Any,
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
        self.set_draft_mode(draft)
        if not isinstance(vision, bool):
            raise ValueError("Inkling 2's vision setting must be a boolean")
        if not isinstance(image_prefix_cache, bool) or (image_prefix_cache and not vision):
            raise ValueError("image_prefix_cache must be a boolean and requires vision to be enabled")
        self.image_prefix_cache = image_prefix_cache
        if vision:
            from mstar.model.inkling2.image_processor import PATCH_SIZE

            cfg = json.loads((Path(self.local_dir) / "config.json").read_text()).get("vision_config")
            if not isinstance(cfg, dict) or cfg.get("text_hidden_size") != config.hidden_size:
                raise ValueError("Inkling 2 needs a vision_config matching the decoder's hidden size")
            if cfg.get("native_patch_size", 0) * cfg.get("adapter_merge_size", 0) != PATCH_SIZE:
                raise ValueError(f"Inkling 2 expects {PATCH_SIZE}-pixel merged patches")
            self.vision_config = cfg
            self.media = (MediaIntake("image", VISION, IMAGE_SLOT_ID, _prepare_image),)

    # -----------------------------------------------------------------------
    # State
    # -----------------------------------------------------------------------

    def declare_state(self) -> list[Array | Sampler]:
        c, k = self.config, self._k
        # the read applies the output gate and the sink before its one rounding, as vLLM's kernels do
        heads = dict(q_heads=c.num_attention_heads, sinks=True, gate=True)
        # each row's ring of convolution inputs: a verify block and the taps before it, k + kernel entries
        # (`ShortConv`), to a power of two, as vLLM's conv_mix takes its cache blocks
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
                # Relative attention and the drafter's per-step RoPE have no fixed table at the context boundary.
                verify_span=k + 1, lookahead=0, verify_past_end=bool(k),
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
                SAMPLER, nodes={"LLM"}, vocab_size=c.unpadded_vocab_size, verify=k,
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
                    reads=draft_reads, verify_span=k + 1, lookahead=0, verify_past_end=True,
                ),
                Value(
                    DRAFT_RNN, nodes={"LLM"}, layers=frozenset({0}),
                    entry=Entry({"f_rnn": TensorType((dc.hidden_size,), dtype=torch.bfloat16)}),
                    prefill_rewrites=True,
                ),
            ])
        if self.media:
            v = self.vision_config
            v_heads = v["num_attention_heads"]
            state.append(Array(
                VISION_TOKENS, nodes={VISION.node}, layers=frozenset(range(v["num_hidden_layers"])),
                entry=KVEntry(heads=v_heads, head_dim=v["hidden_size"] // v_heads), max_len=0,
                reads={VISION_ATTN: Read(mask=Block(), op=Attend(q_heads=v_heads))},
            ))
        return state

    def kernel_settings(self) -> dict[str, dict[str, Any]]:
        if not self._k:
            return super().kernel_settings()
        # the checkpoint's requests sample at temperature 1.0 with no filters (generation_config.json), so the
        # lean unfiltered verify path serves them directly
        return {DRAFT_RNN: {"max_slots_of": KV_CACHE}, SAMPLER: {"unfiltered_lean": True}}

    def get_chunking_policies(self) -> dict[str, tuple[ChunkingPolicy, ...]]:
        """A prompt is cut into steps of at most `LLMSubmodule.MAX_BATCH_TOKENS` tokens; the convolution states and
        the KV carry each row from one chunk to the next."""
        from mstar.model.inkling2.submodules import LLMSubmodule

        budget = LLMSubmodule.MAX_BATCH_TOKENS
        walks = (LLMSubmodule.PREFILL_WALK, *media_walk_names(self.encoders))
        policies = [ChunkingPolicy(walks=walks, chunkable=True, max_batch_tokens=budget)]
        if not self._k:
            policies.append(ChunkingPolicy(walks=(MIXED,), max_batch_tokens=budget))
        return {"LLM": tuple(policies)}

    def rebuild_policies(self) -> dict[str, RebuildPolicy]:
        policies = super().rebuild_policies()
        if self.image_prefix_cache and "LLM" in policies:
            from mstar.model.inkling2.image_processor import MAX_IMAGE_TOKENS

            # A single ids span no longer gives the rebuild log a count of copied embeddings.
            policies["LLM"] = replace(
                policies["LLM"], max_copy_slots={media_walk_name(self.encoders): MAX_IMAGE_TOKENS},
            )
        return policies

    def prompt_prefix_variant(self, prompt: ProcessPromptOutput) -> PromptPrefixVariant | None:
        if not self.image_prefix_cache:
            return None
        from mstar.model.inkling2.image_processor import PATCH_SIZE

        layout = prompt.metadata[MEDIA_LAYOUT]
        images = prompt.new_input_tensors.get("pixel_values", [])
        if not layout["offset"] and not images:
            return None
        # Slot ids carry no content. Bind the suffix to all the images, including the parts
        # after a cut inside a bidirectionally encoded image. Even equal patches can have
        # different 2-D positions, and swapping two runs must change the digest.
        digest = hashlib.sha256(b"inkling2-image-v1")
        digest.update(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode())
        for pixels, n, offset, grid, output in zip(
            images, layout["tokens"], layout["offset"], layout["grid"], layout["output"], strict=True,
        ):
            if (pixels.device.type != "cpu" or pixels.dtype != torch.bfloat16
                    or pixels.shape != (n, PATCH_SIZE, PATCH_SIZE, 3) or output != VISION.output
                    or len(grid) != 3 or grid[0] != 1 or grid[1] * grid[2] != n or n <= 0 or offset < 0):
                raise ValueError("Inkling 2 image patches do not match the prompt layout")
            digest.update(memoryview(pixels.contiguous().view(torch.uint8).numpy()))
        return PromptPrefixVariant(min(layout["offset"]), digest.digest())

    def kv_labels(self) -> dict[str, dict[str, KVLabel]]:
        # a prompt is keyed, and its replies extend the keys where nothing drafts: a verify step's entries past what
        # it keeps are gone only at the next admit, so a drafting deployment's keys stop at the prompt, on both pools
        walks = (PREFILL_TEXT, *media_walk_names(self.encoders)) if self.image_prefix_cache else (PREFILL_TEXT,)
        label = KVLabel(growth=(("decode", "decode_loop"),),
                        keys=PrefixKeys("text_inputs", walks, growth=not self._k))
        labels = {KV_CACHE: {"main": label}}
        if self._k:
            labels[DRAFT_KV] = {"main": label}
        return labels

    def kv_layout(self, layout: dict, length: int) -> dict:
        # the base's, mirrored onto DRAFT_KV when drafting
        if self.image_prefix_cache and layout.get("offset"):
            # All image slots advance by one. A single span keeps the restored position equal
            # to the skipped token count even when the hit ends partway through an image.
            span = Span("ids", media_walk_name(self.encoders), length, length, "text_inputs")
            out = {KV_CACHE: {"main": LabelLayout(spans=(span,), growth=(("decode_loop", 1),))}}
        else:
            out = super().kv_layout(layout, length)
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
    PREPROCESS_ONLY_KWARGS = ("messages", "tools", "tool_choice", "parallel_tool_calls", "continue_final_message")

    def request_kwargs(self) -> frozenset[str]:
        return super().request_kwargs() | {"reasoning_effort", "chat_template_kwargs", *self.PREPROCESS_ONLY_KWARGS}

    def load_image(self, filepath: str, device: str) -> TensorAndMetadata:
        from mstar.model.inkling2.image_processor import read_image

        return TensorAndMetadata(read_image(filepath).to(device))

    def _prompt_ids(self, parts: list[PromptPart], raw: dict[str, list[torch.Tensor]], **kwargs) -> torch.Tensor:
        """The chat's prompt (`prompt.InklingPrompt`): ``messages`` where the chat route sends them, else the
        prompt's parts as turns, with the tools, ``tool_choice``'s instruction and the thinking effort."""
        messages = kwargs.get("messages")
        if messages is not None and not isinstance(messages, list):
            raise ValueError("messages must be a list of chat messages")
        images = raw.get("image", ())
        if images:
            from mstar.model.inkling2.image_processor import check_image_tokens, image_grid

            slots = 0
            for image in images:
                if image.ndim != 3:
                    raise ValueError("Inkling 2 expects an image of shape [C, H, W]")
                _, h, w = image_grid(*image.shape[1:])
                slots += h * w
            check_image_tokens(slots)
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
        """bf16 weights, no autocast: each fp32 step is explicit in the layers, and `_FP32_MODULES` keep the
        parameters the reference keeps in fp32."""
        fp32 = _FP32_MODULES + (_DRAFTER_FP32_MODULES if getattr(self, "_drafter", None) is not None else ())
        return NodePrecision(torch.bfloat16, fp32_modules=fp32 if node_name == "LLM" else (),
                             autocast=False)

    def _create_submodule(
        self, node_name: str, device: str, precision: NodePrecision, tp_group,
    ) -> NodeSubmodule | None:
        if node_name == VISION.node and self.media:
            from mstar.model.inkling2.components.vision import Inkling2VisionEncoder, load_vision_weights
            from mstar.model.inkling2.submodules import VisionSubmodule

            encoder = self._build(lambda: Inkling2VisionEncoder(self.vision_config, self.config.hidden_size),
                                  precision, device, "encoder")
            load_vision_weights(encoder, self._resolve_weights(), device=device)
            encoder.requires_grad_(False).eval()
            return VisionSubmodule(encoder)
        if node_name != "LLM":
            return None
        if tp_group is not None and tp_group.world_size > 1:
            raise ValueError("Inkling 2 runs on one GPU: the LLM node has no tensor-parallel layers yet")
        from mstar.model.inkling2.components.language_model import Inkling2ForCausalLM
        from mstar.model.inkling2.submodules import LLMSubmodule
        from mstar.model.inkling2.weight_loader import detect_expert_formats, load_inkling2_weights

        c = self.config
        from mstar.model.inkling2.components.experts import check_device

        check_device(device)  # before downloading or reading the checkpoint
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
                            fallback=self.verify_ahead_fallback)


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
